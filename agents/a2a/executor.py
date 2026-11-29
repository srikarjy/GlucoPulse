"""
Runs a skill and turns whatever happens into a task state with a fixed message (design sections 3.1 and 4.6).

The library returns an unexpected exception to the caller as str(e), so nothing is allowed out of `execute`.
Skills themselves are later build steps; this server is given them as async functions.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import Part, Task, TaskState, TaskStatus
from google.protobuf.json_format import ParseDict

from .audit import A2AAudit

FAILURE_CODES = frozenset({"stale_data", "incomplete_data", "unsupported_population", "upstream_unavailable",
                           "internal_error", "timeout", "interrupted", "review_expired"})


class TaskFailure(Exception):
    """A skill's way to fail with one of FAILURE_CODES. Any other code is reported as internal_error."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class SkillRequest:
    task_id: str
    caller: str
    skill: str
    patient: str
    hours: Optional[int] = None


SkillHandler = Callable[[SkillRequest], Awaitable[list[dict]]]  # returns A2A parts as dicts


class SafeExecutor(AgentExecutor):
    def __init__(self, skills: dict[str, SkillHandler], audit: A2AAudit, timeout: float):
        self.skills, self.audit, self.timeout = skills, audit, timeout

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        call = context.call_context.state["gp.send"]
        request = SkillRequest(context.task_id, context.call_context.user.user_name, call.skill, call.patient,
                               call.hours)
        await event_queue.enqueue_event(Task(
            id=context.task_id, context_id=context.context_id,
            status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED), history=[context.message]))
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        def text(value: str):
            return updater.new_agent_message([Part(text=value)])

        await updater.start_work(text("running"))
        code, parts = None, []
        try:
            raw = await asyncio.wait_for(self.skills[request.skill](request), self.timeout)
            parts = [ParseDict(p, Part()) for p in raw]
        except TaskFailure as failure:
            code = failure.code if failure.code in FAILURE_CODES else "internal_error"
        except TimeoutError:
            code = "timeout"
        except Exception:  # noqa: BLE001 - the message may hold readings or draft text: drop it
            code = "internal_error"
        try:
            await self.audit.record(
                request.caller, "task_finished", "error" if code else "success", task_id=request.task_id,
                skill=request.skill, patient=request.patient, state=code or "completed")
        except Exception:  # noqa: BLE001 - no result leaves without its audit record
            code = "internal_error"
        if code:
            await updater.failed(text(code))
            return
        await updater.add_artifact(parts, name=request.skill)
        await updater.complete(text("completed"))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel(updater.new_agent_message([Part(text="canceled")]))
