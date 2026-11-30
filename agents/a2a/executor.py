"""
Runs a skill and turns whatever happens into a task state with a fixed message (design sections 3.1 and 4.6).

The library returns an unexpected exception to the caller as str(e), so nothing is allowed out of `execute`.
Skills themselves are later build steps; this server is given them as async functions.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import Part, Task, TaskState, TaskStatus
from google.protobuf.json_format import ParseDict

if TYPE_CHECKING:
    from .outcomes import AuditedTaskStore

FAILURE_CODES = frozenset({"stale_data", "incomplete_data", "unsupported_population", "upstream_unavailable",
                           "internal_error", "timeout", "interrupted", "review_expired"})
WAIT_FOR_FIRST_SAVE = 5.0  # seconds to wait for a new task to appear in the database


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
    def __init__(self, skills: dict[str, SkillHandler], store: AuditedTaskStore, timeout: float):
        self.skills, self.store, self.timeout = skills, store, timeout

    async def _wait_until_saved(self, context: RequestContext) -> None:
        """No work for a task that does not exist: the library saves it in the background, and if that fails the
        caller may retry while this attempt is still alive."""
        deadline = asyncio.get_running_loop().time() + WAIT_FOR_FIRST_SAVE
        while True:
            try:
                if await self.store.get(context.task_id, context.call_context) is not None:
                    return
            except Exception:  # noqa: BLE001 - keep trying until the deadline
                pass
            if asyncio.get_running_loop().time() > deadline:
                raise RuntimeError("the task was never saved")
            await asyncio.sleep(0.02)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        call = context.call_context.state["gp.send"]
        request = SkillRequest(context.task_id, context.call_context.user.user_name, call.skill, call.patient,
                               call.hours)
        await event_queue.enqueue_event(Task(
            id=context.task_id, context_id=context.context_id,
            status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED), history=[context.message]))
        self.store.describe(request)
        await self._wait_until_saved(context)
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
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():  # this task is being cancelled: let it happen
                raise
            code = "internal_error"                  # the skill's own doing; the task still needs a final state
        except Exception:  # noqa: BLE001 - the message may hold readings or draft text: drop it
            code = "internal_error"
        try:
            await self.store.claim(request, code or "completed")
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
