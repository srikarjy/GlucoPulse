"""
The task store, with the outcome audit built in (design sections 4.6 and 10).

Audit first, then save, and if the save fails write a correcting row. So the LAST `task_finished` row for a task is
its outcome; state "unsaved" means the row before it never reached the database. It lives here because every write
passes through `save`, including those the library makes on its own (cancel, and FAILED after a fault).
"""
from __future__ import annotations

import asyncio
import contextlib
from collections import OrderedDict
from typing import Optional

from a2a.server.cluster.database_task_store import VersionedDatabaseTaskStore
from a2a.server.context import ServerCallContext
from a2a.types.a2a_pb2 import Task, TaskState
from a2a.utils.constants import TERMINAL_TASK_STATES

from .audit import A2AAudit
from .executor import FAILURE_CODES, SkillRequest

REMEMBERED = 10_000  # finished tasks kept in memory, so a late write cannot add a row after the outcome


class _Outcome:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.audited: Optional[str] = None  # state in the last row written
        self.saved = False                  # a terminal state is in the database
        self.skill: Optional[str] = None
        self.patient: Optional[str] = None


def _final_state(task: Task) -> Optional[str]:
    """The audit's word for a terminal task; None while the task is still open."""
    if task.status.state not in TERMINAL_TASK_STATES:
        return None
    if task.status.state == TaskState.TASK_STATE_COMPLETED:
        return "completed"
    if task.status.state == TaskState.TASK_STATE_CANCELED:
        return "canceled"
    text = task.status.message.parts[0].text if task.status.message.parts else ""
    return text if text in FAILURE_CODES else "failed"


class AuditedTaskStore(VersionedDatabaseTaskStore):
    def __init__(self, engine, *, audit: A2AAudit, **kwargs):
        super().__init__(engine, **kwargs)
        self.audit = audit
        self._outcomes: OrderedDict[str, _Outcome] = OrderedDict()

    def _outcome(self, task_id: str) -> _Outcome:
        if task_id not in self._outcomes:
            if len(self._outcomes) >= REMEMBERED:
                done = next((k for k, o in self._outcomes.items() if o.saved and not o.lock.locked()), None)
                self._outcomes.pop(done, None)
            self._outcomes[task_id] = _Outcome()
        return self._outcomes[task_id]

    async def _write(self, outcome: _Outcome, owner: str, task_id: str, state: str) -> None:
        await self.audit.record(
            owner, "task_finished", "success" if state in ("completed", "canceled") else "error", task_id=task_id,
            skill=outcome.skill, patient=outcome.patient, state=state)
        outcome.audited = state

    def describe(self, request: SkillRequest) -> None:
        """Lets rows the library causes, such as a cancel, name the skill and patient too."""
        outcome = self._outcome(request.task_id)
        outcome.skill, outcome.patient = request.skill, request.patient

    async def claim(self, request: SkillRequest, state: str) -> None:
        """The executor's row, written before the result is published. Raises if it cannot be written."""
        outcome = self._outcome(request.task_id)

        async def write():
            async with outcome.lock:
                if not outcome.saved:
                    await self._write(outcome, request.caller, request.task_id, state)

        # Shielded: a cancel must not release the lock while the row is still being written, or the "canceled" row
        # could land first.
        await asyncio.shield(asyncio.ensure_future(write()))

    async def save(self, task: Task, *, context: ServerCallContext, **kwargs):
        outcome, owner, state = self._outcome(task.id), context.user.user_name, _final_state(task)
        async with outcome.lock:
            if state and not outcome.saved and outcome.audited != state:
                try:
                    await self._write(outcome, owner, task.id, state)
                except Exception:
                    if state == "completed":  # no result without its record; failures carry nothing to protect
                        raise
            try:
                version = await super().save(task, context=context, **kwargs)
            except Exception:
                if not outcome.saved and outcome.audited not in (None, "unsaved"):
                    with contextlib.suppress(Exception):  # the save's own error is the one to report
                        await self._write(outcome, owner, task.id, "unsaved")
                raise
            outcome.saved = outcome.saved or state is not None
            return version
