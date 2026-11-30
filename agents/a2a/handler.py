"""
The library's request handler, with our rules around each operation (design sections 3.1, 4.8, 10): audit first, one
task per messageId, a cap on open tasks, and no follow-up messages or push configuration even if the gate missed one.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
import warnings
from collections import defaultdict
from contextlib import asynccontextmanager

from a2a.server.agent_execution import SimpleRequestContextBuilder
from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.utils.constants import TERMINAL_TASK_STATES
from a2a.utils.errors import InternalError, InvalidParamsError, UnsupportedOperationError

from .audit import A2AAudit
from .dedup import Dedup

WAIT_FOR_FIRST_SAVE = 5.0  # seconds a duplicate waits for the original request to create its task


class TaskIdBuilder(SimpleRequestContextBuilder):
    """Gives the new task the id that was reserved with its messageId."""

    async def build(self, context, params=None, task_id=None, context_id=None, task=None):
        return await super().build(context=context, params=params, task_id=task_id or context.state.get("gp.task_id"),
                                   context_id=context_id, task=task)


class GuardedHandler(DefaultRequestHandlerV2):
    def __init__(self, *, dedup: Dedup, audit: A2AAudit, max_open_tasks: int, **kwargs):
        with warnings.catch_warnings():  # no cross-replica event stream: this server is a single instance
            warnings.filterwarnings("ignore", message="A VersionedTaskStore was configured")
            super().__init__(request_context_builder=TaskIdBuilder(), **kwargs)
        self.dedup, self.audit, self.max_open_tasks = dedup, audit, max_open_tasks
        self._open: dict[str, set[str]] = defaultdict(set)       # owner -> task ids not known to be finished
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def _record(self, context: ServerCallContext, outcome: str, task_id=None) -> None:
        call = context.state.get("gp.send")
        await self.audit.record(
            context.user.user_name, context.state["method"], outcome, task_id=task_id,
            skill=call.skill if call else None, patient=call.patient if call else None)

    @asynccontextmanager
    async def _audited(self, context: ServerCallContext, task_id=None):
        """One entry when the operation is accepted, and a second if it then fails."""
        await self._record(context, "success", task_id)
        try:
            yield
        except Exception:
            await self._record(context, "error", task_id)
            raise

    async def _count_open(self, owner: str, context: ServerCallContext) -> int:
        for task_id in list(self._open[owner]):
            stored = await self._versioned_store.get(task_id, context)
            if stored is not None and stored.task.status.state in TERMINAL_TASK_STATES:
                self._open[owner].discard(task_id)
        return len(self._open[owner])

    async def _claim(self, params, context: ServerCallContext) -> tuple[str, bool]:
        """(task id, is it new)."""
        if params.message.task_id or params.configuration.HasField("task_push_notification_config"):
            raise InvalidParamsError
        owner, message_id = context.user.user_name, params.message.message_id
        call = context.state["gp.send"]
        content = json.dumps([call.skill, call.patient, call.hours, params.message.context_id])
        digest = hashlib.sha256(content.encode()).hexdigest()
        async with self._locks[owner]:
            held = await self.dedup.find(owner, message_id)
            if held is None:
                if await self._count_open(owner, context) >= self.max_open_tasks:
                    await self._record(context, "denied")
                    raise UnsupportedOperationError
                task_id = str(uuid.uuid4())
                if await self.dedup.reserve(owner, message_id, digest, task_id):
                    self._open[owner].add(task_id)
                    return task_id, True
                held = await self.dedup.find(owner, message_id)
        if held is None or held[0] != digest:
            await self._record(context, "denied")
            raise InvalidParamsError
        return held[1], False

    async def _abandon(self, task_id: str, context: ServerCallContext) -> None:
        """Frees the messageId only when no task came out of the attempt."""
        if await self._versioned_store.get(task_id, context) is None:
            await self.dedup.release(context.user.user_name, task_id)
            self._open[context.user.user_name].discard(task_id)

    async def _original(self, task_id: str, context: ServerCallContext):
        deadline = asyncio.get_running_loop().time() + WAIT_FOR_FIRST_SAVE
        while (stored := await self._versioned_store.get(task_id, context)) is None:
            if asyncio.get_running_loop().time() > deadline:
                raise InternalError
            await asyncio.sleep(0.02)
        return stored.task

    async def on_message_send(self, params, context):
        task_id, new = await self._claim(params, context)
        if not new:
            async with self._audited(context, task_id):
                return await self._original(task_id, context)
        context.state["gp.task_id"] = task_id
        try:
            async with self._audited(context, task_id):
                return await super().on_message_send(params, context)
        except Exception:
            await self._abandon(task_id, context)
            raise

    async def on_message_send_stream(self, params, context):
        task_id, new = await self._claim(params, context)
        if not new:
            async with self._audited(context, task_id):
                yield await self._original(task_id, context)
            return
        context.state["gp.task_id"] = task_id
        try:
            async with self._audited(context, task_id):
                async for event in super().on_message_send_stream(params, context):
                    yield event
        except Exception:
            await self._abandon(task_id, context)
            raise

    async def on_get_task(self, params, context):
        async with self._audited(context, params.id):
            return await super().on_get_task(params, context)

    async def on_list_tasks(self, params, context):
        async with self._audited(context):
            return await super().on_list_tasks(params, context)

    async def on_cancel_task(self, params, context):
        async with self._audited(context, params.id):
            return await super().on_cancel_task(params, context)

    async def on_subscribe_to_task(self, params, context):
        async with self._audited(context, params.id):
            async for event in super().on_subscribe_to_task(params, context):
                yield event
