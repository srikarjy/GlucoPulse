"""
One task per (owner, messageId) (design section 3.1): the library has no deduplication, so a resend would run twice.
The row is reserved, with a hash of the content and the task id to be used, before the library runs.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Column, DateTime, MetaData, String, Table, delete, insert, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

_metadata = MetaData()
_table = Table(
    "a2a_dedup", _metadata,
    Column("owner", String(128), primary_key=True),
    Column("message_id", String(128), primary_key=True),
    Column("content_hash", String(64), nullable=False),
    Column("task_id", String(64), nullable=False),
    Column("created", DateTime(timezone=True), nullable=False),
)


class Dedup:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine

    async def initialize(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(_metadata.create_all)

    async def find(self, owner: str, message_id: str) -> Optional[tuple[str, str]]:
        """(content_hash, task_id), or None."""
        async with self.engine.connect() as conn:
            row = (await conn.execute(select(_table.c.content_hash, _table.c.task_id).where(
                _table.c.owner == owner, _table.c.message_id == message_id))).one_or_none()
        return (row[0], row[1]) if row else None

    async def reserve(self, owner: str, message_id: str, content_hash: str, task_id: str) -> bool:
        """False if another request holds this (owner, message_id): the primary key decides a race."""
        try:
            async with self.engine.begin() as conn:
                await conn.execute(insert(_table).values(
                    owner=owner, message_id=message_id, content_hash=content_hash, task_id=task_id,
                    created=datetime.now(timezone.utc)))
        except IntegrityError:
            return False
        return True

    async def release(self, owner: str, task_id: str) -> None:
        """For a reservation whose task was never created."""
        async with self.engine.begin() as conn:
            await conn.execute(delete(_table).where(_table.c.owner == owner, _table.c.task_id == task_id))

    async def all(self) -> list[tuple[str, str]]:
        """(owner, task_id) of every reservation."""
        async with self.engine.connect() as conn:
            return [(r[0], r[1]) for r in await conn.execute(select(_table.c.owner, _table.c.task_id))]
