"""
The A2A server's own audit chain (design section 10). Never values or message text: who, which operation, which task,
skill and pseudonym, and the outcome.

File sink only for now. The facade's Postgres table has no column naming the chain, so writing there would interleave
two chains; that needs the migration planned with review decisions (build step 4).
"""
from __future__ import annotations

import asyncio
from typing import Optional

from serving.healthcare.audit import AuditLogger


class A2AAudit:
    def __init__(self, path: str):
        self.log = AuditLogger(path=path, pg_dsn={})  # {} and not None: None would read PG_HOST from the environment

    async def record(self, client_id: str, action: str, outcome: str, *, task_id: Optional[str] = None,
                     skill: Optional[str] = None, patient: Optional[str] = None, status: int = 0,
                     **detail: str) -> None:
        """Raises if the record cannot be written, so the caller does nothing it could not account for."""
        fields = {"task_id": task_id, "skill": skill, **detail}
        await asyncio.to_thread(
            self.log.record, actor=client_id, client_id=client_id, action=action, resource_type="A2ATask",
            patient=patient, outcome=outcome, method="A2A", path=action, status=status, request_id=task_id or "",
            detail={k: v for k, v in fields.items() if v is not None},
        )
