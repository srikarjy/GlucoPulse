"""
Keeping request text, tokens and exception messages out of logs (design section 3.1).

Raising the a2a loggers to WARNING is not enough: the library logs exceptions, with their messages, at ERROR. The
libraries that see request or row content are silenced entirely; the audit log and task states carry what happened.
"""
from __future__ import annotations

import logging

SILENCED = ("a2a", "sse_starlette", "sqlalchemy", "aiosqlite", "asyncpg",
            "httpx", "httpcore")  # their lines carry the facade URL, which names the patient
REDACTED = ("asyncio", "uvicorn.error")  # keep that something failed, drop what it said


class _DropDetails(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info or record.levelno >= logging.ERROR:
            record.msg, record.args = f"{record.name}: error (details withheld)", ()
            record.exc_info = record.exc_text = record.stack_info = None
        return True


_filter = _DropDetails()


def quiet() -> None:
    for name in SILENCED:
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)
    for name in REDACTED:
        logging.getLogger(name).addFilter(_filter)  # adding the same filter twice is a no-op
