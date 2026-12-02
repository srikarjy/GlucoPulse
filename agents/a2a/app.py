"""
The A2A server: front door and skills. Single instance: restart recovery assumes no other process is
running tasks against the same database.

    python -m agents.a2a.app          # settings from the environment, see docs/A2A_SERVER.md

The forecast skill is offered when the facade and token issuer are configured (agents/a2a/forecast.py). The report
skill is build step 4.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Optional

from a2a.server.context import ServerCallContext
from a2a.server.routes import create_agent_card_routes
from a2a.types.a2a_pb2 import Message, Part, Role, TaskState
from a2a.utils.constants import TERMINAL_TASK_STATES
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import gate, logs
from .audit import A2AAudit
from .auth import Settings, Verifier, check_bind
from .card import build_card
from .dedup import Dedup
from .executor import SafeExecutor, SkillHandler
from .forecast import skills_from_env
from .grants import Grants
from .handler import GuardedHandler
from .outcomes import AuditedTaskStore
from .web import CallerUser, ContextBuilder, FixedErrorDispatcher, Front, resolve_owner

__all__ = ["Config", "build_app", "check_bind"]


@dataclass(frozen=True)
class Config:
    public_url: str
    auth: Settings
    grants_path: str
    db_url: str                             # SQLAlchemy async URL, e.g. postgresql+asyncpg://...
    audit_path: str
    token_url: Optional[str] = None         # the identity provider's token endpoint, for the Agent Card
    rate_limit: int = 120                   # requests per client per minute
    max_open_tasks: int = 5                 # per client
    task_timeout: float = 60.0
    max_body: int = 16 * 1024


async def _recover(store: AuditedTaskStore, dedup: Dedup) -> None:
    """A task left unfinished by a stopped process is failed, never re-run. Drafts awaiting review (build step 4)
    will have to be excluded here."""
    tasks = store.as_task_store
    async with tasks.async_session_maker() as session:
        rows = (await session.execute(select(tasks.task_model.id, tasks.task_model.owner))).all()
    for task_id, owner in rows:
        context = ServerCallContext(user=CallerUser(owner))
        stored = await store.get(task_id, context)
        if stored is None or stored.task.status.state in TERMINAL_TASK_STATES:
            continue
        task = stored.task
        task.status.state = TaskState.TASK_STATE_FAILED
        task.status.message.CopyFrom(Message(message_id=f"interrupted-{task_id}", role=Role.ROLE_AGENT,
                                             task_id=task_id, context_id=task.context_id,
                                             parts=[Part(text="interrupted")]))
        task.status.timestamp.GetCurrentTime()
        await store.save(task, prev_version=stored.version, context=context)
    for owner, task_id in await dedup.all():  # reserved, but the process stopped before creating the task
        if await store.get(task_id, ServerCallContext(user=CallerUser(owner))) is None:
            await dedup.release(owner, task_id)


def build_app(config: Config, skills: dict[str, SkillHandler]) -> Starlette:
    logs.quiet()
    grants = Grants.load(config.grants_path)
    audit = A2AAudit(config.audit_path)
    engine = create_async_engine(config.db_url)
    store = AuditedTaskStore(engine, audit=audit, owner_resolver=resolve_owner)
    dedup = Dedup(engine)
    card = build_card(config.public_url, skills, config.token_url)
    handler = GuardedHandler(
        agent_executor=SafeExecutor(skills, store, config.task_timeout), task_store=store, agent_card=card,
        dedup=dedup, audit=audit, max_open_tasks=config.max_open_tasks)
    dispatcher = FixedErrorDispatcher(handler, context_builder=ContextBuilder())

    async def rpc(request: Request):
        caller = request.state.caller
        try:
            if request.headers.get("a2a-version") != "1.0":
                raise gate.Refused(gate.VERSION_UNSUPPORTED)
            call = gate.parse(await request.body())
            if call.send:
                about = {"method": call.method, "request_id": call.request_id, "skill": call.send.skill,
                         "patient": call.send.patient}
                if call.send.skill not in skills or not grants.allows_skill(caller.client_id, caller.scopes,
                                                                            call.send.skill):
                    raise gate.Refused(gate.INVALID_PARAMS, gate.SKILL_REFUSED, **about)
                # Decided before any data or task query, and the same for "unknown" and "not yours".
                if not grants.allows_patient(caller.client_id, call.send.patient):
                    raise gate.Refused(gate.INVALID_PARAMS, gate.PATIENT_REFUSED, **about)
        except gate.Refused as refused:
            await audit.record(caller.client_id, refused.method or "request", "denied", skill=refused.skill,
                               patient=refused.patient, code=str(refused.code))
            return JSONResponse(gate.error_body(refused.request_id, refused.code, refused.message))
        request.state.send = call.send
        return await dispatcher.handle_requests(request)  # reads the same cached body the gate just checked

    @contextlib.asynccontextmanager
    async def lifespan(_):
        logs.quiet()  # again: the server configures logging after the app is built
        await store.initialize()
        await dedup.initialize()
        await _recover(store, dedup)
        try:
            yield
        finally:
            await handler.aclose()
            await engine.dispose()

    app = Starlette(
        routes=[*create_agent_card_routes(card), Route("/", rpc, methods=["POST"])],
        middleware=[Middleware(Front, verifier=Verifier(config.auth), audit=audit, rate_limit=config.rate_limit,
                               max_body=config.max_body)],
        lifespan=lifespan,
    )
    app.state.audit = audit.log
    return app


def config_from_env() -> Config:
    def need(name: str) -> str:
        value = os.getenv(name)
        if not value:
            raise RuntimeError(f"{name} must be set")
        return value

    if "GLUCOPULSE_PSEUDONYM_KEY" in os.environ:  # it would let this process turn raw patient ids into pseudonyms
        raise RuntimeError("GLUCOPULSE_PSEUDONYM_KEY belongs to the grant builder, not to this server: unset it")
    auth = Settings.from_env()
    return Config(
        public_url=auth.audience, auth=auth, grants_path=need("GLUCOPULSE_A2A_GRANTS"),
        db_url=need("GLUCOPULSE_A2A_DB_URL"),
        audit_path=os.getenv("GLUCOPULSE_A2A_AUDIT_PATH", "audit/a2a-audit.jsonl"),
        token_url=os.getenv("GLUCOPULSE_A2A_TOKEN_URL") or None,
    )


def main() -> None:  # pragma: no cover
    import uvicorn

    config = config_from_env()
    host = os.getenv("GLUCOPULSE_A2A_HOST", "127.0.0.1")
    check_bind(config.auth, host)
    skills = skills_from_env(Grants.load(config.grants_path))
    uvicorn.run(build_app(config, skills=skills), host=host, port=int(os.getenv("GLUCOPULSE_A2A_PORT", "8780")))


if __name__ == "__main__":  # pragma: no cover
    main()
