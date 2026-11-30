"""
A real server on a real port, driven over HTTP: the A2A library's behaviour is what is under test, so nothing here
calls our classes in-process. Run inside the A2A venv:
    .venv-a2a/bin/pytest tests/a2a_server -q

A2A_TEST_PG_URL (postgresql+asyncpg://...) runs the same tests against a THROWAWAY Postgres. Its A2A tables are
dropped before each test, so never point it at a database that holds anything.
"""
import asyncio
import json
import os
import socket
import threading
import time
import uuid

import httpx
import pytest
import uvicorn

from agents.a2a.app import Config, build_app
from agents.a2a.auth import Settings, issue_dev_token

SECRET = "dev-secret-for-tests-only-0123456789abcdef"
PATIENT_A = "gp-" + "a" * 24
PATIENT_B = "gp-" + "b" * 24
UNKNOWN = "gp-" + "f" * 24
ALL_SCOPES = "forecast:run report:request"
GRANTS = {
    "patients": {PATIENT_A: "t1d-aid", PATIENT_B: "t1d-aid"},
    "clients": {
        "hospital": {"patients": [PATIENT_A], "skills": ["forecast", "glucose-report"]},
        "other": {"patients": [PATIENT_B], "skills": ["forecast"]},
    },
}
PG_URL = os.getenv("A2A_TEST_PG_URL")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Skills:
    """A controllable stand-in for the real skills, which are later build steps."""

    def __init__(self):
        self.calls, self.fail_with, self.block = [], None, False
        self.release = threading.Event()

    async def run(self, request):
        self.calls.append(request)
        while self.block and not self.release.is_set():
            await asyncio.sleep(0.01)
        if self.fail_with:
            raise self.fail_with
        return [{"data": {"skill": request.skill, "patient": request.patient}}]

    def handlers(self):
        return {"forecast": self.run, "glucose-report": self.run}


class Server:
    def __init__(self, tmp_path, skills, **overrides):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        grants = tmp_path / "grants.json"
        grants.write_text(json.dumps(GRANTS))
        self.audit_path = tmp_path / "a2a-audit.jsonl"
        self.auth = Settings(mode="dev", audience=self.url, issuer="glucopulse-a2a-dev", dev_secret=SECRET)
        overrides.setdefault("db_url", PG_URL or f"sqlite+aiosqlite:///{tmp_path / 'tasks.db'}")
        overrides.setdefault("rate_limit", 10_000)  # polling tests; the limit has its own tests
        self.db_url = overrides["db_url"]
        config = Config(public_url=self.url, auth=self.auth, grants_path=str(grants),
                        audit_path=str(self.audit_path), **overrides)
        self.app = build_app(config, skills=skills.handlers() if skills else {})
        self._server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_config=None,
                                                     timeout_graceful_shutdown=1))
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self):
        self._thread.start()
        deadline = time.time() + 10
        while not self._server.started:
            assert self._thread.is_alive() and time.time() < deadline, "server did not start"
            time.sleep(0.01)
        return self

    def stop(self):
        self._server.should_exit = True
        self._thread.join(10)

    def token(self, client="hospital", scopes=ALL_SCOPES, **kw):
        return issue_dev_token(self.auth, client, scopes, **kw)

    def headers(self, client="hospital", token=None, version="1.0"):
        h = {"Authorization": f"Bearer {token or self.token(client)}"}
        if version is not None:
            h["A2A-Version"] = version
        return h

    def post(self, body, client="hospital", headers=None):
        content = json.dumps(body) if isinstance(body, (dict, list)) else body
        h = {"Content-Type": "application/json", **(self.headers(client) if headers is None else headers)}
        return httpx.post(self.url + "/", content=content, headers=h, timeout=15)

    def rpc(self, method, params, client="hospital", **kw):
        return self.post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, client, **kw)

    def send(self, patient=PATIENT_A, client="hospital", message_id=None, data=None, configuration=None, **extra):
        params = {"message": message(patient, message_id, data, **extra)}
        if configuration is not None:
            params["configuration"] = configuration
        return self.rpc("SendMessage", params, client)

    def audit(self):
        if not self.audit_path.exists():
            return []
        return [json.loads(line) for line in self.audit_path.read_text().splitlines()]


def message(patient=PATIENT_A, message_id=None, data=None, **extra):
    return {"messageId": message_id or str(uuid.uuid4()), "role": "ROLE_USER",
            "parts": [{"data": data if data is not None else {"skill": "forecast", "patient": patient}}], **extra}


def state(response):
    result = response.json().get("result") or {}
    return (result.get("task") or result).get("status", {}).get("state")


def wait_for_state(server, task_id, wanted, client="hospital"):
    deadline = time.time() + 5
    current = None
    while time.time() < deadline:
        current = state(server.rpc("GetTask", {"id": task_id}, client))
        if current == wanted:
            return
        time.sleep(0.02)
    raise AssertionError(f"task stayed {current}, wanted {wanted}")


async def _drop_tables(url):
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(url)
    async with engine.begin() as conn:
        for table in ("a2a_dedup", "tasks", "task_versions", "task_events"):
            await conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
    await engine.dispose()


@pytest.fixture(autouse=True)
def clean_postgres():
    if PG_URL:
        asyncio.run(_drop_tables(PG_URL))


@pytest.fixture
def skills():
    s = Skills()
    yield s
    s.release.set()


@pytest.fixture
def make_server(tmp_path, skills):
    started = []

    def make(with_skills=skills, **overrides):
        server = Server(tmp_path, with_skills, **overrides).start()
        started.append(server)
        return server

    yield make
    skills.release.set()
    for server in started:
        server.stop()


@pytest.fixture
def server(make_server):
    return make_server()
