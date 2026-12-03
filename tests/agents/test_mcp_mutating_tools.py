"""
Mutating tools over the REAL MCP server (streamable HTTP). The other tool tests call them through LocalGateway,
which never reads the advertised JSON schema, so an argument missing from that schema (idempotency_key) was
silently dropped and no reviewer could record a decision over MCP.

    .venv-pa/bin/python -m pytest tests/agents/test_mcp_mutating_tools.py -q
"""
from __future__ import annotations

import asyncio
import os
import secrets
import socket
import threading
import time

import pytest

os.environ.setdefault("CLINICAL_AGENT_JWT_SECRET", secrets.token_hex(32))

import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from agents.mcp_server.auth import issue_token
from agents.mcp_server.server import build_app
from agents.mcp_server.tools import TOOLS, ToolBox
from serving.healthcare.audit import AuditLogger, verify_chain

PATIENT = "gp-eval-mcp-01"
CALLS = {
    "audit_write": ("clinical-agent", {"action": "draft_finding", "resource_type": "ClinicalFinding",
                                       "patient": PATIENT, "outcome": "success"}),
    "submit_review_decision": ("reviewer", {"patient": PATIENT, "reviewer": "dr-test", "decision": "approve",
                                            "finding": {"finding": "synthetic"}}),
}


@pytest.fixture()
def server(tmp_path):
    path = tmp_path / "audit.jsonl"
    box = ToolBox(fhir=None, audit=AuditLogger(path=str(path), pg_dsn=None))
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = uvicorn.Server(uvicorn.Config(build_app(box), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}/mcp", path
    srv.should_exit = True
    t.join(5)


def _session(url, role, fn):
    async def run():
        headers = {"Authorization": f"Bearer {issue_token(role, subject=f'test-{role}')}"}
        async with streamablehttp_client(url, headers=headers) as (rd, wr, _):
            async with ClientSession(rd, wr) as session:
                await session.initialize()
                return await fn(session)
    return asyncio.run(run())


def test_every_mutating_tool_is_covered():
    assert set(CALLS) == {name for name, spec in TOOLS.items() if spec["mutating"]}


def test_schema_requires_idempotency_key_only_on_mutating_tools(server):
    url, _ = server
    tools = _session(url, "reviewer", lambda s: s.list_tools()).tools
    for t in tools:
        mutating = TOOLS[t.name]["mutating"]
        assert ("idempotency_key" in t.inputSchema.get("properties", {})) is mutating, t.name
        assert ("idempotency_key" in t.inputSchema.get("required", [])) is mutating, t.name


@pytest.mark.parametrize("name", sorted(CALLS))
def test_mutating_tool_records_once_over_mcp(server, name):
    url, path = server
    role, args = CALLS[name]

    async def twice(s):
        keyed = {**args, "idempotency_key": "k-1"}
        return await s.call_tool(name, keyed), await s.call_tool(name, keyed)

    first, replay = _session(url, role, twice)
    assert not first.isError, first.content[0].text
    assert replay.content[0].text == first.content[0].text
    assert len(path.read_text().splitlines()) == 1
    assert verify_chain(path) == (True, None)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_mutating_tool_without_key_writes_nothing(server, name):
    url, path = server
    role, args = CALLS[name]
    result = _session(url, role, lambda s: s.call_tool(name, args))
    assert result.isError
    assert not path.exists() or path.read_text() == ""
