"""
What a task really did, and what the audit says it did (design sections 4.6 and 10).

The rule: the audit is written before the state is saved, so the LAST `task_finished` row for a task is its outcome.
If the save fails, a row with state "unsaved" corrects the earlier one. Database faults are injected into the
library's store, which ours builds on.
"""
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from a2a.server.cluster.database_task_store import VersionedDatabaseTaskStore
from a2a.server.cluster.version import TaskVersion
from a2a.server.context import ServerCallContext
from a2a.types.a2a_pb2 import Task, TaskState, TaskStatus
from sqlalchemy.ext.asyncio import create_async_engine

from agents.a2a.audit import A2AAudit
from agents.a2a.dedup import Dedup
from agents.a2a.executor import SkillRequest
from agents.a2a.outcomes import AuditedTaskStore
from agents.a2a.web import CallerUser, resolve_owner
from serving.healthcare.audit import AuditLogger, verify_chain

from .conftest import PATIENT_A, PG_URL, Skills, state, wait_for_state

NOW = {"returnImmediately": True}
SAVE = VersionedDatabaseTaskStore.save


def task_id(response):
    return response.json()["result"]["task"]["id"]


def finished(server, tid=None):
    """[(task id, state)] of the outcome rows, in the order written."""
    rows = [r["detail"] for r in server.audit() if r["action"] == "task_finished"]
    return [(d["task_id"], d["state"]) for d in rows if tid is None or d["task_id"] == tid]


def states(server, tid):
    return [s for _, s in finished(server, tid)]


def until(check):
    deadline = time.time() + 5
    while not check():
        assert time.time() < deadline, "condition never became true"
        time.sleep(0.02)


@pytest.fixture
def database(monkeypatch):
    """Set database.down to make every task save fail; database.fail_next fails just the next ones."""

    class Database:
        down, fail_next = False, 0

    db = Database()

    async def save(self, *args, **kwargs):
        if db.down or db.fail_next > 0:
            db.fail_next -= 1
            raise RuntimeError("database unavailable")
        return await SAVE(self, *args, **kwargs)

    monkeypatch.setattr(VersionedDatabaseTaskStore, "save", save)
    return db


def test_nothing_runs_until_the_task_is_saved(make_server, skills, database):
    server = make_server(max_open_tasks=1)
    database.fail_next = 1
    skills.block = True
    assert server.send(message_id="m-1", configuration=NOW).json()["error"]["code"] == -32603
    retry = task_id(server.send(message_id="m-1", configuration=NOW))
    until(lambda: skills.calls)
    time.sleep(0.3)
    assert [c.task_id for c in skills.calls] == [retry], "the failed attempt must not run beside the retry"
    skills.release.set()
    wait_for_state(server, retry, "TASK_STATE_COMPLETED")
    assert finished(server) == [(retry, "completed")]


def test_a_completion_that_cannot_be_saved_is_corrected(make_server, skills, database):
    first = make_server()
    skills.block = True
    tid = task_id(first.send(configuration=NOW))
    wait_for_state(first, tid, "TASK_STATE_WORKING")
    database.down = True
    skills.release.set()
    until(lambda: len(states(first, tid)) == 4)
    time.sleep(0.2)
    # the result, then the library's attempt to record the fault: each audited first, each corrected
    assert states(first, tid) == ["completed", "unsaved", "failed", "unsaved"]
    database.down = False
    second = make_server()  # what a restart finds
    assert state(second.rpc("GetTask", {"id": tid})) == "TASK_STATE_FAILED"
    assert states(second, tid)[4:] == ["interrupted"], "one row for the recovery"
    assert verify_chain(str(second.audit_path)) == (True, None)


def test_a_result_the_database_rejects_ends_as_failed_in_the_audit_too(make_server):
    class Unsaveable(Skills):
        async def run(self, request):
            return [{"data": {"v": float("nan")}}]

    server = make_server(with_skills=Unsaveable())
    tid = task_id(server.send(configuration=NOW))
    wait_for_state(server, tid, "TASK_STATE_FAILED")
    until(lambda: states(server, tid)[-1:] == ["failed"])
    assert states(server, tid) == ["completed", "unsaved", "failed"]


def test_cancelling_writes_the_outcome(server, skills):
    skills.block = True
    tid = task_id(server.send(configuration=NOW))
    wait_for_state(server, tid, "TASK_STATE_WORKING")
    assert state(server.rpc("CancelTask", {"id": tid})) == "TASK_STATE_CANCELED"
    assert states(server, tid) == ["canceled"]
    [row] = [r for r in server.audit() if r["action"] == "task_finished"]
    assert (row["patient"], row["detail"]["skill"]) == (PATIENT_A, "forecast")


def test_a_cancel_during_the_completion_audit_has_the_last_word(server, monkeypatch):
    real, writing, go = AuditLogger.record, threading.Event(), threading.Event()

    def slow(self, **kw):
        if kw["action"] == "task_finished" and kw["detail"]["state"] == "completed":
            writing.set()
            go.wait(5)
        return real(self, **kw)

    monkeypatch.setattr(AuditLogger, "record", slow)
    tid = task_id(server.send(configuration=NOW))
    assert writing.wait(5)
    with ThreadPoolExecutor(1) as pool:
        cancel = pool.submit(server.rpc, "CancelTask", {"id": tid})
        until(lambda: any(r["action"] == "CancelTask" for r in server.audit()))
        time.sleep(0.3)  # lets the cancel overtake the slow row; the assertion below holds whichever wins
        go.set()
        cancel.result()
    words = {"TASK_STATE_CANCELED": "canceled", "TASK_STATE_COMPLETED": "completed"}

    def agrees():
        stored = state(server.rpc("GetTask", {"id": tid}))
        return stored in words and states(server, tid)[-1:] == [words[stored]]

    until(agrees)
    time.sleep(0.2)
    assert agrees(), (state(server.rpc("GetTask", {"id": tid})), states(server, tid))


def test_a_skill_that_raises_cancellation_fails_and_frees_its_slot(make_server, skills):
    server = make_server(max_open_tasks=1)
    skills.fail_with = asyncio.CancelledError()
    task = server.send().json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_FAILED"
    assert task["status"]["message"]["parts"][0]["text"] == "internal_error"
    assert states(server, task["id"]) == ["internal_error"]
    skills.fail_with = None
    assert state(server.send()) == "TASK_STATE_COMPLETED"


@pytest.mark.parametrize("value", ["junk", "2026-13-45T00:00:00Z"])
def test_a_bad_list_timestamp_is_refused_and_audited(server, value):
    r = server.rpc("ListTasks", {"statusTimestampAfter": value})
    assert r.json()["error"]["code"] == -32602
    assert [(x["action"], x["outcome"]) for x in server.audit()] == [("ListTasks", "denied")]


def test_a_good_list_timestamp_is_accepted(server):
    r = server.rpc("ListTasks", {"statusTimestampAfter": "2026-01-01T00:00:00.5+02:00"})
    assert "result" in r.json(), r.json()


# ---------------- behaviour that was right but untested ----------------

def test_open_task_cap_holds_for_simultaneous_sends(make_server, skills):
    server = make_server(max_open_tasks=2)
    skills.block = True
    with ThreadPoolExecutor(20) as pool:
        replies = list(pool.map(lambda i: server.send(message_id=f"m-{i}", configuration=NOW), range(20)))
    refused = [r.json()["error"]["code"] for r in replies if "error" in r.json()]
    assert refused == [-32004] * 18


def test_a_restart_frees_a_message_id_that_never_got_a_task(make_server):
    first = make_server()

    async def orphan():  # a process that stopped between reserving a messageId and creating its task
        engine = create_async_engine(first.db_url)
        assert await Dedup(engine).reserve("hospital", "m-orphan", "0" * 64, "never-created")
        await engine.dispose()

    asyncio.run(orphan())
    second = make_server()
    assert state(second.send(message_id="m-orphan")) == "TASK_STATE_COMPLETED"


def test_a_failed_attempt_frees_its_slot(make_server, database):
    server = make_server(max_open_tasks=1)
    database.fail_next = 1
    assert "error" in server.send(message_id="m-1").json()
    assert state(server.send(message_id="m-2")) == "TASK_STATE_COMPLETED"


# ---------------- orderings the HTTP tests cannot force, against the store itself ----------------

def on_the_store(tmp_path, scenario):
    """Runs scenario(store, save) with a working task already saved; returns the audited states."""
    audit = A2AAudit(str(tmp_path / "store-audit.jsonl"))

    async def run():
        engine = create_async_engine(PG_URL or f"sqlite+aiosqlite:///{tmp_path / 'store.db'}")
        store = AuditedTaskStore(engine, audit=audit, owner_resolver=resolve_owner)
        await store.initialize()
        context = ServerCallContext(user=CallerUser("hospital"))
        version = await store.save(_task(TaskState.TASK_STATE_WORKING), prev_version=TaskVersion.MISSING,
                                   context=context)

        async def save(new_state):
            await store.save(_task(new_state), prev_version=version, context=context)

        await scenario(store, save)
        await engine.dispose()

    asyncio.run(run())
    path = tmp_path / "store-audit.jsonl"
    return [json.loads(line)["detail"]["state"] for line in path.read_text().splitlines()] if path.exists() else []


def _task(task_state):
    return Task(id="t-1", context_id="c-1", status=TaskStatus(state=task_state))


REQUEST = SkillRequest("t-1", "hospital", "forecast", PATIENT_A)


def test_a_late_claim_cannot_replace_a_saved_outcome(tmp_path):
    async def scenario(store, save):
        await save(TaskState.TASK_STATE_CANCELED)
        await store.claim(REQUEST, "completed")

    assert on_the_store(tmp_path, scenario) == ["canceled"]


def test_a_completed_task_is_not_saved_without_its_audit_row(tmp_path, monkeypatch):
    def broken(self, **kw):
        raise OSError("audit disk full")

    async def scenario(store, save):
        monkeypatch.setattr(AuditLogger, "record", broken)
        with pytest.raises(OSError):
            await save(TaskState.TASK_STATE_COMPLETED)
        stored = await store.get("t-1", ServerCallContext(user=CallerUser("hospital")))
        assert stored.task.status.state == TaskState.TASK_STATE_WORKING

    assert on_the_store(tmp_path, scenario) == []
