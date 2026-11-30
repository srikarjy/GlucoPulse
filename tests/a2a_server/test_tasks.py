"""Tasks: one run per message, owner only, nothing leaks, everything audited (sections 3.1, 4.6, 8, 10)."""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from a2a.client import ClientConfig, ClientFactory
from a2a.server.cluster.database_task_store import VersionedDatabaseTaskStore
from a2a.types import a2a_pb2
from google.protobuf.json_format import ParseDict

from agents.a2a.executor import SafeExecutor, TaskFailure
from agents.a2a.gate import MESSAGES
from serving.healthcare.audit import AuditLogger, verify_chain

from .conftest import PATIENT_A, message, state, wait_for_state

MARKER = "MARKER-glucose-187-do-not-leak"
NOW = {"returnImmediately": True}


def task_id(response):
    return response.json()["result"]["task"]["id"]


def stream(server, method, params, client="hospital"):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    with httpx.stream("POST", server.url + "/", json=body, headers=server.headers(client), timeout=15) as r:
        text = "".join(r.iter_text())
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")], text


# ---------------- one run per message ----------------

def test_resending_a_message_returns_the_same_task(server, skills):
    first, again = server.send(message_id="m-1"), server.send(message_id="m-1")
    assert task_id(first) == task_id(again) and state(again) == "TASK_STATE_COMPLETED"
    assert len(skills.calls) == 1


def test_resending_over_a_stream_returns_the_same_task(server, skills):
    first = server.send(message_id="m-1")
    events, _ = stream(server, "SendStreamingMessage", {"message": message(message_id="m-1")})
    assert [e["result"]["task"]["id"] for e in events] == [task_id(first)]
    assert len(skills.calls) == 1


def test_same_message_id_with_other_content_is_refused(server, skills):
    server.send(message_id="m-1")
    r = server.send(message_id="m-1", data={"skill": "glucose-report", "patient": PATIENT_A, "hours": 3})
    assert r.json()["error"]["code"] == -32602 and len(skills.calls) == 1


def test_concurrent_resends_run_once(server, skills):
    skills.block = True
    with ThreadPoolExecutor(10) as pool:
        replies = list(pool.map(lambda _: server.send(message_id="m-1", configuration=NOW), range(10)))
    skills.release.set()
    assert all("result" in r.json() for r in replies), [r.json() for r in replies]
    ids = {task_id(r) for r in replies}
    assert len(ids) == 1, [r.json() for r in replies]
    wait_for_state(server, ids.pop(), "TASK_STATE_COMPLETED")
    assert len(skills.calls) == 1
    assert server.rpc("ListTasks", {}).json()["result"]["totalSize"] == 1


def test_message_ids_are_private_to_each_client(server, skills):
    from .conftest import PATIENT_B

    a = server.send(message_id="m-1")
    b = server.send(PATIENT_B, client="other", message_id="m-1")
    assert task_id(a) != task_id(b) and len(skills.calls) == 2


def test_open_task_cap(make_server, skills):
    server = make_server(max_open_tasks=2)
    skills.block = True
    first = [server.send(message_id=f"m-{i}", configuration=NOW) for i in range(2)]
    refused = server.send(message_id="m-3", configuration=NOW)
    assert refused.json()["error"]["code"] == -32004, refused.json()
    assert task_id(server.send(message_id="m-0", configuration=NOW)) == task_id(first[0]), "resend still answered"
    skills.release.set()
    for r in first:
        wait_for_state(server, task_id(r), "TASK_STATE_COMPLETED")
    assert state(server.send(message_id="m-3")) == "TASK_STATE_COMPLETED", "a refused id can be used later"


# ---------------- owner only ----------------

@pytest.mark.parametrize("method", ["GetTask", "CancelTask", "SubscribeToTask"])
def test_another_clients_task_is_indistinguishable_from_a_missing_one(server, skills, method):
    skills.block = True
    mine = task_id(server.send(configuration=NOW))

    def ask(tid):
        if method == "SubscribeToTask":
            events, text = stream(server, method, {"id": tid}, client="other")
            return (events[0] if events else json.loads(text))["error"]
        return server.rpc(method, {"id": tid}, client="other").json()["error"]

    theirs, missing = ask(mine), ask("00000000-0000-0000-0000-000000000000")
    assert theirs == missing and theirs["code"] == -32001
    assert state(server.rpc("GetTask", {"id": mine})) in ("TASK_STATE_SUBMITTED", "TASK_STATE_WORKING")


def test_list_shows_only_own_tasks(server):
    mine = task_id(server.send())
    assert [t["id"] for t in server.rpc("ListTasks", {}).json()["result"]["tasks"]] == [mine]
    assert server.rpc("ListTasks", {}, client="other").json()["result"]["totalSize"] == 0


# ---------------- states ----------------

def test_cancel_a_running_task(server, skills):
    skills.block = True
    tid = task_id(server.send(configuration=NOW))
    wait_for_state(server, tid, "TASK_STATE_WORKING")
    r = server.rpc("CancelTask", {"id": tid})
    assert state(r) == "TASK_STATE_CANCELED", r.json()
    skills.release.set()
    time.sleep(0.2)
    assert state(server.rpc("GetTask", {"id": tid})) == "TASK_STATE_CANCELED"
    assert not server.rpc("GetTask", {"id": tid}).json()["result"].get("artifacts")


def test_terminal_tasks_accept_nothing(server):
    tid = task_id(server.send())
    assert server.rpc("CancelTask", {"id": tid}).json()["error"]["code"] == -32002


def history_texts(task):
    return [p for m in task.get("history", []) for p in m["parts"] if m["role"] == "ROLE_AGENT"]


def status_text(task):
    return task["status"]["message"]["parts"][0]["text"]


@pytest.mark.parametrize("failure,code", [
    (TaskFailure("stale_data"), "stale_data"),
    (TaskFailure(MARKER), "internal_error"),
    (RuntimeError(MARKER), "internal_error"),
    (ValueError(MARKER), "internal_error"),
], ids=["known-code", "unknown-code", "runtime-error", "value-error"])
def test_failures_become_fixed_codes(server, skills, failure, code):
    skills.fail_with = failure
    task = server.send().json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_FAILED" and status_text(task) == code
    assert MARKER not in json.dumps(server.rpc("GetTask", {"id": task["id"]}).json())


def test_slow_skills_time_out(make_server, skills):
    server = make_server(task_timeout=0.2)
    skills.block = True
    task = server.send().json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_FAILED" and status_text(task) == "timeout"


def test_history_holds_only_the_request_and_fixed_strings(server):
    task = server.send().json()["result"]["task"]
    stored = server.rpc("GetTask", {"id": task["id"]}).json()["result"]
    assert stored["history"][0]["parts"][0]["data"] == {"skill": "forecast", "patient": PATIENT_A}
    assert all(p["text"] in ("running", "completed") for p in history_texts(stored))


def test_tasks_left_running_by_a_crash_fail_and_never_rerun(make_server, skills, tmp_path):
    first = make_server()
    skills.block = True
    tid = task_id(first.send(message_id="m-1", configuration=NOW))
    wait_for_state(first, tid, "TASK_STATE_WORKING")
    second = make_server()  # same database, while the first never finished: what a restart finds
    task = second.rpc("GetTask", {"id": tid}).json()["result"]
    assert task["status"]["state"] == "TASK_STATE_FAILED" and status_text(task) == "interrupted"
    assert task_id(second.send(message_id="m-1")) == tid
    skills.release.set()
    time.sleep(0.2)
    assert state(second.rpc("GetTask", {"id": tid})) == "TASK_STATE_FAILED", "the old run cannot overwrite it"
    assert len(skills.calls) == 1


# ---------------- a real A2A client ----------------

@pytest.mark.parametrize("streaming", [False, True])
def test_the_official_client_works(server, streaming):
    import asyncio

    async def run():
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {server.token()}"}, timeout=15) as http:
            client = await ClientFactory(ClientConfig(httpx_client=http, streaming=streaming)).create_from_url(
                server.url)
            request = ParseDict({"message": message()}, a2a_pb2.SendMessageRequest())
            return [event async for event in client.send_message(request)]

    events = asyncio.run(run())
    if streaming:
        seen = [e.status_update.status.state for e in events if e.HasField("status_update")]
        assert seen[-1] == a2a_pb2.TASK_STATE_COMPLETED and any(e.HasField("artifact_update") for e in events)
    else:
        assert events[-1].task.status.state == a2a_pb2.TASK_STATE_COMPLETED


# ---------------- nothing leaks ----------------

class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))  # includes the traceback, if any


@pytest.fixture
def logs():
    capture, root = Capture(), logging.getLogger()
    old = root.level
    root.addHandler(capture)
    root.setLevel(logging.DEBUG)
    yield capture
    root.removeHandler(capture)
    root.setLevel(old)


def test_no_token_request_or_exception_text_in_logs(server, skills, logs):
    token = server.token()
    skills.fail_with = RuntimeError(MARKER)
    replies = [server.rpc("SendMessage", {"message": message()}, headers=server.headers(token=token)).text,
               server.rpc("SendMessage", {"message": {"messageId": MARKER}}).text,
               server.post(b'{"' + MARKER.encode()).text,
               stream(server, "SendStreamingMessage", {"message": message()})[1]]
    everything = "\n".join(logs.lines)
    assert token not in everything and MARKER not in everything and PATIENT_A not in everything
    assert all(MARKER not in text for text in replies)


@pytest.mark.parametrize("method,params", [
    ("GetTask", {"id": "x"}), ("ListTasks", {}), ("CancelTask", {"id": "x"}), ("SendMessage", {"message": message()}),
    ("SendStreamingMessage", {"message": message()}), ("SubscribeToTask", {"id": "x"}),
])
def test_internal_errors_say_nothing(server, logs, monkeypatch, method, params):
    async def broken(*a, **kw):
        raise RuntimeError(MARKER)

    for name in ("get", "list", "save"):
        monkeypatch.setattr(VersionedDatabaseTaskStore, name, broken)
    r = server.rpc(method, params)
    assert MARKER not in r.text and "RuntimeError" not in r.text, r.text
    assert MARKER not in "\n".join(logs.lines)


# ---------------- audit ----------------

def test_every_operation_is_audited_without_values(server, skills):
    tid = task_id(server.send())
    server.rpc("GetTask", {"id": tid})
    server.rpc("ListTasks", {})
    server.rpc("CancelTask", {"id": tid})
    server.send("gp-" + "b" * 24)
    rows = server.audit()
    assert all(r["client_id"] == "hospital" for r in rows)
    sent = next(r for r in rows if r["action"] == "SendMessage" and r["outcome"] == "success")
    assert (sent["patient"], sent["detail"]["skill"], sent["detail"]["task_id"]) == (PATIENT_A, "forecast", tid)
    finished = next(r for r in rows if r["action"] == "task_finished")
    assert finished["detail"] == {"task_id": tid, "skill": "forecast", "state": "completed"}
    assert {r["action"] for r in rows} >= {"SendMessage", "GetTask", "ListTasks", "CancelTask", "task_finished"}
    assert rows[-1]["outcome"] == "denied" and rows[-1]["patient"] == "gp-" + "b" * 24
    assert any(r["action"] == "CancelTask" and r["outcome"] == "error" for r in rows)
    assert "artifacts" not in server.audit_path.read_text()
    assert verify_chain(str(server.audit_path)) == (True, None)


def test_nothing_happens_if_the_audit_cannot_be_written(server, skills, monkeypatch):
    def broken(self, **kw):
        raise OSError(MARKER)

    monkeypatch.setattr(AuditLogger, "record", broken)
    r = server.send(message_id="m-1")
    assert r.json()["error"]["code"] == -32603 and MARKER not in r.text
    assert skills.calls == []
    monkeypatch.undo()
    assert server.rpc("ListTasks", {}).json()["result"]["totalSize"] == 0
    assert state(server.send(message_id="m-1")) == "TASK_STATE_COMPLETED"


def test_audit_never_goes_to_the_facade_database(make_server, monkeypatch):
    monkeypatch.setenv("PG_HOST", "db.invalid")
    server = make_server()
    assert server.app.state.audit._pg_dsn in (None, {})


@pytest.mark.parametrize("method,params", [
    ("ListTasks", {"pageToken": MARKER}),                      # the library echoes the token in its message
    ("SubscribeToTask", None),                                 # ...and the task id and state for a finished task
])
def test_library_error_messages_are_replaced(server, method, params):
    tid = task_id(server.send())
    r = server.rpc(method, params or {"id": tid})
    error = r.json()["error"]
    assert set(error) == {"code", "message"} and error["message"] == MESSAGES[error["code"]], r.text
    assert MARKER not in r.text and tid not in r.text


def test_the_library_never_sees_the_callers_headers(server, monkeypatch):
    seen = []
    real = SafeExecutor.execute

    async def spy(self, context, queue):
        seen.append(context.call_context.state)
        await real(self, context, queue)

    monkeypatch.setattr(SafeExecutor, "execute", spy)
    headers = {**server.headers(), "Cookie": "session=" + MARKER}
    r = server.rpc("SendMessage", {"message": message()}, headers=headers)
    assert state(r) == "TASK_STATE_COMPLETED"
    assert seen[0]["headers"] == {"a2a-version": "1.0"}
    assert "Bearer" not in str(seen[0]) and MARKER not in str(seen[0])


def test_no_result_leaves_without_its_audit_record(server, monkeypatch):
    real = AuditLogger.record

    def broken_at_the_end(self, **kw):
        if kw["action"] == "task_finished":
            raise OSError(MARKER)
        return real(self, **kw)

    monkeypatch.setattr(AuditLogger, "record", broken_at_the_end)
    r = server.send()
    assert state(r) == "TASK_STATE_FAILED" and MARKER not in r.text
    task = r.json()["result"]["task"]
    assert task["status"]["message"]["parts"][0]["text"] == "internal_error" and not task.get("artifacts")


@pytest.mark.parametrize("name", ["uvicorn.error", "asyncio"])
def test_server_error_logs_lose_their_details(server, name):
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(self.format(record))

    logger, handler = logging.getLogger(name), Capture()
    logger.addHandler(handler)
    try:
        try:
            raise RuntimeError(MARKER)
        except RuntimeError:
            logger.error("request failed: %s", MARKER, exc_info=True)
    finally:
        logger.removeHandler(handler)
    assert seen == [f"{name}: error (details withheld)"]
