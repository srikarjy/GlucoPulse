"""Who gets in, and which requests are accepted (docs/A2A_DESIGN.md sections 3.1, 4, 5.1)."""
import json
import time

import jwt
import pytest
from a2a.server.cluster.database_task_store import VersionedDatabaseTaskStore

from agents.a2a import auth
from agents.a2a.app import check_bind

from .conftest import PATIENT_A, PATIENT_B, SECRET, UNKNOWN, message, state

OPERATIONS = ["SendMessage", "SendStreamingMessage", "GetTask", "ListTasks", "CancelTask", "SubscribeToTask",
              "CreateTaskPushNotificationConfig", "GetExtendedAgentCard"]


def error(response):
    body = response.json()
    assert "result" not in body, body
    return body["error"]


# ---------------- agent card ----------------

def test_agent_card_is_public_and_names_no_patient(server):
    import httpx

    card = httpx.get(server.url + "/.well-known/agent-card.json").json()
    assert card["capabilities"].get("streaming") is True
    assert not card["capabilities"].get("pushNotifications")
    assert not card["capabilities"].get("extendedAgentCard")
    assert [(i["protocolBinding"], i["protocolVersion"]) for i in card["supportedInterfaces"]] == [("JSONRPC", "1.0")]
    assert {s["id"] for s in card["skills"]} == {"forecast", "glucose-report"}
    assert card["securitySchemes"]
    text = json.dumps(card)
    assert "gp-" not in text and "synthetic" in text.lower() and "dosing" in text.lower()


def test_agent_card_offers_only_skills_that_exist(make_server):
    import httpx

    server = make_server(with_skills=None)
    assert not httpx.get(server.url + "/.well-known/agent-card.json").json().get("skills")
    assert error(server.send())["code"] == -32602


# ---------------- authentication ----------------

@pytest.fixture
def store_reads(monkeypatch):
    calls = []
    for name in ("get", "list", "save"):
        real = getattr(VersionedDatabaseTaskStore, name)

        def spy(self, *a, _real=real, _name=name, **kw):
            calls.append(_name)
            return _real(self, *a, **kw)

        monkeypatch.setattr(VersionedDatabaseTaskStore, name, spy)
    return calls


@pytest.mark.parametrize("method", OPERATIONS)
def test_every_operation_needs_a_token_before_the_store_is_touched(server, store_reads, method):
    store_reads.clear()
    r = server.rpc(method, {"id": "x", "message": message()}, headers={"A2A-Version": "1.0"})
    assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Bearer")
    assert store_reads == []
    assert server.audit()[-1]["outcome"] == "denied"


def _claims(server, **over):
    now = int(time.time())
    return {"iss": server.auth.issuer, "aud": server.url, "sub": "hospital", "azp": "hospital",
            "scope": "forecast:run", "iat": now, "exp": now + 300, **over}


@pytest.mark.parametrize("make", [
    lambda s: jwt.encode(_claims(s, aud="glucopulse-fhir"), SECRET, algorithm="HS256"),
    lambda s: jwt.encode(_claims(s, iss="someone-else"), SECRET, algorithm="HS256"),
    lambda s: jwt.encode(_claims(s, exp=int(time.time()) - 120, iat=int(time.time()) - 400), SECRET, algorithm="HS256"),
    lambda s: jwt.encode(_claims(s, exp=int(time.time()) + 3600), SECRET, algorithm="HS256"),
    lambda s: jwt.encode(_claims(s), "w" * 40, algorithm="HS256"),
    lambda s: jwt.encode(_claims(s), None, algorithm="none"),
    lambda s: jwt.encode({k: v for k, v in _claims(s).items() if k != "azp"}, SECRET, algorithm="HS256"),
    lambda s: jwt.encode(_claims(s, azp=""), SECRET, algorithm="HS256"),
    lambda s: "not-a-token",
], ids=["audience", "issuer", "expired", "too-long", "signature", "alg-none", "no-client", "empty-client", "garbage"])
def test_bad_tokens_are_refused_alike(server, make):
    r = server.rpc("ListTasks", {}, headers=server.headers(token=make(server)))
    assert r.status_code == 401 and r.json() == {"error": "invalid_token"}


def test_jwks_mode_accepts_rs256_and_rejects_shared_secret_tokens():
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    settings = auth.Settings(mode="jwks", audience="https://a2a.test", issuer="https://idp.test/",
                             jwks_url="https://idp.test/jwks")
    verifier = auth.Verifier(settings, signing_key=lambda token: key.public_key())
    now = int(time.time())
    claims = {"iss": settings.issuer, "aud": settings.audience, "sub": "x", "azp": "hospital",
              "scope": "forecast:run", "iat": now, "exp": now + 300}
    caller = verifier.verify(jwt.encode(claims, key, algorithm="RS256"))
    assert caller.client_id == "hospital" and caller.scopes == {"forecast:run"}
    with pytest.raises(auth.InvalidToken):
        verifier.verify(jwt.encode(claims, SECRET, algorithm="HS256"))


def test_dev_mode_only_binds_to_localhost():
    dev = auth.Settings(mode="dev", audience="http://127.0.0.1:1", issuer="d", dev_secret=SECRET)
    check_bind(dev, "127.0.0.1")
    with pytest.raises(RuntimeError):
        check_bind(dev, "0.0.0.0")


@pytest.mark.parametrize("env", [
    {},                                                                   # nothing configured
    {"GLUCOPULSE_A2A_AUTH_MODE": "dev", "GLUCOPULSE_A2A_DEV_SECRET": "short"},
    {"GLUCOPULSE_A2A_AUTH_MODE": "jwks"},
    {"GLUCOPULSE_A2A_AUTH_MODE": "jwks", "GLUCOPULSE_A2A_ISSUER": "https://i/",
     "GLUCOPULSE_A2A_JWKS_URL": "https://i/jwks", "GLUCOPULSE_A2A_PUBLIC_URL": "http://insecure"},
])
def test_missing_or_weak_auth_configuration_refuses_to_start(monkeypatch, env):
    for key in ("MODE", ):
        monkeypatch.delenv(f"GLUCOPULSE_A2A_AUTH_{key}", raising=False)
    for key in ("DEV_SECRET", "ISSUER", "JWKS_URL", "PUBLIC_URL"):
        monkeypatch.delenv(f"GLUCOPULSE_A2A_{key}", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError):
        auth.Settings.from_env()


# ---------------- grants ----------------

def test_granted_request_runs_once(server, skills):
    r = server.send()
    assert state(r) == "TASK_STATE_COMPLETED", r.json()
    (call,) = skills.calls
    assert (call.caller, call.skill, call.patient) == ("hospital", "forecast", PATIENT_A)
    assert r.json()["result"]["task"]["artifacts"][0]["parts"][0]["data"]["patient"] == PATIENT_A


def test_ungranted_and_unknown_patients_look_the_same(server, skills):
    other, unknown = error(server.send(PATIENT_B)), error(server.send(UNKNOWN))
    assert other == unknown and other["code"] == -32602
    assert skills.calls == []
    assert server.rpc("ListTasks", {}).json()["result"]["totalSize"] == 0


def test_token_scope_narrows_a_grant(server, skills):
    token = server.token(scopes="report:request")
    r = server.rpc("SendMessage", {"message": message()}, headers=server.headers(token=token))
    assert error(r)["code"] == -32602 and skills.calls == []


def test_token_scope_cannot_widen_a_grant(server, skills):
    data = {"skill": "glucose-report", "patient": PATIENT_B, "hours": 24}
    assert error(server.send(client="other", data=data))["code"] == -32602
    assert skills.calls == []


def test_report_hours_reach_the_skill(server, skills):
    r = server.send(data={"skill": "glucose-report", "patient": PATIENT_A, "hours": 24})
    assert state(r) == "TASK_STATE_COMPLETED", r.json()
    assert skills.calls[0].hours == 24


# ---------------- strict request schema ----------------

GOOD = {"skill": "forecast", "patient": PATIENT_A}
BAD_PARAMS = {
    "text part": {"message": {**message(), "parts": [{"text": "forecast for " + PATIENT_A}]}},
    "url part": {"message": {**message(), "parts": [{"url": "http://169.254.169.254/"}]}},
    "raw part": {"message": {**message(), "parts": [{"raw": "aGk="}]}},
    "two parts": {"message": {**message(), "parts": [{"data": GOOD}, {"data": GOOD}]}},
    "data plus text": {"message": {**message(), "parts": [{"data": GOOD, "text": "x"}]}},
    "no parts": {"message": {**message(), "parts": []}},
    "taskId": {"message": message(taskId="t-1")},
    "task_id": {"message": message(task_id="t-1")},
    "message_id": {"message": {**message(), "message_id": "m-2"}},
    "referenceTaskIds": {"message": message(referenceTaskIds=["t-1"])},
    "message metadata": {"message": message(metadata={"patient": PATIENT_B})},
    "agent role": {"message": {**message(), "role": "ROLE_AGENT"}},
    "no messageId": {"message": {"role": "ROLE_USER", "parts": [{"data": GOOD}]}},
    "long messageId": {"message": message(message_id="m" * 200)},
    "unknown field": {"message": message(), "patient": PATIENT_B},
    "params metadata": {"message": message(), "metadata": {}},
    "tenant": {"message": message(), "tenant": "other"},
    "push config": {"message": message(),
                    "configuration": {"taskPushNotificationConfig": {"url": "http://127.0.0.1/hook"}}},
    "push config snake": {"message": message(),
                          "configuration": {"task_push_notification_config": {"url": "http://127.0.0.1/hook"}}},
    "unknown configuration": {"message": message(), "configuration": {"blocking": True}},
    "unknown skill": {"message": message(data={**GOOD, "skill": "recent-alerts"})},
    "extra data field": {"message": message(data={**GOOD, "readings": [120]})},
    "bad patient": {"message": message(data={**GOOD, "patient": "1"})},
    "patient list": {"message": message(data={**GOOD, "patient": [PATIENT_A, PATIENT_B]})},
    "hours on forecast": {"message": message(data={**GOOD, "hours": 4})},
    "report without hours": {"message": message(data={"skill": "glucose-report", "patient": PATIENT_A})},
    **{f"hours {h!r}": {"message": message(data={"skill": "glucose-report", "patient": PATIENT_A, "hours": h})}
       for h in (0, 73, 1.5, "24", True)},
}


@pytest.mark.parametrize("params", BAD_PARAMS.values(), ids=BAD_PARAMS.keys())
def test_anything_outside_the_schema_is_refused(server, skills, params):
    for method in ("SendMessage", "SendStreamingMessage"):
        assert error(server.rpc(method, params))["code"] == -32602
    assert skills.calls == []
    assert server.rpc("ListTasks", {}).json()["result"]["totalSize"] == 0
    assert server.audit()[-2]["outcome"] == "denied"


@pytest.mark.parametrize("method,params", [
    ("GetTask", {"id": "x", "task_id": "y"}),
    ("GetTask", {}),
    ("GetTask", {"id": "x", "tenant": "t"}),
    ("ListTasks", {"owner": "hospital"}),
    ("CancelTask", {"id": "x", "metadata": {}}),
    ("SubscribeToTask", {"id": ["x"]}),
])
def test_task_operations_are_strict_too(server, method, params):
    assert error(server.rpc(method, params))["code"] == -32602


@pytest.mark.parametrize("body,code", [
    (b"{not json", -32700),
    (b'{"jsonrpc":"2.0","id":1,"method":"ListTasks","params":{},"params":{}}', -32700),
    (b'{"jsonrpc":"2.0","id":1,"method":"ListTasks","params":{"pageSize":NaN}}', -32700),
    (b"[" + b'{"jsonrpc":"2.0","id":1,"method":"ListTasks","params":{}}' + b"]", -32600),
    (b'{"jsonrpc":"1.0","id":1,"method":"ListTasks","params":{}}', -32600),
    (b'{"jsonrpc":"2.0","id":1,"method":"ListTasks","params":{},"extra":1}', -32600),
    (b'{"jsonrpc":"2.0","id":1,"method":"message/send","params":{}}', -32601),
    # Python releases differ in how deep they parse: refused as unparsable, or as an array instead of a request.
    (b"[" * 5000 + b"]" * 5000, (-32700, -32600)),
], ids=["syntax", "duplicate-key", "nan", "batch", "version", "extra", "method", "deep"])
def test_malformed_envelopes(server, body, code):
    assert error(server.post(body))["code"] in (code if isinstance(code, tuple) else (code,))


@pytest.mark.parametrize("method,params", [
    ("CreateTaskPushNotificationConfig", {"taskId": "x", "url": "http://127.0.0.1/hook"}),
    ("GetTaskPushNotificationConfig", {"taskId": "x", "id": "y"}),
    ("ListTaskPushNotificationConfigs", {"taskId": "x"}),
    ("DeleteTaskPushNotificationConfig", {"taskId": "x", "id": "y"}),
])
def test_push_notifications_are_not_supported(server, method, params):
    assert error(server.rpc(method, params))["code"] == -32003


def test_extended_card_is_not_supported(server):
    assert error(server.rpc("GetExtendedAgentCard", {}))["code"] == -32004


@pytest.mark.parametrize("version", [None, "", "0.3", "1.1", "2.0"])
def test_only_protocol_1_0(server, skills, version):
    r = server.rpc("SendMessage", {"message": message()}, headers=server.headers(version=version))
    assert error(r)["code"] == -32009 and skills.calls == []


def test_oversized_bodies_are_refused(server, skills):
    big = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage",
           "params": {"message": message(data={**GOOD, "pad": "x" * 17000})}}
    assert server.post(big).status_code == 413

    def chunks():  # no Content-Length: the cap must count what actually arrives
        for _ in range(40):
            yield b"x" * 1024

    assert server.post(chunks()).status_code == 413
    assert skills.calls == []


def test_rate_limit_is_per_client(make_server):
    server = make_server(rate_limit=3)
    codes = [server.rpc("ListTasks", {}).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    assert server.rpc("ListTasks", {}, client="other").status_code == 200


def test_failed_logins_are_rate_limited_too(make_server):
    server = make_server(rate_limit=3)
    codes = [server.rpc("ListTasks", {}, headers={"Authorization": "Bearer nope"}).status_code for _ in range(5)]
    assert codes == [401, 401, 401, 429, 429]
    assert server.rpc("ListTasks", {}).status_code == 200, "bad tokens must not lock out a real client"


def test_only_the_card_and_the_rpc_endpoint_exist(server):
    import httpx

    for path in ("/docs", "/openapi.json", "/tasks", "/.well-known/agent.json"):
        assert httpx.get(server.url + path, headers=server.headers()).status_code == 404
