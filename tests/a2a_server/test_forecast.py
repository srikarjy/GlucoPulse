"""
The forecast skill (design sections 4.2 to 4.4 and 5.2): the real A2A server and the real token issuer, with a stub
in place of the FHIR facade (this venv cannot import the model). The facade's own guarantees are tested in
tests/healthcare.
"""
import asyncio
import copy
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import jwt
import pytest
import uvicorn
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from agents.a2a.forecast import SUMMARY, ForecastSkill, skills_from_env
from agents.a2a.grants import Grants
from agents.hospital_sim.client import request_forecast
from agents.token_issuer.app import IssuerConfig, build_app

from .conftest import GRANTS, PATIENT_A, PATIENT_B, Server, free_port

ISSUER_SECRET = "a2a-to-issuer-secret-0123456789abcdef"
MARKER = "MARKER-glucose-187-do-not-leak"
LAST = "2026-11-30T10:00:00Z"
TAG = "urn:glucopulse:tag"
HTEST = {"system": "http://terminology.hl7.org/CodeSystem/v3-ActReason", "code": "HTEST"}


def observation(minutes, patient=PATIENT_A, value=121.5):
    return {"resourceType": "Observation", "id": f"f{minutes}", "status": "preliminary",
            "method": {"text": "TFT forecast, T+30 min"},
            "meta": {"tag": [{"system": TAG, "code": "model-forecast"}], "security": [HTEST]},
            "subject": {"reference": f"Patient/{patient}"}, "effectiveDateTime": f"2026-11-30T10:{minutes}:00Z",
            "valueQuantity": {"value": value, "unit": "mg/dL"}}


def good_bundle():
    resources = [observation("30"), {**observation("30"), "id": "f60", "effectiveDateTime": "2026-11-30T11:00:00Z"},
                 {"resourceType": "Device", "id": "d", "meta": {"security": [HTEST]}},
                 {"resourceType": "Provenance", "id": "p", "meta": {"security": [HTEST]},
                  "entity": [{"role": "source", "what": {"display": "12 consecutive CGM readings"}}]}]
    return {"resourceType": "Bundle", "type": "collection", "entry": [{"resource": r} for r in resources]}


class Facade:
    """Answers $forecast with whatever the test sets, and records what it was sent."""

    def __init__(self):
        self.status, self.body, self.headers, self.requests = 200, good_bundle(), {}, []
        facade = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", 0))
                facade.requests.append((self.path, dict(self.headers), self.rfile.read(length)))
                raw = facade.body if isinstance(facade.body, bytes) else json.dumps(facade.body).encode()
                self.send_response(facade.status)
                for name, value in facade.headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def facade():
    f = Facade()
    yield f
    f.server.shutdown()
    f.server.server_close()


@pytest.fixture(scope="module")
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture
def issuer(tmp_path, signing_key):
    pem = signing_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()).decode()
    allowed = tmp_path / "issuer-patients.json"
    allowed.write_text(json.dumps({"patients": [PATIENT_A]}))
    port = free_port()
    config = IssuerConfig(private_key_pem=pem, issuer=f"http://127.0.0.1:{port}", client_secret=ISSUER_SECRET,
                          patients_path=str(allowed), audit_path=str(tmp_path / "issuer-audit.jsonl"))
    server = uvicorn.Server(uvicorn.Config(build_app(config), host="127.0.0.1", port=port, log_config=None))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        assert thread.is_alive() and time.time() < deadline
        time.sleep(0.01)
    yield config.issuer, tmp_path / "issuer-audit.jsonl"
    server.should_exit = True
    thread.join(10)


class Skills:
    def __init__(self, skill):
        self.skill = skill

    def handlers(self):
        return {"forecast": self.skill}


@pytest.fixture
def start(tmp_path, facade, issuer):
    started = []

    def make(populations=None, facade_url=None, issuer_url=None):
        doc = copy.deepcopy(GRANTS)
        doc["patients"].update(populations or {})
        skill = ForecastSkill(Grants.parse(doc), facade_url=facade_url or facade.url,
                              issuer_url=issuer_url or issuer[0], issuer_secret=ISSUER_SECRET)
        server = Server(tmp_path, Skills(skill)).start()
        started.append(server)
        return server

    yield make
    for server in started:
        server.stop()


def ask(server, client="hospital", patient=PATIENT_A):
    return server.send(patient, client).json()["result"]["task"]


def failed_with(task):
    assert task["status"]["state"] == "TASK_STATE_FAILED" and not task.get("artifacts"), task
    return task["status"]["message"]["parts"][0]["text"]


def test_a_forecast_comes_back_as_the_bundle_and_a_fixed_summary(start, facade):
    task = ask(start())
    assert task["status"]["state"] == "TASK_STATE_COMPLETED", task
    [artifact] = task["artifacts"]
    data, text = artifact["parts"]
    assert data["mediaType"] == "application/fhir+json" and data["data"] == good_bundle()
    assert text["text"] == SUMMARY.format(last=LAST)
    for words in ("not for dosing", "type 1 diabetes", "automated insulin delivery", "unknown", "carbohydrate"):
        assert words in text["text"]


def test_the_facade_gets_a_token_for_this_task_and_never_the_callers(start, facade, signing_key):
    server = start()
    caller_token = server.token()
    task = server.rpc("SendMessage", {"message": {"messageId": "m-1", "role": "ROLE_USER", "parts": [
        {"data": {"skill": "forecast", "patient": PATIENT_A}}]}},
        headers=server.headers(token=caller_token)).json()["result"]["task"]
    [(path, headers, body)] = facade.requests
    assert path == f"/fhir/Patient/{PATIENT_A}/$forecast" and body == b"", "the facade supplies the readings"
    token = headers["Authorization"].removeprefix("Bearer ")
    claims = jwt.decode(token, signing_key.public_key(), algorithms=["RS256"], audience="glucopulse-fhir")
    assert (claims["patient"], claims["a2a_task"], claims["a2a_caller"]) == (PATIENT_A, task["id"], "hospital")
    assert claims["scope"] == "patient/Observation.read"
    assert caller_token not in json.dumps([path, headers])


def test_no_token_or_secret_reaches_a_log_a_task_or_the_audit(start, facade, issuer):
    seen = []

    class Capture(logging.Handler):
        def emit(self, record):
            seen.append(self.format(record))

    server = start()
    root, handler = logging.getLogger(), Capture(level=logging.DEBUG)
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        task = ask(server)
        stored = server.rpc("GetTask", {"id": task["id"]}).json()
    finally:
        root.removeHandler(handler)
        root.setLevel(level)
    token = facade.requests[0][1]["Authorization"].removeprefix("Bearer ")
    everything = "\n".join(seen) + json.dumps(stored) + server.audit_path.read_text() + issuer[1].read_text()
    server_logs = "\n".join(line for line in seen if "HTTP Request: POST " + server.url not in line)
    assert token not in everything and ISSUER_SECRET not in everything
    assert PATIENT_A not in server_logs, "request lines would carry the patient id"


def test_another_population_is_refused_before_any_request(start, facade, issuer):
    task = ask(start(populations={PATIENT_A: "non-insulin"}))
    assert failed_with(task) == "unsupported_population"
    assert facade.requests == [] and not issuer[1].exists()


def outcome(reason=None):
    issue = {"severity": "error", "code": "business-rule", "diagnostics": MARKER}
    if reason:
        issue["details"] = {"coding": [{"system": TAG, "code": reason}]}
    return {"resourceType": "OperationOutcome", "issue": [issue]}


@pytest.mark.parametrize("status,body,code", [
    (422, outcome("stale-data"), "stale_data"),
    (422, outcome("incomplete-data"), "incomplete_data"),
    (422, outcome("implausible-data"), "incomplete_data"),
    (404, outcome(), "incomplete_data"),               # granted here, but the facade holds nothing for them
    (422, outcome(), "internal_error"),
    (422, outcome("something-new"), "internal_error"),
    (422, MARKER.encode(), "internal_error"),
    (422, {"issue": MARKER}, "internal_error"),
    (400, outcome(), "internal_error"),
    (401, outcome(), "internal_error"),
    (403, outcome(), "internal_error"),
    (500, outcome(), "upstream_unavailable"),
    (503, MARKER.encode(), "upstream_unavailable"),
    (201, good_bundle(), "internal_error"),
])
def test_every_facade_answer_becomes_a_fixed_code(start, facade, status, body, code):
    facade.status, facade.body = status, body
    server = start()
    task = ask(server)
    assert failed_with(task) == code
    assert MARKER not in json.dumps(task) and MARKER not in server.audit_path.read_text()


def test_redirects_are_not_followed(start, facade):
    other = Facade()
    try:
        facade.status, facade.headers = 307, {"Location": other.url + "/elsewhere"}
        assert failed_with(ask(start())) == "upstream_unavailable"
        assert other.requests == [], "the token must not follow a redirect"
    finally:
        other.server.shutdown()
        other.server.server_close()


@pytest.mark.parametrize("which", ["facade_url", "issuer_url"])
def test_an_unreachable_service_is_upstream_unavailable(start, which):
    assert failed_with(ask(start(**{which: f"http://127.0.0.1:{free_port()}"}))) == "upstream_unavailable"


def test_a_patient_the_issuer_does_not_allow_gets_nothing(start, facade):
    assert failed_with(ask(start(), client="other", patient=PATIENT_B)) == "upstream_unavailable"
    assert facade.requests == []


def broken(change):
    bundle = good_bundle()
    change(bundle, [e["resource"] for e in bundle["entry"]])
    return bundle


@pytest.mark.parametrize("body", [
    b"not json " + MARKER.encode(),
    [],
    {"resourceType": "OperationOutcome"},
    broken(lambda b, r: r[1]["subject"].update(reference=f"Patient/{PATIENT_B}")),
    broken(lambda b, r: r[0].pop("subject")),
    broken(lambda b, r: r[0]["meta"].pop("tag")),                    # could pass for a measurement
    broken(lambda b, r: r[2]["meta"].pop("security")),               # not marked as test data
    broken(lambda b, r: r[1]["meta"].update(security=[])),
    broken(lambda b, r: b["entry"].pop(0)),                          # one horizon
    broken(lambda b, r: r[1].update(effectiveDateTime="2026-11-30T12:00:00Z")),
    broken(lambda b, r: r[0].update(effectiveDateTime=MARKER)),
    broken(lambda b, r: r[0].update(status="final")),
    broken(lambda b, r: r[0].update(method={"text": "TFT forecast, T+60 min"})),  # the stated time would be wrong
    broken(lambda b, r: b["entry"].pop(3)),                          # no provenance
    broken(lambda b, r: r[3].pop("entity")),                         # input window not recorded
    broken(lambda b, r: b["entry"].append({"resource": {"resourceType": "Patient", "meta": {"security": [HTEST]}}})),
    broken(lambda b, r: b.update(padding="x" * 300_000)),
], ids=["text", "list", "wrong-type", "other-patient", "no-subject", "untagged", "device-unmarked",
        "forecast-unmarked", "one-horizon", "wrong-spacing", "bad-time", "final", "wrong-horizon", "no-provenance", "no-input-window", "extra-resource",
        "oversize"])
def test_a_bundle_that_is_not_what_was_asked_for_is_not_passed_on(start, facade, body):
    facade.body = body
    server = start()
    task = ask(server)
    assert failed_with(task) == "internal_error"
    assert MARKER not in json.dumps(task)


# ---------------- configuration ----------------

ENV = {"GLUCOPULSE_A2A_FACADE_URL": "http://127.0.0.1:8000",
       "GLUCOPULSE_A2A_TOKEN_ISSUER_URL": "http://127.0.0.1:8781",
       "GLUCOPULSE_A2A_TOKEN_ISSUER_SECRET": ISSUER_SECRET}


def configure(monkeypatch, **changes):
    for name, value in {**ENV, **changes}.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    return skills_from_env(Grants.parse(GRANTS))


def test_no_settings_means_no_skill(monkeypatch):
    assert configure(monkeypatch, **dict.fromkeys(ENV)) == {}


def test_full_settings_offer_the_forecast(monkeypatch):
    assert list(configure(monkeypatch)) == ["forecast"]
    assert list(configure(monkeypatch, GLUCOPULSE_A2A_FACADE_URL="https://facade.test")) == ["forecast"]


@pytest.mark.parametrize("changes", [
    {"GLUCOPULSE_A2A_FACADE_URL": None},
    {"GLUCOPULSE_A2A_TOKEN_ISSUER_SECRET": None},
    {"GLUCOPULSE_A2A_TOKEN_ISSUER_SECRET": "short"},
    {"GLUCOPULSE_A2A_FACADE_URL": "http://facade.test"},               # a token in the clear
    {"GLUCOPULSE_A2A_TOKEN_ISSUER_URL": "http://10.0.0.5:8781"},
    {"GLUCOPULSE_A2A_FACADE_URL": "file:///etc/passwd"},
    {"GLUCOPULSE_A2A_FACADE_URL": "http://127.0.0.1.evil.test"},
])
def test_half_or_unsafe_settings_stop_the_server(monkeypatch, changes):
    with pytest.raises(RuntimeError):
        configure(monkeypatch, **changes)


# ---------------- the simulated hospital agent ----------------

def test_the_hospital_agent_gets_a_forecast_through_the_official_client(start, facade):
    server = start()
    result = asyncio.run(request_forecast(server.url, server.token(), PATIENT_A))
    assert result["state"] == "TASK_STATE_COMPLETED"
    assert result["bundle"]["resourceType"] == "Bundle" and result["summary"] == SUMMARY.format(last=LAST)


def test_the_hospital_agent_reports_a_failure_without_a_result(start, facade):
    facade.status, facade.body = 422, outcome("stale-data")
    server = start()
    result = asyncio.run(request_forecast(server.url, server.token(), PATIENT_A))
    assert result == {"state": "TASK_STATE_FAILED", "message": "stale_data", "bundle": None, "summary": None}


def test_the_agent_card_offers_the_forecast(start):
    card = httpx.get(start().url + "/.well-known/agent-card.json").json()
    assert [s["id"] for s in card["skills"]] == ["forecast"]
