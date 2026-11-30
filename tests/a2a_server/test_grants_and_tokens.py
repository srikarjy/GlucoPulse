"""The grant file, and the separate service that signs facade tokens (sections 5.1, 5.2, 9)."""
import asyncio
import json
import threading
import time

import httpx
import jwt
import pytest
import uvicorn
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from agents.a2a.facade_token import FacadeTokenClient, FacadeTokenError
from agents.a2a.grants import Grants, build_grants
from agents.a2a.app import config_from_env
from agents.token_issuer.app import IssuerConfig, build_app, read_key
from serving.healthcare.audit import verify_chain
from serving.healthcare.deid import pseudonymize

from .conftest import PATIENT_A, PATIENT_B, free_port

CLIENT_SECRET = "a2a-to-issuer-secret-0123456789abcdef"


# ---------------- grants ----------------

@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("GLUCOPULSE_PSEUDONYM_KEY", "k" * 40)
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"patients": [{"id": "synth-001", "population": "t1d-aid"},
                                             {"id": "synth-002", "population": "non-insulin"}]}))
    return path


def test_grants_are_built_from_the_synthetic_registry(registry):
    doc = build_grants(registry, {"hospital": {"patients": ["synth-001"], "skills": ["forecast"]}})
    pid = pseudonymize("synth-001")
    assert doc["patients"] == {pid: "t1d-aid"}
    assert doc["clients"]["hospital"] == {"patients": [pid], "skills": ["forecast"]}


@pytest.mark.parametrize("client", [
    {"patients": ["synth-003"], "skills": ["forecast"]},        # not in the registry
    {"patients": ["1"], "skills": ["forecast"]},                # a research-dataset id
    {"patients": ["synth-001"], "skills": ["recent-alerts"]},   # not offered
])
def test_grants_cannot_reach_outside_the_registry(registry, client):
    with pytest.raises(ValueError):
        build_grants(registry, {"hospital": client})


@pytest.mark.parametrize("doc", [
    {},
    {"patients": {}, "clients": {"": {"patients": [], "skills": []}}},
    {"patients": {}, "clients": {"h": {"patients": [PATIENT_A], "skills": ["forecast"]}}},
    {"patients": {PATIENT_A: "t1d-aid"}, "clients": {"h": {"patients": [PATIENT_A], "skills": ["x"]}}},
    {"patients": {"1": "t1d-aid"}, "clients": {}},
    {"patients": {PATIENT_A: "adult"}, "clients": {}},
    {"patients": {}, "clients": {"h": {"patients": [], "skills": [], "admin": True}}},
])
def test_a_malformed_grant_file_stops_the_server(tmp_path, doc):
    path = tmp_path / "grants.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        Grants.load(path)


# ---------------- token issuer ----------------

@pytest.fixture(scope="module")
def key_pem():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()


@pytest.fixture
def issuer(tmp_path, key_pem):
    allowed = tmp_path / "issuer-patients.json"
    allowed.write_text(json.dumps({"patients": [PATIENT_A]}))
    audit = tmp_path / "issuer-audit.jsonl"
    port = free_port()
    config = IssuerConfig(private_key_pem=key_pem, issuer=f"http://127.0.0.1:{port}", client_secret=CLIENT_SECRET,
                          patients_path=str(allowed), audit_path=str(audit))
    server = uvicorn.Server(uvicorn.Config(build_app(config), host="127.0.0.1", port=port, log_config=None))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        assert thread.is_alive() and time.time() < deadline
        time.sleep(0.01)
    yield config.issuer, audit
    server.should_exit = True
    thread.join(10)


def fetch(url, patient=PATIENT_A, secret=CLIENT_SECRET):
    client = FacadeTokenClient(url, secret)
    return asyncio.run(client.token(patient=patient, task_id="task-1", caller="hospital"))


def test_a_token_is_for_one_patient_one_task_and_short_lived(issuer):
    url, audit = issuer
    token = fetch(url)
    jwk = httpx.get(url + "/jwks.json").json()["keys"][0]
    assert jwk["kty"] == "RSA" and not {"d", "p", "q"} & set(jwk), "only the public half is published"
    claims = jwt.decode(token, jwt.PyJWK(jwk).key, algorithms=["RS256"], audience="glucopulse-fhir", issuer=url)
    assert claims["scope"] == "patient/Observation.read" and claims["patient"] == PATIENT_A
    assert claims["azp"] == "glucopulse-a2a" and claims["sub"] == "a2a-task:task-1"
    assert (claims["a2a_task"], claims["a2a_caller"]) == ("task-1", "hospital")
    assert 0 < claims["exp"] - claims["iat"] <= 900
    row = json.loads(audit.read_text().splitlines()[-1])
    assert (row["outcome"], row["patient"], row["detail"]["task_id"]) == ("success", PATIENT_A, "task-1")
    assert token not in audit.read_text() and verify_chain(str(audit)) == (True, None)


def test_the_issuer_has_its_own_patient_list(issuer):
    url, audit = issuer
    with pytest.raises(FacadeTokenError):
        fetch(url, patient=PATIENT_B)
    assert json.loads(audit.read_text().splitlines()[-1])["outcome"] == "denied"


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "Basic abc", "a2a-caller-token"])
def test_nobody_else_can_obtain_a_facade_token(server, issuer, authorization):
    """The hospital client holds a valid A2A token and nothing the issuer accepts."""
    url, _ = issuer
    if authorization == "a2a-caller-token":
        authorization = f"Bearer {server.token()}"
    headers = {"Authorization": authorization} if authorization else {}
    r = httpx.post(url + "/token", json={"patient": PATIENT_A, "task_id": "t", "caller": "hospital"}, headers=headers)
    assert r.status_code == 401 and "access_token" not in r.text


def test_a_failed_login_is_not_recorded_under_the_a2a_servers_name(issuer):
    url, audit = issuer
    httpx.post(url + "/token", json={}, headers={"Authorization": "Bearer wrong"})
    row = json.loads(audit.read_text().splitlines()[-1])
    assert (row["outcome"], row["actor"], row["client_id"]) == ("denied", "anonymous", "anonymous")


@pytest.mark.parametrize("body", [
    {}, {"patient": PATIENT_A}, {"patient": [PATIENT_A], "task_id": "t", "caller": "c"},
    {"patient": PATIENT_A, "task_id": "t", "caller": "c", "scope": "system/*.*"},
    {"patient": PATIENT_A, "task_id": "t" * 300, "caller": "c"},
])
def test_the_caller_cannot_choose_scope_or_send_junk(issuer, body):
    url, _ = issuer
    r = httpx.post(url + "/token", json=body, headers={"Authorization": f"Bearer {CLIENT_SECRET}"})
    assert r.status_code == 400 and "access_token" not in r.text


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660])
def test_the_issuer_refuses_a_key_others_can_read(tmp_path, key_pem, mode):
    path = tmp_path / "issuer.pem"
    path.write_text(key_pem)
    path.chmod(mode)
    with pytest.raises(RuntimeError, match="chmod 600"):
        read_key(str(path))


@pytest.mark.parametrize("mode", [0o600, 0o400])
def test_the_issuer_reads_a_private_key_file(tmp_path, key_pem, mode):
    path = tmp_path / "issuer.pem"
    path.write_text(key_pem)
    path.chmod(mode)
    assert read_key(str(path)) == key_pem


def test_the_a2a_server_refuses_to_hold_the_pseudonym_key(monkeypatch):
    env = {"GLUCOPULSE_A2A_AUTH_MODE": "dev", "GLUCOPULSE_A2A_DEV_SECRET": "d" * 32,
           "GLUCOPULSE_A2A_GRANTS": "grants.json", "GLUCOPULSE_A2A_DB_URL": "sqlite+aiosqlite:///x.db"}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GLUCOPULSE_PSEUDONYM_KEY", raising=False)
    assert config_from_env().grants_path == "grants.json"
    monkeypatch.setenv("GLUCOPULSE_PSEUDONYM_KEY", "k" * 32)
    with pytest.raises(RuntimeError, match="GLUCOPULSE_PSEUDONYM_KEY"):
        config_from_env()


@pytest.mark.parametrize("bad", [{"client_secret": "short"}, {"ttl": 3600}])
def test_the_issuer_refuses_weak_configuration(tmp_path, key_pem, bad):
    allowed = tmp_path / "p.json"
    allowed.write_text(json.dumps({"patients": []}))
    values = dict(private_key_pem=key_pem, issuer="http://i", client_secret=CLIENT_SECRET,
                  patients_path=str(allowed), audit_path=str(tmp_path / "a.jsonl"))
    with pytest.raises(ValueError):
        build_app(IssuerConfig(**{**values, **bad}))
