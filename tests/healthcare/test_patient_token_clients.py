"""
The facade side of the separate token issuer (docs/A2A_DESIGN.md 5.2): which clients may present a patient token,
and that an issuer token works against the real facade. Run inside the venv:
    .venv/bin/pytest tests/healthcare -q
"""

import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.testclient import TestClient as IssuerClient

from agents.token_issuer.app import IssuerConfig, build_app
from serving.healthcare import security

from .test_forecast_prereqs import client_for, run_forecast
from .test_healthcare import OTHER, PID, SECRET, auth_env, token  # noqa: F401

ALLOW = "GLUCOPULSE_PATIENT_TOKEN_CLIENTS"
SECRET_A2A = "a2a-to-issuer-secret-0123456789abcdef"


def hs(client_id=None, scope="patient/Observation.read", patient=PID):
    now = int(time.time())
    claims = {"sub": "s", "iat": now, "exp": now + 300, "scope": scope, "aud": "glucopulse-fhir",
              "iss": "https://auth.test"}
    if patient:
        claims["patient"] = patient
    if client_id:
        claims["azp"] = client_id
    return {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}


def forecast_as(client, headers, pid=PID):
    return client.post(f"/fhir/Patient/{pid}/$forecast", headers=headers)


def test_without_the_allow_list_nothing_changes(tmp_path):
    client, _ = client_for(tmp_path)
    assert forecast_as(client, hs("any-client")).status_code == 200
    assert forecast_as(client, hs()).status_code == 200


@pytest.mark.parametrize("client_id,status", [("glucopulse-a2a", 200), ("hospital", 401), (None, 401)])
def test_only_listed_clients_may_present_patient_tokens(tmp_path, monkeypatch, client_id, status):
    monkeypatch.setenv(ALLOW, "glucopulse-a2a")
    client, audit = client_for(tmp_path)
    assert forecast_as(client, hs(client_id)).status_code == status
    if status == 401:
        assert audit.read(1)[0]["outcome"] == "denied"


@pytest.mark.parametrize("scope,patient", [
    ("system/Observation.read", PID),      # carries a patient claim
    ("patient/Observation.read", None),    # patient scope, no claim
])
def test_any_trace_of_a_patient_context_is_checked(tmp_path, monkeypatch, scope, patient):
    monkeypatch.setenv(ALLOW, "glucopulse-a2a")
    client, _ = client_for(tmp_path)
    assert forecast_as(client, hs("hospital", scope=scope, patient=patient)).status_code == 401


def test_system_tokens_are_not_affected(tmp_path, monkeypatch):
    monkeypatch.setenv(ALLOW, "glucopulse-a2a")
    client, _ = client_for(tmp_path)
    assert run_forecast(client).status_code == 200


@pytest.mark.parametrize("value", ["", " , "])
def test_an_empty_allow_list_admits_no_patient_token(tmp_path, monkeypatch, value):
    monkeypatch.setenv(ALLOW, value)
    client, _ = client_for(tmp_path)
    assert forecast_as(client, hs("glucopulse-a2a")).status_code == 401


def test_an_issuer_token_works_for_its_patient_only(tmp_path, monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    allowed = tmp_path / "p.json"
    allowed.write_text(json.dumps({"patients": [PID]}))
    issuer = IssuerClient(build_app(IssuerConfig(
        private_key_pem=pem, issuer="https://issuer.test", client_secret=SECRET_A2A,
        patients_path=str(allowed), audit_path=str(tmp_path / "issuer.jsonl"))))
    access = issuer.post("/token", json={"patient": PID, "task_id": "task-9", "caller": "hospital"},
                         headers={"Authorization": f"Bearer {SECRET_A2A}"}).json()["access_token"]
    jwk = jwt.PyJWK(issuer.get("/jwks.json").json()["keys"][0])

    class Jwks:  # the facade's key lookup, without a network fetch
        def get_signing_key_from_jwt(self, _):
            return jwk

    client, audit = client_for(tmp_path)
    shared_secret_token = token("system/Observation.read")  # what other facade clients use today
    monkeypatch.setenv("GLUCOPULSE_AUTH_MODE", "jwks")
    monkeypatch.setenv("GLUCOPULSE_JWKS_URL", "https://issuer.test/jwks.json")
    monkeypatch.setenv("GLUCOPULSE_ISSUER", "https://issuer.test")
    monkeypatch.setenv(ALLOW, "glucopulse-a2a")
    monkeypatch.setattr(security, "_jwks_client", Jwks())

    headers = {"Authorization": f"Bearer {access}"}
    assert forecast_as(client, headers).status_code == 200
    row = audit.read(1)[0]
    assert (row["actor"], row["client_id"]) == ("a2a-task:task-9", "glucopulse-a2a")
    assert forecast_as(client, headers, pid=OTHER).status_code == 403
    assert client.post(f"/fhir/Patient/{PID}/$forecast", headers=shared_secret_token).status_code == 401


# ---------------- a deployment limited to listed patients ----------------
# GLUCOPULSE_ONLY_PATIENTS holds even if the issuer's signing key is stolen: the thief controls every claim.

ONLY = "GLUCOPULSE_ONLY_PATIENTS"


def patient_list(tmp_path, monkeypatch, text=None):
    path = tmp_path / "only.json"
    path.write_text(json.dumps({"patients": [PID]}) if text is None else text)
    monkeypatch.setenv(ONLY, str(path))
    return path


def test_a_listed_patients_token_still_works(tmp_path, monkeypatch):
    patient_list(tmp_path, monkeypatch)
    client, _ = client_for(tmp_path)
    assert forecast_as(client, hs("glucopulse-a2a")).status_code == 200


@pytest.mark.parametrize("scope,patient", [
    ("patient/Observation.read", OTHER),                       # a patient who is not listed
    ("system/Observation.read", None),                         # no patient context at all
    ("system/*.*", PID),                                       # a listed claim does not excuse a wider scope
    ("patient/Observation.read system/Observation.read", PID),
    ("patient/Observation.read", None),
    ("", PID),
])
def test_only_listed_patients_in_a_patient_context_are_admitted(tmp_path, monkeypatch, scope, patient):
    patient_list(tmp_path, monkeypatch)
    client, audit = client_for(tmp_path)
    headers = hs("glucopulse-a2a", scope=scope, patient=patient)
    assert forecast_as(client, headers, pid=patient or PID).status_code == 401
    assert audit.read(1)[0]["outcome"] == "denied"


@pytest.mark.parametrize("claim", [[PID], {"id": PID}, 7])
def test_a_malformed_patient_claim_is_refused(tmp_path, monkeypatch, claim):
    patient_list(tmp_path, monkeypatch)
    client, _ = client_for(tmp_path)
    assert forecast_as(client, hs("glucopulse-a2a", patient=claim)).status_code == 401


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"patients": "x"}', '{"patients": [1]}', None])
def test_an_unreadable_patient_list_admits_nobody(tmp_path, monkeypatch, text):
    path = patient_list(tmp_path, monkeypatch, text or "")
    if text is None:
        monkeypatch.setenv(ONLY, str(path) + ".missing")
    client, _ = client_for(tmp_path)
    assert forecast_as(client, hs("glucopulse-a2a")).status_code == 401
