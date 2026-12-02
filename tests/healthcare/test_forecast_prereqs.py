"""
Facade guarantees that must hold before another agent can request forecasts
(docs/A2A_DESIGN.md, build step 1). Run inside the venv:
    .venv/bin/pytest tests/healthcare -q
"""

import csv
import json
import math
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fhir.resources.R4B.bundle import Bundle
from fhir.resources.R4B.patient import Patient

from serving.healthcare import fhir_routes
from serving.healthcare.audit import AuditLogger
from serving.healthcare.deid import pseudonymize
from serving.healthcare.pg_store import PostgresReadingStore
from serving.healthcare.synthetic import load_registry

from .test_healthcare import PID, T0, _bundle, auth_env, fake_forecast, series, token  # noqa: F401

LAST = series(12)[-1][0]
BASE = "https://facade.test/fhir"
HTEST = ("http://terminology.hl7.org/CodeSystem/v3-ActReason", "HTEST")


def client_for(tmp_path, *, now=LAST + timedelta(minutes=1), forecast=fake_forecast,
               store=None, synthetic=frozenset()):
    audit = AuditLogger(path=str(tmp_path / "audit.jsonl"), pg_dsn=None)
    app = FastAPI()
    fhir_routes.install(app, audit=audit, forecast_fn=forecast, clock=lambda: now,
                        store=store or fhir_routes.InMemoryStore({PID: series(12)}),
                        synthetic=synthetic)
    return TestClient(app), audit


def run_forecast(client, body=None, pid=PID):
    return client.post(f"/fhir/Patient/{pid}/$forecast", json=body,
                       headers=token("system/Observation.read"))


def by_type(bundle, rtype):
    return [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == rtype]


def labels(resource):
    return {(c["system"], c["code"]) for c in resource.get("meta", {}).get("security", [])}


# ---------------- staleness ----------------

@pytest.mark.parametrize("body", [None, _bundle(series(12))], ids=["store", "supplied"])
def test_forecast_refuses_stale_readings(tmp_path, body):
    client, audit = client_for(tmp_path, now=LAST + timedelta(minutes=15, seconds=1))
    r = run_forecast(client, body)
    assert r.status_code == 422
    assert "old" in r.json()["issue"][0]["diagnostics"]
    assert audit.read(1)[0]["outcome"] == "error"


def test_forecast_accepts_reading_at_the_age_limit(tmp_path):
    client, _ = client_for(tmp_path, now=LAST + timedelta(minutes=15))
    assert run_forecast(client).status_code == 200


def test_forecast_refuses_readings_from_the_future(tmp_path):
    client, _ = client_for(tmp_path, now=LAST - timedelta(minutes=10))
    assert run_forecast(client).status_code == 422


def test_default_clock_refuses_old_data(tmp_path):
    app = FastAPI()
    fhir_routes.install(app, audit=AuditLogger(path=str(tmp_path / "a.jsonl"), pg_dsn=None),
                        forecast_fn=fake_forecast, store=fhir_routes.InMemoryStore({PID: series(12)}))
    assert run_forecast(TestClient(app)).status_code == 422


# ---------------- quantile order ----------------

@pytest.mark.parametrize("bad", [
    (140.0, 150.0, 170.0),       # lower above median
    (140.0, 120.0, 130.0),       # upper below median
    (math.nan, 120.0, 170.0),
    (140.0, 120.0, math.inf),
])
def test_forecast_refuses_invalid_interval(tmp_path, bad):
    client, audit = client_for(
        tmp_path, forecast=lambda _: {30: (140.0, 120.0, 170.0), 60: bad})
    r = run_forecast(client)
    assert r.status_code == 500
    assert "entry" not in r.json()
    assert audit.read(1)[0]["status"] == 500


# ---------------- traceability and references ----------------

def test_provenance_records_the_input_window(tmp_path):
    client, _ = client_for(tmp_path)
    out = run_forecast(client).json()
    entity = by_type(out, "Provenance")[0]["entity"]
    assert entity[0]["role"] == "source"
    said = entity[0]["what"]["display"]
    assert "12" in said and "2024-01-15T10:00:00Z" in said and "2024-01-15T10:55:00Z" in said
    Bundle.model_validate(out)


def test_input_window_is_the_contiguous_run_only(tmp_path):
    gapped = series(4, t0=T0 - timedelta(hours=3)) + series(12)
    client, _ = client_for(tmp_path)
    said = by_type(run_forecast(client, _bundle(gapped)).json(), "Provenance")[0]["entity"][0]["what"]["display"]
    assert said.startswith("12 ") and "2024-01-15T10:00:00Z" in said


def test_references_between_bundle_entries_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("GLUCOPULSE_PUBLIC_URL", "https://facade.test/")
    client, _ = client_for(tmp_path)
    out = run_forecast(client).json()
    urls = {e["fullUrl"] for e in out["entry"]}
    for e in out["entry"]:
        r = e["resource"]
        assert e["fullUrl"] == f"{BASE}/{r['resourceType']}/{r['id']}"
    prov = by_type(out, "Provenance")[0]
    refs = [t["reference"] for t in prov["target"]] + [prov["agent"][0]["who"]["reference"]]
    refs += [o["device"]["reference"] for o in by_type(out, "Observation")]
    assert refs and all(f"{BASE}/{ref}" in urls for ref in refs)


# ---------------- synthetic marking ----------------

def test_synthetic_patient_resources_are_marked_test_data(tmp_path):
    client, _ = client_for(tmp_path, synthetic=frozenset({PID}))
    h = token("system/Observation.read system/Patient.read")
    patient = client.get(f"/fhir/Patient/{PID}", headers=h).json()
    assert HTEST in labels(patient) and any(code == "PSEUDED" for _, code in labels(patient))
    Patient.model_validate(patient)
    search = client.get(f"/fhir/Observation?patient={PID}", headers=h).json()
    assert search["entry"] and all(HTEST in labels(e["resource"]) for e in search["entry"])
    out = run_forecast(client).json()
    assert all(HTEST in labels(e["resource"]) for e in out["entry"])
    Bundle.model_validate(out)


def test_other_patients_are_never_marked_test_data(tmp_path):
    client, _ = client_for(tmp_path)
    h = token("system/Observation.read system/Patient.read")
    search = client.get(f"/fhir/Observation?patient={PID}", headers=h).json()
    assert not any(HTEST in labels(e["resource"]) for e in search["entry"])
    assert not any(HTEST in labels(e["resource"]) for e in run_forecast(client).json()["entry"])
    assert HTEST not in labels(client.get(f"/fhir/Patient/{PID}", headers=h).json())


def test_registry_maps_synthetic_ids_to_pseudonyms(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"patients": [{"id": "synth-001", "population": "t1d-aid"}]}))
    assert load_registry(path) == {pseudonymize("synth-001"): "t1d-aid"}


@pytest.mark.parametrize("entry", [
    {"id": "1", "population": "t1d-aid"},             # a real dataset id must never be marked synthetic
    {"id": "cgmacros-001", "population": "t1d-aid"},
    {"id": "synth-001", "population": "unknown"},
    {"id": "synth-001"},
])
def test_registry_rejects_anything_but_synthetic_entries(tmp_path, entry):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"patients": [entry]}))
    with pytest.raises(ValueError):
        load_registry(path)


def test_generator_writes_recent_gap_free_data_and_a_loadable_registry(tmp_path):
    from scripts.synthetic_patients import generate

    now = datetime(2026, 3, 1, 12, 7, 31, tzinfo=timezone.utc)
    generate(tmp_path, patients=3, hours=2, now=now, seed=7)
    assert len(load_registry(tmp_path / "registry.json")) == 3
    rows = list(csv.DictReader((tmp_path / "synth-001.csv").open()))
    times = [datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc) for r in rows]
    assert len(rows) == 24 and times[-1] == datetime(2026, 3, 1, 12, 5, tzinfo=timezone.utc)
    assert all(b - a == timedelta(minutes=5) for a, b in zip(times, times[1:]))
    assert all(40 <= float(r["glucose"]) <= 400 for r in rows)
    first = (tmp_path / "synth-001.csv").read_text()
    generate(tmp_path, patients=3, hours=2, now=now, seed=7)
    assert (tmp_path / "synth-001.csv").read_text() == first


# ---------------- new patients without a restart ----------------

class FakeDb:
    """Answers only the DISTINCT query; no real database is touched."""

    def __init__(self, ids):
        self.ids, self.queries = list(ids), 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self

    def execute(self, sql, args=None):
        assert "DISTINCT" in sql
        self.queries += 1

    def fetchall(self):
        return [(i,) for i in self.ids]


def store_over(db, monkeypatch, clock):
    monkeypatch.setattr(PostgresReadingStore, "_conn", lambda self: db)
    return PostgresReadingStore({}, monotonic=lambda: clock[0])


def test_patient_added_after_startup_is_found(monkeypatch):
    db, clock = FakeDb(["synth-001"]), [1000.0]
    store = store_over(db, monkeypatch, clock)
    db.ids.append("synth-002")
    clock[0] += 31
    assert store.has_patient(pseudonymize("synth-002"))


def test_unknown_ids_cannot_force_a_query_each_time(monkeypatch):
    db, clock = FakeDb(["synth-001"]), [1000.0]
    store = store_over(db, monkeypatch, clock)
    for i in range(50):
        assert not store.has_patient(f"gp-{i:024d}")
    assert db.queries == 1
    clock[0] += 31
    for i in range(50):
        assert not store.has_patient(f"gp-{i:024d}")
    assert db.queries == 2
    assert store.has_patient(pseudonymize("synth-001")) and db.queries == 2


# ---------------- reasons a calling program can act on ----------------

def reason(response):
    [coding] = response.json()["issue"][0]["details"]["coding"]
    assert coding["system"] == "urn:glucopulse:tag"
    return coding["code"]


@pytest.mark.parametrize("kwargs,expected", [
    ({"now": LAST + timedelta(minutes=20)}, "stale-data"),
    ({"now": LAST - timedelta(minutes=10)}, "stale-data"),
    ({"store": fhir_routes.InMemoryStore({PID: series(3)}), "now": series(3)[-1][0]}, "incomplete-data"),
    ({"store": fhir_routes.InMemoryStore({PID: [(t, 900.0) for t, _ in series(12)]})}, "implausible-data"),
])
def test_a_refused_forecast_says_why_in_a_code(tmp_path, kwargs, expected):
    client, _ = client_for(tmp_path, **kwargs)
    r = run_forecast(client)
    assert r.status_code == 422 and reason(r) == expected
    assert r.json()["resourceType"] == "OperationOutcome"
