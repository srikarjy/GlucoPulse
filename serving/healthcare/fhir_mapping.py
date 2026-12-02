"""
FHIR R4 mapping for GlucoPulse.

Plain-dict builders (no pydantic model layer at runtime) so the standalone
serving image keeps its small dependency set. Output is validated against the
FHIR R4B structure definitions in tests/healthcare via `fhir.resources`.

Mapping decisions:
- CGM reading            -> Observation, LOINC 99504-3 (Glucose [Mass/volume]
                            in Interstitial fluid), UCUM mg/dL.
- Subject                -> Patient, pseudonymous id only. No name, no
                            birthDate, no address -- the dataset has none.
- TFT forecast (T+30/60) -> Observation, status "preliminary", same LOINC code
                            (it's a predicted value of the same quantity),
                            effective time in the *future*, tagged
                            `model-forecast` with the
                            80% prediction interval carried as components,
                            plus Device (the model) and Provenance.
- Capability advertisement -> CapabilityStatement.

This validates against base R4 resource structure. It is NOT claimed to
conform to the HL7 CGM IG profiles -- that conformance check is not done.
"""

from __future__ import annotations

import base64
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

LOINC = "http://loinc.org"
UCUM = "http://unitsofmeasure.org"
V3_OBS_VALUE = "http://terminology.hl7.org/CodeSystem/v3-ObservationValue"
V3_ACT_REASON = "http://terminology.hl7.org/CodeSystem/v3-ActReason"
OBS_CATEGORY = "http://terminology.hl7.org/CodeSystem/observation-category"
PSEUDONYM_SYSTEM = "urn:glucopulse:pseudonym"
MODEL_SYSTEM = "urn:glucopulse:model"
TAG_SYSTEM = "urn:glucopulse:tag"
# HL7's v3 "AIAST" (AI asserted) code would be the better tag, but HAPI 7.4's
# bundled terminology rejects it as unknown (measured), so forecasts carry a
# local code. Inbound AIAST-tagged data is still treated as a forecast.
FORECAST_TAGS = {"model-forecast", "AIAST"}

CGM_LOINC = "99504-3"
CGM_DISPLAY = "Glucose [Mass/volume] in Interstitial fluid"
MGDL_PER_MMOLL = 18.016  # molar mass of glucose / 10

FHIR_JSON = "application/fhir+json"

_NS = uuid.UUID("6f1c1d8e-5f0e-4a5e-9a39-3c2f0b7a9d11")


def det_id(*parts: str) -> str:
    """Deterministic resource id: re-mapping the same reading yields the same
    Observation id, so FHIR consumers can upsert instead of duplicating."""
    return str(uuid.uuid5(_NS, "|".join(parts)))


def iso(ts: datetime) -> str:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_dt(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def public_url() -> str:
    return os.getenv("GLUCOPULSE_PUBLIC_URL", "http://localhost:8000").rstrip("/")


def mark_test_data(resource: dict) -> dict:
    """Label a resource about a registered synthetic patient (serving/healthcare/synthetic.py)."""
    resource.setdefault("meta", {}).setdefault("security", []).append(
        {"system": V3_ACT_REASON, "code": "HTEST", "display": "test health data"})
    return resource


def _cgm_code() -> dict:
    return {"coding": [{"system": LOINC, "code": CGM_LOINC, "display": CGM_DISPLAY}]}


def _mgdl(value: float) -> dict:
    return {"value": round(float(value), 2), "unit": "mg/dL", "system": UCUM, "code": "mg/dL"}


def patient_resource(pseudonym: str) -> dict:
    return {
        "resourceType": "Patient",
        "id": pseudonym,
        "meta": {
            "security": [{
                "system": V3_OBS_VALUE, "code": "PSEUDED", "display": "pseudonymized",
            }]
        },
        "identifier": [{"system": PSEUDONYM_SYSTEM, "value": pseudonym}],
        "active": True,
    }


def observation_from_reading(pseudonym: str, ts: datetime, glucose_mgdl: float) -> dict:
    return {
        "resourceType": "Observation",
        "id": det_id("obs", pseudonym, iso(ts)),
        "status": "final",
        "category": [{
            "coding": [{"system": OBS_CATEGORY, "code": "laboratory", "display": "Laboratory"}]
        }],
        "code": _cgm_code(),
        "subject": {"reference": f"Patient/{pseudonym}"},
        "effectiveDateTime": iso(ts),
        "valueQuantity": _mgdl(glucose_mgdl),
    }


_CATEGORY_DISPLAY = {"laboratory": "Laboratory", "vital-signs": "Vital Signs", "activity": "Activity",
                     "social-history": "Social History", "therapy": "Therapy"}


def observation_from_measurement(m: Any) -> dict:
    """FHIR R4 Observation for a normalized multi-source measurement (sources.model.Measurement).

    The id includes kind and device, so two sensors reporting at the same instant
    (e.g. Dexcom and Libre) never collide. `observation_from_reading` above is left
    untouched so the ids the live facade already serves do not change.
    """
    from sources.model import KINDS  # lazy: hosted images ship serving/healthcare without sources/

    spec = KINDS[m.kind]
    obs: dict[str, Any] = {
        "resourceType": "Observation",
        "id": det_id("obs", m.patient, m.kind.value, m.device, iso(m.ts)),
        "meta": {"source": f"urn:glucopulse:source:{m.source}"},
        "status": "final",
        "category": [{"coding": [{"system": OBS_CATEGORY, "code": spec.category,
                                  "display": _CATEGORY_DISPLAY[spec.category]}]}],
        "code": {"coding": [{"system": spec.system, "code": spec.code, "display": spec.display}]},
        "subject": {"reference": f"Patient/{m.patient}"},
    }
    if spec.period:
        obs["effectivePeriod"] = {"start": iso(m.ts), "end": iso(m.end)}
    else:
        obs["effectiveDateTime"] = iso(m.ts)
    if spec.value_type == "code":
        display = dict(spec.codes)[m.value]
        obs["valueCodeableConcept"] = {"coding": [{"system": f"{spec.system}:{spec.code}", "code": m.value,
                                                   "display": display}], "text": display}
    else:
        obs["valueQuantity"] = {"value": round(float(m.value), 3), "unit": spec.unit, "system": UCUM,
                                "code": spec.unit}
    obs["device"] = {"display": m.device}
    return obs


def document_reference_from_note(pseudonym: str, ts: datetime, note_id: str, text: str) -> dict:
    """Clinical note as a FHIR DocumentReference. Text travels base64 in
    `content[].attachment.data`, the standard FHIR way to carry inline
    document bytes -- added for the clinical-reasoning agent's quarantine
    step (agents/quarantine.py), which needs real note text to quarantine
    against rather than a hand-built fixture bypassing the facade."""
    return {
        "resourceType": "DocumentReference",
        "id": det_id("docref", pseudonym, note_id),
        "status": "current",
        "type": {"text": "Clinical Note"},
        "subject": {"reference": f"Patient/{pseudonym}"},
        "date": iso(ts),
        "content": [{"attachment": {
            "contentType": "text/plain",
            "data": base64.b64encode(text.encode()).decode(),
        }}],
    }


def notes_from_bundle(bundle_json: dict) -> list[tuple[str, str, str]]:
    """Extract (note_id, date, text) from a Bundle of DocumentReferences,
    oldest first -- mirrors readings_from_bundle's extraction shape."""
    out: list[tuple[str, str, str]] = []
    for entry in bundle_json.get("entry", []):
        r = entry.get("resource", {})
        if r.get("resourceType") != "DocumentReference":
            continue
        content = (r.get("content") or [{}])[0].get("attachment", {})
        data = content.get("data")
        if not data:
            continue
        try:
            text = base64.b64decode(data).decode()
        except (ValueError, UnicodeDecodeError):
            continue
        out.append((r.get("id", ""), r.get("date", ""), text))
    out.sort(key=lambda t: t[1])
    return out


def device_resource(model_version: str) -> dict:
    return {
        "resourceType": "Device",
        "id": det_id("device", model_version),
        "identifier": [{"system": MODEL_SYSTEM, "value": f"glucopulse-tft-{model_version}"}],
        "deviceName": [{"name": "GlucoPulse Temporal Fusion Transformer", "type": "model-name"}],
        "version": [{"value": model_version}],
        "note": [{"text": (
            "Research forecasting model. Not a medical device and not "
            "clinically validated; not for diagnosis or treatment decisions."
        )}],
    }


def forecast_observation(
    pseudonym: str,
    issued: datetime,
    target_time: datetime,
    horizon_min: int,
    predicted: float,
    pi_lower: float,
    pi_upper: float,
    device_id: str,
) -> dict:
    return {
        "resourceType": "Observation",
        # Keyed on the target time, not wall-clock `issued`: re-forecasting from the
        # same readings must overwrite, not accumulate duplicates, in an EHR.
        "id": det_id("forecast", pseudonym, iso(target_time), str(horizon_min)),
        "meta": {"tag": [{"system": TAG_SYSTEM, "code": "model-forecast",
                          "display": "Model-generated forecast, not a measurement"}]},
        "status": "preliminary",
        # Not "laboratory": that category plus the real-measurement LOINC code
        # is exactly what let a flowsheet (or this codebase's own sync loop,
        # before the _is_usable_reading fix) mistake a forecast for a real
        # lab result. meta.tag is the authoritative "this is a forecast"
        # signal; category here only has to avoid asserting "this is a lab
        # result" a second time.
        "category": [{
            "coding": [{"system": TAG_SYSTEM, "code": "model-forecast",
                       "display": "Model-generated forecast, not a measurement"}]
        }],
        "code": _cgm_code(),
        "subject": {"reference": f"Patient/{pseudonym}"},
        "effectiveDateTime": iso(target_time),
        "issued": iso(issued),
        "valueQuantity": _mgdl(predicted),
        "device": {"reference": f"Device/{device_id}"},
        "method": {"text": f"TFT forecast, T+{horizon_min} min"},
        "note": [{"text": (
            "Model forecast, not a measurement. Research model; not a medical "
            "device and not clinically validated. Insulin and carbohydrate "
            "covariates were unavailable and treated as absent.")}],
        "component": [
            {"code": {"text": "80% prediction interval lower bound (10th percentile)"},
             "valueQuantity": _mgdl(pi_lower)},
            {"code": {"text": "80% prediction interval upper bound (90th percentile)"},
             "valueQuantity": _mgdl(pi_upper)},
        ],
    }


def provenance_resource(targets: Iterable[dict], device_id: str, recorded: datetime,
                        inputs: Optional[list[tuple[datetime, float]]] = None) -> dict:
    """`inputs`: the time-ordered readings the targets were computed from. Recorded as a
    description, since caller-supplied readings have no resource we could point to."""
    out: dict[str, Any] = {
        "resourceType": "Provenance",
        "id": det_id("prov", *[t["id"] for t in targets]),
        "target": [{"reference": f"Observation/{t['id']}"} for t in targets],
        "recorded": iso(recorded),
        "agent": [{
            "type": {"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/provenance-participant-type",
                "code": "assembler", "display": "Assembler"}]},
            "who": {"reference": f"Device/{device_id}"},
        }],
    }
    if inputs:
        out["entity"] = [{"role": "source", "what": {"display": (
            f"{len(inputs)} consecutive CGM readings from {iso(inputs[0][0])} to {iso(inputs[-1][0])}")}}]
    return out


def bundle(entries: list[dict], bundle_type: str = "collection", *,
           total: Optional[int] = None, links: Optional[list[dict]] = None) -> dict:
    # RESTful fullUrls, so relative references ("Device/<id>") resolve between entries.
    base = public_url() + "/fhir"
    out: dict[str, Any] = {
        "resourceType": "Bundle",
        "id": str(uuid.uuid4()),
        "type": bundle_type,
        "timestamp": iso(datetime.now(timezone.utc)),
        "entry": [{"fullUrl": f"{base}/{e['resourceType']}/{e['id']}", "resource": e} for e in entries],
    }
    if total is not None:
        out["total"] = total
    if links:
        out["link"] = links
    return out


def operation_outcome(severity: str, code: str, diagnostics: str, reason: Optional[str] = None) -> dict:
    """`reason`: a fixed local code, for callers that must not depend on the wording of `diagnostics`."""
    issue: dict[str, Any] = {"severity": severity, "code": code, "diagnostics": diagnostics}
    if reason:
        issue["details"] = {"coding": [{"system": TAG_SYSTEM, "code": reason}]}
    return {"resourceType": "OperationOutcome", "issue": [issue]}


def capability_statement(base_url: str, auth_enabled: bool) -> dict:
    def res(rtype: str, interactions: list[str], extra: Optional[dict] = None) -> dict:
        r = {"type": rtype, "interaction": [{"code": c} for c in interactions]}
        if extra:
            r.update(extra)
        return r

    return {
        "resourceType": "CapabilityStatement",
        "status": "active",
        "date": iso(datetime.now(timezone.utc)),
        "kind": "instance",
        "software": {"name": "GlucoPulse", "version": "1.1.0"},
        "implementation": {"description": "GlucoPulse CGM forecasting FHIR facade", "url": base_url},
        "fhirVersion": "4.0.1",
        "format": ["json"],
        "rest": [{
            "mode": "server",
            "security": {
                "service": [{"coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/restful-security-service",
                    "code": "SMART-on-FHIR"}]}] if auth_enabled else [],
                "description": "SMART Backend Services / bearer JWT. Scopes enforced per resource.",
            },
            "resource": [
                res("Patient", ["read"]),
                res("Observation", ["search-type"], {
                    "searchParam": [
                        {"name": "patient", "type": "reference"},
                        {"name": "date", "type": "date"},
                        {"name": "_count", "type": "number"},
                    ]}),
                res("DocumentReference", ["search-type"], {
                    "searchParam": [
                        {"name": "patient", "type": "reference"},
                        {"name": "_count", "type": "number"},
                    ]}),
                res("AuditEvent", ["search-type"]),
            ],
            "operation": [{
                "name": "forecast",
                "definition": "urn:glucopulse:OperationDefinition/forecast",
            }],
        }],
    }


def smart_configuration(issuer: str, jwks_uri: Optional[str],
                        auth_endpoint: Optional[str], token_endpoint: Optional[str]) -> dict:
    conf: dict[str, Any] = {
        "issuer": issuer,
        "grant_types_supported": ["client_credentials", "authorization_code"],
        "token_endpoint_auth_methods_supported": ["private_key_jwt"],
        "scopes_supported": [
            "launch", "launch/patient", "openid", "fhirUser",
            "patient/Patient.read", "patient/Observation.read",
            "user/Patient.read", "user/Observation.read",
            "system/Patient.read", "system/Observation.read",
            "system/Observation.write", "system/AuditEvent.read",
        ],
        "response_types_supported": ["code"],
        "capabilities": [
            "launch-standalone", "client-confidential-asymmetric",
            "context-standalone-patient", "permission-patient", "permission-user",
            "permission-v1",
        ],
        "code_challenge_methods_supported": ["S256"],
    }
    if jwks_uri:
        conf["jwks_uri"] = jwks_uri
    if auth_endpoint:
        conf["authorization_endpoint"] = auth_endpoint
    if token_endpoint:
        conf["token_endpoint"] = token_endpoint
    return conf


def readings_from_bundle(bundle_json: dict) -> list[tuple[datetime, float]]:
    """Extract (time, mg/dL) from a Bundle of CGM Observations, oldest first.

    Accepts mg/dL and mmol/L (UCUM) -- EHRs outside the US report mmol/L.
    Anything else (wrong code, no value, unknown unit) is skipped, not coerced.
    Retracted readings (`entered-in-error`/`cancelled`) are skipped. Forecast
    Observations (model-forecast/AIAST-tagged) are skipped so a round-tripped
    bundle can't feed the model its own predictions.
    """
    out: dict[datetime, float] = {}
    for entry in bundle_json.get("entry", []):
        r = entry.get("resource", {})
        if r.get("resourceType") != "Observation":
            continue
        if r.get("status") in {"entered-in-error", "cancelled"}:
            continue
        if any(t.get("code") in FORECAST_TAGS for t in r.get("meta", {}).get("tag", [])):
            continue
        codes = {c.get("code") for c in r.get("code", {}).get("coding", [])
                 if c.get("system") == LOINC}
        if CGM_LOINC not in codes:
            continue
        q, when = r.get("valueQuantity"), r.get("effectiveDateTime")
        if not q or not when or "value" not in q:
            continue
        unit = q.get("code") or q.get("unit")
        value = float(q["value"])
        if unit == "mmol/L":
            value *= MGDL_PER_MMOLL
        elif unit != "mg/dL":
            continue
        try:
            out[parse_dt(when)] = value
        except ValueError:
            continue
    return sorted(out.items())
