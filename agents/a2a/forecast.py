"""
The forecast skill (design sections 4.3, 4.4 and 5.2). Called by agents/a2a/executor.py.

It asks the token issuer for a token for this task and patient, has the FHIR facade forecast from its own readings, and
passes the Bundle on only if it is what was asked for. It computes no glucose value and writes no number of its own:
the one value in the summary is the time of the last input reading. Nothing the other services say reaches the caller
except that Bundle; every failure is one of the fixed codes.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit

import httpx

from .auth import LOCAL_HOSTS
from .executor import SkillRequest, TaskFailure
from .facade_token import FacadeTokenClient, FacadeTokenError
from .grants import Grants

POPULATION = "t1d-aid"  # what the model was trained on
MAX_REPLY = 256 * 1024
HORIZON_GAP = timedelta(minutes=30)  # between the 30- and 60-minute forecasts
FHIR_JSON = "application/fhir+json"
SUMMARY = (
    "Research forecast of glucose 30 and 60 minutes after the last input reading ({last}). The model was trained on "
    "people with type 1 diabetes on automated insulin delivery; the patient is encoded as unknown to it, and insulin "
    "and carbohydrate inputs were absent. Synthetic test data. Not a measurement, not a diagnosis, and not for dosing.")
REASONS = {"stale-data": "stale_data", "incomplete-data": "incomplete_data", "implausible-data": "incomplete_data"}


class ForecastSkill:
    def __init__(self, grants: Grants, *, facade_url: str, issuer_url: str, issuer_secret: str,
                 timeout: float = 15.0):
        self.grants, self.facade_url, self.timeout = grants, facade_url.rstrip("/"), timeout
        self.tokens = FacadeTokenClient(issuer_url, issuer_secret)

    async def __call__(self, request: SkillRequest) -> list[dict]:
        if self.grants.populations.get(request.patient) != POPULATION:  # decided before any data is asked for
            raise TaskFailure("unsupported_population")
        try:
            token = await self.tokens.token(patient=request.patient, task_id=request.task_id, caller=request.caller)
        except FacadeTokenError:
            raise TaskFailure("upstream_unavailable") from None
        status, raw = await self._ask_facade(request.patient, token)
        if status != 200:
            raise TaskFailure(_failure(status, raw))
        try:
            bundle = json.loads(raw)
            last = _check(bundle, request.patient)
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            raise TaskFailure("internal_error") from None
        return [{"data": bundle, "mediaType": FHIR_JSON},
                {"text": SUMMARY.format(last=last), "mediaType": "text/plain"}]

    async def _ask_facade(self, patient: str, token: str) -> tuple[int, bytes]:
        url = f"{self.facade_url}/fhir/Patient/{patient}/$forecast"
        raw = bytearray()
        try:
            # No redirects and no proxy settings from the environment: the token goes to the facade or nowhere.
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False, trust_env=False) as http:
                async with http.stream("POST", url, headers={"Authorization": f"Bearer {token}",
                                                             "Accept": FHIR_JSON}) as reply:
                    async for chunk in reply.aiter_bytes():
                        raw.extend(chunk)
                        if len(raw) > MAX_REPLY:
                            raise TaskFailure("internal_error")
                    return reply.status_code, bytes(raw)
        except httpx.HTTPError:
            raise TaskFailure("upstream_unavailable") from None


def _failure(status: int, raw: bytes) -> str:
    if 300 <= status < 400 or status >= 500:
        return "upstream_unavailable"
    if status == 404:  # granted here, but the facade holds no readings for this patient
        return "incomplete_data"
    if status == 422:
        try:
            return REASONS[json.loads(raw)["issue"][0]["details"]["coding"][0]["code"]]
        except (KeyError, IndexError, TypeError, ValueError, RecursionError):
            pass
    return "internal_error"


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("not the forecast that was asked for")


def _check(bundle: dict, patient: str) -> str:
    """Returns the time of the last input reading. Raises for anything but two labelled forecasts for this patient,
    with the model and provenance that go with them."""
    _require(bundle["resourceType"] == "Bundle")
    resources = [entry["resource"] for entry in bundle["entry"]]
    _require(sorted(r["resourceType"] for r in resources) == ["Device", "Observation", "Observation", "Provenance"])
    times = []
    for resource in resources:
        _require(any(c.get("code") == "HTEST" for c in resource["meta"]["security"]))  # synthetic data only
        if resource["resourceType"] == "Provenance":  # which readings the forecast came from
            _require(any(e.get("role") == "source" for e in resource["entity"]))
        if resource["resourceType"] != "Observation":
            continue
        _require(resource["status"] == "preliminary")
        _require(resource["subject"]["reference"] == f"Patient/{patient}")
        _require(any(t.get("code") == "model-forecast" for t in resource["meta"]["tag"]))
        when = datetime.fromisoformat(resource["effectiveDateTime"])
        _require(when.tzinfo is not None)
        times.append((when, resource["method"]["text"]))
    (first, method), (second, _) = sorted(times)
    _require(second - first == HORIZON_GAP)
    _require("T+30 " in method)  # the stated reading time is counted back from this forecast
    return (first - HORIZON_GAP).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_url(name: str, value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme == "https" and parts.hostname:
        return value
    if parts.scheme == "http" and parts.hostname in LOCAL_HOSTS:
        return value
    raise RuntimeError(f"{name} must be https, or http on localhost: tokens travel over it")


def skills_from_env(grants: Grants) -> dict:
    """The forecast skill when all three settings are present, none when none is, and no start in between."""
    names = ("GLUCOPULSE_A2A_FACADE_URL", "GLUCOPULSE_A2A_TOKEN_ISSUER_URL", "GLUCOPULSE_A2A_TOKEN_ISSUER_SECRET")
    values = [os.getenv(name) for name in names]
    if not any(values):
        return {}
    if not all(values):
        raise RuntimeError("the forecast needs all of " + ", ".join(names))
    facade, issuer, secret = values
    if len(secret) < 32:
        raise RuntimeError(f"{names[2]} needs at least 32 characters")
    return {"forecast": ForecastSkill(grants, facade_url=_safe_url(names[0], facade),
                                      issuer_url=_safe_url(names[1], issuer), issuer_secret=secret)}
