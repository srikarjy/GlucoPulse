"""
Signs short-lived FHIR facade tokens for the A2A server, for one patient at a time (design section 5.2).

It holds the signing key AND its own list of patients, so a compromised A2A server can only read those. The facade
trusts this service's public key (GLUCOPULSE_AUTH_MODE=jwks) and accepts patient tokens only from the A2A server's
client id (GLUCOPULSE_PATIENT_TOKEN_CLIENTS=glucopulse-a2a). Run it as its own process:

    GLUCOPULSE_ISSUER_URL=http://127.0.0.1:8781 GLUCOPULSE_ISSUER_KEY_FILE=issuer.pem \\
    GLUCOPULSE_ISSUER_CLIENT_SECRET=... GLUCOPULSE_ISSUER_PATIENTS=issuer-patients.json \\
    python -m agents.token_issuer.app

Make a key with: openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out issuer.pem
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path

import jwt
from cryptography.hazmat.primitives import serialization
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from serving.healthcare.audit import AuditLogger

PATIENT_ID = re.compile(r"gp-[0-9a-f]{24}")
NAME = re.compile(r"[A-Za-z0-9._:-]{1,128}")
SCOPE = "patient/Observation.read"
MAX_TTL = 900
MAX_BODY = 4 * 1024


@dataclass(frozen=True)
class IssuerConfig:
    private_key_pem: str
    issuer: str                       # this service's URL; the facade's GLUCOPULSE_ISSUER
    client_secret: str                # shared with the A2A server only
    patients_path: str                # {"patients": ["gp-..."]}
    audit_path: str
    audience: str = "glucopulse-fhir"
    client_id: str = "glucopulse-a2a"
    ttl: int = 300


def build_app(config: IssuerConfig) -> Starlette:
    if len(config.client_secret) < 32:
        raise ValueError("the client secret needs at least 32 characters")
    if not 0 < config.ttl <= MAX_TTL:
        raise ValueError(f"token lifetime must be 1..{MAX_TTL} seconds")
    doc = json.loads(Path(config.patients_path).read_text())
    patients = doc.get("patients") if isinstance(doc, dict) and set(doc) == {"patients"} else None
    if not isinstance(patients, list) or not all(isinstance(p, str) and PATIENT_ID.fullmatch(p) for p in patients):
        raise ValueError('patient list must be {"patients": ["gp-<24 hex>", ...]}')
    allowed = frozenset(patients)
    key = serialization.load_pem_private_key(config.private_key_pem.encode(), password=None)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    kid = hashlib.sha256(jwk["n"].encode()).hexdigest()[:16]
    jwk.update(kid=kid, use="sig", alg="RS256")
    audit = AuditLogger(path=config.audit_path, pg_dsn={})  # its own chain, never the facade's table

    async def record(outcome: str, status: int, patient=None, client=config.client_id, **detail):
        await asyncio.to_thread(
            audit.record, actor=client, client_id=client, action="issue_token",
            resource_type="AccessToken", patient=patient, outcome=outcome, method="POST", path="/token",
            status=status, detail=detail or None)

    async def refuse(status: int, error: str, patient=None, **detail):
        who = {"client": "anonymous"} if status == 401 else {}  # whoever failed to log in is not the A2A server
        await record("denied", status, patient, **who, **detail)
        return JSONResponse({"error": error}, status)

    async def token(request: Request):
        presented = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(presented, f"Bearer {config.client_secret}".encode()):
            return await refuse(401, "invalid_client")
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > MAX_BODY:
                return await refuse(400, "invalid_request")
        try:
            body = json.loads(raw)
            if set(body) != {"patient", "task_id", "caller"}:
                raise ValueError
            patient, task_id, caller = body["patient"], body["task_id"], body["caller"]
            if not (PATIENT_ID.fullmatch(patient) and NAME.fullmatch(task_id) and NAME.fullmatch(caller)):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            return await refuse(400, "invalid_request")
        if patient not in allowed:
            return await refuse(403, "access_denied", patient, task_id=task_id, caller=caller)
        now = int(time.time())
        claims = {
            "iss": config.issuer, "aud": config.audience, "azp": config.client_id,
            "sub": f"a2a-task:{task_id}",  # the facade audit records sub and azp: that joins the two audits
            "scope": SCOPE, "patient": patient, "a2a_task": task_id, "a2a_caller": caller,
            "iat": now, "exp": now + config.ttl,
        }
        access = jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})
        await record("success", 200, patient, task_id=task_id, caller=caller)  # no token leaves unrecorded
        return JSONResponse({"access_token": access, "token_type": "Bearer", "expires_in": config.ttl},
                            headers={"Cache-Control": "no-store"})

    async def jwks(_: Request):
        return JSONResponse({"keys": [jwk]})

    return Starlette(routes=[Route("/token", token, methods=["POST"]), Route("/jwks.json", jwks)])


def read_key(path: str) -> str:
    """The signing key can name any patient, so the file must be readable by this service's user alone."""
    if stat.S_IMODE(os.stat(path).st_mode) & 0o077:
        raise RuntimeError(f"the key file {path} is open to other users: chmod 600 it")
    return Path(path).read_text()


def main() -> None:  # pragma: no cover
    from urllib.parse import urlsplit

    import uvicorn

    def need(name: str) -> str:
        value = os.getenv(name)
        if not value:
            raise RuntimeError(f"{name} must be set")
        return value

    config = IssuerConfig(
        private_key_pem=read_key(need("GLUCOPULSE_ISSUER_KEY_FILE")), issuer=need("GLUCOPULSE_ISSUER_URL"),
        client_secret=need("GLUCOPULSE_ISSUER_CLIENT_SECRET"), patients_path=need("GLUCOPULSE_ISSUER_PATIENTS"),
        audit_path=os.getenv("GLUCOPULSE_ISSUER_AUDIT_PATH", "audit/issuer-audit.jsonl"))
    uvicorn.run(build_app(config), host=os.getenv("GLUCOPULSE_ISSUER_HOST", "127.0.0.1"),
                port=urlsplit(config.issuer).port or 8781)


if __name__ == "__main__":  # pragma: no cover
    main()
