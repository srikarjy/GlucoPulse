"""
Asking the token issuer for a facade token: one per task, for one patient (design section 5.2). The caller's own
token is never forwarded. Used by the skills. Tokens are never logged.
"""
from __future__ import annotations

import httpx


class FacadeTokenError(Exception):
    pass


class FacadeTokenClient:
    def __init__(self, issuer_url: str, client_secret: str, timeout: float = 5.0):
        self.url, self._secret, self.timeout = issuer_url.rstrip("/") + "/token", client_secret, timeout

    async def token(self, *, patient: str, task_id: str, caller: str) -> str:
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False, trust_env=False) as http:
                reply = await http.post(self.url, json={"patient": patient, "task_id": task_id, "caller": caller},
                                        headers={"Authorization": f"Bearer {self._secret}"})
            if reply.status_code != 200:
                raise FacadeTokenError(f"token issuer answered {reply.status_code}")
            return reply.json()["access_token"]
        except (httpx.HTTPError, KeyError, ValueError):
            raise FacadeTokenError("token issuer unavailable") from None
