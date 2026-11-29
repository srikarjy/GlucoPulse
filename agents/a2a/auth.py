"""
Who is calling the A2A server (design section 5.1). This server only checks tokens; a caller's token comes from an
identity provider and goes no further than here.

Modes (GLUCOPULSE_A2A_AUTH_MODE, which has no default):
  jwks  RS256/ES256 against the provider's JWKS; issuer, audience (this server's public URL) and expiry checked.
  dev   HS256 shared secret for local work and tests. The server refuses to bind anything but localhost.

Both modes require a client id (azp or client_id) and a token lifetime of at most 15 minutes.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import jwt

MAX_TTL = 900
DEV_ISSUER = "glucopulse-a2a-dev"
LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class InvalidToken(Exception):
    """Deliberately carries no reason: a caller is never told why a token failed."""


@dataclass(frozen=True)
class Caller:
    client_id: str
    scopes: frozenset[str]


@dataclass(frozen=True)
class Settings:
    mode: str
    audience: str                       # this server's public URL
    issuer: str
    jwks_url: Optional[str] = None
    dev_secret: Optional[str] = None

    def __post_init__(self):
        if self.mode == "jwks":
            if not (self.issuer and self.jwks_url):
                raise RuntimeError("jwks mode needs an issuer and a JWKS URL")
            if not self.audience.startswith("https://"):
                raise RuntimeError("jwks mode needs an https:// public URL")
        elif self.mode == "dev":
            if len(self.dev_secret or "") < 32:
                raise RuntimeError("dev mode needs a secret of at least 32 characters")
        else:
            raise RuntimeError("GLUCOPULSE_A2A_AUTH_MODE must be 'jwks' or 'dev'")

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("GLUCOPULSE_A2A_AUTH_MODE", "")
        return cls(
            mode=mode,
            audience=os.getenv("GLUCOPULSE_A2A_PUBLIC_URL", "http://127.0.0.1:8780"),
            issuer=os.getenv("GLUCOPULSE_A2A_ISSUER", DEV_ISSUER if mode == "dev" else ""),
            jwks_url=os.getenv("GLUCOPULSE_A2A_JWKS_URL") or None,
            dev_secret=os.getenv("GLUCOPULSE_A2A_DEV_SECRET") or None,
        )


def check_bind(settings: Settings, host: str) -> None:
    if settings.mode == "dev" and host not in LOCAL_HOSTS:
        raise RuntimeError("dev mode only binds to localhost")


class Verifier:
    def __init__(self, settings: Settings, signing_key: Optional[Callable[[str], object]] = None):
        self.s = settings
        if signing_key is None and settings.mode == "jwks":
            client = jwt.PyJWKClient(settings.jwks_url, cache_keys=True, timeout=5)

            def signing_key(token):
                return client.get_signing_key_from_jwt(token).key

        self._signing_key = signing_key

    def verify(self, token: str) -> Caller:
        """Blocking: a JWKS cache miss is an HTTP fetch."""
        try:
            if self.s.mode == "jwks":
                key, algorithms = self._signing_key(token), ["RS256", "ES256"]
            else:
                key, algorithms = self.s.dev_secret, ["HS256"]
            claims = jwt.decode(token, key, algorithms=algorithms, audience=self.s.audience, issuer=self.s.issuer,
                                options={"require": ["exp", "iat", "sub", "aud", "iss"]}, leeway=30)
            if int(claims["exp"]) - int(claims["iat"]) > MAX_TTL:
                raise InvalidToken
            client_id = claims.get("azp") or claims.get("client_id")
            scope = claims.get("scope") or claims.get("scp") or []
            scopes = scope.split() if isinstance(scope, str) else scope
            if not isinstance(client_id, str) or not client_id or len(client_id) > 128:
                raise InvalidToken
            return Caller(client_id, frozenset(str(s) for s in scopes))
        except (jwt.PyJWTError, jwt.PyJWKClientError, TypeError, ValueError):
            raise InvalidToken from None


def issue_dev_token(settings: Settings, client_id: str, scopes: str, ttl: int = 300) -> str:
    if settings.mode != "dev":
        raise RuntimeError("dev tokens only exist in dev mode")
    now = int(time.time())
    return jwt.encode({"iss": settings.issuer, "aud": settings.audience, "sub": client_id, "azp": client_id,
                       "scope": scopes, "iat": now, "exp": now + min(ttl, MAX_TTL)},
                      settings.dev_secret, algorithm="HS256")


if __name__ == "__main__":  # pragma: no cover
    import sys

    if len(sys.argv) != 3:
        sys.exit('usage: python -m agents.a2a.auth <client-id> "<scopes>"   (dev mode only)')
    print(issue_dev_token(Settings.from_env(), sys.argv[1], sys.argv[2]))
