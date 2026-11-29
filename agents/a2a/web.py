"""
The HTTP boundary (design sections 2 and 3.1): authentication, rate limit and body cap before anything reads the
request; a call context that carries no headers worth stealing; and error responses that only ever hold fixed text.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncGenerator

from a2a.auth.user import User
from a2a.server.context import ServerCallContext
from a2a.server.routes.common import ServerCallContextBuilder
from a2a.server.routes.jsonrpc_dispatcher import JsonRpcDispatcher
from a2a.server.request_handlers.response_helpers import build_error_response
from a2a.utils.errors import A2AError
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import gate
from .auth import InvalidToken, Verifier

WINDOW = 60.0
DRAIN_LIMIT = 1_000_000


class RateLimiter:
    """At most `limit` events per key per minute, in this process."""

    def __init__(self, limit: int):
        self.limit, self._hits = limit, {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        if len(self._hits) > 10_000:
            self._hits = {k: q for k, q in self._hits.items() if q and q[-1] > now - WINDOW}
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - WINDOW:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


class Front:
    """ASGI middleware for the RPC endpoint."""

    def __init__(self, app, *, verifier: Verifier, audit, rate_limit: int, max_body: int):
        self.app, self.verifier, self.audit, self.max_body = app, verifier, audit, max_body
        self.callers, self.failures = RateLimiter(rate_limit), RateLimiter(rate_limit)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        started = False

        async def tracked(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self._guard(scope, receive, tracked)
        except Exception:  # noqa: BLE001 - the server would print the traceback, message included
            if not started:
                await JSONResponse({"error": "internal_error"}, 500)(scope, receive, send)

    async def _guard(self, scope, receive, send):
        async def refuse(status: int, error: str, headers=None):
            await JSONResponse({"error": error}, status, headers=headers)(scope, receive, send)

        headers = Request(scope).headers
        scheme, _, token = headers.get("authorization", "").partition(" ")
        try:
            if scheme.lower() != "bearer" or not token.strip():
                raise InvalidToken
            caller = await asyncio.to_thread(self.verifier.verify, token.strip())
        except InvalidToken:
            if not self.failures.allow((scope.get("client") or ("unknown",))[0]):
                return await refuse(429, "rate_limited")
            await self.audit.record("anonymous", "authenticate", "denied", status=401)
            return await refuse(401, "invalid_token", {"WWW-Authenticate": "Bearer"})
        if not self.callers.allow(caller.client_id):
            return await refuse(429, "rate_limited")

        declared = headers.get("content-length", "")
        body, size, more = bytearray(), 0, True
        while more and size <= DRAIN_LIMIT:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk, more = message.get("body", b""), message.get("more_body", False)
            size += len(chunk)
            if size <= self.max_body:
                body.extend(chunk)
        if size > self.max_body or (declared.isdigit() and int(declared) > self.max_body):
            await self.audit.record(caller.client_id, "request", "denied", status=413)
            return await refuse(413, "payload_too_large")

        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        scope.setdefault("state", {})["caller"] = caller
        await self.app(scope, replay, send)


class CallerUser(User):
    def __init__(self, client_id: str):
        self._client_id = client_id

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def user_name(self) -> str:
        return self._client_id


def resolve_owner(context: ServerCallContext) -> str:
    """Task owner = verified client id. The library's default would give every anonymous call the same owner, ''."""
    if not context.user.is_authenticated or not context.user.user_name:
        raise PermissionError("no verified caller")
    return context.user.user_name


class ContextBuilder(ServerCallContextBuilder):
    """Only the protocol version reaches the library; the default passes every header, Authorization included."""

    def build(self, request: Request) -> ServerCallContext:
        return ServerCallContext(
            user=CallerUser(request.state.caller.client_id),
            state={"headers": {"a2a-version": request.headers.get("a2a-version", "")},
                   "gp.send": request.state.send},
        )


def _scrub(response: dict) -> dict:
    if "error" not in response:
        return response
    code = response["error"].get("code")
    return gate.error_body(response.get("id"), code if code in gate.MESSAGES else gate.INTERNAL)


class FixedErrorDispatcher(JsonRpcDispatcher):
    """The library puts str(exception) in error responses. Every error leaving here is rebuilt from its code alone.
    Overrides two private methods of a2a-sdk 1.3.1, which is why that version is pinned."""

    def _generate_error_response(self, request_id, error):
        code = gate.INTERNAL
        if isinstance(error, A2AError):
            code = build_error_response(request_id, error)["error"]["code"]
        elif getattr(error, "code", None) in gate.MESSAGES:
            code = error.code
        return JSONResponse(gate.error_body(request_id, code))

    def _create_response(self, context, handler_result):
        if not isinstance(handler_result, AsyncGenerator):
            return super()._create_response(context, _scrub(handler_result))

        async def scrubbed():
            try:
                async for item in handler_result:
                    yield _scrub(item)
            except Exception as exc:  # noqa: BLE001
                code = gate.INTERNAL
                if isinstance(exc, A2AError):
                    code = build_error_response(None, exc)["error"]["code"]
                yield gate.error_body(context.state.get("request_id"), code)

        return super()._create_response(context, scrubbed())
