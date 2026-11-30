"""
The identity provider's signing keys (design section 5.1). A bad token must be cheap: no caller may be able to make
other callers wait on a slow or dead provider. The provider here is a stub whose answers are held back by an event.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from agents.a2a.auth import KEY_LIFETIME, RETRY_AFTER, InvalidToken, KeyCache, Settings, Verifier


class Provider:
    """What the provider would answer. `hold` blocks fetches until `release` is set."""

    def __init__(self):
        self.keys, self.fetches, self.down, self.hold = {"good": "key-1"}, 0, False, False
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self):
        self.fetches += 1
        self.entered.set()
        if self.hold:
            self.release.wait(5)
        if self.down:
            raise OSError("provider unreachable")
        return dict(self.keys)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def provider():
    p = Provider()
    yield p
    p.release.set()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(provider, clock):
    return KeyCache(provider, clock)


def refused(cache, kid):
    with pytest.raises(InvalidToken):
        cache.key(kid)
    return True


def test_a_known_key_is_served_without_asking_again(cache, provider):
    assert [cache.key("good") for _ in range(5)] == ["key-1"] * 5 and provider.fetches == 1


def test_a_slow_fetch_blocks_one_caller_and_nobody_else(cache, provider, clock):
    cache.key("good")
    clock.now += RETRY_AFTER
    provider.hold = True
    provider.entered.clear()
    with ThreadPoolExecutor(1) as pool:
        stuck = pool.submit(refused, cache, "unknown-0")
        assert provider.entered.wait(5)
        for i in range(1, 20):  # each returns while the first fetch is still held
            assert refused(cache, f"unknown-{i}")
        assert cache.key("good") == "key-1"
        assert provider.fetches == 2 and not stuck.done()
        provider.release.set()
        assert stuck.result()


def test_a_failed_fetch_is_not_repeated_at_once(cache, provider, clock):
    provider.down = True
    for i in range(10):
        refused(cache, f"k-{i}")
    assert provider.fetches == 1
    provider.down = False
    refused(cache, "good")
    clock.now += RETRY_AFTER
    assert cache.key("good") == "key-1" and provider.fetches == 2


def test_a_new_key_is_picked_up_after_the_pause(cache, provider, clock):
    cache.key("good")
    provider.keys["rotated"] = "key-2"
    refused(cache, "rotated")
    clock.now += RETRY_AFTER
    assert cache.key("rotated") == "key-2"


def test_a_withdrawn_key_stops_working_when_the_cache_expires(cache, provider, clock):
    cache.key("good")
    provider.keys = {"other": "key-2"}
    clock.now += KEY_LIFETIME
    refused(cache, "good")


def test_expired_keys_are_not_used_while_the_provider_is_down(cache, provider, clock):
    cache.key("good")
    provider.down = True
    clock.now += KEY_LIFETIME
    refused(cache, "good")


def test_keys_are_renewed_in_the_background_before_they_expire(cache, provider, clock):
    cache.key("good")
    clock.now += KEY_LIFETIME - 30
    provider.hold = True
    provider.entered.clear()
    assert cache.key("good") == "key-1"  # returns although the renewal is held
    assert provider.entered.wait(5)
    provider.release.set()
    cache.wait_for_renewal()
    clock.now += 60  # past the first key set's lifetime
    assert cache.key("good") == "key-1" and provider.fetches == 2


def test_the_verifier_reads_a_real_key_set():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key())), "kid": "good", "use": "sig"}
    fetches = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            fetches.append(1)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"keys": [jwk]}).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        verifier = Verifier(Settings(mode="jwks", audience="https://a2a.test", issuer="https://idp.test",
                                     jwks_url=f"http://127.0.0.1:{server.server_port}/jwks"))
        now = int(time.time())
        claims = {"iss": "https://idp.test", "aud": "https://a2a.test", "sub": "h", "azp": "hospital", "iat": now,
                  "exp": now + 300}

        def token(**header):
            return jwt.encode(claims, key, algorithm="RS256", headers=header)

        assert verifier.verify(token(kid="good")).client_id == "hospital"
        for header in ({"kid": "unknown"}, {}, {"kid": "another"}):
            with pytest.raises(InvalidToken):
                verifier.verify(token(**header))
        with pytest.raises(InvalidToken):
            verifier.verify("not-a-token")
        assert verifier.verify(token(kid="good")).client_id == "hospital" and len(fetches) == 1
    finally:
        server.shutdown()
        server.server_close()
