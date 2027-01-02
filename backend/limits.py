"""How often someone may do what costs a lot or could be used to guess a password.
Counted in memory: there is one server process, and a restart may start again from zero."""
import ipaddress
import math
import threading
import time

from fastapi import HTTPException, Request

MOST_KEYS = 10_000


class Limit:
    """At most `most` times in `seconds` for each key."""
    def __init__(self, most: int, seconds: int):
        self.most, self.seconds = most, seconds
        self._times: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def use(self, key: str):
        now = time.monotonic()
        with self._lock:
            if len(self._times) > MOST_KEYS:
                self._times = {k: t for k, t in self._times.items() if now - t[-1] < self.seconds}
            times = self._times[key] = [t for t in self._times.get(key, ()) if now - t < self.seconds]
            if len(times) >= self.most:
                wait = math.ceil(self.seconds - (now - times[0]))
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many tries. Please wait {f'{wait} seconds' if wait <= 90 else f'{math.ceil(wait / 60)} minutes'} and try again",
                    headers={"Retry-After": str(wait)},
                )
            times.append(now)

    def forget(self, key: str):
        with self._lock:
            self._times.pop(key, None)


def address_of(request: Request) -> str:
    """Where a request comes from. Behind a proxy that is the last public address in its list; those
    before it are written by the visitor, and could be anything."""
    peer = request.client.host if request.client else ""
    if _is_public(peer):
        return peer
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",")]
    return next((h for h in reversed(hops) if _is_public(h)), peer)


def _is_public(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_global
    except ValueError:
        return False


# The whole campus can share one address, so a single address may sign in often. Guesses at one
# account are few from one address, and limited in total for somebody who keeps changing theirs.
LOGIN_BY_ADDRESS = Limit(300, 5 * 60)
LOGIN_BY_ACCOUNT = Limit(60, 15 * 60)
LOGIN_BY_BOTH = Limit(10, 5 * 60)
AUTO_TAG = Limit(30, 60)
SEARCH = Limit(30, 60)
CLAIM_START = Limit(15, 60)
