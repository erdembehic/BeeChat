"""Hız sınırlayıcılar: kullanıcı başına (reddeden) ve giden API için (bekleten)."""
from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    """hit() izin varsa 0.0, aksi halde kaç saniye sonra denenmesi gerektiğini döndürür."""

    def __init__(self, limit: int, window: float):
        self.limit = limit
        self.window = window
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._ops = 0

    def hit(self, key: str) -> float:
        if self.limit <= 0:
            return 0.0
        now = time.monotonic()
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] <= now - self.window:
                dq.popleft()
            if len(dq) >= self.limit:
                return max(dq[0] + self.window - now, 0.1)
            dq.append(now)
            self._ops += 1
            if self._ops % 1024 == 0:
                self._gc(now)
            return 0.0

    def _gc(self, now: float) -> None:
        for k in [k for k, d in self._hits.items() if not d or d[-1] <= now - self.window]:
            del self._hits[k]


class GateTimeout(RuntimeError):
    pass


class RateGate:
    """Dakikada en fazla `rpm` çağrıya izin verir; fazlasını sırada bekletir."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, timeout: float = 60.0) -> None:
        if self.rpm <= 0:
            return
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                now = time.monotonic()
                while self._calls and self._calls[0] <= now - 60.0:
                    self._calls.popleft()
                if len(self._calls) < self.rpm:
                    self._calls.append(now)
                    return
                wait = self._calls[0] + 60.0 - now
            if time.monotonic() + wait > deadline:
                raise GateTimeout("Giden istek kotası dolu.")
            time.sleep(min(wait, 1.0) + 0.01)
