"""Small shared utilities."""

from __future__ import annotations

import itertools
import time
from typing import Callable


class FakeClock:
    """Deterministic monotonic-ish clock for LRU ordering tests.

    Starts at ``start`` and advances explicitly via :meth:`advance`; calling
    it returns the current virtual time.  It is also usable as a zero-arg
    callable wherever the store expects a clock.
    """

    def __init__(self, start: float = 1_000_000.0):
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now

    def set(self, value: float) -> float:
        self._now = float(value)
        return self._now


class IdGenerator:
    """Thread-safe monotonically increasing id generator."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        self._counter = itertools.count(1)

    def next(self) -> str:
        return f"{self.prefix}{next(self._counter)}"


def real_clock() -> Callable[[], float]:
    return time.time
