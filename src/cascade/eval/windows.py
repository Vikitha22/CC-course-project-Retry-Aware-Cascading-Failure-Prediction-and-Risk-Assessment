"""Memoised simulator windows for the harness (the simulator itself has no cache).

The simulator guarantees the first n windows of a longer run equal an n-window run (data.py notes), so one cached
long run serves every shorter prefix. Callers that need several prefix lengths must ask for the longest first;
asking for a longer run than cached re-simulates from scratch and replaces the entry.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

import numpy as np

from ..data import fail_matrix
from ..sim import AppSpec, WindowResult, run_windows


def app_key(app: AppSpec) -> str:
    """Stable key for an application spec (dataclasses with dicts are not hashable)."""
    return hashlib.sha256(repr(app).encode()).hexdigest()[:16]


class WindowCache:
    def __init__(self, sim_kw: Mapping | None = None, workers: int = 1):
        self.sim_kw = dict(sim_kw or {})
        self.workers = workers
        self._store: dict[tuple, list[WindowResult]] = {}
        self.simulated = 0  # windows actually simulated (for progress and tests)

    def windows(self, app: AppSpec, scale: float, n: int, seed: int, forced: Iterable[str] = ()) -> list[WindowResult]:
        forced = tuple(sorted(forced))
        key = (app_key(app), round(float(scale), 6), int(seed), forced)
        have = self._store.get(key, [])
        if len(have) < n:
            have = run_windows(app, scale, n, seed, forced=forced, workers=self.workers, **self.sim_kw)
            self.simulated += n
            self._store[key] = have
        return have[:n]

    def fail_matrix(
        self, app: AppSpec, slo: Mapping[str, float], scale: float, n: int, seed: int, forced: Iterable[str] = ()
    ) -> np.ndarray:
        ws = self.windows(app, scale, n, seed, forced)
        return fail_matrix(ws, slo, list(app.services))
