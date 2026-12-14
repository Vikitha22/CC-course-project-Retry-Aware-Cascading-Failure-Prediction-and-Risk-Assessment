"""Window sets, counts, observed outcomes and ground-truth labels (SPEC v1 section 7, D7, D8).

Four window sets are generated from independent seeds, so no window serves both prediction and checking:
  (a) control   -> q_v, b_v, phi_v          (pre-change app, fault-free)
  (b) fault     -> w_uv                     (pre-change app, u forced to fail)
  (c) early     -> k, n for P_i             (updated app)
  (d) held-out  -> y_v, A, label            (updated app)
plus a reference set (N_ref windows, updated app) used only for interval-coverage checks.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .sim import AppSpec, WindowResult, run_windows

CONTINUE, PAUSE, STOP = "Continue", "Pause", "Stop"
D7_STOP, D7_CONTINUE = 0.50, 0.20  # D7 ground-truth label thresholds (not the decision-rule thresholds)
COLLAPSE_R, COLLAPSE_RUN = 0.5, 3


@dataclass(frozen=True)
class WindowSeeds:
    control: int
    fault: int
    early: int
    heldout: int
    reference: int


def window_seeds(root: int) -> WindowSeeds:
    """Five independent seeds spawned from one recorded root seed."""
    kids = np.random.SeedSequence(int(root)).spawn(5)
    return WindowSeeds(*[int(k.generate_state(1)[0]) for k in kids])


def fail_matrix(ws: list[WindowResult], slo: Mapping[str, float], names: list[str]) -> np.ndarray:
    """(n_windows, n_services) boolean: did service v fail in window t."""
    out = np.zeros((len(ws), len(names)), bool)
    for t, w in enumerate(ws):
        f = w.failed(slo)
        out[t] = [f[v] for v in names]
    return out


def _counts(ws, slo, names) -> dict[str, tuple[int, int]]:
    y = fail_matrix(ws, slo, names)
    return {v: (int(y[:, j].sum()), len(ws)) for j, v in enumerate(names)}


def control_counts(app: AppSpec, slo, scale: float, n: int, seed: int, **kw) -> dict[str, tuple[int, int]]:
    """(k, n) of failed windows per service, pre-change app, no fault."""
    return _counts(run_windows(app, scale, n, seed, **kw), slo, list(app.services))


def fault_counts(app: AppSpec, slo, u: str, scale: float, m: int, seed: int, **kw) -> dict[str, tuple[int, int]]:
    """(k, m) of failed windows per service while u is forced to fail for the whole window."""
    return _counts(run_windows(app, scale, m, seed, forced=(u,), **kw), slo, list(app.services))


def early_counts(updated: AppSpec, slo, i: str, scale: float, n: int, seed: int, **kw) -> tuple[int, int]:
    """(k, n) for the updated service i from early test windows on the updated app."""
    return control_counts(updated, slo, scale, n, seed, **kw)[i]


def reference_rate(updated: AppSpec, slo, i: str, scale: float, n_ref: int, seed: int, **kw) -> float:
    """Simulator-only reference q_i(s): failure frequency of i over N_ref extra windows."""
    k, n = early_counts(updated, slo, i, scale, n_ref, seed, **kw)
    return k / n


def collapse_from(r_obs: np.ndarray, thresh: float = COLLAPSE_R, run: int = COLLAPSE_RUN) -> bool:
    """D7: R_obs >= 0.5 for `run` consecutive held-out windows."""
    streak = 0
    for x in r_obs:
        streak = streak + 1 if x >= thresh else 0
        if streak >= run:
            return True
    return False


def label_from(A: float, collapse: bool) -> str:
    """D7: Stop if A >= 0.50 or collapse; Continue if A < 0.20 and no collapse; else Pause."""
    if collapse or A >= D7_STOP:
        return STOP
    if A < D7_CONTINUE:
        return CONTINUE
    return PAUSE


def bootstrap_borderline(r_obs: np.ndarray, B: int = 10_000, seed: int = 0, level: float = 0.95) -> bool:
    """D11: True if the bootstrap interval of A (resampling held-out windows) crosses 0.20 or 0.50."""
    r = np.asarray(r_obs, float)
    idx = np.random.default_rng(seed).integers(0, len(r), size=(B, len(r)))
    lo, hi = np.quantile(r[idx].mean(axis=1), [(1 - level) / 2, (1 + level) / 2])
    return bool(any(lo < t <= hi for t in (D7_CONTINUE, D7_STOP)))


@dataclass
class Outcome:
    names: list[str]
    y: np.ndarray  # (N, V) failure indicators
    freq: dict[str, float]  # observed per-service failure frequency
    r_obs: np.ndarray  # (N,) importance-weighted failed fraction per window
    A: float  # mean of r_obs = sum_v c_v freq_v / sum_v c_v
    collapse: bool
    label: str


def heldout_outcome(updated: AppSpec, slo, c: Mapping[str, float], scale: float, N: int, seed: int, **kw) -> Outcome:
    names = list(updated.services)
    ws = run_windows(updated, scale, N, seed, **kw)
    y = fail_matrix(ws, slo, names)
    cw = np.array([c[v] for v in names], float)
    r_obs = (y * cw).sum(axis=1) / cw.sum()
    A = float(r_obs.mean())
    col = collapse_from(r_obs)
    return Outcome(names, y, {v: float(y[:, j].mean()) for j, v in enumerate(names)}, r_obs, A, col, label_from(A, col))
