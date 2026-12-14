"""Fit phi_v (D6) from control windows and build the model's view of an application.

phi_v maps utilisation x = lam_v / mu_v to the probability that an attempt fails for a reason local to v
(see sim.py: local_fail). Monotone non-decreasing, range [0,1], fitted by isotonic regression on binned
control windows, saturating at the last observed value beyond the fitted range. `x_max` records that range;
model.stability() treats lam/mu > x_max as collapse (D5).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression

from .model import Call, LoadModel
from .sim import AppSpec, run_windows

TABLE = 4001
# Scales of the control windows used to fit phi. None = the spec set S. Changing it needs a spec-v2 entry.
PHI_SCALES: tuple[float, ...] | None = None


@dataclass(frozen=True, eq=False)
class FittedPhi:
    xs: np.ndarray
    ys: np.ndarray
    dys: np.ndarray
    x_max: float

    def __call__(self, x: float) -> float:
        return float(np.interp(x, self.xs, self.ys))  # clamps to end values: saturating

    def d(self, x: float) -> float:
        return 0.0 if x > self.x_max else float(np.interp(x, self.xs, self.dys))


def fit_phi(x: Sequence[float], y: Sequence[float], bins: int = 40) -> FittedPhi:
    """Isotonic fit of local failure rate y on utilisation x, smoothed by a monotone (PCHIP) interpolant."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 4 or np.ptp(x) <= 0:
        raise ValueError("need at least 4 control windows spanning a range of utilisation")
    order = np.argsort(x)
    x, y = x[order], y[order]
    nb = max(2, min(bins, len(x) // 3))
    chunks = np.array_split(np.arange(len(x)), nb)
    bx = np.array([x[c].mean() for c in chunks])
    by = np.array([y[c].mean() for c in chunks])
    bw = np.array([len(c) for c in chunks], float)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    fy = iso.fit_transform(bx, by, sample_weight=bw)
    ux, inv = np.unique(bx, return_inverse=True)
    uy = np.array([fy[inv == k].mean() for k in range(len(ux))])
    if len(ux) < 2:
        raise ValueError("control windows do not span a range of utilisation")
    x_max = float(ux[-1])
    pch = PchipInterpolator(ux, uy, extrapolate=False)
    grid = np.linspace(0.0, x_max, TABLE)
    ys = np.clip(np.where(grid < ux[0], uy[0], pch(np.clip(grid, ux[0], x_max))), 0.0, 1.0)
    dys = np.where(grid < ux[0], 0.0, np.clip(pch.derivative()(np.clip(grid, ux[0], x_max)), 0.0, None))
    return FittedPhi(grid, ys, dys, x_max)


def collect_control(
    app: AppSpec, scales: Iterable[float], n_per_scale: int, seed: int, workers: int = 1, runner=run_windows, **kw
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per service: arrays (x = observed lam/mu, y = local failure rate) over fault-free windows."""
    xs: dict[str, list[float]] = {v: [] for v in app.services}
    ys: dict[str, list[float]] = {v: [] for v in app.services}
    for s in scales:
        for w in runner(app, s, n_per_scale, seed, workers=workers, **kw):
            for v, sv in app.services.items():
                if w.count[v] >= 5:
                    xs[v].append(w.rate(v) / sv.mu)
                    ys[v].append(w.local_fail_rate[v])
    return {v: (np.array(xs[v]), np.array(ys[v])) for v in app.services}


def fit_phis(app: AppSpec, scales: Iterable[float], n_per_scale: int, seed: int, **kw) -> dict[str, FittedPhi]:
    data = collect_control(app, scales, n_per_scale, seed, **kw)
    return {v: fit_phi(x, y) for v, (x, y) in data.items()}


def to_load_model(app: AppSpec, phi: Mapping[str, object]) -> LoadModel:
    """The model's view of `app`: capacities, nominal external load, call fractions and configured retries."""
    return LoadModel(
        mu={n: s.mu for n, s in app.services.items()},
        lam_nom={n: app.entry.get(n, 0.0) for n in app.services},
        calls=[Call(e.caller, e.callee, e.a, e.retries) for e in app.edges],
        phi=dict(phi),
    )
