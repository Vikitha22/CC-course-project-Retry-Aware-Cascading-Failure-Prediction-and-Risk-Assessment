"""Synthetic result tables in the harness schema, with effect sizes you choose.

Used to test the metrics, bootstrap, hypothesis logic and figures without running the simulator, and to check that
the bootstrap CIs cover a known truth. The numbers say nothing about the real system.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from ..contract import CONTINUE, PAUSE, STOP, Thresholds
from ..data import label_from
from .baselines import NAMES, decide_array

SERVICES = ("svc0", "svc1", "svc2", "svc3", "svc4", "svc5")
IMPORTANCE = np.array([5, 4, 3, 3, 2, 1], float)

# default per-method noise on the predicted probabilities (smaller = better predictor)
DEFAULT_NOISE = {"full": 0.05, "B2": 0.12, "B3": 0.20, "B4": 0.05, "B1": 0.10}
DEFAULT_WINDOWS = {"full": 25.0, "B2": 40.0, "B3": 40.0, "B4": 40.0, "B1": 40.0}


def make_results(
    n_scen: int = 24,
    n_rep: int = 10,
    seed: int = 0,
    noise: Mapping[str, float] | None = None,
    windows: Mapping[str, float] | None = None,
    s_peak: float = 1.5,
    h1_ns: tuple[int, ...] = (10, 20, 30, 40),
    scales: tuple[float, ...] = (1.0, 1.5, 2.0),
    level: float = 0.9,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    noise = {**DEFAULT_NOISE, **(noise or {})}
    windows = {**DEFAULT_WINDOWS, **(windows or {})}
    rng = np.random.default_rng(seed)
    th = Thresholds()
    dec_rows, post_rows = [], []
    for s in range(n_scen):
        name = f"sc{s:02d}"
        split = "tuning" if s < round(0.4 * n_scen) else "test"
        oom = s % 5 == 4
        # latent truth: updated service frequency, downstream frequencies, observed A
        freq = np.clip(rng.beta(0.7, 1.2, size=len(SERVICES)), 0, 1)
        A = float((IMPORTANCE * freq).sum() / IMPORTANCE.sum())
        collapse = bool(A > 0.45 and rng.random() < 0.5)
        label = label_from(A, collapse)
        s_true = float(np.clip(1.0 + 2.0 * (0.5 - A) + rng.normal(0, 0.05), 0.0, 3.0))
        q_ref = {sc: float(np.clip(freq[0] + 0.1 * (sc - 1.0) * rng.normal(), 0.02, 0.98)) for sc in scales}
        for rep in range(n_rep):
            run_id = f"{name}__s{s_peak:g}__rep{rep:03d}"
            for method in noise:
                P = np.clip(freq + rng.normal(0, noise[method], size=len(SERVICES)), 0, 1)
                R = float((IMPORTANCE * P).sum() / IMPORTANCE.sum())
                m = float(1.0 - R + rng.normal(0, noise[method]))
                s_star = float(np.clip(s_true + rng.normal(0, 4 * noise[method]), 0.0, 4.0))
                col = bool(m < 0)
                code = int(decide_array([R], [m], [col], th)[0])
                dec_rows.append({
                    "run_id": run_id, "root_seed": int(rng.integers(1 << 31)), "replicate": rep, "scenario": name,
                    "split": split, "out_of_model": oom, "s_peak": s_peak, "truth_mode": "shared", "method": method,
                    "updated": SERVICES[0], "decision": str(NAMES[code]), "R": R, "m": m, "s_star": s_star,
                    "collapsed": col, "windows_used": int(max(1, round(windows[method] + rng.normal(0, 3)))),
                    "P": dict(zip(SERVICES, P.tolist())), "q": {}, "w": {}, "P_i": float(P[0]),
                    "A": A, "label": label, "collapse": collapse, "freq": dict(zip(SERVICES, freq.tolist())),
                    "freq_i": float(freq[0]), "n_heldout": 100, "s_true": s_true, "s_true_censored": False,
                    "q_ref": q_ref[s_peak],
                })  # fmt: skip
            for sc in scales:
                for n in h1_ns:
                    k = int(rng.binomial(n, q_ref[sc]))
                    a, b = 1 + k, 1 + n - k
                    lo, hi = stats.beta.ppf([(1 - level) / 2, 1 - (1 - level) / 2], a, b)
                    post_rows.append({
                        "run_id": run_id, "root_seed": 0, "replicate": rep, "scenario": name, "split": split,
                        "out_of_model": oom, "scale": sc, "n": n, "k": k, "post_mean": a / (a + b),
                        "ci_lo": float(lo), "ci_hi": float(hi), "level": level, "q_ref": q_ref[sc],
                    })  # fmt: skip
    return pd.DataFrame(dec_rows), pd.DataFrame(post_rows)


__all__ = ["make_results", "SERVICES", "CONTINUE", "PAUSE", "STOP", "math"]
