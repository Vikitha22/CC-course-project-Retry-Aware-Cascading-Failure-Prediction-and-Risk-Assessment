"""Baselines that need no risk-calculator internals (B1, B4) and threshold tuning (spec sections 3 and 6).

B1  release gate on P_i alone. Same early-window budget as B4 so the comparison isolates the value of the model
    (propagation + headroom), not the test budget. PROPOSED: n = budget.n_early_max = 40. Two thresholds on P_i,
    tuned on the tuning split only.
B4  fixed plan: the risk calculator called once with n_early = budget.n_early_max, no loop.

Tuning uses ground-truth labels, so it refuses any row that is not in the tuning split.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..contract import CONTINUE, PAUSE, STOP, Method, RiskCalculator, RiskReport, RunSpec, Thresholds
from ..estimators import post_mean
from .windows import WindowCache

CODE = {CONTINUE: 0, PAUSE: 1, STOP: 2}
NAMES = np.array([CONTINUE, PAUSE, STOP])


# ---- decision rules ---------------------------------------------------------------------------------------------
def decide_array(R: np.ndarray, m: np.ndarray, collapsed: np.ndarray, th: Thresholds) -> np.ndarray:
    """Vectorised contract.decide (tested equal to it). Returns int codes 0=Continue, 1=Pause, 2=Stop."""
    R, m, collapsed = np.asarray(R, float), np.asarray(m, float), np.asarray(collapsed, bool)
    if np.isnan(R).any() or np.isnan(m).any():
        raise ValueError("decide_array needs R and m without NaN")
    stop = collapsed | (m < 0.0) | (R >= th.r_stop)
    cont = (~stop) & (R < th.r_continue) & (m >= th.delta)
    return np.where(stop, 2, np.where(cont, 0, 1))


@dataclass(frozen=True)
class B1Gate:
    """Continue if P_i < t_continue, Stop if P_i >= t_stop, otherwise Pause. Provisional defaults until tuned."""

    t_continue: float = 0.20
    t_stop: float = 0.50

    def __post_init__(self):
        if not (0.0 <= self.t_continue <= self.t_stop <= 1.0):
            raise ValueError(f"need 0 <= t_continue <= t_stop <= 1, got {self}")

    def decide(self, p_i: float) -> str:
        return STOP if p_i >= self.t_stop else (CONTINUE if p_i < self.t_continue else PAUSE)

    def decide_array(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        return np.where(p >= self.t_stop, 2, np.where(p < self.t_continue, 0, 1))


# ---- methods ----------------------------------------------------------------------------------------------------
def make_b1(gate: B1Gate, cache: WindowCache, n: int | None = None) -> Method:
    def run(rs: RunSpec) -> RiskReport:
        sc = rs.scenario
        n_ = rs.budget.n_early_max if n is None else n
        updated = sc.updated()  # harness code is allowed to observe reality; a Method must go through windows
        fm = cache.fail_matrix(updated, rs.slo, rs.s_peak, n_, rs.seeds.early)
        j = list(updated.services).index(sc.service)
        p_i = post_mean(int(fm[:, j].sum()), n_)
        return RiskReport(
            scenario=sc.name, s_peak=rs.s_peak, updated=sc.service, q={}, P={sc.service: p_i}, w={},
            R=math.nan, m=math.nan, s_star=math.nan, collapsed=False, decision=gate.decide(p_i), windows_used=n_,
        )  # fmt: skip

    return run


def make_b4(calculator: RiskCalculator) -> Method:
    def run(rs: RunSpec) -> RiskReport:
        n = rs.budget.n_early_max
        rep = calculator(rs, n)
        if rep.windows_used != n:
            raise ValueError(f"B4 calculator reported windows_used={rep.windows_used}, expected exactly {n}")
        return rep

    return run


# ---- tuning (tuning split only) ----------------------------------------------------------------------------------
def _require_tuning(df: pd.DataFrame) -> None:
    bad = df.loc[df["split"] != "tuning", "scenario"].unique()
    if len(bad):
        raise ValueError(f"tuning may only use the tuning split; got rows from {list(bad)[:5]}")


def _score(pred: np.ndarray, label: np.ndarray) -> tuple[float, float, float]:
    """(accuracy, unsafe-approval rate, unnecessary-stop rate) for int-coded decisions and labels."""
    acc = float((pred == label).mean())
    unsafe = float(((pred == 0) & (label != 0)).mean())
    unnec = float(((pred == 2) & (label == 0)).mean())
    return acc, unsafe, unnec


def tune_b1_gate(df: pd.DataFrame, step: float = 0.01) -> B1Gate:
    """Grid-search (t_continue, t_stop) on B1 rows of the tuning split.

    Objective: decision accuracy; ties broken by fewer unsafe approvals, then fewer unnecessary stops, then the
    smaller thresholds, so the result is deterministic."""
    _require_tuning(df)
    d = df[df["method"] == "B1"]
    if d.empty:
        raise ValueError("no B1 rows to tune on")
    p = d["P_i"].to_numpy(float)
    y = d["label"].map(CODE).to_numpy()
    grid = np.round(np.arange(0.0, 1.0 + step / 2, step), 6)
    best, best_key = B1Gate(), None
    for tc in grid:
        for ts in grid[grid >= tc]:
            acc, unsafe, unnec = _score(B1Gate(float(tc), float(ts)).decide_array(p), y)
            key = (-acc, unsafe, unnec, float(tc), float(ts))
            if best_key is None or key < best_key:
                best_key, best = key, B1Gate(float(tc), float(ts))
    return best


def tune_thresholds(df: pd.DataFrame, method: str = "B4") -> Thresholds:
    """Grid-search the spec section 3 thresholds on rows of a *non-adaptive* method (default B4) in the tuning
    split. Same objective and tie-breaks as tune_b1_gate. Re-run the adaptive agent afterwards with the frozen
    thresholds: its test-window path depends on them, so its decisions cannot be recomputed from stored R and m."""
    _require_tuning(df)
    d = df[df["method"] == method]
    if d.empty:
        raise ValueError(f"no {method} rows to tune on")
    R, m = d["R"].to_numpy(float), d["m"].to_numpy(float)
    col = d["collapsed"].to_numpy(bool)
    y = d["label"].map(CODE).to_numpy()
    best, best_key = Thresholds(), None
    for rc in np.round(np.arange(0.05, 0.4001, 0.05), 6):
        for rs in np.round(np.arange(0.30, 0.8001, 0.05), 6):
            if rs <= rc:
                continue
            for dl in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
                th = Thresholds(float(rc), float(rs), float(dl))
                acc, unsafe, unnec = _score(decide_array(R, m, col, th), y)
                key = (-acc, unsafe, unnec, th.r_continue, th.r_stop, th.delta)
                if best_key is None or key < best_key:
                    best_key, best = key, th
    return best


def redecide(
    df: pd.DataFrame, thresholds: Thresholds, gate: B1Gate | None = None, rule_methods: tuple[str, ...] = ("B4",)
) -> pd.DataFrame:
    """Recompute decisions of rule-based methods under frozen thresholds. B1 uses `gate` on its stored P_i.
    Adaptive methods are returned unchanged (re-run them instead)."""
    out = df.copy()
    for meth in rule_methods:
        sel = out["method"] == meth
        if sel.any():
            codes = decide_array(out.loc[sel, "R"], out.loc[sel, "m"], out.loc[sel, "collapsed"], thresholds)
            out.loc[sel, "decision"] = NAMES[codes]
    if gate is not None:
        sel = out["method"] == "B1"
        if sel.any():
            out.loc[sel, "decision"] = NAMES[gate.decide_array(out.loc[sel, "P_i"].to_numpy(float))]
    return out


def with_windows(rep: RiskReport, n: int) -> RiskReport:
    return replace(rep, windows_used=n)
