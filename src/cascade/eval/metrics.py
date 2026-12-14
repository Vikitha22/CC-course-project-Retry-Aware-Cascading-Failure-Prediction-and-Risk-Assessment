"""Metrics from spec section 7, written as sums that can be recombined after a bootstrap resample.

Every metric is a *ratio of sums* (accuracy, MAE, precision, recall, F1, rates) or the Spearman correlation of
per-scenario means. Each row contributes a small vector (numerator, denominator) and the value is
sum(numerator) / sum(denominator) over whatever rows are pooled. This keeps the paired bootstrap exact and fast:
resampling scenarios only re-adds per-scenario subtotals (see bootstrap.py).

Conventions (all configurable through make_metrics):
  * "downstream" = every service v != updated that the method reports a probability for. Services outside the
    affected set A_i carry P_v = q_v and are mostly true negatives, so they barely affect P/R/F1.
  * a service counts as failed in the truth if its held-out failure frequency >= cutoff (default 0.5), and as
    predicted failed if P_v >= cutoff. Spec section 7: "precision/recall/F1 for downstream failures at a 0.5 cut-off".
  * unsafe_approval is the spec's literal wording: predicted Continue while the D7 label is Stop or Pause.
    unsafe_approval_severe counts only label Stop. unnecessary_stop: predicted Stop while the label is Continue.
  * s* error for a censored s_true (A never reached the threshold on the truth grid) is one-sided: only
    under-estimation counts, because s_true is then only a lower bound.
  * rows where a quantity is undefined (NaN, for example B1 has no R) contribute zero to numerator and denominator.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..contract import CONTINUE, STOP

FIN = math.isfinite


def knee_bin(s: float) -> str:
    """Scale distance to the knee (spec-v2)."""
    return "s<1.25" if s < 1.25 else ("1.25<=s<=1.6" if s <= 1.6 else "s>1.6")


@dataclass(frozen=True)
class Metric:
    name: str
    kind: str  # "ratio" | "spearman"
    row_fn: Callable[[pd.DataFrame], np.ndarray]  # (n_rows, 2) for ratio, (n_rows, 3) [x, y, 1] for spearman
    better: str  # "lower" | "higher" | "none"
    description: str = ""

    def combine_ratio(self, S: np.ndarray) -> np.ndarray:
        """S: (..., 2) pooled sums -> ratio (nan when the denominator is 0)."""
        num, den = S[..., 0], S[..., 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)


def _recs(df: pd.DataFrame) -> list[dict]:
    return df.to_dict("records")


def _ratio(fn: Callable[[dict], tuple[float, float]]) -> Callable[[pd.DataFrame], np.ndarray]:
    def row_fn(df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), 2))
        for j, r in enumerate(_recs(df)):
            num, den = fn(r)
            if FIN(num) and FIN(den):
                out[j] = (num, den)
        return out

    return row_fn


def _downstream(r: dict) -> list[str]:
    i = r["updated"]
    return [v for v in r["P"] if v != i and v in r["freq"]]


def _counts(r: dict, cutoff: float) -> tuple[int, int, int]:
    tp = fp = fn = 0
    for v in _downstream(r):
        pred, act = r["P"][v] >= cutoff, r["freq"][v] >= cutoff
        tp += pred and act
        fp += pred and not act
        fn += (not pred) and act
    return tp, fp, fn


def make_metrics(cutoff: float = 0.5, tol: float = 1e-9) -> dict[str, Metric]:
    def acc(r):
        return float(r["decision"] == r["label"]), 1.0

    def unsafe(r):
        return float(r["decision"] == CONTINUE and r["label"] != CONTINUE), 1.0

    def unsafe_severe(r):
        return float(r["decision"] == CONTINUE and r["label"] == STOP), 1.0

    def unnecessary_stop(r):
        return float(r["decision"] == STOP and r["label"] == CONTINUE), 1.0

    def mae_pi(r):
        return (abs(r["P_i"] - r["freq_i"]), 1.0) if FIN(r["P_i"]) and FIN(r["freq_i"]) else (0.0, 0.0)

    def mae_pd(r):
        vs = _downstream(r)
        if not vs:
            return 0.0, 0.0
        return float(np.mean([abs(r["P"][v] - r["freq"][v]) for v in vs])), 1.0

    def prec(r):
        tp, fp, _ = _counts(r, cutoff)
        return float(tp), float(tp + fp)

    def rec(r):
        tp, _, fn = _counts(r, cutoff)
        return float(tp), float(tp + fn)

    def f1(r):
        tp, fp, fn = _counts(r, cutoff)
        return 2.0 * tp, float(2 * tp + fp + fn)

    def mae_ra(r):
        return (abs(r["R"] - r["A"]), 1.0) if FIN(r["R"]) and FIN(r["A"]) else (0.0, 0.0)

    def sstar_err(r):
        if not (FIN(r["s_star"]) and FIN(r["s_true"])):
            return 0.0, 0.0
        if r["s_true_censored"]:
            return max(0.0, r["s_true"] - r["s_star"]), 1.0
        return abs(r["s_star"] - r["s_true"]), 1.0

    def sstar_bias(r):
        ok = FIN(r["s_star"]) and FIN(r["s_true"]) and not r["s_true_censored"]
        return (r["s_star"] - r["s_true"], 1.0) if ok else (0.0, 0.0)

    def sstar_over(r):
        ok = FIN(r["s_star"]) and FIN(r["s_true"]) and not r["s_true_censored"]
        return (float(r["s_star"] > r["s_true"] + tol), 1.0) if ok else (0.0, 0.0)

    def windows(r):
        return float(r["windows_used"]), 1.0

    def spearman_rows(df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), 3))
        for j, r in enumerate(_recs(df)):
            if FIN(r["R"]) and FIN(r["A"]):
                out[j] = (r["R"], r["A"], 1.0)
        return out

    M = Metric
    ms = [
        M("accuracy", "ratio", _ratio(acc), "higher", "decision == D7 label"),
        M("unsafe_approval", "ratio", _ratio(unsafe), "lower", "predicted Continue, label Pause or Stop (spec 7)"),
        M("unsafe_approval_severe", "ratio", _ratio(unsafe_severe), "lower", "predicted Continue, label Stop"),
        M("unnecessary_stop", "ratio", _ratio(unnecessary_stop), "lower", "predicted Stop, label Continue"),
        M("mae_P_updated", "ratio", _ratio(mae_pi), "lower", "|P_i - observed failure frequency of i|"),
        M("mae_P_downstream", "ratio", _ratio(mae_pd), "lower", "mean over downstream v of |P_v - observed freq|"),
        M("precision", "ratio", _ratio(prec), "higher", f"downstream failures at cut-off {cutoff}"),
        M("recall", "ratio", _ratio(rec), "higher", f"downstream failures at cut-off {cutoff}"),
        M("f1", "ratio", _ratio(f1), "higher", f"downstream failures at cut-off {cutoff}"),
        M("mae_R_A", "ratio", _ratio(mae_ra), "lower", "|R - A| at s_peak"),
        M("spearman_R_A", "spearman", spearman_rows, "higher", "Spearman over scenarios of mean R vs mean A"),
        M("s_star_abs_err", "ratio", _ratio(sstar_err), "lower", "|s* - s_true| (one-sided if s_true censored)"),
        M("s_star_bias", "ratio", _ratio(sstar_bias), "none", "s* - s_true; positive = optimistic"),
        M("s_star_overestimate", "ratio", _ratio(sstar_over), "lower", "share of runs with s* > s_true"),
        M("windows_used", "ratio", _ratio(windows), "lower", "early test windows consumed by the decision"),
    ]  # fmt: skip
    return {m.name: m for m in ms}


def make_posterior_metrics() -> dict[str, Metric]:
    """Metrics for H1, computed on PosteriorRow data (eq. 1 interval for q_i against the simulator reference)."""

    def cover(r):
        if not (FIN(r["q_ref"]) and FIN(r["ci_lo"]) and FIN(r["ci_hi"])):
            return 0.0, 0.0
        return float(r["ci_lo"] <= r["q_ref"] <= r["ci_hi"]), 1.0

    def mae(r):
        return (abs(r["post_mean"] - r["q_ref"]), 1.0) if FIN(r["q_ref"]) else (0.0, 0.0)

    def width(r):
        return (r["ci_hi"] - r["ci_lo"], 1.0) if FIN(r["ci_lo"]) and FIN(r["ci_hi"]) else (0.0, 0.0)

    M = Metric
    return {
        "coverage": M("coverage", "ratio", _ratio(cover), "none", "share of intervals containing q_ref"),
        "mae_q_ref": M("mae_q_ref", "ratio", _ratio(mae), "lower", "|posterior mean - q_ref|"),
        "ci_width": M("ci_width", "ratio", _ratio(width), "lower", "mean interval width"),
    }
