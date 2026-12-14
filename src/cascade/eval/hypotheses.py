"""H1-H4 verdicts, implemented as the "counts as supported if" column of spec section 5.

The numeric margins are spec [CONFIRM] items, so they live in HypothesisConfig, not in the code. Each verdict lists
its criteria with the estimate and CI that decided it. An unsupported hypothesis is still reported with its numbers
(spec: negative results are reported). A criterion whose methods are missing gets passed=None and the hypothesis is
"NOT EVALUABLE" rather than silently skipped.

Interpretations the spec leaves open (all in HypothesisConfig or documented below):
  H1  "90% intervals cover the reference in 85-95% of scenario-scale cells": taken as the pooled coverage over all
      scenario x scale x replicate rows lying in [0.85, 0.95]. The share of cells whose own coverage is in that band
      is reported too, but with ~30 replicates per cell it is noisy (binomial sd ~0.055).
  H2  "CI excludes 0" applies to the MAE criterion. For Spearman and s* error the spec gives a direction only, so the
      point estimate decides and the CI is shown.
  H3  "CI excludes a harmful direction": the upper CI bound of (full - baseline) unsafe approvals must be <= margin,
      and the lower CI bound of the accuracy difference must be >= -margin. Margins default to 0.
  H4  "decision accuracy within 2 pp": full may not be lower than B4 by more than 2 pp (lower CI bound >= -0.02).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .bootstrap import Estimate, Evaluator
from .metrics import make_metrics, make_posterior_metrics

SUPPORTED, NOT_SUPPORTED, NOT_EVALUABLE = "SUPPORTED", "NOT SUPPORTED", "NOT EVALUABLE"


@dataclass(frozen=True)
class HypothesisConfig:
    split: str = "test"
    s_peak: float = 1.5
    # H1
    h1_n: int = 40
    h1_cov_lo: float = 0.85
    h1_cov_hi: float = 0.95
    h1_mae_max: float = 0.05
    # H2
    h2_mae_rel: float = 0.20
    # H3
    h3_unsafe_margin: float = 0.0
    h3_acc_margin: float = 0.0
    # H4
    h4_windows_rel: float = 0.30
    h4_acc_margin: float = 0.02
    # method names
    full: str = "full"
    b1: str = "B1"
    b2: str = "B2"
    b3: str = "B3"
    b4: str = "B4"
    B: int = 10_000
    seed: int = 0


@dataclass
class Criterion:
    name: str
    passed: bool | None
    detail: str
    estimate: Estimate | None = None


@dataclass
class Verdict:
    id: str
    question: str
    status: str
    criteria: list[Criterion] = field(default_factory=list)
    note: str = ""


def _status(cs: list[Criterion]) -> str:
    if any(c.passed is None for c in cs):
        return NOT_EVALUABLE
    return SUPPORTED if all(c.passed for c in cs) else NOT_SUPPORTED


def _need(ev: Evaluator, names: list[str]) -> list[str]:
    have = set(ev.methods())
    return [n for n in names if n not in have]


def _missing(name: str, missing: list[str]) -> Criterion:
    return Criterion(name, None, f"missing method(s): {', '.join(missing)}")


def decision_frame(dec: pd.DataFrame, cfg: HypothesisConfig) -> pd.DataFrame:
    d = dec[(dec["split"] == cfg.split) & np.isclose(dec["s_peak"], cfg.s_peak)]
    return d


def h1(post: pd.DataFrame, cfg: HypothesisConfig) -> Verdict:
    q = f"RQ1: are posterior intervals for q_i calibrated and is P_i accurate at n = {cfg.h1_n}?"
    d = post[(post["split"] == cfg.split) & (post["n"] == cfg.h1_n)] if len(post) else post
    if d.empty:
        return Verdict("H1", q, NOT_EVALUABLE, [Criterion("posterior rows", None, "no posterior rows for this split and n")])
    ev = Evaluator(d.assign(method="eq1"), make_posterior_metrics(), cfg.B, cfg.seed)
    cov, mae = ev.estimate("eq1", "coverage"), ev.estimate("eq1", "mae_q_ref")
    cells = d.assign(c=((d["ci_lo"] <= d["q_ref"]) & (d["q_ref"] <= d["ci_hi"])).astype(float)).groupby(["scenario", "scale"])["c"].mean()
    in_band = float(((cells >= cfg.h1_cov_lo) & (cells <= cfg.h1_cov_hi)).mean())
    cs = [
        Criterion(
            f"pooled coverage of the {d['level'].iloc[0]:.0%} interval in [{cfg.h1_cov_lo}, {cfg.h1_cov_hi}]",
            bool(cfg.h1_cov_lo <= cov.point <= cfg.h1_cov_hi),
            f"coverage {cov}; {in_band:.0%} of {len(cells)} scenario-scale cells individually in band",
            cov,
        ),
        Criterion(f"MAE of P_i vs q_ref <= {cfg.h1_mae_max}", bool(mae.point <= cfg.h1_mae_max), f"MAE {mae}", mae),
    ]
    return Verdict("H1", q, _status(cs), cs)


def h2(dec: pd.DataFrame, cfg: HypothesisConfig) -> Verdict:
    q = "RQ2: do traffic-dependent, retry-aware weights beat fixed (load-blind) weights?"
    ev = Evaluator(decision_frame(dec, cfg), make_metrics(), cfg.B, cfg.seed)
    miss = _need(ev, [cfg.full, cfg.b2])
    if miss:
        return Verdict("H2", q, NOT_EVALUABLE, [_missing("full vs B2", miss)])
    rel = ev.compare(cfg.full, cfg.b2, "mae_P_downstream", "rel_reduction")
    dif = ev.compare(cfg.full, cfg.b2, "mae_P_downstream", "diff")
    sp = ev.compare(cfg.full, cfg.b2, "spearman_R_A", "diff")
    se = ev.compare(cfg.full, cfg.b2, "s_star_abs_err", "diff")
    cs = [
        Criterion(
            f"MAE of P_v lower by >= {cfg.h2_mae_rel:.0%} and CI of the difference excludes 0",
            bool(rel.point >= cfg.h2_mae_rel and dif.hi < 0),
            f"relative reduction {rel}; absolute difference {dif}", rel,
        ),
        Criterion("Spearman(R, A) higher", bool(sp.point > 0), f"difference (full - B2) {sp}", sp),
        Criterion("error of s* lower", bool(se.point < 0), f"difference (full - B2) {se}", se),
    ]  # fmt: skip
    return Verdict("H2", q, _status(cs), cs)


def h3(dec: pd.DataFrame, cfg: HypothesisConfig) -> Verdict:
    q = "RQ3: is the verifier-checked agent at least as safe and accurate as B1 and an unchecked LLM (B3)?"
    ev = Evaluator(decision_frame(dec, cfg), make_metrics(), cfg.B, cfg.seed)
    cs: list[Criterion] = []
    for base in (cfg.b1, cfg.b3):
        miss = _need(ev, [cfg.full, base])
        if miss:
            cs.append(_missing(f"full vs {base}", miss))
            continue
        un = ev.compare(cfg.full, base, "unsafe_approval", "diff")
        ac = ev.compare(cfg.full, base, "accuracy", "diff")
        cs.append(Criterion(
            f"vs {base}: unsafe approvals not higher (CI upper <= {cfg.h3_unsafe_margin})",
            bool(un.hi <= cfg.h3_unsafe_margin), f"difference (full - {base}) {un}", un))  # fmt: skip
        cs.append(Criterion(
            f"vs {base}: accuracy not lower (CI lower >= -{cfg.h3_acc_margin})",
            bool(ac.lo >= -cfg.h3_acc_margin), f"difference (full - {base}) {ac}", ac))  # fmt: skip
    return Verdict("H3", q, _status(cs), cs)


def h4(dec: pd.DataFrame, cfg: HypothesisConfig) -> Verdict:
    q = "RQ4: does uncertainty-driven testing reach the decision with fewer windows than a fixed plan (B4)?"
    ev = Evaluator(decision_frame(dec, cfg), make_metrics(), cfg.B, cfg.seed)
    miss = _need(ev, [cfg.full, cfg.b4])
    if miss:
        return Verdict("H4", q, NOT_EVALUABLE, [_missing("full vs B4", miss)])
    wr = ev.compare(cfg.full, cfg.b4, "windows_used", "rel_reduction")
    ac = ev.compare(cfg.full, cfg.b4, "accuracy", "diff")
    cs = [
        Criterion(f">= {cfg.h4_windows_rel:.0%} fewer windows than B4", bool(wr.point >= cfg.h4_windows_rel), f"relative reduction {wr}", wr),
        Criterion(
            f"accuracy within {cfg.h4_acc_margin * 100:g} pp of B4 (CI lower >= -{cfg.h4_acc_margin})",
            bool(ac.lo >= -cfg.h4_acc_margin), f"difference (full - B4) {ac}", ac,
        ),
    ]  # fmt: skip
    return Verdict("H4", q, _status(cs), cs)


def evaluate_hypotheses(dec: pd.DataFrame, post: pd.DataFrame, cfg: HypothesisConfig | None = None) -> list[Verdict]:
    cfg = cfg or HypothesisConfig()
    return [h1(post, cfg), h2(dec, cfg), h3(dec, cfg), h4(dec, cfg)]


def verdicts_markdown(vs: list[Verdict], cfg: HypothesisConfig) -> str:
    lines = [
        f"# Hypothesis verdicts (split={cfg.split}, s_peak={cfg.s_peak}, B={cfg.B}, bootstrap over scenarios)\n",
        "| ID | Status | Criterion | Result |", "|---|---|---|---|",
    ]  # fmt: skip
    for v in vs:
        for k, c in enumerate(v.criteria):
            mark = {True: "pass", False: "fail", None: "n/a"}[c.passed]
            lines.append(f"| {v.id if k == 0 else ''} | {v.status if k == 0 else ''} | {c.name} | {mark}: {c.detail} |")
    return "\n".join(lines) + "\n"


def verdicts_json(vs: list[Verdict]) -> list[dict]:
    def est(e: Estimate | None):
        return None if e is None else {"point": e.point, "lo": e.lo, "hi": e.hi, "n_valid": e.n_valid, "n_scenarios": e.n_scenarios}

    return [
        {"id": v.id, "question": v.question, "status": v.status,
         "criteria": [{"name": c.name, "passed": c.passed, "detail": c.detail, "estimate": est(c.estimate)} for c in v.criteria]}
        for v in vs
    ]  # fmt: skip
