"""Shared contract between the risk calculator / agent and the evaluation harness (SPEC v1).

Standard library only, so both sides can import it without pulling in each other's code.

Layout
  FROZEN      Thresholds and RiskReport are exactly the shapes agreed in the hand-off note. Do not edit
              without telling the other side.
  HARNESS     Truth, ResultRow, PosteriorRow, Budget, MethodSeeds, RunSpec and the two Protocols are what the
              harness needs. They add fields, they do not change the frozen ones. Items marked PROPOSED are
              the only places where the harness had to decide something the hand-off note did not say.
  decide()    The spec section 3 rule, written once so both sides use the same function.

Orientation (spec section 1): edge (u, v) means v depends on u, i.e. v calls u. Failures propagate u -> v.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # avoid a runtime import cycle; the harness imports cascade.scenarios itself
    from .scenarios import Scenario

CONTINUE, PAUSE, STOP = "Continue", "Pause", "Stop"
DECISIONS = (CONTINUE, PAUSE, STOP)
SPLITS = ("tuning", "test")

# --------------------------------------------------------------------------------------------------------------
# FROZEN
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Thresholds:  # frozen in spec section 3
    r_continue: float = 0.20
    r_stop: float = 0.50
    delta: float = 0.10


@dataclass(frozen=True)
class RiskReport:
    """What the risk calculator (and every method built on it) returns for one run.

    Conventions the harness relies on:
      * q, P are keyed by service name; P[updated] is P_i. w is keyed by (u, v) edge, u = callee, v = caller.
      * m = -inf when collapsed (spec D5). s_star = 0.0 when the margin is violated at the first grid step (D4).
        Use float("nan") for a quantity a method does not produce (for example B1 has no R, m or s_star).
      * windows_used = early test windows on the updated app consumed by the decision (spec D8: n0 = 10, +10 per
        round, so <= 40). Control and fault windows are a fixed shared cost and are not counted here.
    """

    scenario: str
    s_peak: float
    updated: str
    q: dict[str, float]
    P: dict[str, float]
    w: dict[tuple[str, str], float]
    R: float
    m: float
    s_star: float
    collapsed: bool
    decision: str  # Continue | Pause | Stop
    windows_used: int


def decide(R: float, m: float, collapsed: bool, th: Thresholds) -> str:
    """Spec section 3. Stop if R >= r_stop or m < 0 (collapse gives m = -inf, D5); Continue if R < r_continue
    and m >= delta; otherwise Pause. NaN inputs are an error: a method without R or m must not call this."""
    if math.isnan(R) or math.isnan(m):
        raise ValueError(f"decide() needs finite-or-inf R and m, got R={R}, m={m}")
    if collapsed or m < 0.0 or R >= th.r_stop:
        return STOP
    if R < th.r_continue and m >= th.delta:
        return CONTINUE
    return PAUSE


# --------------------------------------------------------------------------------------------------------------
# HARNESS: what a method is given
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    """Window budgets from spec D8. PROPOSED: n_control = m_fault = 20 (D8 gives m = 20 per edge per scale and
    is silent on control windows; the proposal collects two sets of m windows)."""

    n_control: int = 20
    m_fault: int = 20
    n_early0: int = 10
    n_early_round: int = 10
    max_rounds: int = 3

    @property
    def n_early_max(self) -> int:
        return self.n_early0 + self.max_rounds * self.n_early_round  # 40 with the defaults


@dataclass(frozen=True)
class MethodSeeds:
    """Only the three seeds a method may use. The held-out and reference seeds stay with the harness, so a
    method cannot reach the windows that define the truth (spec section 7: no window serves both purposes)."""

    control: int
    fault: int
    early: int


@dataclass(frozen=True)
class RunSpec:
    """Everything a method gets for one (scenario, s_peak, replicate) run.

    A method must read the application through scenario.model_view() (what the model is told) and may generate
    windows only with cascade.data using `seeds`. It must not touch scenario.base or scenario.updated() to
    observe reality other than through those windows. PROPOSED: `slo` is measured once per scenario by the
    harness (spec D9) and passed in, so every replicate and every method sees the same SLOs.
    """

    scenario: Scenario
    s_peak: float
    scales: tuple[float, ...]
    slo: Mapping[str, float]
    seeds: MethodSeeds
    thresholds: Thresholds
    budget: Budget = field(default_factory=Budget)
    workers: int = 1


class Method(Protocol):
    """A full method: the agent, an ablation, B1, B3 ... Returns its RiskReport for one run."""

    def __call__(self, run: RunSpec) -> RiskReport: ...


class RiskCalculator(Protocol):
    """The deterministic calculator: uses exactly `n_early` early windows on the updated app, no loop.
    B4 (fixed plan) is this function called once with n_early = budget.n_early_max."""

    def __call__(self, run: RunSpec, n_early: int) -> RiskReport: ...


# --------------------------------------------------------------------------------------------------------------
# HARNESS: what is stored
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Truth:
    """Observed outcome on held-out windows (cascade.data.heldout_outcome) plus simulator-only references.

    A, label, collapse and freq are the data.Outcome fields at s_peak. A_by_scale / collapse_by_scale give the
    same on the harness's truth grid and s_true is the observed headroom derived from them (PROPOSED, see
    eval/truth.py: spec section 7 says "error of s* vs observed" but does not define observed s*).
    """

    A: float
    label: str
    collapse: bool
    freq: dict[str, float]
    n_heldout: int
    A_by_scale: dict[float, float] = field(default_factory=dict)
    collapse_by_scale: dict[float, bool] = field(default_factory=dict)
    s_true: float = math.nan
    s_true_censored: bool = False  # True if A stayed below the threshold on the whole truth grid
    q_ref: float = math.nan  # reference q_i(s_peak) from N_ref extra windows (simulator only)
    borderline: bool = False  # D11: bootstrap interval of A crosses a D7 threshold


@dataclass(frozen=True)
class ResultRow:
    """One row per (scenario, s_peak, replicate, method). The key is (run_id, method)."""

    run_id: str
    root_seed: int
    replicate: int
    scenario: str
    split: str  # "tuning" | "test" (spec section 7, seeded 40/60)
    out_of_model: bool
    s_peak: float
    method: str  # "full", "B1".."B4", or an ablation name
    report: RiskReport
    truth: Truth
    truth_mode: str = "shared"  # "shared" (per scenario-scale) or "per_replicate", see docs/eval_notes.md


@dataclass(frozen=True)
class PosteriorRow:
    """One eq. (1) posterior at (scenario, scale, replicate, n), for H1 (coverage and error of P_i).
    q_ref is the simulator-only reference q_i(s) from N_ref extra windows."""

    run_id: str
    root_seed: int
    replicate: int
    scenario: str
    split: str
    out_of_model: bool
    scale: float
    n: int
    k: int
    post_mean: float
    ci_lo: float
    ci_hi: float
    level: float
    q_ref: float


# --------------------------------------------------------------------------------------------------------------
# JSON round trip (non-finite floats and tuple keys are not valid JSON, so they are encoded explicitly)
# --------------------------------------------------------------------------------------------------------------


def enc_float(x: float) -> float | str:
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    return x


def dec_float(x: float | str) -> float:
    return float(x) if isinstance(x, str) else x


def _enc_map(d: Mapping) -> dict:
    return {k: enc_float(v) for k, v in d.items()}


def _dec_map(d: Mapping) -> dict:
    return {k: dec_float(v) for k, v in d.items()}


def report_to_dict(r: RiskReport) -> dict:
    return {
        "scenario": r.scenario, "s_peak": r.s_peak, "updated": r.updated,
        "q": _enc_map(r.q), "P": _enc_map(r.P),
        "w": {f"{u}->{v}": enc_float(x) for (u, v), x in r.w.items()},
        "R": enc_float(r.R), "m": enc_float(r.m), "s_star": enc_float(r.s_star),
        "collapsed": bool(r.collapsed), "decision": r.decision, "windows_used": int(r.windows_used),
    }  # fmt: skip


def report_from_dict(d: Mapping) -> RiskReport:
    return RiskReport(
        scenario=d["scenario"], s_peak=float(d["s_peak"]), updated=d["updated"],
        q=_dec_map(d["q"]), P=_dec_map(d["P"]),
        w={tuple(k.split("->")): dec_float(x) for k, x in d["w"].items()},  # type: ignore[misc]
        R=dec_float(d["R"]), m=dec_float(d["m"]), s_star=dec_float(d["s_star"]),
        collapsed=bool(d["collapsed"]), decision=d["decision"], windows_used=int(d["windows_used"]),
    )  # fmt: skip


def truth_to_dict(t: Truth) -> dict:
    return {
        "A": enc_float(t.A), "label": t.label, "collapse": bool(t.collapse), "freq": _enc_map(t.freq),
        "n_heldout": t.n_heldout,
        "A_by_scale": {repr(k): enc_float(v) for k, v in t.A_by_scale.items()},
        "collapse_by_scale": {repr(k): bool(v) for k, v in t.collapse_by_scale.items()},
        "s_true": enc_float(t.s_true), "s_true_censored": bool(t.s_true_censored), "q_ref": enc_float(t.q_ref),
        "borderline": bool(t.borderline),
    }  # fmt: skip


def truth_from_dict(d: Mapping) -> Truth:
    return Truth(
        A=dec_float(d["A"]), label=d["label"], collapse=bool(d["collapse"]), freq=_dec_map(d["freq"]),
        n_heldout=int(d["n_heldout"]),
        A_by_scale={float(k): dec_float(v) for k, v in d["A_by_scale"].items()},
        collapse_by_scale={float(k): bool(v) for k, v in d["collapse_by_scale"].items()},
        s_true=dec_float(d["s_true"]), s_true_censored=bool(d["s_true_censored"]), q_ref=dec_float(d["q_ref"]),
        borderline=bool(d.get("borderline", False)),
    )  # fmt: skip


# --------------------------------------------------------------------------------------------------------------
# HARNESS: how methods are plugged in
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodRegistry:
    """What a plug-in module returns (the harness runs `--plugin package.module:build`, `build()` -> MethodRegistry).

    calculator   the deterministic risk calculator. The harness builds B4 from it (one call, n_early_max windows).
    methods      every other method by result name: "full", "B2", "B3", ablations ("abl_no_verifier", ...).
                 B1 and B4 are added by the harness and must not appear here.
    adaptive     names in `methods` whose decision depends on a threshold-driven loop (the agent and its
                 ablations). Their decisions are never recomputed after threshold tuning: re-run them.
    """

    calculator: RiskCalculator | None = None
    methods: dict[str, Method] = field(default_factory=dict)
    adaptive: tuple[str, ...] = ("full",)
