"""Methods for the evaluation harness: B2, model ablations and the uncertainty-driven planner.

Plug in with:  python experiments/run_grid.py --plugin cascade.methods:build ...

Fixed-plan methods (B2 and the ablations) call the calculator once with n_early_max windows, like B4, so they
isolate one model component at equal budget. The planner ("full") adds early windows one round at a time and stops
when the posterior decision is settled (spec section 4). The LLM only explains a decision; it never changes it, so
the harness scores the planner plus the decision rule (H3 needs B3 and the no-verifier ablation, which need a
hosted model and are NOT built here).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import networkx as nx
import numpy as np

from . import model
from .contract import PAUSE, STOP, MethodRegistry, RiskReport, RunSpec, decide
from .estimators import affected_set, edge_weight, post_mean, propagate, risk
from .eval.baselines import decide_array
from .eval.windows import WindowCache
from .risk import RiskCalculator


# ---- vectorised propagation (used for posterior sampling and the original-eq.(3) ablation) -------------------------
def propagate_many(
    edges: Sequence[tuple[str, str]],
    q: Mapping[str, float],
    w: Mapping[tuple[str, str], float],
    i: str,
    p_i: np.ndarray,
    original: bool = False,
) -> dict[str, np.ndarray]:
    """Eq. (3) for an array of P_i draws. original=False is D2 (product over the affected set only) and equals
    estimators.propagate; original=True is the proposal's form, a product over every callee of v."""
    p_i = np.asarray(p_i, float)
    callers: dict[str, list[str]] = {}
    callees: dict[str, list[str]] = {}
    for v, u in edges:
        callers.setdefault(u, []).append(v)
        callees.setdefault(v, []).append(u)
    aff = affected_set(callers, i)
    g = nx.DiGraph()
    g.add_nodes_from(q)
    g.add_edges_from((u, v) for v, u in edges)  # callee -> caller
    P = {v: np.full_like(p_i, q[v]) for v in q}
    P[i] = p_i
    for v in nx.topological_sort(g):
        if v == i or (not original and v not in aff):
            continue
        prod = np.ones_like(p_i)
        for u in callees.get(v, ()):
            if original or u in aff:
                prod = prod * (1.0 - w[(u, v)] * P[u])
        P[v] = 1.0 - (1.0 - q[v]) * prod
    return P


def risk_many(P: Mapping[str, np.ndarray], c: Mapping[str, float]) -> np.ndarray:
    tot = sum(c.values())
    return sum(c[v] * P[v] for v in c) / tot


# ---- calculator variants ---------------------------------------------------------------------------------------
class VariantCalculator(RiskCalculator):
    """risk.RiskCalculator with switches for the baselines and ablations.

    w_scale  "peak": fault windows at s_peak (the full method). "lowest": at min(run.scales), load-blind (B2).
    eq3      "dedup": D2 (the full method). "original": product over every callee; fault windows for every source.
    retry_term  False: A(p, r) = 1 in the load model (no retry amplification), so m and s* change, R does not.
    """

    def __init__(self, *, w_scale: str = "peak", eq3: str = "dedup", retry_term: bool = True,
                 cache: WindowCache | None = None, **kw):
        super().__init__(**kw)
        if w_scale not in ("peak", "lowest") or eq3 not in ("dedup", "original"):
            raise ValueError("w_scale in {peak, lowest}, eq3 in {dedup, original}")
        if cache is not None:
            self.cache = cache
        self.w_scale, self.eq3, self.retry_term = w_scale, eq3, retry_term

    def early_counts(self, run: RunSpec, n: int) -> tuple[int, int]:
        sc = run.scenario
        return self._counts(sc.updated(), run.slo, run.s_peak, n, run.seeds.early)[sc.service]

    def __call__(self, run: RunSpec, n_early: int) -> RiskReport:
        sc, b, s, i = run.scenario, run.budget, run.s_peak, run.scenario.service
        view = sc.model_view()
        edges = view.edge_list()  # (caller, callee)
        callers: dict[str, list[str]] = {}
        for v, u in edges:
            callers.setdefault(u, []).append(v)
        ctrl = self._counts(sc.base, run.slo, s, b.n_control, run.seeds.control)
        q = {v: post_mean(*ctrl[v]) for v in view.services}
        ws = s if self.w_scale == "peak" else min(run.scales)
        ctrl_w = ctrl if ws == s else self._counts(sc.base, run.slo, ws, b.n_control, run.seeds.control)
        sources = sorted(affected_set(callers, i)) if self.eq3 == "dedup" else sorted(callers)
        w: dict[tuple[str, str], float] = {}
        for u in sources:
            if u not in callers:
                continue
            fault = self._counts(sc.base, run.slo, ws, b.m_fault, run.seeds.fault, (u,))
            for v in callers[u]:
                est = edge_weight(*fault[v], *ctrl_w[v])
                w[(u, v)] = 1.0 if est is None else est  # baseline >= B_MAX: assume full propagation
        k, n = self.early_counts(run, n_early)
        p_i = post_mean(k, n)
        if self.eq3 == "dedup":
            P = propagate(edges, q, w, i, p_i)
        else:
            P = {v: float(x[0]) for v, x in propagate_many(edges, q, w, i, np.array([p_i]), original=True).items()}
        R = risk(P, sc.c)
        lm = self.load_model(run)
        if not self.retry_term:
            lm = replace(lm, calls=[replace(c, r=0) for c in lm.calls])
        st = model.stability(lm, s, self.p_collapse)
        s_star = model.headroom(lm, run.thresholds.delta, p_collapse=self.p_collapse)
        return RiskReport(
            scenario=sc.name, s_peak=s, updated=i, q=q, P=P, w=w, R=R, m=st.m, s_star=s_star,
            collapsed=st.collapsed, decision=decide(R, st.m, st.collapsed, run.thresholds), windows_used=n_early,
        )  # fmt: skip


def make_fixed(calc: VariantCalculator) -> Callable[[RunSpec], RiskReport]:
    """Fixed plan at the maximum early-window budget (same budget as B4)."""

    def run(rs: RunSpec) -> RiskReport:
        n = rs.budget.n_early_max
        rep = calc(rs, n)
        if rep.windows_used != n:
            raise ValueError(f"expected windows_used={n}, got {rep.windows_used}")
        return rep

    return run


# ---- planner ---------------------------------------------------------------------------------------------------
def posterior_probs(calc: VariantCalculator, run: RunSpec, rep: RiskReport, k: int, n: int,
                    draws: int = 2000, seed: int = 0) -> np.ndarray:
    """Probability of each decision (Continue, Pause, Stop) when q_i is drawn from its Beta posterior and everything
    else (weights, m, collapse) is held at the report's values. Draws are seeded, so the planner is deterministic."""
    sc = run.scenario
    rng = np.random.default_rng([abs(int(seed)), n, 7919])
    p_i = rng.beta(1 + k, 1 + n - k, size=draws)
    P = propagate_many(sc.model_view().edge_list(), rep.q, rep.w, sc.service, p_i)
    R = risk_many(P, sc.c)
    codes = decide_array(R, np.full(draws, rep.m), np.full(draws, rep.collapsed), run.thresholds)
    return np.bincount(codes, minlength=3) / draws


def make_planner(
    calc: VariantCalculator,
    kind: str = "uncertainty",
    alpha: float = 0.05,
    escalate_pause: bool = False,
    probs_fn: Callable[..., np.ndarray] = posterior_probs,
) -> Callable[[RunSpec], RiskReport]:
    """Add early windows round by round (spec D8: n0, +round, at most max_rounds extra rounds).

    kind "uncertainty": stop when one decision has posterior probability >= 1 - alpha (the full method).
    kind "point": no uncertainty; stop when the point decision is unchanged between two consecutive rounds
                  (the 'no uncertainty-driven selection' ablation).
    escalate_pause: spec section 4 turns a Pause left after the last round into Stop pending human review. Off by
                  default for scoring (D12) so a true Pause is not scored as a miss; report the count separately.
    """
    if kind not in ("uncertainty", "point"):
        raise ValueError("kind in {uncertainty, point}")

    def run(rs: RunSpec) -> RiskReport:
        b, sc = rs.budget, rs.scenario
        calc.cache.windows(sc.updated(), rs.s_peak, b.n_early_max, rs.seeds.early)  # longest first: later prefixes are free
        n, prev = b.n_early0, None
        for rnd in range(b.max_rounds + 1):
            rep = calc(rs, n)
            if rnd == b.max_rounds:
                break
            if kind == "uncertainty":
                k, _ = calc.early_counts(rs, n)
                if probs_fn(calc, rs, rep, k, n, seed=rs.seeds.early).max() >= 1.0 - alpha:
                    break
            else:
                if prev is not None and rep.decision == prev:
                    break
                prev = rep.decision
            n += b.n_early_round
        if escalate_pause and rep.decision == PAUSE:
            rep = replace(rep, decision=STOP)
        return rep

    return run


def build(sim_kw: dict | None = None, workers: int = 1) -> MethodRegistry:
    cache = WindowCache(sim_kw, workers)  # one cache: every method reuses the same windows
    base = VariantCalculator(cache=cache)
    methods = {
        "full": make_planner(base, "uncertainty"),
        "abl_no_uncertainty": make_planner(base, "point"),
        "B2": make_fixed(VariantCalculator(cache=cache, w_scale="lowest")),
        "abl_no_retry": make_fixed(VariantCalculator(cache=cache, retry_term=False)),
        "abl_orig_eq3": make_fixed(VariantCalculator(cache=cache, eq3="original")),
    }
    return MethodRegistry(calculator=base, methods=methods, adaptive=("full", "abl_no_uncertainty"))
