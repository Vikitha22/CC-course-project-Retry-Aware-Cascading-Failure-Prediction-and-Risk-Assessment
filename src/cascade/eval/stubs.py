"""Plumbing stand-ins so the harness runs end to end before the real risk calculator exists.

PlumbingCalculator is NOT the real model: it is eqs. (1)-(3) and (6) with weights measured at s_peak (load-blind),
plus a made-up margin and headroom derived from R. Its m and s* are placeholders. Never read hypothesis results
produced with it; swap it for the real calculator through a plug-in (cascade.contract.MethodRegistry).
"""
from __future__ import annotations

import math

from ..contract import PAUSE, MethodRegistry, RiskReport, RunSpec, decide
from ..data import control_counts, early_counts, fault_counts
from ..estimators import affected_set, edge_weight, post_mean, propagate, risk


class PlumbingCalculator:
    def __init__(self, sim_kw: dict | None = None):
        self.kw = dict(sim_kw or {})

    def __call__(self, run: RunSpec, n_early: int) -> RiskReport:
        sc, b, s = run.scenario, run.budget, run.s_peak
        view, i = sc.model_view(), sc.service  # what the model is told (spec: methods read model_view only)
        edges = view.edge_list()  # (caller, callee)
        callers: dict[str, list[str]] = {}
        for v, u in edges:
            callers.setdefault(u, []).append(v)
        aff = affected_set(callers, i)
        # windows come from the pre-change app (control, fault) and the updated app (early), via cascade.data
        ctrl = control_counts(sc.base, run.slo, s, b.n_control, run.seeds.control, workers=run.workers, **self.kw)
        q = {v: post_mean(*ctrl[v]) for v in view.services}
        w: dict[tuple[str, str], float] = {}
        for u in sorted(aff):
            if not callers.get(u):
                continue
            fc = fault_counts(sc.base, run.slo, u, s, b.m_fault, run.seeds.fault, workers=run.workers, **self.kw)
            for v in callers[u]:
                if v in aff:
                    est = edge_weight(*fc[v], *ctrl[v])
                    w[(u, v)] = 0.0 if est is None else est
        k, n = early_counts(sc.updated(), run.slo, i, s, n_early, run.seeds.early, workers=run.workers, **self.kw)
        P = propagate(edges, q, w, i, post_mean(k, n))
        R = risk(P, sc.c)
        m = 1.0 - R  # placeholder
        s_star = max(0.0, round(2.0 * (1.0 - 2.0 * R), 2))  # placeholder
        th = run.thresholds
        return RiskReport(
            scenario=sc.name, s_peak=s, updated=i, q=q, P=P, w=w, R=R, m=m, s_star=s_star, collapsed=False,
            decision=decide(R, m, False, th), windows_used=n_early,
        )  # fmt: skip


def plumbing_registry(sim_kw: dict | None = None) -> MethodRegistry:
    """calculator + a 'full' stand-in that adds early windows round by round until the decision is not Pause."""
    calc = PlumbingCalculator(sim_kw)

    def full(run: RunSpec) -> RiskReport:
        b = run.budget
        n, rep = b.n_early0, None
        for _ in range(b.max_rounds + 1):
            rep = calc(run, n)
            if rep.decision != PAUSE or n >= b.n_early_max:
                break
            n += b.n_early_round
        assert rep is not None
        return rep

    return MethodRegistry(calculator=calc, methods={"full": full}, adaptive=("full",))


__all__ = ["PlumbingCalculator", "plumbing_registry", "math"]
