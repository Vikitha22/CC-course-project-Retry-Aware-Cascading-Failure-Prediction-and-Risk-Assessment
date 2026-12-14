"""Deterministic risk calculator (spec sections 2-3). The only source of probabilities; no LLM here.

Plug into the harness with:  python experiments/run_grid.py --plugin cascade.risk:build
"""
from __future__ import annotations

from . import calibrate, model
from .contract import MethodRegistry, RiskReport, RunSpec, decide
from .estimators import affected_set, edge_weight, post_mean, propagate, risk
from .eval.windows import WindowCache


class RiskCalculator:
    def __init__(self, sim_kw: dict | None = None, p_collapse: float | None = None, workers: int = 1):
        self.cache = WindowCache(sim_kw, workers)  # same seeds give the same windows, so reuse them
        self.p_collapse = p_collapse  # None = model.P_COLLAPSE

    def _counts(self, app, slo, scale, n, seed, forced=()) -> dict[str, tuple[int, int]]:
        y = self.cache.fail_matrix(app, slo, scale, n, seed, forced)
        return {v: (int(y[:, j].sum()), n) for j, v in enumerate(app.services)}

    def load_model(self, run: RunSpec, phi_scales: tuple[float, ...] | None = None) -> model.LoadModel:
        """phi fitted on pre-change control windows; mu, calls and retries as the model is told."""
        sc = run.scenario
        data = calibrate.collect_control(
            sc.base, phi_scales or calibrate.PHI_SCALES or run.scales, run.budget.n_control, run.seeds.control,
            runner=lambda app, s, n, seed, **_: self.cache.windows(app, s, n, seed),
        )  # fmt: skip
        return calibrate.to_load_model(sc.model_view(), {v: calibrate.fit_phi(*xy) for v, xy in data.items()})

    def __call__(self, run: RunSpec, n_early: int) -> RiskReport:
        sc, b, s, i = run.scenario, run.budget, run.s_peak, run.scenario.service
        view = sc.model_view()
        edges = view.edge_list()  # (caller, callee)
        callers: dict[str, list[str]] = {}
        for v, u in edges:
            callers.setdefault(u, []).append(v)

        ctrl = self._counts(sc.base, run.slo, s, b.n_control, run.seeds.control)
        q = {v: post_mean(*ctrl[v]) for v in view.services}
        w: dict[tuple[str, str], float] = {}
        for u in sorted(affected_set(callers, i)):
            if u not in callers:
                continue
            fault = self._counts(sc.base, run.slo, s, b.m_fault, run.seeds.fault, (u,))
            for v in callers[u]:
                est = edge_weight(*fault[v], *ctrl[v])
                w[(u, v)] = 1.0 if est is None else est  # baseline >= B_MAX: assume full propagation
        k, n = self._counts(sc.updated(), run.slo, s, n_early, run.seeds.early)[i]
        P = propagate(edges, q, w, i, post_mean(k, n))
        R = risk(P, sc.c)

        lm = self.load_model(run)
        st = model.stability(lm, s, self.p_collapse)
        s_star = model.headroom(lm, run.thresholds.delta, p_collapse=self.p_collapse)
        return RiskReport(
            scenario=sc.name, s_peak=s, updated=i, q=q, P=P, w=w, R=R, m=st.m, s_star=s_star,
            collapsed=st.collapsed, decision=decide(R, st.m, st.collapsed, run.thresholds), windows_used=n_early,
        )  # fmt: skip


def build(sim_kw: dict | None = None) -> MethodRegistry:
    """Calculator only: the harness adds B1 and B4. The planner, B2 and ablations are in cascade.methods:build."""
    return MethodRegistry(calculator=RiskCalculator(sim_kw), methods={}, adaptive=())
