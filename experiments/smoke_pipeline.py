"""End-to-end smoke test: simulator -> estimators (eq. 1, 2, 3, 6) -> predicted R vs observed A.

usage: python experiments/smoke_pipeline.py [scenario-name ...] [--scale 1.5] [--root 0] [--n-ctrl 10] [--m 10]
                                            [--n-early 20] [--n-held 20] [--workers 1]
Uses the four independent window sets of spec section 7. No load model here (that is the next step).
"""
import argparse

from cascade.data import control_counts, early_counts, fault_counts, heldout_outcome, window_seeds
from cascade.estimators import affected_set, edge_weight, post_mean, propagate, risk
from cascade.scenarios import build_scenarios
from cascade.sim import measure_slo

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="*", default=["payment-cap0.7", "shipping-cap0.5"])
ap.add_argument("--scale", type=float, default=1.5)
ap.add_argument("--root", type=int, default=0)
ap.add_argument("--n-ctrl", type=int, default=10)
ap.add_argument("--m", type=int, default=10)
ap.add_argument("--n-early", type=int, default=20)
ap.add_argument("--n-held", type=int, default=20)
ap.add_argument("--workers", type=int, default=1)
a = ap.parse_args()

pool = {s.name: s for s in build_scenarios()}
seeds = window_seeds(a.root)
kw = dict(workers=a.workers)
for name in a.names:
    sc = pool[name]
    base, upd, i = sc.base, sc.updated(), sc.service
    slo = measure_slo(base, seed=seeds.control, n=10, **kw)
    edges = base.edge_list()  # (caller, callee)
    callers: dict[str, list[str]] = {}
    for v, u in edges:
        callers.setdefault(u, []).append(v)
    aff = affected_set(callers, i)

    ctrl = control_counts(base, slo, a.scale, a.n_ctrl, seeds.control, **kw)  # (a)
    q = {v: post_mean(*ctrl[v]) for v in base.services}
    w = {}
    for u in sorted(aff):  # (b) fault windows only for callees inside the affected set
        if not callers.get(u):
            continue
        fc = fault_counts(base, slo, u, a.scale, a.m, seeds.fault, **kw)
        for v in callers[u]:
            if v in aff:
                est = edge_weight(*fc[v], *ctrl[v])
                w[(u, v)] = 0.0 if est is None else est
    k, n = early_counts(upd, slo, i, a.scale, a.n_early, seeds.early, **kw)  # (c)
    P = propagate(edges, q, w, i, post_mean(k, n))
    R = risk(P, sc.c)
    o = heldout_outcome(upd, slo, sc.c, a.scale, a.n_held, seeds.heldout, **kw)  # (d)

    print(f"\n== {name} at s={a.scale}: k/n for {i} = {k}/{n}")
    print("   w:", {f"{u}->{v}": round(x, 2) for (u, v), x in w.items()})
    print(f"   {'service':10s} {'q':>6s} {'P_v':>6s} {'observed':>9s}")
    for v in base.services:
        print(f"   {v:10s} {q[v]:6.2f} {P[v]:6.2f} {o.freq[v]:9.2f}")
    print(f"   R (predicted) = {R:.3f}   A (observed) = {o.A:.3f}   D7 label = {o.label}")
