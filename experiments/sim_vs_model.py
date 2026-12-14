"""Compare the fitted fixed point (eq. 4, smallest root) with the simulator on a stressed 2-service chain.

This documents where the load model and the simulator disagree (near the knee, see docs/sim_notes.md).
usage: python experiments/sim_vs_model.py
"""
import numpy as np

from cascade.apps import chain
from cascade.calibrate import fit_phis, to_load_model
from cascade.model import solve, stability
from cascade.sim import run_windows

FAST = dict(window=20.0, warmup=2.0, drain=5.0)
app = chain(n=2, rate=30.0, retries=2, timeout=0.3, servers=2, service_time=0.03)
phis = fit_phis(app, (0.5, 1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0), 12, seed=1, **FAST)
m = to_load_model(app, phis)
print(f"{'s':>5s} {'model lam1':>11s} {'sim lam1':>9s} {'rel err':>8s} {'model p1':>9s} {'sim p1':>7s} {'m':>7s}")
for s in (1.0, 1.5, 1.75, 2.0, 2.25):
    lam, p, _ = solve(m, s)
    ws = run_windows(app, s, 12, seed=99, **FAST)
    sim = np.mean([w.rate("s1") for w in ws])
    lf = np.mean([w.local_fail_rate["s1"] for w in ws])
    print(f"{s:5.2f} {lam['s1']:11.1f} {sim:9.1f} {(lam['s1'] - sim) / sim:8.2f} {p['s1']:9.3f} {lf:7.3f} {stability(m, s).m:7.3f}")
