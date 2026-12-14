"""Label every scenario with the D7 rule at s_peak and print the balance.

usage: python experiments/scenario_table.py [--n 100] [--lo 0] [--hi 99] [--scale 1.5] [--seed 0] [--workers 1]
Appends one JSON line per scenario to results/scenario_labels.jsonl (results/ is git-ignored).
"""
import argparse
import json
import pathlib
import time

from cascade.data import heldout_outcome, window_seeds
from cascade.scenarios import build_scenarios, candidate_pool
from cascade.sim import measure_slo

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--lo", type=int, default=0)
ap.add_argument("--hi", type=int, default=999)
ap.add_argument("--scale", type=float, default=1.5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--pool", action="store_true", help="label the whole candidate pool, not just the selected set")
a = ap.parse_args()

pathlib.Path("results").mkdir(exist_ok=True)
slo_cache: dict[int, dict] = {}
seeds = window_seeds(a.seed)
for sc in (candidate_pool() if a.pool else build_scenarios())[a.lo : a.hi]:
    t = time.time()
    key = id(sc.base)
    if key not in slo_cache:
        slo_cache[key] = measure_slo(sc.base, seed=seeds.control, n=10, workers=a.workers)
    o = heldout_outcome(sc.updated(), slo_cache[key], sc.c, a.scale, a.n, seeds.heldout, workers=a.workers)
    row = {"name": sc.name, "A": round(o.A, 3), "collapse": o.collapse, "label": o.label,
           "failing": {v: round(f, 2) for v, f in o.freq.items() if f > 0}, "sec": round(time.time() - t, 1)}
    print(json.dumps(row))
    with open("results/scenario_labels.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
