"""Run the evaluation grid. One result file per (scenario, s_peak, replicate).

  python experiments/run_grid.py --plumbing --out results --reps 3 --scenarios payment-cap0.7 shipping-cap0.5
  python experiments/run_grid.py --plugin cascade.risk:build --out results --reps 30        # real calculator

Order: run the tuning split first (--only-split tuning), tune with experiments/tune.py, then run the test split.
"""
import argparse
import json
from pathlib import Path

from cascade.contract import Budget, Thresholds
from cascade.eval.baselines import B1Gate
from cascade.eval.runner import GridConfig, load_plugin, run_grid
from cascade.eval.stubs import plumbing_registry
from cascade.scenarios import build_scenarios

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="results")
ap.add_argument("--scenarios", nargs="*", help="names; default all")
ap.add_argument("--s-peak", nargs="+", type=float, default=[1.5])
ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 1.5, 2.0])
ap.add_argument("--truth-scales", nargs="+", type=float, default=[1.0, 1.25, 1.5, 1.75, 2.0])
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--base-seed", type=int, default=20260101)
ap.add_argument("--n-heldout", type=int, default=100)
ap.add_argument("--n-ref", type=int, default=1000)
ap.add_argument("--h1-n", nargs="+", type=int, default=[10, 20, 30, 40])
ap.add_argument("--only-split", choices=["tuning", "test"])
ap.add_argument("--window", type=float, help="shorter window (s) for quick checks only; spec D8 is 60")
ap.add_argument("--budget", nargs=5, type=int, metavar=("N_CTRL", "M_FAULT", "N0", "ROUND", "ROUNDS"))
ap.add_argument("--frozen", help="frozen.json from tune.py (thresholds and B1 gate)")
ap.add_argument("--plugin", help="package.module:function returning cascade.contract.MethodRegistry")
ap.add_argument("--plumbing", action="store_true", help="use the placeholder calculator (numbers are meaningless)")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

sim_kw = {} if a.window is None else {"window": a.window, "warmup": min(5.0, a.window / 4), "drain": min(10.0, a.window / 2)}
if a.plugin:
    reg = load_plugin(a.plugin, sim_kw)
elif a.plumbing:
    reg = plumbing_registry(sim_kw)
else:
    ap.error("give --plugin or --plumbing")
kw = {}
if a.frozen:
    fz = json.loads(Path(a.frozen).read_text())
    kw["thresholds"] = Thresholds(**fz["thresholds"])
    kw["b1_gate"] = B1Gate(**fz["b1_gate"])
if a.budget:
    kw["budget"] = Budget(*a.budget)
cfg = GridConfig(
    s_peaks=tuple(a.s_peak), scales=tuple(a.scales), truth_scales=tuple(a.truth_scales), replicates=a.reps,
    base_seed=a.base_seed, n_heldout=a.n_heldout, n_ref=a.n_ref, h1_n=tuple(a.h1_n), 
    sim_kw=sim_kw, only_split=a.only_split, **kw,
)  # fmt: skip
pool = {s.name: s for s in build_scenarios()}
scen = [pool[n] for n in a.scenarios] if a.scenarios else list(pool.values())
print(run_grid(cfg, Path(a.out), reg, scen, force=a.force))
