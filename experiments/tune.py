"""Tune the section 3 thresholds and the B1 gate on the TUNING split only, then write frozen.json.

  python experiments/tune.py --results results_tuning --out frozen.json
Then run the test split with: run_grid.py --frozen frozen.json --only-split test
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from cascade.eval.baselines import tune_b1_gate, tune_thresholds
from cascade.eval.io import read_results

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="frozen.json")
ap.add_argument("--method", default="B4", help="non-adaptive method whose R and m are used to tune the thresholds")
a = ap.parse_args()
dec, _ = read_results(Path(a.results))
tun = dec[dec["split"] == "tuning"]
fz = {"thresholds": asdict(tune_thresholds(tun, a.method)), "b1_gate": asdict(tune_b1_gate(tun)), "tuned_on": "tuning split only"}
Path(a.out).write_text(json.dumps(fz, indent=1))
print(fz)
