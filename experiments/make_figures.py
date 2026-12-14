"""Results -> tables, verdicts and figures. Run as `make figures`.

Applies frozen.json (if given) to the rule-based methods (B1, B4 and any method not listed as adaptive in config.json)
before computing anything; adaptive methods keep the decisions they made at run time.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from cascade.contract import Thresholds
from cascade.eval.baselines import B1Gate, redecide
from cascade.eval.figures import make_all, metrics_table
from cascade.eval.hypotheses import HypothesisConfig, evaluate_hypotheses, verdicts_json, verdicts_markdown
from cascade.eval.io import read_results
from cascade.eval.metrics import knee_bin

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="figures")
ap.add_argument("--frozen")
ap.add_argument("--s-peak", type=float, default=1.5)
ap.add_argument("--B", type=int, default=10_000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

res, out = Path(a.results), Path(a.out)
cfg_file = json.loads((res / "config.json").read_text())
dec, post = read_results(res, cfg_file["config_hash"])
if a.frozen:
    fz = json.loads(Path(a.frozen).read_text())
    rule = tuple(m for m in cfg_file["methods"] if m not in cfg_file["adaptive"] and m != "B1")
    dec = redecide(dec, Thresholds(**fz["thresholds"]), B1Gate(**fz["b1_gate"]), rule)
out.mkdir(parents=True, exist_ok=True)
hc = HypothesisConfig(s_peak=a.s_peak, B=a.B, seed=a.seed)
vs = evaluate_hypotheses(dec, post, hc)
(out / "verdicts.md").write_text(verdicts_markdown(vs, hc))
(out / "verdicts.json").write_text(json.dumps(verdicts_json(vs), indent=1))
test = dec[(dec["split"] == "test") & ((dec["s_peak"] - a.s_peak).abs() < 1e-9)]
tab = metrics_table(test, a.B, a.seed)
tab.to_csv(out / "metrics_table.csv", index=False)
# every table with and without borderline scenario-scales; error tables also by distance to the knee
flag = dec[["scenario", "s_peak", "borderline"]].drop_duplicates()
border = set(zip(flag[flag["borderline"]]["scenario"], flag[flag["borderline"]]["s_peak"].round(6)))
keep = [(s, round(p, 6)) not in border for s, p in zip(dec["scenario"], dec["s_peak"])]
(out / "borderline.txt").write_text("".join(f"{s} s={p:g}\n" for s, p in sorted(border)) or "none\n")
(out / "verdicts_no_borderline.md").write_text(verdicts_markdown(evaluate_hypotheses(dec[keep], post[[
    (s, round(p, 6)) not in border for s, p in zip(post["scenario"], post["scale"])]], hc), hc))
parts = []
for subset, d in (("all", dec), ("no_borderline", dec[keep])):
    d = d[d["split"] == "test"]
    groups = [("overall", d)] + list(d.groupby(d["s_peak"].map(knee_bin)))
    parts += [metrics_table(g, a.B, a.seed).assign(subset=subset, knee=name) for name, g in groups if len(g)]
pd.concat(parts).to_csv(out / "metrics_by_knee.csv", index=False)
files = make_all(dec, post, out, a.B, a.seed, "test", a.s_peak)
print(f"wrote {len(files)} figure files, metrics_table.csv, verdicts.md/json to {out}")
