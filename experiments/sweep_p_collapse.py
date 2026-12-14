"""P_COLLAPSE sweep, stratified errors and borderline flags. TUNING SPLIT ONLY.

  python experiments/sweep_p_collapse.py --workers 4        # writes sweep_output.txt
  python experiments/sweep_p_collapse.py --smoke            # plumbing check, numbers meaningless

Each value is tried twice: phi fitted on the spec scales, and on an extended range that reaches saturation.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from cascade.contract import CONTINUE, Budget, MethodSeeds, RunSpec, decide  # noqa: E402
from cascade.data import bootstrap_borderline, heldout_outcome, window_seeds  # noqa: E402
from cascade.eval.metrics import knee_bin  # noqa: E402
from cascade.eval.runner import GridConfig, replicate_root  # noqa: E402
from cascade.model import stability  # noqa: E402
from cascade.risk import RiskCalculator  # noqa: E402
from cascade.scenarios import build_scenarios, split_scenarios  # noqa: E402
from cascade.sim import measure_slo  # noqa: E402

VALUES = (0.99, 0.9, 0.7, 0.5)
PHI = {"spec (1,1.5,2)": (1.0, 1.5, 2.0), "extended (to 3.5)": (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)}


def pick(rows):
    """Highest value with zero stable-in-failed cases; among values with identical results, the lowest."""
    zero = [r for r in rows if r[1] == 0]
    if not zero:
        return None
    best = max(zero)
    return min(r[0] for r in zero if r[2:4] == best[2:4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    cfg, budget, sim_kw, n_held = GridConfig(), Budget(), {}, 100
    if a.smoke:
        a.reps, n_held, budget = 1, 6, Budget(n_control=6, m_fault=4, n_early0=4, n_early_round=0, max_rounds=0)
        sim_kw = {"window": 8.0, "warmup": 2.0, "drain": 3.0}
    pool = {s.name: s for s in build_scenarios()}
    tuning, _ = split_scenarios(list(pool.values()), cfg.split_seed)
    names = tuning[:1] if a.smoke else tuning

    calc = RiskCalculator(sim_kw, workers=a.workers)
    cells = {(k, p): [] for k in PHI for p in VALUES}  # (stable_in_failed, correct, unsafe, p_triggered, at_peak)
    errors, border = [], []
    for name in names:
        sc = pool[name]
        slo = measure_slo(sc.base, seed=cfg.slo_seed, n=cfg.n_slo, workers=a.workers, **sim_kw)
        for s in cfg.scales:
            o = heldout_outcome(sc.updated(), slo, sc.c, s, n_held, window_seeds(cfg.truth_seed).heldout,
                                workers=a.workers, **sim_kw)  # fmt: skip
            flag = bootstrap_borderline(o.r_obs)
            if flag:
                border.append(f"{name} s={s:g} A={o.A:.3f} label={o.label}")
            for rep in range(a.reps):
                ws = window_seeds(replicate_root(cfg.base_seed, rep))
                run = RunSpec(sc, s, cfg.scales, slo, MethodSeeds(ws.control, ws.fault, ws.early), cfg.thresholds,
                              budget)  # fmt: skip
                r = calc(run, budget.n_early_max)
                down = [abs(r.P[v] - o.freq[v]) for v in r.P if v != sc.service]
                errors.append((knee_bin(s), flag, abs(r.P[sc.service] - o.freq[sc.service]),
                               float(np.mean(down)), abs(r.R - o.A)))  # fmt: skip
                for label, scales in PHI.items():
                    lm = calc.load_model(run, scales)
                    for pc in VALUES:
                        st = stability(lm, s, pc)
                        d = decide(r.R, st.m, st.collapsed, cfg.thresholds)
                        cells[label, pc].append((
                            o.collapse and st.m >= cfg.thresholds.delta, d == o.label,
                            d == CONTINUE and o.label != CONTINUE, max(st.p.values()) >= pc, s == 1.5,
                        ))  # fmt: skip
        print(f"done {name}", flush=True)

    out = [f"TUNING split only: {len(names)} scenarios, reps={a.reps}" + ("  [SMOKE: meaningless]" if a.smoke else "")]
    for label in PHI:
        out += [f"\nphi = {label}", "P_COLLAPSE  stable-in-failed(all s)  accuracy@1.5  unsafe@1.5  p>=value fired"]
        rows = []
        for pc in VALUES:
            c = np.array(cells[label, pc], float)
            peak = c[c[:, 4] == 1]
            rows.append((pc, int(c[:, 0].sum()), round(float(peak[:, 1].mean()), 3), int(peak[:, 2].sum())))
            out.append(f"{pc:<12}{rows[-1][1]:<27}{rows[-1][2]:<14}{rows[-1][3]:<12}{int(c[:, 3].sum())}")
        fired = any(np.array(cells[label, pc], float)[:, 3].any() for pc in VALUES)
        choice = pick(rows)
        out.append("-> p never reached any value: the sweep cannot choose" if not fired else
                   f"-> rule picks {choice}" if choice is not None else "-> no value reaches zero: keep 0.5")  # fmt: skip

    out += ["\nMean absolute error (same for every P_COLLAPSE and phi range)",
            "knee bin        subset         n     P_i    downstream  |R-A|"]  # fmt: skip
    for b in ("overall", "s<1.25", "1.25<=s<=1.6", "s>1.6"):
        for subset in ("all", "no_borderline"):
            e = [x[2:] for x in errors if b in ("overall", x[0]) and (subset == "all" or not x[1])]
            vals = "".join(f"{v:<12.3f}"[:12] for v in np.mean(e, axis=0)) if e else "-"
            out.append(f"{b:<16}{subset:<15}{len(e):<6}{vals}")
    out += [f"\nBorderline scenario-scales ({len(border)}):"] + (border or ["none"])
    text = "\n".join(out)
    print(text)
    Path("sweep_smoke.txt" if a.smoke else "sweep_output.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
