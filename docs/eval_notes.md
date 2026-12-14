# Evaluation harness notes (SPEC v1 sections 5-7)

## What is here
| Path | Purpose |
|---|---|
| `src/cascade/contract.py` | Shared contract. **FROZEN** part = `Thresholds`, `RiskReport` exactly as in the hand-off note, plus `decide()` (spec section 3, one copy). The rest (`Truth`, `ResultRow`, `PosteriorRow`, `Budget`, `MethodSeeds`, `RunSpec`, `Method`, `RiskCalculator`, `MethodRegistry`) is what the harness needs. |
| `src/cascade/eval/` | `windows` (cache), `truth`, `baselines` (B1, B4, tuning), `metrics`, `bootstrap`, `hypotheses` (H1-H4), `io`, `runner`, `figures`, `stubs` (placeholder calculator), `synthetic` (test data) |
| `experiments/run_grid.py`, `tune.py`, `make_figures.py` | CLIs |
| `eval.mk` | `make` targets; add `-include eval.mk` to the Makefile |
| `tests/test_eval_core.py`, `test_eval_runner.py` | 21 tests (87 with the simulator's 66 pass) |

Not touched: every simulator file, `risk.py`, `tests/test_risk.py`.

## Plugging in the real calculator
```python
# cascade/risk.py (owner: risk-calculator side)
from cascade.contract import MethodRegistry
def build() -> MethodRegistry:
    return MethodRegistry(calculator=risk_calculator,           # (RunSpec, n_early) -> RiskReport
                          methods={"full": agent, "B2": b2, "B3": b3, "abl_no_verifier": ...},
                          adaptive=("full", "abl_no_verifier", ...))
```
Run: `run_grid.py --plugin cascade.risk:build`. `B1` and `B4` are built by the harness (B4 = the calculator called once with `n_early = budget.n_early_max`; the harness raises if `windows_used != n_early`).

A method gets a `RunSpec` and may generate windows only with `cascade.data` using `run.seeds` (control, fault, early). The held-out and reference seeds never leave the harness. Read the application through `scenario.model_view()`.

## Run order (spec section 3: tune on tuning split only)
1. `run_grid.py --plugin ... --only-split tuning`
2. `tune.py` writes `frozen.json` (thresholds from B4's stored R, m; B1 gate from B1's P_i). It refuses test rows.
3. `run_grid.py --frozen frozen.json --only-split test` (re-runs adaptive methods under frozen thresholds)
4. `make figures` (re-decides B1/B4 under `frozen.json`, then metrics table, `verdicts.md/json`, figures)

Resume: a run file is skipped if it exists with the same config hash (`replicates` is excluded from the hash so you can add replicates). A new method needs `--force` or a new `--out`.

## Things the spec did not fix (decisions I took; please confirm or change in spec-v2)
1. **Observed s\*** (spec 7 says "error vs observed" only). Proposed D11 in `eval/truth.py`: largest scale with A < 0.20 and no collapse, linear interpolation of A on a truth grid (1.0 ... 2.0, step 0.25); 0.0 if the first scale already fails; a right-censored value counts one-sided.
2. **Held-out windows:** shared across replicates (spec-v2 D11); the per-replicate option was removed.
3. **B1 budget:** same 40 early windows as B4, so B1 vs B4 isolates the model, not the budget.
4. **H1 coverage:** pooled coverage in [0.85, 0.95]; the share of cells individually in band is reported but noisy.
5. **Unsafe approval:** the spec's literal wording (Continue while label is Pause or Stop); the Stop-only version is `unsafe_approval_severe`. H3 uses the literal one.
6. **H3 margins** (0 and 0), **H4 accuracy margin** (one-sided, lower CI bound >= -2 pp).
7. **SLO** is measured once per scenario with a fixed seed and passed in (`RunSpec.slo`); the smoke test measured it per replicate.
8. **Budget:** `n_control = m_fault = 20` (D8 gives only m = 20 for edges).
9. **Precision/recall/F1:** downstream = every reported service except i; true failure if observed frequency >= 0.5.

## Limits
- Adaptive methods cannot be re-decided after tuning; the harness refuses to (only `B1`, `B4` and non-adaptive methods are recomputed).
- `stubs.PlumbingCalculator` is eqs. (1)-(3), (6) with a made-up `m` and `s*`: never read hypothesis results produced with it.
- Verified here: unit tests, a 3-service chain run through the CLIs, lint. **Not run:** the 30-scenario grid on the real `shop()` app (Python 3.12 in my sandbox, not 3.13; 1 core).
- Cost of the harness itself: truth grid 30 scenarios x 5 scales x 100 = 15k windows; reference windows 30 x 3 x 1000 = 90k (set `--n-ref` lower for scales outside the H1 cells, spec question 2 in `sim_notes.md`).
