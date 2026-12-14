# Simulator notes (implements SPEC v1 sections 1, 7, 8, 10)

## Modules
| File | Purpose |
|------|---------|
| `src/cascade/sim.py` | SimPy ground truth: services, retries with abandoned-attempt load, shared pools, correlated slowdowns, forced faults, windows, SLO (D9) |
| `src/cascade/data.py` | The four independent window sets (control, fault, early, held-out) + reference set, D7 outcome and label |
| `src/cascade/calibrate.py` | Isotonic + PCHIP fit of phi_v (D6), `to_load_model` |
| `src/cascade/scenarios.py` | 24 in-model + 6 out-of-model scenarios, seeded 40/60 split |
| `src/cascade/apps.py` | `chain(n)` and the 8-service `shop()` |
| `experiments/` | `scenario_table.py` (D7 labels), `smoke_pipeline.py` (simulator -> eq. 1,2,3,6), `sim_vs_model.py` |

## Implementation choices the spec does not fix
None changes a frozen equation. If you want them frozen, list them in a `spec-v2` changelog entry.
- **Local failure.** An attempt has `local_fail` if it was rejected (queue full), hit an injected error, was forced to fail, or its own queue-plus-service time exceeded the caller's timeout. `phi_v(lam/mu)` is fitted to this rate, so it holds only the service's own load effect (consistent with D3). Downstream failures are left to the propagation model.
- **Which app each window set runs on.** (a) control and (b) fault windows run on the *pre-change* app; (c) early and (d) held-out windows on the *updated* app.
- **Window.** 60 s recorded (D8), 5 s warm-up, 10 s drain. Each window is its own simulation with its own seed.
- **Seeds.** Per-window seeds mix the root seed, the scale, and the forced set, so streams never collide across scales or fault targets. The first n windows of a longer run equal an n-window run (so B4's 40 windows contain every adaptive prefix).
- **mu.** `servers / (service_time + extra_latency)`.
- **Collapse bookkeeping.** D5 collapse also triggers when `lam/mu` exceeds the range phi was fitted on (`FittedPhi.x_max`) and when any `p >= P_COLLAPSE` (`model.py`, 0.5 provisional, spec-v2 D5b). `B_MAX = 0.95` in eq. (2).
- **Model's view of the change.** The model is given the true post-change `mu_i`. Estimating `mu_i` from test windows is part of the next step.
- **Split.** Seeded, 40/60, stratified on in-model vs out-of-model only (no results or labels used).

## Base app
`shop()` runs at 45-55% utilisation per service at s = 1.5 and under 65% at s = 2.0, entry rate 48 req/s. Two things were wrong earlier and are fixed:
1. Too light: at 60 req/s with the first capacities a 0.5 capacity drop barely mattered, and 22 of 31 scenarios were Continue.
2. Timeouts must exceed the callee's end-to-end latency. `checkout` makes four sequential calls (p95 about 0.5 s), so a 0.6 s timeout on `frontend -> checkout` triggered a retry storm in the *baseline*. That edge now uses 1.5 s.

## Findings that affect the next step (model and risk calculator)
1. **Near the knee, windows are bimodal.** At `payment` x 0.7 and s = 1.5, one window runs at 14 attempts/s and the next at 110-180 attempts/s with 99% local failures (a retry storm). The mean over windows is a mixture, so a fitted `phi` is smeared, and the smallest fixed point of eq. (4) predicts "healthy" where about a third of windows collapse. `experiments/sim_vs_model.py`: relative error of lam1 is -0.01 at s = 1.0, -0.14 at 1.5, -0.25 at 1.75.
2. **`m` can read "stable" in a failed state.** At s = 2.0 the fixed point sits on the saturated plateau (p about 0.95) where phi' is about 0, so rho is about 0 and m = 1.0. The `p >= 0.99` collapse test does not catch it. Decide before building the risk calculator: lower `P_COLLAPSE` (needs a spec-v2 entry) or rely on R for Stop.
3. **D3 is visible in the data.** `shipping` x 0.5 at s = 1.5: observed `payment` failure 0.95, eq. (3) predicts 0.08 (`experiments/smoke_pipeline.py`). `checkout` failures trigger retries into `payment`. Only the retry-aware load model can see this path, which is the point of RQ2.
4. **Pooled attempt failure rate overstates A(p, r).** Retries concentrate attempts in storm periods, so `A(p_hat, r)` exceeds the observed amplification at the knee (1.91 vs 1.62 at s = 1.75). Eq. (4) holds exactly for a stationary failure rate (tested with injected errors).

## Scenarios
`experiments/scenario_table.py --pool` labels the whole candidate pool. The 24 in-model scenarios were chosen from it: 9 Continue, 8 Pause, 7 Stop (16-window screening runs; only 7 Stop were found, so the set is roughly balanced rather than exactly). Out-of-model: retry limit 0 and 4 vs model 2, shared pool, two correlated-failure groups, an unmodelled cycle. Re-run with `--n 100 --workers 4` to confirm labels before the test split is run. Labels are re-derived per replicate from the held-out windows.

## Compute budget
Measured: 0.4 s per 60 s window at s = 1.0 and 0.9 s at s = 2.0 for healthy `shop()` (one core); collapsed windows cost more. Rough total for the spec's grid (30 replicates x 30 scenarios x 3 scales), sharing what can be shared:
- early windows, up to 40 per replicate: about 108k
- reference windows, N_ref = 1000 per scenario-scale: about 90k
- control and fault windows (pre-change app, shared across in-model scenarios): about 45k
- held-out, 100 per scenario-scale if shared across replicates: about 9k

About 250k windows, roughly 40-60 core-hours. That is an overnight run on 4 cores. Spec questions: (1) are held-out windows per scenario-scale (truth is a property of the scenario) or per replicate? Per replicate would add about 270k windows. (2) Is N_ref = 1000 needed for all cells, or only for the H1 coverage cells?
