# SPEC v2 (draft) — Retry-Aware Pre-Deployment Cascading Failure Prediction

Status: DRAFT until `git tag spec-v1`. After the tag, changes need a `spec-v2` and a changelog entry stating why.
Source: Cascading_Failure_Prevention_Project_Proposal.docx (equations (1)–(6) keep their numbers).

Items marked **[CONFIRM]** are my defaults where the proposal was silent or ambiguous. Confirm or change them, then tag.

---

## 0. Decisions that go beyond the proposal

| ID | Decision | Why |
|----|----------|-----|
| D1 | `S = {1.0, 1.5, 2.0}` and `s_peak = 1.5`. Sensitivity run at `s_peak = 2.0`. **[CONFIRM]** | Proposal says "such as" and "expected peak" without fixing them. |
| D2 | Eq. (3) product runs only over parents inside the affected set `A_i = {i} ∪ dependents-reachable-from-i`. Any `v ∉ A_i` gets `P_v = q_v(s)`. | Parents outside `A_i` have their baseline propagation already inside `b_v`/`q_v`. Including them double counts. Ablation: original form. |
| D3 | Eq. (3) and eq. (4)–(5) are **decoupled in v1**. `p_v = φ_v(λ_v/μ_v)` depends only on own load. A callee's failure does not raise `p` of its callers inside the load model. | The proposal's load model has no path from propagation back to load. Coupling is a stretch goal, listed as a limitation. |
| D4 | `s* = max{ s ∈ grid : m(s') ≥ δ for all s' ≤ s }` on a fine grid (step 0.05). | Plain `max{s : m(s) ≥ δ}` is ill-defined if `m` is non-monotone. |
| D5 | If the fixed point diverges or `λ_v/μ_v` exceeds the fitted range, set `m(s) = -∞` and treat as Stop. | Needs a defined behaviour for collapse. |
| D6 | `φ_v` is monotone non-decreasing, range [0,1], fitted by isotonic regression on control windows, saturating at the last observed value beyond the range. | Keeps the fixed point existing and the Jacobian defined. |
| D7 | Ground-truth label for a scenario at `s_peak`: **Stop** if `A ≥ 0.50` or collapse; **Continue** if `A < 0.20` and no collapse; else **Pause**. Collapse = `R_obs ≥ 0.5` for 3 consecutive held-out windows. **[CONFIRM]** | Evaluation needs a label from observed data, not from the model. |
| D8 | Window length 60 s sim-time (cluster: 60 s wall). `n0 = 10` initial windows, `+10` per agent round, max 3 rounds (so `n ≤ 40`). Edge windows `m = 20` per edge per scale. Held-out `N = 100`. **[CONFIRM]** | Proposal gives example values only. |
| D9 | Per-service SLO for p95: `SLO_v = 2 × p95` measured at `s = 1.0` with no fault. | Makes "p95 exceeds SLO" computable. |
| D10 | Importance `c_v ∈ {1,2,3,4,5}`, integers, checkout path highest. | Simple, normalised away in (6). |

---

## 1. Definitions

- **Graph.** `G = (V, E)`, acyclic in the baseline model. Edge `u → v` means `v` depends on `u` (v calls u). Failure propagates along `u → v`; retry load flows from caller `v` to callee `u`.
- **Updated service** `i`. A **change** modifies `i` only.
- **Traffic scale** `s ∈ S`: multiple of nominal external load. Results from different scales are never pooled.
- **Window.** Fixed-length interval. A window **fails** for service `v` if error rate `> 5%` or p95 `> SLO_v`. Both limits configurable, defaults here.
- **`u fails`** (fault-injection windows): Istio delay/abort making `u` return failure for the whole window. In the simulator: `p_u = 1` forced.
- **Retries.** `r_vu` max retries on edge `v → u`, with per-try timeout `τ_vu`. Read from config, not estimated.
- **`a_vu`** call fraction: calls from `v` to `u` per request handled by `v`.
- **`λ_v`** arrival rate at `v` including retry traffic. **`μ_v`** capacity. **`c_v`** importance.

## 2. Model (frozen)

(1) `q_i(s) | k,n ~ Beta(1+k, 1+n−k)`, `P_i(s) = (1+k)/(2+n)`.

(2) `w_uv(s) = max(0, (f_uv(s) − b_v(s)) / (1 − b_v(s)))`, with `f_uv`, `b_v` posterior means of Beta(1,1) updated on the `m` fault and `m` control windows. If `b_v = 1`, `w_uv` is undefined and the planner must request more tests. Weights between tested scales are interpolated monotonically (PCHIP on `w`, clipped to [0,1]).

(3) `P_v(s) = 1 − (1 − q_v(s)) · ∏_{u ∈ dep(v) ∩ A_i} (1 − w_uv(s) P_u(s))`, evaluated in topological order from `i`. For `v ∉ A_i`, `P_v = q_v`. (D2)

(4) `λ_u = s·λ_u^nom + Σ_v a_vu · λ_v · A(p_u, r_vu)`, `A(p,r) = Σ_{j=0..r} p^j`, `p_u = φ_u(λ_u/μ_u)`.

Jacobian at the fixed point:
`J*_{uw} = a_{wu}·A(p_u, r_wu) + δ_{uw} · (φ'_u/μ_u) · Σ_v a_vu λ_v · A'(p_u, r_vu)`, `A'(p,r) = dA/dp`.
On a DAG this is triangular in call order, so `ρ(J*)` is the largest diagonal term. With cycles or shared pools use the full spectrum (`scipy.linalg.eigvals`).

(5) `m(s) = 1 − ρ(J*(s))`, `s*` per D4, `δ = 0.1` initially.

(6) `R(s) = Σ_v c_v P_v(s) / Σ_v c_v`. This is an importance-weighted score, not `P(application fails)`.

## 3. Decision rule (frozen)

At `s_peak`:

| Decision | Condition |
|----------|-----------|
| Continue | `R < 0.20` and `m ≥ δ` |
| Stop | `R ≥ 0.50` or `m < 0` (including D5) |
| Pause | otherwise |

Thresholds `0.20`, `0.50`, `δ` are tuned **only on a tuning split of scenarios**, then frozen before the test split is run.

## 4. Agent (frozen)

- Tools: `risk_calculator` (only source of probabilities, deterministic), `test_planner`, `test_runner`, `verifier`.
- Planner ranks candidate tests by the probability, under posterior sampling (≥ 2000 draws), that the test result moves `R(s_peak)` across a threshold. Stop testing when that probability `< 0.05`. **[CONFIRM]**
- Max 3 rounds. A remaining Pause becomes **Stop pending human review**.
- LLM: temperature 0, output validated against a Pydantic schema, every prompt and response logged. The LLM never produces probabilities and cannot change thresholds.
- Verifier: deterministic rules. Every service named in an explanation must appear in the model output; every number quoted must match the risk calculator within rounding; the decision must equal the rule's output. Failure means reject and retry once, then fall back to the rule's decision with a templated explanation.
- The agent only recommends. It does not deploy or roll back.

## 5. Hypotheses (written before experiments)

Each is judged by a paired comparison over scenarios with bootstrap 95% CIs (10,000 resamples). **[CONFIRM] the numeric margins.**

| ID | Question | Hypothesis | Counts as supported if |
|----|----------|------------|------------------------|
| H1 | RQ1 | Posterior intervals for `q_i` are calibrated. | 90% intervals cover the reference value in 85–95% of scenario-scale cells; MAE of `P_i` ≤ 0.05 at `n = 40`. |
| H2 | RQ2 | Traffic-dependent, retry-aware weights beat fixed weights. | vs B2: MAE of `P_v` lower by ≥ 20%, CI excludes 0; Spearman(R, A) higher; error of `s*` lower. |
| H3 | RQ3 | The verifier-checked agent is safer. | vs B1 and B3: unsafe approvals not higher, decision accuracy not lower, CI on the difference excludes a harmful direction. |
| H4 | RQ4 | Uncertainty-driven testing needs fewer windows. | vs B4: ≥ 30% fewer mean windows with decision accuracy within 2 pp. |

**Negative results are reported.** An unsupported hypothesis stays in the write-up with its numbers.

## 6. Baselines and ablations

- **B1** release gate on `P_i` alone (threshold tuned on the tuning split).
- **B2** same pipeline, fixed load-blind weights (`w` from the lowest scale only).
- **B3** unchecked LLM agent given the same raw measurements, no model, no verifier.
- **B4** fixed plan: `n = 40` windows, then decide.
- **Ablations:** no traffic-dependent weights; no retry term (`A ≡ 1`); no verifier; no uncertainty-driven selection; original (undeduplicated) form of eq. (3) (D2).

## 7. Evaluation protocol

- **Scenarios:** ≥ 20 changes: good, borderline, bad, applied to different services. Change types: capacity drop (`μ_i × {0.9, 0.7, 0.5}`), latency increase, error-rate injection. Balanced across the three labels. **[CONFIRM]**
- **Out-of-model scenarios (≥ 6):** retry limits different from the model's `r`, shared resource pool, correlated failures, a non-modelled cycle.
- **Splits:** scenarios split 40% tuning / 60% test before any result is seen (seeded). Within a scenario, the four window sets are generated from independent seeds: (a) control windows for `q_v`, `b_v`, `φ_v`; (b) fault-injection windows for `w_uv`; (c) early test windows for `k, n`; (d) held-out `N = 100` windows for `y_v`, `A`. No window is used for both prediction and checking.
- **Replicates:** ≥ 30 seeds per scenario × scale. Seeds are recorded in every result file.
- **Reference values:** simulator only: `N_ref = 1000` extra windows give the reference `q_i(s)` for coverage checks.
- **Metrics:** MAE of `P_i`, `P_v`; precision/recall/F1 for downstream failures at cut-off 0.5; Spearman and error between `R` and `A`; error of `s*` vs observed; decision accuracy, unsafe approvals (predicted Continue, label Stop or Pause-worthy per D7), unnecessary stops; posterior interval coverage; windows used to reach a decision.
- **Cluster:** a small validated subset only (target 5 scenarios × 3 scales × ≥ 10 replicates). Full grid runs in SimPy. Simulator is calibrated on cluster control data and the gap is reported. **[CONFIRM]**

## 8. Testbed

- Simulator: SimPy 4.1.2 with known ground-truth parameters, retries, shared pools, correlated failures.
- Cluster: kind, Istio sidecar (≥ 1.31.1), Online Boutique at a pinned commit, k6 open-model arrival-rate executors (size the VU pool, log dropped iterations), Istio fault injection, Chaos Mesh for realism checks, OpenTelemetry + Prometheus + Jaeger v2.
- Istio retry budget is **concurrency-based** (percent of active plus pending requests). The model's `A(p, r)` is a per-request retry bound. Cluster runs either leave the budget off or document the mismatch.
- Fixed CPU requests and limits; interleave baseline and fault runs.

## 9. Environment and reproducibility

- Python 3.13 via `uv`, lockfile committed. Pin exact versions of: simpy 4.1.2, numpy, scipy, networkx, scikit-learn, pydantic-ai (exact 2.x), pytest, hypothesis.
- All randomness through `numpy.random.Generator` seeded from a recorded root seed.
- One command regenerates every figure from stored results: `make figures`.

## 10. Test requirements (Done-when for the simulator and estimators)

- Posterior mean and interval recover known Bernoulli rates (coverage near nominal over 1000 trials).
- `w_uv` is in [0,1] and monotone in injected failure strength.
- Eq. (3): `P_v ≥ q_v`; monotone in each `P_u` and `w_uv`; `P_v = q_v` for `v ∉ A_i`.
- Fixed point matches a closed-form 2- and 3-service chain; `ρ(J*)` matches the largest diagonal term on a DAG; the simulator agrees within tolerance.
- `s*` is non-increasing when retries `r` increase.
- Verifier rejects every injected inconsistent explanation (deterministic).

## 11. Known limitations (v1)

- D3: propagation and load models are not coupled.
- Windows treated as independent; background and propagated failures treated as independent.
- Acyclic graph in the baseline model; cycles and shared pools only via the full spectrum and out-of-model scenarios.
- Test traffic differs from production. Estimates hold for tested conditions.
- Cluster evidence is limited to a small subset on a laptop.
- Literature gaps (Section 4 of the proposal) are not yet validated. Week 1 task.

## 12. Changelog

- v1 (draft): first spec from the proposal.
- v2 (before any test-split run)
  * D5b: collapse if any p >= <swept value, default 0.5>. Why: tuning-split sweep, <results>.
  * D11: held-out windows per scenario-scale, shared across replicates; labels bootstrap-flagged as borderline. N_ref = 1000 only in H1 coverage cells.
  * Implementation clarifications (no frozen equation changed): control and fault windows run on the pre-change app; early and held-out windows on the updated app; mu = servers / (service_time + extra_latency); collapse also when lam/mu exceeds the phi fit range x_max; B_MAX = 0.95 in eq. (2).
