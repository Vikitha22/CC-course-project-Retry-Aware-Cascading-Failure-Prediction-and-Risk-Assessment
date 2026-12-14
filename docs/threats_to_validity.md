# Threats to validity and limitations

Draft for the write-up. Each item says what could be wrong and what we did about it.

## Internal
- **Simulator circularity.** Ground truth comes from the same simulator family as the model. Mitigation: out-of-model
  scenarios (retry limits that differ from the model's, shared pools, correlated slowdowns, a non-modelled cycle) and
  labels from held-out windows the methods never see. Residual risk: the real world differs in ways we did not model.
- **Decoupled models (D3).** Propagation (eqs. 2-3) and load (eqs. 4-5) are not coupled. A callee's failure does not raise
  its callers' failure probability inside the load model.
- **Constant capacity.** In synchronous RPC a slow callee holds the caller's threads, which lowers the caller's effective
  capacity (Little's law). This is absent from eqs. (4)-(5) and would also make the Jacobian non-triangular.
- **Local stability only.** m = 1 - rho(J*) is local stability around the smallest fixed point. Retry storms are
  metastable: a burst can push a locally stable system to a second fixed point where it stays. Our windows near the knee
  are bimodal and the model underpredicts there. Distance to the second fixed point or a spike-recovery test would be
  more faithful.
- **Independence.** Windows are independent restarts in the simulator. On a real cluster consecutive windows share
  queues and retry storms, so Beta intervals would be too narrow; H1 is a simulator claim.
- **Total-failure fault injection.** Weights come from forcing u to fail completely. Real failures are partial or slow;
  fallbacks and circuit breakers make total-failure weights too high, and pure slowness is missed.
- **Noisy-OR (eq. 3).** Independence across failure paths. Diamond dependencies share a root cause, so the form
  overestimates (the safe direction).
- **R is a weighted mean (eq. 6).** One catastrophic service can hide among healthy ones. A max-criticality guard would
  be a sensible secondary metric. Importance weights c_v are chosen by us.
- **m is a point estimate.** R has Beta uncertainty; m uses the derivative of an isotonic/PCHIP fit and has no interval.
  delta = 0.1 may be inside the noise.
- **Retry model.** A(p, r) assumes immediate retries and the same p for every attempt. Real systems use backoff and
  jitter, retry budgets, deadline propagation, and failures are persistent while an overload lasts.
- **Poisson arrivals and fixed call fractions.** Real traffic is bursty and its request mix shifts at peak; releases can
  change a_vu and the call graph. A change here is a capacity, latency or error change on one service.
- **Planner scope.** It decides how many early windows to buy, not which edge to test.

## External
- **Early windows at s_peak** need a load test at s_peak, so the saving over simply load-testing is smaller than it sounds.
- **Cluster.** One pinned Online Boutique spike and a live monitor (run only on generated demo data in the packaging
  environment). No simulator calibration on cluster data, no real-cluster results.
- **H3 is not evaluated** (needs a hosted LLM for B3 and the no-verifier ablation). The decision rule and verifier are
  deterministic and tested, but their benefit is unmeasured.
- The browser demo is illustrative and is not evidence for H1-H4.

## Conclusion validity
- 30 replicates per scenario-scale, paired bootstrap CIs (10,000 resamples), thresholds tuned on the tuning split only.
- Negative results stay in the report with their numbers.

## Virtual cluster
- `monitor.py --virtual` is a simulation of the Boutique call graph (call fractions all at most 1, service times and
  sizes chosen by us). It demonstrates mechanisms at load; it is not evidence for H1-H4 and not a cluster measurement.
