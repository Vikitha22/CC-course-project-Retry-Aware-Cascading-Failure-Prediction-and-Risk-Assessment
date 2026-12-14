# Spec v2 changelog entry (append to docs/spec.md section 12, then `git tag spec-v2` BEFORE any test-split run)

v2
- **D5b** collapse if any service has p >= P_COLLAPSE. Default 0.5 (was 0.99 in code). PROVISIONAL: fix it from the
  tuning-split sweep (`experiments/sweep_p_collapse.py`): the highest value in {0.99, 0.9, 0.7, 0.5} that leaves no case
  where m reads stable in a failed state; ties go to the lower value. Record the sweep output here: <fill in>.
- **D11** held-out windows (N = 100) are shared across replicates per scenario-scale. Labels get a bootstrap borderline
  flag; every metric is reported with and without borderline scenarios. N_ref = 1000 only in H1 coverage cells.
  Observed headroom s_true: largest scale on the truth grid (1.0 to 2.0, step 0.25) with A < 0.20 and no collapse,
  linear interpolation; 0.0 if the first scale fails; a value that never fails is right-censored.
- **D12** planner. "full" = planner + decision rule (the LLM only explains and cannot change the decision). Round 0 uses
  n0 = 10 early windows, then +10 per round, at most 3 extra rounds. Stop when one decision has posterior probability
  >= 0.95 over 2000 seeded Beta draws of q_i, with weights, m and collapse held at their estimates. The planner chooses
  how many early windows to buy, not which edge to test, because the harness counts early windows only.
  A Pause left after the last round is NOT escalated to Stop when scoring (it would score a true Pause as a miss);
  the number of such runs is reported separately. `escalate_pause=True` gives the spec section 4 behaviour.
- **D13** baselines and ablations. B2 = same pipeline with weights measured at the lowest scale only. Model ablations
  (no retry term A = 1, original eq. (3)) and B2 are fixed plans at n = 40, the same budget as B4. The "no uncertainty"
  ablation stops when the point decision repeats in two consecutive rounds.
- **D14** scope reductions. Not built: B3, the no-verifier ablation, the hosted-LLM proposer, so H3 is NOT evaluated.
  Dropped: Argo Rollouts demo, second application, Chaos Mesh, Jaeger/Tempo. Cluster evidence is limited to the pinned
  Online Boutique spike and the live monitor; the simulator is not calibrated on cluster data.
- Implementation clarifications (no frozen equation changed): control and fault windows run on the pre-change app, early
  and held-out windows on the updated app; mu = servers / (service_time + extra_latency); collapse also when lam/mu is
  outside the fitted phi range; B_MAX = 0.95 in eq. (2) and w = 1 when the baseline is that high; weights are measured
  at s_peak (no interpolation across scales); `--plugin` now passes the window settings to the plugin.
