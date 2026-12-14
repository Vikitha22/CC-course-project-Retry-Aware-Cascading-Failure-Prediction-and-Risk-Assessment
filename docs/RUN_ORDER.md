# Run order (do not reorder: tune on the tuning split only, then freeze)

All commands from the repo root, in WSL. `PLUGIN=cascade.methods:build` (planner, B2, ablations; B1 and B4 come from the harness).

1. `uv run pytest -q`                                        # expect all tests to pass
2. `uv run python experiments/sweep_p_collapse.py --reps 3`  # P_COLLAPSE sweep, tuning split only; choose per docs/spec_v2_changelog.md D5b
3. Set the chosen value in `src/cascade/model.py` (P_COLLAPSE), write it into spec D5b, then `git tag spec-v2`.
4. `make grid-tuning PLUGIN=cascade.methods:build RESULTS=results`
5. `make tune RESULTS=results`                                # writes frozen.json (thresholds, B1 gate) from tuning rows only
6. `make grid-test PLUGIN=cascade.methods:build RESULTS=results`   # overnight; re-runs adaptive methods under frozen thresholds
7. `make figures RESULTS=results`                             # verdicts.md / verdicts.json / figures

Notes
- Add `-include eval.mk` to the Makefile if it is not there yet.
- Use `--reps 30` for the real run (`run_grid.py --reps`); resume is automatic (same config hash).
- `--window 10` and small `--n-heldout/--n-ref` are for plumbing checks only. Never read hypothesis results from them.
- Do not edit equations, thresholds or this order after step 6 has started.
