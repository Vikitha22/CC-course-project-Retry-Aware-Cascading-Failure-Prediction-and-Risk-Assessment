# Verifier (not wired into the harness)
`schemas.py`, `verifier.py`, `test_verifier.py`: deterministic verifier and explanation schemas (20 tests).
To use them, copy `schemas.py` and `verifier.py` into `src/cascade/` and the test into `tests/`, and make
`verifier.decide` call `cascade.contract.decide` so there is a single decision rule. They are only needed for H3
(B3 and the no-verifier ablation), which is not evaluated in this bundle.
