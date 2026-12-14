# Cascade Failure Research Project — Demo Bundle

This bundle combines the supplied SimPy simulator, retry-aware risk model, evaluation harness, research notes and a self-contained interactive browser demonstration.

## 1. Open the live demonstration (fastest)

**No Python installation, package installation, internet connection or server is required.**

- Windows: double-click `START_DEMO.bat` (or open `index.html` directly).
- Linux/WSL desktop: run `./START_DEMO.sh`, or open `index.html` in a browser.

In the page, move the traffic slider and retry slider, or use Normal / Moderate / Stress Test presets. The call graph, service estimates, `R`, `m`, `s*`, spectral radius and Continue / Pause / Stop recommendation update immediately.

### Important demo limitation

The browser page is a self-contained demonstration model. It uses the same project concepts and equations (retry amplification, fixed-point load calculation, Jacobian stability margin, headroom scan, failure propagation and the release decision thresholds), but uses illustrative logistic `phi`, synthetic local-risk estimates and fixed propagation weights so the page can run instantly without SimPy. It is **not** a calibrated result, does not run the full SimPy grid and must not be used as evidence for H1/H2/H4. The Python research pipeline below is the authoritative experimental implementation.

## 2. Watch your own cluster (live monitor)

`cluster/monitor.py` reads Istio metrics from Prometheus on a kind cluster running Online Boutique, scores observed risk with the
project's rules, and shows it in the terminal and at `http://localhost:8050`. It writes every window to `cluster/runs/*.csv`, and
`python -m cascade.live` reads that log with `cascade.estimators`. Setup, commands and limits are in `cluster/README.md`.

```bash
python3 cluster/monitor.py --window 30        # in WSL, with the Istio Prometheus add-on installed
python3 cluster/monitor.py --demo --window 5  # generated data, no cluster needed
```

The web page has a Controls panel: change the traffic (parallel sessions, pause, checkout share) and inject or clear a fault on any
service while it runs, and the terminal shows the same settings. It also checks that a fault is visible in the target's own numbers.

This is a watching tool. It does not measure the stability margin, so it never says Continue, and it is not the k6 experiment
described in the spec.

## 3. Run the Python research project

Python 3.11–3.13 is supported by the packaging metadata. The original research plan targeted Python 3.13.

### Windows PowerShell

```powershell
cd path\to\Cascade_Failure_Demo_Project
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[test]"
pytest -q
```

If PowerShell blocks activation, run this once in that terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Ubuntu / WSL2

```bash
cd /path/to/Cascade_Failure_Demo_Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[test]'
pytest -q
```

### Quick simulator checks

```bash
PYTHONPATH=src python experiments/scenario_table.py --n 20 --workers 1
PYTHONPATH=src python experiments/smoke_pipeline.py --workers 1
```

For a quick smoke run, use a short window only if the experiment script supports it. Do not use quick-run settings for reported research results.

## 4. Evaluation workflow — do not skip the split discipline

The repository contains the evaluation harness and calculator plugin. The real calculator is currently a deterministic calculator; B2, the adaptive planner and LLM agent are not claimed as complete in this bundle.

The grid runner supports `--plugin cascade.risk:build`. Follow the tuning-first workflow documented in `docs/eval_notes.md` and the exact commands/options in:

```bash
python experiments/run_grid.py --help
python experiments/tune.py --help
python experiments/make_figures.py --help
```

**Do not run the held-out test split until the tuning split, threshold selection and `spec-v2` freeze are complete.** Preserve seeds, independent window sets and the held-out discipline in the spec.

## 5. Repository map

- `index.html` — standalone live interactive demo.
- `START_DEMO.bat`, `START_DEMO.sh` — open the demo.
- `src/cascade/sim.py` — SimPy microservice simulator.
- `src/cascade/apps.py` — synthetic chain and shop applications.
- `src/cascade/model.py` — retry-aware fixed-point load model, Jacobian, stability and headroom.
- `src/cascade/estimators.py` — posterior estimates, edge weights, propagation and weighted risk.
- `src/cascade/calibrate.py` — fit service failure curves and convert applications to load models.
- `src/cascade/risk.py` — deterministic risk calculator.
- `src/cascade/live.py` — reads the cluster monitor's window logs with the estimators.
- `src/cascade/eval/` — evaluation harness, baselines, metrics, bootstrap and figures.
- `cluster/` — live monitor for Online Boutique on kind (`monitor.py`, `dashboard.html`, `boutique.json`, `README.md`).
- `experiments/` — sweeps, scenario generation, grid runner and analysis scripts.
- `tests/` — unit and evaluation tests.
- `docs/reference/` — supplied specification, related-work notes and proposal.

## 6. Scope notes

This bundle preserves the supplied v2 draft and research code. It does not silently mark draft decisions as frozen. Before the full grid, review the calculator and harness against `docs/reference/spec_v2_draft_uploaded.md`, document the agreed scope reductions in a new spec version, run the tuning-only collapse sweep, and tag the frozen spec before any test-split run.

The real cluster stack (kind, Kubernetes, Online Boutique, Istio, k6, OpenTelemetry and Prometheus) is a separate validation stage. The live monitor in `cluster/` connects to it for observation, but the k6 runs at the three traffic scales are not included and no cluster results are claimed here.

## Added in the final merge
- `src/cascade/methods.py`: planner ("full"), B2, ablations. Plug in with `--plugin cascade.methods:build`.
- `docs/RUN_ORDER.md`: exact run order. `docs/spec_v2_changelog.md`: entry to append to the spec before tagging `spec-v2`.
- `docs/threats_to_validity.md`: limitations for the write-up. `extras/verifier/`: verifier (not wired in).
- `cluster/virtual.py` + `monitor.py --virtual`: live simulated cluster that handles thousands of requests/s (see cluster/README.md).
- Status: no H1-H4 results yet; `results/` is empty by design until the grids are run.
