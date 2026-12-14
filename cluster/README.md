# Live cluster monitor

Watches Online Boutique on your kind cluster and shows the project's observed-risk score in the terminal and on a web page.
It reads Istio metrics from Prometheus, turns each window into pass or fail per service, and scores the release with the same
rules as the simulator and `src/cascade/estimators.py`. Standard library only, so it runs with the system `python3` in WSL.


## Run it

Once, install the Prometheus add-on (Istio 1.31):

```bash
kubectl apply -f https://raw.githubusercontent.com/istio/istio/release-1.31/samples/addons/prometheus.yaml
kubectl -n istio-system rollout status deployment/prometheus
```

Then, from the project folder in WSL (stop any `curl` traffic loop first):

```bash
python3 cluster/monitor.py --window 30
```

Open http://localhost:8050 in your Windows browser. The first three windows measure normal latency (90 s at `--window 30`).
A verdict needs five more windows after that. The monitor also starts the port-forwards, adds an Istio gateway route to
`boutique`, and sends shop sessions (home, product, cart, checkout) back to back with a half-second pause between them.

To see a cascade, use the **Controls** panel on the web page. It changes things while the monitor keeps running:

* **Traffic**: parallel shop sessions (0 to 20), the pause between a session's visits, and the share of sessions that
  check out. Sessions that skip checkout never reach checkout, payment or email, so this moves load onto the payment path
  without changing the rest. The limits come from the baseline, which is measured at the traffic you start with
  (`--workers`, `--pause`, `--checkout-pct`), so heavy traffic can fail windows on its own. That is a real effect, not a bug.
* **Fault**: pick any service except the frontend, abort or delay a share of its calls, and apply or clear it. One fault at
  a time. Faults are refused until the baseline has finished, because they would distort the limits.
* **Quick setups** for the spec fault (payment aborts 100%), a slow checkout and heavy traffic.

The terminal shows the same traffic and fault settings. The page also tells you whether a fault is *visible*: after a full
window it compares the target's own error rate or p95 with what the fault should cause. If you see "fault is set but ...
shows 0.0% errors", the VirtualService exists but is not changing traffic, and the message says what to check.

The old commands still work, and the page notices a fault set from another terminal:

```bash
python3 cluster/monitor.py fault-on                  # abort 50% of payment calls
python3 cluster/monitor.py fault-on --percent 100    # the spec's fault: the whole window fails
python3 cluster/monitor.py fault-on --target checkoutservice --kind delay --delay-ms 2000 --percent 100
python3 cluster/monitor.py fault-off
```

A payment fault makes payment, checkout and frontend fail their windows. Those three carry 13 of the 26 importance points,
so R climbs towards 0.45 and the verdict is "At least pause". Reaching "Stop" (R of 0.50 or more) takes failures on more services.

To preview the page without a cluster: `python3 cluster/monitor.py --demo --window 5`. The controls work there too and the
generated windows follow them (a fault spreads to the service's callers along the real call graph). The page is marked as demo
data, and the log file is named `demo-windows-*.csv`. Never use it as a result.

## What the monitor does with the project

| Piece | Where | Link to the project |
|---|---|---|
| Failing window | `window_failed` | error rate above 5% or p95 above the limit; the rule in `sim.WindowResult.failed` |
| Limit | first 3 windows | 2 x median baseline p95 per service (D9, `sim.measure_slo`) |
| P(fail) | `p_fail` | eq. (1), `estimators.post_mean`, over the last 10 windows |
| R | `risk` | eq. (6), `estimators.risk`, with the weights in `boutique.json` |
| Verdict | `verdict_for` | pause at R of 0.20, stop at 0.50, the `contract.Thresholds` values |
| Call graph | `boutique.json` | Online Boutique's caller to callee edges and importance weights |
| Window log | `cluster/runs/*.csv` | read by `cascade.live`; counts have the shape of `cascade.data.control_counts` |

`tests/test_live.py` checks that the monitor's rules and the project's code agree, so changing one without the other fails the tests.

## Use the log with the project's estimators

Every window is appended to `cluster/runs/windows-<time>.csv`, including the fault in force (target, kind, percent, delay) and the
traffic controls (sessions, checkout share). A control changed in the middle of a window is logged as of the window's end, so
let a window finish before you trust a comparison. `--target` uses only the windows whose fault was on that service.

```bash
pip install -e .            # once, from the project folder (or prefix commands with PYTHONPATH=src)
python -m cascade.live cluster/runs/windows-XXXX.csv --last 10
python -m cascade.live cluster/runs/windows-XXXX.csv --target paymentservice
```

The second form also prints the eq. (2) edge weight from the windows with and without the payment fault.

## What it does not do

* It does not measure the stability margin m or the safe traffic limit s*, so it never says Continue.
* Its traffic is for watching. Results for H1 to H4 still need the k6 runs at your three traffic scales, window sets with
  independent seeds, and the tuning-first split in `docs/eval_notes.md`.
* The importance weights are my choice. Change `c` in `boutique.json` if you disagree.
* Faults at 50% are not the spec's fault (the whole window fails). Use 100% for anything you intend to compare.
* The retry count is not a control. Istio's own retry setting may not retry injected faults, so it would not mean what the
  project's retry model means. I have not verified that, so retries stay out until it is checked.
* The page only controls what this monitor started. With `--no-traffic` the traffic sliders are disabled.
* Control requests are accepted only from `localhost` with a JSON content type, and the page binds to 127.0.0.1.

## Troubleshooting

* **"Could not port-forward"**: the Prometheus add-on is missing or port 9091 or 8081 is taken.
* **Banner says no Istio request metrics**: the `boutique` pods need sidecars (`kubectl -n boutique get pods` should show 2/2).
* **A healthy cluster shows failing windows**: baseline p95 can be a few milliseconds, so the limit is tiny. Add `--slo-floor 25`.
  The spec has no floor, so say so in the write-up if you use it.
* **Page cannot be reached from Windows**: use `localhost`, not the WSL address, and check `--port` if 8050 is busy.

## Virtual cluster (`--virtual`): load your laptop cannot carry

The kind cluster on a small machine fails on small faults and cannot take many sessions. `--virtual` replaces the
cluster with a live SimPy simulation of the same call graph and keeps everything else: the page, the controls, the
CSV log, `P(fail)`. State persists between windows, so queues and retries carry over (a retry storm can outlast the
fault that started it). It runs from the project environment, not system Python:

    uv run python cluster/monitor.py --virtual --window 10 --workers 4
    uv run python cluster/monitor.py --virtual --window 10 --workers 10 --retries 3 --speed 3

| Flag | Meaning |
|---|---|
| `--design-rps 300` | frontend requests/s the virtual services are sized for (about 50% utilisation). Raise it for a bigger "cloud". |
| `--rps-per-session 25` | requests/s of one parallel session at zero pause. Offered load = sessions x this / (1 + pause). |
| `--retries 0` | retries per call. Boutique has none by default; try 3 with a 50% payment fault to see amplification. |
| `--speed 1` | run faster than real time (a 60 s window takes 60/speed s). |

Measured on the packaging machine: 2000 requests/s offered (design 1500) computed a 5 s window in about 2 s, so a
laptop keeps up with several thousand requests/s in real time. Use windows of 10 s or more: with 3 s windows the
small services see few requests and one error already fails a window.

It is a simulation. The page shows a "Virtual cluster" banner and log files start with `virtual-`. Never present its
numbers as measurements of a real system.
