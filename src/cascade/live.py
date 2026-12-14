"""Read the window logs written by cluster/monitor.py with the project's own estimators.

The monitor turns Prometheus metrics into pass/fail windows (spec section 1: error rate > 5% or p95 > SLO) and
appends one CSV row per service per window. This module reads that CSV and returns (k failed, n windows) per
service, the same shape as `cascade.data.control_counts`, so eq. (1), (2) and (6) in `cascade.estimators` apply
unchanged.

    python -m cascade.live cluster/runs/windows-20261214-101500.csv
    python -m cascade.live cluster/runs/windows-20261214-101500.csv --last 10 --target paymentservice
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from .estimators import edge_weight, post_mean, risk

GRAPH_PATH = Path(__file__).resolve().parents[2] / "cluster" / "boutique.json"


def load_graph(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or GRAPH_PATH).read_text())


def importance(graph: Mapping) -> dict[str, float]:
    """c_v per service."""
    return {v: float(s["c"]) for v, s in graph["services"].items()}


def edge_list(graph: Mapping) -> list[tuple[str, str]]:
    """(caller v, callee u) pairs, the orientation `estimators.propagate` expects."""
    return [(v, u) for v, u in graph["edges"]]


def read_windows(
    path: str | Path, fault: bool | None = None, last: int | None = None, target: str | None = None
) -> dict[str, tuple[int, int]]:
    """(k, n) of failed windows per service.

    fault=False keeps windows logged with no fault injected (control windows), fault=True keeps windows with the
    Istio fault active, None keeps all of them. Windows whose fault state is unknown are dropped when a filter is
    set. `last` keeps only the most recent windows per service. With fault=True and `target`, only windows whose
    fault was on that service are kept (logs from before the monitor recorded the fault target have no such column
    and are kept whole).
    """
    rows: dict[str, list[int]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            state = r["fault_active"]
            if fault is not None and (state == "" or bool(int(state)) != fault):
                continue
            if fault and target is not None and r.get("fault_target") not in (None, "", target):
                continue
            rows.setdefault(r["service"], []).append(int(r["failed"]))
    if last is not None:
        rows = {v: x[-last:] for v, x in rows.items()}
    return {v: (sum(x), len(x)) for v, x in rows.items()}


def observed_risk(counts: Mapping[str, tuple[int, int]], c: Mapping[str, float]) -> tuple[float, dict[str, float]]:
    """R from observed windows only: P_v = posterior mean of eq. (1), R = eq. (6). A service with no windows keeps
    the prior mean 0.5."""
    P = {v: post_mean(*counts.get(v, (0, 0))) for v in c}
    return risk(P, c), P


def edge_weights(
    control: Mapping[str, tuple[int, int]],
    faulted: Mapping[str, tuple[int, int]],
    target: str,
    edges: Sequence[tuple[str, str]],
) -> dict[tuple[str, str], float | None]:
    """Eq. (2) for every direct caller v of `target`: w[(target, v)]. None when the control baseline is too high to
    estimate. Callers further up need their own fault runs, so they are not returned."""
    out: dict[tuple[str, str], float | None] = {}
    for v, u in edges:
        if u == target and v in control and v in faulted:
            out[(u, v)] = edge_weight(*faulted[v], *control[v])
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="CSV written by cluster/monitor.py")
    ap.add_argument("--graph", default=None, help="call graph JSON (default cluster/boutique.json)")
    ap.add_argument("--last", type=int, default=None, help="use only the most recent N windows per service")
    ap.add_argument("--target", default=None, help="service that had the fault, for eq. (2) edge weights")
    a = ap.parse_args(argv)

    g = load_graph(a.graph)
    c = importance(g)
    counts = read_windows(a.log, last=a.last)
    if not counts:
        raise SystemExit("no windows in that file")
    R, P = observed_risk(counts, c)
    print(f"{'service':24}{'failed':>8}{'windows':>9}{'P(fail)':>9}")
    for v in sorted(c, key=lambda s: -c[s]):
        k, n = counts.get(v, (0, 0))
        print(f"{v:24}{k:8d}{n:9d}{P[v]:9.2f}")
    print(f"\nObserved R = {R:.2f}  (spec thresholds: pause at 0.20, stop at 0.50; the stability margin m is not measured)")

    if a.target:
        ctrl = read_windows(a.log, fault=False, last=a.last)
        flt = read_windows(a.log, fault=True, last=a.last, target=a.target)
        if not ctrl or not flt:
            print("\nEdge weights need windows both with and without the fault in this log.")
            return
        print(f"\nEq. (2) edge weights for faults on {a.target} (exploratory: the spec forces the whole window to fail,")
        print("so run `fault-on --percent 100` for spec-comparable weights):")
        for (u, v), w in edge_weights(ctrl, flt, a.target, edge_list(g)).items():
            print(f"  {u} -> {v}: " + ("not estimable, baseline too high" if w is None else f"{w:.2f}"))


if __name__ == "__main__":
    main()
