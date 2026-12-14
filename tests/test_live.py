"""The cluster monitor is stdlib-only and re-states the project's rules. These tests keep the two copies identical."""
import csv
import importlib.util
import inspect
import itertools
from pathlib import Path

import networkx as nx
import pytest

from cascade import estimators, live
from cascade.contract import CONTINUE, PAUSE, STOP, Thresholds, decide
from cascade.sim import WindowResult

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mon():
    spec = importlib.util.spec_from_file_location("cluster_monitor", ROOT / "cluster" / "monitor.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_posterior_mean_is_eq1(mon):
    for n in range(0, 12):
        for k in range(0, n + 1):
            assert mon.p_fail(k, n) == pytest.approx(estimators.post_mean(k, n))


def test_risk_is_eq6(mon):
    P = {v: ((i * 37) % 11) / 10 for i, v in enumerate(mon.C)}
    assert mon.risk(P, mon.C) == pytest.approx(estimators.risk(P, mon.C))


def test_failed_window_rule_is_the_simulators(mon):
    sig = inspect.signature(WindowResult.failed).parameters
    assert mon.ERR_LIMIT == pytest.approx(100 * sig["err_thresh"].default)
    assert mon.MIN_REQUESTS == sig["min_requests"].default
    for req, err, p95, slo in itertools.product((0, 4, 5, 80), (0.0, 4.9, 5.0, 5.1, 40.0), (3.0, 10.0, 25.0), (10.0, 20.0)):
        w = WindowResult(60.0, {"a": req}, {"a": err / 100}, {"a": p95}, {"a": 0.0})
        assert mon.window_failed(req, err, p95, slo) == w.failed({"a": slo})["a"]


def test_slo_is_twice_baseline_p95(mon):
    assert mon.SLO_FACTOR == 2.0  # sim.measure_slo, spec D9


def test_thresholds_and_verdicts_follow_decide(mon):
    th = Thresholds()
    assert (mon.R_PAUSE, mon.R_STOP) == (th.r_continue, th.r_stop)
    names = {STOP: "STOP", PAUSE: "PAUSE", CONTINUE: "LOW"}  # no m, so the monitor reports LOW where decide says Continue
    for R in (0.0, 0.05, 0.1999, 0.2, 0.35, 0.4999, 0.5, 0.8, 1.0):
        assert mon.verdict_for(R, mon.WARMUP) == names[decide(R, m=1.0, collapsed=False, th=th)]
    assert mon.verdict_for(0.9, mon.WARMUP - 1) == "WARMING"


def test_call_graph_is_consistent(mon):
    g = live.load_graph(ROOT / "cluster" / "boutique.json")
    assert set(g["services"]) == set(mon.C)
    assert all(1 <= c <= 5 for c in live.importance(g).values())
    assert all(v in g["services"] and u in g["services"] for v, u in g["edges"])
    dag = nx.DiGraph(g["edges"])
    assert nx.is_directed_acyclic_graph(dag)
    # frontend is the only entry point and every service is reachable from it
    assert nx.descendants(dag, "frontend") == set(g["services"]) - {"frontend"}


def write_log(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_end", "window_s", "service", "requests", "error_pct", "p95_ms", "slo_ms", "failed", "fault_active"])
        for t, (fault, failed) in enumerate(rows):
            for s in ("frontend", "checkoutservice", "paymentservice"):
                w.writerow([f"t{t}", 30, s, 50, 0, 10, 20, failed.get(s, 0), fault])


def test_log_counts_feed_the_estimators(tmp_path):
    rows = [(0, {})] * 6 + [(1, {"paymentservice": 1, "checkoutservice": 1})] * 4
    p = tmp_path / "w.csv"
    write_log(p, rows)

    assert live.read_windows(p)["paymentservice"] == (4, 10)
    assert live.read_windows(p, fault=False)["paymentservice"] == (0, 6)
    assert live.read_windows(p, fault=True)["checkoutservice"] == (4, 4)
    assert live.read_windows(p, last=3)["paymentservice"] == (3, 3)

    c = {"frontend": 3.0, "checkoutservice": 5.0, "paymentservice": 5.0}
    R, P = live.observed_risk(live.read_windows(p), c)
    assert P["paymentservice"] == pytest.approx(5 / 12)
    assert R == pytest.approx(estimators.risk(P, c))
    assert live.observed_risk({}, c)[0] == pytest.approx(0.5)  # no windows: prior mean

    g = live.load_graph()
    w = live.edge_weights(live.read_windows(p, fault=False), live.read_windows(p, fault=True), "paymentservice",
                          live.edge_list(g))
    f, b = estimators.post_mean(4, 4), estimators.post_mean(0, 6)
    assert w == {("paymentservice", "checkoutservice"): pytest.approx((f - b) / (1 - b))}


def test_cli_prints_a_summary(tmp_path, capsys):
    p = tmp_path / "w.csv"
    write_log(p, [(0, {})] * 3 + [(1, {"paymentservice": 1})] * 3)
    live.main([str(p), "--target", "paymentservice"])
    out = capsys.readouterr().out
    assert "Observed R" in out and "paymentservice -> checkoutservice" in out
