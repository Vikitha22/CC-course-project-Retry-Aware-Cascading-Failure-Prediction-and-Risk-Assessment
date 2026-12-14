"""The monitor's live controls: validation, the Istio fault it builds, the effect check, the demo and the endpoint."""
import csv
import http.server
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cascade import live

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def mon():
    spec = importlib.util.spec_from_file_location("cluster_monitor_controls", ROOT / "cluster" / "monitor.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.RUN.update(demo=True)  # never call kubectl in tests
    m.STATE["phase"] = "live"
    return m


def test_valid_requests_are_parsed(mon):
    ch, err = mon.parse_controls({"workers": 4, "pause": 1.5, "checkout_pct": 20,
                                  "fault": {"target": "paymentservice", "kind": "delay", "percent": 30, "delay_ms": 800}})
    assert err is None
    assert ch == {"workers": 4, "pause": 1.5, "checkout_pct": 20,
                  "fault": {"target": "paymentservice", "kind": "delay", "percent": 30, "delay_ms": 800}}
    ch, _ = mon.parse_controls({"fault": {"target": "cartservice"}})
    assert ch["fault"] == {"target": "cartservice", "kind": "abort", "percent": 100, "delay_ms": None}
    assert mon.parse_controls({"fault": None})[0] == {"fault": None}


@pytest.mark.parametrize("body", [
    [], "x", {}, {"workers": -1}, {"workers": 21}, {"pause": 5.1}, {"pause": float("nan")}, {"checkout_pct": 101},
    {"workers": "many"}, {"fault": {"target": "frontend"}}, {"fault": {"target": "nope"}},
    {"fault": {"target": "paymentservice", "kind": "melt"}}, {"fault": {"target": "paymentservice", "percent": 0}},
    {"fault": {"target": "paymentservice", "kind": "delay", "delay_ms": 10}}, {"fault": 5},
])
def test_bad_requests_are_refused(mon, body):
    ch, err = mon.parse_controls(body)
    assert ch is None and err


def test_the_fault_is_valid_istio_for_the_chosen_service(mon):
    yaml = pytest.importorskip("yaml")
    a = yaml.safe_load(mon.fault_yaml("checkoutservice", "abort", 40))
    assert a["kind"] == "VirtualService" and a["metadata"]["namespace"] == mon.NS
    assert a["spec"]["hosts"] == ["checkoutservice"]
    rule = a["spec"]["http"][0]
    assert rule["fault"] == {"abort": {"percentage": {"value": 40}, "httpStatus": 503}}
    assert rule["route"] == [{"destination": {"host": "checkoutservice"}}]
    d = yaml.safe_load(mon.fault_yaml("paymentservice", "delay", 100, 1500))
    assert d["spec"]["http"][0]["fault"] == {"delay": {"percentage": {"value": 100}, "fixedDelay": "1.5s"}}


def row(req=36, err=0.0, p95=8.0):
    return {"req": req, "err": err, "p95": p95}


def test_effect_check(mon):
    f = {"target": "paymentservice", "kind": "abort", "percent": 50, "delay_ms": None}
    # just set: do not judge yet
    assert mon.fault_effect(f, row(), 30, since=1000.0, now=1010.0)["state"] == "waiting"
    # the situation in the screenshots: fault set for minutes, target shows no errors
    assert mon.fault_effect(f, row(err=0.0), 30, since=1000.0, now=1300.0)["state"] == "not_visible"
    assert mon.fault_effect(f, row(err=48.0), 30, since=1000.0, now=1300.0)["state"] == "visible"
    assert mon.fault_effect(f, row(req=2), 30, since=1000.0, now=1300.0)["state"] == "quiet"
    small = dict(f, percent=3)
    assert mon.fault_effect(small, row(), 30, since=1000.0, now=1300.0)["state"] == "unclear"
    slow = {"target": "paymentservice", "kind": "delay", "percent": 100, "delay_ms": 2000}
    assert mon.fault_effect(slow, row(p95=9), 30, since=1000.0, now=1300.0)["state"] == "not_visible"
    assert mon.fault_effect(slow, row(p95=2100), 30, since=1000.0, now=1300.0)["state"] == "visible"
    assert mon.fault_effect(None, row(), 30, None) is None


def test_demo_cascade_follows_the_call_graph(mon):
    d = mon.Demo(5)
    base = d.measure(5)
    assert all(err < 2 for _, err, _ in base.values())
    mon.CONTROLS["fault"] = {"target": "paymentservice", "kind": "abort", "percent": 100, "delay_ms": None}
    out = d.measure(5)
    assert out["paymentservice"][1] > 90 and out["checkoutservice"][1] > 70 and 30 > out["frontend"][1] > 18
    assert out["shippingservice"][1] < 2 and out["cartservice"][1] < 2  # not callers of payment
    mon.CONTROLS["fault"] = {"target": "checkoutservice", "kind": "delay", "percent": 100, "delay_ms": 2000}
    out = d.measure(5)
    assert out["checkoutservice"][2] > 1900 and out["frontend"][2] > 400 and out["paymentservice"][2] < 50
    mon.CONTROLS.update(fault=None, workers=0)
    assert all(r == 0 for r, _, _ in d.measure(5).values())


def test_traffic_and_checkout_share_scale_the_demo(mon):
    d = mon.Demo(5)
    mon.CONTROLS.update(workers=2, checkout_pct=100)
    two = d.measure(5)
    mon.CONTROLS.update(workers=2, checkout_pct=0)
    none = d.measure(5)
    assert none["paymentservice"][0] == 0 and none["emailservice"][0] == 0 and none["checkoutservice"][0] == 0
    assert none["productcatalogservice"][0] > 0.8 * two["productcatalogservice"][0]


def test_apply_rules(mon):
    ok, msg = mon.apply_controls({"workers": 3})
    assert ok and mon.CONTROLS["workers"] == 3
    f = {"target": "paymentservice", "kind": "abort", "percent": 100, "delay_ms": None}
    mon.STATE["phase"] = "baseline"
    ok, msg = mon.apply_controls({"fault": f})
    assert not ok and "baseline" in msg and mon.CONTROLS["fault"] is None
    mon.STATE["phase"] = "live"
    assert mon.apply_controls({"fault": f})[0] and mon.CONTROLS["fault"] == f and mon.STATE["fault_since"]
    assert mon.apply_controls({"fault": None})[0] and mon.CONTROLS["fault"] is None
    mon.STATE["traffic_managed"] = False
    ok, msg = mon.apply_controls({"workers": 5})
    assert not ok and "load tool" in msg and mon.CONTROLS["workers"] == 3


@pytest.fixture()
def server(mon):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), mon.Web)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, body, ctype="application/json", host=None):
    req = urllib.request.Request(url + "/control", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": ctype, **({"Host": host} if host else {})})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_endpoint(mon, server):
    code, body = post(server, {"workers": 6, "fault": {"target": "cartservice", "percent": 25}})
    assert code == 200 and body["ok"] and mon.CONTROLS["workers"] == 6
    state = json.load(urllib.request.urlopen(server + "/data"))
    assert state["controls"]["fault"]["target"] == "cartservice" and "frontend" in state["no_fault"]
    assert post(server, {"workers": 99})[0] == 400
    assert post(server, {"workers": 2}, ctype="text/plain")[0] == 415       # a cross-site form post cannot do this
    assert post(server, {"workers": 2}, host="evil.example")[0] == 403      # nor can DNS rebinding
    assert mon.CONTROLS["workers"] == 6


def test_log_filter_by_fault_target(tmp_path):
    p = tmp_path / "w.csv"
    head = ["window_end", "window_s", "service", "requests", "error_pct", "p95_ms", "slo_ms", "failed", "fault_active",
            "fault_target"]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for t in range(4):
            w.writerow([t, 30, "checkoutservice", 40, 0, 9, 20, 0, 0, ""])
        for t in range(3):
            w.writerow([t, 30, "checkoutservice", 40, 50, 9, 20, 1, 1, "paymentservice"])
        for t in range(2):
            w.writerow([t, 30, "checkoutservice", 40, 0, 9, 20, 0, 1, "cartservice"])
    assert live.read_windows(p, fault=True)["checkoutservice"] == (3, 5)
    assert live.read_windows(p, fault=True, target="paymentservice")["checkoutservice"] == (3, 3)
    assert live.read_windows(p, fault=True, target="cartservice")["checkoutservice"] == (0, 2)
    assert live.read_windows(p, fault=False)["checkoutservice"] == (0, 4)


def test_hidden_elements_stay_hidden():
    """Author CSS such as `.chip{display:inline-flex}` beats the browser's [hidden] rule, which once left the
    'fault active' badge on screen with no fault. This rule keeps the hidden attribute working."""
    html = (ROOT / "cluster" / "dashboard.html").read_text()
    assert "[hidden]{display:none!important}" in html
