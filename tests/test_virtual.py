import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cluster"))
from virtual import Virtual, attempts_per_frontend_request  # noqa: E402


def ctl(**kw):
    c = {"workers": 4, "pause": 0.5, "checkout_pct": 100, "fault": None}
    c.update(kw)
    return c


def make(c, retries=0, seed=7):
    return Virtual(c, design_rps=120, rps_per_session=10, retries=retries, seed=seed, warmup=10)


def test_attempt_ratios_follow_the_call_graph():
    k = attempts_per_frontend_request()
    assert k["frontend"] == 1.0
    assert k["paymentservice"] == pytest.approx(0.18)
    assert k["productcatalogservice"] == pytest.approx(1.0 + 0.5 + 0.18)  # frontend, recommendation, checkout


def test_healthy_windows_have_traffic_and_few_errors():
    v = make(ctl())
    w = v.measure(20)
    assert all(req > 0 for req, _, _ in w.values())
    assert all(err < 3.0 for _, err, _ in w.values())
    assert all(p95 is not None and p95 > 0 for _, _, p95 in w.values())


def test_abort_fault_propagates_up_and_clearing_recovers():
    c = ctl(workers=10)
    v = make(c)
    v.measure(20)
    c["fault"] = {"target": "paymentservice", "kind": "abort", "percent": 100, "delay_ms": None}
    w = v.measure(20)
    assert w["paymentservice"][1] > 95
    assert w["checkoutservice"][1] > 90          # every checkout needs payment
    assert 8 < w["frontend"][1] < 40             # about the share of requests that check out (0.18)
    assert w["currencyservice"][1] < 3           # unrelated service stays healthy
    c["fault"] = None
    w2 = v.measure(20)
    assert w2["checkoutservice"][1] < 5 and w2["frontend"][1] < 5


def test_checkout_share_control_changes_the_checkout_path_only():
    c = ctl(workers=10)
    v = make(c)
    full = v.measure(20)
    c["checkout_pct"] = 0
    none = v.measure(20)
    assert none["checkoutservice"][0] == 0 and none["paymentservice"][0] == 0
    assert none["frontend"][0] == pytest.approx(full["frontend"][0], rel=0.25)


def test_delay_fault_raises_latency_not_errors():
    c = ctl(workers=10)
    v = make(c)
    base = v.measure(20)
    c["fault"] = {"target": "paymentservice", "kind": "delay", "percent": 100, "delay_ms": 300}
    w = v.measure(20)
    assert w["paymentservice"][2] > base["paymentservice"][2] + 200
    assert w["paymentservice"][1] < 5


def test_retries_amplify_load_on_the_faulted_callee():
    ratios = {}
    for r in (0, 3):
        c = ctl(workers=10, fault={"target": "paymentservice", "kind": "abort", "percent": 50, "delay_ms": None})
        v = make(c, retries=r)
        w = v.measure(30)
        ratios[r] = w["paymentservice"][0] / w["checkoutservice"][0]
    assert ratios[0] == pytest.approx(1.0, abs=0.15)
    assert ratios[3] == pytest.approx(1 + 0.5 + 0.25 + 0.125, abs=0.35)  # A(p, r) with p = 0.5


def test_deterministic_for_a_seed():
    a = make(ctl(), seed=3).measure(10)
    b = make(ctl(), seed=3).measure(10)
    assert a == b
