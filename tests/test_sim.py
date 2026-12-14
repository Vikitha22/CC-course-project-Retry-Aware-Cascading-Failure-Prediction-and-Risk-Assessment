from dataclasses import replace

import numpy as np
import pytest

from cascade.apps import chain, shop
from cascade.model import A
from cascade.sim import (
    AppSpec,
    CorrelatedFault,
    EdgeSpec,
    ServiceSpec,
    WindowResult,
    measure_slo,
    run_window,
    run_windows,
    window_seeds_for,
)

FAST = dict(window=20.0, warmup=2.0, drain=5.0)


def one(name="a", rate=40.0, **sv):
    return AppSpec(services={name: ServiceSpec(**sv)}, edges=(), entry={name: rate}, client_timeout=sv.pop("ct", 5.0))


# ---------------------------------------------------------------- spec / bookkeeping
def test_mu_and_changed():
    s = ServiceSpec(servers=4, service_time=0.02)
    assert s.mu == pytest.approx(200.0)
    app = shop()
    assert app.changed("payment", capacity_factor=0.5).services["payment"].mu == pytest.approx(
        app.services["payment"].mu / 2
    )
    assert ServiceSpec(servers=2, service_time=0.05, extra_latency=0.05).mu == pytest.approx(20.0)


def test_failed_rule_and_min_requests():
    w = WindowResult(
        window=60.0,
        count={"a": 100, "b": 100, "c": 100, "d": 3},
        error_rate={"a": 0.06, "b": 0.04, "c": 0.0, "d": 1.0},
        p95={"a": 0.1, "b": 0.1, "c": 0.5, "d": 9.0},
        local_fail_rate={k: 0.0 for k in "abcd"},
    )
    slo = {"a": 1.0, "b": 1.0, "c": 0.4, "d": 1.0}
    assert w.failed(slo) == {"a": True, "b": False, "c": True, "d": False}


# ---------------------------------------------------------------- randomness
def test_deterministic_given_seed_and_different_across_seeds():
    app = shop()
    a, b, c = (run_window(app, 1.0, s, **FAST) for s in (7, 7, 8))
    assert a.count == b.count and a.p95 == b.p95
    assert a.count != c.count


def test_prefix_property_and_seed_streams_do_not_collide():
    app = shop()
    five = run_windows(app, 1.0, 5, seed=3, **FAST)
    three = run_windows(app, 1.0, 3, seed=3, **FAST)
    assert [w.count for w in five[:3]] == [w.count for w in three]
    base = set(window_seeds_for(1, 1.0, (), 50))
    assert not base & set(window_seeds_for(1, 1.5, (), 50))  # other scale
    assert not base & set(window_seeds_for(1, 1.0, ("payment",), 50))  # other fault target
    assert not set(window_seeds_for(1, 1.0, ("payment",), 50)) & set(window_seeds_for(1, 1.0, ("email",), 50))


def test_parallel_equals_serial():
    app = chain(n=2, rate=20.0)
    s = run_windows(app, 1.0, 4, seed=5, workers=1, **FAST)
    p = run_windows(app, 1.0, 4, seed=5, workers=2, **FAST)
    assert [w.count for w in s] == [w.count for w in p]
    assert [w.p95 for w in s] == [w.p95 for w in p]


# ---------------------------------------------------------------- arrivals and windows
def test_entry_arrival_rate_scales_and_warmup_excluded():
    app = one(servers=8, service_time=0.01)
    ws = run_windows(app, 1.5, 6, seed=1, **FAST)
    assert np.mean([w.rate("a") for w in ws]) == pytest.approx(60.0, rel=0.04)  # 40 req/s * 1.5, per second of window
    assert all(w.window == 20.0 for w in ws)


def test_baseline_shop_has_no_failed_windows_at_s_peak():
    app = shop()
    slo = measure_slo(app, n=8, **FAST)
    ws = run_windows(app, 1.5, 8, seed=11, **FAST)
    assert not any(any(w.failed(slo).values()) for w in ws)


# ---------------------------------------------------------------- local failures, queue limit
def test_injected_error_probability_is_the_local_failure_rate():
    app = one(servers=8, service_time=0.005, err_prob=0.3)
    ws = run_windows(app, 1.0, 5, seed=2, **FAST)
    assert np.mean([w.local_fail_rate["a"] for w in ws]) == pytest.approx(0.3, abs=0.03)
    assert np.mean([w.error_rate["a"] for w in ws]) == pytest.approx(0.3, abs=0.03)


def test_queue_limit_rejects_and_bounds_latency():
    app = AppSpec(
        services={"a": ServiceSpec(servers=1, service_time=0.1, queue_limit=5)}, edges=(), entry={"a": 50.0},
        client_timeout=10.0,
    )  # 5x overload
    w = run_window(app, 1.0, 1, **FAST)
    assert w.error_rate["a"] > 0.5 and w.local_fail_rate["a"] > 0.5
    assert w.p95["a"] < 3.0


# ---------------------------------------------------------------- forced faults (fault injection)
def test_forced_failure_propagates_to_callers_only():
    app = shop()
    slo = measure_slo(app, n=8, **FAST)
    ws = run_windows(app, 1.0, 4, seed=4, forced=("payment",), **FAST)
    for w in ws:
        f = w.failed(slo)
        assert w.error_rate["payment"] == 1.0 and w.local_fail_rate["payment"] == 1.0
        assert f["payment"] and f["checkout"]  # checkout calls payment with a = 1
        assert not any(f[v] for v in ("cart", "catalog", "inventory", "shipping", "email"))


@pytest.mark.parametrize("r", [0, 1, 2, 3])
def test_forced_leaf_multiplies_load_by_r_plus_one(r):
    app = chain(n=2, rate=20.0, retries=r, timeout=1.0)
    ws = run_windows(app, 1.0, 5, seed=1, forced=("s1",), **FAST)
    ratio = sum(w.count["s1"] for w in ws) / sum(w.count["s0"] for w in ws)
    assert ratio == pytest.approx(r + 1, rel=0.03)


def test_eq4_closed_form_three_service_chain_with_constant_failure_rate():
    """lam_{k+1} = a * lam_k * A(p_{k+1}, r) with a stationary failure rate (injected errors, light load)."""
    r, p2 = 2, 0.4
    app = chain(n=3, rate=20.0, retries=r, timeout=5.0, servers=8, service_time=0.005).changed("s2", err_prob=p2)
    ws = run_windows(app, 1.0, 8, seed=3, window=30.0, warmup=2.0, drain=5.0)
    n0, n1, n2 = (sum(w.count[s] for w in ws) for s in ("s0", "s1", "s2"))
    p1 = p2 ** (r + 1)  # an s1 attempt fails iff all r+1 of its calls to s2 fail
    assert n1 / n0 == pytest.approx(A(p1, r), rel=0.04)
    assert n2 / n1 == pytest.approx(A(p2, r), rel=0.04)


def test_retry_amplification_grows_with_load_and_is_bounded():
    app = chain(n=2, rate=30.0, retries=2, timeout=0.3, servers=2, service_time=0.03)
    ratios = []
    for s in (1.0, 1.5, 2.0):
        ws = run_windows(app, s, 8, seed=5, **FAST)
        ratios.append(sum(w.count["s1"] for w in ws) / sum(w.count["s0"] for w in ws))
    assert all(1.0 - 1e-9 <= x <= 3.0 + 1e-9 for x in ratios)
    assert ratios[0] <= ratios[1] <= ratios[2] and ratios[2] > 1.5


# ---------------------------------------------------------------- changes make things worse, monotonically
def test_capacity_drop_increases_failures_monotonically():
    app = shop()
    slo = measure_slo(app, n=8, **FAST)
    fr = []
    for f in (1.0, 0.7, 0.5):
        ws = run_windows(app.changed("payment", capacity_factor=f), 1.5, 10, seed=6, **FAST)
        fr.append(np.mean([w.failed(slo)["payment"] for w in ws]))
    assert fr[0] <= fr[1] <= fr[2]
    assert fr[0] < 0.2 and fr[2] > 0.8


# ---------------------------------------------------------------- out-of-model features
def test_shared_pool_creates_contention():
    sv = dict(servers=4, service_time=0.05)
    free = AppSpec(
        services={"a": ServiceSpec(**sv), "b": ServiceSpec(**sv)}, edges=(), entry={"a": 20.0, "b": 20.0},
        client_timeout=5.0,
    )
    pooled = replace(
        free,
        services={k: replace(v, pool="p") for k, v in free.services.items()},
        pools={"p": 2},  # 2 slots shared: capacity 40/s for 40/s of offered load
    )
    w0 = run_window(free, 1.0, 1, **FAST)
    w1 = run_window(pooled, 1.0, 1, **FAST)
    assert w1.p95["a"] > 3 * w0.p95["a"]


def test_correlated_fault_slows_the_group_not_others():
    sv = dict(servers=4, service_time=0.02)
    base = AppSpec(
        services={k: ServiceSpec(**sv) for k in "abc"}, edges=(), entry={"a": 10.0, "b": 10.0, "c": 10.0},
        client_timeout=5.0,
    )
    corr = replace(base, correlated=CorrelatedFault(("a", "b"), mean_gap=3.0, duration=2.0, slow_factor=20.0))
    w0 = [run_window(base, 1.0, s, **FAST) for s in range(4)]
    w1 = [run_window(corr, 1.0, s, **FAST) for s in range(4)]
    med = lambda ws, v: np.median([w.p95[v] for w in ws])  # noqa: E731
    assert med(w1, "a") > 3 * med(w0, "a") and med(w1, "b") > 3 * med(w0, "b")
    assert med(w1, "c") == pytest.approx(med(w0, "c"), rel=0.3)


def test_unmodelled_cycle_runs_and_terminates():
    app = shop()
    cyc = replace(app, edges=app.edges + (EdgeSpec("inventory", "catalog", a=0.2, retries=2, timeout=0.6),))
    w = run_window(cyc, 1.0, 1, **FAST)
    assert w.count["catalog"] > 0 and w.count["inventory"] > 0
