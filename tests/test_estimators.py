import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cascade.estimators import (
    affected_set,
    credible_interval,
    edge_weight,
    post_mean,
    posterior,
    propagate,
    risk,
)

# diamond: top calls mid1 and mid2; both call leaf.  edges are (caller, callee)
EDGES = [("top", "mid1"), ("top", "mid2"), ("mid1", "leaf"), ("mid2", "leaf"), ("other", "side")]
NODES = ["top", "mid1", "mid2", "leaf", "other", "side"]


def test_posterior_validates_and_matches_formula():
    assert posterior(3, 10) == (4.0, 8.0)
    assert post_mean(3, 10) == pytest.approx(4 / 12)
    with pytest.raises(ValueError):
        posterior(11, 10)


def test_credible_interval_covers_mean_and_narrows_with_n():
    lo, hi = credible_interval(3, 10)
    assert lo < post_mean(3, 10) < hi
    lo2, hi2 = credible_interval(30, 100)
    assert (hi2 - lo2) < (hi - lo)


def test_interval_coverage_near_nominal():
    """Spec section 10: 90% intervals cover ~90% when p ~ U(0,1) (matches the prior)."""
    rng = np.random.default_rng(0)
    trials, n, hit = 3000, 20, 0
    for _ in range(trials):
        p = rng.random()
        k = int(rng.binomial(n, p))
        lo, hi = credible_interval(k, n, 0.9)
        hit += lo <= p <= hi
    assert 0.87 <= hit / trials <= 0.93


def test_posterior_mean_recovers_known_rate():
    rng = np.random.default_rng(1)
    k = int(rng.binomial(20000, 0.17))
    assert post_mean(k, 20000) == pytest.approx(0.17, abs=0.01)


@given(st.integers(0, 40), st.integers(0, 40), st.integers(0, 40), st.integers(0, 40))
def test_edge_weight_in_unit_interval(kf, mf_extra, kb, mb_extra):
    mf, mb = kf + mf_extra, kb + mb_extra
    w = edge_weight(kf, mf, kb, mb)
    assert w is None or 0.0 <= w <= 1.0


def test_edge_weight_monotone_in_fault_failures():
    ws = [edge_weight(k, 20, 2, 20) for k in range(21)]
    assert all(a <= b + 1e-12 for a, b in zip(ws, ws[1:]))


def test_edge_weight_none_when_baseline_saturated():
    assert edge_weight(20, 20, 40, 40) is None  # b ~ 0.976 >= 0.95


def test_edge_weight_zero_when_fault_no_worse_than_control():
    assert edge_weight(1, 20, 5, 20) == 0.0


def test_affected_set_is_transitive_dependents():
    callers = {"mid1": ["top"], "mid2": ["top"], "leaf": ["mid1", "mid2"], "side": ["other"]}
    assert affected_set(callers, "leaf") == {"leaf", "mid1", "mid2", "top"}
    assert affected_set(callers, "top") == {"top"}


Q = {n: 0.02 for n in NODES}


def _w(val):
    return {(u, v): val for v, u in EDGES}


def test_propagation_P_ge_q_and_unaffected_equal_q():
    P = propagate(EDGES, Q, _w(0.6), "leaf", 0.4)
    assert all(P[v] >= Q[v] - 1e-12 for v in NODES)
    assert P["other"] == Q["other"] and P["side"] == Q["side"]  # outside the affected set
    assert P["leaf"] == 0.4


def test_propagation_values_match_hand_calculation():
    P = propagate(EDGES, Q, _w(0.5), "leaf", 0.4)
    exp_mid = 1 - (1 - 0.02) * (1 - 0.5 * 0.4)  # 0.216
    exp_top = 1 - (1 - 0.02) * (1 - 0.5 * exp_mid) ** 2
    assert P["mid1"] == pytest.approx(exp_mid)
    assert P["top"] == pytest.approx(exp_top)


@settings(max_examples=60, deadline=None)
@given(st.floats(0, 1), st.floats(0, 1), st.floats(0, 1))
def test_propagation_monotone_in_weight_and_Pi(w1, w2, pi):
    lo, hi = sorted([w1, w2])
    a = propagate(EDGES, Q, _w(lo), "leaf", pi)
    b = propagate(EDGES, Q, _w(hi), "leaf", pi)
    assert all(a[v] <= b[v] + 1e-12 for v in NODES)
    c = propagate(EDGES, Q, _w(hi), "leaf", min(1.0, pi + 0.1))
    assert all(b[v] <= c[v] + 1e-12 for v in NODES)


def test_risk_is_weighted_mean():
    assert risk({"a": 0.2, "b": 0.6}, {"a": 1, "b": 3}) == pytest.approx((0.2 + 1.8) / 4)
