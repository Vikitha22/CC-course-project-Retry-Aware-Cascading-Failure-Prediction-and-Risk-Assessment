import numpy as np
import pytest

from cascade.apps import SHOP_C, chain, shop
from cascade.data import (
    CONTINUE,
    PAUSE,
    STOP,
    collapse_from,
    control_counts,
    early_counts,
    fault_counts,
    heldout_outcome,
    label_from,
    reference_rate,
    window_seeds,
)
from cascade.estimators import edge_weight
from cascade.sim import measure_slo, window_seeds_for

FAST = dict(window=20.0, warmup=2.0, drain=5.0)


def test_window_seeds_are_distinct_deterministic_and_root_dependent():
    a, b = window_seeds(7), window_seeds(7)
    assert a == b and window_seeds(8) != a
    vals = [a.control, a.fault, a.early, a.heldout, a.reference]
    assert len(set(vals)) == 5


def test_no_window_is_shared_between_estimation_and_checking_sets():
    s = window_seeds(1)
    sets = {k: set(window_seeds_for(v, 1.5, (), 200)) for k, v in s.__dict__.items()}
    keys = list(sets)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            assert not sets[k1] & sets[k2], (k1, k2)


def test_collapse_needs_three_consecutive_windows():
    assert collapse_from(np.array([0.6, 0.6, 0.4, 0.6, 0.6, 0.6]))
    assert not collapse_from(np.array([0.6, 0.6, 0.4, 0.6, 0.6]))
    assert not collapse_from(np.array([0.49, 0.49, 0.49]))


@pytest.mark.parametrize(
    "A, collapse, label",
    [(0.0, False, CONTINUE), (0.199, False, CONTINUE), (0.2, False, PAUSE), (0.49, False, PAUSE),
     (0.5, False, STOP), (0.05, True, STOP)],
)
def test_d7_label_rule(A, collapse, label):
    assert label_from(A, collapse) == label


def test_heldout_outcome_identities_and_label():
    app = shop().changed("payment", capacity_factor=0.5)
    slo = measure_slo(shop(), n=8, **FAST)
    o = heldout_outcome(app, slo, SHOP_C, 1.5, 6, seed=9, **FAST)
    tot = sum(SHOP_C.values())
    assert o.A == pytest.approx(sum(SHOP_C[v] * o.freq[v] for v in SHOP_C) / tot)
    assert o.A == pytest.approx(o.r_obs.mean())
    assert o.y.shape == (6, 8) and o.freq["payment"] == 1.0
    assert o.label in (PAUSE, STOP) and o.A > 0.3


def test_fault_counts_all_windows_fail_for_direct_caller():
    app = shop()
    slo = measure_slo(app, n=8, **FAST)
    k, m = fault_counts(app, slo, "payment", 1.0, 5, seed=3, **FAST)["checkout"]
    assert (k, m) == (5, 5)


def test_early_and_reference_counts_are_consistent():
    app = shop().changed("payment", capacity_factor=0.5)
    slo = measure_slo(shop(), n=8, **FAST)
    k, n = early_counts(app, slo, "payment", 1.5, 6, seed=2, **FAST)
    assert n == 6 and 0 <= k <= n
    assert 0.0 <= reference_rate(app, slo, "payment", 1.5, 6, seed=5, **FAST) <= 1.0


def test_control_counts_cover_all_services():
    app = shop()
    slo = measure_slo(app, n=8, **FAST)
    cc = control_counts(app, slo, 1.0, 4, seed=1, **FAST)
    assert set(cc) == set(app.services) and all(n == 4 for _, n in cc.values())


def test_edge_weight_in_unit_interval_and_monotone_in_injected_failure_strength():
    """Spec section 10: w_uv in [0,1] and monotone in injected failure strength (callee error probability)."""
    ws = []
    for e in (0.0, 0.02, 0.10, 0.5, 1.0):
        app = chain(n=2, rate=20.0, retries=0, timeout=2.0, servers=8, service_time=0.005).changed("s1", err_prob=e)
        slo = {"s0": 5.0, "s1": 5.0}
        k, m = fault_counts(app, slo, "s1", 1.0, 8, seed=4, **FAST)["s0"] if e == 1.0 else control_counts(
            app, slo, 1.0, 8, seed=4, **FAST
        )["s0"]
        ws.append(edge_weight(k, m, 0, 8))
    assert all(w is not None and 0.0 <= w <= 1.0 for w in ws)
    assert all(a <= b + 1e-12 for a, b in zip(ws, ws[1:])) and ws[0] < ws[-1]
