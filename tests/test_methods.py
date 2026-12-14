from types import SimpleNamespace

import numpy as np
import pytest

from cascade.contract import CONTINUE, PAUSE, STOP, Budget, MethodSeeds, RiskReport, Thresholds
from cascade.estimators import propagate
from cascade.methods import (
    VariantCalculator, build, make_fixed, make_planner, posterior_probs, propagate_many, risk_many,
)

EDGES = [("top", "mid1"), ("top", "mid2"), ("mid1", "leaf"), ("mid2", "leaf"), ("other", "side")]  # (caller, callee)
NODES = ["top", "mid1", "mid2", "leaf", "other", "side"]
Q = {n: 0.02 for n in NODES}


def W(val):
    return {(u, v): val for v, u in EDGES}


def test_propagate_many_matches_propagate():
    rng = np.random.default_rng(0)
    for _ in range(20):
        w = {(u, v): float(rng.random()) for v, u in EDGES}
        pi = rng.random(5)
        many = propagate_many(EDGES, Q, w, "leaf", pi)
        for k, p in enumerate(pi):
            one = propagate(EDGES, Q, w, "leaf", float(p))
            assert all(many[v][k] == pytest.approx(one[v]) for v in NODES)


def test_original_eq3_differs_only_through_unaffected_parents():
    # v = "top2" calls an affected callee ("leaf") and an unaffected one ("side"), baseline q_side = 0.1
    edges = [("top2", "leaf"), ("top2", "side")]
    q = {"top2": 0.02, "leaf": 0.02, "side": 0.1}
    w = {("leaf", "top2"): 0.5, ("side", "top2"): 0.5}
    dedup = propagate_many(edges, q, w, "leaf", np.array([0.4]))["top2"][0]
    orig = propagate_many(edges, q, w, "leaf", np.array([0.4]), original=True)["top2"][0]
    assert orig > dedup
    assert dedup == pytest.approx(1 - 0.98 * (1 - 0.5 * 0.4))
    assert orig == pytest.approx(1 - 0.98 * (1 - 0.5 * 0.4) * (1 - 0.5 * 0.1))
    q0 = {**q, "side": 0.0}
    a = propagate_many(edges, q0, w, "leaf", np.array([0.4]))["top2"][0]
    b = propagate_many(edges, q0, w, "leaf", np.array([0.4]), original=True)["top2"][0]
    assert a == pytest.approx(b)


def test_risk_many_is_weighted_mean():
    assert risk_many({"a": np.array([0.2, 0.4]), "b": np.array([0.6, 0.0])}, {"a": 1, "b": 3})[0] == pytest.approx(0.5)


# ---- planner with a scripted calculator ------------------------------------------------------------------------
class FakeCache:
    def windows(self, *a, **k):
        pass


class FakeCalc:
    def __init__(self, script):
        self.cache, self.script, self.calls = FakeCache(), script, []

    def __call__(self, run, n):
        self.calls.append(n)
        return RiskReport("x", 1.5, "a", {}, {}, {}, 0.3, 0.5, 1.0, False, self.script(n), n)

    def early_counts(self, run, n):
        return 0, n


def fake_run(max_rounds=3):
    sc = SimpleNamespace(updated=lambda: None, service="a")
    return SimpleNamespace(budget=Budget(max_rounds=max_rounds), seeds=MethodSeeds(1, 2, 3), s_peak=1.5, scenario=sc,
                           thresholds=Thresholds())


def probs(*seq):
    it = iter(seq)
    return lambda *a, **k: np.array(next(it))


def test_uncertainty_planner_stops_at_first_round_when_decisive():
    calc = FakeCalc(lambda n: CONTINUE)
    rep = make_planner(calc, probs_fn=probs([0.99, 0.01, 0.0]))(fake_run())
    assert calc.calls == [10] and rep.windows_used == 10


def test_uncertainty_planner_runs_to_the_budget_when_never_decisive():
    calc = FakeCalc(lambda n: PAUSE)
    rep = make_planner(calc, probs_fn=probs(*[[0.5, 0.4, 0.1]] * 5))(fake_run())
    assert calc.calls == [10, 20, 30, 40] and rep.windows_used == 40


def test_uncertainty_planner_stops_mid_way():
    calc = FakeCalc(lambda n: PAUSE)
    rep = make_planner(calc, probs_fn=probs([0.5, 0.4, 0.1], [0.5, 0.4, 0.1], [0.0, 0.03, 0.97]))(fake_run())
    assert calc.calls == [10, 20, 30] and rep.windows_used == 30


def test_point_planner_stops_when_decision_repeats():
    calc = FakeCalc(lambda n: CONTINUE)
    make_planner(calc, kind="point")(fake_run())
    assert calc.calls == [10, 20]
    calc2 = FakeCalc(lambda n: CONTINUE if (n // 10) % 2 else PAUSE)  # alternates every round
    make_planner(calc2, kind="point")(fake_run())
    assert calc2.calls == [10, 20, 30, 40]


def test_escalate_pause_only_when_enabled_and_only_for_pause():
    assert make_planner(FakeCalc(lambda n: PAUSE), probs_fn=probs([0, 1, 0]))(fake_run()).decision == PAUSE
    assert make_planner(FakeCalc(lambda n: PAUSE), escalate_pause=True, probs_fn=probs([0, 1, 0]))(fake_run()).decision == STOP
    assert make_planner(FakeCalc(lambda n: CONTINUE), escalate_pause=True, probs_fn=probs([1, 0, 0]))(fake_run()).decision == CONTINUE


def test_planner_validates_kind_and_fixed_checks_budget():
    with pytest.raises(ValueError):
        make_planner(FakeCalc(lambda n: PAUSE), kind="nope")

    class Off(FakeCalc):
        def __call__(self, run, n):
            r = super().__call__(run, n)
            return RiskReport(**{**r.__dict__, "windows_used": n - 1})

    with pytest.raises(ValueError):
        make_fixed(Off(lambda n: PAUSE))(fake_run())


# ---- posterior probabilities -----------------------------------------------------------------------------------
def scen():
    view = SimpleNamespace(edge_list=lambda: [("top", "leaf")])
    return SimpleNamespace(model_view=lambda: view, service="leaf", c={"top": 1.0, "leaf": 1.0})


def rep(m=0.9):
    return RiskReport("x", 1.5, "leaf", {"top": 0.01, "leaf": 0.01}, {}, {("leaf", "top"): 0.5}, 0.0, m, 1.0, False, PAUSE, 10)


def test_posterior_probs_sum_to_one_and_follow_the_data():
    run = SimpleNamespace(scenario=scen(), thresholds=Thresholds())
    ok = posterior_probs(None, run, rep(), 0, 40)
    bad = posterior_probs(None, run, rep(), 40, 40)
    assert ok.sum() == pytest.approx(1.0) and bad.sum() == pytest.approx(1.0)
    assert ok[0] > 0.95 and bad[2] > 0.95
    assert np.array_equal(ok, posterior_probs(None, run, rep(), 0, 40))  # deterministic


def test_posterior_probs_respects_collapse_and_low_margin():
    run = SimpleNamespace(scenario=scen(), thresholds=Thresholds())
    assert posterior_probs(None, run, rep(m=-np.inf), 0, 40)[2] == pytest.approx(1.0)
    assert posterior_probs(None, run, rep(m=0.05), 0, 40)[1] > 0.95  # m below delta blocks Continue


# ---- registry --------------------------------------------------------------------------------------------------
def test_build_registry_shape_and_shared_cache():
    reg = build()
    assert set(reg.methods) == {"full", "abl_no_uncertainty", "B2", "abl_no_retry", "abl_orig_eq3"}
    assert set(reg.adaptive) == {"full", "abl_no_uncertainty"}
    assert not ({"B1", "B4"} & set(reg.methods))
    assert isinstance(reg.calculator, VariantCalculator)


def test_variant_calculator_validates_options():
    with pytest.raises(ValueError):
        VariantCalculator(w_scale="bad")
    with pytest.raises(ValueError):
        VariantCalculator(eq3="bad")
