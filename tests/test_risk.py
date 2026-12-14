import math

import numpy as np

from cascade import model
from cascade.apps import chain
from cascade.contract import MethodSeeds, RunSpec, Thresholds, decide
from cascade.data import bootstrap_borderline
from cascade.eval.metrics import knee_bin
from cascade.risk import RiskCalculator
from cascade.scenarios import Change, Scenario
from cascade.sim import measure_slo

KW = {"window": 8.0, "warmup": 2.0, "drain": 3.0}


class Flat:
    """phi stuck on a saturated plateau at p: rho = 0, so m looks stable unless D5b fires."""

    def __init__(self, p):
        self.p = p

    def __call__(self, x):
        return self.p

    def d(self, x):
        return 0.0


def test_collapse_threshold_is_inclusive_and_configurable():
    m = model.LoadModel(mu={"a": 10.0}, lam_nom={"a": 1.0}, calls=[], phi={"a": Flat(0.5)})
    assert model.P_COLLAPSE == 0.5
    assert model.stability(m, 2.0).m == -math.inf
    assert model.stability(m, 2.0, p_collapse=0.7).m == 1.0
    assert model.headroom(m) == 0.0 and model.headroom(m, p_collapse=0.7) == 4.0


def test_calculator_is_deterministic_and_follows_the_rule():
    app = chain(3)
    sc = Scenario("t", app, "s2", Change(capacity_factor=0.9), {"s0": 1, "s1": 2, "s2": 3})
    run = RunSpec(sc, 1.5, (1.0, 1.5, 2.0), measure_slo(app, n=3, **KW), MethodSeeds(1, 2, 3), Thresholds())
    a, b = RiskCalculator(KW)(run, 10), RiskCalculator(KW)(run, 10)
    assert a == b and a.windows_used == 10
    assert a.decision == decide(a.R, a.m, a.collapsed, Thresholds())
    assert all(a.P[v] >= a.q[v] for v in ("s0", "s1"))


def test_borderline_flag_and_knee_bins():
    assert bootstrap_borderline(np.r_[np.ones(20), np.zeros(80)])  # A = 0.20
    assert not bootstrap_borderline(np.full(100, 0.05))
    assert [knee_bin(s) for s in (1.0, 1.25, 1.6, 1.75)] == ["s<1.25", "1.25<=s<=1.6", "1.25<=s<=1.6", "s>1.6"]
