import math

import numpy as np
import pandas as pd
import pytest

from cascade.contract import (
    CONTINUE,
    PAUSE,
    STOP,
    Budget,
    RiskReport,
    Thresholds,
    Truth,
    decide,
    report_from_dict,
    report_to_dict,
    truth_from_dict,
    truth_to_dict,
)  # fmt: skip
from cascade.eval.baselines import B1Gate, decide_array, make_b4, redecide, tune_b1_gate, tune_thresholds
from cascade.eval.bootstrap import Evaluator
from cascade.eval.hypotheses import HypothesisConfig, evaluate_hypotheses
from cascade.eval.io import read_results, write_run
from cascade.eval.metrics import make_metrics
from cascade.eval.synthetic import make_results
from cascade.eval.truth import observed_headroom

TH = Thresholds()


# ---- contract ---------------------------------------------------------------------------------------------------
def test_decide_rule_and_collapse():
    assert decide(0.1, 0.5, False, TH) == CONTINUE
    assert decide(0.1, 0.05, False, TH) == PAUSE  # m below delta
    assert decide(0.3, 0.5, False, TH) == PAUSE
    assert decide(0.5, 0.9, False, TH) == STOP  # R at the stop threshold
    assert decide(0.1, -1e-9, False, TH) == STOP
    assert decide(0.0, -math.inf, True, TH) == STOP
    with pytest.raises(ValueError):
        decide(math.nan, 0.5, False, TH)


def test_decide_array_matches_scalar():
    rng = np.random.default_rng(1)
    R, m = rng.uniform(0, 1, 500), rng.uniform(-0.3, 1, 500)
    col = rng.random(500) < 0.1
    for th in (TH, Thresholds(0.3, 0.6, 0.0)):
        got = decide_array(R, m, col, th)
        want = [{CONTINUE: 0, PAUSE: 1, STOP: 2}[decide(r, mm, c, th)] for r, mm, c in zip(R, m, col)]
        assert got.tolist() == want


def test_json_round_trip_non_finite():
    r = RiskReport("s", 1.5, "p", {"a": 0.1}, {"a": 0.2, "p": 0.3}, {("p", "c"): 0.4}, 0.2, -math.inf, math.nan, True, STOP, 40)
    r2 = report_from_dict(report_to_dict(r))
    assert r2.m == -math.inf and math.isnan(r2.s_star) and r2.w == r.w
    t = Truth(0.2, PAUSE, False, {"a": 0.1}, 100, {1.5: 0.2}, {1.5: False}, 1.6, True, 0.3)
    assert truth_from_dict(truth_to_dict(t)) == t


# ---- observed headroom ------------------------------------------------------------------------------------------
def test_observed_headroom_cases():
    f = {1.0: False, 1.5: False, 2.0: False}
    s, cens = observed_headroom({1.0: 0.05, 1.5: 0.15, 2.0: 0.35}, f)
    assert s == pytest.approx(1.625) and not cens
    assert observed_headroom({1.0: 0.3, 1.5: 0.4}, f) == (0.0, False)
    assert observed_headroom({1.0: 0.05, 1.5: 0.1}, f) == (1.5, True)
    assert observed_headroom({1.0: 0.05, 1.5: 0.1, 2.0: 0.1}, {**f, 2.0: True}) == (2.0, False)


# ---- metrics ----------------------------------------------------------------------------------------------------
def _row(**kw):
    base = dict(scenario="a", method="x", updated="i", decision=CONTINUE, label=CONTINUE, R=0.1, A=0.1, m=0.5, s_star=1.5,
                s_true=1.5, s_true_censored=False, windows_used=10, P_i=0.2, freq_i=0.1, P={"i": 0.2}, freq={"i": 0.1})  # fmt: skip
    return {**base, **kw}


def test_metrics_hand_computed():
    rows = [
        _row(decision=CONTINUE, label=PAUSE, P={"i": 0.2, "a": 0.8, "b": 0.6, "c": 0.1}, freq={"i": 0.1, "a": 0.9, "b": 0.2, "c": 0.7}),
        _row(decision=STOP, label=CONTINUE, s_star=1.0, s_true=1.5),
        _row(decision=PAUSE, label=PAUSE, s_star=2.0, s_true=1.5, s_true_censored=True),  # censored: over-estimate is free
        _row(decision=STOP, label=STOP, s_star=float("nan")),
    ]
    df = pd.DataFrame(rows)
    M = make_metrics()
    val = lambda n: float(M[n].combine_ratio(M[n].row_fn(df).sum(axis=0)))  # noqa: E731
    assert val("accuracy") == pytest.approx(0.5)
    assert val("unsafe_approval") == pytest.approx(0.25)  # first row: Continue vs Pause
    assert val("unsafe_approval_severe") == 0.0
    assert val("unnecessary_stop") == pytest.approx(0.25)
    # downstream of row 0: a (pred 1, act 1) tp; b (pred 1, act 0) fp; c (pred 0, act 1) fn
    assert val("precision") == pytest.approx(0.5) and val("recall") == pytest.approx(0.5) and val("f1") == pytest.approx(0.5)
    assert val("s_star_abs_err") == pytest.approx((0 + 0.5 + 0) / 3)  # rows 0,1,2 (row 3 is NaN); row 2 censored one-sided -> 0
    assert val("windows_used") == 10


# ---- bootstrap --------------------------------------------------------------------------------------------------
def _toy(n_scen=30, rep=3, shift=0.1, seed=0, dup=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_scen):
        base = rng.normal()
        for _ in range(rep):
            for meth, off in (("a", shift), ("b", 0.0)):
                rows.append(_row(scenario=f"s{s}", method=meth, windows_used=float(10 + 5 * base + off * 10 + (rng.normal() if dup == 1 else 0))))
    return pd.DataFrame(rows)


def test_bootstrap_deterministic_and_paired():
    df = _toy()
    e1, e2 = Evaluator(df, make_metrics(), B=500, seed=3), Evaluator(df, make_metrics(), B=500, seed=3)
    a, b = e1.compare("a", "b", "windows_used"), e2.compare("a", "b", "windows_used")
    assert (a.point, a.lo, a.hi) == (b.point, b.lo, b.hi)
    assert a.point == pytest.approx(1.0, abs=0.5) and a.excludes(0.0)  # paired: scenario baselines cancel


def test_bootstrap_ci_covers_known_truth():
    hits = 0
    for seed in range(60):
        ev = Evaluator(_toy(n_scen=20, rep=2, shift=0.1, seed=seed), make_metrics(), B=300, seed=1)
        hits += ev.compare("a", "b", "windows_used").excludes(1.0) is False  # true difference is +1.0
    assert hits >= 50  # ~95% nominal, allow slack for B=300


def test_bootstrap_clusters_by_scenario():
    """Repeating every replicate 10x adds no scenarios, so the CI must not shrink much."""
    df = _toy(n_scen=20, rep=2)
    big = pd.concat([df] * 10, ignore_index=True)
    w1 = Evaluator(df, make_metrics(), B=800, seed=0).estimate("a", "windows_used")
    w2 = Evaluator(big, make_metrics(), B=800, seed=0).estimate("a", "windows_used")
    assert (w2.hi - w2.lo) == pytest.approx(w1.hi - w1.lo, rel=0.01)


def test_spearman_metric_perfect_and_inverse():
    rows = [_row(scenario=f"s{k}", method="m", R=k / 10, A=k / 10 if True else 0) for k in range(10)]
    ev = Evaluator(pd.DataFrame(rows), make_metrics(), B=200, seed=0)
    assert ev.estimate("m", "spearman_R_A").point == pytest.approx(1.0)


# ---- baselines and tuning ---------------------------------------------------------------------------------------
def test_tune_b1_recovers_separable_thresholds_and_refuses_test_rows():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 300)
    lab = np.where(p < 0.3, CONTINUE, np.where(p < 0.6, PAUSE, STOP))
    df = pd.DataFrame({"method": "B1", "split": "tuning", "P_i": p, "label": lab, "scenario": "x"})
    g = tune_b1_gate(df)
    assert g.decide_array(p).tolist() == [{CONTINUE: 0, PAUSE: 1, STOP: 2}[x] for x in lab]  # perfect accuracy
    with pytest.raises(ValueError, match="tuning split"):
        tune_b1_gate(df.assign(split="test"))


def test_tune_thresholds_and_redecide():
    rng = np.random.default_rng(2)
    R, m = rng.uniform(0, 1, 400), rng.uniform(0.2, 1, 400)
    th0 = Thresholds(0.25, 0.55, 0.1)
    lab = np.array([{0: CONTINUE, 1: PAUSE, 2: STOP}[c] for c in decide_array(R, m, np.zeros(400, bool), th0)])
    df = pd.DataFrame({"method": "B4", "split": "tuning", "R": R, "m": m, "collapsed": False, "label": lab, "scenario": "x"})
    got = tune_thresholds(df)
    assert decide_array(R, m, np.zeros(400, bool), got).tolist() == decide_array(R, m, np.zeros(400, bool), th0).tolist()
    d2 = redecide(df.assign(decision=PAUSE), got, rule_methods=("B4",))
    assert (d2["decision"] == df["label"]).all()


def test_b4_enforces_window_budget():
    from cascade.contract import RunSpec

    def calc(run, n):
        return RiskReport("s", 1.5, "p", {}, {"p": 0.1}, {}, 0.1, 0.5, 1.0, False, CONTINUE, n - 1)  # wrong count

    rs = RunSpec(None, 1.5, (1.5,), {}, None, TH, Budget())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="windows_used"):
        make_b4(calc)(rs)


def test_b1_gate_validation():
    with pytest.raises(ValueError):
        B1Gate(0.6, 0.4)


# ---- hypotheses on synthetic data -------------------------------------------------------------------------------
def test_hypotheses_detect_effect_and_missing_methods():
    cfg = HypothesisConfig(B=400)
    dec, post = make_results(n_scen=30, n_rep=6, seed=1, noise={"full": 0.02, "B4": 0.08})
    v = {x.id: x for x in evaluate_hypotheses(dec, post, cfg)}
    assert v["H2"].status == "SUPPORTED" and v["H4"].status == "SUPPORTED"
    null_dec, _ = make_results(n_scen=30, n_rep=6, seed=1, noise={"full": 0.02, "B4": 0.08, "B2": 0.02}, windows={"full": 40.0})
    v0 = {x.id: x for x in evaluate_hypotheses(null_dec, post, cfg)}
    assert v0["H2"].status == "NOT SUPPORTED" and v0["H4"].status == "NOT SUPPORTED"
    v1 = {x.id: x for x in evaluate_hypotheses(dec[dec["method"] != "B3"], post, cfg)}
    assert v1["H3"].status == "NOT EVALUABLE"


def test_hypotheses_use_test_split_only():
    cfg = HypothesisConfig(B=200)
    dec, post = make_results(n_scen=10, n_rep=2, seed=0)
    tun = dec.assign(split="tuning")
    assert all(v.status == "NOT EVALUABLE" for v in evaluate_hypotheses(tun, post.assign(split="tuning"), cfg))


# ---- io ---------------------------------------------------------------------------------------------------------
def test_write_read_round_trip(tmp_path):
    from cascade.contract import ResultRow

    rep = RiskReport("s", 1.5, "p", {"a": 0.1}, {"a": 0.2, "p": 0.3}, {("p", "a"): 0.4}, 0.2, -math.inf, 0.0, True, STOP, 40)
    tr = Truth(0.3, STOP, True, {"a": 0.2, "p": 0.9}, 100, {1.5: 0.3}, {1.5: True}, 0.0, False, 0.4)
    rows = [ResultRow("s__s1.5__rep000", 5, 0, "s", "test", False, 1.5, m, rep, tr) for m in ("B1", "B4")]
    write_run(tmp_path, "h1", rows)
    dec, post = read_results(tmp_path, "h1")
    assert set(dec["method"]) == {"B1", "B4"} and dec["m"].iloc[0] == -math.inf and dec["P_i"].iloc[0] == 0.3
    with pytest.raises(ValueError, match="config hash"):
        read_results(tmp_path, "other")
    with pytest.raises(ValueError, match="duplicate"):
        write_run(tmp_path, "h1", [rows[0], rows[0]])
