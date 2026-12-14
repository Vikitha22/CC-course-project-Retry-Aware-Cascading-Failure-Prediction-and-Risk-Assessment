import pytest
from hypothesis import given, settings, strategies as st

from cascade.schemas import Claim, Decision, Explanation, RiskReport, ServiceRisk, Thresholds
from cascade.verifier import decide, explain_with_verification, fallback_explanation, verify


def report(R=0.31, m=0.55, s_star=1.4, collapsed=False, n=20):
    svcs = [ServiceRisk(service="payment", P=0.62, q=0.30), ServiceRisk(service="checkout", P=0.41, q=0.02),
            ServiceRisk(service="frontend", P=0.20, q=0.01), ServiceRisk(service="email", P=0.03, q=0.03)]
    return RiskReport(updated_service="payment", s_peak=1.5, R=R, m=None if collapsed else m, s_star=s_star,
                      collapsed=collapsed, n_windows=n, services=svcs)


def good(rep):
    return Explanation(decision=decide(rep), summary="Payment is the main risk. Its failure probability is 0.62 and checkout follows at 0.41.",
                       services_mentioned=["payment", "checkout"],
                       claims=[Claim(kind="P", service="payment", value=0.62), Claim(kind="P", service="checkout", value=0.41)])


def test_decision_rule():
    assert decide(report(R=0.1, m=0.5)) == Decision.CONTINUE
    assert decide(report(R=0.3, m=0.5)) == Decision.PAUSE
    assert decide(report(R=0.1, m=0.05)) == Decision.PAUSE
    assert decide(report(R=0.5, m=0.9)) == Decision.STOP
    assert decide(report(R=0.1, m=-0.01)) == Decision.STOP
    assert decide(report(R=0.0, collapsed=True)) == Decision.STOP


def test_good_explanation_passes():
    rep = report()
    assert verify(good(rep), rep).ok


MUTATIONS = {
    "wrong decision": lambda e: e.model_copy(update={"decision": Decision.CONTINUE}),
    "unknown service": lambda e: e.model_copy(update={"services_mentioned": ["payment", "ghost"]}),
    "claim for unknown service": lambda e: e.model_copy(update={"claims": [Claim(kind="P", service="ghost", value=0.5)]}),
    "altered claim": lambda e: e.model_copy(update={"claims": [Claim(kind="P", service="payment", value=0.80)]}),
    "invented number in prose": lambda e: e.model_copy(update={"summary": "Payment fails with probability 0.93."}),
    "percent in prose wrong": lambda e: e.model_copy(update={"summary": "About 90% chance payment fails."}),
    "R claim wrong": lambda e: e.model_copy(update={"claims": [Claim(kind="R", value=0.05)]}),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_verifier_rejects_every_injected_inconsistency(name):
    rep = report()
    bad = MUTATIONS[name](good(rep))
    assert not verify(bad, rep).ok, name


def test_percent_in_prose_that_matches_is_accepted():
    rep = report()
    e = good(rep).model_copy(update={"summary": "Payment fails about 62% of the time."})
    assert verify(e, rep).ok


def test_service_names_with_digits_are_not_numbers():
    rep = RiskReport(updated_service="s1", s_peak=1.5, R=0.1, m=0.6, s_star=1.5, collapsed=False, n_windows=20,
                     services=[ServiceRisk(service="s1", P=0.1, q=0.1), ServiceRisk(service="s2", P=0.05, q=0.05)])
    e = Explanation(decision=Decision.CONTINUE, summary="s1 and s2 look safe.", services_mentioned=["s1", "s2"])
    assert verify(e, rep).ok


def test_collapsed_m_must_be_null_in_claims():
    rep = report(collapsed=True, R=0.2)
    ok = Explanation(decision=Decision.STOP, summary="Collapse detected.", claims=[Claim(kind="m", value=None)])
    assert verify(ok, rep).ok
    bad = ok.model_copy(update={"claims": [Claim(kind="m", value=0.5)]})
    assert not verify(bad, rep).ok


def test_claim_shape_validation():
    with pytest.raises(ValueError):
        Claim(kind="P", value=0.1)  # needs a service
    with pytest.raises(ValueError):
        Claim(kind="R", service="payment", value=0.1)
    with pytest.raises(ValueError):
        Claim(kind="R", value=None)


def test_report_validation():
    with pytest.raises(ValueError):
        RiskReport(updated_service="x", s_peak=1.5, R=0.1, m=0.5, s_star=1, collapsed=False, n_windows=1, services=[ServiceRisk(service="a", P=0, q=0)])
    with pytest.raises(ValueError):
        RiskReport(updated_service="a", s_peak=1.5, R=0.1, m=None, s_star=1, collapsed=False, n_windows=1, services=[ServiceRisk(service="a", P=0, q=0)])


@settings(max_examples=80, deadline=None)
@given(st.floats(0, 1), st.floats(-0.5, 1), st.floats(0, 4), st.booleans(),
       st.lists(st.tuples(st.floats(0, 1), st.floats(0, 1)), min_size=2, max_size=6))
def test_fallback_always_verifies(R, m, s_star, collapsed, pq):
    svcs = [ServiceRisk(service=f"svc{k}", P=p, q=q) for k, (p, q) in enumerate(pq)]
    rep = RiskReport(updated_service="svc0", s_peak=1.5, R=R, m=None if collapsed else m, s_star=s_star,
                     collapsed=collapsed, n_windows=20, services=svcs)
    fb = fallback_explanation(rep)
    res = verify(fb, rep)
    assert res.ok, res.errors
    assert fb.decision == decide(rep)


@settings(max_examples=60, deadline=None)
@given(st.floats(0.02, 0.98), st.floats(0.02, 0.98))
def test_claim_tolerance_boundary(p, off):
    rep = RiskReport(updated_service="a", s_peak=1.5, R=0.1, m=0.6, s_star=1.5, collapsed=False, n_windows=20,
                     services=[ServiceRisk(service="a", P=p, q=0.1), ServiceRisk(service="b", P=0.1, q=0.1)])
    e = Explanation(decision=Decision.CONTINUE, summary="ok", claims=[Claim(kind="P", service="a", value=round(p, 2))])
    assert verify(e, rep).ok  # rounding to 2 decimals is accepted
    e2 = e.model_copy(update={"claims": [Claim(kind="P", service="a", value=p + 0.011)]})
    assert not verify(e2, rep).ok  # a real error is rejected


def test_loop_accepts_good_first_try():
    rep = report()
    exp, logs = explain_with_verification(lambda r, fb: good(r), rep)
    assert exp.decision == decide(rep) and len(logs) == 1 and logs[0].source == "llm" and logs[0].result.ok


def test_loop_retries_with_feedback_then_succeeds():
    rep = report()
    calls = []

    def propose(r, fb):
        calls.append(fb)
        return MUTATIONS["altered claim"](good(r)) if len(calls) == 1 else good(r)

    exp, logs = explain_with_verification(propose, rep)
    assert len(logs) == 2 and calls[0] is None and "does not match" in calls[1]
    assert not logs[0].result.ok and logs[1].result.ok


def test_loop_falls_back_after_two_rejections_and_logs_everything():
    rep = report()
    exp, logs = explain_with_verification(lambda r, fb: MUTATIONS["wrong decision"](good(r)), rep)
    assert [l.source for l in logs] == ["llm", "llm", "fallback"]
    assert verify(exp, rep).ok and exp.decision == decide(rep)


def test_loop_treats_proposer_exception_as_rejection():
    rep = report()

    def boom(r, fb):
        raise ValueError("schema invalid")

    exp, logs = explain_with_verification(boom, rep)
    assert logs[-1].source == "fallback" and not logs[0].result.ok
