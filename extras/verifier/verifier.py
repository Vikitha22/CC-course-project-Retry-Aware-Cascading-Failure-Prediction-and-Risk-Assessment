"""Deterministic verifier and bounded explanation loop (SPEC v1 section 4)."""
from __future__ import annotations

import math
import re
from collections.abc import Callable

from .schemas import AttemptLog, Claim, Decision, Explanation, RiskReport, VerifyResult

TOL = 0.005 + 1e-9  # numbers are quoted to two decimals
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?")


def decide(rep: RiskReport) -> Decision:
    """Decision rule (section 3). Collapse is Stop (D5)."""
    t = rep.thresholds
    if rep.collapsed or rep.R >= t.r_stop or (rep.m is not None and rep.m < 0):
        return Decision.STOP
    if rep.R < t.r_continue and rep.m is not None and rep.m >= t.delta:
        return Decision.CONTINUE
    return Decision.PAUSE


def _claim_truth(c: Claim, rep: RiskReport) -> tuple[bool, float | None]:
    if c.kind == "R":
        return True, rep.R
    if c.kind == "m":
        return True, rep.m
    if c.kind == "s_star":
        return True, rep.s_star
    svc = rep.by_name().get(c.service or "")
    if svc is None:
        return False, None
    return True, svc.P if c.kind == "P" else svc.q


def _allowed_numbers(rep: RiskReport) -> list[float]:
    t = rep.thresholds
    nums = [rep.R, rep.s_star, rep.s_peak, t.r_continue, t.r_stop, t.delta, float(rep.n_windows), float(rep.round)]
    if rep.m is not None:
        nums.append(rep.m)
    for s in rep.services:
        nums += [s.P, s.q]
    nums += [float(k) for k in range(0, len(rep.services) + 1)]  # counts such as "3 services"
    return nums


def _prose_numbers(text: str, names: list[str]) -> list[float]:
    for n in sorted(names, key=len, reverse=True):  # service names like s1 or checkout2 are not numbers
        text = text.replace(n, " ")
    out = []
    for tok in _NUM.findall(text):
        out.append(float(tok[:-1]) / 100.0 if tok.endswith("%") else float(tok))
    return out


def verify(exp: Explanation, rep: RiskReport) -> VerifyResult:
    errors: list[str] = []
    names = rep.by_name()
    truth = decide(rep)
    if exp.decision != truth:
        errors.append(f"decision {exp.decision.value} != rule output {truth.value}")
    for s in exp.services_mentioned:
        if s not in names:
            errors.append(f"unknown service in services_mentioned: {s}")
    for c in exp.claims:
        known, val = _claim_truth(c, rep)
        if not known:
            errors.append(f"claim names unknown service: {c.service}")
        elif (val is None) != (c.value is None) or (val is not None and abs(val - c.value) > TOL):
            errors.append(f"claim {c.kind}{'/' + c.service if c.service else ''}={c.value} does not match report {val}")
    allowed = _allowed_numbers(rep)
    for x in _prose_numbers(exp.summary, list(names)):
        if not any(math.isclose(x, a, abs_tol=TOL) for a in allowed):
            errors.append(f"number {x:g} in summary matches nothing in the report")
    return VerifyResult(ok=not errors, errors=errors)


def fallback_explanation(rep: RiskReport) -> Explanation:
    """Templated explanation built only from the report; always verifies."""
    d = decide(rep)
    top = sorted(rep.services, key=lambda s: s.P, reverse=True)[:3]
    m_txt = "collapsed" if rep.m is None else f"{rep.m:.2f}"
    text = (
        f"Decision: {d.value}. Risk score R={rep.R:.2f} at scale {rep.s_peak:g}, stability margin m={m_txt}, "
        f"safe headroom {rep.s_star:.2f}. Highest failure probability: "
        + ", ".join(f"{s.service} {s.P:.2f}" for s in top) + "."
    )
    claims = [Claim(kind="R", value=round(rep.R, 2)), Claim(kind="m", value=None if rep.m is None else round(rep.m, 2)),
              Claim(kind="s_star", value=round(rep.s_star, 2))]
    claims += [Claim(kind="P", service=s.service, value=round(s.P, 2)) for s in top]
    return Explanation(decision=d, summary=text, services_mentioned=[s.service for s in top], claims=claims)


Proposer = Callable[[RiskReport, str | None], Explanation]


def explain_with_verification(propose: Proposer, rep: RiskReport, max_retries: int = 1) -> tuple[Explanation, list[AttemptLog]]:
    """Ask the LLM; on rejection retry up to `max_retries` times with the verifier's errors; then use the fallback."""
    logs: list[AttemptLog] = []
    feedback: str | None = None
    for attempt in range(max_retries + 1):
        try:
            exp = propose(rep, feedback)
        except Exception as e:  # schema-invalid output counts as a rejection
            res = VerifyResult(ok=False, errors=[f"proposer error: {type(e).__name__}: {e}"])
            logs.append(AttemptLog(attempt=attempt, source="llm", feedback=feedback, explanation=None, result=res))
            feedback = "; ".join(res.errors)
            continue
        res = verify(exp, rep)
        logs.append(AttemptLog(attempt=attempt, source="llm", feedback=feedback, explanation=exp, result=res))
        if res.ok:
            return exp, logs
        feedback = "; ".join(res.errors)
    fb = fallback_explanation(rep)
    logs.append(AttemptLog(attempt=len(logs), source="fallback", feedback=feedback, explanation=fb, result=verify(fb, rep)))
    return fb, logs
