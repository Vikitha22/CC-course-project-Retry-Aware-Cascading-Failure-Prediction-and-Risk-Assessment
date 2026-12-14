import math

import numpy as np
import pytest

from cascade.model import (
    A,
    Call,
    LoadModel,
    LogisticPhi,
    dA,
    headroom,
    jacobian,
    solve,
    stability,
)


def chain_model(r=2, n=3, rate=20.0, mu=60.0, x0=0.9, w=0.05):
    names = [f"s{k}" for k in range(n)]
    return LoadModel(
        mu={x: mu for x in names},
        lam_nom={names[0]: rate},
        calls=[Call(names[k], names[k + 1], 1.0, r) for k in range(n - 1)],
        phi={x: LogisticPhi(x0, w) for x in names},
    )


def test_A_is_geometric_sum():
    assert A(0.3, 0) == 1.0
    assert A(0.3, 2) == pytest.approx(1 + 0.3 + 0.09)
    assert A(0.5, 5) == pytest.approx((1 - 0.5**6) / (1 - 0.5))


def test_dA_matches_finite_difference():
    for p, r in [(0.3, 2), (0.7, 4), (0.1, 1)]:
        h = 1e-6
        assert dA(p, r) == pytest.approx((A(p + h, r) - A(p - h, r)) / (2 * h), rel=1e-5)


def residual(model, lam, s):
    """G(lam) - lam for eq. (4)."""
    p = {u: model.phi[u](lam[u] / model.mu[u]) for u in model.mu}
    out = {}
    for u in model.mu:
        g = s * model.lam_nom.get(u, 0.0)
        g += sum(c.a * lam[c.caller] * A(p[u], c.r) for c in model.calls if c.callee == u)
        out[u] = g - lam[u]
    return out


def test_fixed_point_satisfies_equation_and_matches_two_service_closed_form():
    m = chain_model(n=2, r=2, rate=40.0, mu=50.0)
    lam, p, ok = solve(m, 1.0)
    assert ok
    assert max(abs(v) for v in residual(m, lam, 1.0).values()) < 1e-8
    assert lam["s0"] == pytest.approx(40.0)
    assert lam["s1"] == pytest.approx(lam["s0"] * A(p["s1"], 2), rel=1e-9)


def test_fixed_point_is_smallest_root_by_monotone_iteration():
    m = chain_model(n=2, r=3, rate=30.0, mu=50.0)
    lam, _, _ = solve(m, 1.0)
    x = 30.0
    for _ in range(5000):
        x = 30.0 * A(m.phi["s1"](x / 50.0), 3)
    assert lam["s1"] == pytest.approx(x, rel=1e-6)


def test_jacobian_matches_finite_differences():
    m = chain_model(n=3, r=2, rate=25.0, mu=55.0)
    lam, p, _ = solve(m, 1.0)
    J, names = jacobian(m, lam, p)

    def G(vec):
        lm = dict(zip(names, vec, strict=True))
        res = residual(m, lm, 1.0)
        return np.array([res[n] + lm[n] for n in names])

    x0 = np.array([lam[n] for n in names])
    h = 1e-6
    Jn = np.zeros_like(J)
    for k in range(len(names)):
        d = np.zeros(len(names))
        d[k] = h
        Jn[:, k] = (G(x0 + d) - G(x0 - d)) / (2 * h)
    assert np.allclose(J, Jn, atol=1e-5)


def test_dag_rho_equals_largest_diagonal_term():
    m = chain_model(n=4, r=2, rate=25.0, mu=55.0)
    lam, p, _ = solve(m, 1.0)
    J, _ = jacobian(m, lam, p)
    assert max(abs(np.linalg.eigvals(J))) == pytest.approx(np.max(np.abs(np.diag(J))), abs=1e-9)
    st = stability(m, 1.0)
    assert st.rho == pytest.approx(np.max(np.abs(np.diag(J))), abs=1e-9)


def test_low_load_is_stable():
    m = chain_model(n=3, r=2, rate=5.0, mu=80.0)
    assert stability(m, 1.0).m > 0.9
    assert not stability(m, 1.0).collapsed


def test_collapse_gives_minus_infinity():
    m = chain_model(n=3, r=3, rate=60.0, mu=50.0)
    st = stability(m, 1.0)
    assert st.collapsed and st.m == -math.inf


def test_headroom_non_increasing_when_retries_increase():
    """Spec section 10: s* is non-increasing as retries r increase."""
    vals = [headroom(chain_model(n=3, r=r, rate=12.0, mu=60.0)) for r in range(0, 5)]
    assert all(a >= b for a, b in zip(vals, vals[1:])), vals
    assert vals[0] > vals[-1], vals


def test_headroom_uses_first_crossing():
    m = chain_model(n=3, r=3, rate=12.0, mu=60.0)
    s_star = headroom(m, delta=0.1)
    assert stability(m, s_star).m >= 0.1 if s_star > 0 else True
    assert stability(m, s_star + 0.05).m < 0.1


def test_out_of_fitted_range_counts_as_collapse():
    """D5: lam/mu beyond the range phi was fitted on gives m = -inf."""
    class Narrow(LogisticPhi):
        x_max = 0.3

    m = chain_model(n=2, r=1, rate=30.0, mu=60.0)
    m.phi = {u: Narrow() for u in m.mu}
    st = stability(m, 1.0)
    assert st.out_of_range and st.collapsed and st.m == -math.inf
