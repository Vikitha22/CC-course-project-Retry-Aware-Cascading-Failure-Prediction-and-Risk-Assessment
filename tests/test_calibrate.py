import numpy as np
import pytest

from cascade.apps import chain, shop
from cascade.calibrate import fit_phi, fit_phis, to_load_model
from cascade.model import LogisticPhi, solve
from cascade.sim import run_windows

FAST = dict(window=20.0, warmup=2.0, drain=5.0)


def test_fit_phi_recovers_a_logistic_and_is_monotone_bounded_saturating():
    rng = np.random.default_rng(0)
    truth = LogisticPhi(0.9, 0.06)
    x = rng.uniform(0.2, 1.6, 600)
    y = np.clip([truth(v) + rng.normal(0, 0.05) for v in x], 0, 1)
    f = fit_phi(x, y)
    grid = np.linspace(0.2, 1.6, 200)
    vals = np.array([f(v) for v in grid])
    assert np.all(np.diff(vals) >= -1e-12) and vals.min() >= 0 and vals.max() <= 1
    assert max(abs(f(v) - truth(v)) for v in np.linspace(0.3, 1.5, 50)) < 0.12
    assert f(5.0) == f(f.x_max)  # saturates beyond the fitted range
    assert all(f.d(v) >= 0 for v in grid) and f.d(5.0) == 0.0
    assert f.x_max == pytest.approx(x.max(), abs=0.1)


def test_fit_phi_needs_data():
    with pytest.raises(ValueError):
        fit_phi([0.5, 0.5], [0.0, 0.0])


def test_to_load_model_maps_the_application():
    app = shop()
    m = to_load_model(app, {v: LogisticPhi() for v in app.services})
    assert m.mu["payment"] == pytest.approx(app.services["payment"].mu)
    assert m.lam_nom["frontend"] == 48.0 and m.lam_nom["payment"] == 0.0
    assert {(c.caller, c.callee, c.a, c.r) for c in m.calls} >= {("frontend", "checkout", 0.2, 2)}
    assert len(m.order()) == 8


def test_fitted_model_matches_simulator_when_not_near_the_knee():
    """Away from the knee the fitted model and the simulator agree. Near the knee they do not: see docs/sim_notes.md."""
    app = chain(n=2, rate=30.0, retries=2, timeout=0.3, servers=2, service_time=0.03)
    phis = fit_phis(app, (0.5, 1.0, 1.5, 2.0, 2.5), 8, seed=1, **FAST)
    m = to_load_model(app, phis)
    for s in (0.5, 1.0):
        lam, p, ok = solve(m, s)
        sim = np.mean([w.rate("s1") for w in run_windows(app, s, 8, seed=99, **FAST)])
        assert ok and lam["s1"] == pytest.approx(sim, rel=0.03) and p["s1"] < 0.01
