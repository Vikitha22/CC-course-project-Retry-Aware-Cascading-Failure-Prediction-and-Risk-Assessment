"""Retry-aware load model, eq. (4)-(5), decisions D4-D6 (SPEC v1).

lam_u = s*lam_nom_u + sum_v a_vu * lam_v * A(p_u, r_vu),   p_u = phi_u(lam_u / mu_u)
On a DAG the system is solved callers-first; the smallest fixed point is taken (the operating point reached
as load builds up). Collapse gives m = -inf (D5). Collapse means: no root below the bracket, any p_u >= P_COLLAPSE,
or lam_u/mu_u beyond the range over which phi_u was fitted (when phi carries an `x_max` attribute).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.optimize import brentq

P_COLLAPSE = 0.5  # D5b (spec-v2, PROVISIONAL until the tuning-split sweep): any p >= this is a collapse


def A(p: float, r: int) -> float:
    """Expected attempts per request: 1 + p + ... + p^r."""
    return float(sum(p**j for j in range(r + 1)))


def dA(p: float, r: int) -> float:
    """dA/dp."""
    return float(sum(j * p ** (j - 1) for j in range(1, r + 1)))


@dataclass(frozen=True)
class LogisticPhi:
    """phi(x) = 1 / (1 + exp(-(x - x0)/w)): failure probability vs utilisation x = lam/mu. Monotone, in [0,1] (D6)."""

    x0: float = 0.9
    w: float = 0.05

    def __call__(self, x: float) -> float:
        z = (x - self.x0) / self.w
        return 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0

    def d(self, x: float) -> float:
        p = self(x)
        return p * (1.0 - p) / self.w


@dataclass(frozen=True)
class Call:
    caller: str
    callee: str
    a: float  # calls from caller to callee per caller request
    r: int  # max retries


@dataclass
class LoadModel:
    mu: Mapping[str, float]
    lam_nom: Mapping[str, float]  # external load at s = 1 (entry services; 0 elsewhere)
    calls: list[Call]
    phi: Mapping[str, object]

    def order(self) -> list[str]:
        g = nx.DiGraph()
        g.add_nodes_from(self.mu)
        g.add_edges_from((c.caller, c.callee) for c in self.calls)
        return list(nx.topological_sort(g))  # callers first (raises if cyclic)


@dataclass
class Stability:
    lam: dict[str, float]
    p: dict[str, float]
    rho: float
    m: float
    collapsed: bool
    out_of_range: bool = False


def solve(model: LoadModel, s: float, grid: int = 600) -> tuple[dict[str, float], dict[str, float], bool]:
    """Smallest fixed point of eq. (4) on a DAG. Returns (lam, p, ok)."""
    lam: dict[str, float] = {}
    p: dict[str, float] = {}
    incoming: dict[str, list[Call]] = {u: [] for u in model.mu}
    for c in model.calls:
        incoming[c.callee].append(c)
    ok = True
    for u in model.order():
        base = s * model.lam_nom.get(u, 0.0)
        ins = [(c.a * lam[c.caller], c.r) for c in incoming[u]]
        phi = model.phi[u]
        mu = model.mu[u]

        def g(x: float, phi=phi, mu=mu, base=base, ins=ins) -> float:
            pu = phi(x / mu)
            return base + sum(w * A(pu, r) for w, r in ins)

        def resid(x: float, g=g) -> float:
            return g(x) - x

        lam_max = base + sum(w * (r + 1) for w, r in ins)
        if lam_max <= 0.0:
            lam[u], p[u] = 0.0, phi(0.0)
            continue
        xs = np.linspace(0.0, lam_max, grid)
        hs = np.array([resid(x) for x in xs])
        idx = np.nonzero(hs <= 0.0)[0]
        if len(idx) == 0:
            ok = False
            lam[u] = lam_max
        elif idx[0] == 0:
            lam[u] = 0.0
        else:
            lo, hi = xs[idx[0] - 1], xs[idx[0]]
            lam[u] = brentq(resid, lo, hi, xtol=1e-12 * max(1.0, lam_max))
        p[u] = phi(lam[u] / mu)
    return lam, p, ok


def jacobian(model: LoadModel, lam: Mapping[str, float], p: Mapping[str, float]) -> tuple[np.ndarray, list[str]]:
    """J*_{uw} = a_{wu} A(p_u, r_wu) + delta_{uw} (phi'_u / mu_u) sum_v a_{vu} lam_v A'(p_u, r_vu)."""
    names = list(model.mu)
    ix = {n: k for k, n in enumerate(names)}
    J = np.zeros((len(names), len(names)))
    for c in model.calls:
        J[ix[c.callee], ix[c.caller]] += c.a * A(p[c.callee], c.r)
    for u in names:
        gain = sum(c.a * lam[c.caller] * dA(p[u], c.r) for c in model.calls if c.callee == u)
        J[ix[u], ix[u]] += model.phi[u].d(lam[u] / model.mu[u]) / model.mu[u] * gain
    return J, names


def stability(model: LoadModel, s: float, p_collapse: float | None = None) -> Stability:
    """Eq. (5) with D5: m = -inf if collapsed."""
    p_collapse = P_COLLAPSE if p_collapse is None else p_collapse
    lam, p, ok = solve(model, s)
    out_of_range = any(lam[u] / model.mu[u] > getattr(model.phi[u], "x_max", math.inf) for u in model.mu)
    collapsed = (not ok) or out_of_range or any(v >= p_collapse for v in p.values())
    J, _ = jacobian(model, lam, p)
    rho = float(np.max(np.abs(np.linalg.eigvals(J)))) if J.size else 0.0
    m = -math.inf if collapsed else 1.0 - rho
    return Stability(lam=lam, p=p, rho=rho, m=m, collapsed=collapsed, out_of_range=out_of_range)


def headroom(
    model: LoadModel, delta: float = 0.1, s_max: float = 4.0, step: float = 0.05, p_collapse: float | None = None
) -> float:
    """D4: largest grid s such that m(s') >= delta for all s' <= s. Returns 0.0 if already violated at the first step."""
    best = 0.0
    k = 1
    while k * step <= s_max + 1e-9:
        s = k * step
        if stability(model, s, p_collapse).m < delta:
            break
        best = s
        k += 1
    return best
