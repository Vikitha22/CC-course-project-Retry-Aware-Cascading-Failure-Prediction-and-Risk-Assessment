"""Estimators from SPEC v1: eq. (1) posterior, eq. (2) edge weights, eq. (3) propagation, eq. (6) risk.

Orientation (spec section 1): an edge u -> v means v depends on u, i.e. v *calls* u.
Failures propagate callee -> caller. `callees[v]` lists the u that v calls.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import networkx as nx
from scipy import stats

B_MAX = 0.95  # implementation choice: weight not estimable when baseline b_v >= B_MAX


def posterior(k: int, n: int) -> tuple[float, float]:
    """Beta(1,1) prior updated with k failed windows out of n (eq. 1)."""
    if not (0 <= k <= n):
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    return 1.0 + k, 1.0 + n - k


def post_mean(k: int, n: int) -> float:
    return (1.0 + k) / (2.0 + n)


def credible_interval(k: int, n: int, level: float = 0.9) -> tuple[float, float]:
    a, b = posterior(k, n)
    lo = (1.0 - level) / 2.0
    return float(stats.beta.ppf(lo, a, b)), float(stats.beta.ppf(1.0 - lo, a, b))


def edge_weight(k_fault: int, m_fault: int, k_ctrl: int, m_ctrl: int, b_max: float = B_MAX) -> float | None:
    """Eq. (2). Returns None when the baseline is too high to estimate (planner must request more tests)."""
    f = post_mean(k_fault, m_fault)
    b = post_mean(k_ctrl, m_ctrl)
    if b >= b_max:
        return None
    return max(0.0, (f - b) / (1.0 - b))


def affected_set(callers: Mapping[str, Sequence[str]], i: str) -> set[str]:
    """i plus every service that (transitively) depends on i. `callers[u]` = services that call u."""
    seen = {i}
    stack = [i]
    while stack:
        u = stack.pop()
        for v in callers.get(u, ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def propagate(
    edges: Sequence[tuple[str, str]],
    q: Mapping[str, float],
    w: Mapping[tuple[str, str], float],
    i: str,
    p_i: float,
) -> dict[str, float]:
    """Eq. (3) with decision D2. `edges` are (caller v, callee u) pairs.

    P_v = 1 - (1 - q_v) * prod_{u in callees(v) ∩ A_i} (1 - w_uv * P_u), evaluated callee-first.
    Services outside the affected set A_i keep P_v = q_v. P_i is the estimate from eq. (1).
    """
    g = nx.DiGraph()
    g.add_nodes_from(q)
    g.add_edges_from((u, v) for v, u in edges)  # propagation direction: callee -> caller
    callers: dict[str, list[str]] = {}
    callees: dict[str, list[str]] = {}
    for v, u in edges:
        callers.setdefault(u, []).append(v)
        callees.setdefault(v, []).append(u)
    aff = affected_set(callers, i)
    P = dict(q)
    P[i] = p_i
    for v in nx.topological_sort(g):
        if v == i or v not in aff:
            continue
        prod = 1.0
        for u in callees.get(v, ()):
            if u in aff:
                prod *= 1.0 - w[(u, v)] * P[u]
        P[v] = 1.0 - (1.0 - q[v]) * prod
    return P


def risk(P: Mapping[str, float], c: Mapping[str, float]) -> float:
    """Eq. (6): importance-weighted risk score."""
    tot = sum(c.values())
    return sum(c[v] * P[v] for v in c) / tot
