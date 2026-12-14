"""Small synthetic applications with known ground truth."""
from __future__ import annotations

from .sim import AppSpec, EdgeSpec, ServiceSpec


def chain(
    n: int = 3, rate: float = 20.0, retries: int = 2, timeout: float = 0.5, servers: int = 4, service_time: float = 0.05
) -> AppSpec:
    """s0 -> s1 -> ... -> s{n-1} (s_k calls s_{k+1}); external load enters s0."""
    names = [f"s{k}" for k in range(n)]
    return AppSpec(
        services={x: ServiceSpec(servers=servers, service_time=service_time) for x in names},
        edges=tuple(EdgeSpec(names[k], names[k + 1], a=1.0, retries=retries, timeout=timeout) for k in range(n - 1)),
        entry={names[0]: rate},
    )


def shop(retries: int = 2) -> AppSpec:
    """8-service shop DAG. Importance weights live in SHOP_C.

    Capacities are set so every service runs at roughly 45-55% utilisation at s = 1.5 (s_peak) and under 65% at s = 2.0 (entry rate 48 req/s), which makes
    capacity drops of 0.9 / 0.7 / 0.5 span benign, borderline and collapsing outcomes."""
    sv = lambda servers, t: ServiceSpec(servers=servers, service_time=t)  # noqa: E731
    services = {
        "frontend": sv(8, 0.040),
        "catalog": sv(4, 0.022),
        "cart": sv(3, 0.033),
        "checkout": sv(2, 0.050),
        "payment": sv(2, 0.055),
        "shipping": sv(2, 0.050),
        "email": sv(2, 0.100),
        "inventory": sv(3, 0.025),
    }
    e = lambda c, u, a=1.0, t=0.6: EdgeSpec(c, u, a=a, retries=retries, timeout=t)  # noqa: E731
    edges = (
        e("frontend", "catalog"),
        e("frontend", "cart", 0.5),
        e("frontend", "checkout", 0.2, t=1.5),  # checkout makes 4 sequential calls: timeout must exceed its latency
        e("checkout", "payment"),
        e("checkout", "shipping"),
        e("checkout", "email", 0.5),
        e("checkout", "inventory"),
        e("catalog", "inventory", 0.5),
    )
    return AppSpec(services=services, edges=edges, entry={"frontend": 48.0}, client_timeout=3.0)


SHOP_C = {"frontend": 3, "catalog": 2, "cart": 2, "checkout": 5, "payment": 5, "shipping": 3, "email": 1, "inventory": 3}
