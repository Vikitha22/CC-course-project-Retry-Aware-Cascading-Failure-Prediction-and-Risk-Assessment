"""Virtual cluster for the live monitor: a persistent SimPy simulation of the Online Boutique call graph.

Why: the real kind cluster on a laptop cannot take many sessions or even small faults. This source feeds the same
monitor, page, CSV log and controls from a simulation that runs at any load the simulator can keep up with, so
retries, cascades and recovery can be shown live. It is a simulation, not a cluster: never present its numbers as
measurements of a real system.

Unlike the generated `--demo` numbers, the state persists between windows (queues, retries in flight), so a
retry storm can keep going after the fault is cleared, which is the behaviour the project is about.

Mapping from page controls:
  rate    = sessions * rps_per_session / (1 + pause)      requests/s entering the frontend (open arrivals)
  checkout share  = 0.18 * checkout_pct / 100             calls frontend -> checkoutservice per frontend request
  fault   = abort or delay on a share of calls to the target service
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cascade.sim import ABORT_LATENCY, AppSpec, EdgeSpec, ServiceSpec, _Sim  # noqa: E402

CHECKOUT_BASE = 0.18  # checkout calls per frontend request when every session checks out
SERVICE_TIME = {  # mean local work per request, seconds
    "frontend": 0.015, "checkoutservice": 0.040, "paymentservice": 0.060, "shippingservice": 0.025,
    "currencyservice": 0.005, "cartservice": 0.010, "productcatalogservice": 0.012, "emailservice": 0.030,
    "recommendationservice": 0.020, "adservice": 0.008,
}
CALLS = {  # calls per request of the caller (all <= 1: the simulator draws one Bernoulli per edge)
    ("frontend", "adservice"): 0.6, ("frontend", "cartservice"): 0.8, ("frontend", "checkoutservice"): CHECKOUT_BASE,
    ("frontend", "currencyservice"): 1.0, ("frontend", "productcatalogservice"): 1.0,
    ("frontend", "recommendationservice"): 0.5, ("frontend", "shippingservice"): 0.3,
    ("checkoutservice", "cartservice"): 1.0, ("checkoutservice", "currencyservice"): 1.0,
    ("checkoutservice", "emailservice"): 1.0, ("checkoutservice", "paymentservice"): 1.0,
    ("checkoutservice", "productcatalogservice"): 1.0, ("checkoutservice", "shippingservice"): 1.0,
    ("recommendationservice", "productcatalogservice"): 1.0,
}


def attempts_per_frontend_request() -> dict[str, float]:
    k = {n: 0.0 for n in SERVICE_TIME}
    k["frontend"] = 1.0
    for _ in range(len(SERVICE_TIME)):  # DAG: repeated relaxation reaches the fixed point
        new = {n: 0.0 for n in SERVICE_TIME}
        new["frontend"] = 1.0
        for (c, u), a in CALLS.items():
            new[u] += k[c] * a
        k = new
    return k


class _Live(_Sim):
    """A persistent simulation with live-changeable arrival rate and faults."""

    def __init__(self, app: AppSpec, seed: int):
        super().__init__(app, 1.0, seed, frozenset())  # entry rate is 0, so the parent starts no arrivals
        self.rate = 0.0
        self.abort: dict[str, float] = {}
        self.delay: dict[str, tuple[float, float]] = {}
        self.vlog: dict[str, list[tuple[float, float, bool]]] = {n: [] for n in app.services}
        self.env.process(self._live_arrivals())

    def _live_arrivals(self):
        while True:
            r = self.rate
            if r <= 0:
                yield self.env.timeout(0.5)
                continue
            yield self.env.timeout(self.rng.exponential(1.0 / r))
            self.env.process(self._external("frontend"))

    def _attempt(self, name: str):
        t0 = self.env.now
        pa = self.abort.get(name, 0.0)
        if pa > 0 and self.rng.random() < pa:
            yield self.env.timeout(ABORT_LATENCY)
            ok = False
        else:
            d = self.delay.get(name)
            if d and self.rng.random() < d[0]:
                yield self.env.timeout(d[1])
            ok = yield from super()._attempt(name)
        self.vlog[name].append((self.env.now, self.env.now - t0, bool(ok)))
        return bool(ok)


class Virtual:
    """Drop-in measurement source for monitor.py: `measure(w)` returns {service: (requests, error %, p95 ms)}."""

    label = "virtual"

    def __init__(self, controls: dict, design_rps: float = 300.0, rps_per_session: float = 25.0, retries: int = 0,
                 edge_timeout: float = 1.0, seed: int = 7, warmup: float = 20.0):
        self.controls, self.rps_per_session = controls, rps_per_session
        k = attempts_per_frontend_request()
        services = {}
        for n, t in SERVICE_TIME.items():  # size every service for ~50% utilisation at design_rps
            servers = max(2, math.ceil(design_rps * k[n] * t / 0.5))
            services[n] = ServiceSpec(servers=servers, service_time=t, queue_limit=2 * servers, err_prob=0.002)
        edges = tuple(EdgeSpec(c, u, a=a, retries=retries, timeout=edge_timeout) for (c, u), a in CALLS.items())
        app = AppSpec(services=services, edges=edges, entry={"frontend": 0.0}, client_timeout=2.0)
        self.names = list(services)
        self.sim = _Live(app, seed)
        self._apply()
        self.sim.env.run(until=warmup)  # let queues settle; discard what it recorded
        for n in self.names:
            self.sim.vlog[n] = []

    def _apply(self) -> None:
        c, sim = self.controls, self.sim
        sim.rate = c["workers"] * self.rps_per_session / (1.0 + c["pause"])
        lst = sim.edges_from["frontend"]
        for j, e in enumerate(lst):
            if e.callee == "checkoutservice":
                lst[j] = replace(e, a=CHECKOUT_BASE * c["checkout_pct"] / 100.0)
        sim.abort, sim.delay = {}, {}
        f = c.get("fault")
        if f:
            share = f["percent"] / 100.0
            if f["kind"] == "abort":
                sim.abort[f["target"]] = share
            else:
                sim.delay[f["target"]] = (share, (f.get("delay_ms") or 0) / 1000.0)

    def measure(self, w: float) -> dict[str, tuple[float, float, float | None]]:
        self._apply()
        env = self.sim.env
        env.run(until=env.now + w)
        out = {}
        for n in self.names:
            recs, self.sim.vlog[n] = self.sim.vlog[n], []
            if recs:
                err = 100.0 * sum(1 for r in recs if not r[2]) / len(recs)
                out[n] = (float(len(recs)), err, 1000.0 * float(np.percentile([r[1] for r in recs], 95)))
            else:
                out[n] = (0.0, 0.0, None)
        return out
