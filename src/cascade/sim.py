"""SimPy ground-truth simulator (SPEC v1 sections 1, 7, 8).

Each *window* is an independent short simulation (own seed, warm-up discarded), so windows are independent by
construction. Attempts that time out at the caller keep consuming capacity at the callee (retry-storm mechanism).
Out-of-model features: shared resource pools, correlated slowdowns, retry limits that differ from the model,
cycles the model does not know about.

Per attempt we record (start, latency, ok, local_fail):
  ok          the attempt succeeded end to end (local work fine and every downstream call it made succeeded)
  local_fail  the attempt failed because of the service's *own* condition: rejected (queue full), injected error,
              forced fault, or local sojourn longer than the caller's timeout. This is what phi_v(lam/mu) models.
"""
from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
import simpy

ABORT_LATENCY = 0.001  # forced-failure (fault injection) response time, seconds
WINDOW_S = 60.0  # D8: window length in simulated seconds


@dataclass(frozen=True)
class ServiceSpec:
    servers: int = 4
    service_time: float = 0.02  # mean local processing time (exponential), seconds
    queue_limit: int = 50  # waiting requests allowed before rejection
    err_prob: float = 0.0  # local error probability per request
    extra_latency: float = 0.0  # fixed added latency per request (holds the server); a "change" can set this
    pool: str | None = None  # shared resource pool name (out-of-model)

    @property
    def mu(self) -> float:
        """Capacity in requests/second, from the mean holding time."""
        return self.servers / (self.service_time + self.extra_latency)


@dataclass(frozen=True)
class EdgeSpec:
    caller: str
    callee: str
    a: float = 1.0
    retries: int = 0
    timeout: float = 1.0


@dataclass(frozen=True)
class CorrelatedFault:
    """Out-of-model: at random times all listed services slow down together."""

    services: tuple[str, ...]
    mean_gap: float = 20.0
    duration: float = 3.0
    slow_factor: float = 4.0


@dataclass(frozen=True)
class AppSpec:
    services: Mapping[str, ServiceSpec]
    edges: tuple[EdgeSpec, ...]
    entry: Mapping[str, float]  # entry service -> external rate (req/s) at scale 1
    client_timeout: float = 2.0
    pools: Mapping[str, int] = field(default_factory=dict)
    correlated: CorrelatedFault | None = None

    def changed(
        self, name: str, capacity_factor: float = 1.0, extra_latency: float = 0.0, err_prob: float | None = None
    ) -> AppSpec:
        """Apply a change to one service (a 'release')."""
        sv = self.services[name]
        new = replace(
            sv,
            service_time=sv.service_time / capacity_factor,
            extra_latency=sv.extra_latency + extra_latency,
            err_prob=sv.err_prob if err_prob is None else err_prob,
        )
        return replace(self, services={**self.services, name: new})

    def with_retries(self, retries: int) -> AppSpec:
        return replace(self, edges=tuple(replace(e, retries=retries) for e in self.edges))

    def edge_list(self) -> list[tuple[str, str]]:
        """(caller, callee) pairs."""
        return [(e.caller, e.callee) for e in self.edges]


def _timeout_in(app: AppSpec) -> dict[str, float]:
    tin: dict[str, list[float]] = {n: [] for n in app.services}
    for n in app.entry:
        tin[n].append(app.client_timeout)
    for e in app.edges:
        tin[e.callee].append(e.timeout)
    return {n: (min(v) if v else math.inf) for n, v in tin.items()}


class _Sim:
    def __init__(self, app: AppSpec, scale: float, seed: int, forced: frozenset[str]):
        self.app = app
        self.env = simpy.Environment()
        self.rng = np.random.default_rng(seed)
        self.forced = forced
        self.res = {n: simpy.Resource(self.env, capacity=s.servers) for n, s in app.services.items()}
        self.pool_res = {n: simpy.Resource(self.env, capacity=c) for n, c in app.pools.items()}
        self.out: dict[str, list[tuple[float, float, bool, bool]]] = {n: [] for n in app.services}
        self.edges_from: dict[str, list[EdgeSpec]] = {n: [] for n in app.services}
        for e in app.edges:
            self.edges_from[e.caller].append(e)
        self.timeout_in = _timeout_in(app)
        self.slow = {n: 1.0 for n in app.services}
        for n, rate in app.entry.items():
            self.env.process(self._arrivals(n, rate * scale))
        if app.correlated is not None:
            self.env.process(self._correlated(app.correlated))

    def _arrivals(self, name: str, rate: float):
        if rate <= 0:
            return
        while True:
            yield self.env.timeout(self.rng.exponential(1.0 / rate))
            self.env.process(self._external(name))

    def _external(self, name: str):
        p = self.env.process(self._attempt(name))
        yield p | self.env.timeout(self.app.client_timeout)

    def _correlated(self, cf: CorrelatedFault):
        while True:
            yield self.env.timeout(self.rng.exponential(cf.mean_gap))
            for n in cf.services:
                self.slow[n] = cf.slow_factor
            yield self.env.timeout(cf.duration)
            for n in cf.services:
                self.slow[n] = 1.0

    def _call(self, e: EdgeSpec):
        for _ in range(e.retries + 1):
            p = self.env.process(self._attempt(e.callee))
            fired = yield p | self.env.timeout(e.timeout)
            if p in fired and p.value:
                return True
        return False

    def _attempt(self, name: str):
        env, spec = self.env, self.app.services[name]
        t0 = env.now
        if name in self.forced:
            yield env.timeout(ABORT_LATENCY)
            self.out[name].append((t0, env.now - t0, False, True))
            return False
        res = self.res[name]
        if res.count >= res.capacity and len(res.queue) >= spec.queue_limit:
            self.out[name].append((t0, 0.0, False, True))
            return False
        with res.request() as req:
            yield req
            work = self.rng.exponential(spec.service_time) * self.slow[name] + spec.extra_latency
            if spec.pool is None:
                yield env.timeout(work)
            else:
                with self.pool_res[spec.pool].request() as preq:
                    yield preq
                    yield env.timeout(work)
        errored = spec.err_prob > 0 and self.rng.random() < spec.err_prob
        local_fail = errored or (env.now - t0) > self.timeout_in[name]
        ok = not errored
        for e in self.edges_from[name]:
            if self.rng.random() < e.a:
                good = yield from self._call(e)
                if not good:
                    ok = False
                    break
        self.out[name].append((t0, env.now - t0, ok, local_fail))
        return ok


@dataclass
class WindowResult:
    window: float
    count: dict[str, int]  # attempts that started inside the window (includes retries)
    error_rate: dict[str, float]
    p95: dict[str, float]
    local_fail_rate: dict[str, float]

    def rate(self, v: str) -> float:
        """Observed arrival rate lam_v (attempts per second, retries included)."""
        return self.count[v] / self.window

    def failed(self, slo: Mapping[str, float], err_thresh: float = 0.05, min_requests: int = 5) -> dict[str, bool]:
        """Window fails for v if error rate > 5% or p95 > SLO_v (spec section 1). Too few requests: not failed."""
        return {
            v: n >= min_requests and (self.error_rate[v] > err_thresh or self.p95[v] > slo[v])
            for v, n in self.count.items()
        }


def run_window(
    app: AppSpec,
    scale: float,
    seed: int,
    forced: Iterable[str] = (),
    window: float = WINDOW_S,
    warmup: float = 5.0,
    drain: float = 10.0,
) -> WindowResult:
    """One independent window: warm-up, `window` seconds of recording, then drain so late attempts complete."""
    sim = _Sim(app, scale, seed, frozenset(forced))
    sim.env.run(until=warmup + window + drain)
    count, err, p95, loc = {}, {}, {}, {}
    for n, recs in sim.out.items():
        r = [x for x in recs if warmup <= x[0] < warmup + window]
        count[n] = len(r)
        if r:
            lat = np.array([x[1] for x in r])
            err[n] = 1.0 - float(np.mean([x[2] for x in r]))
            loc[n] = float(np.mean([x[3] for x in r]))
            p95[n] = float(np.percentile(lat, 95))
        else:
            err[n], loc[n], p95[n] = 0.0, 0.0, 0.0
    return WindowResult(window, count, err, p95, loc)


def window_seeds_for(seed: int, scale: float, forced: Iterable[str], n: int) -> list[int]:
    """Per-window seeds. Mixes the scale and the forced set into the entropy so streams never collide across
    scales or fault targets, and the first n of any longer run equal an n-window run."""
    tag = [zlib.crc32(f.encode()) for f in sorted(forced)]
    ss = np.random.SeedSequence([int(seed), int(round(scale * 1000))] + tag)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(n)]


def _one(args):
    app, scale, seed, forced, kw = args
    return run_window(app, scale, seed, forced, **kw)


def run_windows(
    app: AppSpec, scale: float, n: int, seed: int, forced: Iterable[str] = (), workers: int = 1, **kw
) -> list[WindowResult]:
    forced = tuple(forced)
    jobs = [(app, scale, s, forced, kw) for s in window_seeds_for(seed, scale, forced, n)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_one, jobs, chunksize=max(1, n // (4 * workers))))
    return [_one(j) for j in jobs]


def measure_slo(app: AppSpec, seed: int = 0, n: int = 20, **kw) -> dict[str, float]:
    """D9: SLO_v = 2 * median p95 over n fault-free windows at scale 1."""
    ws = run_windows(app, 1.0, n, seed, **kw)
    return {v: 2.0 * float(np.median([w.p95[v] for w in ws])) for v in app.services}
