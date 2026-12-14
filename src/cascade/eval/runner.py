"""Grid runner: scenarios x s_peak x replicates x methods -> one result file per run (spec sections 7 and 9).

Per replicate the harness derives five independent seeds from (base_seed, replicate) with data.window_seeds. The
methods get only control / fault / early; held-out and reference seeds stay here. Truth is shared per
(scenario, scale) by default ("shared" mode, a fixed truth seed) or drawn per replicate ("per_replicate").
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .. import calibrate, model
from ..contract import Budget, MethodRegistry, MethodSeeds, PosteriorRow, ResultRow, RunSpec, Thresholds
from ..data import window_seeds
from ..estimators import credible_interval
from ..scenarios import Scenario, build_scenarios, split_scenarios
from ..sim import measure_slo
from .baselines import B1Gate, make_b1, make_b4
from .io import posterior_path, run_path, write_posteriors, write_run
from .truth import TruthBuilder, TruthConfig, scales_union
from .windows import WindowCache, app_key


@dataclass(frozen=True)
class GridConfig:
    s_peaks: tuple[float, ...] = (1.5,)  # D1; add 2.0 for the sensitivity run
    scales: tuple[float, ...] = (1.0, 1.5, 2.0)  # D1 set S, used for the H1 posteriors
    truth_scales: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0)
    replicates: int = 30
    base_seed: int = 20260101
    truth_seed: int = 7_000_003
    split_seed: int = 0
    slo_seed: int = 4_242
    n_slo: int = 10
    n_heldout: int = 100
    n_ref: int = 1000
    h1_n: tuple[int, ...] = (10, 20, 30, 40)
    h1_level: float = 0.90
    budget: Budget = field(default_factory=Budget)
    thresholds: Thresholds = field(default_factory=Thresholds)
    b1_gate: B1Gate = field(default_factory=B1Gate)
    sim_kw: dict = field(default_factory=dict)  # e.g. {"window": 10.0, "warmup": 2.0, "drain": 3.0} for tests
    only_split: str | None = None  # "tuning" | "test" | None for both

    def config_hash(self) -> str:
        d = asdict(self)
        d.pop("replicates")  # so a grid can be extended with more replicates without invalidating old files
        d.pop("only_split")
        d["p_collapse"], d["phi_scales"] = model.P_COLLAPSE, calibrate.PHI_SCALES  # never resume across these
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_plugin(spec: str, sim_kw: dict | None = None) -> MethodRegistry:
    """'package.module:function' -> function(sim_kw=...) -> MethodRegistry (sim_kw passed only if accepted).

    Without this a plugin simulates 60 s windows while the harness truth uses `--window`, so quick runs mix
    window lengths."""
    import inspect

    mod, _, fn = spec.partition(":")
    build = getattr(importlib.import_module(mod), fn or "build")
    reg = build(sim_kw=sim_kw) if "sim_kw" in inspect.signature(build).parameters else build()
    if not isinstance(reg, MethodRegistry):
        raise TypeError(f"{spec} must return cascade.contract.MethodRegistry, got {type(reg).__name__}")
    return reg


def replicate_root(base_seed: int, rep: int) -> int:
    return int(np.random.SeedSequence([base_seed, rep]).generate_state(1)[0])


def run_grid(
    cfg: GridConfig,
    out: Path,
    registry: MethodRegistry,
    scenarios: Sequence[Scenario] | None = None,
    log: Callable[[str], None] = print,
    force: bool = False,
) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = list(scenarios) if scenarios is not None else build_scenarios()
    tuning, test = split_scenarios(scenarios, cfg.split_seed)
    split_of = {n: "tuning" for n in tuning} | {n: "test" for n in test}
    h = cfg.config_hash()
    reserved = {"B1", "B4"} & set(registry.methods)
    if reserved:
        raise ValueError(f"{sorted(reserved)} are built by the harness; remove them from the plug-in")
    adaptive = tuple(registry.adaptive)
    (out / "config.json").write_text(json.dumps({
        "config_hash": h, "config": asdict(cfg), "adaptive": list(adaptive), "tuning": tuning, "test": test,
        "methods": ["B1"] + (["B4"] if registry.calculator else []) + sorted(registry.methods),
    }, indent=1, default=str))  # fmt: skip

    workers = 1
    cache = WindowCache(cfg.sim_kw, workers)
    tcfg = TruthConfig(scales_union(cfg.truth_scales, cfg.scales, cfg.s_peaks), cfg.n_heldout, cfg.n_ref, h1_scales=cfg.scales)
    tb = TruthBuilder(tcfg, cfg.sim_kw, workers)
    methods = {"B1": make_b1(cfg.b1_gate, cache)}
    if registry.calculator is not None:
        methods["B4"] = make_b4(registry.calculator)
    methods.update(registry.methods)
    truth_ws = window_seeds(cfg.truth_seed)
    slo_cache: dict[str, dict] = {}
    done = skipped = 0
    t0 = time.time()
    for sc in scenarios:
        split = split_of[sc.name]
        if cfg.only_split and split != cfg.only_split:
            continue
        key = app_key(sc.base)
        if key not in slo_cache:
            slo_cache[key] = measure_slo(sc.base, seed=cfg.slo_seed, n=cfg.n_slo, workers=workers, **cfg.sim_kw)
        slo = slo_cache[key]
        updated = sc.updated()
        names = list(updated.services)
        j = names.index(sc.service)
        for rep in range(cfg.replicates):
            root = replicate_root(cfg.base_seed, rep)
            ws = window_seeds(root)
            seeds = MethodSeeds(ws.control, ws.fault, ws.early)
            held = truth_ws.heldout  # D11: shared across replicates
            # H1 posteriors, once per (scenario, replicate)
            pp = posterior_path(out, sc.name, rep)
            if force or not pp.exists() or _hash_of(pp) != h:
                nmax = max(cfg.h1_n)
                rows = []
                for s in cfg.scales:
                    fm = cache.fail_matrix(updated, slo, s, nmax, ws.early)
                    qref = tb.q_ref(sc, slo, s, truth_ws.reference)
                    for n in cfg.h1_n:
                        k = int(fm[:n, j].sum())
                        lo, hi = credible_interval(k, n, cfg.h1_level)
                        rows.append(PosteriorRow(
                            f"{sc.name}__rep{rep:03d}", root, rep, sc.name, split, sc.out_of_model, float(s), n, k,
                            (1 + k) / (2 + n), lo, hi, cfg.h1_level, qref))  # fmt: skip
                write_posteriors(out, h, rows)
            for s_peak in cfg.s_peaks:
                rp = run_path(out, sc.name, s_peak, rep)
                if not force and rp.exists() and _hash_of(rp) == h:
                    skipped += 1
                    continue
                truth = tb.build(sc, slo, s_peak, held, truth_ws.reference)
                run = RunSpec(sc, s_peak, tuple(cfg.scales), slo, seeds, cfg.thresholds, cfg.budget, workers)
                run_id = f"{sc.name}__s{s_peak:g}__rep{rep:03d}"
                rows = [
                    ResultRow(run_id, root, rep, sc.name, split, sc.out_of_model, s_peak, name, fn(run), truth)
                    for name, fn in methods.items()
                ]  # fmt: skip
                for r in rows:
                    if r.report.scenario != sc.name or not math.isclose(r.report.s_peak, s_peak):
                        raise ValueError(f"method {r.method} returned a report for {r.report.scenario}@{r.report.s_peak}")
                write_run(out, h, rows)
                done += 1
        log(f"[{time.time() - t0:6.0f}s] {sc.name} ({split}) done; simulated {cache.simulated} cached windows")
    return {"written": done, "skipped": skipped, "config_hash": h, "seconds": time.time() - t0}


def _hash_of(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("config_hash")
    except (OSError, json.JSONDecodeError):
        return None
