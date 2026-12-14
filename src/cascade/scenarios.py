"""Change scenarios (SPEC v1 section 7). Each scenario is a change to one service of a base application.

`model_base` is what the *model* is told about the application; it differs from reality (`base`) in the
out-of-model scenarios (retry limits, shared pool, correlated failures, an unmodelled cycle).
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace

from .apps import SHOP_C, shop
from .sim import AppSpec, CorrelatedFault, EdgeSpec


@dataclass(frozen=True)
class Change:
    capacity_factor: float = 1.0
    extra_latency: float = 0.0
    err_prob: float | None = None


@dataclass(frozen=True)
class Scenario:
    name: str
    base: AppSpec  # reality before the change
    service: str  # the updated service i
    change: Change
    c: Mapping[str, float]
    model_base: AppSpec | None = None  # what the model is told (None = same as reality)
    tags: tuple[str, ...] = ()

    @property
    def out_of_model(self) -> bool:
        return self.model_base is not None

    def _apply(self, app: AppSpec) -> AppSpec:
        ch = self.change
        return app.changed(self.service, ch.capacity_factor, ch.extra_latency, ch.err_prob)

    def updated(self) -> AppSpec:
        """Reality after the change."""
        return self._apply(self.base)

    def model_view(self) -> AppSpec:
        """The application as the model sees it after the change."""
        return self._apply(self.model_base if self.model_base is not None else self.base)


def split_scenarios(scenarios: list[Scenario], seed: int, tuning_frac: float = 0.4) -> tuple[list[str], list[str]]:
    """Seeded 40/60 tuning/test split of scenario names.

    Stratified on in-model vs out-of-model only (known before any run), independent of every result and label.
    """
    tuning: list[str] = []
    test: list[str] = []
    for flag in (False, True):
        names = [s.name for s in scenarios if s.out_of_model is flag]
        keyed = sorted(names, key=lambda n: hashlib.sha256(f"{seed}:{n}".encode()).hexdigest())
        k = round(tuning_frac * len(keyed))
        tuning += keyed[:k]
        test += keyed[k:]
    return sorted(tuning), sorted(test)


def candidate_pool() -> list[Scenario]:
    """Every candidate change, labelled or not. `build_scenarios()` selects the evaluation set from this pool."""
    base = shop()
    c = SHOP_C
    out: list[Scenario] = []

    def add(name, svc, change, **kw):
        out.append(Scenario(name, kw.pop("base", base), svc, change, c, **kw))

    # in-model: capacity drops, latency increases, injected error rates, on different services
    for svc in ("payment", "shipping", "inventory", "catalog", "checkout", "cart", "email"):
        for f in (0.9, 0.7, 0.5):
            add(f"{svc}-cap{f}", svc, Change(capacity_factor=f))
    for svc, lat in (("payment", 0.02), ("payment", 0.06), ("inventory", 0.03), ("checkout", 0.05), ("catalog", 0.04)):
        add(f"{svc}-lat{lat}", svc, Change(extra_latency=lat))
    for svc, e in (("payment", 0.02), ("payment", 0.12), ("checkout", 0.08), ("inventory", 0.10), ("email", 0.3)):
        add(f"{svc}-err{e}", svc, Change(err_prob=e))
    # extra candidates aimed at the Pause and Stop bands
    for svc, lat in (
        ("payment", 0.04), ("payment", 0.05), ("shipping", 0.04), ("shipping", 0.08), ("checkout", 0.12),
        ("checkout", 0.25), ("frontend", 0.05), ("inventory", 0.015), ("catalog", 0.08), ("email", 0.1),
    ):
        add(f"{svc}-lat{lat}", svc, Change(extra_latency=lat))
    for svc, e in (("shipping", 0.15), ("frontend", 0.1), ("catalog", 0.15)):
        add(f"{svc}-err{e}", svc, Change(err_prob=e))
    add("frontend-cap0.5", "frontend", Change(capacity_factor=0.5))

    # out-of-model (>= 6): the model's view differs from reality
    ch = Change(capacity_factor=0.7)
    for r in (0, 4):
        real = base.with_retries(r)
        add(f"oom-retries{r}", "payment", ch, base=real, model_base=base, tags=("out_of_model", "retry_mismatch"))
    pooled = replace(
        base,
        services={
            **base.services,
            "payment": replace(base.services["payment"], pool="p"),
            "shipping": replace(base.services["shipping"], pool="p"),
        },
        pools={"p": 3},
    )
    add("oom-pool", "payment", ch, base=pooled, model_base=base, tags=("out_of_model", "shared_pool"))
    for nm, grp in (("cat-inv", ("catalog", "inventory")), ("pay-ship-mail", ("payment", "shipping", "email"))):
        corr = replace(base, correlated=CorrelatedFault(grp, mean_gap=15.0, duration=3.0, slow_factor=5.0))
        add(f"oom-corr-{nm}", "payment", ch, base=corr, model_base=base, tags=("out_of_model", "correlated"))
    cyc = replace(
        base, edges=base.edges + (EdgeSpec("inventory", "catalog", a=0.2, retries=base.edges[0].retries, timeout=0.6),)
    )
    add("oom-cycle", "payment", ch, base=cyc, model_base=base, tags=("out_of_model", "cycle"))
    return out


# In-model scenarios chosen from the pool so the D7 labels are roughly balanced (9 Continue / 8 Pause / 7 Stop at
# s_peak = 1.5, from a 16-window screening run: experiments/scenario_table.py). The 6 out-of-model scenarios
# (names starting "oom-") are always included. Labels are re-derived per replicate from the 100 held-out windows.
SELECTED = (
    # Continue
    "payment-cap0.9", "payment-cap0.7", "shipping-cap0.7", "inventory-cap0.7", "catalog-cap0.5",
    "checkout-cap0.5", "cart-cap0.5", "payment-lat0.04", "inventory-err0.1",
    # Pause
    "inventory-cap0.5", "catalog-lat0.04", "catalog-lat0.08", "payment-err0.12", "checkout-err0.08",
    "payment-lat0.05", "checkout-lat0.12", "checkout-lat0.25",
    # Stop
    "payment-cap0.5", "shipping-cap0.5", "email-cap0.5", "payment-lat0.06", "inventory-lat0.03",
    "shipping-lat0.08", "email-lat0.1",
)


def build_scenarios() -> list[Scenario]:
    pool = {s.name: s for s in candidate_pool()}
    missing = [n for n in SELECTED if n not in pool]
    if missing:
        raise KeyError(f"unknown scenarios: {missing}")
    return [pool[n] for n in SELECTED] + [s for n, s in pool.items() if n.startswith("oom-")]
