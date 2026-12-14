"""Ground truth for a scenario: held-out outcome, observed headroom s_true, simulator-only reference q_i.

Truth is built from windows the methods never see: the held-out and reference seeds are not in MethodSeeds.

PROPOSED definition of observed headroom (spec section 7 says "error of s* vs observed" without defining it).
It mirrors D4 on the observed side: s_true is the largest scale such that the observed importance-weighted failed
fraction stays below the Continue threshold (D7: A < 0.20) and no collapse occurs at any smaller scale.
  * measured on a truth grid of scales; A is linearly interpolated between neighbouring scales,
  * if a scale collapses (D7) and its A is below the threshold, the crossing is placed at that scale,
  * if the first grid scale is already over the threshold, s_true = 0.0 (as D4 returns 0.0),
  * if no grid scale is over the threshold, s_true = the largest grid scale and the value is flagged censored.
Metrics treat a censored s_true as a lower bound (see metrics.py).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..contract import Truth
from ..data import D7_CONTINUE, bootstrap_borderline, heldout_outcome, reference_rate
from ..scenarios import Scenario
from .windows import app_key


def observed_headroom(
    A_by_scale: Mapping[float, float],
    collapse_by_scale: Mapping[float, bool],
    threshold: float = D7_CONTINUE,
) -> tuple[float, bool]:
    """Return (s_true, censored). See the module docstring for the definition."""
    scales = sorted(A_by_scale)
    if not scales:
        return math.nan, False
    prev_s: float | None = None
    prev_A = 0.0
    for s in scales:
        A = A_by_scale[s]
        if collapse_by_scale.get(s, False) or A >= threshold:
            if prev_s is None:
                return 0.0, False
            if not collapse_by_scale.get(s, False) and A > prev_A:
                return prev_s + (threshold - prev_A) / (A - prev_A) * (s - prev_s), False
            return s, False
        prev_s, prev_A = s, A
    return scales[-1], True


@dataclass(frozen=True)
class TruthConfig:
    scales: tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0)  # truth grid; must contain every s_peak
    n_heldout: int = 100  # spec D8
    n_ref: int = 1000  # spec section 7
    a_threshold: float = D7_CONTINUE
    h1_scales: tuple[float, ...] | None = None  # N_ref is run only in these cells (None = any)


class TruthBuilder:
    """Builds and memoises Truth. In 'shared' mode the held-out seed is fixed, so truth is a property of
    (scenario, scale); in 'per_replicate' mode the caller passes the replicate's held-out seed."""

    def __init__(self, cfg: TruthConfig, sim_kw: Mapping | None = None, workers: int = 1):
        self.cfg = cfg
        self.kw = dict(sim_kw or {})
        self.workers = workers
        self._outcomes: dict[tuple, object] = {}
        self._refs: dict[tuple, float] = {}

    def _outcome(self, sc: Scenario, slo: Mapping[str, float], scale: float, seed: int):
        key = (sc.name, app_key(sc.updated()), round(scale, 6), seed, self.cfg.n_heldout)
        if key not in self._outcomes:
            self._outcomes[key] = heldout_outcome(
                sc.updated(), slo, sc.c, scale, self.cfg.n_heldout, seed, workers=self.workers, **self.kw
            )
        return self._outcomes[key]

    def q_ref(self, sc: Scenario, slo: Mapping[str, float], scale: float, seed_ref: int) -> float:
        key = (sc.name, app_key(sc.updated()), round(scale, 6), seed_ref, self.cfg.n_ref)
        if key not in self._refs:
            self._refs[key] = reference_rate(
                sc.updated(), slo, sc.service, scale, self.cfg.n_ref, seed_ref, workers=self.workers, **self.kw
            )
        return self._refs[key]

    def build(
        self, sc: Scenario, slo: Mapping[str, float], s_peak: float, seed_heldout: int, seed_ref: int
    ) -> Truth:
        if not any(math.isclose(s_peak, s) for s in self.cfg.scales):
            raise ValueError(f"s_peak={s_peak} must be on the truth grid {self.cfg.scales}")
        A_by, col_by = {}, {}
        for s in self.cfg.scales:
            o = self._outcome(sc, slo, s, seed_heldout)
            A_by[s], col_by[s] = o.A, o.collapse
        peak = next(s for s in self.cfg.scales if math.isclose(s, s_peak))
        o = self._outcome(sc, slo, peak, seed_heldout)
        s_true, cens = observed_headroom(A_by, col_by, self.cfg.a_threshold)
        return Truth(
            A=o.A, label=o.label, collapse=o.collapse, freq=dict(o.freq), n_heldout=self.cfg.n_heldout,
            A_by_scale=A_by, collapse_by_scale=col_by, s_true=s_true, s_true_censored=cens,
            q_ref=(
                self.q_ref(sc, slo, peak, seed_ref)
                if self.cfg.h1_scales is None or any(math.isclose(peak, s) for s in self.cfg.h1_scales)
                else math.nan
            ),
            borderline=bootstrap_borderline(o.r_obs),
        )  # fmt: skip


def scales_union(*groups: Sequence[float]) -> tuple[float, ...]:
    return tuple(sorted({round(float(s), 6) for g in groups for s in g}))
