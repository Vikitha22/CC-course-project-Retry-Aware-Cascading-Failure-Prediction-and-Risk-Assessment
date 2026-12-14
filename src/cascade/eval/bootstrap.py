"""Paired bootstrap over scenarios (spec section 5: bootstrap 95% CIs, 10,000 resamples).

Scenarios are the resampling unit because replicates inside a scenario share one truth and one change, so they
are not independent evidence about a *new* scenario. Resampling rows instead would give CIs that are too narrow.
The same resampled scenario indices are used for every method and metric, which makes differences paired.

Percentile intervals. A resample where a ratio has a zero denominator is NaN and dropped; n_valid reports how many
resamples were usable so a thin CI is visible rather than silent.
"""
from __future__ import annotations

import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .metrics import Metric


@dataclass(frozen=True)
class Estimate:
    point: float
    lo: float
    hi: float
    n_valid: int
    n_boot: int
    n_scenarios: int

    def excludes(self, value: float = 0.0) -> bool:
        return (self.lo > value) or (self.hi < value)

    def __str__(self) -> str:
        return f"{self.point:.4g} [{self.lo:.4g}, {self.hi:.4g}]"


def _spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlation of (B, S) arrays; average ranks for ties; nan if a row is constant."""
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(axis=1) / den, np.nan)


class Evaluator:
    """Point estimates and paired-bootstrap CIs for metrics over a decision (or posterior) DataFrame.

    `df` must have columns `method` and `scenario`; filter split, s_peak and so on *before* passing it in.
    """

    def __init__(self, df: pd.DataFrame, metrics: dict[str, Metric], B: int = 10_000, seed: int = 0, level: float = 0.95):
        self.df = df
        self.metrics = metrics
        self.B = B
        self.seed = seed
        self.level = level
        self._idx: dict[tuple[str, ...], np.ndarray] = {}
        self._sums: dict[tuple[str, str, tuple[str, ...]], np.ndarray] = {}
        self._rows: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    # ---- internals --------------------------------------------------------------------------------------------
    def methods(self) -> list[str]:
        return sorted(self.df["method"].unique())

    def scenarios_of(self, method: str) -> set[str]:
        return set(self.df.loc[self.df["method"] == method, "scenario"])

    def common_scenarios(self, methods: Sequence[str]) -> tuple[str, ...]:
        sets = [self.scenarios_of(m) for m in methods]
        return tuple(sorted(set.intersection(*sets))) if sets else ()

    def _row_values(self, method: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
        key = (method, metric)
        if key not in self._rows:
            sub = self.df[self.df["method"] == method]
            self._rows[key] = (sub["scenario"].to_numpy(), self.metrics[metric].row_fn(sub))
        return self._rows[key]

    def _scenario_sums(self, method: str, metric: str, scenarios: tuple[str, ...]) -> np.ndarray:
        key = (method, metric, scenarios)
        if key not in self._sums:
            scen, vals = self._row_values(method, metric)
            out = np.zeros((len(scenarios), vals.shape[1]))
            pos = {s: j for j, s in enumerate(scenarios)}
            for s, v in zip(scen, vals):
                j = pos.get(s)
                if j is not None:
                    out[j] += v
            self._sums[key] = out
        return self._sums[key]

    def _indices(self, scenarios: tuple[str, ...]) -> np.ndarray:
        if scenarios not in self._idx:
            rng = np.random.default_rng([self.seed, zlib.crc32("|".join(scenarios).encode())])
            self._idx[scenarios] = rng.integers(0, len(scenarios), size=(self.B, len(scenarios)))
        return self._idx[scenarios]

    def _values(self, method: str, metric: str, scenarios: tuple[str, ...]) -> tuple[float, np.ndarray]:
        """(point estimate on the full sample, bootstrap distribution)."""
        m = self.metrics[metric]
        S = self._scenario_sums(method, metric, scenarios)
        idx = self._indices(scenarios)
        if m.kind == "ratio":
            point = float(m.combine_ratio(S.sum(axis=0)))
            boot = m.combine_ratio(S[idx].sum(axis=1))
            return point, boot
        if m.kind == "spearman":
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(S[:, [2]] > 0, S[:, :2] / S[:, [2]], np.nan)
            ok = ~np.isnan(mean).any(axis=1)
            if ok.sum() < 3:
                return float("nan"), np.full(self.B, np.nan)
            # keep scenarios with data; bootstrap the same index draws restricted to them
            keep = np.nonzero(ok)[0]
            point = float(_spearman_rows(mean[keep, 0][None, :], mean[keep, 1][None, :])[0])
            remap = np.full(len(scenarios), -1)
            remap[keep] = np.arange(len(keep))
            draws = remap[idx]
            boot = np.full(self.B, np.nan)
            for b in range(self.B):  # resample sizes differ per draw once scenarios are dropped
                d = draws[b][draws[b] >= 0]
                if len(d) >= 3:
                    boot[b] = _spearman_rows(mean[keep, 0][d][None, :], mean[keep, 1][d][None, :])[0]
            return point, boot
        raise ValueError(m.kind)

    def _ci(self, point: float, boot: np.ndarray, n_scen: int) -> Estimate:
        ok = boot[~np.isnan(boot)]
        a = (1.0 - self.level) / 2.0
        if len(ok) == 0:
            return Estimate(point, float("nan"), float("nan"), 0, self.B, n_scen)
        lo, hi = np.percentile(ok, [100 * a, 100 * (1 - a)])
        return Estimate(point, float(lo), float(hi), int(len(ok)), self.B, n_scen)

    # ---- public API -------------------------------------------------------------------------------------------
    def estimate(self, method: str, metric: str, scenarios: Iterable[str] | None = None) -> Estimate:
        sc = tuple(sorted(scenarios)) if scenarios is not None else self.common_scenarios([method])
        point, boot = self._values(method, metric, sc)
        return self._ci(point, boot, len(sc))

    def compare(
        self, a: str, b: str, metric: str, kind: str = "diff", scenarios: Iterable[str] | None = None
    ) -> Estimate:
        """Paired comparison on the scenarios both methods have.

        kind="diff": metric(a) - metric(b).  kind="rel_reduction": (metric(b) - metric(a)) / metric(b), the
        fraction by which `a` improves on `b` for a lower-is-better metric.
        """
        sc = tuple(sorted(scenarios)) if scenarios is not None else self.common_scenarios([a, b])
        pa, ba = self._values(a, metric, sc)
        pb, bb = self._values(b, metric, sc)
        if kind == "diff":
            return self._ci(pa - pb, ba - bb, len(sc))
        if kind == "rel_reduction":
            with np.errstate(invalid="ignore", divide="ignore"):
                point = (pb - pa) / pb if pb != 0 else float("nan")
                boot = np.where(bb != 0, (bb - ba) / bb, np.nan)
            return self._ci(point, boot, len(sc))
        raise ValueError(kind)
