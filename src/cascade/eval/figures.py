"""Tables and figures from result files (spec sections 5-7). Headless (Agg). Each figure skips methods that are missing."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..contract import DECISIONS  # noqa: E402
from .bootstrap import Evaluator  # noqa: E402
from .metrics import make_metrics, make_posterior_metrics  # noqa: E402

ORDER = ["B1", "B2", "B3", "B4", "full"]


def _order(ms) -> list[str]:
    ms = list(ms)
    return [m for m in ORDER if m in ms] + sorted(m for m in ms if m not in ORDER)


def _save(fig, out: Path, name: str) -> list[Path]:
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def metrics_table(dec: pd.DataFrame, B: int, seed: int, strata: bool = True) -> pd.DataFrame:
    """method x metric with bootstrap CIs, overall and (optionally) in-model / out-of-model."""
    rows = []
    parts = [("all", dec)]
    if strata:
        parts += [("in-model", dec[~dec["out_of_model"]]), ("out-of-model", dec[dec["out_of_model"]])]
    for label, d in parts:
        if d.empty:
            continue
        ev = Evaluator(d, make_metrics(), B, seed)
        for m in _order(ev.methods()):
            for name in ev.metrics:
                e = ev.estimate(m, name)
                rows.append({"stratum": label, "method": m, "metric": name, "point": e.point, "lo": e.lo, "hi": e.hi, "n_scenarios": e.n_scenarios})
    return pd.DataFrame(rows)


def fig_h1(post: pd.DataFrame, out: Path, B: int, seed: int, split: str = "test"):
    d = post[post["split"] == split]
    if d.empty:
        return []
    ns = sorted(d["n"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, name, ttl in ((0, "coverage", "Coverage of the interval for q_i"), (1, "mae_q_ref", "MAE of P_i vs reference")):
        est = [Evaluator(d[d["n"] == n].assign(method="eq1"), make_posterior_metrics(), B, seed).estimate("eq1", name) for n in ns]
        y = np.array([e.point for e in est])
        ax[k].errorbar(ns, y, yerr=[y - [e.lo for e in est], [e.hi for e in est] - y], marker="o", capsize=3)
        ax[k].set(title=ttl, xlabel="early windows n", xticks=ns)
    lvl = float(d["level"].iloc[0])
    ax[0].axhspan(0.85, 0.95, alpha=0.15, label="85-95% band")
    ax[0].axhline(lvl, ls="--", lw=1, label=f"nominal {lvl:.0%}")
    ax[0].legend(fontsize=8)
    ax[1].axhline(0.05, ls="--", lw=1)
    return _save(fig, out, "fig_h1_calibration")


def fig_decisions(dec: pd.DataFrame, out: Path, B: int, seed: int):
    ev = Evaluator(dec, make_metrics(), B, seed)
    ms = _order(ev.methods())
    names = ["accuracy", "unsafe_approval", "unnecessary_stop"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, name in zip(ax, names):
        est = [ev.estimate(m, name) for m in ms]
        y = np.array([e.point for e in est])
        a.bar(ms, y, yerr=[y - [e.lo for e in est], [e.hi for e in est] - y], capsize=3)
        a.set(title=name.replace("_", " "), ylim=(0, 1))
        a.tick_params(axis="x", rotation=30)
    return _save(fig, out, "fig_decisions")


def fig_windows(dec: pd.DataFrame, out: Path, B: int, seed: int):
    ev = Evaluator(dec, make_metrics(), B, seed)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for m in _order(ev.methods()):
        w, a = ev.estimate(m, "windows_used"), ev.estimate(m, "accuracy")
        ax.errorbar(w.point, a.point, xerr=[[w.point - w.lo], [w.hi - w.point]], yerr=[[a.point - a.lo], [a.hi - a.point]], marker="o", capsize=3, label=m)
    ax.set(xlabel="mean early windows used", ylabel="decision accuracy", title="Windows vs accuracy (H4)")
    ax.legend(fontsize=8)
    return _save(fig, out, "fig_windows_vs_accuracy")


def _scatter(dec: pd.DataFrame, out: Path, xcol: str, ycol: str, name: str, title: str, diag: bool):
    ms = [m for m in _order(dec["method"].unique()) if dec.loc[dec["method"] == m, xcol].notna().any()]
    if not ms:
        return []
    fig, axs = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3.2), squeeze=False)
    for a, m in zip(axs[0], ms):
        g = dec[dec["method"] == m].groupby("scenario")[[xcol, ycol]].mean().dropna()
        a.scatter(g[xcol], g[ycol], s=14)
        if diag:
            lim = [0, max(1e-9, float(np.nanmax(g.to_numpy())))]
            a.plot(lim, lim, "k--", lw=0.8)
        a.set(title=m, xlabel=xcol, ylabel=ycol)
    fig.suptitle(title, y=1.02, fontsize=10)
    return _save(fig, out, name)


def fig_confusion(dec: pd.DataFrame, out: Path):
    ms = _order(dec["method"].unique())
    fig, axs = plt.subplots(1, len(ms), figsize=(2.8 * len(ms), 2.9), squeeze=False)
    for a, m in zip(axs[0], ms):
        d = dec[dec["method"] == m]
        mat = np.array([[((d["label"] == lab) & (d["decision"] == pred)).sum() for pred in DECISIONS] for lab in DECISIONS], float)
        mat = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
        a.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        a.set(title=m, xticks=range(3), yticks=range(3), xticklabels=[x[:4] for x in DECISIONS], yticklabels=[x[:4] for x in DECISIONS], xlabel="decision", ylabel="label")
        for r in range(3):
            for c in range(3):
                a.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", fontsize=8)
    return _save(fig, out, "fig_confusion")


def make_all(dec: pd.DataFrame, post: pd.DataFrame, out: Path, B: int = 10_000, seed: int = 0, split: str = "test", s_peak: float = 1.5):
    out.mkdir(parents=True, exist_ok=True)
    d = dec[(dec["split"] == split) & np.isclose(dec["s_peak"], s_peak)]
    files = []
    if len(post):
        files += fig_h1(post, out, B, seed, split)
    if not d.empty:
        files += fig_decisions(d, out, B, seed) + fig_windows(d, out, B, seed) + fig_confusion(d, out)
        files += _scatter(d, out, "R", "A", "fig_R_vs_A", "Predicted R vs observed A (scenario means)", True)
        files += _scatter(d, out, "s_star", "s_true", "fig_sstar_vs_strue", "Predicted headroom s* vs observed s_true", True)
    return files
