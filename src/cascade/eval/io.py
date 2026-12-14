"""Result files. One JSON file per run (scenario, s_peak, replicate) holding every method's RiskReport and the truth,
and one per (scenario, replicate) holding the eq. (1) posteriors for H1. Files are written atomically so an
interrupted grid can resume: a run is skipped if its file exists with the same config hash.

Schema version 1. Non-finite floats are stored as the strings "nan", "inf", "-inf" (see contract.enc_float).
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ..contract import (
    PosteriorRow,
    ResultRow,
    dec_float,
    enc_float,
    report_from_dict,
    report_to_dict,
    truth_from_dict,
    truth_to_dict,
)

SCHEMA = 1
_POST_FLOATS = ("scale", "post_mean", "ci_lo", "ci_hi", "level", "q_ref")


def _name(scenario: str, s_peak: float, replicate: int) -> str:
    return f"run__{scenario}__s{s_peak:g}__rep{replicate:03d}.json"


def run_path(out: Path, scenario: str, s_peak: float, replicate: int) -> Path:
    return Path(out) / _name(scenario, s_peak, replicate)


def posterior_path(out: Path, scenario: str, replicate: int) -> Path:
    return Path(out) / f"post__{scenario}__rep{replicate:03d}.json"


def _atomic_write(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)


def file_config_hash(path: Path) -> str | None:
    try:
        return json.loads(Path(path).read_text()).get("config_hash")
    except (OSError, json.JSONDecodeError):
        return None


def write_run(out: Path, config_hash: str, rows: list[ResultRow]) -> Path:
    if not rows:
        raise ValueError("no rows")
    head = rows[0]
    for r in rows:
        if (r.run_id, r.scenario, r.s_peak, r.replicate) != (head.run_id, head.scenario, head.s_peak, head.replicate):
            raise ValueError("all rows of one file must share the same run")
    if len({r.method for r in rows}) != len(rows):
        raise ValueError("duplicate method in one run")
    payload = {
        "schema": SCHEMA, "kind": "run", "config_hash": config_hash,
        "run": {
            "run_id": head.run_id, "root_seed": head.root_seed, "replicate": head.replicate,
            "scenario": head.scenario, "split": head.split, "out_of_model": head.out_of_model,
            "s_peak": head.s_peak, "truth_mode": head.truth_mode,
        },
        "truth": truth_to_dict(head.truth),
        "reports": {r.method: report_to_dict(r.report) for r in rows},
    }  # fmt: skip
    path = run_path(out, head.scenario, head.s_peak, head.replicate)
    _atomic_write(path, payload)
    return path


def write_posteriors(out: Path, config_hash: str, rows: list[PosteriorRow]) -> Path:
    if not rows:
        raise ValueError("no rows")
    h = rows[0]
    payload = {
        "schema": SCHEMA, "kind": "posterior", "config_hash": config_hash,
        "rows": [{k: enc_float(v) if isinstance(v, float) else v for k, v in asdict(r).items()} for r in rows],
    }  # fmt: skip
    path = posterior_path(out, h.scenario, h.replicate)
    _atomic_write(path, payload)
    return path


def _flat_row(run: Mapping, truth, method: str, report) -> dict:
    i = report.updated
    return {
        "run_id": run["run_id"], "root_seed": run["root_seed"], "replicate": run["replicate"],
        "scenario": run["scenario"], "split": run["split"], "out_of_model": run["out_of_model"],
        "s_peak": run["s_peak"], "truth_mode": run["truth_mode"], "method": method, "updated": i,
        "decision": report.decision, "R": report.R, "m": report.m, "s_star": report.s_star,
        "collapsed": report.collapsed, "windows_used": report.windows_used,
        "P": report.P, "q": report.q, "w": report.w, "P_i": report.P.get(i, math.nan),
        "A": truth.A, "label": truth.label, "collapse": truth.collapse, "freq": truth.freq,
        "freq_i": truth.freq.get(i, math.nan), "n_heldout": truth.n_heldout, "s_true": truth.s_true,
        "s_true_censored": truth.s_true_censored, "q_ref": truth.q_ref, "borderline": truth.borderline,
    }  # fmt: skip


def read_results(out: Path, config_hash: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load every result file under `out` -> (decision rows, posterior rows) as DataFrames.

    If config_hash is given, files with a different hash are an error (mixing grids silently would corrupt CIs).
    """
    dec: list[dict] = []
    post: list[dict] = []
    for p in sorted(Path(out).glob("*.json")):
        if p.name == "config.json":
            continue
        d = json.loads(p.read_text())
        if d.get("schema") != SCHEMA:
            raise ValueError(f"{p.name}: unsupported schema {d.get('schema')}")
        if config_hash is not None and d.get("config_hash") != config_hash:
            raise ValueError(f"{p.name}: config hash {d.get('config_hash')} != {config_hash}")
        if d["kind"] == "run":
            truth = truth_from_dict(d["truth"])
            for method, rd in d["reports"].items():
                dec.append(_flat_row(d["run"], truth, method, report_from_dict(rd)))
        elif d["kind"] == "posterior":
            for r in d["rows"]:
                post.append({k: (dec_float(v) if k in _POST_FLOATS else v) for k, v in r.items()})
    ddf = pd.DataFrame(dec)
    pdf = pd.DataFrame(post)
    return ddf, pdf


def row_keys(rows: Iterable[ResultRow]) -> set[tuple[str, str]]:
    return {(r.run_id, r.method) for r in rows}
