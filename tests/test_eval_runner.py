"""End-to-end on a tiny 3-service chain with short windows: simulator -> harness -> files -> metrics -> figures."""
import json

import pytest

from cascade.apps import chain
from cascade.contract import Budget
from cascade.eval.figures import make_all, metrics_table
from cascade.eval.hypotheses import HypothesisConfig, evaluate_hypotheses
from cascade.eval.io import read_results
from cascade.eval.runner import GridConfig, run_grid
from cascade.eval.stubs import plumbing_registry
from cascade.scenarios import Change, Scenario

SIM = {"window": 8.0, "warmup": 2.0, "drain": 3.0}
C = {"s0": 3, "s1": 2, "s2": 1}


def _cfg(**kw):
    base = dict(
        s_peaks=(1.5,), scales=(1.0, 1.5), truth_scales=(1.0, 1.5), replicates=2, n_heldout=6, n_ref=8, n_slo=4,
        h1_n=(3, 6, 9), budget=Budget(4, 3, 3, 3, 2), sim_kw=SIM,
    )  # fmt: skip
    return GridConfig(**{**base, **kw})


def _scenarios():
    app = chain(3)
    return [Scenario("cap0.5", app, "s2", Change(capacity_factor=0.5), C), Scenario("cap0.9", app, "s2", Change(capacity_factor=0.9), C)]


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    out = tmp_path_factory.mktemp("grid")
    summary = run_grid(_cfg(), out, plumbing_registry(SIM), _scenarios(), log=lambda s: None)
    return out, summary


def test_files_rows_and_budget(grid):
    out, summary = grid
    assert summary["written"] == 4  # 2 scenarios x 1 s_peak x 2 replicates
    dec, post = read_results(out)
    assert set(dec["method"]) == {"B1", "B4", "full"} and len(dec) == 12
    assert set(dec["split"]) == {"tuning", "test"}
    assert (dec.loc[dec["method"] == "B4", "windows_used"] == 9).all() and (dec.loc[dec["method"] == "B1", "windows_used"] == 9).all()
    assert dec.loc[dec["method"] == "full", "windows_used"].between(3, 9).all()
    # shared truth: identical across replicates, methods and ranges are sane
    g = dec.groupby("scenario")[["A", "s_true", "q_ref"]].nunique()
    assert (g == 1).all().all()
    assert dec["A"].between(0, 1).all() and dec["label"].isin(["Continue", "Pause", "Stop"]).all()
    assert len(post) == 2 * 2 * 2 * 3 and post["ci_lo"].le(post["post_mean"]).all()  # scen x rep x scale x n


def test_resume_skips_and_hash_mismatch_is_visible(grid, tmp_path):
    out, _ = grid
    again = run_grid(_cfg(), out, plumbing_registry(SIM), _scenarios(), log=lambda s: None)
    assert again["written"] == 0 and again["skipped"] == 4
    cfg_hash = json.loads((out / "config.json").read_text())["config_hash"]
    assert _cfg(n_heldout=7).config_hash() != cfg_hash
    with pytest.raises(ValueError, match="config hash"):
        read_results(out, "nope")


def test_held_out_and_reference_seeds_never_reach_methods(grid):
    from cascade.contract import MethodSeeds

    assert set(MethodSeeds.__dataclass_fields__) == {"control", "fault", "early"}


def test_metrics_verdicts_and_figures_run(grid, tmp_path):
    out, _ = grid
    dec, post = read_results(out)
    tab = metrics_table(dec[dec["split"] == "test"], B=100, seed=0, strata=False)
    assert {"accuracy", "f1", "windows_used"} <= set(tab["metric"])
    vs = evaluate_hypotheses(dec, post, HypothesisConfig(B=100))
    assert [v.id for v in vs] == ["H1", "H2", "H3", "H4"]
    assert next(v for v in vs if v.id == "H2").status == "NOT EVALUABLE"  # no B2 in this registry
    files = make_all(dec.assign(split="test"), post.assign(split="test"), tmp_path, B=100)
    assert len(files) >= 8 and all(f.stat().st_size > 0 for f in files)


def test_reserved_method_names_rejected(tmp_path):
    from cascade.contract import MethodRegistry

    reg = MethodRegistry(None, {"B1": lambda r: None}, ())  # type: ignore[arg-type, return-value]
    with pytest.raises(ValueError, match="built by the harness"):
        run_grid(_cfg(), tmp_path, reg, _scenarios(), log=lambda s: None)
