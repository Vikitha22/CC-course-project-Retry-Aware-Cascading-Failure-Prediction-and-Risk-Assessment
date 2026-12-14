import pytest

from cascade.scenarios import SELECTED, build_scenarios, candidate_pool, split_scenarios


def test_at_least_20_in_model_and_6_out_of_model_with_unique_names():
    sc = build_scenarios()
    names = [s.name for s in sc]
    assert len(set(names)) == len(names)
    assert sum(not s.out_of_model for s in sc) >= 20 and sum(s.out_of_model for s in sc) >= 6
    assert set(SELECTED) <= {s.name for s in candidate_pool()}


def test_out_of_model_scenarios_differ_from_the_models_view():
    for s in build_scenarios():
        if s.out_of_model:
            assert s.updated() != s.model_view()
        else:
            assert s.updated() == s.model_view()


def test_change_is_applied_only_to_the_updated_service():
    s = next(x for x in build_scenarios() if x.name == "payment-cap0.5")
    before, after = s.base, s.updated()
    for v in before.services:
        assert (before.services[v] == after.services[v]) == (v != "payment")
    assert after.services["payment"].mu == pytest.approx(before.services["payment"].mu / 2)


def test_split_is_seeded_disjoint_complete_and_stratified():
    sc = build_scenarios()
    a, b = split_scenarios(sc, 2026), split_scenarios(sc, 2026)
    assert a == b and split_scenarios(sc, 1) != a
    tune, test = a
    assert not set(tune) & set(test) and set(tune) | set(test) == {s.name for s in sc}
    assert abs(len(tune) / len(sc) - 0.4) < 0.05
    oom = {s.name for s in sc if s.out_of_model}
    assert 0 < len(oom & set(tune)) < len(oom)
