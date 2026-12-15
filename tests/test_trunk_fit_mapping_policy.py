import copy
import json
import pytest

from tools.select_trunk_sc53_fit100 import (
    MAPPING_POLICY, read_mapping_policy, selection_reference,
)


def policy():
    return dict(protocol=MAPPING_POLICY, scope="SC53_RICH100_ONLY",
        repaired=[dict(UID="fixed", new_build_uid="new", alias=dict(
            root="/data/PT", index=2, sample_build_uid="new"), geometry=dict(
            sample_uid="fixed", status="MEASURED", alignment_valid=True, PT_gauge_R5_BB_A=.2))],
        excluded=[dict(UID="uncertain", status="REVIEW_REQUIRED")])


def load(tmp_path, data):
    path = tmp_path/"policy.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return read_mapping_policy(path, {"fixed", "uncertain"})


def test_repaired_uses_new_build_and_geometry_not_stale_survey(tmp_path):
    repaired, excluded = load(tmp_path, policy())
    original = dict(sample_uid="fixed", aliases=[dict(root="/data/PT", index=2, sample_build_uid="old")])
    before = copy.deepcopy(original)
    alias, geometry = selection_reference(original, dict(alignment_valid=False), repaired, excluded)
    assert alias["sample_build_uid"] == "new"
    assert geometry["alignment_valid"] and geometry["PT_gauge_R5_BB_A"] == .2
    assert original == before


def test_uncertain_excluded_even_when_old_geometry_appears_usable(tmp_path):
    repaired, excluded = load(tmp_path, policy())
    assert selection_reference(dict(sample_uid="uncertain"), dict(alignment_valid=True), repaired, excluded) is None


def test_other_sample_unchanged(tmp_path):
    repaired, excluded = load(tmp_path, policy())
    alias = dict(root="/data/other", index=1)
    geometry = dict(alignment_valid=True)
    a, g = selection_reference(dict(sample_uid="other", aliases=[alias]), geometry, repaired, excluded)
    assert a is alias and g is geometry


@pytest.mark.parametrize("change", ["scope", "missing", "duplicate", "overlap", "stale_build", "failed_refresh"])
def test_bad_policy_rejected(tmp_path, change):
    data = policy()
    if change == "scope": data["scope"] = "ALL_TRAINING"
    if change == "missing": data["excluded"] = []
    if change == "duplicate": data["excluded"] *= 2
    if change == "overlap": data["excluded"].append(dict(UID="fixed"))
    if change == "stale_build": data["repaired"][0]["alias"]["sample_build_uid"] = "old"
    if change == "failed_refresh": data["repaired"][0]["geometry"]["status"] = "FAILED"
    with pytest.raises(ValueError): load(tmp_path, data)


def test_repaired_alias_must_exist_in_original_survey(tmp_path):
    repaired, excluded = load(tmp_path, policy())
    with pytest.raises(ValueError, match="ALIAS_NOT_IN_SURVEY"):
        selection_reference(dict(sample_uid="fixed", aliases=[dict(root="/other", index=2)]), {}, repaired, excluded)
