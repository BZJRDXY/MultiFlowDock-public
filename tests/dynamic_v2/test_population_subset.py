import json

import pytest

from multiflowdock.dynamic_v2.subset import choose_split, load_subset, root_rows


def make_roots(tmp_path):
    roots = []
    for rid in range(2):
        root = tmp_path / str(rid)
        root.mkdir()
        samples = [{"raw_sample_id": f"{i:04d}__chain", "sample_uid": f"{rid}-{i}"}
                   for i in range(1000 + rid * 10, 1020 + rid * 10)]
        (root / "root_manifest.json").write_text(json.dumps(
            {"root_build_uid": str(rid), "samples": samples}), encoding="utf-8")
        roots.append(root)
    return roots


def test_selection_binding_and_exposure(tmp_path):
    roots = make_roots(tmp_path)
    bindings, rows = root_rows(roots)
    train, val = choose_split(rows, 3, 2, [0], 17)
    assert (train, val) == choose_split(rows, 3, 2, [0], 17)
    assert len(train) == 6 and len(val) == 4
    assert len({x["pdb_group"] for x in train + val}) == 10
    assert rows[0]["pdb_group"] not in {x["pdb_group"] for x in train + val}
    payload = {"roots": bindings, "train": train, "validation": val, "excluded_indices": [0]}
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_subset(path, roots, "train") == [x["index"] for x in train]
    with pytest.raises(ValueError, match="ROOT_ORDER"):
        load_subset(path, roots[::-1], "train")
    payload["validation"][0] = train[0]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="OVERLAP"):
        load_subset(path, roots, "train")


def test_insufficient_and_unknown():
    rows = [{"index": 0, "root": 0, "pdb_group": "1abc"}]
    with pytest.raises(ValueError, match="NOT_ENOUGH"):
        choose_split(rows, 1, 1, [], 1)
    rows[0]["pdb_group"] = None
    with pytest.raises(ValueError, match="UNKNOWN"):
        choose_split(rows, 1, 1, [], 1)
