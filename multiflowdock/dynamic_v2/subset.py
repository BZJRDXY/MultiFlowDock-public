"""Small, explicit root-bound subsets for bounded population experiments."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path


def root_rows(roots):
    bindings, rows = [], []
    for rid, root in enumerate(roots):
        root = Path(root).resolve()
        manifest = json.loads((root / "root_manifest.json").read_text(encoding="utf-8"))
        bindings.append({"path": str(root), "root_build_uid": manifest["root_build_uid"]})
        for row in manifest["samples"]:
            raw = row["raw_sample_id"]
            match = re.match(r"^([0-9][A-Za-z0-9]{3})(?:$|[^A-Za-z0-9])", raw)
            rows.append({"index": len(rows), "root": rid, "sample_uid": row["sample_uid"],
                         "raw_sample_id": raw,
                         "pdb_group": match.group(1).lower() if match else None})
    return bindings, rows


def choose_split(rows, train_per_root, val_per_root, excluded, seed):
    if min(train_per_root, val_per_root) < 1:
        raise ValueError("SUBSET_COUNTS_MUST_BE_POSITIVE")
    excluded = set(excluded)
    if any(i < 0 or i >= len(rows) for i in excluded):
        raise ValueError("SUBSET_EXCLUSION_OUT_OF_RANGE")
    # Unknown source identity is not silently treated as a unique protein.
    if any(not row["pdb_group"] for row in rows):
        raise ValueError("SUBSET_UNKNOWN_PDB_ID:inspect raw_sample_id before splitting")
    used = {rows[i]["pdb_group"] for i in excluded}
    rng = random.Random(seed)
    train, val = [], []
    # Validation first; one representative per PDB across both datasets and splits.
    for destination, count in ((val, val_per_root), (train, train_per_root)):
        for rid in sorted({row["root"] for row in rows}):
            pool = [row for row in rows if row["root"] == rid]
            rng.shuffle(pool)
            chosen = []
            for row in pool:
                if row["pdb_group"] not in used:
                    chosen.append(row)
                    used.add(row["pdb_group"])
                    if len(chosen) == count:
                        break
            if len(chosen) != count:
                raise ValueError(f"SUBSET_NOT_ENOUGH_UNIQUE_PDB:root={rid}:need={count}")
            destination.extend(chosen)
    return train, val


def load_subset(path, roots, partition):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    bindings, rows = root_rows(roots)
    if payload["roots"] != bindings:
        raise ValueError("SUBSET_ROOT_ORDER_OR_RELEASE_MISMATCH")
    all_train = payload.get("all_train", False)
    if all_train and payload["excluded_indices"]:
        raise ValueError("ALL_TRAIN_SELECTION_HAS_PRIOR_EXCLUSIONS")
    overfit = payload.get("overfit", False) or all_train
    if overfit and (partition != "train" or payload["validation"]):
        raise ValueError("OVERFIT_SUBSET_HAS_NO_VALIDATION")
    for name in ("train", "validation"):
        selected = payload[name]
        if overfit and name == "validation":
            continue
        indices = [row["index"] for row in selected]
        if not indices or len(indices) != len(set(indices)):
            raise ValueError("SUBSET_EMPTY_OR_DUPLICATE")
        for row in selected:
            i = row["index"]
            if not 0 <= i < len(rows) or row != rows[i] or (not overfit and not row["pdb_group"]):
                raise ValueError("SUBSET_ROW_MISMATCH")
    train_groups = {row["pdb_group"] for row in payload["train"]}
    val_groups = {row["pdb_group"] for row in payload["validation"]}
    if train_groups & val_groups:
        raise ValueError("SUBSET_TRAIN_VALIDATION_OVERLAP")
    excluded = payload["excluded_indices"]
    if any(i < 0 or i >= len(rows) for i in excluded):
        raise ValueError("SUBSET_EXCLUSION_OUT_OF_RANGE")
    prior_groups = {rows[i]["pdb_group"] for i in excluded}
    if (train_groups | val_groups) & prior_groups:
        raise ValueError("SUBSET_PRIOR_EXPOSURE_OVERLAP")
    return [row["index"] for row in payload[partition]]
