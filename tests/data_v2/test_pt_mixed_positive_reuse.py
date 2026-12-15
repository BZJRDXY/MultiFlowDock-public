from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import verify_pt_v2_mixed_positive_reuse as reuse


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _root_manifest(rows: list[dict], path: Path) -> dict:
    c = reuse.CanonicalConformerProtocol()
    t = reuse.resolve_torsion_v2_protocol()
    return {
        "root_protocol_bundle": {
            "pt": reuse.PT_V2_CONTRACT, "canonical_conformer": c.payload(),
            "torsion": {"schema_version": reuse.TORSION_V2_SCHEMA_VERSION,
                        "protocol": t.payload(), "protocol_signature": t.signature()},
            "reachability": reuse.ReachabilityProtocol(optimizer_seed=int(c.random_seed)).payload(),
            "ligand_static_chemistry": reuse.LIGAND_STATIC_CHEMISTRY_PROTOCOL,
            "ligand_torsion_target": reuse.LIGAND_TORSION_TARGET_PROTOCOL,
            "protein_geometry_input": reuse.PROTEIN_GEOMETRY_INPUT_PROTOCOL,
            "protein_endpoint_target": reuse.PROTEIN_ENDPOINT_TARGET_PROTOCOL,
            "target_alignment_gauge": reuse.TARGET_ALIGNMENT_PROTOCOL,
        },
        "profile": "generator_training", "n_failed": 0, "n_published": len(rows),
        "samples": rows, "aidocking_root_build_uid": "aid-root",
        "fixed_sample_manifest_sha256": reuse.sha256_file(path),
    }


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    source, run = tmp_path / "source", tmp_path / "new"
    contract = {"contract": "mixed-v2", "positive_count": 64,
                "negative_fail_closed_count": 64, "seed_unsupported_count": 4,
                "aidocking_roots": ["apo", "apo2"], "v7_evidence": "v7",
                "frozen_trunk": "trunk", "esm_model": "esm", "publication_scope": "audit"}
    for folder in (source, run):
        _write(folder / "run_contract.json", contract)
        (folder / "source_hashes.txt").write_text("hash checkpoint\nhash esm\n", encoding="utf-8")
        (folder / "selection").mkdir()
    _write(source / "source_code_hashes.json", {"files": [], "source_tree_sha256": "old"})
    for index in (0, 1):
        rows = [{"raw_sample_id": f"sample{index}-{i}", "sample_uid": f"uid{index}-{i}",
                 "root_build_uid": "aid-root"} for i in range(32)]
        for folder in (source, run):
            selection = folder / "selection" / f"positive64_root{index}.jsonl"
            selection.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        _write(source / f"positive_root{index}/pt_v2/root_manifest.json", _root_manifest(rows, selection))
    return source, run


def test_reuse_calls_actual_loader_entry_for_both_roots(tmp_path, monkeypatch):
    source, run = _setup(tmp_path)
    calls = []
    def verify(root, profile):
        calls.append((root, profile))
        return {"n_training_samples_verified": 32, "n_input_only_samples_verified": 32,
                "input_only_target_open_count": 0}
    monkeypatch.setattr(reuse, "_verify_pt_root", verify)
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    report = reuse.verify_positive_reuse(source, run)
    assert len(calls) == 2 and all(p is reuse.BuildProfile.GENERATOR_TRAINING for _, p in calls)
    assert report["original_code_snapshot"]["source_tree_sha256"] == "old"
    assert all(p.read_bytes() == contents for p, contents in before.items())


@pytest.mark.parametrize("mutation,reason", [
    ("geometry", "PROTOCOL_MISMATCH:protein_geometry_input"),
    ("seed", "PROTOCOL_MISMATCH:canonical_conformer"),
    ("selection", "MANIFEST_CHANGED"),
    ("hash", "TRUNK_OR_ESM_HASH_MISMATCH"),
    ("identity", "SELECTION_OR_PROFILE_MISMATCH"),
])
def test_reuse_rejects_stale_or_unbound_artifacts(tmp_path, monkeypatch, mutation, reason):
    source, run = _setup(tmp_path)
    path = source / "positive_root0/pt_v2/root_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if mutation == "geometry":
        manifest["root_protocol_bundle"]["protein_geometry_input"] = "old-v3"
    elif mutation == "seed":
        manifest["root_protocol_bundle"]["canonical_conformer"] = {}
    elif mutation == "selection":
        (run / "selection/positive64_root0.jsonl").write_text("{}\n", encoding="utf-8")
    elif mutation == "hash":
        (run / "source_hashes.txt").write_text("wrong", encoding="utf-8")
    else:
        manifest["samples"][0]["sample_uid"] = "different"
    _write(path, manifest)
    with pytest.raises(ValueError, match=reason):
        reuse.verify_positive_reuse(source, run)


def test_reuse_propagates_loader_corruption(tmp_path, monkeypatch):
    source, run = _setup(tmp_path)
    def fail(*args):
        raise ValueError("ARTIFACT_CORRUPT")
    monkeypatch.setattr(reuse, "_verify_pt_root", fail)
    with pytest.raises(ValueError, match="ARTIFACT_CORRUPT"):
        reuse.verify_positive_reuse(source, run)
