from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from multiflowdock.data_v2.aidocking import (
    AuthorityRecord,
    _artifact_to_raw_mapping_uid,
    _expected_authority_evidence_uid,
    load_authority_manifest,
)
from multiflowdock.data_v2.authority_bundle import (
    AUTHORITY_MATERIALIZATION_CONTRACT,
    materialize_authority_bundle,
)
from multiflowdock.data_v2_candidate.identity import sha256_file


def _write(path: Path, value: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return path


def _stale_authority_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    raw_root = tmp_path / "raw"
    sample = raw_root / "1abc"
    raw_ligand = _write(sample / "1abc_ligand.sdf", b"raw-ligand")
    apo = _write(sample / "1abc_apo.pdb", b"apo")
    holo = _write(sample / "1abc_protein_nowat.pdb", b"holo")

    relocation = tmp_path / "preserved" / "full2936"
    compiled = relocation / "compiled_authority"
    identity = _write(
        compiled / "artifacts" / "1abc" / "ligand_identity.sdf",
        b"identity",
    )
    target = _write(
        compiled / "artifacts" / "1abc" / "ligand_holo_target.sdf",
        b"target",
    )
    entry = _write(compiled / "entry_mmcif" / "1abc.cif.gz", b"entry")
    ccd = _write(compiled / "ccd" / "LIG.cif", b"ccd")

    stale_prefix = Path("/deleted/outputs/run/compiled_authority")
    stale_paths = {
        "identity_sdf": str(
            stale_prefix / "artifacts" / "1abc" / "ligand_identity.sdf"
        ),
        "raw_ligand_sdf": str(raw_ligand),
        "apo_pdb": str(apo),
        "holo_pdb": str(holo),
        "ligand_target_sdf": str(
            stale_prefix / "artifacts" / "1abc" / "ligand_holo_target.sdf"
        ),
        "entry_mmcif": str(stale_prefix / "entry_mmcif" / "1abc.cif.gz"),
        "ccd_cif": str(stale_prefix / "ccd" / "LIG.cif"),
    }
    resolved_paths = {
        **stale_paths,
        "identity_sdf": str(identity),
        "ligand_target_sdf": str(target),
        "entry_mmcif": str(entry),
        "ccd_cif": str(ccd),
    }
    mapping = [0, 1]
    record = AuthorityRecord(
        raw_sample_id="1abc",
        component_identity="CCD:LIG",
        authority="PDB_ENTRY_MMCIF_PLUS_OFFICIAL_CCD",
        authority_decision_status="PASS",
        authority_evidence_uid="",
        entry_id="1abc",
        entity_id="1",
        asym_id="A",
        comp_id="LIG",
        raw_to_ccd_mapping_uid="7" * 64,
        artifact_to_raw_atom_json=json.dumps(mapping),
        artifact_to_raw_mapping_uid=_artifact_to_raw_mapping_uid("1abc", mapping),
        **stale_paths,
    )
    row = {
        key: getattr(record, key)
        for key in AuthorityRecord.__dataclass_fields__
        if key != "authority_manifest_sha256"
    }
    row["authority_evidence_uid"] = _expected_authority_evidence_uid(
        record,
        resolved_paths=resolved_paths,
    )

    source = tmp_path / "merged_authority"
    source.mkdir()
    manifest = source / "authority_manifest.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary = source / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "contract_version": "fixture-merge-v1",
                "status": "PASS_WITH_EXCLUSIONS",
                "original_selected_n": 2,
                "final_pass_n": 1,
                "final_fail_n": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evidence = source / "evidence_hashes.json"
    evidence.write_text(
        json.dumps(
            {
                manifest.name: sha256_file(manifest),
                summary.name: sha256_file(summary),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest, relocation, raw_root, identity


def test_materialize_authority_bundle_repairs_stale_paths(tmp_path: Path) -> None:
    manifest, relocation, raw_root, original_identity = _stale_authority_fixture(
        tmp_path
    )
    output = tmp_path / "materialized"
    result = materialize_authority_bundle(
        authority_manifest=manifest,
        expected_authority_sha256=sha256_file(manifest),
        output_root=output,
        relocation_roots=(relocation,),
        raw_root=raw_root,
    )
    assert result["status"] == "PASS"
    assert result["contract_version"] == AUTHORITY_MATERIALIZATION_CONTRACT
    assert result["n"] == 1
    loaded = load_authority_manifest(output / "authority_manifest.jsonl")
    assert set(loaded) == {"1abc"}
    assert Path(loaded["1abc"].identity_sdf).is_relative_to(output)
    assert original_identity.is_file()
    trust = json.loads(
        (output / "authority_merge_manifest.json").read_text(encoding="utf-8")
    )
    assert trust["final_pass_n"] == 1
    assert trust["final_fail_n"] == 1
    assert trust["coverage_ok"] is True


def test_materialize_authority_bundle_reports_hash_mismatch(tmp_path: Path) -> None:
    manifest, relocation, raw_root, _ = _stale_authority_fixture(tmp_path)
    output = tmp_path / "materialized"
    with pytest.raises(ValueError, match="AUTHORITY_SOURCE_SHA256_MISMATCH"):
        materialize_authority_bundle(
            authority_manifest=manifest,
            expected_authority_sha256="0" * 64,
            output_root=output,
            relocation_roots=(relocation,),
            raw_root=raw_root,
        )
    assert not output.exists()

