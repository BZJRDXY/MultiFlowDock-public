from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.data_v2.aidocking import (
    _run_aidocking_tasks_bounded,
    build_aidocking_v2_root,
    validate_aidocking_atom_mapping_provenance,
)
from multiflowdock.data_v2.aidocking_pt_preflight import (
    _assign_buckets,
    _known_current_pt_builder_blockers,
    _ligand_summary,
    _protein_summary,
    _select_mixed_smoke,
    _torsion_summary,
    audit_aidocking_v2_pt_preflight,
)
from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.chemistry.torsion_v2.identity import (
    heavy_identity_in_source_order,
)
from multiflowdock.data_v2.bounded_executor import run_bounded_tasks
from multiflowdock.data_v2.path_policy import require_audit_output_path
from multiflowdock.data_v2.scientific_audit import peptide_baseline_from_pdb
from multiflowdock.data_v2_candidate.discovery import DatasetKind


def _echo_worker(payload, *, stage_callback=None):
    if stage_callback is not None:
        stage_callback("echo")
    return {"payload": payload}


def _sleep_worker(payload, *, stage_callback=None):
    if stage_callback is not None:
        stage_callback("sleep")
    time.sleep(float(payload))
    return payload


def _crash_worker(payload, *, stage_callback=None):
    if stage_callback is not None:
        stage_callback("crash")
    os._exit(int(payload))


def _resource_initializer(resource):
    return {"resource": str(resource), "pid": os.getpid()}


def _resource_worker(payload, *, worker_state=None, stage_callback=None):
    if stage_callback is not None:
        stage_callback("resource")
    return {
        "payload": payload,
        "resource": worker_state["resource"],
        "pid": worker_state["pid"],
    }


def _write_ligand(path: Path, smiles: str = "OCCC") -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    mol = Chem.RemoveHs(mol)
    path.write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8")


def _pdb_atom_line(
    serial: int,
    atom: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    *,
    chain: str = "A",
    resname: str = "ALA",
    element: str | None = None,
) -> str:
    element = element or atom.strip()[0]
    return (
        f"ATOM  {serial:5d} {atom:^4s} {resname:>3s} {chain:1s}{resseq:4d} "
        f"   {x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          {element:>2s}  \n"
    )


def _write_protein(path: Path, *, n_res: int = 24, gap_after: int | None = None) -> None:
    lines: list[str] = []
    serial = 1
    resseq = 1
    for i in range(n_res):
        if gap_after is not None and i == gap_after:
            resseq += 2
        base = float(i) * 3.8
        for atom, xyz, elem in (
            ("N", (base, 0.45, 0.0), "N"),
            ("CA", (base + 1.45, 0.0, 0.0), "C"),
            ("C", (base + 2.78, 0.25, 0.0), "C"),
            ("O", (base + 3.30, 1.05, 0.0), "O"),
            ("CB", (base + 1.45, 1.5, 0.8), "C"),
        ):
            lines.append(
                _pdb_atom_line(serial, atom, resseq, *xyz, element=elem)
            )
            serial += 1
        resseq += 1
    lines.append("TER\nEND\n")
    path.write_text("".join(lines), encoding="utf-8")


def _raw_apo2mol(tmp_path: Path, *, samples: int = 2) -> Path:
    root = tmp_path / "raw"
    for index in range(samples):
        sample = root / f"sample{index + 1}"
        sample.mkdir(parents=True)
        _write_protein(sample / "receptor_apo_prot.pdb")
        _write_protein(sample / "receptor_holo_prot.pdb")
        _write_ligand(sample / "ligand.sdf", "OCCC" if index == 0 else "CCCOC")
    return root


def _build_aidocking_fixture(tmp_path: Path) -> Path:
    raw = _raw_apo2mol(tmp_path)
    root = tmp_path / "aidocking_v2"
    summary = build_aidocking_v2_root(
        raw_root=raw,
        output_root=root,
        dataset=DatasetKind.APO2MOL,
        release="preflight-fixture-v1",
        workers=2,
        sample_timeout_sec=30.0,
        supervisor_poll_sec=0.05,
        terminate_grace_sec=0.2,
        max_tasks_per_worker=1,
    )
    assert summary["n_published"] == 2
    return root


def test_audit_output_path_is_strict_child_and_rejects_symlink_escape(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "outputs"
    good = require_audit_output_path(
        allowed / "run1", allowed_root=allowed, create=True
    )
    assert good.is_dir()
    with pytest.raises(ValueError, match="OUTSIDE_ALLOWED_ROOT"):
        require_audit_output_path(
            tmp_path / "datasets" / "bad", allowed_root=allowed, create=False
        )
    outside = tmp_path / "outside"
    outside.mkdir()
    allowed.mkdir(exist_ok=True)
    link = allowed / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable on this platform: {exc}")
    with pytest.raises(ValueError, match="OUTSIDE_ALLOWED_ROOT"):
        require_audit_output_path(link / "run", allowed_root=allowed, create=False)
    inside = allowed / "inside"
    inside.mkdir()
    alias = allowed / "alias"
    alias.symlink_to(inside, target_is_directory=True)
    with pytest.raises(ValueError, match="MUST_NOT_BE_SYMLINK"):
        require_audit_output_path(alias, allowed_root=allowed, create=False)


def test_bounded_executor_timeout_crash_and_recycle() -> None:
    timeout_results, timeout_summary = run_bounded_tasks(
        [("slow", 0.5)],
        worker_callable=_sleep_worker,
        workers=1,
        sample_timeout_sec=0.05,
        supervisor_poll_sec=0.01,
        terminate_grace_sec=0.05,
        max_tasks_per_worker=10,
        progress_every=1,
        progress_label="TEST_TIMEOUT",
    )
    assert timeout_results["slow"]["status"] == "TIMEOUT"
    assert timeout_summary["timeout_n"] == 1

    crash_results, crash_summary = run_bounded_tasks(
        [("crash", 17)],
        worker_callable=_crash_worker,
        workers=1,
        sample_timeout_sec=2.0,
        supervisor_poll_sec=0.01,
        terminate_grace_sec=0.05,
        max_tasks_per_worker=10,
        progress_every=1,
        progress_label="TEST_CRASH",
    )
    assert crash_results["crash"]["status"] == "WORKER_CRASH"
    assert crash_summary["worker_crash_n"] == 1

    recycle_results, recycle_summary = run_bounded_tasks(
        [("a", 1), ("b", 2), ("c", 3)],
        worker_callable=_echo_worker,
        workers=2,
        sample_timeout_sec=2.0,
        supervisor_poll_sec=0.01,
        terminate_grace_sec=0.1,
        max_tasks_per_worker=1,
        progress_every=10,
        progress_label="TEST_RECYCLE",
    )
    assert all(row["status"] == "OK" for row in recycle_results.values())
    assert recycle_summary["worker_recycle_n"] == 3


def test_bounded_executor_persistent_state_keeps_stable_resource_on_recycle() -> None:
    results, summary = run_bounded_tasks(
        [("a", 1), ("b", 2), ("c", 3)],
        worker_callable=_resource_worker,
        workers=1,
        sample_timeout_sec=5.0,
        supervisor_poll_sec=0.01,
        terminate_grace_sec=0.2,
        max_tasks_per_worker=1,
        progress_every=10,
        progress_label="TEST_RESOURCE",
        worker_initializer=_resource_initializer,
        worker_resources=["cuda:slot0"],
        start_method="spawn",
    )
    assert all(row["status"] == "OK" for row in results.values())
    assert {
        row["value"]["resource"] for row in results.values()
    } == {"cuda:slot0"}
    assert summary["worker_initializer_enabled"] is True
    assert summary["start_method"] == "spawn"
    assert summary["worker_recycle_n"] == 3


def test_aidocking_supervisor_adapter_preserves_legacy_failure_taxonomy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from multiflowdock.data_v2 import bounded_executor

    def fake_run(*args, **kwargs):
        return (
            {
                "sample": {
                    "status": "TIMEOUT",
                    "error_type": "TimeoutError",
                    "error": "BOUNDED_SAMPLE_TIMEOUT:stage=protein:timeout_sec=7",
                    "stage": "protein",
                }
            },
            {
                "timeout_n": 1,
                "worker_crash_n": 0,
                "worker_recycle_n": 0,
            },
        )

    monkeypatch.setattr(bounded_executor, "run_bounded_tasks", fake_run)
    task = (SimpleNamespace(raw_sample_id="sample"), None, None, None, None, False)
    rows, _ = _run_aidocking_tasks_bounded(
        [task],
        workers=1,
        sample_timeout_sec=7.0,
        supervisor_poll_sec=0.1,
        terminate_grace_sec=0.1,
        max_tasks_per_worker=1,
        progress_every=1,
    )
    assert rows["sample"][1]["reason"] == (
        "TimeoutError:AIDOCKING_SAMPLE_TIMEOUT:stage=protein:timeout_sec=7"
    )


def test_aidocking_atom_mapping_partial_inverse_corruption_is_rejected() -> None:
    provenance = {
        "raw_sample_id": "x",
        "identity_artifact_to_source_atom": [0, 2],
        "identity_source_to_artifact_atom": [0, -1, 1],
        "target_artifact_to_source_atom": [0, 2],
        "target_source_to_artifact_atom": [0, -1, 1],
        "identity_artifact_to_raw_atom": [0, 2],
        "identity_raw_to_artifact_atom": [0, -1, 1],
        "target_artifact_to_raw_atom": [0, 2],
        "target_raw_to_artifact_atom": [0, -1, 1],
        "identity_to_target_atom_map": [0, 1],
    }
    from multiflowdock.data_v2.aidocking import _artifact_to_raw_mapping_uid

    provenance["artifact_to_raw_mapping_uid"] = _artifact_to_raw_mapping_uid(
        "x", [0, 2]
    )
    result = validate_aidocking_atom_mapping_provenance(
        provenance, identity_atom_count=2, target_atom_count=2
    )
    assert result["status"] == "PASS"
    broken = dict(provenance)
    broken["identity_source_to_artifact_atom"] = [0, -1, 0]
    with pytest.raises(ValueError, match="CLOSURE"):
        validate_aidocking_atom_mapping_provenance(
            broken, identity_atom_count=2, target_atom_count=2
        )

    swapped = dict(provenance)
    swapped["identity_to_target_atom_map"] = [1, 0]
    with pytest.raises(ValueError, match="IDENTITY_TARGET_ORDER_MISMATCH"):
        validate_aidocking_atom_mapping_provenance(
            swapped, identity_atom_count=2, target_atom_count=2
        )


def test_peptide_baseline_separates_numbering_gap_from_bond_fracture(
    tmp_path: Path,
) -> None:
    pdb = tmp_path / "gap.pdb"
    _write_protein(pdb, n_res=4, gap_after=2)
    report = peptide_baseline_from_pdb(pdb)
    assert report["sequence_gap_n"] == 1
    assert report["sequence_adjacent_n"] == 2
    assert report["missing_c_or_n_n"] == 0
    assert report["distance_stats"]["evaluable_n"] == 2


def test_ligand_summary_stereo_probe_does_not_mutate_admitted_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mol = Chem.MolFromSmiles("C[C@H](O)F")
    assert mol is not None
    _heavy, identity_meta = heavy_identity_in_source_order(mol)
    original_tags = tuple(int(atom.GetChiralTag()) for atom in mol.GetAtoms())

    def destructive_stereo_probe(
        probe: Chem.Mol,
        *,
        cleanIt: bool,
        flagPossible: bool,
    ) -> list:
        assert cleanIt
        assert flagPossible
        for atom in probe.GetAtoms():
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        return []

    monkeypatch.setattr(Chem, "FindPotentialStereo", destructive_stereo_probe)
    _ligand_summary(mol, identity_meta)

    assert tuple(int(atom.GetChiralTag()) for atom in mol.GetAtoms()) == original_tags


def test_torsion_summary_exposes_graph_separation_counts() -> None:
    mol = Chem.MolFromSmiles("CCCC")
    assert mol is not None
    _canonical, topology = build_torsion_v2_topology(mol)

    summary = _torsion_summary(mol, topology.identity.identity_uid)

    assert summary["raw_candidate_bond_count"] == (
        summary["graph_separating_candidate_bond_count"]
        + summary["nonseparating_candidate_bond_count"]
    )
    assert summary["graph_separating_candidate_bond_count"] == summary["action_count"]


def test_holo_only_input_is_not_mislabeled_and_current_pt_profile_blocks_it(
    tmp_path: Path,
) -> None:
    holo = tmp_path / "holo.pdb"
    _write_protein(holo)
    protein, mapping, peptide = _protein_summary(
        holo,
        None,
        protein_input_state="HOLO",
    )
    assert protein["protein_input_state"] == "HOLO"
    assert protein["input_residue_count"] == 24
    assert "apo_residue_count" not in protein
    assert peptide["input_role"] == "HOLO"
    assert peptide["apo"] is None
    assert not mapping["available"]
    assert _known_current_pt_builder_blockers(
        docking_capability="RIGID_HOLO_RECEPTOR",
        protein_target_path=None,
        protein=protein,
        protein_mapping=mapping,
    ) == ["RIGID_HOLO_RECEPTOR_UNSUPPORTED_BY_CURRENT_PT_PROFILE"]


def _minimal_bucket_row(
    *,
    raw_sample_id: str,
    root_index: int,
    docking_capability: str,
    mapping_available: bool,
    common_res_ratio: float | None,
) -> dict:
    return {
        "dataset": "fixture",
        "release": "fixture-v1",
        "raw_sample_id": raw_sample_id,
        "sample_uid": f"uid-{raw_sample_id}",
        "root_build_uid": "root-uid",
        "root_index": root_index,
        "source_index": 0,
        "audit_status": "PASS",
        "docking_capability": docking_capability,
        "protein_input_state": (
            "APO" if docking_capability == "FLEXIBLE_APO_TO_HOLO" else "HOLO"
        ),
        "ligand_decision_status": "RAW_PRESERVED_STRICT_VALID",
        "repair11_explicit_provenance": False,
        "would_fail_current_pt_builder": (
            docking_capability != "FLEXIBLE_APO_TO_HOLO"
        ),
        "would_fail_current_pt_builder_reasons": (
            ["RIGID_HOLO_RECEPTOR_UNSUPPORTED_BY_CURRENT_PT_PROFILE"]
            if docking_capability != "FLEXIBLE_APO_TO_HOLO"
            else []
        ),
        "ligand": {"heavy_atom_count": 8},
        "torsion": {"action_count": 1},
        "protein": {
            "input_residue_count": 24,
            "input_atom_count": 120,
            "input_chain_count": 1,
            "input_modified_residue_count": 0,
            "input_altloc_residue_count": 0,
            "input_frame_feasible_count": 24,
            "input_ca_residue_count": 24,
            "input_chi_feasible_residue_count": 12,
        },
        "protein_mapping": {
            "available": mapping_available,
            "common_res_ratio": common_res_ratio,
            "chain_scores": [],
        },
        "peptide": {
            "input": {
                "sequence_gap_n": 0,
                "missing_c_or_n_n": 0,
            }
        },
    }


def test_smoke_manifests_separate_positive_and_known_blocked_rows() -> None:
    flexible = _minimal_bucket_row(
        raw_sample_id="flexible",
        root_index=0,
        docking_capability="FLEXIBLE_APO_TO_HOLO",
        mapping_available=True,
        common_res_ratio=0.79,
    )
    flexible["peptide"]["input"]["distance_stats"] = {"fracture_n": 1}
    holo_only = _minimal_bucket_row(
        raw_sample_id="holo-only",
        root_index=1,
        docking_capability="RIGID_HOLO_RECEPTOR",
        mapping_available=False,
        common_res_ratio=None,
    )
    rows = [flexible, holo_only]
    _assign_buckets(rows, set())

    assert "MAPPING:NEAR_CURRENT_0P80_GATE" in flexible["mixed_smoke_bucket_memberships"]
    assert (
        "PROTEIN:PEPTIDE_BASELINE_FRACTURE"
        in flexible["mixed_smoke_bucket_memberships"]
    )
    assert "MAPPING:NEAR_CURRENT_0P80_GATE" not in holo_only[
        "mixed_smoke_bucket_memberships"
    ]
    assert (
        "PT_BLOCKER:RIGID_HOLO_RECEPTOR_UNSUPPORTED_BY_CURRENT_PT_PROFILE"
        in holo_only["mixed_smoke_bucket_memberships"]
    )

    positive, _ = _select_mixed_smoke(rows, 8)
    negative, _ = _select_mixed_smoke(
        rows,
        8,
        select_known_blockers=True,
    )
    assert [row["raw_sample_id"] for row in positive] == ["flexible"]
    assert positive[0]["smoke_role"] == "POSITIVE_PT_BUILD_CANDIDATE"
    assert not positive[0]["would_fail_current_pt_builder"]
    assert [row["raw_sample_id"] for row in negative] == ["holo-only"]
    assert negative[0]["smoke_role"] == "NEGATIVE_FAIL_CLOSED_CONTROL"
    assert negative[0]["would_fail_current_pt_builder"]


def test_full_preflight_is_deterministic_across_worker_count(tmp_path: Path) -> None:
    root = _build_aidocking_fixture(tmp_path)
    allowed = tmp_path / "outputs"
    result1 = audit_aidocking_v2_pt_preflight(
        aidocking_roots=[root],
        output_dir=allowed / "run1",
        allowed_output_root=allowed,
        workers=1,
        sample_timeout_sec=30.0,
        supervisor_poll_sec=0.02,
        terminate_grace_sec=0.1,
        max_tasks_per_worker=1,
        smoke_size=2,
        progress_every=10,
    )
    result2 = audit_aidocking_v2_pt_preflight(
        aidocking_roots=[root],
        output_dir=allowed / "run2",
        allowed_output_root=allowed,
        workers=2,
        sample_timeout_sec=30.0,
        supervisor_poll_sec=0.02,
        terminate_grace_sec=0.1,
        max_tasks_per_worker=1,
        smoke_size=2,
        progress_every=10,
    )
    result3 = audit_aidocking_v2_pt_preflight(
        aidocking_roots=[root],
        output_dir=allowed / "run3-subset",
        allowed_output_root=allowed,
        workers=2,
        sample_timeout_sec=30.0,
        supervisor_poll_sec=0.02,
        terminate_grace_sec=0.1,
        max_tasks_per_worker=1,
        smoke_size=2,
        sample_limit_per_root=1,
        progress_every=10,
    )
    assert result1["status"] == "PASS_FOR_MIXED_PT_SMOKE"
    assert result2["status"] == "PASS_FOR_MIXED_PT_SMOKE"
    assert result1["execution_scope"] == "FULL_INVENTORY"
    assert result3["status"] == "PASS_FOR_EXECUTION_SMOKE"
    assert result3["execution_scope"] == "DETERMINISTIC_PREFIX_EXECUTION_SMOKE"
    assert result3["sample_count"] == 1
    assert not result3["audit_inventory_complete"]
    assert result3["full_pt_gate_status"] == (
        "NOT_EVALUATED_SUBSET_EXECUTION_SMOKE"
    )
    assert result1["source_bucket_empty_scope"] == "FULL_INVENTORY"
    assert result3["source_bucket_empty_scope"] == "AUDITED_SUBSET_ONLY"
    assert (
        result1["deterministic_content_tree_sha256"]
        == result2["deterministic_content_tree_sha256"]
    )
    manifest = [
        json.loads(line)
        for line in (allowed / "run1" / "mixed_smoke_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert [row["raw_sample_id"] for row in manifest] == ["sample1", "sample2"]
    assert all(not row["would_fail_current_pt_builder"] for row in manifest)
    assert (
        allowed / "run1" / "mixed_smoke_negative_controls.jsonl"
    ).read_text(encoding="utf-8") == ""
    summary = json.loads((allowed / "run1" / "summary.json").read_text())
    assert summary["sample_fail_count"] == 0
    assert summary["would_fail_current_pt_builder_count"] == 0
    assert summary["mixed_smoke_eligible_pool_count"] == 2
    assert summary["mixed_smoke_negative_control_pool_count"] == 0
