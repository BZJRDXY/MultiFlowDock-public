from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from rdkit import Chem, rdBase

from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.chemistry.torsion_v2.validator import validate_torsion_topology_strict
from multiflowdock.coflowdock.apo2mol import (
    build_apo_holo_residue_mapping_for_audit,
    read_residue_atom_table,
    residue_backbone_frame_for_audit,
    residue_chi_angles_for_audit,
)
from multiflowdock.coflowdock.assembly_mapping import require_resolved_mapping
from multiflowdock.data.torsion_v2_adapter import validate_torsion_v2_payload
from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,
    runtime_versions,
    sha256_bytes,
    sha256_file,
)

from .aidocking import (
    read_admitted_ligand_pair,
    validate_aidocking_atom_mapping_provenance,
    verify_aidocking_v2_root,
)
from .bounded_executor import run_bounded_tasks
from .path_policy import require_audit_output_path
from .scientific_audit import peptide_baseline_from_pdb


PREFLIGHT_CONTRACT = "coflowdock-aidocking-v2-pt-preflight-v7-lightweight"
PREFLIGHT_SCOPE = "AIDOCKING_V2_READ_ONLY_LIGHTWEIGHT_PT_PREFLIGHT"
PT_CURRENT_MAPPING_RATIO_GATE = 0.80
PT_CURRENT_MIN_COMMON_RES = 20
ESM_DEFAULT_CHUNK_LEN = 1022


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write(
        path,
        (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        ),
    )


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    data = b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)
    _atomic_write(path, data)


def _finite_protein_table(table: Mapping[Any, Mapping[str, Any]], *, label: str) -> None:
    for residue_key, residue in table.items():
        for atom_name, xyz in residue.get("atoms", {}).items():
            arr = np.asarray(xyz, dtype=np.float64).reshape(-1)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ValueError(
                    f"PREFLIGHT_NONFINITE_PROTEIN_COORD:{label}:{residue_key}:{atom_name}"
                )


def _ligand_summary(mol: Chem.Mol, identity_meta: Any) -> dict[str, Any]:
    # ``cleanIt=True`` is intentionally useful for the audit count, but RDKit
    # may clean stereo annotations in-place.  The same admitted molecule is
    # subsequently used to build the Torsion V2 topology, whose identity must
    # remain bound to the published AIDocking manifest.  Probe a copy so this
    # report-only statistic cannot mutate production semantics.
    stereo_probe = Chem.Mol(mol)
    potential_stereo = list(
        Chem.FindPotentialStereo(stereo_probe, cleanIt=True, flagPossible=True)
    )
    unspecified = [
        item for item in potential_stereo if str(item.specified).endswith("Unspecified")
    ]
    return {
        "heavy_atom_count": int(mol.GetNumAtoms()),
        "bond_count": int(mol.GetNumBonds()),
        "fragment_count": int(len(Chem.GetMolFrags(mol))),
        "formal_charge": int(Chem.GetFormalCharge(mol)),
        "aromatic_atom_count": int(sum(int(a.GetIsAromatic()) for a in mol.GetAtoms())),
        "aromatic_bond_count": int(sum(int(b.GetIsAromatic()) for b in mol.GetBonds())),
        "ring_count": int(mol.GetRingInfo().NumRings()),
        "explicit_h_count": int(sum(int(a.GetAtomicNum() == 1) for a in mol.GetAtoms())),
        "isotope_atom_count": int(sum(int(a.GetIsotope() != 0) for a in mol.GetAtoms())),
        "potential_stereo_count": int(len(potential_stereo)),
        "unspecified_stereo_count": int(len(unspecified)),
        "identity_uid": str(identity_meta.graph_identity.identity_uid),
        "artifact_atom_order_uid": str(identity_meta.artifact_atom_order_uid),
        "canonical_atom_order_uid": str(identity_meta.graph_identity.atom_order_uid),
    }


def _torsion_summary(identity_mol: Chem.Mol, expected_identity_uid: str) -> dict[str, Any]:
    canonical, topology = build_torsion_v2_topology(identity_mol)
    validation = validate_torsion_topology_strict(canonical, topology)
    if not validation.valid:
        raise ValueError(
            "PREFLIGHT_TORSION_TOPOLOGY_INVALID:" + ";".join(validation.failures)
        )
    payload = topology.tensor_payload()
    validate_torsion_v2_payload(
        payload,
        expected_identity_uid=expected_identity_uid,
        expected_protocol_signature=topology.protocol.signature(),
    )
    groups = [set(action.rotating_group) for action in topology.actions]
    nested_pair_n = 0
    disjoint_pair_n = 0
    for i, left in enumerate(groups):
        for right in groups[i + 1 :]:
            if not (left & right):
                disjoint_pair_n += 1
            elif left < right or right < left:
                nested_pair_n += 1
    action_rows = [
        {
            "action_index": int(action.action_index),
            "action_uid": str(action.action_uid),
            "oriented_bond": [int(x) for x in action.oriented_bond],
            "rotating_group_size": int(len(action.rotating_group)),
            "quad": [int(x) for x in action.quad],
            "root_atom": int(action.root_atom),
            "parent_index": int(action.parent_index),
            "depth": int(action.depth),
            "apply_order": int(action.apply_order),
            "chemistry_class": str(action.chemistry_class),
            "topology_valid": bool(action.topology_valid),
        }
        for action in topology.actions
    ]
    return {
        "protocol_version": str(topology.protocol.version),
        "protocol_signature": str(topology.protocol.signature()),
        "rotor_rule_signature": str(topology.protocol.rotor_rule_signature),
        "topology_uid": str(topology.topology_uid),
        "canonical_mapping_uid": str(topology.identity.mapping_uid),
        "action_count": int(len(topology.actions)),
        "action_valid_count": int(sum(int(x) for x in topology.action_valid_mask)),
        "public_rdkit_strict_count": int(topology.public_rdkit_strict_count),
        "public_rdkit_strict_linkages_count": int(
            topology.public_rdkit_strict_linkages_count
        ),
        "candidate_count_matches_public_strict": bool(
            topology.candidate_count_matches_public_strict
        ),
        "raw_candidate_bond_count": int(
            topology.validation_counters["raw_candidate_bond_count"]
        ),
        "graph_separating_candidate_bond_count": int(
            topology.validation_counters["graph_separating_candidate_bond_count"]
        ),
        "nonseparating_candidate_bond_count": int(
            topology.validation_counters["nonseparating_candidate_bond_count"]
        ),
        "max_depth": int(max((a.depth for a in topology.actions), default=0)),
        "max_rotating_group_size": int(
            max((len(a.rotating_group) for a in topology.actions), default=0)
        ),
        "nested_action_pair_count": int(nested_pair_n),
        "disjoint_action_pair_count": int(disjoint_pair_n),
        "validation_counters": dict(validation.counters),
        "actions": action_rows,
    }


def _normalized_chain_scores(mapping_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    chain_map = dict(mapping_meta.get("chain_map", {}))
    scores = dict(mapping_meta.get("chain_scores", {}))
    rows: list[dict[str, Any]] = []
    for apo_chain in sorted(set(chain_map) | set(scores)):
        row = dict(scores.get(apo_chain, {}))
        method = str(row.get("method", "UNKNOWN"))
        rows.append(
            {
                "apo_chain": str(apo_chain),
                "holo_chain": str(chain_map.get(apo_chain, "")),
                "mapping_method": method,
                "mapped_pairs": (
                    int(row["mapped_pairs"]) if "mapped_pairs" in row else None
                ),
                "aligned_pairs": (
                    int(row["aligned_pairs"]) if "aligned_pairs" in row else None
                ),
                "exact_matches": (
                    int(row.get("matches")) if row.get("matches") is not None else None
                ),
                "identity": (
                    float(row["identity"]) if row.get("identity") is not None else None
                ),
                "coverage": (
                    float(row["coverage"]) if row.get("coverage") is not None else None
                ),
                "dp_score": (
                    float(row["score"]) if row.get("score") is not None else None
                ),
            }
        )
    return rows


def _protein_summary(
    protein_input_path: Path,
    protein_target_path: Path | None,
    *,
    protein_input_state: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    input_state = str(protein_input_state).upper()
    if input_state not in {"APO", "HOLO"}:
        raise ValueError(f"PREFLIGHT_PROTEIN_INPUT_STATE_INVALID:{input_state}")
    protein_input = read_residue_atom_table(protein_input_path)
    _finite_protein_table(protein_input, label=f"input_{input_state.lower()}")
    input_keys = [
        key
        for key, residue in protein_input.items()
        if residue.get("has_ca", False)
    ]
    input_atom_n = int(
        sum(len(res.get("atoms", {})) for res in protein_input.values())
    )
    input_chain_n = int(len({key[0] for key in protein_input}))
    input_altloc_n = int(
        sum(bool(res.get("available_altlocs")) for res in protein_input.values())
    )
    input_modified_n = int(
        sum(bool(res.get("is_modified")) for res in protein_input.values())
    )
    input_frame_feasible_n = 0
    input_chi_valid_slots = 0
    input_chi_residue_n = 0
    for residue in protein_input.values():
        _, frame_ok = residue_backbone_frame_for_audit(residue)
        input_frame_feasible_n += int(frame_ok)
        _, chi_valid = residue_chi_angles_for_audit(residue)
        slots = int(np.asarray(chi_valid, dtype=np.uint8).sum())
        input_chi_valid_slots += slots
        input_chi_residue_n += int(slots > 0)
    input_peptide = peptide_baseline_from_pdb(protein_input_path)

    summary = {
        "protein_input_state": input_state,
        "input_residue_count": int(len(protein_input)),
        "input_ca_residue_count": int(len(input_keys)),
        "input_atom_count": input_atom_n,
        "input_chain_count": input_chain_n,
        "input_altloc_residue_count": input_altloc_n,
        "input_modified_residue_count": input_modified_n,
        "input_frame_feasible_count": int(input_frame_feasible_n),
        "input_chi_feasible_residue_count": int(input_chi_residue_n),
        "input_chi_feasible_slot_count": int(input_chi_valid_slots),
    }
    if input_state == "APO":
        # Retain explicit apo aliases for the current flexible roots while the
        # generic ``input_*`` fields keep holo-only datasets semantically honest.
        summary.update(
            {
                key.replace("input_", "apo_", 1): value
                for key, value in summary.items()
                if key.startswith("input_")
            }
        )
    if protein_target_path is None:
        mapping = {
            "available": False,
            "mapping_is_injective": None,
            "n_mapped_res": 0,
            "common_res_ratio": 0.0,
            "chain_scores": [],
        }
        peptide = {
            "input_role": input_state,
            "input": input_peptide,
            "apo": input_peptide if input_state == "APO" else None,
            "holo_target": None,
            "holo": None,
        }
        return summary, mapping, peptide

    if input_state != "APO":
        raise ValueError("PREFLIGHT_PROTEIN_TARGET_REQUIRES_APO_INPUT")
    holo = read_residue_atom_table(protein_target_path)
    _finite_protein_table(holo, label="holo")
    _, mapping_meta = build_apo_holo_residue_mapping_for_audit(
        protein_input, holo, graph_keys=input_keys
    )
    require_resolved_mapping(mapping_meta)
    chain_scores = _normalized_chain_scores(mapping_meta)
    mapping = {
        "available": True,
        "mapping_method": str(mapping_meta.get("mapping_method", "")),
        "n_graph_res": int(mapping_meta.get("n_graph_res", len(input_keys))),
        "n_mapped_res": int(mapping_meta.get("n_mapped_res", 0)),
        "n_exact_res": int(mapping_meta.get("n_exact_res", 0)),
        "common_res_ratio": float(mapping_meta.get("common_res_ratio", 0.0)),
        "mapping_duplicate_target_res": int(
            mapping_meta.get("mapping_duplicate_target_res", -1)
        ),
        "mapping_is_injective": bool(mapping_meta.get("mapping_is_injective", False)),
        "chain_map": dict(mapping_meta.get("chain_map", {})),
        "chain_scores": chain_scores,
        "assembly_mapping": dict(mapping_meta.get("assembly_mapping", {})),
    }
    summary.update(
        {
            "holo_residue_count": int(len(holo)),
            "holo_atom_count": int(
                sum(len(res.get("atoms", {})) for res in holo.values())
            ),
            "holo_chain_count": int(len({key[0] for key in holo})),
            "holo_altloc_residue_count": int(
                sum(bool(res.get("available_altlocs")) for res in holo.values())
            ),
            "holo_modified_residue_count": int(
                sum(bool(res.get("is_modified")) for res in holo.values())
            ),
        }
    )
    holo_peptide = peptide_baseline_from_pdb(protein_target_path)
    peptide = {
        "input_role": input_state,
        "input": input_peptide,
        "apo": input_peptide,
        "holo_target": holo_peptide,
        "holo": holo_peptide,
    }
    return summary, mapping, peptide


def _known_current_pt_builder_blockers(
    *,
    docking_capability: str,
    protein_target_path: Path | None,
    protein: Mapping[str, Any],
    protein_mapping: Mapping[str, Any],
) -> list[str]:
    """Return only blockers provable in the lightweight preflight.

    An empty list is not a production-readiness proof.  Endpoint frame/chi,
    reachability and full model compatibility remain mixed-smoke obligations.
    """

    capability = str(docking_capability)
    if capability == "RIGID_HOLO_RECEPTOR":
        return ["RIGID_HOLO_RECEPTOR_UNSUPPORTED_BY_CURRENT_PT_PROFILE"]
    if capability != "FLEXIBLE_APO_TO_HOLO":
        return ["UNKNOWN_DOCKING_CAPABILITY"]

    blockers: list[str] = []
    if protein_target_path is None or not protein_target_path.is_file():
        blockers.append("MISSING_REQUIRED_HOLO_PROTEIN_TARGET")
    if int(protein_mapping.get("n_mapped_res", 0)) < PT_CURRENT_MIN_COMMON_RES:
        blockers.append("TOO_FEW_COMMON_APO_HOLO_RESIDUES")
    if float(protein_mapping.get("common_res_ratio", 0.0)) < PT_CURRENT_MAPPING_RATIO_GATE:
        blockers.append("APO_HOLO_MAPPING_RATIO_BELOW_0P80")
    if not bool(protein_mapping.get("mapping_is_injective", False)):
        blockers.append("APO_HOLO_MAPPING_NOT_PROVEN_INJECTIVE")
    if int(protein.get("input_frame_feasible_count", 0)) <= 0:
        blockers.append("NO_RESIDUE_FRAME_FEASIBILITY")
    return blockers


def _explicit_repair11_from_provenance(provenance: Mapping[str, Any]) -> bool:
    # Only frozen provenance text is consulted; sample IDs are never guessed.
    for locator in provenance.get("source_locators", []) or []:
        if not isinstance(locator, Mapping):
            continue
        for key in ("selection_reason", "workspace_relative_path", "dataset_relative_path"):
            if "repair11" in str(locator.get(key, "")).lower():
                return True
    authority = provenance.get("authority_evidence")
    if isinstance(authority, Mapping):
        for value in authority.values():
            if "repair11" in str(value).lower():
                return True
    return False


def _audit_sample_worker(
    payload: Mapping[str, Any],
    *,
    stage_callback: Any = None,
) -> dict[str, Any]:
    started = time.monotonic()

    def stage(name: str) -> None:
        if stage_callback is not None:
            stage_callback(name)

    root = Path(str(payload["root"]))
    root_row = dict(payload["root_row"])
    raw_id = str(root_row["raw_sample_id"])
    sample_dir = root / "samples" / str(root_row["sample_directory"])
    stage("sample_manifest")
    sample_manifest = json.loads(
        (sample_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    provenance = json.loads((sample_dir / "provenance.json").read_text(encoding="utf-8"))

    stage("ligand_pair")
    identity_path = sample_dir / "input" / "ligand_identity.sdf"
    target_path = sample_dir / "target" / "ligand_holo_target.sdf"
    # Some valid published V3000 artifacts contain large SCD/SED collections
    # that make RDKit emit one parser notice per collection entry.  A single
    # sample can therefore flood stderr with thousands of non-actionable lines
    # even though the strict reader and all identity/mapping checks pass.  Keep
    # the audit fail-closed through return values and exceptions while blocking
    # only RDKit's process-local diagnostic stream in this bounded worker.
    with rdBase.BlockLogs():
        identity_mol, identity_meta, target_mol, _ = read_admitted_ligand_pair(
            identity_path,
            target_path,
            bind_target_coordinates_to_identity=True,
        )
        ligand = _ligand_summary(identity_mol, identity_meta)
    if ligand["explicit_h_count"] != 0:
        raise ValueError("PREFLIGHT_PUBLISHED_IDENTITY_CONTAINS_EXPLICIT_H")

    stage("aidocking_atom_mapping")
    ligand_mapping = validate_aidocking_atom_mapping_provenance(
        provenance,
        identity_atom_count=identity_mol.GetNumAtoms(),
        target_atom_count=target_mol.GetNumAtoms(),
    )
    ligand_mapping.update(
        {
            "ligand_identity_uid": str(sample_manifest.get("ligand_identity_uid", "")),
            "ligand_atom_order_uid": str(sample_manifest.get("ligand_atom_order_uid", "")),
            "target_atom_order_uid": str(sample_manifest.get("target_atom_order_uid", "")),
        }
    )

    stage("torsion_topology")
    with rdBase.BlockLogs():
        torsion = _torsion_summary(
            identity_mol,
            str(sample_manifest["ligand_identity_uid"]),
        )

    stage("protein_inventory")
    protein_input_rel = str(sample_manifest["protein_input_relative_path"])
    protein_target_rel = str(sample_manifest.get("protein_target_relative_path", ""))
    protein_input_path = sample_dir / protein_input_rel
    protein_target_path = sample_dir / protein_target_rel if protein_target_rel else None
    protein, protein_mapping, peptide = _protein_summary(
        protein_input_path,
        protein_target_path,
        protein_input_state=str(sample_manifest.get("protein_input_state", "")),
    )

    would_fail = _known_current_pt_builder_blockers(
        docking_capability=str(sample_manifest.get("docking_capability", "")),
        protein_target_path=protein_target_path,
        protein=protein,
        protein_mapping=protein_mapping,
    )

    stage("done")
    return {
        "sample": {
            "dataset": str(payload["dataset"]),
            "release": str(payload["release"]),
            "root_build_uid": str(payload["root_build_uid"]),
            "root_manifest_sha256": str(payload["root_manifest_sha256"]),
            "root_index": int(payload["root_index"]),
            "source_index": int(payload["source_index"]),
            "raw_sample_id": raw_id,
            "sample_uid": str(root_row.get("sample_uid", "")),
            "source_snapshot_uid": str(root_row.get("source_snapshot_uid", "")),
            "build_uid": str(root_row.get("build_uid", "")),
            "sample_directory": str(root_row.get("sample_directory", "")),
            "sample_manifest_sha256": str(root_row.get("sample_manifest_sha256", "")),
            "ligand_decision_status": str(sample_manifest.get("ligand_decision_status", "")),
            "docking_capability": str(sample_manifest.get("docking_capability", "")),
            "protein_input_state": str(sample_manifest.get("protein_input_state", "")),
            "repair11_explicit_provenance": bool(_explicit_repair11_from_provenance(provenance)),
            "ligand": {k: v for k, v in ligand.items()},
            "torsion": {k: v for k, v in torsion.items() if k != "actions"},
            "protein": protein,
            "protein_mapping": protein_mapping,
            "peptide": peptide,
            "would_fail_current_pt_builder": bool(would_fail),
            "would_fail_current_pt_builder_reasons": would_fail,
            "audit_status": "PASS",
            "audit_reason": "OK",
        },
        "ligand_mapping": {
            "dataset": str(payload["dataset"]),
            "raw_sample_id": raw_id,
            **ligand_mapping,
        },
        "torsion": {
            "dataset": str(payload["dataset"]),
            "raw_sample_id": raw_id,
            **torsion,
        },
        "protein_mapping": {
            "dataset": str(payload["dataset"]),
            "raw_sample_id": raw_id,
            **protein_mapping,
        },
        "peptide": {
            "dataset": str(payload["dataset"]),
            "raw_sample_id": raw_id,
            **peptide,
        },
        "telemetry": {
            "dataset": str(payload["dataset"]),
            "raw_sample_id": raw_id,
            "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
        },
    }


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def _assign_buckets(rows: list[dict[str, Any]], legacy_blacklist: set[str]) -> dict[str, Any]:
    lig_sizes = [float(row["ligand"]["heavy_atom_count"]) for row in rows]
    prot_sizes = [float(row["protein"]["input_residue_count"]) for row in rows]
    costs = [
        float(row["ligand"]["heavy_atom_count"] + row["protein"]["input_atom_count"])
        for row in rows
    ]
    all_chain_coverage = [
        float(item["coverage"])
        for row in rows
        for item in row["protein_mapping"].get("chain_scores", [])
        if item.get("coverage") is not None
    ]
    all_chain_identity = [
        float(item["identity"])
        for row in rows
        for item in row["protein_mapping"].get("chain_scores", [])
        if item.get("identity") is not None
    ]
    thresholds = {
        "ligand_q33": _quantile(lig_sizes, 1.0 / 3.0),
        "ligand_q67": _quantile(lig_sizes, 2.0 / 3.0),
        "protein_q33": _quantile(prot_sizes, 1.0 / 3.0),
        "protein_q67": _quantile(prot_sizes, 2.0 / 3.0),
        "cost_q90": _quantile(costs, 0.90),
        "chain_coverage_q10": _quantile(all_chain_coverage, 0.10),
        "chain_identity_q10": _quantile(all_chain_identity, 0.10),
    }
    # Mark a small deterministic set nearest the already-existing global PT
    # gate. A missing apo->holo mapping is not a zero-valued mapping and must
    # never enter this distribution (notably for rigid holo-only samples).
    mapping_gate_rows = [
        row
        for row in rows
        if row.get("docking_capability") == "FLEXIBLE_APO_TO_HOLO"
        and row.get("protein_mapping", {}).get("available") is True
        and row.get("protein_mapping", {}).get("common_res_ratio") is not None
    ]
    near_gate_keys = {
        (int(row["root_index"]), int(row["source_index"]))
        for row in sorted(
            mapping_gate_rows,
            key=lambda r: (
                abs(float(r["protein_mapping"]["common_res_ratio"]) - 0.80),
                int(r["root_index"]),
                int(r["source_index"]),
            ),
        )[: min(16, len(mapping_gate_rows))]
    }
    for row in rows:
        buckets: list[str] = [f"DATASET:{row['dataset']}"]
        buckets.append(f"DOCKING_CAPABILITY:{row.get('docking_capability', '')}")
        buckets.append(f"PROTEIN_INPUT_STATE:{row.get('protein_input_state', '')}")
        decision = str(row.get("ligand_decision_status", ""))
        if decision:
            buckets.append(f"LIGAND_DECISION:{decision}")
        if bool(row.get("repair11_explicit_provenance")):
            buckets.append("APOBIND:REPAIR11_EXPLICIT_PROVENANCE")
        actions = int(row["torsion"]["action_count"])
        if actions == 0:
            buckets.append("TORSION:0")
        elif actions == 1:
            buckets.append("TORSION:1")
        elif actions <= 5:
            buckets.append("TORSION:2_5")
        else:
            buckets.append("TORSION:HIGH_6_PLUS")
        lig_n = float(row["ligand"]["heavy_atom_count"])
        if thresholds["ligand_q33"] is not None and lig_n <= thresholds["ligand_q33"]:
            buckets.append("LIGAND_SIZE:LOW_EMPIRICAL_TERTILE")
        elif thresholds["ligand_q67"] is not None and lig_n <= thresholds["ligand_q67"]:
            buckets.append("LIGAND_SIZE:MID_EMPIRICAL_TERTILE")
        else:
            buckets.append("LIGAND_SIZE:HIGH_EMPIRICAL_TERTILE")
        prot_n = float(row["protein"]["input_residue_count"])
        if thresholds["protein_q33"] is not None and prot_n <= thresholds["protein_q33"]:
            buckets.append("PROTEIN_SIZE:LOW_EMPIRICAL_TERTILE")
        elif thresholds["protein_q67"] is not None and prot_n <= thresholds["protein_q67"]:
            buckets.append("PROTEIN_SIZE:MID_EMPIRICAL_TERTILE")
        else:
            buckets.append("PROTEIN_SIZE:HIGH_EMPIRICAL_TERTILE")
        if int(row["protein"]["input_chain_count"]) > 1:
            buckets.append("PROTEIN:MULTICHAIN")
        else:
            buckets.append("PROTEIN:SINGLE_CHAIN")
        methods = {
            str(item.get("mapping_method", ""))
            for item in row["protein_mapping"].get("chain_scores", [])
        }
        if "sequence_alignment_injective_assignment" in methods:
            buckets.append("MAPPING:SEQUENCE_HUNGARIAN")
        if "exact" in methods:
            buckets.append("MAPPING:EXACT_CHAIN")
        if any("partial" in method for method in methods):
            buckets.append("MAPPING:PARTIAL_EXACT")
        if (int(row["root_index"]), int(row["source_index"])) in near_gate_keys:
            buckets.append("MAPPING:NEAR_CURRENT_0P80_GATE")
        chain_cov = [
            float(item["coverage"])
            for item in row["protein_mapping"].get("chain_scores", [])
            if item.get("coverage") is not None
        ]
        chain_id = [
            float(item["identity"])
            for item in row["protein_mapping"].get("chain_scores", [])
            if item.get("identity") is not None
        ]
        if (
            chain_cov
            and thresholds["chain_coverage_q10"] is not None
            and min(chain_cov) <= float(thresholds["chain_coverage_q10"])
        ):
            buckets.append("MAPPING:LOW_CHAIN_COVERAGE_EMPIRICAL_Q10")
        if (
            chain_id
            and thresholds["chain_identity_q10"] is not None
            and min(chain_id) <= float(thresholds["chain_identity_q10"])
        ):
            buckets.append("MAPPING:LOW_CHAIN_IDENTITY_EMPIRICAL_Q10")
        if int(row["protein"]["input_modified_residue_count"]) > 0:
            buckets.append("PROTEIN:MODIFIED_RESIDUE")
        if int(row["protein"]["input_altloc_residue_count"]) > 0:
            buckets.append("PROTEIN:ALTLOC")
        if int(row["protein"]["input_frame_feasible_count"]) < int(
            row["protein"]["input_ca_residue_count"]
        ):
            buckets.append("PROTEIN:MISSING_BACKBONE_FRAME")
        if int(row["protein"]["input_chi_feasible_residue_count"]) == 0:
            buckets.append("PROTEIN:NO_CHI_FEASIBILITY")
        input_peptide = row["peptide"]["input"]
        if int(input_peptide.get("sequence_gap_n", 0)) > 0:
            buckets.append("PROTEIN:SEQUENCE_GAP")
        if int(input_peptide.get("missing_c_or_n_n", 0)) > 0:
            buckets.append("PROTEIN:MISSING_C_OR_N")
        if any(
            int(
                ((row["peptide"].get(role) or {}).get("distance_stats", {})).get(
                    "fracture_n", 0
                )
            )
            > 0
            for role in ("input", "holo_target")
        ):
            buckets.append("PROTEIN:PEPTIDE_BASELINE_FRACTURE")
        if int(row["protein"]["input_residue_count"]) >= ESM_DEFAULT_CHUNK_LEN:
            buckets.append("ESM:MULTI_CHUNK")
        elif abs(
            int(row["protein"]["input_residue_count"]) - ESM_DEFAULT_CHUNK_LEN
        ) <= 64:
            buckets.append("ESM:NEAR_CHUNK_BOUNDARY")
        cost = float(
            row["ligand"]["heavy_atom_count"] + row["protein"]["input_atom_count"]
        )
        if thresholds["cost_q90"] is not None and cost >= thresholds["cost_q90"]:
            buckets.append("BUILD_COST:HIGH_EMPIRICAL_P90")
        if row["raw_sample_id"] in legacy_blacklist:
            buckets.append("LEGACY_BLACKLIST:KNOWN_ID")
        if bool(row.get("would_fail_current_pt_builder")):
            buckets.append("PT:WOULD_FAIL_CURRENT_BUILDER")
            for reason in row.get("would_fail_current_pt_builder_reasons", []):
                buckets.append(f"PT_BLOCKER:{reason}")
        row["mixed_smoke_bucket_memberships"] = sorted(set(buckets))
    return thresholds


def _select_mixed_smoke(
    rows: list[dict[str, Any]],
    smoke_size: int,
    *,
    select_known_blockers: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    candidate_rows = [
        row
        for row in rows
        if row.get("audit_status") == "PASS"
        and bool(row.get("would_fail_current_pt_builder"))
        == bool(select_known_blockers)
    ]
    size = max(1, min(int(smoke_size), len(candidate_rows))) if candidate_rows else 0
    bucket_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        for bucket in row.get("mixed_smoke_bucket_memberships", []):
            bucket_to_rows[str(bucket)].append(row)
    priority_prefixes = [
        "DATASET:",
        "DOCKING_CAPABILITY:",
        "PROTEIN_INPUT_STATE:",
        "LIGAND_DECISION:",
        "APOBIND:REPAIR11",
        "TORSION:",
        "LIGAND_SIZE:",
        "PROTEIN_SIZE:",
        "PROTEIN:MULTICHAIN",
        "MAPPING:SEQUENCE",
        "MAPPING:NEAR",
        "MAPPING:LOW_",
        "PROTEIN:MODIFIED",
        "PROTEIN:ALTLOC",
        "PROTEIN:MISSING",
        "PROTEIN:PEPTIDE_BASELINE_FRACTURE",
        "PROTEIN:SEQUENCE_GAP",
        "ESM:",
        "BUILD_COST:",
        "LEGACY_BLACKLIST:",
        "PT:WOULD_FAIL",
        "PT_BLOCKER:",
    ]
    buckets = sorted(bucket_to_rows)
    ordered_buckets = sorted(
        buckets,
        key=lambda bucket: (
            next(
                (i for i, prefix in enumerate(priority_prefixes) if bucket.startswith(prefix)),
                len(priority_prefixes),
            ),
            bucket,
        ),
    )
    selected: list[dict[str, Any]] = []
    selected_ids: set[tuple[int, int]] = set()
    bucket_status: dict[str, str] = {}
    for bucket in ordered_buckets:
        if len(selected) >= size:
            break
        candidates = sorted(
            bucket_to_rows[bucket],
            key=lambda row: (int(row["root_index"]), int(row["source_index"])),
        )
        chosen = next(
            (
                row
                for row in candidates
                if (int(row["root_index"]), int(row["source_index"])) not in selected_ids
            ),
            None,
        )
        if chosen is None:
            bucket_status[bucket] = "COVERED_BY_ALREADY_SELECTED_SAMPLE"
            continue
        selected.append(chosen)
        selected_ids.add((int(chosen["root_index"]), int(chosen["source_index"])))
        bucket_status[bucket] = "SELECTED"

    if len(selected) < size:
        remaining = [
            row
            for row in candidate_rows
            if (int(row["root_index"]), int(row["source_index"])) not in selected_ids
        ]
        remaining.sort(
            key=lambda row: hashlib.sha256(
                (
                    str(row.get("sample_uid", ""))
                    + "|"
                    + str(row.get("raw_sample_id", ""))
                ).encode("utf-8")
            ).hexdigest()
        )
        for row in remaining[: size - len(selected)]:
            selected.append(row)
            selected_ids.add((int(row["root_index"]), int(row["source_index"])))
    selected.sort(key=lambda row: (int(row["root_index"]), int(row["source_index"])))
    manifest = [
        {
            "dataset": row["dataset"],
            "release": row["release"],
            "raw_sample_id": row["raw_sample_id"],
            "sample_uid": row["sample_uid"],
            "root_build_uid": row["root_build_uid"],
            "root_index": row["root_index"],
            "source_index": row["source_index"],
            "smoke_role": (
                "NEGATIVE_FAIL_CLOSED_CONTROL"
                if select_known_blockers
                else "POSITIVE_PT_BUILD_CANDIDATE"
            ),
            "preflight_pt_builder_admission": (
                "KNOWN_LIGHTWEIGHT_BLOCKER"
                if select_known_blockers
                else "NO_LIGHTWEIGHT_BLOCKER_PROVEN"
            ),
            "would_fail_current_pt_builder": bool(
                row.get("would_fail_current_pt_builder")
            ),
            "would_fail_current_pt_builder_reasons": list(
                row.get("would_fail_current_pt_builder_reasons", [])
            ),
            "bucket_memberships": row.get("mixed_smoke_bucket_memberships", []),
        }
        for row in selected
    ]
    return manifest, bucket_status


def _flatten_sample_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dataset": row.get("dataset"),
        "release": row.get("release"),
        "raw_sample_id": row.get("raw_sample_id"),
        "sample_uid": row.get("sample_uid"),
        "audit_status": row.get("audit_status"),
        "audit_reason": row.get("audit_reason"),
        "would_fail_current_pt_builder": row.get("would_fail_current_pt_builder"),
        "ligand_decision_status": row.get("ligand_decision_status"),
        "ligand_heavy_atoms": row.get("ligand", {}).get("heavy_atom_count"),
        "torsion_actions": row.get("torsion", {}).get("action_count"),
        "protein_input_state": row.get("protein_input_state"),
        "docking_capability": row.get("docking_capability"),
        "protein_residues": row.get("protein", {}).get("input_residue_count"),
        "protein_atoms": row.get("protein", {}).get("input_atom_count"),
        "protein_chains": row.get("protein", {}).get("input_chain_count"),
        "mapping_common_res_ratio": row.get("protein_mapping", {}).get("common_res_ratio"),
        "mapping_is_injective": row.get("protein_mapping", {}).get("mapping_is_injective"),
        "input_altloc_residues": row.get("protein", {}).get("input_altloc_residue_count"),
        "input_modified_residues": row.get("protein", {}).get("input_modified_residue_count"),
        "input_frame_feasible": row.get("protein", {}).get("input_frame_feasible_count"),
        "input_chi_feasible_slots": row.get("protein", {}).get("input_chi_feasible_slot_count"),
        "peptide_sequence_gaps": row.get("peptide", {}).get("input", {}).get("sequence_gap_n"),
        "peptide_missing_c_or_n": row.get("peptide", {}).get("input", {}).get("missing_c_or_n_n"),
        "buckets": ";".join(row.get("mixed_smoke_bucket_memberships", [])),
    }


def _read_legacy_blacklist(paths: Sequence[str | Path]) -> set[str]:
    out: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        for line in path.read_text(errors="ignore").splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            out.add(value.split()[0])
    return out


def audit_aidocking_v2_pt_preflight(
    *,
    aidocking_roots: Sequence[str | Path],
    output_dir: str | Path,
    workers: int = 24,
    sample_timeout_sec: float = 300.0,
    supervisor_poll_sec: float = 1.0,
    terminate_grace_sec: float = 5.0,
    max_tasks_per_worker: int = 250,
    progress_every: int = 100,
    smoke_size: int = 64,
    sample_limit_per_root: int = 0,
    legacy_blacklist_files: Sequence[str | Path] = (),
    allowed_output_root: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only AIDocking inventory for PT-V2 mixed-smoke preparation."""

    for variable in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"

    kwargs: dict[str, Any] = {}
    if allowed_output_root is not None:
        kwargs["allowed_root"] = allowed_output_root
    out = require_audit_output_path(output_dir, **kwargs)
    roots = [Path(root).expanduser().resolve() for root in aidocking_roots]
    if not roots:
        raise ValueError("PREFLIGHT_REQUIRES_AT_LEAST_ONE_AIDOCKING_ROOT")
    if len(roots) != len(set(roots)):
        raise ValueError("PREFLIGHT_DUPLICATE_AIDOCKING_ROOT")
    if int(sample_limit_per_root) < 0:
        raise ValueError("PREFLIGHT_SAMPLE_LIMIT_PER_ROOT_MUST_BE_NONNEGATIVE")
    execution_scope = (
        "FULL_INVENTORY"
        if int(sample_limit_per_root) == 0
        else "DETERMINISTIC_PREFIX_EXECUTION_SMOKE"
    )
    if any(root == out or str(out).startswith(str(root) + os.sep) for root in roots):
        raise ValueError("PREFLIGHT_OUTPUT_OVERLAPS_AIDOCKING_ROOT")

    run_config = {
        "contract": PREFLIGHT_CONTRACT,
        "scope": PREFLIGHT_SCOPE,
        "execution_scope": execution_scope,
        "aidocking_roots": [str(root) for root in roots],
        "workers": int(workers),
        "sample_timeout_sec": float(sample_timeout_sec),
        "supervisor_poll_sec": float(supervisor_poll_sec),
        "terminate_grace_sec": float(terminate_grace_sec),
        "max_tasks_per_worker": int(max_tasks_per_worker),
        "progress_every": int(progress_every),
        "smoke_size": int(smoke_size),
        "sample_limit_per_root": int(sample_limit_per_root),
        "legacy_blacklist_files": [str(Path(p).expanduser().resolve()) for p in legacy_blacklist_files],
        "full_preflight_boundary": (
            "NO_CANONICAL_SEED_NO_REACHABILITY_NO_STABLE_CORE_MOTION_"
            "NO_FRAME_CHI_ENDPOINT_NO_ORACLE_REPLAY"
        ),
    }
    _write_json(out / "run_config.json", run_config)
    _write_json(
        out / "software_versions.json",
        {
            **runtime_versions(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "rdkit": str(rdBase.rdkitVersion),
        },
    )

    root_records: list[dict[str, Any]] = []
    tasks: list[tuple[str, dict[str, Any]]] = []
    root_hash_before: dict[str, str] = {}
    for root_index, root in enumerate(roots):
        manifest_path = root / "root_manifest.json"
        before = sha256_file(manifest_path)
        root_hash_before[str(root)] = before
        # Root verification is fail-closed through explicit checks and
        # exceptions.  Some valid V3000 SCD/SED collections nevertheless emit
        # hundreds of thousands of repeated RDKit notices while every artifact
        # verifies successfully.  Suppress only the process-local diagnostic
        # stream for this verification call; no verifier result is weakened.
        with rdBase.BlockLogs():
            verification = verify_aidocking_v2_root(root)
        root_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        root_record = {
            "root_index": root_index,
            "root": str(root),
            "root_manifest_path": str(manifest_path),
            "root_manifest_sha256_before": before,
            "root_build_uid": str(root_manifest["root_build_uid"]),
            "sample_manifest_sha256": str(root_manifest["sample_manifest_sha256"]),
            "dataset": str(root_manifest["dataset"]),
            "release": str(root_manifest["release"]),
            "n_published": int(root_manifest["n_published"]),
            "n_selected": int(root_manifest["n_selected"]),
            **verification,
        }
        root_records.append(root_record)
        source_rows = list(root_manifest["samples"])
        if int(sample_limit_per_root) > 0:
            source_rows = source_rows[: int(sample_limit_per_root)]
        root_record["audit_sample_count"] = len(source_rows)
        root_record["audit_inventory_complete"] = bool(
            len(source_rows) == len(root_manifest["samples"])
        )
        for source_index, row in enumerate(source_rows):
            task_id = f"{root_index}:{source_index}:{row['raw_sample_id']}"
            tasks.append(
                (
                    task_id,
                    {
                        "root": str(root),
                        "root_index": root_index,
                        "source_index": source_index,
                        "dataset": str(root_manifest["dataset"]),
                        "release": str(root_manifest["release"]),
                        "root_build_uid": str(root_manifest["root_build_uid"]),
                        "root_manifest_sha256": before,
                        "root_row": row,
                    },
                )
            )
    _write_json(out / "root_verification.json", {"roots": root_records})

    envelopes, supervisor = run_bounded_tasks(
        tasks,
        worker_callable=_audit_sample_worker,
        workers=workers,
        sample_timeout_sec=sample_timeout_sec,
        supervisor_poll_sec=supervisor_poll_sec,
        terminate_grace_sec=terminate_grace_sec,
        max_tasks_per_worker=max_tasks_per_worker,
        progress_every=progress_every,
        progress_label="PT_PREFLIGHT",
    )

    sample_rows: list[dict[str, Any]] = []
    ligand_mapping_rows: list[dict[str, Any]] = []
    torsion_rows: list[dict[str, Any]] = []
    protein_mapping_rows: list[dict[str, Any]] = []
    peptide_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    task_lookup = {task_id: payload for task_id, payload in tasks}
    for task_id, payload in tasks:
        envelope = envelopes[task_id]
        if envelope.get("status") == "OK":
            value = dict(envelope["value"])
            sample_rows.append(dict(value["sample"]))
            ligand_mapping_rows.append(dict(value["ligand_mapping"]))
            torsion_rows.append(dict(value["torsion"]))
            protein_mapping_rows.append(dict(value["protein_mapping"]))
            peptide_rows.append(dict(value["peptide"]))
            telemetry_rows.append(dict(value["telemetry"]))
            continue
        base = task_lookup[task_id]
        root_row = dict(base["root_row"])
        reason = f"{envelope.get('error_type', 'RuntimeError')}:{envelope.get('error', '')}"
        failed = {
            "dataset": str(base["dataset"]),
            "release": str(base["release"]),
            "root_build_uid": str(base["root_build_uid"]),
            "root_manifest_sha256": str(base["root_manifest_sha256"]),
            "root_index": int(base["root_index"]),
            "source_index": int(base["source_index"]),
            "raw_sample_id": str(root_row.get("raw_sample_id", "")),
            "sample_uid": str(root_row.get("sample_uid", "")),
            "sample_directory": str(root_row.get("sample_directory", "")),
            "audit_status": "FAIL",
            "audit_reason": reason,
            "would_fail_current_pt_builder": True,
            "would_fail_current_pt_builder_reasons": ["PREFLIGHT_SAMPLE_AUDIT_FAILED"],
            "ligand": {},
            "torsion": {},
            "protein": {},
            "protein_mapping": {},
            "peptide": {},
            "mixed_smoke_bucket_memberships": [],
        }
        sample_rows.append(failed)
        failure_rows.append(failed)

    sample_rows.sort(key=lambda row: (int(row["root_index"]), int(row["source_index"])))
    legacy_blacklist = _read_legacy_blacklist(legacy_blacklist_files)
    pass_rows = [row for row in sample_rows if row["audit_status"] == "PASS"]
    thresholds = _assign_buckets(pass_rows, legacy_blacklist)
    mixed_manifest, bucket_status = _select_mixed_smoke(pass_rows, smoke_size)
    negative_control_manifest, negative_control_bucket_status = _select_mixed_smoke(
        pass_rows,
        smoke_size,
        select_known_blockers=True,
    )

    # The input roots are immutable. Detect any concurrent mutation before
    # declaring evidence complete.
    for record in root_records:
        root = Path(record["root"])
        after = sha256_file(root / "root_manifest.json")
        record["root_manifest_sha256_after"] = after
        record["root_manifest_unchanged"] = bool(
            after == record["root_manifest_sha256_before"]
        )
        if not record["root_manifest_unchanged"]:
            _write_json(out / "root_verification.json", {"roots": root_records})
            raise RuntimeError(f"PREFLIGHT_AIDOCKING_ROOT_CHANGED_DURING_AUDIT:{root}")
    _write_json(out / "root_verification.json", {"roots": root_records})

    _write_jsonl(out / "sample_audit.jsonl", sample_rows)
    _write_jsonl(out / "ligand_mapping_audit.jsonl", ligand_mapping_rows)
    _write_jsonl(out / "torsion_topology_audit.jsonl", torsion_rows)
    _write_jsonl(out / "protein_mapping_audit.jsonl", protein_mapping_rows)
    _write_jsonl(out / "peptide_baseline_audit.jsonl", peptide_rows)
    _write_jsonl(out / "mixed_smoke_manifest.jsonl", mixed_manifest)
    _write_jsonl(
        out / "mixed_smoke_negative_controls.jsonl",
        negative_control_manifest,
    )
    _write_jsonl(out / "sample_telemetry.jsonl", telemetry_rows)
    _write_jsonl(out / "failures.jsonl", failure_rows)

    flat_rows = [_flatten_sample_row(row) for row in sample_rows]
    tsv_path = out / "sample_audit.tsv"
    if flat_rows:
        fieldnames = list(flat_rows[0])
        tmp = tsv_path.with_name(f".{tsv_path.name}.{uuid.uuid4().hex}.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(flat_rows)
        os.replace(tmp, tsv_path)
    else:
        _atomic_write(tsv_path, b"")

    reason_counts = Counter(
        reason
        for row in sample_rows
        for reason in row.get("would_fail_current_pt_builder_reasons", [])
    )
    bucket_counts = Counter(
        bucket for row in pass_rows for bucket in row.get("mixed_smoke_bucket_memberships", [])
    )
    mapping_available_rows = [
        row
        for row in pass_rows
        if row.get("docking_capability") == "FLEXIBLE_APO_TO_HOLO"
        and row.get("protein_mapping", {}).get("available") is True
        and row.get("protein_mapping", {}).get("common_res_ratio") is not None
    ]
    mapping_common_res_ratios = [
        float(row["protein_mapping"]["common_res_ratio"])
        for row in mapping_available_rows
    ]
    audit_inventory_complete = all(
        bool(record.get("audit_inventory_complete")) for record in root_records
    )
    known_builder_blockers = any(
        bool(row.get("would_fail_current_pt_builder")) for row in pass_rows
    )
    empty_expected_buckets = [
        bucket
        for bucket in (
            "DATASET:apo2mol",
            "DATASET:apobind",
            "DOCKING_CAPABILITY:FLEXIBLE_APO_TO_HOLO",
            "DOCKING_CAPABILITY:RIGID_HOLO_RECEPTOR",
            "PROTEIN_INPUT_STATE:APO",
            "PROTEIN_INPUT_STATE:HOLO",
            "LIGAND_DECISION:RAW_PRESERVED_STRICT_VALID",
            "LIGAND_DECISION:CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED",
            "LIGAND_DECISION:CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED",
            "APOBIND:REPAIR11_EXPLICIT_PROVENANCE",
            "TORSION:0",
            "TORSION:1",
            "TORSION:2_5",
            "TORSION:HIGH_6_PLUS",
            "PROTEIN:MULTICHAIN",
            "MAPPING:SEQUENCE_HUNGARIAN",
            "PROTEIN:MODIFIED_RESIDUE",
            "PROTEIN:ALTLOC",
            "PROTEIN:MISSING_BACKBONE_FRAME",
            "PROTEIN:PEPTIDE_BASELINE_FRACTURE",
            "ESM:MULTI_CHUNK",
            "LEGACY_BLACKLIST:KNOWN_ID",
        )
        if bucket_counts.get(bucket, 0) == 0
    ]
    summary = {
        "contract": PREFLIGHT_CONTRACT,
        "scope": PREFLIGHT_SCOPE,
        "execution_scope": execution_scope,
        "status": (
            "FAIL"
            if failure_rows
            else (
                (
                    "PASS_FOR_EXECUTION_SMOKE_WITH_KNOWN_PT_BLOCKERS"
                    if known_builder_blockers
                    else "PASS_FOR_EXECUTION_SMOKE"
                )
                if not audit_inventory_complete
                else (
                    "BLOCKED_FOR_FULL_PT"
                    if known_builder_blockers
                    else "PASS_FOR_MIXED_PT_SMOKE"
                )
            )
        ),
        "audit_inventory_complete": audit_inventory_complete,
        "sample_limit_per_root": int(sample_limit_per_root),
        "full_pt_gate_status": (
            "NOT_EVALUATED_SUBSET_EXECUTION_SMOKE"
            if not audit_inventory_complete
            else (
                "BLOCKED"
                if failure_rows or known_builder_blockers
                else "READY_FOR_MIXED_PT_SMOKE_ONLY"
            )
        ),
        "root_count": len(roots),
        "sample_count": len(sample_rows),
        "sample_pass_count": len(pass_rows),
        "sample_fail_count": len(failure_rows),
        "would_fail_current_pt_builder_count": int(
            sum(bool(row.get("would_fail_current_pt_builder")) for row in pass_rows)
        ),
        "would_fail_reason_counts": dict(sorted(reason_counts.items())),
        "builder_compatibility_interpretation": (
            "TRUE_MEANS_A_LIGHTWEIGHT_PREFLIGHT_BLOCKER_WAS_PROVEN;"
            "FALSE_DOES_NOT_PROVE_PT_BUILD_READINESS_UNTIL_MIXED_SMOKE"
        ),
        "dataset_counts": dict(sorted(Counter(row["dataset"] for row in pass_rows).items())),
        "ligand_decision_counts": dict(
            sorted(Counter(row.get("ligand_decision_status", "") for row in pass_rows).items())
        ),
        "torsion_action_count": {
            "min": min((int(row["torsion"]["action_count"]) for row in pass_rows), default=None),
            "median": _quantile([float(row["torsion"]["action_count"]) for row in pass_rows], 0.5),
            "p90": _quantile([float(row["torsion"]["action_count"]) for row in pass_rows], 0.9),
            "max": max((int(row["torsion"]["action_count"]) for row in pass_rows), default=None),
        },
        "mapping_common_res_ratio": {
            "available_flexible_sample_count": len(mapping_available_rows),
            "min": min(mapping_common_res_ratios, default=None),
            "median": _quantile(mapping_common_res_ratios, 0.5),
            "p10": _quantile(mapping_common_res_ratios, 0.1),
        },
        "empirical_bucket_thresholds": thresholds,
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "source_bucket_empty": sorted(empty_expected_buckets),
        "source_bucket_empty_scope": (
            "FULL_INVENTORY"
            if audit_inventory_complete
            else "AUDITED_SUBSET_ONLY"
        ),
        "mixed_smoke_selected_count": len(mixed_manifest),
        "mixed_smoke_eligible_pool_count": int(
            sum(not bool(row.get("would_fail_current_pt_builder")) for row in pass_rows)
        ),
        "mixed_smoke_bucket_status": bucket_status,
        "mixed_smoke_negative_control_selected_count": len(
            negative_control_manifest
        ),
        "mixed_smoke_negative_control_pool_count": int(
            sum(bool(row.get("would_fail_current_pt_builder")) for row in pass_rows)
        ),
        "mixed_smoke_negative_control_bucket_status": (
            negative_control_bucket_status
        ),
        "scientific_boundary": {
            "full_preflight": "LIGHTWEIGHT_INVENTORY_ONLY",
            "mixed_smoke": (
                "CANONICAL_SEED_TARGET_XYZ_PT_CANONICAL_MAPPING_TORSION_REPLAY_"
                "PROTEIN_ENDPOINT_TARGET_ALIGNMENT_GAUGE_FRAME_CHI_ORACLE_STATIC_FORWARD"
            ),
            "full_pt_after": "FULL_SCIENTIFIC_TAIL_DISTRIBUTIONS",
        },
    }
    _write_json(out / "summary.json", summary)
    _write_json(
        out / "execution_summary.json",
        {
            "contract": PREFLIGHT_CONTRACT,
            "workers_requested": int(workers),
            "supervisor": supervisor,
            "telemetry_file": "sample_telemetry.jsonl",
            "deterministic_semantic_outputs_exclude_execution_telemetry": True,
        },
    )

    semantic_files = [
        "root_verification.json",
        "sample_audit.jsonl",
        "sample_audit.tsv",
        "ligand_mapping_audit.jsonl",
        "torsion_topology_audit.jsonl",
        "protein_mapping_audit.jsonl",
        "peptide_baseline_audit.jsonl",
        "mixed_smoke_manifest.jsonl",
        "mixed_smoke_negative_controls.jsonl",
        "failures.jsonl",
        "summary.json",
    ]
    file_hashes = {name: sha256_file(out / name) for name in semantic_files}
    evidence = {
        "contract": PREFLIGHT_CONTRACT,
        "semantic_file_sha256": file_hashes,
        "deterministic_content_tree_sha256": sha256_bytes(
            canonical_json_bytes(file_hashes)
        ),
        "telemetry_excluded_from_deterministic_content_hash": [
            "sample_telemetry.jsonl",
            "execution_summary.json",
            "run.log",
            "run_config.json",
            "software_versions.json",
        ],
    }
    _write_json(out / "evidence_hashes.json", evidence)
    _atomic_write(
        out / "run.log",
        (
            f"contract={PREFLIGHT_CONTRACT}\n"
            f"status={summary['status']}\n"
            f"samples={len(sample_rows)} pass={len(pass_rows)} fail={len(failure_rows)}\n"
            f"would_fail_current_pt_builder={summary['would_fail_current_pt_builder_count']}\n"
            f"mixed_smoke_positive={len(mixed_manifest)} "
            f"negative_controls={len(negative_control_manifest)}\n"
            f"deterministic_content_tree_sha256={evidence['deterministic_content_tree_sha256']}\n"
        ).encode("utf-8"),
    )
    return {**summary, **evidence}
