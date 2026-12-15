from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import hashlib
import math
import os
import torch

from .cache_dataset import CacheGraph
from .static_endpoint_contract import select_static_ligand_endpoint, select_static_residue_endpoint


def _cat_with_offset(edge_index: torch.Tensor, offset: int) -> torch.Tensor:
    if edge_index.numel() == 0:
        return edge_index.new_zeros((2, 0))
    return edge_index + offset


def _move_to_device(x: Any, device: torch.device) -> Any:
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, list):
        return [_move_to_device(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(_move_to_device(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _move_to_device(v, device) for k, v in x.items()}
    return x


def _fix_1d(x: Any, length: int, *, dtype: torch.dtype, fill_value: float = 0.0) -> torch.Tensor:
    if length <= 0:
        return torch.zeros((0,), dtype=dtype)
    if torch.is_tensor(x):
        t = x.to(dtype).view(-1)
    else:
        try:
            t = torch.as_tensor(x, dtype=dtype).view(-1)
        except Exception:
            t = torch.zeros((0,), dtype=dtype)
    if int(t.numel()) == length:
        return t
    if int(t.numel()) > length:
        return t[:length]
    pad = torch.full((length - int(t.numel()),), fill_value, dtype=dtype)
    return torch.cat([t, pad], dim=0)


def _fix_2d_lastdim(x: Any, last_dim: int, *, dtype: torch.dtype) -> torch.Tensor:
    if last_dim < 0:
        last_dim = 0
    if torch.is_tensor(x):
        t = x.to(dtype)
    else:
        try:
            t = torch.as_tensor(x, dtype=dtype)
        except Exception:
            t = torch.zeros((0, last_dim), dtype=dtype)
    if t.numel() == 0:
        return torch.zeros((0, last_dim), dtype=dtype)
    if t.ndim == 1:
        if last_dim == 0:
            return torch.zeros((0, 0), dtype=dtype)
        if int(t.numel()) % int(last_dim) == 0:
            return t.reshape(-1, last_dim)
        return torch.zeros((0, last_dim), dtype=dtype)
    if t.ndim != 2:
        return torch.zeros((0, last_dim), dtype=dtype)
    if int(t.shape[-1]) == int(last_dim):
        return t
    if last_dim == 0:
        return torch.zeros((int(t.shape[0]), 0), dtype=dtype)
    flat = t.reshape(-1)
    if int(flat.numel()) % int(last_dim) == 0:
        return flat.reshape(-1, last_dim)
    return torch.zeros((0, last_dim), dtype=dtype)


def _fix_edge_index_2col(x: Any) -> torch.Tensor:
    if torch.is_tensor(x):
        t = x.to(torch.long)
    else:
        try:
            t = torch.as_tensor(x, dtype=torch.long)
        except Exception:
            return torch.zeros((0, 2), dtype=torch.long)
    if t.numel() == 0:
        return torch.zeros((0, 2), dtype=torch.long)
    if t.ndim == 2 and int(t.shape[-1]) == 2:
        return t.reshape(-1, 2)
    if t.ndim == 2 and int(t.shape[0]) == 2:
        return t.t().contiguous().reshape(-1, 2)
    if int(t.numel()) % 2 != 0:
        return torch.zeros((0, 2), dtype=torch.long)
    return t.reshape(-1, 2)


def _offset_nonnegative(x: torch.Tensor, offset: int) -> torch.Tensor:
    if x.numel() == 0 or offset == 0:
        return x
    y = x.clone()
    m = y >= 0
    if bool(m.any()):
        y[m] += int(offset)
    return y


def _build_ptr_from_group_cid(group_cid: torch.Tensor, n_group: int, offset: int = 0) -> torch.Tensor:
    if n_group <= 0:
        return torch.zeros((1,), dtype=torch.long) + int(offset)
    ptr = torch.zeros((n_group + 1,), dtype=torch.long)
    if group_cid.numel() > 0:
        cid = group_cid.to(torch.long).view(-1)
        valid = (cid >= 0) & (cid < n_group)
        if bool(valid.any()):
            cnt = torch.bincount(cid[valid], minlength=n_group)
            ptr[1:] = torch.cumsum(cnt, dim=0)
    return ptr + int(offset)


def _get_qc_float(it: CacheGraph, key: str, default: float = 0.0) -> float:
    try:
        v = it.qc.get(key, default)
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _sha1_tensor(x: torch.Tensor) -> str:
    arr = x.detach().cpu().contiguous().numpy()
    h = hashlib.sha1()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _normalize_long_2d(x: Any, width: int) -> torch.Tensor:
    if torch.is_tensor(x):
        t = x.to(torch.long)
    else:
        try:
            t = torch.as_tensor(x, dtype=torch.long)
        except Exception:
            return torch.zeros((0, width), dtype=torch.long)
    if t.numel() == 0:
        return torch.zeros((0, width), dtype=torch.long)
    if t.ndim == 2 and int(t.shape[-1]) == width:
        return t.reshape(-1, width)
    if t.ndim == 2 and int(t.shape[0]) == width:
        return t.t().contiguous().reshape(-1, width)
    if int(t.numel()) % width != 0:
        return torch.zeros((0, width), dtype=torch.long)
    return t.reshape(-1, width)


def _normalize_sidecar_text(value: Any, default: str = "") -> str:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8", errors="strict")
        except Exception:
            return str(default)
    if isinstance(value, str):
        text = value.strip()
        return text if text else str(default)
    return str(default)


def _normalize_rdkit_sidecar(graph: Dict[str, Any], local_rot: torch.Tensor, local_quad: torch.Tensor | None = None) -> Dict[str, Any]:
    T = int(local_rot.shape[0])
    local_rot_t = _normalize_long_2d(local_rot, 2)
    if local_quad is None:
        local_quad_t = _normalize_long_2d(graph.get("torsion_dihedral_quads", None), 4)
    else:
        local_quad_t = _normalize_long_2d(local_quad, 4)
    if int(local_quad_t.shape[0]) != T:
        local_quad_t = torch.full((T, 4), -1, dtype=torch.long)

    sidecar_rot_t = _normalize_long_2d(graph.get("sidecar_rotatable_bonds", None), 2)
    sidecar_quad_raw = graph.get("sidecar_torsion_dihedral_quads", None)
    sidecar_quad_present = ("sidecar_torsion_dihedral_quads" in graph) and (sidecar_quad_raw is not None)
    sidecar_quad_t = _normalize_long_2d(sidecar_quad_raw, 4)

    rot_alignment_ok = bool(int(sidecar_rot_t.shape[0]) == T and torch.equal(sidecar_rot_t, local_rot_t))
    quad_alignment_ok = True
    if sidecar_quad_present:
        quad_alignment_ok = bool(int(sidecar_quad_t.shape[0]) == T and torch.equal(sidecar_quad_t, local_quad_t))

    schema_ok = True
    schema_raw = graph.get("sidecar_schema", None)
    if isinstance(schema_raw, bytes):
        try:
            schema_raw = schema_raw.decode("utf-8", errors="ignore")
        except Exception:
            schema_raw = ""
    if isinstance(schema_raw, str) and schema_raw.strip():
        schema_text = schema_raw.strip()
        schema_ok = ("rotatable_bonds" in schema_text) and ("torsion_dihedral_quads" in schema_text)

    rot_sha_ok = True
    rot_sha_raw = graph.get("sidecar_rotatable_bonds_sha1", None)
    if isinstance(rot_sha_raw, bytes):
        try:
            rot_sha_raw = rot_sha_raw.decode("utf-8", errors="ignore")
        except Exception:
            rot_sha_raw = ""
    if isinstance(rot_sha_raw, str) and rot_sha_raw.strip():
        rot_sha_ok = (_sha1_tensor(local_rot_t) == rot_sha_raw.strip())

    quad_sha_ok = True
    quad_sha_raw = graph.get("sidecar_torsion_quads_sha1", None)
    if isinstance(quad_sha_raw, bytes):
        try:
            quad_sha_raw = quad_sha_raw.decode("utf-8", errors="ignore")
        except Exception:
            quad_sha_raw = ""
    if isinstance(quad_sha_raw, str) and quad_sha_raw.strip():
        quad_sha_ok = (_sha1_tensor(local_quad_t) == quad_sha_raw.strip())

    alignment_ok = bool(rot_alignment_ok and quad_alignment_ok and schema_ok and rot_sha_ok and quad_sha_ok)
    if T == 0:
        alignment_ok = True

    theta_crystal = _fix_1d(graph.get("sidecar_theta_crystal_rad", None), T, dtype=torch.float32, fill_value=0.0)
    theta_crystal_valid = _fix_1d(
        graph.get("sidecar_theta_crystal_valid", None),
        T,
        dtype=torch.uint8,
        fill_value=1 if T > 0 else 0,
    )
    theta_pool = _fix_2d_lastdim(graph.get("sidecar_theta_rdkit_pool_rad", None), T, dtype=torch.float32)
    K = int(theta_pool.shape[0])
    theta_valid = _fix_2d_lastdim(graph.get("sidecar_theta_valid_mask", None), T, dtype=torch.uint8)
    if int(theta_valid.shape[0]) != K:
        theta_valid = torch.zeros((K, T), dtype=torch.uint8)

    conf_weight = _fix_1d(graph.get("sidecar_conf_weight", None), K, dtype=torch.float32, fill_value=0.0)
    if K > 0 and float(conf_weight.sum().item()) <= 0.0:
        conf_weight = torch.full((K,), 1.0 / float(K), dtype=torch.float32)
    conf_energy = _fix_1d(graph.get("sidecar_conf_energy", None), K, dtype=torch.float32, fill_value=float("nan"))

    conf_source_raw = graph.get("sidecar_conf_source", None)
    if isinstance(conf_source_raw, list):
        conf_source = [str(x) for x in conf_source_raw[:K]]
        if len(conf_source) < K:
            conf_source.extend(["unknown"] * (K - len(conf_source)))
    else:
        conf_source = ["unknown"] * K

    version = _normalize_sidecar_text(
        graph.get("sidecar_rdkit_torsion_version", graph.get("sidecar_sidecar_version", None)),
        "legacy_unversioned",
    )
    crystal_convention = _normalize_sidecar_text(
        graph.get("sidecar_crystal_theta_convention", None),
        "legacy_unknown",
    )
    pool_convention = _normalize_sidecar_text(
        graph.get("sidecar_pool_theta_convention", None),
        "legacy_unknown",
    )

    return {
        "theta_crystal": theta_crystal,
        "theta_crystal_valid": theta_crystal_valid,
        "theta_pool": theta_pool,
        "theta_valid_mask": theta_valid,
        "conf_weight": conf_weight,
        "conf_energy": conf_energy,
        "conf_source": conf_source,
        "n_confs": K,
        "alignment_ok": alignment_ok,
        "alignment_rot_ok": rot_alignment_ok,
        "alignment_quad_ok": quad_alignment_ok,
        "alignment_schema_ok": schema_ok,
        "alignment_rot_sha_ok": rot_sha_ok,
        "alignment_quad_sha_ok": quad_sha_ok,
        "has_pool": bool(K > 0),
        "schema_rotatable_bonds": sidecar_rot_t,
        "schema_torsion_dihedral_quads": sidecar_quad_t if int(sidecar_quad_t.shape[0]) > 0 else torch.full((T, 4), -1, dtype=torch.long),
        "sidecar_version": version,
        "crystal_theta_convention": crystal_convention,
        "pool_theta_convention": pool_convention,
    }


@dataclass
class PackedBatch:
    complex_id: List[str]
    source_root_name: List[str]
    source_cache_root: List[str]
    affinity_pdb_id: List[str]
    affinity_raw_type: List[str]
    affinity_raw_value: List[str]
    affinity_label: torch.Tensor
    affinity_mask: torch.Tensor
    affinity_type_id: torch.Tensor
    affinity_type_class_id: torch.Tensor

    n_atom: torch.Tensor
    n_res: torch.Tensor
    n_anchor: torch.Tensor

    atom_batch: torch.Tensor
    res_batch: torch.Tensor
    anchor_batch: torch.Tensor

    lig_atom_feat: torch.Tensor
    prot_res_feat: torch.Tensor
    anchor_feat: torch.Tensor

    lig_atom_pos_seed: torch.Tensor
    # Static-only canonical ligand seed; empty when the canonical sidecar is not loaded.
    static_lig_atom_pos_seed: torch.Tensor
    static_lig_atom_seed_valid: torch.Tensor
    static_lig_atom_seed_energy: torch.Tensor
    static_lig_atom_seed_pool_index: torch.Tensor
    lig_atom_pos_proj: torch.Tensor
    lig_atom_pos_crystal: torch.Tensor

    proj_rmsd: torch.Tensor
    rigid_only_rmsd: torch.Tensor

    prot_res_pos: torch.Tensor
    anchor_pos: torch.Tensor

    lig_bond_edge_index: torch.Tensor
    lig_bond_edge_attr: torch.Tensor

    prot_res_edge_index: torch.Tensor
    prot_res_edge_attr: torch.Tensor
    prot_res_edge_type: torch.Tensor

    edge_anchor_res_index: torch.Tensor
    edge_anchor_res_weight: torch.Tensor

    sidecar_esm_res_emb: torch.Tensor
    sidecar_lig_vdw_radius: torch.Tensor
    sidecar_lig_partial_charge: torch.Tensor
    sidecar_lig_vdw_epsilon: torch.Tensor
    sidecar_lig_is_hbond_donor: torch.Tensor
    sidecar_lig_is_hbond_acceptor: torch.Tensor
    sidecar_lig_is_aromatic: torch.Tensor
    sidecar_lig_is_hydrophobe: torch.Tensor
    sidecar_lig_dir_ref: torch.Tensor
    sidecar_prot_site_pos: torch.Tensor
    sidecar_prot_site_dir: torch.Tensor
    sidecar_prot_site_type: torch.Tensor
    sidecar_prot_site_charge: torch.Tensor
    sidecar_prot_site_vdw_radius: torch.Tensor
    sidecar_prot_site_vdw_epsilon: torch.Tensor
    sidecar_prot_site_valid: torch.Tensor
    sidecar_site2res_index: torch.Tensor
    prot_site_batch: torch.Tensor

    sidecar_rdkit_theta_crystal: List[torch.Tensor]
    sidecar_rdkit_theta_crystal_valid: List[torch.Tensor]
    sidecar_rdkit_theta_pool: List[torch.Tensor]
    sidecar_rdkit_theta_valid_mask: List[torch.Tensor]
    sidecar_rdkit_conf_weight: List[torch.Tensor]
    sidecar_rdkit_conf_energy: List[torch.Tensor]
    sidecar_rdkit_conf_source: List[List[str]]
    sidecar_rdkit_version: List[str]
    sidecar_rdkit_crystal_theta_convention: List[str]
    sidecar_rdkit_pool_theta_convention: List[str]
    sidecar_rdkit_schema_rotatable_bonds: List[torch.Tensor]
    sidecar_rdkit_schema_torsion_dihedral_quads: List[torch.Tensor]
    sidecar_rdkit_n_confs: torch.Tensor
    sidecar_rdkit_alignment_ok: torch.Tensor
    sidecar_rdkit_has_pool: torch.Tensor

    rotatable_bonds: torch.Tensor
    torsion_group_index: torch.Tensor
    torsion_group_tid: torch.Tensor
    torsion_batch: torch.Tensor
    # Dihedral-defining quads aligned to rotatable_bonds; global atom indices, -1 rows are invalid.
    torsion_dihedral_quads: torch.Tensor

    # Protein atom static sidecar
    prot_atom_pos: torch.Tensor
    prot_atom_feat: torch.Tensor
    prot_atom_res_index: torch.Tensor
    prot_atom_bond_index: torch.Tensor
    prot_atom_bond_order: torch.Tensor
    prot_atom_is_backbone: torch.Tensor
    prot_atom_is_sidechain: torch.Tensor
    prot_atom_batch: torch.Tensor

    # Flexible protein sidecar (ground-truth / topology view)
    flex_atom_pos_gt: torch.Tensor
    flex_atom_parent_res_index: torch.Tensor
    flex_atom_res_index_local: torch.Tensor
    flex_atom_res_index_closure_local: torch.Tensor
    flex_atom_is_support_context: torch.Tensor
    flex_atom_bond_index: torch.Tensor
    flex_atom_bond_order: torch.Tensor
    flex_atom_batch: torch.Tensor

    chi_res_index: torch.Tensor
    chi_res_local_index: torch.Tensor
    chi_axis_bond_index: torch.Tensor
    chi_dihedral_quads: torch.Tensor
    chi_atom_index: torch.Tensor
    chi_atom_ptr: torch.Tensor
    chi_init_deg: torch.Tensor
    chi_valid: torch.Tensor
    chi_active_mask: torch.Tensor
    chi_core_mask: torch.Tensor
    chi_outer_mask: torch.Tensor
    chi_batch: torch.Tensor

    # Interaction sidecar (pair-level + instance-level)
    inter_pair_lig_atom_index: torch.Tensor
    inter_pair_res_index: torch.Tensor
    inter_pair_type_bits: torch.Tensor
    inter_pair_type_mask: torch.Tensor
    inter_pair_min_dist: torch.Tensor
    inter_pair_conf: torch.Tensor
    inter_pair_batch: torch.Tensor
    inter_inst_type_id: torch.Tensor
    inter_inst_res_index: torch.Tensor
    inter_inst_pair_index_flat: torch.Tensor
    inter_inst_pair_ptr: torch.Tensor
    inter_inst_distance: torch.Tensor
    inter_inst_angle: torch.Tensor
    inter_inst_angle2: torch.Tensor
    inter_inst_offset: torch.Tensor
    inter_inst_batch: torch.Tensor

    # CoFlowDock apo-to-holo sidecars.  Empty/default tensors are returned when
    # the cache was not built with scripts/build_coflowdock_apo2mol_cache.py.
    coflow_holo_res_pos: torch.Tensor
    coflow_holo_res_valid: torch.Tensor
    # Static-only strict copies. Existing CoFlow/dynamic consumers retain the
    # legacy fields above, avoiding a silent semantic change outside Trunk loss.
    coflow_static_holo_res_pos: torch.Tensor
    coflow_static_holo_res_valid: torch.Tensor
    # Explicit proof that Static holo residue endpoints are in the apo reference frame.
    coflow_holo_res_frame_contract_valid: torch.Tensor
    coflow_holo_res_endpoint_source_id: torch.Tensor
    coflow_holo_res_endpoint_source: List[str]
    coflow_holo_res_endpoint_schema: List[str]
    coflow_holo_res_endpoint_reason: List[str]
    coflow_res_frame_delta: torch.Tensor
    coflow_res_frame_disp: torch.Tensor
    coflow_stable_core_mask: torch.Tensor
    coflow_pocket_mask: torch.Tensor
    coflow_gate_mask: torch.Tensor
    coflow_moving_res_mask: torch.Tensor
    coflow_chi1_delta_deg: torch.Tensor
    coflow_chi1_valid: torch.Tensor
    coflow_chi_delta_deg: torch.Tensor
    coflow_chi_valid: torch.Tensor
    coflow_chi_harmonic_coeff: torch.Tensor
    coflow_res_frame_rotvec_delta: torch.Tensor
    coflow_res_frame_rot_angle_deg: torch.Tensor
    coflow_res_frame_valid: torch.Tensor
    coflow_res_frame_harmonic_coeff: torch.Tensor
    coflow_clash_gate_mask: torch.Tensor
    coflow_chi_gate_mask: torch.Tensor
    coflow_moving_gate_mask: torch.Tensor
    coflow_entrance_gate_mask: torch.Tensor
    coflow_loop_gate_mask: torch.Tensor
    coflow_block_candidate_mask: torch.Tensor
    coflow_hinge_candidate_mask: torch.Tensor
    coflow_apo_ligand_min_dist: torch.Tensor
    coflow_holo_ligand_min_dist: torch.Tensor
    coflow_case_type_id: torch.Tensor
    coflow_q_B0_to_B5: torch.Tensor
    coflow_ligand_center_B0_to_B5: torch.Tensor
    coflow_ligand_atom_pos_B0_to_B5: torch.Tensor
    coflow_ligand_torsion_B0_to_B5: torch.Tensor
    coflow_ligand_torsion_delta_deg: torch.Tensor
    coflow_ligand_torsion_valid: torch.Tensor
    coflow_ligand_holo_pos_apo: torch.Tensor
    coflow_protein_res_pos_B0_to_B5: torch.Tensor
    coflow_chi_B0_to_B5: torch.Tensor
    coflow_path_valid_mask_B0_to_B5: torch.Tensor

    # CoFlowDock v0.4 training-protocol masks/templates.
    coflow_qc_ok: torch.Tensor
    coflow_use_coflow_loss: torch.Tensor
    coflow_use_protein_frame_loss: torch.Tensor
    coflow_use_chi_loss: torch.Tensor
    coflow_use_ligand_endpoint_loss: torch.Tensor
    coflow_use_ligand_path_soft_loss: torch.Tensor
    coflow_use_ligand_path_hard_loss: torch.Tensor
    coflow_use_cold_pair_loss: torch.Tensor
    coflow_use_global_anchor_loss: torch.Tensor
    coflow_sample_weight: torch.Tensor
    coflow_legacy_sample_weight: torch.Tensor
    coflow_ligand_path_trust_score: torch.Tensor
    coflow_ligand_path_endpoint_rmsd: torch.Tensor
    coflow_ligand_projection_rmsd: torch.Tensor
    coflow_ligand_matched_to_holo_rmsd: torch.Tensor
    coflow_ligand_seed_pos: torch.Tensor
    coflow_ligand_projected_pos: torch.Tensor
    coflow_ligand_online_decoy_template_pos: torch.Tensor
    coflow_ligand_matched_seed_pos: torch.Tensor
    coflow_ligand_holo_center_target: torch.Tensor
    coflow_anchor_label: torch.Tensor
    coflow_negative_anchor_mask: torch.Tensor
    coflow_anchor_dist_to_pocket: torch.Tensor
    coflow_anchor_dist_to_entry: torch.Tensor
    coflow_anchor_dist_to_ligand_holo: torch.Tensor
    coflow_anchor_score_target: torch.Tensor
    coflow_far_to_entry_vector: torch.Tensor
    coflow_pocket_center_target: torch.Tensor
    coflow_entry_center_target: torch.Tensor
    coflow_entry_direction_target: torch.Tensor
    coflow_n_positive_anchors: torch.Tensor
    coflow_n_negative_anchors: torch.Tensor

    # CoFlowDock ColdBridge v0.3 dense p-grid / glidepath fields.
    coflow_q_path: torch.Tensor
    coflow_ligand_atom_pos_path: torch.Tensor
    coflow_ligand_torsion_path: torch.Tensor
    coflow_ligand_torsion_harmonic_coeff: torch.Tensor
    coflow_ligand_torsion_delta_unwrapped_deg: torch.Tensor
    coflow_ligand_torsion_direction: torch.Tensor
    coflow_ligand_torsion_flip_class: torch.Tensor
    coflow_chi_path: torch.Tensor
    coflow_chi_delta_unwrapped_deg: torch.Tensor
    coflow_chi_direction: torch.Tensor
    coflow_chi_flip_class: torch.Tensor
    coflow_cold_protein_atom_pos_apo: torch.Tensor
    coflow_cold_protein_atom_pos_holo_aligned: torch.Tensor
    coflow_cold_protein_atom_valid: torch.Tensor
    coflow_cold_protein_atom_res_index: torch.Tensor
    coflow_cold_protein_atom_batch: torch.Tensor
    coflow_cold_protein_atom_feat: torch.Tensor
    coflow_cold_protein_atom_is_backbone: torch.Tensor
    coflow_cold_protein_atom_is_sidechain: torch.Tensor
    coflow_cold_protein_atom_feat_valid: torch.Tensor
    coflow_cold_combined_atom_batch: torch.Tensor
    coflow_cold_pair_index: torch.Tensor
    coflow_cold_pair_type: torch.Tensor
    coflow_cold_pair_d_target_path: torch.Tensor
    coflow_cold_pair_weight: torch.Tensor
    coflow_cold_pair_batch: torch.Tensor
    coflow_J_early_path: torch.Tensor
    coflow_J_late_path: torch.Tensor
    coflow_vdw_excess_path: torch.Tensor
    coflow_torsion_energy_path: torch.Tensor

    # CoFlowDock v0.5 optional protocol.  These tensors are explicit, aligned
    # targets for the state-dependent velocity field.  When the v0.5 sidecars
    # are absent, collate returns zero/default tensors and training falls back
    # to the v0.4 residue-slot protocol.
    coflow_v05_present: torch.Tensor
    coflow_v05_target_lig_holo_pos_apo: torch.Tensor
    # Strict loss-only endpoint contract. Validity is explicit and never inferred
    # from coordinate magnitude. Source/schema lists remain on CPU.
    coflow_v05_lig_endpoint_valid_by_complex: torch.Tensor
    coflow_v05_lig_endpoint_valid_by_atom: torch.Tensor
    coflow_v05_lig_endpoint_frame_contract_valid: torch.Tensor
    # True only when both ligand and residue holo endpoints independently prove
    # membership in the apo-aligned frame used by apo anchors.
    coflow_static_endpoint_same_frame_contract_valid: torch.Tensor
    coflow_v05_lig_endpoint_source_id: torch.Tensor
    coflow_v05_lig_endpoint_source: List[str]
    coflow_v05_lig_endpoint_schema: List[str]
    coflow_v05_lig_endpoint_reason: List[str]
    coflow_v05_target_lig_tr: torch.Tensor
    coflow_v05_target_lig_rot: torch.Tensor
    coflow_v05_target_lig_tor: torch.Tensor
    coflow_v05_target_res_tr_by_res: torch.Tensor
    coflow_v05_target_res_rot_by_res: torch.Tensor
    coflow_v05_target_res_frame_valid_mask: torch.Tensor
    coflow_v05_target_chi_by_flex_chi: torch.Tensor
    coflow_v05_chi_apo_by_flex_chi: torch.Tensor
    coflow_v05_chi_holo_by_flex_chi: torch.Tensor
    coflow_v05_chi_delta_by_flex_chi: torch.Tensor
    coflow_v05_chi_valid_by_flex_chi: torch.Tensor
    coflow_v05_chi_gate_by_flex_chi: torch.Tensor
    coflow_v05_chi_region_type_by_flex_chi: torch.Tensor
    coflow_v05_chi_loss_weight_by_flex_chi: torch.Tensor
    coflow_v05_res_region_type: torch.Tensor
    coflow_v05_res_loss_weight: torch.Tensor
    coflow_v05_stable_core_mask: torch.Tensor
    coflow_v05_moving_res_mask: torch.Tensor
    coflow_v05_n_valid_res_frame_target: torch.Tensor
    coflow_v05_n_valid_flex_chi_target: torch.Tensor
    coflow_v05_chi_target_abs_mean: torch.Tensor
    coflow_v05_res_frame_target_abs_mean: torch.Tensor

    # Mechanism/region and path-probe fields are soft conditioning signals, not
    # final pose ranking labels and not hard ligand trajectory supervision.
    coflow_region_type_by_res: torch.Tensor
    coflow_contact_mask: torch.Tensor
    coflow_packing_mask: torch.Tensor
    coflow_region_gate_mask: torch.Tensor
    coflow_tunnel_channel_mask: torch.Tensor
    coflow_coupling_mask: torch.Tensor
    coflow_region_stable_core_mask: torch.Tensor
    coflow_region_moving_mask: torch.Tensor
    coflow_pocket_type_id: torch.Tensor
    coflow_openability_score: torch.Tensor
    coflow_apo_clash_at_holo_pose: torch.Tensor
    coflow_pocket_depth: torch.Tensor
    coflow_buriedness_score: torch.Tensor
    coflow_entry_accessibility_score: torch.Tensor
    coflow_conserved_score: torch.Tensor
    coflow_key_residue_score: torch.Tensor
    coflow_mutation_sensitive_score: torch.Tensor
    coflow_surface_anchor_pos: torch.Tensor
    coflow_entry_anchor_pos: torch.Tensor
    coflow_entry_to_pocket_vector: torch.Tensor
    coflow_tunnel_path_points: torch.Tensor
    coflow_tunnel_path_mask: torch.Tensor
    coflow_bottleneck_res_mask: torch.Tensor
    coflow_path_progress_soft_target: torch.Tensor
    coflow_anchor_entry_label: torch.Tensor

    def to(self, device: torch.device, *, exclude_fields=()) -> "PackedBatch":
        excluded = set(exclude_fields or ())
        kwargs = {
            k: (v if k in excluded else _move_to_device(v, device))
            for k, v in self.__dict__.items()
        }
        return PackedBatch(**kwargs)


def collate_packed(items: List[CacheGraph]) -> PackedBatch:
    B = len(items)
    complex_id = [it.complex_id for it in items]
    source_root_name = [str(it.meta.get("source_root_name", "unknown")) for it in items]
    source_cache_root = [str(it.meta.get("source_cache_root", "unknown")) for it in items]
    affinity_pdb_id = [str(it.meta.get("affinity_pdb_id", "")) for it in items]
    affinity_raw_type = [str(it.meta.get("affinity_raw_type", "")) for it in items]
    affinity_raw_value = [str(it.meta.get("affinity_raw_value", "")) for it in items]
    affinity_label = torch.tensor(
        [float(torch.as_tensor(it.graph.get("affinity_label", 0.0)).view(-1)[0].item()) for it in items],
        dtype=torch.float32,
    )
    affinity_mask = torch.tensor(
        [int(torch.as_tensor(it.graph.get("affinity_mask", 0)).view(-1)[0].item()) for it in items],
        dtype=torch.uint8,
    )
    affinity_type_id = torch.tensor(
        [int(torch.as_tensor(it.graph.get("affinity_type_id", 0)).view(-1)[0].item()) for it in items],
        dtype=torch.long,
    )
    affinity_type_class_id = torch.tensor(
        [int(torch.as_tensor(it.graph.get("affinity_type_class_id", 0)).view(-1)[0].item()) for it in items],
        dtype=torch.long,
    )

    n_atom = torch.tensor([int(it.graph.get("n_atom", it.graph["lig_atom_feat"].shape[0])) for it in items], dtype=torch.long)
    n_res = torch.tensor([int(it.graph.get("n_res", it.graph["prot_res_feat"].shape[0])) for it in items], dtype=torch.long)
    n_anchor = torch.tensor([int(it.graph.get("n_anchor", it.graph["anchor_feat"].shape[0])) for it in items], dtype=torch.long)

    atom_off = torch.cumsum(torch.cat([torch.tensor([0]), n_atom[:-1]]), dim=0)
    res_off = torch.cumsum(torch.cat([torch.tensor([0]), n_res[:-1]]), dim=0)
    anchor_off = torch.cumsum(torch.cat([torch.tensor([0]), n_anchor[:-1]]), dim=0)

    atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_atom)
    res_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_res)
    anchor_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_anchor)

    lig_atom_feat = torch.cat([it.graph["lig_atom_feat"] for it in items], dim=0).to(torch.float32)
    prot_res_feat = torch.cat([it.graph["prot_res_feat"] for it in items], dim=0).to(torch.float32)
    anchor_feat = torch.cat([it.graph["anchor_feat"] for it in items], dim=0).to(torch.float32)

    lig_atom_pos_seed = torch.cat([it.graph["lig_atom_pos_seed"] for it in items], dim=0).to(torch.float32)

    static_seed_parts = []
    static_seed_valid_values = []
    static_seed_energy_values = []
    static_seed_pool_index_values = []
    for it, expected_n_atom in zip(items, n_atom.tolist()):
        sseed = it.graph.get("sidecar_lig_atom_pos_seed", None)
        sidecar_atom_count = it.graph.get("sidecar_atom_count", expected_n_atom)
        try:
            sidecar_atom_count = int(torch.as_tensor(sidecar_atom_count).view(-1)[0].item())
        except Exception:
            sidecar_atom_count = -1
        seed_shape_ok = bool(
            torch.is_tensor(sseed)
            and sseed.ndim == 2
            and int(sseed.shape[-1]) == 3
            and int(sseed.shape[0]) == int(expected_n_atom)
            and int(sidecar_atom_count) == int(expected_n_atom)
            and bool(torch.isfinite(sseed).all())
        )
        if seed_shape_ok:
            static_seed_parts.append(sseed.to(torch.float32))
        else:
            # Preserve packed atom segmentation without borrowing graph/crystal
            # geometry. The validity bit forces canonical-source consumers to
            # fail before these neutral placeholders can enter Static Trunk.
            static_seed_parts.append(torch.zeros((int(expected_n_atom), 3), dtype=torch.float32))
        sval = it.graph.get("sidecar_canonical_seed_valid", False)
        try:
            sval = bool(torch.as_tensor(sval).view(-1)[0].item())
        except Exception:
            sval = bool(sval)
        sval = bool(sval and seed_shape_ok)
        seng = it.graph.get("sidecar_canonical_conf_energy", float("nan"))
        try:
            seng = float(torch.as_tensor(seng).view(-1)[0].item())
        except Exception:
            seng = float("nan")
        if not math.isfinite(seng):
            sval = False
        static_seed_valid_values.append(1 if sval else 0)
        static_seed_energy_values.append(seng)
        spidx = it.graph.get("sidecar_canonical_pool_index", -1)
        try:
            spidx = int(torch.as_tensor(spidx).view(-1)[0].item())
        except Exception:
            spidx = -1
        static_seed_pool_index_values.append(spidx)
    static_lig_atom_pos_seed = torch.cat(static_seed_parts, dim=0) if static_seed_parts else torch.zeros((0, 3), dtype=torch.float32)
    static_lig_atom_seed_valid = torch.tensor(static_seed_valid_values, dtype=torch.uint8)
    static_lig_atom_seed_energy = torch.tensor(static_seed_energy_values, dtype=torch.float32)
    static_lig_atom_seed_pool_index = torch.tensor(static_seed_pool_index_values, dtype=torch.long)

    lig_atom_pos_proj = torch.cat([it.graph["lig_atom_pos_proj"] for it in items], dim=0).to(torch.float32)
    lig_atom_pos_crystal = torch.cat([
        it.graph.get("lig_atom_pos_crystal", it.graph["lig_atom_pos_proj"]) for it in items
    ], dim=0).to(torch.float32)

    proj_rmsd = torch.tensor([_get_qc_float(it, "proj_rmsd", 0.0) for it in items], dtype=torch.float32)
    rigid_only_rmsd = torch.tensor([_get_qc_float(it, "rigid_only_rmsd", 0.0) for it in items], dtype=torch.float32)

    prot_res_pos = torch.cat([it.graph["prot_res_pos"] for it in items], dim=0).to(torch.float32)
    anchor_pos = torch.cat([it.graph["anchor_pos"] for it in items], dim=0).to(torch.float32)

    lig_bond_edge_index = torch.cat([
        _cat_with_offset(it.graph["lig_bond_edge_index"].to(torch.long), int(ao))
        for it, ao in zip(items, atom_off)
    ], dim=1)
    lig_bond_edge_attr = torch.cat([it.graph["lig_bond_edge_attr"].to(torch.float32) for it in items], dim=0)

    prot_res_edge_index = torch.cat([
        _cat_with_offset(it.graph["prot_res_edge_index"].to(torch.long), int(ro))
        for it, ro in zip(items, res_off)
    ], dim=1)
    prot_res_edge_attr = torch.cat([it.graph["prot_res_edge_attr"].to(torch.float32) for it in items], dim=0)
    prot_res_edge_type = torch.cat([it.graph["prot_res_edge_type"].to(torch.long) for it in items], dim=0)

    ear_parts = []
    w_parts = []
    for it, ao, ro in zip(items, anchor_off, res_off):
        e = it.graph["edge_anchor_res_index"].to(torch.long)
        if e.numel() == 0:
            e2 = e.new_zeros((2, 0))
            w = it.graph["edge_anchor_res_weight"].to(torch.float32).view(-1)
        else:
            e2 = torch.stack([e[0] + int(ao), e[1] + int(ro)], dim=0)
            w = it.graph["edge_anchor_res_weight"].to(torch.float32).view(-1)
        ear_parts.append(e2)
        w_parts.append(w)
    edge_anchor_res_index = torch.cat(ear_parts, dim=1)
    edge_anchor_res_weight = torch.cat(w_parts, dim=0)

    # ESM residue sidecar
    esm_dim = 0
    for it in items:
        x = it.graph.get("sidecar_esm_res_emb", None)
        if torch.is_tensor(x) and x.ndim == 2 and x.numel() > 0:
            esm_dim = int(x.shape[-1])
            break

    esm_parts = []
    if esm_dim > 0:
        for it, nr in zip(items, n_res.tolist()):
            x = it.graph.get("sidecar_esm_res_emb", None)
            if torch.is_tensor(x) and x.ndim == 2 and int(x.shape[0]) == int(nr):
                xx = x.to(torch.float32)
                if int(xx.shape[-1]) > esm_dim:
                    xx = xx[:, :esm_dim]
                elif int(xx.shape[-1]) < esm_dim:
                    pad = torch.zeros((int(nr), esm_dim - int(xx.shape[-1])), dtype=torch.float32)
                    xx = torch.cat([xx, pad], dim=-1)
                esm_parts.append(xx)
            else:
                esm_parts.append(torch.zeros((int(nr), esm_dim), dtype=torch.float32))
        sidecar_esm_res_emb = torch.cat(esm_parts, dim=0)
    else:
        sidecar_esm_res_emb = torch.zeros((int(n_res.sum().item()), 0), dtype=torch.float32)

    # Energy sidecar
    lig_vdw_parts = []
    lig_charge_parts = []
    lig_eps_parts = []
    lig_donor_parts = []
    lig_acceptor_parts = []
    lig_aromatic_parts = []
    lig_hyd_parts = []
    lig_dir_ref_parts = []
    for it, na in zip(items, n_atom.tolist()):
        x = it.graph.get("sidecar_lig_vdw_radius", None)
        if torch.is_tensor(x) and x.ndim == 1 and int(x.shape[0]) == int(na):
            lig_vdw_parts.append(x.to(torch.float32))
        else:
            lig_vdw_parts.append(torch.zeros((int(na),), dtype=torch.float32))
        lig_charge_parts.append(_fix_1d(it.graph.get("sidecar_lig_partial_charge", None), int(na), dtype=torch.float32, fill_value=0.0))
        lig_eps_parts.append(_fix_1d(it.graph.get("sidecar_lig_vdw_epsilon", None), int(na), dtype=torch.float32, fill_value=0.0))
        lig_donor_parts.append(_fix_1d(it.graph.get("sidecar_lig_is_hbond_donor", None), int(na), dtype=torch.uint8, fill_value=0))
        lig_acceptor_parts.append(_fix_1d(it.graph.get("sidecar_lig_is_hbond_acceptor", None), int(na), dtype=torch.uint8, fill_value=0))
        lig_aromatic_parts.append(_fix_1d(it.graph.get("sidecar_lig_is_aromatic", None), int(na), dtype=torch.uint8, fill_value=0))
        lig_hyd_parts.append(_fix_1d(it.graph.get("sidecar_lig_is_hydrophobe", None), int(na), dtype=torch.uint8, fill_value=0))
        dir_ref = it.graph.get("sidecar_lig_dir_ref", None)
        if torch.is_tensor(dir_ref):
            dr = dir_ref.to(torch.long)
        else:
            try:
                dr = torch.as_tensor(dir_ref, dtype=torch.long)
            except Exception:
                dr = torch.zeros((0, 2), dtype=torch.long)
        if dr.ndim == 2 and int(dr.shape[0]) == int(na) and int(dr.shape[1]) == 2:
            lig_dir_ref_parts.append(dr)
        else:
            lig_dir_ref_parts.append(torch.full((int(na), 2), -1, dtype=torch.long))
    sidecar_lig_vdw_radius = torch.cat(lig_vdw_parts, dim=0) if len(lig_vdw_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    sidecar_lig_partial_charge = torch.cat(lig_charge_parts, dim=0) if len(lig_charge_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    sidecar_lig_vdw_epsilon = torch.cat(lig_eps_parts, dim=0) if len(lig_eps_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    sidecar_lig_is_hbond_donor = torch.cat(lig_donor_parts, dim=0) if len(lig_donor_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    sidecar_lig_is_hbond_acceptor = torch.cat(lig_acceptor_parts, dim=0) if len(lig_acceptor_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    sidecar_lig_is_aromatic = torch.cat(lig_aromatic_parts, dim=0) if len(lig_aromatic_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    sidecar_lig_is_hydrophobe = torch.cat(lig_hyd_parts, dim=0) if len(lig_hyd_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    sidecar_lig_dir_ref = torch.cat(lig_dir_ref_parts, dim=0) if len(lig_dir_ref_parts) > 0 else torch.zeros((0, 2), dtype=torch.long)

    site_pos_parts = []
    site_dir_parts = []
    site_type_parts = []
    site_charge_parts = []
    site_r_parts = []
    site_eps_parts = []
    site_valid_parts = []
    site2res_parts = []
    site_batch_parts = []
    for b, it in enumerate(items):
        pos = it.graph.get("sidecar_prot_site_pos", None)
        if not (torch.is_tensor(pos) and pos.ndim == 2 and int(pos.shape[1]) == 3):
            continue
        S = int(pos.shape[0])
        if S <= 0:
            continue
        pos_f = pos.to(torch.float32)
        dir_f = _fix_2d_lastdim(it.graph.get("sidecar_prot_site_dir", None), 3, dtype=torch.float32)
        if int(dir_f.shape[0]) < S:
            pad = torch.zeros((S - int(dir_f.shape[0]), 3), dtype=torch.float32)
            dir_f = torch.cat([dir_f, pad], dim=0)
        elif int(dir_f.shape[0]) > S:
            dir_f = dir_f[:S]
        site_dir_parts.append(dir_f)
        typ = _fix_1d(it.graph.get("sidecar_prot_site_type", None), S, dtype=torch.long, fill_value=0)
        chg = _fix_1d(it.graph.get("sidecar_prot_site_charge", None), S, dtype=torch.float32, fill_value=0.0)
        rad_f = _fix_1d(it.graph.get("sidecar_prot_site_vdw_radius", None), S, dtype=torch.float32, fill_value=0.0)
        eps_f = _fix_1d(it.graph.get("sidecar_prot_site_vdw_epsilon", None), S, dtype=torch.float32, fill_value=0.0)
        s2r = _offset_nonnegative(_fix_1d(it.graph.get("sidecar_site2res_index", None), S, dtype=torch.long, fill_value=-1), int(res_off[b]))
        valid = _fix_1d(it.graph.get("sidecar_prot_site_valid", None), S, dtype=torch.uint8, fill_value=1)
        site_pos_parts.append(pos_f)
        site_type_parts.append(typ)
        site_charge_parts.append(chg)
        site_r_parts.append(rad_f)
        site_eps_parts.append(eps_f)
        site_valid_parts.append(valid)
        site2res_parts.append(s2r)
        site_batch_parts.append(torch.full((S,), b, dtype=torch.long))
    if len(site_pos_parts) > 0:
        sidecar_prot_site_pos = torch.cat(site_pos_parts, dim=0)
        sidecar_prot_site_dir = torch.cat(site_dir_parts, dim=0)
        sidecar_prot_site_type = torch.cat(site_type_parts, dim=0)
        sidecar_prot_site_charge = torch.cat(site_charge_parts, dim=0)
        sidecar_prot_site_vdw_radius = torch.cat(site_r_parts, dim=0)
        sidecar_prot_site_vdw_epsilon = torch.cat(site_eps_parts, dim=0)
        sidecar_prot_site_valid = torch.cat(site_valid_parts, dim=0)
        sidecar_site2res_index = torch.cat(site2res_parts, dim=0)
        prot_site_batch = torch.cat(site_batch_parts, dim=0)
    else:
        sidecar_prot_site_pos = torch.zeros((0, 3), dtype=torch.float32)
        sidecar_prot_site_dir = torch.zeros((0, 3), dtype=torch.float32)
        sidecar_prot_site_type = torch.zeros((0,), dtype=torch.long)
        sidecar_prot_site_charge = torch.zeros((0,), dtype=torch.float32)
        sidecar_prot_site_vdw_radius = torch.zeros((0,), dtype=torch.float32)
        sidecar_prot_site_vdw_epsilon = torch.zeros((0,), dtype=torch.float32)
        sidecar_prot_site_valid = torch.zeros((0,), dtype=torch.uint8)
        sidecar_site2res_index = torch.zeros((0,), dtype=torch.long)
        prot_site_batch = torch.zeros((0,), dtype=torch.long)

    if os.environ.get("MFD_DEBUG_ENERGY_SIDECAR", "0") == "1":
        assert int(sidecar_lig_vdw_radius.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_partial_charge.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_vdw_epsilon.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_is_hbond_donor.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_is_hbond_acceptor.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_is_aromatic.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_is_hydrophobe.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_lig_dir_ref.shape[0]) == int(n_atom.sum().item())
        assert int(sidecar_prot_site_pos.shape[0]) == int(sidecar_prot_site_dir.shape[0]) == int(sidecar_prot_site_type.shape[0]) == int(sidecar_prot_site_charge.shape[0]) == int(sidecar_prot_site_vdw_radius.shape[0]) == int(sidecar_prot_site_vdw_epsilon.shape[0]) == int(sidecar_prot_site_valid.shape[0]) == int(sidecar_site2res_index.shape[0]) == int(prot_site_batch.shape[0])
        if int(sidecar_prot_site_pos.shape[0]) > 0:
            assert int(sidecar_prot_site_pos.shape[1]) == 3
            assert int(sidecar_prot_site_dir.shape[1]) == 3

    # Torsion topology + RDKit sidecar
    rot_parts = []
    tb_parts = []
    quad_parts = []
    gi_parts = []
    gt_parts = []
    torsion_off = 0

    sidecar_rdkit_theta_crystal: List[torch.Tensor] = []
    sidecar_rdkit_theta_crystal_valid: List[torch.Tensor] = []
    sidecar_rdkit_theta_pool: List[torch.Tensor] = []
    sidecar_rdkit_theta_valid_mask: List[torch.Tensor] = []
    sidecar_rdkit_conf_weight: List[torch.Tensor] = []
    sidecar_rdkit_conf_energy: List[torch.Tensor] = []
    sidecar_rdkit_conf_source: List[List[str]] = []
    sidecar_rdkit_version: List[str] = []
    sidecar_rdkit_crystal_theta_convention: List[str] = []
    sidecar_rdkit_pool_theta_convention: List[str] = []
    sidecar_rdkit_schema_rotatable_bonds: List[torch.Tensor] = []
    sidecar_rdkit_schema_torsion_dihedral_quads: List[torch.Tensor] = []
    sidecar_rdkit_n_confs_list: List[int] = []
    sidecar_rdkit_alignment_ok_list: List[bool] = []
    sidecar_rdkit_has_pool_list: List[bool] = []

    for b, (it, ao) in enumerate(zip(items, atom_off)):
        rot = it.graph["rotatable_bonds"].to(torch.long)
        T = int(rot.shape[0])
        quad = torch.full((T, 4), -1, dtype=torch.long)
        if T > 0:
            rot_parts.append(rot + int(ao))
            tb_parts.append(torch.full((T,), b, dtype=torch.long))
            quad = it.graph.get("torsion_dihedral_quads", quad).to(torch.long).view(-1, 4)
            if int(quad.shape[0]) != T:
                quad = torch.full((T, 4), -1, dtype=torch.long)
            quad_g = quad.clone()
            valid_q = quad_g >= 0
            quad_g[valid_q] += int(ao)
            quad_parts.append(quad_g)
            gi = it.graph.get("torsion_group_index", torch.zeros((0,), dtype=torch.long)).to(torch.long)
            gt = it.graph.get("torsion_group_tid", torch.zeros((0,), dtype=torch.long)).to(torch.long)
            if gi.numel() > 0:
                gi_parts.append(gi + int(ao))
                gt_parts.append(gt + torsion_off)
        torsion_off += T

        rd = _normalize_rdkit_sidecar(it.graph, rot, quad)
        sidecar_rdkit_theta_crystal.append(rd["theta_crystal"])
        sidecar_rdkit_theta_crystal_valid.append(rd["theta_crystal_valid"])
        sidecar_rdkit_theta_pool.append(rd["theta_pool"])
        sidecar_rdkit_theta_valid_mask.append(rd["theta_valid_mask"])
        sidecar_rdkit_conf_weight.append(rd["conf_weight"])
        sidecar_rdkit_conf_energy.append(rd["conf_energy"])
        sidecar_rdkit_conf_source.append(rd["conf_source"])
        sidecar_rdkit_version.append(str(rd["sidecar_version"]))
        sidecar_rdkit_crystal_theta_convention.append(str(rd["crystal_theta_convention"]))
        sidecar_rdkit_pool_theta_convention.append(str(rd["pool_theta_convention"]))
        sidecar_rdkit_schema_rotatable_bonds.append(rd["schema_rotatable_bonds"].to(torch.long))
        sidecar_rdkit_schema_torsion_dihedral_quads.append(rd["schema_torsion_dihedral_quads"].to(torch.long))
        sidecar_rdkit_n_confs_list.append(int(rd["n_confs"]))
        sidecar_rdkit_alignment_ok_list.append(bool(rd["alignment_ok"]))
        sidecar_rdkit_has_pool_list.append(bool(rd["has_pool"]))

    if len(rot_parts) > 0:
        rotatable_bonds = torch.cat(rot_parts, dim=0)
        torsion_batch = torch.cat(tb_parts, dim=0)
    else:
        rotatable_bonds = torch.zeros((0, 2), dtype=torch.long)
        torsion_batch = torch.zeros((0,), dtype=torch.long)
    torsion_group_index = torch.cat(gi_parts, dim=0) if len(gi_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    torsion_group_tid = torch.cat(gt_parts, dim=0) if len(gt_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    torsion_dihedral_quads = torch.cat(quad_parts, dim=0) if len(quad_parts) > 0 else torch.zeros((0, 4), dtype=torch.long)
    sidecar_rdkit_n_confs = torch.tensor(sidecar_rdkit_n_confs_list, dtype=torch.long)
    sidecar_rdkit_alignment_ok = torch.tensor(sidecar_rdkit_alignment_ok_list, dtype=torch.bool)
    sidecar_rdkit_has_pool = torch.tensor(sidecar_rdkit_has_pool_list, dtype=torch.bool)

    # Protein atom static sidecar
    prot_atom_dim = 0
    for it in items:
        x = it.graph.get("sidecar_prot_atom_feat", None)
        if torch.is_tensor(x) and x.ndim == 2 and x.numel() > 0:
            prot_atom_dim = int(x.shape[-1])
            break
    n_prot_atom_list: List[int] = []
    for it in items:
        pos = it.graph.get("sidecar_prot_atom_pos", None)
        if torch.is_tensor(pos) and pos.ndim == 2 and int(pos.shape[-1]) == 3:
            n_prot_atom_list.append(int(pos.shape[0]))
        else:
            n_prot_atom_list.append(0)
    n_prot_atom = torch.tensor(n_prot_atom_list, dtype=torch.long)
    prot_atom_off = torch.cumsum(torch.cat([torch.tensor([0]), n_prot_atom[:-1]]), dim=0)
    prot_atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_prot_atom) if int(n_prot_atom.sum().item()) > 0 else torch.zeros((0,), dtype=torch.long)

    prot_atom_pos_parts = []
    prot_atom_feat_parts = []
    prot_atom_res_index_parts = []
    prot_atom_bond_parts = []
    prot_atom_bond_order_parts = []
    prot_atom_is_backbone_parts = []
    prot_atom_is_sidechain_parts = []
    for it, pao, ro, npa in zip(items, prot_atom_off.tolist(), res_off.tolist(), n_prot_atom.tolist()):
        pos = it.graph.get("sidecar_prot_atom_pos", None)
        feat = it.graph.get("sidecar_prot_atom_feat", None)
        res_idx = it.graph.get("sidecar_prot_atom_res_index", None)
        bond_idx = it.graph.get("sidecar_prot_atom_bond_index", None)
        bond_order = it.graph.get("sidecar_prot_atom_bond_order", None)
        is_bb = it.graph.get("sidecar_prot_atom_is_backbone", None)
        is_sc = it.graph.get("sidecar_prot_atom_is_sidechain", None)

        if torch.is_tensor(pos) and pos.ndim == 2 and int(pos.shape[1]) == 3 and int(pos.shape[0]) == int(npa):
            prot_atom_pos_parts.append(pos.to(torch.float32))
        else:
            prot_atom_pos_parts.append(torch.zeros((int(npa), 3), dtype=torch.float32))

        if prot_atom_dim > 0 and torch.is_tensor(feat) and feat.ndim == 2 and int(feat.shape[0]) == int(npa):
            ff = feat.to(torch.float32)
            if int(ff.shape[-1]) > prot_atom_dim:
                ff = ff[:, :prot_atom_dim]
            elif int(ff.shape[-1]) < prot_atom_dim:
                ff = torch.cat([ff, torch.zeros((int(npa), prot_atom_dim - int(ff.shape[-1])), dtype=torch.float32)], dim=-1)
            prot_atom_feat_parts.append(ff)
        else:
            prot_atom_feat_parts.append(torch.zeros((int(npa), prot_atom_dim), dtype=torch.float32))

        rr = _fix_1d(res_idx, int(npa), dtype=torch.long, fill_value=-1)
        rr = _offset_nonnegative(rr, int(ro))
        prot_atom_res_index_parts.append(rr)
        prot_atom_is_backbone_parts.append(_fix_1d(is_bb, int(npa), dtype=torch.uint8, fill_value=0))
        prot_atom_is_sidechain_parts.append(_fix_1d(is_sc, int(npa), dtype=torch.uint8, fill_value=0))

        bi = _fix_edge_index_2col(bond_idx)
        if int(bi.shape[0]) > 0:
            prot_atom_bond_parts.append((bi + int(pao)).t().contiguous())
            prot_atom_bond_order_parts.append(_fix_1d(bond_order, int(bi.shape[0]), dtype=torch.float32, fill_value=1.0))
        else:
            prot_atom_bond_parts.append(torch.zeros((2, 0), dtype=torch.long))
            prot_atom_bond_order_parts.append(torch.zeros((0,), dtype=torch.float32))

    prot_atom_pos = torch.cat(prot_atom_pos_parts, dim=0) if len(prot_atom_pos_parts) > 0 else torch.zeros((0, 3), dtype=torch.float32)
    prot_atom_feat = torch.cat(prot_atom_feat_parts, dim=0) if len(prot_atom_feat_parts) > 0 else torch.zeros((0, prot_atom_dim), dtype=torch.float32)
    prot_atom_res_index = torch.cat(prot_atom_res_index_parts, dim=0) if len(prot_atom_res_index_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    prot_atom_bond_index = torch.cat(prot_atom_bond_parts, dim=1) if len(prot_atom_bond_parts) > 0 else torch.zeros((2, 0), dtype=torch.long)
    prot_atom_bond_order = torch.cat(prot_atom_bond_order_parts, dim=0) if len(prot_atom_bond_order_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    prot_atom_is_backbone = torch.cat(prot_atom_is_backbone_parts, dim=0) if len(prot_atom_is_backbone_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    prot_atom_is_sidechain = torch.cat(prot_atom_is_sidechain_parts, dim=0) if len(prot_atom_is_sidechain_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)

    # Flexible atom / chi sidecar
    n_flex_atom_list: List[int] = []
    n_chi_list: List[int] = []
    for it in items:
        x = it.graph.get("sidecar_flex_atom_pos", None)
        n_flex_atom_list.append(int(x.shape[0]) if torch.is_tensor(x) and x.ndim == 2 and int(x.shape[-1]) == 3 else 0)
        c = it.graph.get("sidecar_prot_chi_init_deg", None)
        n_chi_list.append(int(c.numel()) if torch.is_tensor(c) else 0)
    n_flex_atom = torch.tensor(n_flex_atom_list, dtype=torch.long)
    n_chi = torch.tensor(n_chi_list, dtype=torch.long)
    flex_atom_off = torch.cumsum(torch.cat([torch.tensor([0]), n_flex_atom[:-1]]), dim=0)
    chi_off = torch.cumsum(torch.cat([torch.tensor([0]), n_chi[:-1]]), dim=0)
    flex_atom_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_flex_atom) if int(n_flex_atom.sum().item()) > 0 else torch.zeros((0,), dtype=torch.long)
    chi_batch = torch.repeat_interleave(torch.arange(B, dtype=torch.long), n_chi) if int(n_chi.sum().item()) > 0 else torch.zeros((0,), dtype=torch.long)

    flex_atom_pos_parts = []
    flex_atom_parent_res_parts = []
    flex_atom_res_local_parts = []
    flex_atom_res_closure_parts = []
    flex_atom_is_support_parts = []
    flex_atom_bond_parts = []
    flex_atom_bond_order_parts = []
    chi_res_index_parts = []
    chi_res_local_index_parts = []
    chi_axis_parts = []
    chi_quad_parts = []
    chi_atom_index_parts = []
    chi_atom_ptr_parts = []
    chi_init_deg_parts = []
    chi_valid_parts = []
    chi_active_parts = []
    chi_core_parts = []
    chi_outer_parts = []
    chi_atom_flat_off = 0

    for it, ro, fao, cho, nfa, nchi in zip(items, res_off.tolist(), flex_atom_off.tolist(), chi_off.tolist(), n_flex_atom.tolist(), n_chi.tolist()):
        pos = it.graph.get("sidecar_flex_atom_pos", None)
        res_g = it.graph.get("sidecar_flex_atom_res_index_global", None)
        res_l = it.graph.get("sidecar_flex_atom_res_index_local", None)
        res_cl = it.graph.get("sidecar_flex_atom_res_index_closure_local", None)
        sup = it.graph.get("sidecar_flex_atom_is_support_context", None)
        bond_idx = it.graph.get("sidecar_flex_atom_bond_index_local", None)
        bond_order = it.graph.get("sidecar_flex_atom_bond_order", None)

        if torch.is_tensor(pos) and pos.ndim == 2 and int(pos.shape[1]) == 3 and int(pos.shape[0]) == int(nfa):
            flex_atom_pos_parts.append(pos.to(torch.float32))
        else:
            flex_atom_pos_parts.append(torch.zeros((int(nfa), 3), dtype=torch.float32))

        flex_atom_parent_res_parts.append(_offset_nonnegative(_fix_1d(res_g, int(nfa), dtype=torch.long, fill_value=-1), int(ro)))
        flex_atom_res_local_parts.append(_fix_1d(res_l, int(nfa), dtype=torch.long, fill_value=-1))
        flex_atom_res_closure_parts.append(_fix_1d(res_cl, int(nfa), dtype=torch.long, fill_value=-1))
        flex_atom_is_support_parts.append(_fix_1d(sup, int(nfa), dtype=torch.uint8, fill_value=0))

        bi = _fix_edge_index_2col(bond_idx)
        if int(bi.shape[0]) > 0:
            flex_atom_bond_parts.append((bi + int(fao)).t().contiguous())
            flex_atom_bond_order_parts.append(_fix_1d(bond_order, int(bi.shape[0]), dtype=torch.float32, fill_value=1.0))
        else:
            flex_atom_bond_parts.append(torch.zeros((2, 0), dtype=torch.long))
            flex_atom_bond_order_parts.append(torch.zeros((0,), dtype=torch.float32))

        chi_res_index_parts.append(_offset_nonnegative(_fix_1d(it.graph.get("sidecar_prot_chi_res_index", None), int(nchi), dtype=torch.long, fill_value=-1), int(ro)))
        chi_res_local_index_parts.append(_fix_1d(it.graph.get("sidecar_prot_chi_res_local_index", None), int(nchi), dtype=torch.long, fill_value=-1))
        chi_init_deg_parts.append(_fix_1d(it.graph.get("sidecar_prot_chi_init_deg", None), int(nchi), dtype=torch.float32, fill_value=0.0))
        chi_valid_parts.append(_fix_1d(it.graph.get("sidecar_prot_chi_valid", None), int(nchi), dtype=torch.uint8, fill_value=0))
        chi_active_parts.append(_fix_1d(it.graph.get("sidecar_train_chi_active_mask", None), int(nchi), dtype=torch.uint8, fill_value=0))
        chi_core_parts.append(_fix_1d(it.graph.get("sidecar_train_chi_core_mask", None), int(nchi), dtype=torch.uint8, fill_value=0))
        chi_outer_parts.append(_fix_1d(it.graph.get("sidecar_train_chi_outer_mask", None), int(nchi), dtype=torch.uint8, fill_value=0))

        axis = _fix_edge_index_2col(it.graph.get("sidecar_prot_chi_axis_bonds_local", None))
        if int(axis.shape[0]) != int(nchi):
            axis = torch.zeros((int(nchi), 2), dtype=torch.long)
        chi_axis_parts.append(axis + int(fao))

        quad = _fix_2d_lastdim(it.graph.get("sidecar_prot_chi_dihedral_quads_local", None), 4, dtype=torch.long)
        if int(quad.shape[0]) != int(nchi):
            quad = torch.zeros((int(nchi), 4), dtype=torch.long)
        chi_quad_parts.append(quad + int(fao))

        group_idx = _fix_1d(it.graph.get("sidecar_prot_chi_group_index_local", None), _numel := int(_fix_1d(it.graph.get("sidecar_prot_chi_group_index_local", None), 0, dtype=torch.long).numel()), dtype=torch.long, fill_value=0)
        if _numel == 0:
            raw_group_idx = it.graph.get("sidecar_prot_chi_group_index_local", None)
            if torch.is_tensor(raw_group_idx):
                group_idx = raw_group_idx.to(torch.long).view(-1)
            else:
                try:
                    group_idx = torch.as_tensor(raw_group_idx, dtype=torch.long).view(-1)
                except Exception:
                    group_idx = torch.zeros((0,), dtype=torch.long)
        group_cid = it.graph.get("sidecar_prot_chi_group_cid", None)
        if torch.is_tensor(group_cid):
            gcid = group_cid.to(torch.long).view(-1)
        else:
            try:
                gcid = torch.as_tensor(group_cid, dtype=torch.long).view(-1)
            except Exception:
                gcid = torch.zeros((0,), dtype=torch.long)
        if group_idx.numel() != gcid.numel():
            m = min(int(group_idx.numel()), int(gcid.numel()))
            group_idx = group_idx[:m]
            gcid = gcid[:m]
        group_idx = group_idx + int(fao) if group_idx.numel() > 0 else group_idx
        chi_atom_index_parts.append(group_idx)
        chi_atom_ptr_parts.append(_build_ptr_from_group_cid(gcid, int(nchi), offset=chi_atom_flat_off))
        chi_atom_flat_off += int(group_idx.numel())

    flex_atom_pos_gt = torch.cat(flex_atom_pos_parts, dim=0) if len(flex_atom_pos_parts) > 0 else torch.zeros((0, 3), dtype=torch.float32)
    flex_atom_parent_res_index = torch.cat(flex_atom_parent_res_parts, dim=0) if len(flex_atom_parent_res_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    flex_atom_res_index_local = torch.cat(flex_atom_res_local_parts, dim=0) if len(flex_atom_res_local_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    flex_atom_res_index_closure_local = torch.cat(flex_atom_res_closure_parts, dim=0) if len(flex_atom_res_closure_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    flex_atom_is_support_context = torch.cat(flex_atom_is_support_parts, dim=0) if len(flex_atom_is_support_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    flex_atom_bond_index = torch.cat(flex_atom_bond_parts, dim=1) if len(flex_atom_bond_parts) > 0 else torch.zeros((2, 0), dtype=torch.long)
    flex_atom_bond_order = torch.cat(flex_atom_bond_order_parts, dim=0) if len(flex_atom_bond_order_parts) > 0 else torch.zeros((0,), dtype=torch.float32)

    chi_res_index = torch.cat(chi_res_index_parts, dim=0) if len(chi_res_index_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    chi_res_local_index = torch.cat(chi_res_local_index_parts, dim=0) if len(chi_res_local_index_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    chi_axis_bond_index = torch.cat(chi_axis_parts, dim=0) if len(chi_axis_parts) > 0 else torch.zeros((0, 2), dtype=torch.long)
    chi_dihedral_quads = torch.cat(chi_quad_parts, dim=0) if len(chi_quad_parts) > 0 else torch.zeros((0, 4), dtype=torch.long)
    chi_atom_index = torch.cat(chi_atom_index_parts, dim=0) if len(chi_atom_index_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    if len(chi_atom_ptr_parts) > 0:
        ptrs = [chi_atom_ptr_parts[0]]
        for p in chi_atom_ptr_parts[1:]:
            ptrs.append(p[1:])
        chi_atom_ptr = torch.cat(ptrs, dim=0)
    else:
        chi_atom_ptr = torch.zeros((1,), dtype=torch.long)
    chi_init_deg = torch.cat(chi_init_deg_parts, dim=0) if len(chi_init_deg_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    chi_valid = torch.cat(chi_valid_parts, dim=0) if len(chi_valid_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    chi_active_mask = torch.cat(chi_active_parts, dim=0) if len(chi_active_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    chi_core_mask = torch.cat(chi_core_parts, dim=0) if len(chi_core_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)
    chi_outer_mask = torch.cat(chi_outer_parts, dim=0) if len(chi_outer_parts) > 0 else torch.zeros((0,), dtype=torch.uint8)

    # Interaction sidecar (pair-level + instance-level)
    type_dim = 0
    for it in items:
        x = it.graph.get("sidecar_pair_type_mask", None)
        if torch.is_tensor(x) and x.ndim == 2 and x.numel() > 0:
            type_dim = int(x.shape[-1])
            break
    inter_lig_parts = []
    inter_res_parts = []
    inter_bits_parts = []
    inter_mask_parts = []
    inter_dist_parts = []
    inter_conf_parts = []
    inter_batch_parts = []
    inter_inst_type_parts = []
    inter_inst_res_parts = []
    inter_inst_pair_flat_parts = []
    inter_inst_pair_ptr_parts = []
    inter_inst_dist_parts = []
    inter_inst_angle_parts = []
    inter_inst_angle2_parts = []
    inter_inst_offset_parts = []
    inter_inst_batch_parts = []
    inter_pair_off = 0
    inter_inst_flat_off = 0
    for b, (it, ao, ro) in enumerate(zip(items, atom_off.tolist(), res_off.tolist())):
        pair_index = it.graph.get("sidecar_pair_index", None)
        if torch.is_tensor(pair_index):
            pidx = pair_index.to(torch.long)
        else:
            try:
                pidx = torch.as_tensor(pair_index, dtype=torch.long)
            except Exception:
                pidx = torch.zeros((2, 0), dtype=torch.long)
        if pidx.ndim == 2 and int(pidx.shape[1]) == 2:
            pidx = pidx.t().contiguous()
        elif not (pidx.ndim == 2 and int(pidx.shape[0]) == 2):
            pidx = torch.zeros((2, 0), dtype=torch.long)
        E = int(pidx.shape[1])
        if E > 0:
            lig_idx = pidx[0] + int(ao)
            res_idx = pidx[1] + int(ro)
            inter_lig_parts.append(lig_idx)
            inter_res_parts.append(res_idx)
            inter_bits_parts.append(_fix_1d(it.graph.get("sidecar_pair_type_bits", None), E, dtype=torch.long, fill_value=0))
            mask = _fix_2d_lastdim(it.graph.get("sidecar_pair_type_mask", None), type_dim, dtype=torch.uint8)
            if int(mask.shape[0]) != E:
                mask = torch.zeros((E, type_dim), dtype=torch.uint8)
            inter_mask_parts.append(mask)
            inter_dist_parts.append(_fix_1d(it.graph.get("sidecar_pair_min_dist", None), E, dtype=torch.float32, fill_value=float("nan")))
            inter_conf_parts.append(_fix_1d(it.graph.get("sidecar_pair_conf", None), E, dtype=torch.float32, fill_value=1.0))
            inter_batch_parts.append(torch.full((E,), b, dtype=torch.long))

        inst_res_raw = it.graph.get("sidecar_inst_res_index", None)
        if torch.is_tensor(inst_res_raw):
            inst_res = inst_res_raw.to(torch.long).view(-1)
        else:
            try:
                inst_res = torch.as_tensor(inst_res_raw, dtype=torch.long).view(-1)
            except Exception:
                inst_res = torch.zeros((0,), dtype=torch.long)
        M = int(inst_res.numel())
        if M > 0:
            inst_type = _fix_1d(it.graph.get("sidecar_inst_type_id", None), M, dtype=torch.long, fill_value=0)
            inter_inst_type_parts.append(inst_type)
            inter_inst_res_parts.append(inst_res + int(ro))
            inter_inst_dist_parts.append(_fix_1d(it.graph.get("sidecar_inst_distance", None), M, dtype=torch.float32, fill_value=float("nan")))
            inter_inst_angle_parts.append(_fix_1d(it.graph.get("sidecar_inst_angle", None), M, dtype=torch.float32, fill_value=float("nan")))
            inter_inst_angle2_parts.append(_fix_1d(it.graph.get("sidecar_inst_angle2", None), M, dtype=torch.float32, fill_value=float("nan")))
            inter_inst_offset_parts.append(_fix_1d(it.graph.get("sidecar_inst_offset", None), M, dtype=torch.float32, fill_value=float("nan")))
            inter_inst_batch_parts.append(torch.full((M,), b, dtype=torch.long))
            raw_pair_ids = it.graph.get("sidecar_inst_pair_ids", None)
            flat = []
            ptr = [inter_inst_flat_off]
            if isinstance(raw_pair_ids, list):
                seq = raw_pair_ids[:M]
            else:
                seq = [[] for _ in range(M)]
            for j in range(M):
                cur = seq[j] if j < len(seq) and isinstance(seq[j], list) else []
                valid = []
                for x in cur:
                    try:
                        xv = int(x)
                    except Exception:
                        continue
                    if xv >= 0 and xv < E:
                        valid.append(xv + int(inter_pair_off))
                flat.extend(valid)
                ptr.append(ptr[-1] + len(valid))
            inter_inst_pair_flat_parts.append(torch.as_tensor(flat, dtype=torch.long))
            inter_inst_pair_ptr_parts.append(torch.as_tensor(ptr, dtype=torch.long))
            inter_inst_flat_off = int(ptr[-1])
        inter_pair_off += int(E)
    inter_pair_lig_atom_index = torch.cat(inter_lig_parts, dim=0) if len(inter_lig_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    inter_pair_res_index = torch.cat(inter_res_parts, dim=0) if len(inter_res_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    inter_pair_type_bits = torch.cat(inter_bits_parts, dim=0) if len(inter_bits_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    inter_pair_type_mask = torch.cat(inter_mask_parts, dim=0) if len(inter_mask_parts) > 0 else torch.zeros((0, type_dim), dtype=torch.uint8)
    inter_pair_min_dist = torch.cat(inter_dist_parts, dim=0) if len(inter_dist_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    inter_pair_conf = torch.cat(inter_conf_parts, dim=0) if len(inter_conf_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    inter_pair_batch = torch.cat(inter_batch_parts, dim=0) if len(inter_batch_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    inter_inst_type_id = torch.cat(inter_inst_type_parts, dim=0) if len(inter_inst_type_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    inter_inst_res_index = torch.cat(inter_inst_res_parts, dim=0) if len(inter_inst_res_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    if len(inter_inst_pair_ptr_parts) > 0:
        ptrs = [inter_inst_pair_ptr_parts[0]]
        for p in inter_inst_pair_ptr_parts[1:]:
            ptrs.append(p[1:])
        inter_inst_pair_ptr = torch.cat(ptrs, dim=0)
    else:
        inter_inst_pair_ptr = torch.zeros((1,), dtype=torch.long)
    inter_inst_pair_index_flat = torch.cat(inter_inst_pair_flat_parts, dim=0) if len(inter_inst_pair_flat_parts) > 0 else torch.zeros((0,), dtype=torch.long)
    inter_inst_distance = torch.cat(inter_inst_dist_parts, dim=0) if len(inter_inst_dist_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    inter_inst_angle = torch.cat(inter_inst_angle_parts, dim=0) if len(inter_inst_angle_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    inter_inst_angle2 = torch.cat(inter_inst_angle2_parts, dim=0) if len(inter_inst_angle2_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    inter_inst_offset = torch.cat(inter_inst_offset_parts, dim=0) if len(inter_inst_offset_parts) > 0 else torch.zeros((0,), dtype=torch.float32)
    inter_inst_batch = torch.cat(inter_inst_batch_parts, dim=0) if len(inter_inst_batch_parts) > 0 else torch.zeros((0,), dtype=torch.long)

    # CoFlowDock apo-to-holo sidecars.  CacheGraphDataset prefixes loaded sidecar
    # keys with "sidecar_"; here we normalize them into batch-level tensors.
    def _coflow_res_2d(key: str, width: int) -> torch.Tensor:
        parts = []
        for it, nr in zip(items, n_res.tolist()):
            x = it.graph.get(f"sidecar_{key}", None)
            xx = _fix_2d_lastdim(x, width, dtype=torch.float32)
            if int(xx.shape[0]) != int(nr):
                xx = torch.zeros((int(nr), width), dtype=torch.float32)
            parts.append(xx)
        return torch.cat(parts, dim=0) if parts else torch.zeros((0, width), dtype=torch.float32)

    def _coflow_res_1d(key: str, dtype: torch.dtype, fill_value: float = 0.0) -> torch.Tensor:
        parts = []
        for it, nr in zip(items, n_res.tolist()):
            parts.append(_fix_1d(it.graph.get(f"sidecar_{key}", None), int(nr), dtype=dtype, fill_value=fill_value))
        return torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=dtype)

    def _coflow_res_3d(key: str, shape_tail: tuple[int, ...], dtype: torch.dtype = torch.float32) -> torch.Tensor:
        parts = []
        for it, nr in zip(items, n_res.tolist()):
            x = it.graph.get(f"sidecar_{key}", None)
            try:
                xx = torch.as_tensor(x, dtype=dtype)
            except Exception:
                xx = torch.zeros((0, *shape_tail), dtype=dtype)
            if tuple(xx.shape[1:]) != tuple(shape_tail) or int(xx.shape[0]) != int(nr):
                xx = torch.zeros((int(nr), *shape_tail), dtype=dtype)
            parts.append(xx)
        return torch.cat(parts, dim=0) if parts else torch.zeros((0, *shape_tail), dtype=dtype)

    def _coflow_batch_1d(key: str, dtype: torch.dtype, fill_value: float = 0.0) -> torch.Tensor:
        parts = []
        for it in items:
            parts.append(_fix_1d(it.graph.get(f"sidecar_{key}", None), 1, dtype=dtype, fill_value=fill_value))
        return torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=dtype)

    def _coflow_batch_2d(key: str, width: int, fill_value: float = 0.0) -> torch.Tensor:
        parts = []
        for _bidx, it in enumerate(items):
            x = _fix_2d_lastdim(it.graph.get(f"sidecar_{key}", None), width, dtype=torch.float32)
            if int(x.shape[0]) != 1:
                x = torch.full((1, width), fill_value, dtype=torch.float32)
            parts.append(x)
        return torch.cat(parts, dim=0) if parts else torch.zeros((0, width), dtype=torch.float32)

    def _coflow_atom_2d(key: str) -> torch.Tensor:
        parts = []
        for it, na in zip(items, n_atom.tolist()):
            x = _fix_2d_lastdim(it.graph.get(f"sidecar_{key}", None), 3, dtype=torch.float32)
            if int(x.shape[0]) != int(na):
                x = torch.zeros((int(na), 3), dtype=torch.float32)
            parts.append(x)
        return torch.cat(parts, dim=0) if parts else torch.zeros((0, 3), dtype=torch.float32)

    def _coflow_anchor_1d(key: str, dtype: torch.dtype, fill_value: float = 0.0) -> torch.Tensor:
        parts = []
        for it, na in zip(items, n_anchor.tolist()):
            parts.append(_fix_1d(it.graph.get(f"sidecar_{key}", None), int(na), dtype=dtype, fill_value=fill_value))
        return torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=dtype)

    def _coflow_anchor_2d(key: str, width: int) -> torch.Tensor:
        parts = []
        for it, na in zip(items, n_anchor.tolist()):
            x = _fix_2d_lastdim(it.graph.get(f"sidecar_{key}", None), width, dtype=torch.float32)
            if int(x.shape[0]) != int(na):
                x = torch.zeros((int(na), width), dtype=torch.float32)
            parts.append(x)
        return torch.cat(parts, dim=0) if parts else torch.zeros((0, width), dtype=torch.float32)

    def _coflow_chi_1d(key: str, dtype: torch.dtype, fill_value: float = 0.0) -> torch.Tensor:
        parts = []
        for it, nchi in zip(items, n_chi.tolist()):
            parts.append(_fix_1d(it.graph.get(f"sidecar_{key}", None), int(nchi), dtype=dtype, fill_value=fill_value))
        return torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=dtype)

    def _coflow_lig_torsion_1d(key: str, dtype: torch.dtype, fill_value: float = 0.0) -> torch.Tensor:
        parts = []
        for it in items:
            rot = it.graph.get("rotatable_bonds", torch.zeros((0, 2), dtype=torch.long))
            T = int(rot.shape[0]) if torch.is_tensor(rot) and rot.ndim == 2 else 0
            parts.append(_fix_1d(it.graph.get(f"sidecar_{key}", None), T, dtype=dtype, fill_value=fill_value))
        return torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=dtype)

    def _coflow_sidecar_field_present(key: str) -> bool:
        """Return true when any sample explicitly owns this sidecar field.

        Numerical zero is a valid target or an intentional disable mask.  It
        must never be reinterpreted as a missing artifact.
        """

        return any(f"sidecar_{key}" in it.graph for it in items)

    def _coflow_batch_var_points(key: str) -> tuple[torch.Tensor, torch.Tensor]:
        parts: list[torch.Tensor] = []
        max_p = 0
        for it in items:
            x = _fix_2d_lastdim(it.graph.get(f"sidecar_{key}", None), 3, dtype=torch.float32)
            parts.append(x)
            max_p = max(max_p, int(x.shape[0]))
        if max_p <= 0:
            return torch.zeros((B, 0, 3), dtype=torch.float32), torch.zeros((B, 0), dtype=torch.uint8)
        out = torch.zeros((B, max_p, 3), dtype=torch.float32)
        mask = torch.zeros((B, max_p), dtype=torch.uint8)
        for bidx, x in enumerate(parts):
            n = min(int(x.shape[0]), max_p)
            if n > 0:
                out[bidx, :n] = x[:n]
                mask[bidx, :n] = 1
        return out, mask

    # Preserve the legacy CoFlow fields for existing dynamic losses. Build a
    # separate fail-closed Static endpoint view under an explicit apo-alignment
    # schema, so this Trunk fix cannot silently alter other training modes.
    coflow_holo_res_pos = _coflow_res_2d("holo_res_pos_aligned", 3)
    coflow_holo_res_valid = _coflow_res_1d("holo_res_valid", torch.uint8, 0)
    _static_residue_endpoint_selections = [
        select_static_residue_endpoint(it.graph, n_res=int(nr))
        for it, nr in zip(items, n_res.tolist())
    ]
    coflow_static_holo_res_pos = (
        torch.cat([sel.position for sel in _static_residue_endpoint_selections], dim=0)
        if _static_residue_endpoint_selections else torch.zeros((0, 3), dtype=torch.float32)
    )
    coflow_static_holo_res_valid = (
        torch.cat([sel.residue_valid.to(torch.uint8) for sel in _static_residue_endpoint_selections], dim=0)
        if _static_residue_endpoint_selections else torch.zeros((0,), dtype=torch.uint8)
    )
    coflow_holo_res_frame_contract_valid = torch.tensor(
        [int(sel.frame_contract_valid) for sel in _static_residue_endpoint_selections], dtype=torch.uint8
    )
    coflow_holo_res_endpoint_source_id = torch.tensor(
        [int(sel.source_id) for sel in _static_residue_endpoint_selections], dtype=torch.long
    )
    coflow_holo_res_endpoint_source = [sel.source for sel in _static_residue_endpoint_selections]
    coflow_holo_res_endpoint_schema = [sel.schema for sel in _static_residue_endpoint_selections]
    coflow_holo_res_endpoint_reason = [sel.reason for sel in _static_residue_endpoint_selections]
    coflow_res_frame_delta = _coflow_res_2d("res_frame_delta", 3)
    coflow_res_frame_disp = _coflow_res_1d("res_frame_disp", torch.float32, 0.0)
    coflow_stable_core_mask = _coflow_res_1d("stable_core_mask", torch.uint8, 0)
    coflow_pocket_mask = _coflow_res_1d("pocket_mask", torch.uint8, 0)
    coflow_gate_mask = _coflow_res_1d("gate_mask", torch.uint8, 0)
    coflow_moving_res_mask = _coflow_res_1d("moving_res_mask", torch.uint8, 0)
    coflow_chi1_delta_deg = _coflow_res_1d("chi1_delta_deg", torch.float32, 0.0)
    coflow_chi1_valid = _coflow_res_1d("chi1_valid", torch.uint8, 0)
    coflow_chi_delta_deg = _coflow_res_3d("chi_delta_deg", (4,), torch.float32)
    coflow_chi_valid = _coflow_res_3d("chi_valid", (4,), torch.uint8)
    coflow_chi_harmonic_coeff = _coflow_res_3d("chi_harmonic_coeff", (4, 3), torch.float32)
    coflow_res_frame_rotvec_delta = _coflow_res_2d("res_frame_rotvec_delta", 3)
    coflow_res_frame_rot_angle_deg = _coflow_res_1d("res_frame_rot_angle_deg", torch.float32, 0.0)
    coflow_res_frame_valid = _coflow_res_1d("res_frame_valid", torch.uint8, 0)
    coflow_res_frame_harmonic_coeff = _coflow_res_3d("res_frame_harmonic_coeff", (3, 3), torch.float32)
    coflow_clash_gate_mask = _coflow_res_1d("clash_gate_mask", torch.uint8, 0)
    coflow_chi_gate_mask = _coflow_res_1d("chi_gate_mask", torch.uint8, 0)
    coflow_moving_gate_mask = _coflow_res_1d("moving_gate_mask", torch.uint8, 0)
    coflow_entrance_gate_mask = _coflow_res_1d("entrance_gate_mask", torch.uint8, 0)
    coflow_loop_gate_mask = _coflow_res_1d("loop_gate_mask", torch.uint8, 0)
    coflow_block_candidate_mask = _coflow_res_1d("block_candidate_mask", torch.uint8, 0)
    coflow_hinge_candidate_mask = _coflow_res_1d("hinge_candidate_mask", torch.uint8, 0)
    coflow_apo_ligand_min_dist = _coflow_res_1d("apo_ligand_min_dist", torch.float32, 1e6)
    coflow_holo_ligand_min_dist = _coflow_res_1d("holo_ligand_min_dist", torch.float32, 1e6)
    coflow_case_type_id = torch.tensor([int(_fix_1d(it.graph.get("sidecar_case_type_id", None), 1, dtype=torch.long, fill_value=-1)[0].item()) for it in items], dtype=torch.long)

    coflow_qc_ok = _coflow_batch_1d("coflow_qc_ok", torch.uint8, 0)
    if int(coflow_qc_ok.numel()) == int(B) and int(coflow_qc_ok.long().sum().item()) <= 0:
        mapping_qc_ok = _coflow_batch_1d("qc_ok", torch.uint8, 0)
        if int(mapping_qc_ok.numel()) == int(B) and int(mapping_qc_ok.long().sum().item()) > 0:
            coflow_qc_ok = mapping_qc_ok
    coflow_use_coflow_loss = _coflow_batch_1d("use_coflow_loss", torch.uint8, 0)
    coflow_use_protein_frame_loss = _coflow_batch_1d("use_protein_frame_loss", torch.uint8, 0)
    coflow_use_chi_loss = _coflow_batch_1d("use_chi_loss", torch.uint8, 0)
    coflow_use_ligand_endpoint_loss = _coflow_batch_1d("use_ligand_endpoint_loss", torch.uint8, 0)
    coflow_use_ligand_path_soft_loss = _coflow_batch_1d("use_ligand_path_soft_loss", torch.uint8, 0)
    coflow_use_ligand_path_hard_loss = _coflow_batch_1d("use_ligand_path_hard_loss", torch.uint8, 0)
    coflow_use_cold_pair_loss = _coflow_batch_1d("use_cold_pair_loss", torch.uint8, 0)
    coflow_use_global_anchor_loss = _coflow_batch_1d("use_global_anchor_loss", torch.uint8, 0)
    coflow_sample_weight = _coflow_batch_1d("coflow_sample_weight", torch.float32, 0.0)
    if int(coflow_sample_weight.numel()) == int(B) and float(coflow_sample_weight.abs().sum().item()) <= 0.0:
        compat_sample_weight = _coflow_batch_1d("sample_weight", torch.float32, 0.0)
        if int(compat_sample_weight.numel()) == int(B) and float(compat_sample_weight.abs().sum().item()) > 0.0:
            coflow_sample_weight = compat_sample_weight
    coflow_legacy_sample_weight = _coflow_batch_1d("legacy_sample_weight", torch.float32, 1.0)
    coflow_ligand_path_trust_score = _coflow_batch_1d("ligand_path_trust_score", torch.float32, 0.0)
    coflow_ligand_path_endpoint_rmsd = _coflow_batch_1d("ligand_path_endpoint_rmsd", torch.float32, 0.0)
    coflow_ligand_projection_rmsd = _coflow_batch_1d("ligand_projection_rmsd", torch.float32, 0.0)
    coflow_ligand_matched_to_holo_rmsd = _coflow_batch_1d("ligand_matched_to_holo_rmsd", torch.float32, 0.0)
    coflow_ligand_seed_pos = _coflow_atom_2d("ligand_seed_pos")
    coflow_ligand_projected_pos = _coflow_atom_2d("ligand_projected_pos")
    coflow_ligand_online_decoy_template_pos = _coflow_atom_2d("ligand_online_decoy_template_pos")
    coflow_ligand_matched_seed_pos = _coflow_atom_2d("ligand_matched_seed_pos")
    coflow_ligand_holo_center_target = _coflow_batch_2d("ligand_holo_center_target", 3)
    coflow_anchor_label = _coflow_anchor_1d("anchor_label", torch.uint8, 0)
    coflow_negative_anchor_mask = _coflow_anchor_1d("negative_anchor_mask", torch.uint8, 0)
    coflow_anchor_dist_to_pocket = _coflow_anchor_1d("anchor_dist_to_pocket", torch.float32, 1e6)
    coflow_anchor_dist_to_entry = _coflow_anchor_1d("anchor_dist_to_entry", torch.float32, 1e6)
    coflow_anchor_dist_to_ligand_holo = _coflow_anchor_1d("anchor_dist_to_ligand_holo", torch.float32, 1e6)
    coflow_anchor_score_target = _coflow_anchor_1d("anchor_score_target", torch.float32, 0.0)
    coflow_far_to_entry_vector = _coflow_anchor_2d("far_to_entry_vector", 3)
    coflow_pocket_center_target = _coflow_batch_2d("pocket_center_target", 3)
    coflow_entry_center_target = _coflow_batch_2d("entry_center_target", 3)
    coflow_entry_direction_target = _coflow_batch_2d("entry_direction_target", 3)
    coflow_n_positive_anchors = _coflow_batch_1d("n_positive_anchors", torch.long, 0)
    coflow_n_negative_anchors = _coflow_batch_1d("n_negative_anchors", torch.long, 0)

    center_parts = []
    q_parts = []
    lig_holo_parts = []
    lig_atom_path_parts = []
    lig_torsion_path_parts = []
    lig_torsion_delta_parts = []
    lig_torsion_valid_parts = []
    protein_res_path_parts = []
    chi_path_parts = []
    path_valid_parts = []
    q_dense_parts = []
    lig_atom_dense_parts = []
    lig_torsion_dense_parts = []
    lig_torsion_harmonic_parts = []
    lig_torsion_delta_unwrapped_parts = []
    lig_torsion_direction_parts = []
    lig_torsion_flip_parts = []
    chi_dense_parts = []
    chi_delta_unwrapped_parts = []
    chi_direction_parts = []
    chi_flip_parts = []
    cold_protein_atom_pos_apo_parts = []
    cold_protein_atom_pos_holo_parts = []
    cold_protein_atom_valid_parts = []
    cold_protein_atom_res_parts = []
    cold_protein_atom_batch_parts = []
    cold_protein_atom_feat_parts = []
    cold_protein_atom_is_backbone_parts = []
    cold_protein_atom_is_sidechain_parts = []
    cold_protein_atom_feat_valid_parts = []
    cold_combined_atom_batch_parts = []
    cold_pair_index_parts = []
    cold_pair_type_parts = []
    cold_pair_d_target_parts = []
    cold_pair_weight_parts = []
    cold_pair_batch_parts = []
    J_early_parts = []
    J_late_parts = []
    vdw_excess_parts = []
    torsion_energy_parts = []
    cold_combined_atom_off = 0
    for bidx, (it, na, nr) in enumerate(zip(items, n_atom.tolist(), n_res.tolist())):
        c = _fix_2d_lastdim(it.graph.get("sidecar_ligand_center_B0_to_B5", None), 3, dtype=torch.float32)
        if int(c.shape[0]) != 6:
            c = torch.zeros((6, 3), dtype=torch.float32)
        center_parts.append(c.unsqueeze(0))

        q = _fix_2d_lastdim(it.graph.get("sidecar_q_B0_to_B5", None), 4, dtype=torch.float32)
        if int(q.shape[0]) != 6:
            q = torch.zeros((6, 4), dtype=torch.float32)
        q_parts.append(q.unsqueeze(0))

        lp = _fix_2d_lastdim(it.graph.get("sidecar_ligand_holo_pos_apo", None), 3, dtype=torch.float32)
        if int(lp.shape[0]) != int(na):
            lp = it.graph.get("lig_atom_pos_crystal", torch.zeros((int(na), 3), dtype=torch.float32)).to(torch.float32)
        lig_holo_parts.append(lp)

        lap = it.graph.get("sidecar_ligand_atom_pos_B0_to_B5", None)
        try:
            lap_t = torch.as_tensor(lap, dtype=torch.float32)
        except Exception:
            lap_t = torch.zeros((0, int(na), 3), dtype=torch.float32)
        if lap_t.ndim != 3 or int(lap_t.shape[0]) != 6 or int(lap_t.shape[1]) != int(na) or int(lap_t.shape[2]) != 3:
            # Fallback: rigidly translate endpoint ligand along center anchors.
            lp_center = lp.mean(dim=0, keepdim=True) if int(lp.shape[0]) == int(na) and int(na) > 0 else torch.zeros((1, 3), dtype=torch.float32)
            lap_t = (lp[None, :, :] - lp_center[None, :, :] + c[:, None, :]).to(torch.float32)
        lig_atom_path_parts.append(lap_t.permute(1, 0, 2).contiguous())  # [N,6,3]

        T = int(it.graph.get("rotatable_bonds", torch.zeros((0, 2), dtype=torch.long)).shape[0])
        ltp = it.graph.get("sidecar_ligand_torsion_B0_to_B5", None)
        try:
            ltp_t = torch.as_tensor(ltp, dtype=torch.float32)
        except Exception:
            ltp_t = torch.zeros((0, 0), dtype=torch.float32)
        if ltp_t.ndim != 2 or int(ltp_t.shape[0]) != 6 or int(ltp_t.shape[1]) != T:
            ltp_t = torch.zeros((6, T), dtype=torch.float32)
        lig_torsion_path_parts.append(ltp_t.t().contiguous())  # [T,6]
        ltd = _fix_1d(it.graph.get("sidecar_ligand_torsion_delta_deg", None), T, dtype=torch.float32, fill_value=0.0)
        ltv = _fix_1d(it.graph.get("sidecar_ligand_torsion_valid", None), T, dtype=torch.uint8, fill_value=0)
        lig_torsion_delta_parts.append(ltd)
        lig_torsion_valid_parts.append(ltv)

        prp = it.graph.get("sidecar_protein_res_pos_B0_to_B5", None)
        try:
            prp_t = torch.as_tensor(prp, dtype=torch.float32)
        except Exception:
            prp_t = torch.zeros((0, int(nr), 3), dtype=torch.float32)
        if prp_t.ndim != 3 or int(prp_t.shape[0]) != 6 or int(prp_t.shape[1]) != int(nr) or int(prp_t.shape[2]) != 3:
            prp_t = torch.zeros((6, int(nr), 3), dtype=torch.float32)
        protein_res_path_parts.append(prp_t.permute(1, 0, 2).contiguous())  # [R,6,3]

        cp = it.graph.get("sidecar_chi_B0_to_B5", None)
        try:
            cp_t = torch.as_tensor(cp, dtype=torch.float32)
        except Exception:
            cp_t = torch.zeros((0, int(nr), 4), dtype=torch.float32)
        if cp_t.ndim != 3 or int(cp_t.shape[0]) != 6 or int(cp_t.shape[1]) != int(nr) or int(cp_t.shape[2]) != 4:
            cp_t = torch.zeros((6, int(nr), 4), dtype=torch.float32)
        chi_path_parts.append(cp_t.permute(1, 0, 2).contiguous())  # [R,6,4]

        pv = _fix_1d(it.graph.get("sidecar_path_valid_mask_B0_to_B5", None), 6, dtype=torch.uint8, fill_value=0)
        path_valid_parts.append(pv.unsqueeze(0))

        qd = _fix_2d_lastdim(it.graph.get("sidecar_q_path", None), 4, dtype=torch.float32)
        if int(qd.shape[0]) <= 0:
            qd = q.clone()
        q_dense_parts.append(qd.unsqueeze(0))
        P = int(qd.shape[0])

        lad = it.graph.get("sidecar_ligand_atom_pos_path", None)
        try:
            lad_t = torch.as_tensor(lad, dtype=torch.float32)
        except Exception:
            lad_t = torch.zeros((0, int(na), 3), dtype=torch.float32)
        if lad_t.ndim != 3 or int(lad_t.shape[0]) != P or int(lad_t.shape[1]) != int(na) or int(lad_t.shape[2]) != 3:
            # fallback: interpolate B0-B5 atom anchors to dense q length by nearest/linear unavailable; use B0-B5 if P==6 otherwise zeros
            lad_t = torch.zeros((P, int(na), 3), dtype=torch.float32)
        lig_atom_dense_parts.append(lad_t.permute(1, 0, 2).contiguous())  # [N,P,3]

        ltdp = it.graph.get("sidecar_ligand_torsion_path", None)
        try:
            ltdp_t = torch.as_tensor(ltdp, dtype=torch.float32)
        except Exception:
            ltdp_t = torch.zeros((0, T), dtype=torch.float32)
        if ltdp_t.ndim != 2 or int(ltdp_t.shape[0]) != P or int(ltdp_t.shape[1]) != T:
            ltdp_t = torch.zeros((P, T), dtype=torch.float32)
        lig_torsion_dense_parts.append(ltdp_t.t().contiguous())  # [T,P]
        lhc = it.graph.get("sidecar_ligand_torsion_harmonic_coeff", None)
        try:
            lhc_t = torch.as_tensor(lhc, dtype=torch.float32)
        except Exception:
            lhc_t = torch.zeros((T, 3), dtype=torch.float32)
        if lhc_t.ndim != 2 or int(lhc_t.shape[0]) != T:
            lhc_t = torch.zeros((T, 3), dtype=torch.float32)
        elif int(lhc_t.shape[1]) != 3:
            if int(lhc_t.shape[1]) > 3:
                lhc_t = lhc_t[:, :3].contiguous()
            else:
                lhc_t = torch.cat([lhc_t, torch.zeros((T, 3 - int(lhc_t.shape[1])), dtype=torch.float32)], dim=1)
        lig_torsion_harmonic_parts.append(lhc_t.contiguous())
        lig_torsion_delta_unwrapped_parts.append(_fix_1d(it.graph.get("sidecar_ligand_torsion_delta_unwrapped_deg", None), T, dtype=torch.float32, fill_value=0.0))
        lig_torsion_direction_parts.append(_fix_1d(it.graph.get("sidecar_ligand_torsion_direction", None), T, dtype=torch.int8, fill_value=0))
        lig_torsion_flip_parts.append(_fix_1d(it.graph.get("sidecar_ligand_torsion_flip_class", None), T, dtype=torch.int8, fill_value=0))

        cd = it.graph.get("sidecar_chi_path", None)
        try:
            cd_t = torch.as_tensor(cd, dtype=torch.float32)
        except Exception:
            cd_t = torch.zeros((0, int(nr), 4), dtype=torch.float32)
        if cd_t.ndim != 3 or int(cd_t.shape[0]) != P or int(cd_t.shape[1]) != int(nr) or int(cd_t.shape[2]) != 4:
            cd_t = torch.zeros((P, int(nr), 4), dtype=torch.float32)
        chi_dense_parts.append(cd_t.permute(1, 0, 2).contiguous())
        cdu = it.graph.get("sidecar_chi_delta_unwrapped_deg", None)
        try:
            cdu_t = torch.as_tensor(cdu, dtype=torch.float32)
        except Exception:
            cdu_t = torch.zeros((int(nr), 4), dtype=torch.float32)
        if cdu_t.ndim != 2 or int(cdu_t.shape[0]) != int(nr) or int(cdu_t.shape[1]) != 4:
            cdu_t = torch.zeros((int(nr), 4), dtype=torch.float32)
        chi_delta_unwrapped_parts.append(cdu_t)
        chi_direction_parts.append(_coflow_res_3d("chi_direction", (4,), torch.int8)[sum(n_res.tolist()[:bidx]):sum(n_res.tolist()[:bidx+1])])
        chi_flip_parts.append(_coflow_res_3d("chi_flip_class", (4,), torch.int8)[sum(n_res.tolist()[:bidx]):sum(n_res.tolist()[:bidx+1])])

        cpa = _fix_2d_lastdim(it.graph.get("sidecar_cold_protein_atom_pos_apo", None), 3, dtype=torch.float32)
        cph = _fix_2d_lastdim(it.graph.get("sidecar_cold_protein_atom_pos_holo_aligned", None), 3, dtype=torch.float32)
        if int(cph.shape[0]) != int(cpa.shape[0]):
            cph = torch.zeros((int(cpa.shape[0]), 3), dtype=torch.float32)
        ncp = int(cpa.shape[0])
        cpv = _fix_1d(it.graph.get("sidecar_cold_protein_atom_valid", None), ncp, dtype=torch.uint8, fill_value=0)
        cpr = _offset_nonnegative(_fix_1d(it.graph.get("sidecar_cold_protein_atom_res_index", None), ncp, dtype=torch.long, fill_value=-1), int(res_off[bidx]))
        cfeat_raw = it.graph.get("sidecar_cold_protein_atom_feat", None)
        if torch.is_tensor(cfeat_raw) and cfeat_raw.ndim == 2 and int(cfeat_raw.shape[0]) == ncp:
            cfeat = cfeat_raw.to(torch.float32)
            cfeat_valid = torch.ones((ncp,), dtype=torch.uint8)
        else:
            # Do not silently borrow protein_atom_static features here.  The cold
            # holo-aligned atom list can have a different count/order from the
            # static apo atom table; legacy reuse is allowed only by an explicit
            # trainer-level trust flag.  Keep zero rows and mark them invalid so
            # affinity diagnostics expose unrepaired caches.
            sfeat = it.graph.get("sidecar_prot_atom_feat", None)
            fallback_dim = int(sfeat.shape[-1]) if torch.is_tensor(sfeat) and sfeat.ndim == 2 else 17
            cfeat = torch.zeros((ncp, max(0, fallback_dim)), dtype=torch.float32)
            cfeat_valid = torch.zeros((ncp,), dtype=torch.uint8)
        cbb_raw = it.graph.get("sidecar_cold_protein_atom_is_backbone", None)
        csc_raw = it.graph.get("sidecar_cold_protein_atom_is_sidechain", None)
        if not (torch.is_tensor(cbb_raw) and int(cbb_raw.numel()) == ncp):
            cbb_raw = torch.zeros((ncp,), dtype=torch.uint8)
        if not (torch.is_tensor(csc_raw) and int(csc_raw.numel()) == ncp):
            csc_raw = torch.zeros((ncp,), dtype=torch.uint8)
        cold_protein_atom_pos_apo_parts.append(cpa)
        cold_protein_atom_pos_holo_parts.append(cph)
        cold_protein_atom_valid_parts.append(cpv)
        cold_protein_atom_res_parts.append(cpr)
        cold_protein_atom_batch_parts.append(torch.full((ncp,), int(bidx), dtype=torch.long))
        cold_protein_atom_feat_parts.append(cfeat)
        cold_protein_atom_is_backbone_parts.append(_fix_1d(cbb_raw, ncp, dtype=torch.uint8, fill_value=0))
        cold_protein_atom_is_sidechain_parts.append(_fix_1d(csc_raw, ncp, dtype=torch.uint8, fill_value=0))
        cold_protein_atom_feat_valid_parts.append(cfeat_valid)
        cold_combined_atom_batch_parts.append(torch.full((ncp + int(na),), int(bidx), dtype=torch.long))

        cpi = it.graph.get("sidecar_cold_pair_index", None)
        try:
            cpi_raw = torch.as_tensor(cpi, dtype=torch.long).view(-1, 2)
        except Exception:
            cpi_raw = torch.zeros((0, 2), dtype=torch.long)
        if int(cpi_raw.shape[0]) > 0:
            local_limit = int(ncp + int(na))
            valid_pair = (cpi_raw >= 0).all(dim=1) & (cpi_raw < local_limit).all(dim=1) & (local_limit > 0)
            cpi_t = cpi_raw[valid_pair] + int(cold_combined_atom_off)
        else:
            valid_pair = torch.zeros((0,), dtype=torch.bool)
            cpi_t = torch.zeros((0, 2), dtype=torch.long)
        cold_pair_index_parts.append(cpi_t)
        cpt = _fix_1d(it.graph.get("sidecar_cold_pair_type", None), int(cpi_raw.shape[0]), dtype=torch.long, fill_value=-1)
        if int(cpt.shape[0]) == int(valid_pair.shape[0]):
            cpt = cpt[valid_pair]
        else:
            cpt = torch.zeros((int(cpi_t.shape[0]),), dtype=torch.long)
        cold_pair_type_parts.append(cpt)
        cpdt = it.graph.get("sidecar_cold_pair_d_target_path", None)
        try:
            cpdt_t = torch.as_tensor(cpdt, dtype=torch.float32)
        except Exception:
            cpdt_t = torch.zeros((P, int(cpi_raw.shape[0])), dtype=torch.float32)
        if cpdt_t.ndim == 2 and int(cpdt_t.shape[1]) == int(cpi_raw.shape[0]) and int(valid_pair.shape[0]) == int(cpi_raw.shape[0]):
            cpdt_t = cpdt_t[:, valid_pair]
        if cpdt_t.ndim != 2 or int(cpdt_t.shape[1]) != int(cpi_t.shape[0]):
            cpdt_t = torch.zeros((P, int(cpi_t.shape[0])), dtype=torch.float32)
        cold_pair_d_target_parts.append(cpdt_t.t().contiguous()) # [M,P]
        cpw = _fix_1d(it.graph.get("sidecar_cold_pair_weight", None), int(cpi_raw.shape[0]), dtype=torch.float32, fill_value=0.0)
        if int(cpw.shape[0]) == int(valid_pair.shape[0]):
            cpw = cpw[valid_pair]
        else:
            cpw = torch.zeros((int(cpi_t.shape[0]),), dtype=torch.float32)
        cold_pair_weight_parts.append(cpw)
        cold_pair_batch_parts.append(torch.full((int(cpi_t.shape[0]),), int(bidx), dtype=torch.long))
        J_early_parts.append(_fix_1d(it.graph.get("sidecar_J_early_path", None), P, dtype=torch.float32, fill_value=0.0).unsqueeze(0))
        J_late_parts.append(_fix_1d(it.graph.get("sidecar_J_late_path", None), P, dtype=torch.float32, fill_value=0.0).unsqueeze(0))
        vdw_excess_parts.append(_fix_1d(it.graph.get("sidecar_vdw_excess_path", None), P, dtype=torch.float32, fill_value=0.0).unsqueeze(0))
        torsion_energy_parts.append(_fix_1d(it.graph.get("sidecar_torsion_energy_path", None), P, dtype=torch.float32, fill_value=0.0).unsqueeze(0))
        cold_combined_atom_off += int(ncp + int(na))

    coflow_q_B0_to_B5 = torch.cat(q_parts, dim=0) if q_parts else torch.zeros((0, 6, 4), dtype=torch.float32)
    coflow_ligand_center_B0_to_B5 = torch.cat(center_parts, dim=0) if center_parts else torch.zeros((0, 6, 3), dtype=torch.float32)
    coflow_ligand_holo_pos_apo = torch.cat(lig_holo_parts, dim=0) if lig_holo_parts else torch.zeros((0, 3), dtype=torch.float32)
    coflow_ligand_atom_pos_B0_to_B5 = torch.cat(lig_atom_path_parts, dim=0) if lig_atom_path_parts else torch.zeros((0, 6, 3), dtype=torch.float32)
    coflow_ligand_torsion_B0_to_B5 = torch.cat(lig_torsion_path_parts, dim=0) if lig_torsion_path_parts else torch.zeros((0, 6), dtype=torch.float32)
    coflow_ligand_torsion_delta_deg = torch.cat(lig_torsion_delta_parts, dim=0) if lig_torsion_delta_parts else torch.zeros((0,), dtype=torch.float32)
    coflow_ligand_torsion_valid = torch.cat(lig_torsion_valid_parts, dim=0) if lig_torsion_valid_parts else torch.zeros((0,), dtype=torch.uint8)
    coflow_protein_res_pos_B0_to_B5 = torch.cat(protein_res_path_parts, dim=0) if protein_res_path_parts else torch.zeros((0, 6, 3), dtype=torch.float32)
    coflow_chi_B0_to_B5 = torch.cat(chi_path_parts, dim=0) if chi_path_parts else torch.zeros((0, 6, 4), dtype=torch.float32)
    coflow_path_valid_mask_B0_to_B5 = torch.cat(path_valid_parts, dim=0) if path_valid_parts else torch.zeros((0, 6), dtype=torch.uint8)
    coflow_q_path = torch.cat(q_dense_parts, dim=0) if q_dense_parts else torch.zeros((0, 0, 4), dtype=torch.float32)
    coflow_ligand_atom_pos_path = torch.cat(lig_atom_dense_parts, dim=0) if lig_atom_dense_parts else torch.zeros((0, 0, 3), dtype=torch.float32)
    coflow_ligand_torsion_path = torch.cat(lig_torsion_dense_parts, dim=0) if lig_torsion_dense_parts else torch.zeros((0, 0), dtype=torch.float32)
    coflow_ligand_torsion_harmonic_coeff = torch.cat(lig_torsion_harmonic_parts, dim=0) if lig_torsion_harmonic_parts else torch.zeros((0, 3), dtype=torch.float32)
    coflow_ligand_torsion_delta_unwrapped_deg = torch.cat(lig_torsion_delta_unwrapped_parts, dim=0) if lig_torsion_delta_unwrapped_parts else torch.zeros((0,), dtype=torch.float32)
    coflow_ligand_torsion_direction = torch.cat(lig_torsion_direction_parts, dim=0) if lig_torsion_direction_parts else torch.zeros((0,), dtype=torch.int8)
    coflow_ligand_torsion_flip_class = torch.cat(lig_torsion_flip_parts, dim=0) if lig_torsion_flip_parts else torch.zeros((0,), dtype=torch.int8)
    coflow_chi_path = torch.cat(chi_dense_parts, dim=0) if chi_dense_parts else torch.zeros((0, 0, 4), dtype=torch.float32)
    coflow_chi_delta_unwrapped_deg = torch.cat(chi_delta_unwrapped_parts, dim=0) if chi_delta_unwrapped_parts else torch.zeros((0, 4), dtype=torch.float32)
    coflow_chi_direction = torch.cat(chi_direction_parts, dim=0) if chi_direction_parts else torch.zeros((0, 4), dtype=torch.int8)
    coflow_chi_flip_class = torch.cat(chi_flip_parts, dim=0) if chi_flip_parts else torch.zeros((0, 4), dtype=torch.int8)
    coflow_cold_protein_atom_pos_apo = torch.cat(cold_protein_atom_pos_apo_parts, dim=0) if cold_protein_atom_pos_apo_parts else torch.zeros((0, 3), dtype=torch.float32)
    coflow_cold_protein_atom_pos_holo_aligned = torch.cat(cold_protein_atom_pos_holo_parts, dim=0) if cold_protein_atom_pos_holo_parts else torch.zeros((0, 3), dtype=torch.float32)
    coflow_cold_protein_atom_valid = torch.cat(cold_protein_atom_valid_parts, dim=0) if cold_protein_atom_valid_parts else torch.zeros((0,), dtype=torch.uint8)
    coflow_cold_protein_atom_res_index = torch.cat(cold_protein_atom_res_parts, dim=0) if cold_protein_atom_res_parts else torch.zeros((0,), dtype=torch.long)
    coflow_cold_protein_atom_batch = torch.cat(cold_protein_atom_batch_parts, dim=0) if cold_protein_atom_batch_parts else torch.zeros((0,), dtype=torch.long)
    if cold_protein_atom_feat_parts:
        cold_feat_dim = max(int(x.shape[-1]) for x in cold_protein_atom_feat_parts if x.ndim == 2)
        fixed_cold_feat_parts = []
        for x in cold_protein_atom_feat_parts:
            if int(x.shape[-1]) == cold_feat_dim:
                fixed_cold_feat_parts.append(x)
            elif int(x.shape[-1]) > cold_feat_dim:
                fixed_cold_feat_parts.append(x[:, :cold_feat_dim])
            else:
                fixed_cold_feat_parts.append(torch.cat([x, torch.zeros((int(x.shape[0]), cold_feat_dim - int(x.shape[-1])), dtype=x.dtype)], dim=-1))
        coflow_cold_protein_atom_feat = torch.cat(fixed_cold_feat_parts, dim=0)
    else:
        coflow_cold_protein_atom_feat = torch.zeros((0, 0), dtype=torch.float32)
    coflow_cold_protein_atom_is_backbone = torch.cat(cold_protein_atom_is_backbone_parts, dim=0) if cold_protein_atom_is_backbone_parts else torch.zeros((0,), dtype=torch.uint8)
    coflow_cold_protein_atom_is_sidechain = torch.cat(cold_protein_atom_is_sidechain_parts, dim=0) if cold_protein_atom_is_sidechain_parts else torch.zeros((0,), dtype=torch.uint8)
    coflow_cold_protein_atom_feat_valid = torch.cat(cold_protein_atom_feat_valid_parts, dim=0) if cold_protein_atom_feat_valid_parts else torch.zeros((0,), dtype=torch.uint8)
    coflow_cold_combined_atom_batch = torch.cat(cold_combined_atom_batch_parts, dim=0) if cold_combined_atom_batch_parts else torch.zeros((0,), dtype=torch.long)
    coflow_cold_pair_index = torch.cat(cold_pair_index_parts, dim=0) if cold_pair_index_parts else torch.zeros((0, 2), dtype=torch.long)
    coflow_cold_pair_type = torch.cat(cold_pair_type_parts, dim=0) if cold_pair_type_parts else torch.zeros((0,), dtype=torch.long)
    coflow_cold_pair_d_target_path = torch.cat(cold_pair_d_target_parts, dim=0) if cold_pair_d_target_parts else torch.zeros((0, 0), dtype=torch.float32)
    coflow_cold_pair_weight = torch.cat(cold_pair_weight_parts, dim=0) if cold_pair_weight_parts else torch.zeros((0,), dtype=torch.float32)
    coflow_cold_pair_batch = torch.cat(cold_pair_batch_parts, dim=0) if cold_pair_batch_parts else torch.zeros((0,), dtype=torch.long)
    coflow_J_early_path = torch.cat(J_early_parts, dim=0) if J_early_parts else torch.zeros((0, 0), dtype=torch.float32)
    coflow_J_late_path = torch.cat(J_late_parts, dim=0) if J_late_parts else torch.zeros((0, 0), dtype=torch.float32)
    coflow_vdw_excess_path = torch.cat(vdw_excess_parts, dim=0) if vdw_excess_parts else torch.zeros((0, 0), dtype=torch.float32)
    coflow_torsion_energy_path = torch.cat(torsion_energy_parts, dim=0) if torsion_energy_parts else torch.zeros((0, 0), dtype=torch.float32)

    # CoFlowDock v0.5 optional sidecars.  These are deliberately optional so
    # old v0.4 caches remain usable.  v0.5 endpoint fields take precedence; v0.4
    # fields are only used as fallback for semantically equivalent targets.
    # Resolve the holo ligand endpoint independently for every complex.  The
    # old batch-global zero-sum fallback was unsafe for mixed batches because a
    # missing sample could keep an all-zero placeholder while another sample
    # made the batch sum nonzero.
    _static_endpoint_selections = [
        select_static_ligand_endpoint(it.graph, it.meta, n_atom=int(na))
        for it, na in zip(items, n_atom.tolist())
    ]
    coflow_v05_target_lig_holo_pos_apo = (
        torch.cat([sel.position for sel in _static_endpoint_selections], dim=0)
        if _static_endpoint_selections else torch.zeros((0, 3), dtype=torch.float32)
    )
    coflow_v05_lig_endpoint_valid_by_atom = (
        torch.cat([sel.atom_valid.to(torch.uint8) for sel in _static_endpoint_selections], dim=0)
        if _static_endpoint_selections else torch.zeros((0,), dtype=torch.uint8)
    )
    coflow_v05_lig_endpoint_valid_by_complex = torch.tensor(
        [int(sel.complex_valid) for sel in _static_endpoint_selections], dtype=torch.uint8
    )
    coflow_v05_lig_endpoint_frame_contract_valid = torch.tensor(
        [int(sel.frame_contract_valid) for sel in _static_endpoint_selections], dtype=torch.uint8
    )
    coflow_static_endpoint_same_frame_contract_valid = (
        coflow_v05_lig_endpoint_frame_contract_valid.to(torch.bool)
        & coflow_holo_res_frame_contract_valid.to(torch.bool)
    ).to(torch.uint8)
    coflow_v05_lig_endpoint_source_id = torch.tensor(
        [int(sel.source_id) for sel in _static_endpoint_selections], dtype=torch.long
    )
    coflow_v05_lig_endpoint_source = [sel.source for sel in _static_endpoint_selections]
    coflow_v05_lig_endpoint_schema = [sel.schema for sel in _static_endpoint_selections]
    coflow_v05_lig_endpoint_reason = [sel.reason for sel in _static_endpoint_selections]
    coflow_v05_target_lig_tr = _coflow_batch_2d("target_lig_tr", 3)
    coflow_v05_target_lig_rot = _coflow_batch_2d("target_lig_rot", 3)
    coflow_v05_target_lig_tor = _coflow_lig_torsion_1d("target_lig_tor", torch.float32, 0.0)

    coflow_v05_target_res_tr_by_res = _coflow_res_2d("target_res_tr_by_res", 3)
    if (
        not _coflow_sidecar_field_present("target_res_tr_by_res")
        and
        int(coflow_v05_target_res_tr_by_res.shape[0]) == int(coflow_res_frame_delta.shape[0])
        and float(coflow_v05_target_res_tr_by_res.abs().sum().item()) <= 0.0
        and float(coflow_res_frame_delta.abs().sum().item()) > 0.0
    ):
        coflow_v05_target_res_tr_by_res = coflow_res_frame_delta.clone()
    coflow_v05_target_res_rot_by_res = _coflow_res_2d("target_res_rot_by_res", 3)
    if (
        not _coflow_sidecar_field_present("target_res_rot_by_res")
        and
        int(coflow_v05_target_res_rot_by_res.shape[0]) == int(coflow_res_frame_rotvec_delta.shape[0])
        and float(coflow_v05_target_res_rot_by_res.abs().sum().item()) <= 0.0
        and float(coflow_res_frame_rotvec_delta.abs().sum().item()) > 0.0
    ):
        coflow_v05_target_res_rot_by_res = coflow_res_frame_rotvec_delta.clone()
    coflow_v05_target_res_frame_valid_mask = _coflow_res_1d("target_res_frame_valid_mask", torch.uint8, 0)
    if not _coflow_sidecar_field_present("target_res_frame_valid_mask"):
        coflow_v05_target_res_frame_valid_mask = (
            coflow_res_frame_valid.bool() & coflow_holo_res_valid.bool()
        ).to(torch.uint8)

    coflow_v05_target_chi_by_flex_chi = _coflow_chi_1d("target_chi_by_flex_chi", torch.float32, 0.0)
    coflow_v05_chi_apo_by_flex_chi = _coflow_chi_1d("chi_apo_by_flex_chi", torch.float32, 0.0)
    coflow_v05_chi_holo_by_flex_chi = _coflow_chi_1d("chi_holo_by_flex_chi", torch.float32, 0.0)
    coflow_v05_chi_delta_by_flex_chi = _coflow_chi_1d("chi_delta_by_flex_chi", torch.float32, 0.0)
    coflow_v05_chi_valid_by_flex_chi = _coflow_chi_1d("chi_valid_by_flex_chi", torch.uint8, 0)
    coflow_v05_chi_gate_by_flex_chi = _coflow_chi_1d("chi_gate_by_flex_chi", torch.uint8, 0)
    coflow_v05_chi_region_type_by_flex_chi = _coflow_chi_1d("chi_region_type_by_flex_chi", torch.long, 0)
    coflow_v05_chi_loss_weight_by_flex_chi = _coflow_chi_1d("chi_loss_weight_by_flex_chi", torch.float32, 0.0)
    if (
        not _coflow_sidecar_field_present("chi_loss_weight_by_flex_chi")
        and int(coflow_v05_chi_loss_weight_by_flex_chi.numel()) == int(chi_valid.numel())
    ):
        coflow_v05_chi_loss_weight_by_flex_chi = chi_valid.to(torch.float32)

    coflow_v05_res_region_type = _coflow_res_1d("res_region_type", torch.long, 0)
    coflow_v05_res_loss_weight = _coflow_res_1d("res_loss_weight", torch.float32, 0.0)
    if (
        not _coflow_sidecar_field_present("res_loss_weight")
        and int(coflow_v05_res_loss_weight.numel()) == int(coflow_v05_target_res_frame_valid_mask.numel())
    ):
        coflow_v05_res_loss_weight = coflow_v05_target_res_frame_valid_mask.to(torch.float32)
    coflow_v05_stable_core_mask = _coflow_res_1d("stable_core_mask", torch.uint8, 0)
    if not _coflow_sidecar_field_present("stable_core_mask"):
        coflow_v05_stable_core_mask = coflow_stable_core_mask.clone()
    coflow_v05_moving_res_mask = _coflow_res_1d("moving_res_mask", torch.uint8, 0)
    if not _coflow_sidecar_field_present("moving_res_mask"):
        coflow_v05_moving_res_mask = coflow_moving_res_mask.clone()
    coflow_v05_n_valid_res_frame_target = _coflow_batch_1d("n_valid_res_frame_target", torch.long, 0)
    if (
        not _coflow_sidecar_field_present("n_valid_res_frame_target")
        and int(coflow_v05_target_res_frame_valid_mask.numel()) > 0
    ):
        coflow_v05_n_valid_res_frame_target = torch.zeros((B,), dtype=torch.long)
        if int(res_batch.numel()) == int(coflow_v05_target_res_frame_valid_mask.numel()):
            coflow_v05_n_valid_res_frame_target.index_add_(0, res_batch.long(), coflow_v05_target_res_frame_valid_mask.long())
    coflow_v05_n_valid_flex_chi_target = _coflow_batch_1d("n_valid_flex_chi_target", torch.long, 0)
    if (
        not _coflow_sidecar_field_present("n_valid_flex_chi_target")
        and int(coflow_v05_chi_valid_by_flex_chi.numel()) > 0
    ):
        coflow_v05_n_valid_flex_chi_target = torch.zeros((B,), dtype=torch.long)
        if int(chi_batch.numel()) == int(coflow_v05_chi_valid_by_flex_chi.numel()):
            coflow_v05_n_valid_flex_chi_target.index_add_(0, chi_batch.long(), coflow_v05_chi_valid_by_flex_chi.long())
    coflow_v05_chi_target_abs_mean = _coflow_batch_1d("chi_target_abs_mean", torch.float32, 0.0)
    coflow_v05_res_frame_target_abs_mean = _coflow_batch_1d("res_frame_target_abs_mean", torch.float32, 0.0)
    _v05_lig_present = coflow_v05_lig_endpoint_valid_by_complex.to(torch.bool)
    coflow_v05_present = (
        (coflow_v05_n_valid_res_frame_target > 0)
        | (coflow_v05_n_valid_flex_chi_target > 0)
        | _v05_lig_present
    ).to(torch.uint8)

    coflow_region_type_by_res = _coflow_res_1d("region_type_by_res", torch.long, 0)
    explicit_region = int(coflow_region_type_by_res.abs().sum().item()) > 0
    coflow_contact_mask = _coflow_res_1d("contact_mask", torch.uint8, 0)
    coflow_packing_mask = _coflow_res_1d("packing_mask", torch.uint8, 0)
    coflow_region_gate_mask = _coflow_res_1d("gate_mask", torch.uint8, 0)
    coflow_tunnel_channel_mask = _coflow_res_1d("tunnel_channel_mask", torch.uint8, 0)
    coflow_coupling_mask = _coflow_res_1d("coupling_mask", torch.uint8, 0)
    coflow_region_stable_core_mask = _coflow_res_1d("region_stable_core_mask", torch.uint8, 0)
    coflow_region_moving_mask = _coflow_res_1d("region_moving_mask", torch.uint8, 0)
    if not explicit_region:
        coflow_contact_mask = (coflow_contact_mask.bool() | coflow_pocket_mask.bool()).to(torch.uint8)
        coflow_region_gate_mask = (coflow_region_gate_mask.bool() | coflow_gate_mask.bool() | coflow_entrance_gate_mask.bool()).to(torch.uint8)
        coflow_region_stable_core_mask = (coflow_region_stable_core_mask.bool() | coflow_stable_core_mask.bool()).to(torch.uint8)
        coflow_region_moving_mask = (coflow_region_moving_mask.bool() | coflow_moving_res_mask.bool()).to(torch.uint8)
        coflow_region_type_by_res = torch.zeros_like(coflow_region_type_by_res)
        coflow_region_type_by_res = torch.where(coflow_contact_mask.bool(), torch.ones_like(coflow_region_type_by_res), coflow_region_type_by_res)
        coflow_region_type_by_res = torch.where(coflow_packing_mask.bool(), torch.full_like(coflow_region_type_by_res, 2), coflow_region_type_by_res)
        coflow_region_type_by_res = torch.where(coflow_region_gate_mask.bool(), torch.full_like(coflow_region_type_by_res, 3), coflow_region_type_by_res)
        coflow_region_type_by_res = torch.where(coflow_tunnel_channel_mask.bool(), torch.full_like(coflow_region_type_by_res, 4), coflow_region_type_by_res)
        coflow_region_type_by_res = torch.where(coflow_coupling_mask.bool(), torch.full_like(coflow_region_type_by_res, 5), coflow_region_type_by_res)
        coflow_region_type_by_res = torch.where(coflow_region_stable_core_mask.bool(), torch.full_like(coflow_region_type_by_res, 6), coflow_region_type_by_res)
    coflow_pocket_type_id = _coflow_batch_1d("pocket_type_id", torch.long, 0)
    coflow_openability_score = _coflow_batch_1d("openability_score", torch.float32, 0.0)
    coflow_apo_clash_at_holo_pose = _coflow_batch_1d("apo_clash_at_holo_pose", torch.float32, 0.0)
    coflow_pocket_depth = _coflow_batch_1d("pocket_depth", torch.float32, 0.0)
    coflow_buriedness_score = _coflow_batch_1d("buriedness_score", torch.float32, 0.0)
    coflow_entry_accessibility_score = _coflow_batch_1d("entry_accessibility_score", torch.float32, 0.0)
    coflow_conserved_score = _coflow_res_1d("conserved_score", torch.float32, 0.0)
    coflow_key_residue_score = _coflow_res_1d("key_residue_score", torch.float32, 0.0)
    coflow_mutation_sensitive_score = _coflow_res_1d("mutation_sensitive_score", torch.float32, 0.0)

    coflow_surface_anchor_pos = _coflow_batch_2d("surface_anchor_pos", 3)
    coflow_entry_anchor_pos = _coflow_batch_2d("entry_anchor_pos", 3)
    if float(coflow_entry_anchor_pos.abs().sum().item()) <= 0.0 and float(coflow_entry_center_target.abs().sum().item()) > 0.0:
        coflow_entry_anchor_pos = coflow_entry_center_target.clone()
    coflow_entry_to_pocket_vector = _coflow_batch_2d("entry_to_pocket_vector", 3)
    if float(coflow_entry_to_pocket_vector.abs().sum().item()) <= 0.0 and float((coflow_pocket_center_target - coflow_entry_anchor_pos).abs().sum().item()) > 0.0:
        coflow_entry_to_pocket_vector = coflow_pocket_center_target - coflow_entry_anchor_pos
    coflow_tunnel_path_points, coflow_tunnel_path_mask = _coflow_batch_var_points("tunnel_path_points")
    coflow_bottleneck_res_mask = _coflow_res_1d("bottleneck_res_mask", torch.uint8, 0)
    coflow_path_progress_soft_target = _coflow_batch_1d("path_progress_soft_target", torch.float32, 0.0)
    coflow_anchor_entry_label = _coflow_anchor_1d("anchor_entry_label", torch.uint8, 0)
    if int(coflow_anchor_entry_label.long().sum().item()) <= 0 and int(coflow_anchor_label.long().sum().item()) > 0:
        coflow_anchor_entry_label = coflow_anchor_label.clone()

    return PackedBatch(
        complex_id=complex_id,
        source_root_name=source_root_name,
        source_cache_root=source_cache_root,
        affinity_pdb_id=affinity_pdb_id,
        affinity_raw_type=affinity_raw_type,
        affinity_raw_value=affinity_raw_value,
        affinity_label=affinity_label,
        affinity_mask=affinity_mask,
        affinity_type_id=affinity_type_id,
        affinity_type_class_id=affinity_type_class_id,
        n_atom=n_atom,
        n_res=n_res,
        n_anchor=n_anchor,
        atom_batch=atom_batch,
        res_batch=res_batch,
        anchor_batch=anchor_batch,
        lig_atom_feat=lig_atom_feat,
        prot_res_feat=prot_res_feat,
        anchor_feat=anchor_feat,
        lig_atom_pos_seed=lig_atom_pos_seed,
        static_lig_atom_pos_seed=static_lig_atom_pos_seed,
        static_lig_atom_seed_valid=static_lig_atom_seed_valid,
        static_lig_atom_seed_energy=static_lig_atom_seed_energy,
        static_lig_atom_seed_pool_index=static_lig_atom_seed_pool_index,
        lig_atom_pos_proj=lig_atom_pos_proj,
        lig_atom_pos_crystal=lig_atom_pos_crystal,
        proj_rmsd=proj_rmsd,
        rigid_only_rmsd=rigid_only_rmsd,
        prot_res_pos=prot_res_pos,
        anchor_pos=anchor_pos,
        lig_bond_edge_index=lig_bond_edge_index,
        lig_bond_edge_attr=lig_bond_edge_attr,
        prot_res_edge_index=prot_res_edge_index,
        prot_res_edge_attr=prot_res_edge_attr,
        prot_res_edge_type=prot_res_edge_type,
        edge_anchor_res_index=edge_anchor_res_index,
        edge_anchor_res_weight=edge_anchor_res_weight,
        sidecar_esm_res_emb=sidecar_esm_res_emb,
        sidecar_lig_vdw_radius=sidecar_lig_vdw_radius,
        sidecar_lig_partial_charge=sidecar_lig_partial_charge,
        sidecar_lig_vdw_epsilon=sidecar_lig_vdw_epsilon,
        sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
        sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
        sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
        sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
        sidecar_lig_dir_ref=sidecar_lig_dir_ref,
        sidecar_prot_site_pos=sidecar_prot_site_pos,
        sidecar_prot_site_dir=sidecar_prot_site_dir,
        sidecar_prot_site_type=sidecar_prot_site_type,
        sidecar_prot_site_charge=sidecar_prot_site_charge,
        sidecar_prot_site_vdw_radius=sidecar_prot_site_vdw_radius,
        sidecar_prot_site_vdw_epsilon=sidecar_prot_site_vdw_epsilon,
        sidecar_prot_site_valid=sidecar_prot_site_valid,
        sidecar_site2res_index=sidecar_site2res_index,
        prot_site_batch=prot_site_batch,
        sidecar_rdkit_theta_crystal=sidecar_rdkit_theta_crystal,
        sidecar_rdkit_theta_crystal_valid=sidecar_rdkit_theta_crystal_valid,
        sidecar_rdkit_theta_pool=sidecar_rdkit_theta_pool,
        sidecar_rdkit_theta_valid_mask=sidecar_rdkit_theta_valid_mask,
        sidecar_rdkit_conf_weight=sidecar_rdkit_conf_weight,
        sidecar_rdkit_conf_energy=sidecar_rdkit_conf_energy,
        sidecar_rdkit_conf_source=sidecar_rdkit_conf_source,
        sidecar_rdkit_version=sidecar_rdkit_version,
        sidecar_rdkit_crystal_theta_convention=sidecar_rdkit_crystal_theta_convention,
        sidecar_rdkit_pool_theta_convention=sidecar_rdkit_pool_theta_convention,
        sidecar_rdkit_schema_rotatable_bonds=sidecar_rdkit_schema_rotatable_bonds,
        sidecar_rdkit_schema_torsion_dihedral_quads=sidecar_rdkit_schema_torsion_dihedral_quads,
        sidecar_rdkit_n_confs=sidecar_rdkit_n_confs,
        sidecar_rdkit_alignment_ok=sidecar_rdkit_alignment_ok,
        sidecar_rdkit_has_pool=sidecar_rdkit_has_pool,
        rotatable_bonds=rotatable_bonds,
        torsion_group_index=torsion_group_index,
        torsion_group_tid=torsion_group_tid,
        torsion_batch=torsion_batch,
        torsion_dihedral_quads=torsion_dihedral_quads,
        prot_atom_pos=prot_atom_pos,
        prot_atom_feat=prot_atom_feat,
        prot_atom_res_index=prot_atom_res_index,
        prot_atom_bond_index=prot_atom_bond_index,
        prot_atom_bond_order=prot_atom_bond_order,
        prot_atom_is_backbone=prot_atom_is_backbone,
        prot_atom_is_sidechain=prot_atom_is_sidechain,
        prot_atom_batch=prot_atom_batch,
        flex_atom_pos_gt=flex_atom_pos_gt,
        flex_atom_parent_res_index=flex_atom_parent_res_index,
        flex_atom_res_index_local=flex_atom_res_index_local,
        flex_atom_res_index_closure_local=flex_atom_res_index_closure_local,
        flex_atom_is_support_context=flex_atom_is_support_context,
        flex_atom_bond_index=flex_atom_bond_index,
        flex_atom_bond_order=flex_atom_bond_order,
        flex_atom_batch=flex_atom_batch,
        chi_res_index=chi_res_index,
        chi_res_local_index=chi_res_local_index,
        chi_axis_bond_index=chi_axis_bond_index,
        chi_dihedral_quads=chi_dihedral_quads,
        chi_atom_index=chi_atom_index,
        chi_atom_ptr=chi_atom_ptr,
        chi_init_deg=chi_init_deg,
        chi_valid=chi_valid,
        chi_active_mask=chi_active_mask,
        chi_core_mask=chi_core_mask,
        chi_outer_mask=chi_outer_mask,
        chi_batch=chi_batch,
        inter_pair_lig_atom_index=inter_pair_lig_atom_index,
        inter_pair_res_index=inter_pair_res_index,
        inter_pair_type_bits=inter_pair_type_bits,
        inter_pair_type_mask=inter_pair_type_mask,
        inter_pair_min_dist=inter_pair_min_dist,
        inter_pair_conf=inter_pair_conf,
        inter_pair_batch=inter_pair_batch,
        inter_inst_type_id=inter_inst_type_id,
        inter_inst_res_index=inter_inst_res_index,
        inter_inst_pair_index_flat=inter_inst_pair_index_flat,
        inter_inst_pair_ptr=inter_inst_pair_ptr,
        inter_inst_distance=inter_inst_distance,
        inter_inst_angle=inter_inst_angle,
        inter_inst_angle2=inter_inst_angle2,
        inter_inst_offset=inter_inst_offset,
        inter_inst_batch=inter_inst_batch,
        coflow_holo_res_pos=coflow_holo_res_pos,
        coflow_holo_res_valid=coflow_holo_res_valid,
        coflow_static_holo_res_pos=coflow_static_holo_res_pos,
        coflow_static_holo_res_valid=coflow_static_holo_res_valid,
        coflow_holo_res_frame_contract_valid=coflow_holo_res_frame_contract_valid,
        coflow_holo_res_endpoint_source_id=coflow_holo_res_endpoint_source_id,
        coflow_holo_res_endpoint_source=coflow_holo_res_endpoint_source,
        coflow_holo_res_endpoint_schema=coflow_holo_res_endpoint_schema,
        coflow_holo_res_endpoint_reason=coflow_holo_res_endpoint_reason,
        coflow_res_frame_delta=coflow_res_frame_delta,
        coflow_res_frame_disp=coflow_res_frame_disp,
        coflow_stable_core_mask=coflow_stable_core_mask,
        coflow_pocket_mask=coflow_pocket_mask,
        coflow_gate_mask=coflow_gate_mask,
        coflow_moving_res_mask=coflow_moving_res_mask,
        coflow_chi1_delta_deg=coflow_chi1_delta_deg,
        coflow_chi1_valid=coflow_chi1_valid,
        coflow_chi_delta_deg=coflow_chi_delta_deg,
        coflow_chi_valid=coflow_chi_valid,
        coflow_chi_harmonic_coeff=coflow_chi_harmonic_coeff,
        coflow_res_frame_rotvec_delta=coflow_res_frame_rotvec_delta,
        coflow_res_frame_rot_angle_deg=coflow_res_frame_rot_angle_deg,
        coflow_res_frame_valid=coflow_res_frame_valid,
        coflow_res_frame_harmonic_coeff=coflow_res_frame_harmonic_coeff,
        coflow_clash_gate_mask=coflow_clash_gate_mask,
        coflow_chi_gate_mask=coflow_chi_gate_mask,
        coflow_moving_gate_mask=coflow_moving_gate_mask,
        coflow_entrance_gate_mask=coflow_entrance_gate_mask,
        coflow_loop_gate_mask=coflow_loop_gate_mask,
        coflow_block_candidate_mask=coflow_block_candidate_mask,
        coflow_hinge_candidate_mask=coflow_hinge_candidate_mask,
        coflow_apo_ligand_min_dist=coflow_apo_ligand_min_dist,
        coflow_holo_ligand_min_dist=coflow_holo_ligand_min_dist,
        coflow_case_type_id=coflow_case_type_id,
        coflow_q_B0_to_B5=coflow_q_B0_to_B5,
        coflow_ligand_center_B0_to_B5=coflow_ligand_center_B0_to_B5,
        coflow_ligand_atom_pos_B0_to_B5=coflow_ligand_atom_pos_B0_to_B5,
        coflow_ligand_torsion_B0_to_B5=coflow_ligand_torsion_B0_to_B5,
        coflow_ligand_torsion_delta_deg=coflow_ligand_torsion_delta_deg,
        coflow_ligand_torsion_valid=coflow_ligand_torsion_valid,
        coflow_ligand_holo_pos_apo=coflow_ligand_holo_pos_apo,
        coflow_protein_res_pos_B0_to_B5=coflow_protein_res_pos_B0_to_B5,
        coflow_chi_B0_to_B5=coflow_chi_B0_to_B5,
        coflow_path_valid_mask_B0_to_B5=coflow_path_valid_mask_B0_to_B5,
        coflow_qc_ok=coflow_qc_ok,
        coflow_use_coflow_loss=coflow_use_coflow_loss,
        coflow_use_protein_frame_loss=coflow_use_protein_frame_loss,
        coflow_use_chi_loss=coflow_use_chi_loss,
        coflow_use_ligand_endpoint_loss=coflow_use_ligand_endpoint_loss,
        coflow_use_ligand_path_soft_loss=coflow_use_ligand_path_soft_loss,
        coflow_use_ligand_path_hard_loss=coflow_use_ligand_path_hard_loss,
        coflow_use_cold_pair_loss=coflow_use_cold_pair_loss,
        coflow_use_global_anchor_loss=coflow_use_global_anchor_loss,
        coflow_sample_weight=coflow_sample_weight,
        coflow_legacy_sample_weight=coflow_legacy_sample_weight,
        coflow_ligand_path_trust_score=coflow_ligand_path_trust_score,
        coflow_ligand_path_endpoint_rmsd=coflow_ligand_path_endpoint_rmsd,
        coflow_ligand_projection_rmsd=coflow_ligand_projection_rmsd,
        coflow_ligand_matched_to_holo_rmsd=coflow_ligand_matched_to_holo_rmsd,
        coflow_ligand_seed_pos=coflow_ligand_seed_pos,
        coflow_ligand_projected_pos=coflow_ligand_projected_pos,
        coflow_ligand_online_decoy_template_pos=coflow_ligand_online_decoy_template_pos,
        coflow_ligand_matched_seed_pos=coflow_ligand_matched_seed_pos,
        coflow_ligand_holo_center_target=coflow_ligand_holo_center_target,
        coflow_anchor_label=coflow_anchor_label,
        coflow_negative_anchor_mask=coflow_negative_anchor_mask,
        coflow_anchor_dist_to_pocket=coflow_anchor_dist_to_pocket,
        coflow_anchor_dist_to_entry=coflow_anchor_dist_to_entry,
        coflow_anchor_dist_to_ligand_holo=coflow_anchor_dist_to_ligand_holo,
        coflow_anchor_score_target=coflow_anchor_score_target,
        coflow_far_to_entry_vector=coflow_far_to_entry_vector,
        coflow_pocket_center_target=coflow_pocket_center_target,
        coflow_entry_center_target=coflow_entry_center_target,
        coflow_entry_direction_target=coflow_entry_direction_target,
        coflow_n_positive_anchors=coflow_n_positive_anchors,
        coflow_n_negative_anchors=coflow_n_negative_anchors,
        coflow_q_path=coflow_q_path,
        coflow_ligand_atom_pos_path=coflow_ligand_atom_pos_path,
        coflow_ligand_torsion_path=coflow_ligand_torsion_path,
        coflow_ligand_torsion_harmonic_coeff=coflow_ligand_torsion_harmonic_coeff,
        coflow_ligand_torsion_delta_unwrapped_deg=coflow_ligand_torsion_delta_unwrapped_deg,
        coflow_ligand_torsion_direction=coflow_ligand_torsion_direction,
        coflow_ligand_torsion_flip_class=coflow_ligand_torsion_flip_class,
        coflow_chi_path=coflow_chi_path,
        coflow_chi_delta_unwrapped_deg=coflow_chi_delta_unwrapped_deg,
        coflow_chi_direction=coflow_chi_direction,
        coflow_chi_flip_class=coflow_chi_flip_class,
        coflow_cold_protein_atom_pos_apo=coflow_cold_protein_atom_pos_apo,
        coflow_cold_protein_atom_pos_holo_aligned=coflow_cold_protein_atom_pos_holo_aligned,
        coflow_cold_protein_atom_valid=coflow_cold_protein_atom_valid,
        coflow_cold_protein_atom_res_index=coflow_cold_protein_atom_res_index,
        coflow_cold_protein_atom_batch=coflow_cold_protein_atom_batch,
        coflow_cold_protein_atom_feat=coflow_cold_protein_atom_feat,
        coflow_cold_protein_atom_is_backbone=coflow_cold_protein_atom_is_backbone,
        coflow_cold_protein_atom_is_sidechain=coflow_cold_protein_atom_is_sidechain,
        coflow_cold_protein_atom_feat_valid=coflow_cold_protein_atom_feat_valid,
        coflow_cold_combined_atom_batch=coflow_cold_combined_atom_batch,
        coflow_cold_pair_index=coflow_cold_pair_index,
        coflow_cold_pair_type=coflow_cold_pair_type,
        coflow_cold_pair_d_target_path=coflow_cold_pair_d_target_path,
        coflow_cold_pair_weight=coflow_cold_pair_weight,
        coflow_cold_pair_batch=coflow_cold_pair_batch,
        coflow_J_early_path=coflow_J_early_path,
        coflow_J_late_path=coflow_J_late_path,
        coflow_vdw_excess_path=coflow_vdw_excess_path,
        coflow_torsion_energy_path=coflow_torsion_energy_path,
        coflow_v05_present=coflow_v05_present,
        coflow_v05_target_lig_holo_pos_apo=coflow_v05_target_lig_holo_pos_apo,
        coflow_v05_lig_endpoint_valid_by_complex=coflow_v05_lig_endpoint_valid_by_complex,
        coflow_v05_lig_endpoint_valid_by_atom=coflow_v05_lig_endpoint_valid_by_atom,
        coflow_v05_lig_endpoint_frame_contract_valid=coflow_v05_lig_endpoint_frame_contract_valid,
        coflow_static_endpoint_same_frame_contract_valid=coflow_static_endpoint_same_frame_contract_valid,
        coflow_v05_lig_endpoint_source_id=coflow_v05_lig_endpoint_source_id,
        coflow_v05_lig_endpoint_source=coflow_v05_lig_endpoint_source,
        coflow_v05_lig_endpoint_schema=coflow_v05_lig_endpoint_schema,
        coflow_v05_lig_endpoint_reason=coflow_v05_lig_endpoint_reason,
        coflow_v05_target_lig_tr=coflow_v05_target_lig_tr,
        coflow_v05_target_lig_rot=coflow_v05_target_lig_rot,
        coflow_v05_target_lig_tor=coflow_v05_target_lig_tor,
        coflow_v05_target_res_tr_by_res=coflow_v05_target_res_tr_by_res,
        coflow_v05_target_res_rot_by_res=coflow_v05_target_res_rot_by_res,
        coflow_v05_target_res_frame_valid_mask=coflow_v05_target_res_frame_valid_mask,
        coflow_v05_target_chi_by_flex_chi=coflow_v05_target_chi_by_flex_chi,
        coflow_v05_chi_apo_by_flex_chi=coflow_v05_chi_apo_by_flex_chi,
        coflow_v05_chi_holo_by_flex_chi=coflow_v05_chi_holo_by_flex_chi,
        coflow_v05_chi_delta_by_flex_chi=coflow_v05_chi_delta_by_flex_chi,
        coflow_v05_chi_valid_by_flex_chi=coflow_v05_chi_valid_by_flex_chi,
        coflow_v05_chi_gate_by_flex_chi=coflow_v05_chi_gate_by_flex_chi,
        coflow_v05_chi_region_type_by_flex_chi=coflow_v05_chi_region_type_by_flex_chi,
        coflow_v05_chi_loss_weight_by_flex_chi=coflow_v05_chi_loss_weight_by_flex_chi,
        coflow_v05_res_region_type=coflow_v05_res_region_type,
        coflow_v05_res_loss_weight=coflow_v05_res_loss_weight,
        coflow_v05_stable_core_mask=coflow_v05_stable_core_mask,
        coflow_v05_moving_res_mask=coflow_v05_moving_res_mask,
        coflow_v05_n_valid_res_frame_target=coflow_v05_n_valid_res_frame_target,
        coflow_v05_n_valid_flex_chi_target=coflow_v05_n_valid_flex_chi_target,
        coflow_v05_chi_target_abs_mean=coflow_v05_chi_target_abs_mean,
        coflow_v05_res_frame_target_abs_mean=coflow_v05_res_frame_target_abs_mean,
        coflow_region_type_by_res=coflow_region_type_by_res,
        coflow_contact_mask=coflow_contact_mask,
        coflow_packing_mask=coflow_packing_mask,
        coflow_region_gate_mask=coflow_region_gate_mask,
        coflow_tunnel_channel_mask=coflow_tunnel_channel_mask,
        coflow_coupling_mask=coflow_coupling_mask,
        coflow_region_stable_core_mask=coflow_region_stable_core_mask,
        coflow_region_moving_mask=coflow_region_moving_mask,
        coflow_pocket_type_id=coflow_pocket_type_id,
        coflow_openability_score=coflow_openability_score,
        coflow_apo_clash_at_holo_pose=coflow_apo_clash_at_holo_pose,
        coflow_pocket_depth=coflow_pocket_depth,
        coflow_buriedness_score=coflow_buriedness_score,
        coflow_entry_accessibility_score=coflow_entry_accessibility_score,
        coflow_conserved_score=coflow_conserved_score,
        coflow_key_residue_score=coflow_key_residue_score,
        coflow_mutation_sensitive_score=coflow_mutation_sensitive_score,
        coflow_surface_anchor_pos=coflow_surface_anchor_pos,
        coflow_entry_anchor_pos=coflow_entry_anchor_pos,
        coflow_entry_to_pocket_vector=coflow_entry_to_pocket_vector,
        coflow_tunnel_path_points=coflow_tunnel_path_points,
        coflow_tunnel_path_mask=coflow_tunnel_path_mask,
        coflow_bottleneck_res_mask=coflow_bottleneck_res_mask,
        coflow_path_progress_soft_target=coflow_path_progress_soft_target,
        coflow_anchor_entry_label=coflow_anchor_entry_label,
    )
