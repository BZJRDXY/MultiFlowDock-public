from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .contracts import OPTIMIZED_REACHABILITY_FATAL_FAILURE_CODES
from .loader import StrictPTV2Sample


@dataclass(frozen=True)
class StrictPTV2Batch:
    inputs: dict[str, Any]
    targets: dict[str, Any] | None
    meta: tuple[dict[str, Any], ...]


def _tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    out = value.detach().cpu() if torch.is_tensor(value) else torch.as_tensor(value)
    return out.to(dtype=dtype) if dtype is not None else out


def _cat_first(samples: Sequence[StrictPTV2Sample], key: str, *, target: bool = False) -> torch.Tensor:
    values = []
    for sample in samples:
        source = sample.targets if target else sample.inputs
        if source is None or key not in source:
            raise KeyError(f"PT_V2_COLLATE_FIELD_MISSING:{'target' if target else 'input'}:{key}")
        values.append(_tensor(source[key]))
    if not values:
        raise ValueError("PT_V2_COLLATE_EMPTY")
    trailing = tuple(values[0].shape[1:])
    if any(tuple(value.shape[1:]) != trailing for value in values):
        raise ValueError(f"PT_V2_COLLATE_TRAILING_SHAPE_MISMATCH:{key}")
    return torch.cat(values, dim=0)


def _offset_2xe(values: Sequence[Any], offsets: Sequence[int], *, key: str) -> torch.Tensor:
    parts = []
    for value, offset in zip(values, offsets):
        tensor = _tensor(value, dtype=torch.long)
        if tensor.ndim != 2 or int(tensor.shape[0]) != 2:
            raise ValueError(f"PT_V2_COLLATE_INDEX_SHAPE:{key}:{tuple(tensor.shape)}")
        parts.append(tensor + int(offset))
    return torch.cat(parts, dim=1) if parts else torch.zeros((2, 0), dtype=torch.long)


def _offset_nxk(values: Sequence[Any], offsets: Sequence[int], width: int, *, key: str) -> torch.Tensor:
    parts = []
    for value, offset in zip(values, offsets):
        tensor = _tensor(value, dtype=torch.long)
        if tensor.ndim != 2 or int(tensor.shape[1]) != int(width):
            raise ValueError(f"PT_V2_COLLATE_INDEX_SHAPE:{key}:{tuple(tensor.shape)}")
        parts.append(tensor + int(offset))
    return torch.cat(parts, dim=0) if parts else torch.zeros((0, width), dtype=torch.long)


def _ptr(lengths: Sequence[int]) -> torch.Tensor:
    return torch.tensor([0, *torch.tensor(lengths, dtype=torch.long).cumsum(0).tolist()], dtype=torch.long)


def _collate_ligand_endpoint_candidates(
    samples: Sequence[StrictPTV2Sample],
    torsion_n: Sequence[int],
    lig_n: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Expose the stored optimized witness without changing measured fields.

    Structural absence is represented separately from candidate illegality so
    the legacy measured policy stays loadable while the optimized policy can
    fail closed on caches that do not carry the required PT V2 witness.
    """

    optimized_delta_parts: list[torch.Tensor] = []
    optimized_endpoint_parts: list[torch.Tensor] = []
    available: list[bool] = []
    chirality: list[bool] = []
    bond_length_error: list[float] = []
    bond_angle_error: list[float] = []
    fatal_failure_free: list[bool] = []
    for sample, local_torsion_n, local_lig_n in zip(samples, torsion_n, lig_n):
        target = sample.targets
        reachability = (
            target.get("torsion_v2_reachability")
            if isinstance(target, dict) else None
        )
        endpoint = (
            target.get("target_lig_atom_pos_reachable_projection")
            if isinstance(target, dict) else None
        )
        required = (
            "optimized_delta_rad",
            "chirality_preserved",
            "bond_length_max_abs_error",
            "bond_angle_max_abs_error_rad",
            "failure_codes",
        )
        structurally_available = (
            isinstance(reachability, dict)
            and endpoint is not None
            and all(key in reachability for key in required)
            and isinstance(reachability.get("failure_codes"), (list, tuple, set))
        )
        if structurally_available:
            delta = _tensor(reachability["optimized_delta_rad"], dtype=torch.float32)
            projected = _tensor(endpoint, dtype=torch.float32)
            if tuple(delta.shape) != (int(local_torsion_n),):
                raise ValueError("PT_V2_COLLATE_OPTIMIZED_TORSION_SHAPE")
            if tuple(projected.shape) != (int(local_lig_n), 3):
                raise ValueError("PT_V2_COLLATE_OPTIMIZED_ENDPOINT_SHAPE")
            failure_codes = {str(value) for value in reachability["failure_codes"]}
            optimized_delta_parts.append(delta)
            optimized_endpoint_parts.append(projected)
            available.append(True)
            chirality.append(reachability["chirality_preserved"] is True)
            bond_length_error.append(float(reachability["bond_length_max_abs_error"]))
            bond_angle_error.append(float(reachability["bond_angle_max_abs_error_rad"]))
            fatal_failure_free.append(
                not bool(failure_codes & OPTIMIZED_REACHABILITY_FATAL_FAILURE_CODES)
            )
        else:
            optimized_delta_parts.append(torch.zeros((int(local_torsion_n),), dtype=torch.float32))
            optimized_endpoint_parts.append(torch.zeros((int(local_lig_n), 3), dtype=torch.float32))
            available.append(False)
            chirality.append(False)
            bond_length_error.append(float("nan"))
            bond_angle_error.append(float("nan"))
            fatal_failure_free.append(False)
    return {
        "target_lig_endpoint_optimized_delta_rad": torch.cat(optimized_delta_parts),
        "target_lig_endpoint_optimized_atom_pos": torch.cat(optimized_endpoint_parts),
        "target_lig_endpoint_optimized_available": torch.tensor(available, dtype=torch.bool),
        "target_lig_endpoint_optimized_chirality_ok": torch.tensor(chirality, dtype=torch.bool),
        "target_lig_endpoint_optimized_bond_length_error_a": torch.tensor(
            bond_length_error, dtype=torch.float32,
        ),
        "target_lig_endpoint_optimized_bond_angle_error_rad": torch.tensor(
            bond_angle_error, dtype=torch.float32,
        ),
        "target_lig_endpoint_optimized_fatal_failure_free": torch.tensor(
            fatal_failure_free, dtype=torch.bool,
        ),
    }


def collate_strict_pt_v2(samples: Sequence[StrictPTV2Sample]) -> StrictPTV2Batch:
    """Pack only canonical V2 arrays; no semantic padding, truncation or repair."""

    samples = tuple(samples)
    if not samples:
        raise ValueError("PT_V2_COLLATE_EMPTY")
    target_presence = [sample.targets is not None for sample in samples]
    if any(target_presence) and not all(target_presence):
        raise ValueError("PT_V2_COLLATE_MIXED_TARGET_VISIBILITY")
    lig_n = [int(_tensor(sample.inputs["lig_atom_feat"]).shape[0]) for sample in samples]
    res_n = [len(sample.inputs["prot_res_ids"]) for sample in samples]
    atom_n = [int(_tensor(sample.inputs["prot_atom_pos_apo"]).shape[0]) for sample in samples]
    chi_n = [int(_tensor(sample.inputs["prot_chi_res_index"]).numel()) for sample in samples]
    torsion_n = [
        int(_tensor(sample.inputs["torsion_v2_rotatable_bonds"]).reshape(-1, 2).shape[0])
        for sample in samples
    ]
    lig_ptr, res_ptr, atom_ptr, chi_ptr, torsion_ptr = (
        _ptr(lig_n), _ptr(res_n), _ptr(atom_n), _ptr(chi_n), _ptr(torsion_n)
    )
    lig_offsets, res_offsets, atom_offsets, chi_offsets = (
        lig_ptr[:-1].tolist(), res_ptr[:-1].tolist(), atom_ptr[:-1].tolist(), chi_ptr[:-1].tolist()
    )
    packed: dict[str, Any] = {
        "batch_size": len(samples),
        "lig_ptr": lig_ptr,
        "res_ptr": res_ptr,
        "prot_atom_ptr": atom_ptr,
        "chi_ptr": chi_ptr,
        "lig_torsion_ptr": torsion_ptr,
        "lig_batch": torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(lig_n)),
        "res_batch": torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(res_n)),
        "prot_atom_batch": torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(atom_n)),
        "chi_batch": torch.repeat_interleave(torch.arange(len(samples)), torch.tensor(chi_n)),
        "lig_atom_feat": _cat_first(samples, "lig_atom_feat"),
        "lig_bond_edge_attr": _cat_first(samples, "lig_bond_edge_attr"),
        "lig_atom_pos_seed": _cat_first(samples, "lig_atom_pos_seed"),
        "lig_partial_charge": _cat_first(samples, "lig_partial_charge"),
        "lig_is_hbond_donor": _cat_first(samples, "lig_is_hbond_donor"),
        "lig_is_hbond_acceptor": _cat_first(samples, "lig_is_hbond_acceptor"),
        "lig_is_aromatic": _cat_first(samples, "lig_is_aromatic"),
        "lig_is_hydrophobe": _cat_first(samples, "lig_is_hydrophobe"),
        "prot_res_pos": _cat_first(samples, "prot_res_pos"),
        "prot_res_feat": _cat_first(samples, "prot_res_feat"),
        "prot_res_edge_attr": _cat_first(samples, "prot_res_edge_attr"),
        "prot_res_edge_type": _cat_first(samples, "prot_res_edge_type"),
        "esm_res_emb": _cat_first(samples, "esm_res_emb"),
        "prot_atom_pos_apo": _cat_first(samples, "prot_atom_pos_apo"),
        "prot_atom_feat": _cat_first(samples, "prot_atom_feat"),
        "prot_atom_res_index": torch.cat([_tensor(s.inputs["prot_atom_res_index"], dtype=torch.long) + int(o) for s, o in zip(samples, res_offsets)]),
        "prot_res_frame_apo_R": _cat_first(samples, "prot_res_frame_apo_R"),
        "prot_res_frame_apo_t": _cat_first(samples, "prot_res_frame_apo_t"),
        "prot_res_frame_input_valid": _cat_first(samples, "prot_res_frame_input_valid"),
        "prot_res_frame_action_valid": _cat_first(samples, "prot_res_frame_action_valid"),
        "prot_chain_break_after": _cat_first(samples, "prot_chain_break_after"),
        "prot_chi_order": _cat_first(samples, "prot_chi_order"),
        "prot_chi_apo_rad": _cat_first(samples, "prot_chi_apo_rad"),
        "prot_chi_period_rad": _cat_first(samples, "prot_chi_period_rad"),
        "prot_chi_symmetry_class": _cat_first(samples, "prot_chi_symmetry_class"),
        "prot_chi_input_valid": _cat_first(samples, "prot_chi_input_valid"),
        "prot_chi_action_valid": _cat_first(samples, "prot_chi_action_valid"),
        "lig_bond_edge_index": _offset_2xe([s.inputs["lig_bond_edge_index"] for s in samples], lig_offsets, key="lig_bond_edge_index"),
        "prot_res_edge_index": _offset_2xe([s.inputs["prot_res_edge_index"] for s in samples], res_offsets, key="prot_res_edge_index"),
        "prot_atom_bond_index": _offset_2xe([s.inputs["prot_atom_bond_index"] for s in samples], atom_offsets, key="prot_atom_bond_index"),
        "prot_peptide_res_pair_index": _offset_2xe([s.inputs["prot_peptide_res_pair_index"] for s in samples], res_offsets, key="prot_peptide_res_pair_index"),
        "prot_peptide_atom_pair_index": _offset_2xe([s.inputs["prot_peptide_atom_pair_index"] for s in samples], atom_offsets, key="prot_peptide_atom_pair_index"),
        "prot_chi_res_index": torch.cat([_tensor(s.inputs["prot_chi_res_index"], dtype=torch.long) + int(o) for s, o in zip(samples, res_offsets)]),
        "prot_chi_quad": _offset_nxk([s.inputs["prot_chi_quad"] for s in samples], atom_offsets, 4, key="prot_chi_quad"),
        "prot_chi_axis": _offset_nxk([s.inputs["prot_chi_axis"] for s in samples], atom_offsets, 2, key="prot_chi_axis"),
        "prot_chi_group_index": torch.cat([_tensor(s.inputs["prot_chi_group_index"], dtype=torch.long) + int(o) for s, o in zip(samples, atom_offsets)]),
        "lig_torsion_root_atom": torch.cat([
            _tensor(s.inputs["torsion_v2_root_atom"], dtype=torch.long) + int(o)
            for s, o in zip(samples, lig_offsets)
        ]),
        "lig_torsion_rotatable_bonds": _offset_nxk(
            [s.inputs["torsion_v2_rotatable_bonds"] for s in samples],
            lig_offsets,
            2,
            key="torsion_v2_rotatable_bonds",
        ),
        "lig_torsion_dihedral_quads": _offset_nxk(
            [s.inputs["torsion_v2_dihedral_quads"] for s in samples],
            lig_offsets,
            4,
            key="torsion_v2_dihedral_quads",
        ),
        "lig_torsion_group_indices": torch.cat([
            _tensor(s.inputs["torsion_v2_group_indices"], dtype=torch.long) + int(o)
            for s, o in zip(samples, lig_offsets)
        ]),
        "lig_torsion_depth": _cat_first(samples, "torsion_v2_depth"),
        "lig_torsion_apply_order": _cat_first(samples, "torsion_v2_apply_order"),
        "lig_torsion_axis_sign": _cat_first(samples, "torsion_v2_axis_sign"),
        "lig_torsion_action_valid": _cat_first(samples, "torsion_v2_action_valid_mask"),
        "complex_id": [sample.complex_id for sample in samples],
        "sample_uid": [str(sample.meta["sample_uid"]) for sample in samples],
        "prot_res_ids": [list(sample.inputs["prot_res_ids"]) for sample in samples],
        "prot_atom_name": [str(value) for sample in samples for value in sample.inputs["prot_atom_name"]],
        "prot_atom_element": [str(value) for sample in samples for value in sample.inputs["prot_atom_element"]],
    }
    group_lengths = []
    for sample in samples:
        local = _tensor(sample.inputs["prot_chi_group_ptr"], dtype=torch.long)
        if local.ndim != 1 or local.numel() != int(_tensor(sample.inputs["prot_chi_res_index"]).numel()) + 1:
            raise ValueError("PT_V2_COLLATE_CHI_GROUP_PTR_SHAPE")
        group_lengths.extend((local[1:] - local[:-1]).tolist())
    packed["prot_chi_group_ptr"] = _ptr([int(value) for value in group_lengths])
    torsion_group_lengths = []
    torsion_parents = []
    for sample, offset in zip(samples, torsion_ptr[:-1].tolist()):
        local_ptr = _tensor(sample.inputs["torsion_v2_group_offsets"], dtype=torch.long)
        local_n = int(_tensor(sample.inputs["torsion_v2_rotatable_bonds"]).reshape(-1, 2).shape[0])
        if local_ptr.ndim != 1 or local_ptr.numel() != local_n + 1:
            raise ValueError("PT_V2_COLLATE_LIG_TORSION_GROUP_PTR_SHAPE")
        torsion_group_lengths.extend((local_ptr[1:] - local_ptr[:-1]).tolist())
        parent = _tensor(sample.inputs["torsion_v2_parent_index"], dtype=torch.long)
        if tuple(parent.shape) != (local_n,):
            raise ValueError("PT_V2_COLLATE_LIG_TORSION_PARENT_SHAPE")
        torsion_parents.append(torch.where(parent >= 0, parent + int(offset), parent))
    packed["lig_torsion_group_ptr"] = _ptr(
        [int(value) for value in torsion_group_lengths]
    )
    packed["lig_torsion_parent_index"] = torch.cat(torsion_parents)
    targets: dict[str, Any] | None = None
    if all(target_presence):
        targets = {
            key: _cat_first(samples, key, target=True)
            for key in (
                "target_lig_atom_pos_holo_apo",
                "target_lig_atom_valid",
                "target_lig_torsion_delta_rad",
                "target_lig_torsion_valid",
                "target_prot_atom_pos_holo_aligned",
                "target_prot_atom_valid",
                "target_res_frame_R",
                "target_res_frame_t",
                "target_res_frame_delta_trans",
                "target_res_frame_delta_rotvec",
                "target_res_frame_valid",
                "target_res_frame_loss_weight",
                "target_chi_rad",
                "target_chi_delta_rad",
                "target_chi_valid",
                "target_chi_loss_weight",
            )
        }
        targets.update(_collate_ligand_endpoint_candidates(samples, torsion_n, lig_n))
    return StrictPTV2Batch(inputs=packed, targets=targets, meta=tuple(sample.meta for sample in samples))
