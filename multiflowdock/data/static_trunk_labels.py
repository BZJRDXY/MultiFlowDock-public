from __future__ import annotations

"""Strict endpoint-label construction for Static Trunk losses.

Holo coordinates are loss-only. The collator supplies explicit per-complex and
per-atom/per-residue validity plus independent ligand/residue frame contracts.
This module never infers validity from coordinate magnitude and never silently
falls back to apo/seed positions.
"""

from dataclasses import dataclass
from typing import Any, List

import torch


@dataclass
class StaticEndpointLabels:
    ligand_pos: torch.Tensor
    ligand_valid: torch.Tensor
    ligand_endpoint_valid: torch.Tensor
    ligand_complex_valid: torch.Tensor
    ligand_frame_contract_valid: torch.Tensor
    residue_frame_contract_valid: torch.Tensor
    same_frame_contract_valid: torch.Tensor
    ligand_source_id: torch.Tensor
    ligand_source: List[str]
    ligand_schema: List[str]
    ligand_reason: List[str]
    residue_source_id: torch.Tensor
    residue_source: List[str]
    residue_schema: List[str]
    residue_reason: List[str]
    residue_pos: torch.Tensor
    residue_valid: torch.Tensor
    atom_batch: torch.Tensor
    res_batch: torch.Tensor
    anchor_pos: torch.Tensor | None
    anchor_batch: torch.Tensor | None
    valid: bool
    mapping_mode: str


def _string_list(value: Any, length: int, default: str) -> List[str]:
    if isinstance(value, list):
        out = [str(x) for x in value[:length]]
        if len(out) < length:
            out.extend([default] * (length - len(out)))
        return out
    return [default] * length


def build_static_endpoint_labels(batch: Any, *, device: torch.device) -> StaticEndpointLabels | None:
    lig = getattr(batch, "coflow_v05_target_lig_holo_pos_apo", None)
    lig_atom_valid = getattr(batch, "coflow_v05_lig_endpoint_valid_by_atom", None)
    lig_complex_valid = getattr(batch, "coflow_v05_lig_endpoint_valid_by_complex", None)
    lig_frame_valid = getattr(batch, "coflow_v05_lig_endpoint_frame_contract_valid", None)
    same_frame_valid = getattr(batch, "coflow_static_endpoint_same_frame_contract_valid", None)
    lig_source_id = getattr(batch, "coflow_v05_lig_endpoint_source_id", None)

    res = getattr(batch, "coflow_static_holo_res_pos", None)
    res_valid = getattr(batch, "coflow_static_holo_res_valid", None)
    res_frame_valid = getattr(batch, "coflow_holo_res_frame_contract_valid", None)
    res_source_id = getattr(batch, "coflow_holo_res_endpoint_source_id", None)

    atom_batch = getattr(batch, "atom_batch", None)
    res_batch = getattr(batch, "res_batch", None)
    anchor_pos = getattr(batch, "anchor_pos", None)
    anchor_batch = getattr(batch, "anchor_batch", None)
    required = (
        lig,
        lig_atom_valid,
        lig_complex_valid,
        lig_frame_valid,
        same_frame_valid,
        lig_source_id,
        res,
        res_valid,
        res_frame_valid,
        res_source_id,
        atom_batch,
        res_batch,
    )
    if not all(torch.is_tensor(x) for x in required):
        return None
    if lig.ndim != 2 or res.ndim != 2 or tuple(lig.shape[1:]) != (3,) or tuple(res.shape[1:]) != (3,):
        return None

    atom_batch_d = atom_batch.to(device=device, dtype=torch.long).view(-1)
    res_batch_d = res_batch.to(device=device, dtype=torch.long).view(-1)
    lig_d = lig.to(device=device, dtype=torch.float32)
    res_d = res.to(device=device, dtype=torch.float32)
    B = int(lig_complex_valid.numel())
    shape_valid = (
        B > 0
        and int(lig_d.shape[0]) == int(atom_batch_d.numel())
        and int(lig_atom_valid.numel()) == int(atom_batch_d.numel())
        and int(res_d.shape[0]) == int(res_batch_d.numel())
        and int(res_valid.numel()) == int(res_batch_d.numel())
        and int(lig_frame_valid.numel()) == B
        and int(res_frame_valid.numel()) == B
        and int(same_frame_valid.numel()) == B
        and int(lig_source_id.numel()) == B
        and int(res_source_id.numel()) == B
    )
    if atom_batch_d.numel() and (int(atom_batch_d.min().item()) < 0 or int(atom_batch_d.max().item()) >= B):
        shape_valid = False
    if res_batch_d.numel() and (int(res_batch_d.min().item()) < 0 or int(res_batch_d.max().item()) >= B):
        shape_valid = False

    ligand_frame_contract_valid = lig_frame_valid.to(device=device, dtype=torch.bool).view(-1)
    residue_frame_contract_valid = res_frame_valid.to(device=device, dtype=torch.bool).view(-1)
    same_frame_contract_valid = (
        same_frame_valid.to(device=device, dtype=torch.bool).view(-1)
        & ligand_frame_contract_valid
        & residue_frame_contract_valid
    )
    ligand_endpoint_valid = lig_complex_valid.to(device=device, dtype=torch.bool).view(-1)
    ligand_complex_valid = ligand_endpoint_valid & same_frame_contract_valid
    ligand_valid = (
        lig_atom_valid.to(device=device, dtype=torch.bool).view(-1)
        & torch.isfinite(lig_d).all(dim=-1)
    )
    if shape_valid and atom_batch_d.numel():
        ligand_valid = ligand_valid & ligand_complex_valid[atom_batch_d]

    residue_valid = (
        res_valid.to(device=device, dtype=torch.bool).view(-1)
        & torch.isfinite(res_d).all(dim=-1)
    )
    if shape_valid and res_batch_d.numel():
        residue_valid = residue_valid & same_frame_contract_valid[res_batch_d]

    return StaticEndpointLabels(
        ligand_pos=torch.nan_to_num(lig_d, nan=0.0, posinf=0.0, neginf=0.0),
        ligand_valid=ligand_valid,
        ligand_endpoint_valid=ligand_endpoint_valid,
        ligand_complex_valid=ligand_complex_valid,
        ligand_frame_contract_valid=ligand_frame_contract_valid,
        residue_frame_contract_valid=residue_frame_contract_valid,
        same_frame_contract_valid=same_frame_contract_valid,
        ligand_source_id=lig_source_id.to(device=device, dtype=torch.long).view(-1),
        ligand_source=_string_list(getattr(batch, "coflow_v05_lig_endpoint_source", None), B, "missing"),
        ligand_schema=_string_list(getattr(batch, "coflow_v05_lig_endpoint_schema", None), B, "missing"),
        ligand_reason=_string_list(getattr(batch, "coflow_v05_lig_endpoint_reason", None), B, "missing"),
        residue_source_id=res_source_id.to(device=device, dtype=torch.long).view(-1),
        residue_source=_string_list(getattr(batch, "coflow_holo_res_endpoint_source", None), B, "missing"),
        residue_schema=_string_list(getattr(batch, "coflow_holo_res_endpoint_schema", None), B, "missing"),
        residue_reason=_string_list(getattr(batch, "coflow_holo_res_endpoint_reason", None), B, "missing"),
        residue_pos=torch.nan_to_num(res_d, nan=0.0, posinf=0.0, neginf=0.0),
        residue_valid=residue_valid,
        atom_batch=atom_batch_d,
        res_batch=res_batch_d,
        anchor_pos=anchor_pos.to(device=device, dtype=torch.float32)
        if torch.is_tensor(anchor_pos) and anchor_pos.ndim == 2 and int(anchor_pos.shape[-1]) == 3
        else None,
        anchor_batch=anchor_batch.to(device=device, dtype=torch.long).view(-1)
        if torch.is_tensor(anchor_batch)
        else None,
        valid=bool(shape_valid),
        mapping_mode="explicit_apo_aligned_ligand_residue_contract_v2",
    )
