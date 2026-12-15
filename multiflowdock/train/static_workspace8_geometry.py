from __future__ import annotations

"""Authoritative heavy-aware Workspace8 geometry shared by train and Gate12.

Holo tensors are consumed only after Static forward for labels/evaluation.  No
function in this module is called by the Static model forward path.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch

from multiflowdock.data.static_trunk_labels import StaticEndpointLabels
from multiflowdock.train.static_pocket_recovery_diagnostics import (
    StaticHeavyPocketLabels,
    stable_heavy_atom_cdist,
)


@dataclass(frozen=True)
class StaticWorkspace8ComplexGeometry:
    lig_ids: torch.Tensor
    res_ids: torch.Tensor
    ligand_valid_local: torch.Tensor
    analysis_mask: torch.Tensor
    ca_pair: torch.Tensor
    heavy_pair: torch.Tensor
    pair_d: torch.Tensor
    pair_eval: torch.Tensor
    ca_dmin: torch.Tensor
    heavy_dmin: torch.Tensor
    d_res: torch.Tensor

    @property
    def A(self) -> int:
        return int(self.lig_ids.numel())

    @property
    def R(self) -> int:
        return int(self.res_ids.numel())


@torch.no_grad()
def build_static_workspace8_complex_geometry(
    *,
    batch: Any,
    endpoint: StaticEndpointLabels,
    labels: StaticHeavyPocketLabels,
    complex_index: int,
    residue_subset_global: Optional[torch.Tensor] = None,
) -> StaticWorkspace8ComplexGeometry:
    """Build exact Gate12 residue/pair geometry for one packed complex.

    ``residue_subset_global`` is a loss-side performance restriction only. It
    does not change distances for retained residues and is never available to
    Static forward. Gate12 omits it for whole-protein auditing; Workspace8
    training supplies the already-predicted Broad residue set.
    """

    device = endpoint.ligand_pos.device
    b = int(complex_index)
    atom_batch = endpoint.atom_batch.to(device=device, dtype=torch.long)
    res_batch = endpoint.res_batch.to(device=device, dtype=torch.long)
    ligand_valid = endpoint.ligand_valid.to(device=device, dtype=torch.bool)
    residue_valid = endpoint.residue_valid.to(device=device, dtype=torch.bool)
    lig_pos = endpoint.ligand_pos.to(device=device, dtype=torch.float32)
    res_pos = endpoint.residue_pos.to(device=device, dtype=torch.float32)

    li = torch.nonzero(atom_batch == b, as_tuple=False).view(-1)
    ri = torch.nonzero(res_batch == b, as_tuple=False).view(-1)
    A, R = int(li.numel()), int(ri.numel())
    if A == 0 or R == 0:
        raise RuntimeError("EMPTY_FORWARD_COMPLEX")

    ca_pair = torch.full((A, R), float("inf"), device=device, dtype=torch.float32)
    li_valid_local = torch.nonzero(ligand_valid[li], as_tuple=False).view(-1)
    ri_valid_local = torch.nonzero(residue_valid[ri], as_tuple=False).view(-1)
    if li_valid_local.numel() and ri_valid_local.numel():
        ca_pair[li_valid_local[:, None], ri_valid_local[None, :]] = torch.cdist(
            lig_pos[li[li_valid_local]], res_pos[ri[ri_valid_local]]
        )
    ca_dmin_local = ca_pair.amin(dim=0)

    subset_local = torch.ones((R,), device=device, dtype=torch.bool)
    if residue_subset_global is not None:
        subset_global = residue_subset_global.to(
            device=device, dtype=torch.long
        ).view(-1)
        subset_local = torch.isin(ri, subset_global)

    heavy_pair = torch.full((A, R), float("inf"), device=device, dtype=torch.float32)
    lig_feat = getattr(batch, "lig_atom_feat", None)
    prot_pos = getattr(batch, "coflow_cold_protein_atom_pos_holo_aligned", None)
    prot_valid = getattr(batch, "coflow_cold_protein_atom_valid", None)
    prot_res = getattr(batch, "coflow_cold_protein_atom_res_index", None)
    prot_batch = getattr(batch, "coflow_cold_protein_atom_batch", None)
    prot_feat = getattr(batch, "coflow_cold_protein_atom_feat", None)
    prot_feat_valid = getattr(batch, "coflow_cold_protein_atom_feat_valid", None)
    tensors = (lig_feat, prot_pos, prot_valid, prot_res, prot_batch, prot_feat, prot_feat_valid)
    if not all(torch.is_tensor(value) for value in tensors):
        raise RuntimeError("HEAVY_TENSOR_CONTRACT_MISSING")

    lig_feat = lig_feat.to(device=device, dtype=torch.float32)
    prot_pos = prot_pos.to(device=device, dtype=torch.float32)
    prot_valid = prot_valid.to(device=device, dtype=torch.bool).view(-1)
    prot_res = prot_res.to(device=device, dtype=torch.long).view(-1)
    prot_batch = prot_batch.to(device=device, dtype=torch.long).view(-1)
    prot_feat = prot_feat.to(device=device, dtype=torch.float32)
    prot_feat_valid = prot_feat_valid.to(device=device, dtype=torch.bool).view(-1)

    ligand_heavy_global = lig_feat[:, 20] > 0.015
    protein_heavy = (
        prot_valid
        & prot_feat_valid
        & torch.isfinite(prot_pos).all(dim=-1)
        & (prot_feat[:, 11] > 0.05)
    )
    heavy_li_local = torch.nonzero(
        ligand_valid[li] & ligand_heavy_global[li], as_tuple=False
    ).view(-1)

    total_res = int(res_batch.numel())
    res_lut = torch.full((total_res,), -1, device=device, dtype=torch.long)
    res_lut[ri] = torch.arange(R, device=device)
    protein_ids = torch.nonzero(
        (prot_batch == b)
        & protein_heavy
        & (prot_res >= 0)
        & (prot_res < total_res),
        as_tuple=False,
    ).view(-1)
    if protein_ids.numel():
        local_r = res_lut[prot_res[protein_ids]]
        keep = local_r >= 0
        protein_ids = protein_ids[keep]
        local_r = local_r[keep]
        if protein_ids.numel():
            keep = residue_valid[ri[local_r]] & subset_local[local_r]
            protein_ids = protein_ids[keep]
            local_r = local_r[keep]
    else:
        local_r = torch.zeros((0,), device=device, dtype=torch.long)

    if heavy_li_local.numel() and protein_ids.numel():
        dist = stable_heavy_atom_cdist(
            lig_pos[li[heavy_li_local]],
            prot_pos[protein_ids],
        )
        heavy_sub = torch.full(
            (int(heavy_li_local.numel()), R),
            float("inf"),
            device=device,
            dtype=torch.float32,
        )
        heavy_sub.scatter_reduce_(
            1,
            local_r[None, :].expand(int(heavy_li_local.numel()), -1),
            dist,
            reduce="amin",
            include_self=True,
        )
        heavy_pair[heavy_li_local] = heavy_sub

    heavy_res_local = labels.residue_dmin.to(device=device, dtype=torch.float32)[ri]
    mapped_local = labels.mapped_mask.to(device=device, dtype=torch.bool)[ri]
    analysis_local = (
        residue_valid[ri]
        & mapped_local
        & subset_local
        & torch.isfinite(ca_dmin_local)
        & torch.isfinite(heavy_res_local)
    )
    d_res = torch.minimum(ca_dmin_local, heavy_res_local)

    pair_heavy_res = heavy_pair.amin(dim=0)
    check = analysis_local & torch.isfinite(pair_heavy_res)
    if bool(check.any()):
        max_err = float((pair_heavy_res[check] - heavy_res_local[check]).abs().max().item())
        if max_err > 1e-3:
            raise RuntimeError(f"HEAVY_PAIR_REDUCTION_MISMATCH:max_abs_err={max_err}")

    pair_d = torch.minimum(ca_pair, heavy_pair)
    pair_eval = (
        ligand_valid[li][:, None]
        & analysis_local[None, :]
        & torch.isfinite(pair_d)
    )
    return StaticWorkspace8ComplexGeometry(
        lig_ids=li,
        res_ids=ri,
        ligand_valid_local=ligand_valid[li],
        analysis_mask=analysis_local,
        ca_pair=ca_pair,
        heavy_pair=heavy_pair,
        pair_d=pair_d,
        pair_eval=pair_eval,
        ca_dmin=ca_dmin_local,
        heavy_dmin=heavy_res_local,
        d_res=d_res,
    )
