"""Explicit post-forward PT-v2 heavy-atom binding for legacy Static losses.

This module is loss-only. It returns a shallow copy of the legacy packed
batch, never mutates INPUT or a model output, and does not select forward
edges, Broad, or masks. Caller must complete the apo-only forward first.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping
import torch


def bind_static_heavy_targets(
    legacy_batch: Any,
    inputs: Mapping[str, Any],
    targets: Mapping[str, Any],
    *,
    complete_heavy_residues_only: bool = False,
) -> Any:
    """Bind authoritative collated strict PT-v2 tensors to loss-only aliases.

    Both collators must describe identical atom/residue ordering. Existing
    nonempty aliases must agree: they are not silently replaced. A finite
    authoritative feature row is valid under this producer's strict schema;
    invalid/missing target atoms remain invalid rather than negative labels.
    """
    def tensor(bank, name):
        value=bank.get(name)
        if not torch.is_tensor(value):
            raise ValueError('STATIC_PT_V2_LOSS_BINDING_MISSING:'+name)
        return value

    apo=tensor(inputs,'prot_atom_pos_apo')
    feat=tensor(inputs,'prot_atom_feat')
    res=tensor(inputs,'prot_atom_res_index').long()
    batch=tensor(inputs,'prot_atom_batch').long()
    res_batch=tensor(inputs,'res_batch').long()
    holo=tensor(targets,'target_prot_atom_pos_holo_aligned').to(apo)
    valid=tensor(targets,'target_prot_atom_valid').bool()
    n=apo.shape[0]
    if apo.shape!=(n,3) or holo.shape!=apo.shape or feat.ndim!=2 or feat.shape[0]!=n or feat.shape[1]!=17:
        raise ValueError('STATIC_PT_V2_HEAVY_SHAPE_OR_FEATURE_SCHEMA')
    if res.shape!=(n,) or batch.shape!=(n,) or valid.shape!=(n,):
        raise ValueError('STATIC_PT_V2_HEAVY_INDEX_SHAPE')
    if n==0 or not torch.isfinite(apo).all() or not torch.isfinite(feat).all():
        raise ValueError('STATIC_PT_V2_INPUT_HEAVY_EMPTY_OR_NONFINITE')
    if (res<0).any() or (res>=res_batch.numel()).any() or not torch.equal(batch,res_batch[res]):
        raise ValueError('STATIC_PT_V2_HEAVY_RESIDUE_OR_COMPLEX_INDEX')
    if not torch.isfinite(holo[valid]).all():
        raise ValueError('STATIC_PT_V2_VALID_HOLO_ATOM_NONFINITE')
    partial_n=0
    if complete_heavy_residues_only:
        # An observed distant atom cannot certify the absence of a closer
        # missing side-chain atom. Omit incomplete residues from these legacy
        # auxiliary targets; center/support still use the original targets.
        heavy=feat[:,11]>.05
        total=torch.bincount(res[heavy],minlength=res_batch.numel())
        observed=torch.bincount(res[heavy&valid],minlength=res_batch.numel())
        complete=(total>0)&(observed==total)
        partial_n=int(((observed>0)&(observed<total)).sum())
        valid=valid&complete[res]

    # Prevent combining labels with an unrelated sample/packing order.
    comparisons=(('prot_atom_pos',apo),('prot_atom_res_index',res),
                 ('prot_atom_feat',feat),('prot_res_pos',tensor(inputs,'prot_res_pos')),
                 ('res_batch',res_batch),('lig_atom_feat',tensor(inputs,'lig_atom_feat')))
    for name,value in comparisons:
        old=getattr(legacy_batch,name,None)
        if not torch.is_tensor(old) or old.shape!=value.shape or not torch.equal(old.to(value),value):
            raise ValueError('STATIC_PT_V2_PACKING_IDENTITY_MISMATCH:'+name)
    bindings=dict(
        coflow_cold_protein_atom_pos_apo=apo,
        coflow_cold_protein_atom_pos_holo_aligned=holo,
        coflow_cold_protein_atom_valid=valid,
        coflow_cold_protein_atom_res_index=res,
        coflow_cold_protein_atom_batch=batch,
        coflow_cold_protein_atom_feat=feat,
        coflow_cold_protein_atom_feat_valid=torch.ones(n,device=apo.device,dtype=torch.bool),
    )
    result=copy.copy(legacy_batch)
    for name,value in bindings.items():
        old=getattr(legacy_batch,name,None)
        if torch.is_tensor(old) and old.numel():
            if old.shape!=value.shape or not torch.equal(old.to(value),value):
                raise ValueError('STATIC_PT_V2_EXISTING_HEAVY_ALIAS_CONFLICT:'+name)
        setattr(result,name,value)
    result.static_heavy_target_binding_protocol=(
        'strict_pt_v2_complete_heavy_residue_loss_only_v2' if complete_heavy_residues_only
        else 'strict_pt_v2_post_forward_loss_only_v1')
    result.static_heavy_partial_residues_omitted=partial_n
    return result
