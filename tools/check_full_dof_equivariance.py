#!/usr/bin/env python
from __future__ import annotations

"""Full-DOF paired-SE(3) audit for BRSE3 / CoFlowDock.

This lightweight audit builds synthetic forward-visible batches and checks that
all public scalar fields are invariant and vector fields are equivariant under a
random global rotation/translation.  It can run either the strict decoder alone
or the full SE3TorsionField path:

    backbone -> strict_se3_decoder -> SE3TorsionFieldOutput

Usage:
    python tools/check_full_dof_equivariance.py --mode both --hidden 128 --decoder-hidden 512
"""

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.models.flex_select import LocalFlexSelection
from multiflowdock.models.se3torsion_field import SE3TorsionField, SE3TorsionFieldConfig
from multiflowdock.models.strict_se3_decoder import InterfacePreservingStrictSE3Decoder


def random_rotation(dtype=torch.float32, device="cpu") -> torch.Tensor:
    q = torch.randn(4, dtype=dtype, device=device)
    q = q / q.norm().clamp_min(1e-8)
    w, x, y, z = q
    R = torch.stack([
        torch.stack([1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w]),
        torch.stack([2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w]),
        torch.stack([2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]),
    ])
    return R


def rotate(x: torch.Tensor, R: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
    y = x @ R.T
    if t is not None:
        y = y + t.view(1, 3)
    return y


def rel_err(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> float:
    if a.numel() == 0 and b.numel() == 0:
        return 0.0
    return float((a - b).norm() / (a.norm() + b.norm()).clamp_min(eps))


def make_selection(Rn: int, L: int, P: int, C: int, device: str = "cpu") -> LocalFlexSelection:
    pair_lig = torch.arange(min(L, Rn), device=device, dtype=torch.long)
    pair_res = torch.arange(min(L, Rn), device=device, dtype=torch.long)
    return LocalFlexSelection(
        local_res_index=torch.arange(Rn, device=device, dtype=torch.long),
        local_lig_atom_index=torch.arange(L, device=device, dtype=torch.long),
        local_prot_atom_index=torch.arange(P, device=device, dtype=torch.long),
        local_flex_atom_index=torch.arange(P, device=device, dtype=torch.long),
        local_chi_index=torch.arange(C, device=device, dtype=torch.long),
        local_inter_pair_index=torch.zeros((0,), device=device, dtype=torch.long),
        local_inter_inst_index=torch.zeros((0,), device=device, dtype=torch.long),
        local_candidate_pair_lig_raw=pair_lig.clone(),
        local_candidate_pair_res_raw=pair_res.clone(),
        local_candidate_pair_source_raw=torch.zeros_like(pair_lig),
        local_candidate_pair_lig_before_cap=pair_lig.clone(),
        local_candidate_pair_res_before_cap=pair_res.clone(),
        local_candidate_pair_source_before_cap=torch.zeros_like(pair_lig),
        local_candidate_pair_lig_index=pair_lig,
        local_candidate_pair_res_index=pair_res,
        local_candidate_pair_source=torch.zeros_like(pair_lig),
        local_res_pocket_score=torch.rand(Rn, device=device),
        local_res_min_dist=torch.rand(Rn, device=device),
        local_res_contact_score=torch.rand(Rn, device=device),
        local_res_interaction_score=torch.rand(Rn, device=device),
        local_res_chi_count=torch.ones(Rn, device=device),
        local_res_core_flag=torch.zeros(Rn, device=device),
        local_res_outer_flag=torch.zeros(Rn, device=device),
        local_res_physchem_feat=torch.randn(Rn, 8, device=device),
        local_res_force_vec=torch.randn(Rn, 3, device=device),
        local_res_source=torch.zeros(Rn, device=device, dtype=torch.long),
        flex_select_source="synthetic_audit",
    )


def make_case(args):
    torch.manual_seed(args.seed)
    device = args.device
    H = args.hidden
    B, L, Rn, A, P, C = 1, 9, 7, 4, 14, 4
    pos = torch.randn(L, 3, device=device)
    res_pos = torch.randn(Rn, 3, device=device) + torch.tensor([2.0, 0.0, 0.0], device=device)
    anchor_pos = torch.randn(A, 3, device=device) + torch.tensor([1.0, 1.0, 0.0], device=device)
    prot_atom_pos = res_pos[torch.arange(P, device=device) % Rn] + 0.25 * torch.randn(P, 3, device=device)
    atom_batch = torch.zeros(L, device=device, dtype=torch.long)
    res_batch = torch.zeros(Rn, device=device, dtype=torch.long)
    anchor_batch = torch.zeros(A, device=device, dtype=torch.long)
    prot_atom_batch = torch.zeros(P, device=device, dtype=torch.long)
    prot_atom_res_index = torch.arange(P, device=device, dtype=torch.long) % Rn
    backbone = SimpleNamespace(
        h_lig=torch.randn(L, H, device=device),
        h_res=torch.randn(Rn, H, device=device),
        h_anchor=torch.randn(A, H, device=device),
        p_res=torch.rand(Rn, device=device),
        p_anchor=torch.rand(A, device=device),
        f_lig=torch.randn(L, 3, device=device),
    )
    selection = make_selection(Rn, L, P, C, device=device)
    common = dict(
        backbone_out=backbone,
        lig_atom_pos_t=pos,
        atom_batch=atom_batch,
        n_atom=torch.tensor([L], device=device),
        anchor_pos=anchor_pos,
        anchor_batch=anchor_batch,
        prot_res_pos=res_pos,
        res_batch=res_batch,
        t=torch.tensor([0.37], device=device),
        rotatable_bonds=torch.tensor([[0, 1], [2, 3], [4, 5]], device=device, dtype=torch.long),
        torsion_batch=torch.zeros(3, device=device, dtype=torch.long),
        torsion_group_tid=torch.zeros((0,), device=device, dtype=torch.long),
        torsion_group_index=torch.zeros((0,), device=device, dtype=torch.long),
        torsion_dihedral_quads=None,
        lig_atom_pos_seed=pos.clone(),
        selection=selection,
        chi_axis_bond_index=torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], device=device, dtype=torch.long),
        chi_res_index=torch.arange(C, device=device, dtype=torch.long),
        chi_batch=torch.zeros(C, device=device, dtype=torch.long),
        prot_atom_pos=prot_atom_pos,
        prot_atom_feat=torch.randn(P, args.prot_atom_feat_dim, device=device),
        prot_atom_res_index=prot_atom_res_index,
        prot_atom_batch=prot_atom_batch,
        sidecar_lig_vdw_radius=torch.rand(L, device=device) + 1.0,
        sidecar_lig_partial_charge=torch.randn(L, device=device) * 0.1,
        sidecar_lig_is_hbond_donor=torch.randint(0, 2, (L,), device=device).float(),
        sidecar_lig_is_hbond_acceptor=torch.randint(0, 2, (L,), device=device).float(),
        sidecar_lig_is_aromatic=torch.randint(0, 2, (L,), device=device).float(),
        sidecar_lig_is_hydrophobe=torch.randint(0, 2, (L,), device=device).float(),
    )
    Rmat = random_rotation(device=device)
    tr = torch.tensor([3.0, -2.0, 0.7], device=device)
    backbone_rot = SimpleNamespace(
        h_lig=backbone.h_lig.clone(),
        h_res=backbone.h_res.clone(),
        h_anchor=backbone.h_anchor.clone(),
        p_res=backbone.p_res.clone(),
        p_anchor=backbone.p_anchor.clone(),
        f_lig=rotate(backbone.f_lig, Rmat),
    )
    selection_rot = make_selection(Rn, L, P, C, device=device)
    for name in [
        "local_candidate_pair_lig_raw", "local_candidate_pair_res_raw", "local_candidate_pair_source_raw",
        "local_candidate_pair_lig_before_cap", "local_candidate_pair_res_before_cap", "local_candidate_pair_source_before_cap",
        "local_candidate_pair_lig_index", "local_candidate_pair_res_index", "local_candidate_pair_source", "local_res_source",
        "local_res_index", "local_lig_atom_index", "local_prot_atom_index", "local_flex_atom_index", "local_chi_index",
    ]:
        setattr(selection_rot, name, getattr(selection, name).clone())
    for name in [
        "local_res_pocket_score", "local_res_min_dist", "local_res_contact_score", "local_res_interaction_score",
        "local_res_chi_count", "local_res_core_flag", "local_res_outer_flag", "local_res_physchem_feat",
    ]:
        setattr(selection_rot, name, getattr(selection, name).clone())
    selection_rot.local_res_force_vec = rotate(selection.local_res_force_vec, Rmat)
    common_rot = dict(common)
    common_rot.update(
        backbone_out=backbone_rot,
        lig_atom_pos_t=rotate(pos, Rmat, tr),
        lig_atom_pos_seed=rotate(pos, Rmat, tr),
        anchor_pos=rotate(anchor_pos, Rmat, tr),
        prot_res_pos=rotate(res_pos, Rmat, tr),
        selection=selection_rot,
        prot_atom_pos=rotate(prot_atom_pos, Rmat, tr),
    )
    return common, common_rot, Rmat


def make_field_case(args):
    torch.manual_seed(args.seed)
    device = args.device
    B, L, Rn, A, P, C = 1, 9, 7, 4, 14, 4
    atom_feat_dim = 7
    anchor_feat_dim = 6
    res_feat_dim = 5

    pos = torch.randn(L, 3, device=device)
    res_pos = torch.randn(Rn, 3, device=device) + torch.tensor([2.0, 0.0, 0.0], device=device)
    anchor_pos = torch.randn(A, 3, device=device) + torch.tensor([1.0, 1.0, 0.0], device=device)
    prot_atom_pos = res_pos[torch.arange(P, device=device) % Rn] + 0.25 * torch.randn(P, 3, device=device)

    atom_batch = torch.zeros(L, device=device, dtype=torch.long)
    res_batch = torch.zeros(Rn, device=device, dtype=torch.long)
    anchor_batch = torch.zeros(A, device=device, dtype=torch.long)
    prot_atom_batch = torch.zeros(P, device=device, dtype=torch.long)
    prot_atom_res_index = torch.arange(P, device=device, dtype=torch.long) % Rn

    bond_src = torch.arange(L - 1, device=device, dtype=torch.long)
    bond_dst = torch.arange(1, L, device=device, dtype=torch.long)
    lig_bond_edge_index = torch.cat([
        torch.stack([bond_src, bond_dst], dim=0),
        torch.stack([bond_dst, bond_src], dim=0),
    ], dim=1)
    res_src = torch.arange(Rn - 1, device=device, dtype=torch.long)
    res_dst = torch.arange(1, Rn, device=device, dtype=torch.long)
    prot_res_edge_index = torch.cat([
        torch.stack([res_src, res_dst], dim=0),
        torch.stack([res_dst, res_src], dim=0),
    ], dim=1)
    ar_a = torch.arange(A, device=device, dtype=torch.long).repeat_interleave(2)
    ar_r = (torch.arange(A * 2, device=device, dtype=torch.long) % Rn)
    edge_anchor_res_index = torch.stack([ar_a, ar_r], dim=0)
    edge_anchor_res_weight = torch.ones((edge_anchor_res_index.shape[1],), device=device)

    common = dict(
        lig_atom_feat=torch.randn(L, atom_feat_dim, device=device),
        lig_atom_pos_t=pos,
        lig_bond_edge_index=lig_bond_edge_index,
        atom_batch=atom_batch,
        n_atom=torch.tensor([L], device=device),
        anchor_feat=torch.randn(A, anchor_feat_dim, device=device),
        anchor_pos=anchor_pos,
        anchor_batch=anchor_batch,
        t=torch.tensor([0.37], device=device),
        rotatable_bonds=torch.tensor([[0, 1], [2, 3], [4, 5]], device=device, dtype=torch.long),
        torsion_batch=torch.zeros(3, device=device, dtype=torch.long),
        torsion_group_tid=torch.zeros((0,), device=device, dtype=torch.long),
        torsion_group_index=torch.zeros((0,), device=device, dtype=torch.long),
        prot_res_feat=torch.randn(Rn, res_feat_dim, device=device),
        prot_res_pos=res_pos,
        res_batch=res_batch,
        prot_res_edge_index=prot_res_edge_index,
        edge_anchor_res_index=edge_anchor_res_index,
        edge_anchor_res_weight=edge_anchor_res_weight,
        prot_atom_pos=prot_atom_pos,
        prot_atom_feat=torch.randn(P, args.prot_atom_feat_dim, device=device),
        prot_atom_res_index=prot_atom_res_index,
        prot_atom_batch=prot_atom_batch,
        chi_axis_bond_index=torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], device=device, dtype=torch.long),
        chi_res_index=torch.arange(C, device=device, dtype=torch.long),
        chi_valid=torch.ones(C, device=device, dtype=torch.bool),
        chi_enable_mask=torch.ones(C, device=device, dtype=torch.bool),
        chi_batch=torch.zeros(C, device=device, dtype=torch.long),
        sidecar_lig_vdw_radius=torch.rand(L, device=device) + 1.0,
        sidecar_lig_partial_charge=torch.randn(L, device=device) * 0.1,
        sidecar_lig_is_hbond_donor=torch.randint(0, 2, (L,), device=device).float(),
        sidecar_lig_is_hbond_acceptor=torch.randint(0, 2, (L,), device=device).float(),
        sidecar_lig_is_aromatic=torch.randint(0, 2, (L,), device=device).float(),
        sidecar_lig_is_hydrophobe=torch.randint(0, 2, (L,), device=device).float(),
        return_aux=False,
    )
    Rmat = random_rotation(device=device)
    tr = torch.tensor([3.0, -2.0, 0.7], device=device)
    common_rot = dict(common)
    common_rot.update(
        lig_atom_pos_t=rotate(pos, Rmat, tr),
        anchor_pos=rotate(anchor_pos, Rmat, tr),
        prot_res_pos=rotate(res_pos, Rmat, tr),
        prot_atom_pos=rotate(prot_atom_pos, Rmat, tr),
    )
    cfg = SE3TorsionFieldConfig(
        atom_feat_dim=atom_feat_dim,
        anchor_feat_dim=anchor_feat_dim,
        res_feat_dim=res_feat_dim,
        hidden=args.hidden,
        time_dim=16,
        n_message_steps=1,
        k_la_min=2,
        k_la_max=4,
        k_lr_min=2,
        k_lr_max=4,
        anchor_anchor_k=2,
        max_interaction_types=8,
        prot_atom_feat_dim=args.prot_atom_feat_dim,
        flex_max_atoms=64,
        flex_max_chi=16,
        flex_max_candidate_pairs=64,
        strict_se3_hidden_dim=args.decoder_hidden,
        strict_se3_rbf_n=args.rbf_n,
        strict_se3_use_e3nn_tp=bool(args.use_e3nn_tp),
        strict_se3_e3nn_tp_scalar_channels=args.e3nn_tp_scalar_channels,
        strict_se3_e3nn_tp_vector_channels=args.e3nn_tp_vector_channels,
        strict_se3_e3nn_tp_lmax=args.e3nn_tp_lmax,
        strict_se3_e3nn_tp_radial_hidden=args.e3nn_tp_radial_hidden,
    )
    return cfg, common, common_rot, Rmat


def output_to_map(out) -> Dict[str, torch.Tensor]:
    if isinstance(out, dict):
        return out
    return {
        "v_trans": out.v_trans,
        "omega": out.omega,
        "theta_dot": out.theta_dot,
        "chi_dot": out.chi_dot,
        "inter_pair_logits": out.inter_pair_logits,
        "inter_pair_dist_pred": out.inter_pair_dist_pred,
        "inter_pair_geom_dist_pred": out.inter_pair_geom_dist_pred,
        "inter_pair_geom_angle_pred": out.inter_pair_geom_angle_pred,
        "inter_pair_geom_angle2_pred": out.inter_pair_geom_angle2_pred,
        "inter_pair_geom_offset_pred": out.inter_pair_geom_offset_pred,
        "res_frame_gate": out.res_frame_gate,
        "res_chi_gate_all": out.res_chi_gate_all,
        "res_tr_update": out.res_tr_update,
        "res_rot_update": out.res_rot_update,
    }


def check_outputs(label: str, out_raw, out_rot_raw, Rmat: torch.Tensor, tol: float) -> tuple[float, float]:
    out = output_to_map(out_raw)
    out_rot = output_to_map(out_rot_raw)
    for gate_name in ("res_frame_gate", "res_chi_gate_all"):
        for gate_value in (out[gate_name], out_rot[gate_name]):
            if gate_value.numel() > 0 and not torch.allclose(gate_value.float(), torch.ones_like(gate_value.float()), atol=tol, rtol=tol):
                raise SystemExit(f"{label}: legacy compatibility field {gate_name} is not neutral-one")
    scalar_fields = [
        "theta_dot", "chi_dot", "inter_pair_logits", "inter_pair_dist_pred", "inter_pair_geom_dist_pred",
        "inter_pair_geom_angle_pred", "inter_pair_geom_angle2_pred", "inter_pair_geom_offset_pred",
        "res_frame_gate", "res_chi_gate_all",
    ]
    vector_fields = ["v_trans", "omega", "res_tr_update", "res_rot_update"]
    print(f"[Full-DOF SE(3) paired audit: {label}]")
    max_scalar = 0.0
    max_vector = 0.0
    for k in scalar_fields:
        e = rel_err(out[k].float(), out_rot[k].float())
        max_scalar = max(max_scalar, e)
        print(f"scalar {k:30s} err={e:.6e}")
    for k in vector_fields:
        expected = rotate(out[k].float(), Rmat)
        e = rel_err(expected, out_rot[k].float())
        max_vector = max(max_vector, e)
        print(f"vector {k:30s} err={e:.6e}")
    print(f"{label}_max_scalar_error={max_scalar:.6e}")
    print(f"{label}_max_vector_error={max_vector:.6e}")
    if max_scalar > tol or max_vector > tol:
        raise SystemExit(2)
    return max_scalar, max_vector


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="both", choices=["decoder", "field", "both"], help="decoder=decoder-only synthetic audit; field=end-to-end SE3TorsionField audit; both=run both.")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--decoder-hidden", type=int, default=512)
    ap.add_argument("--rbf-n", type=int, default=16)
    ap.add_argument("--prot-atom-feat-dim", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--use-e3nn-tp", type=int, default=1, choices=[0, 1], help="Enable the e3nn tensor-product lite block during audit.")
    ap.add_argument("--e3nn-tp-scalar-channels", type=int, default=64)
    ap.add_argument("--e3nn-tp-vector-channels", type=int, default=16)
    ap.add_argument("--e3nn-tp-lmax", type=int, default=2)
    ap.add_argument("--e3nn-tp-radial-hidden", type=int, default=192)
    args = ap.parse_args()
    if args.mode in ("decoder", "both"):
        model = InterfacePreservingStrictSE3Decoder(
            hidden=args.hidden,
            max_interaction_types=8,
            prot_atom_feat_dim=args.prot_atom_feat_dim,
            allres_chi_k=4,
            decoder_hidden=args.decoder_hidden,
            rbf_n=args.rbf_n,
            lp_atom_topk=8,
            use_e3nn_tp=bool(args.use_e3nn_tp),
            e3nn_tp_scalar_channels=args.e3nn_tp_scalar_channels,
            e3nn_tp_vector_channels=args.e3nn_tp_vector_channels,
            e3nn_tp_lmax=args.e3nn_tp_lmax,
            e3nn_tp_radial_hidden=args.e3nn_tp_radial_hidden,
        ).to(args.device)
        model.eval()
        case, case_rot, Rmat = make_case(args)
        with torch.no_grad():
            out = model(**case).tensors
            out_rot = model(**case_rot).tensors
        check_outputs("decoder", out, out_rot, Rmat, args.tol)

    if args.mode in ("field", "both"):
        cfg, case, case_rot, Rmat = make_field_case(args)
        model = SE3TorsionField(cfg).to(args.device)
        model.eval()
        with torch.no_grad():
            out = model(**case)
            out_rot = model(**case_rot)
        check_outputs("field", out, out_rot, Rmat, args.tol)


if __name__ == "__main__":
    main()
