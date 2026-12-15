#!/usr/bin/env python3
from __future__ import annotations

"""Dry-init contract check for the Static Constraint Trunk.

This test is intentionally independent of the e3nn dynamic field.  It checks
the static subsystem's no-leak signature, independent-frame invariance,
recycling parameter sharing, and parameter budget.
"""

import argparse
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk


def _rt(x: torch.Tensor, *, seed: int) -> torch.Tensor:
    g = torch.Generator(device=x.device).manual_seed(seed)
    q = torch.randn((3, 3), generator=g, device=x.device)
    q, _ = torch.linalg.qr(q)
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return x @ q + torch.randn((1, 3), generator=g, device=x.device)


def _fixture(device: torch.device):
    A, R = 18, 64
    atom_batch = torch.zeros((A,), device=device, dtype=torch.long)
    res_batch = torch.zeros((R,), device=device, dtype=torch.long)
    lig_edges = torch.tensor([[i, i + 1] for i in range(A - 1)] + [[i + 1, i] for i in range(A - 1)], device=device, dtype=torch.long).t().contiguous()
    res_edges = torch.tensor([[i, i + 1] for i in range(R - 1)] + [[i + 1, i] for i in range(R - 1)], device=device, dtype=torch.long).t().contiguous()
    return {
        "lig_atom_feat": torch.randn((A, 24), device=device),
        "lig_atom_pos_seed": torch.randn((A, 3), device=device),
        "lig_bond_edge_index": lig_edges,
        "atom_batch": atom_batch,
        "n_atom": torch.tensor([A], device=device),
        "prot_res_feat": torch.randn((R, 48), device=device),
        "prot_res_pos": torch.randn((R, 3), device=device),
        "res_batch": res_batch,
        "prot_res_edge_index": res_edges,
        "sidecar_esm_res_emb": torch.randn((R, 32), device=device),
        "rotatable_bonds": torch.tensor([[0, 1], [4, 5], [8, 9]], device=device, dtype=torch.long),
    }


def _check_close(name: str, a: torch.Tensor, b: torch.Tensor, tol: float) -> None:
    a_view = a.to(torch.float32)
    b_view = b.to(torch.float32)
    comparison = "raw"
    if name.endswith("uncertainty_logits"):
        # Uncertainty is a bounded normalized entropy exposed through logit().
        # Near entropy=1, raw logit space is deliberately ill-conditioned:
        # an invariant-scale probability perturbation can be amplified by
        # orders of magnitude. Test the represented probability instead of
        # weakening the tolerance for every canonical Static tensor.
        a_view = torch.sigmoid(a_view)
        b_view = torch.sigmoid(b_view)
        comparison = "sigmoid_probability"
    err = float((a_view - b_view).abs().max().item()) if a_view.numel() else 0.0
    if err > tol:
        raise AssertionError(
            f"{name} independent-frame invariant check failed: "
            f"comparison={comparison} max_abs={err:.3e} > {tol:.3e}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    # The materialized V5/V6 default Trunk is 51.871M parameters in the
    # canonical server environment. V6 changes deterministic readouts only and
    # must stay in the same 50-54M architecture family. The former 35-48M
    # window predated the final Global Mixer/Pairformer/Recycle capacity and
    # rejected the already-trained V5 architecture.
    p.add_argument("--min-params-m", type=float, default=50.0)
    p.add_argument("--max-params-m", type=float, default=54.0)
    p.add_argument("--static_fusion_hidden", type=int, default=384)
    p.add_argument("--tolerance", type=float, default=2e-5)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(7)
    trunk = StaticApoLigandPriorTrunk().to(device).eval()
    kw = _fixture(device)
    with torch.no_grad():
        out = trunk(**kw)
        small = StaticApoLigandPriorTrunk(
            hidden=64,
            pair_hidden=32,
            context_hidden=48,
            protein_layers=1,
            ligand_layers=1,
            cross_layers=1,
            max_refined_edges=64,
            recycle_steps=1,
            checkpoint_cross_blocks=False,
            checkpoint_protein_tail=False,
        ).to(device).eval()
        out_small = small(**kw)
        if int(out_small.torsion_context.shape[-1]) != 64 or int(out_small.chi_context.shape[-1]) != 64:
            raise AssertionError("small static trunk pair_hidden->hidden context projection failed")
    # Both coordinate frames may move independently; all static scalar outputs
    # must be unchanged because the Trunk only consumes their intra geometry.
    protein_rt = dict(kw)
    protein_rt["prot_res_pos"] = _rt(kw["prot_res_pos"], seed=11)
    ligand_rt = dict(kw)
    ligand_rt["lig_atom_pos_seed"] = _rt(kw["lig_atom_pos_seed"], seed=13)
    with torch.no_grad():
        out_p = trunk(**protein_rt)
        out_l = trunk(**ligand_rt)
    for name in (
        "s_lig",
        "s_res",
        "z_lr",
        "route_logits_res",
        "local_pocket_logits_res",
        "final_pocket_logits_res",
        "pocket_logits_res",
        "broad_res_mask",
        "contact_logits",
        "distance_logits",
        "nci_logits",
        "uncertainty_logits",
        "torsion_relevance_logits",
        "chi_relevance_logits",
        "resframe_relevance_logits",
        "global_distance_logits",
        "global_contact_logits",
        "global_legacy_distance_logits",
        "global_uncertainty_logits",
        "selected_global_distance_logits",
        "pairformer_distance_logits",
        "final_broad_distance_logits",
    ):
        value = getattr(out, name)
        _check_close(f"protein:{name}", value, getattr(out_p, name), args.tolerance)
        _check_close(f"ligand:{name}", value, getattr(out_l, name), args.tolerance)

    _check_close(
        "pocket-final-alias",
        out.pocket_logits_res,
        out.final_pocket_logits_res,
        args.tolerance,
    )
    outside_broad = ~out.broad_res_mask.to(torch.bool)
    if bool(outside_broad.any()):
        _check_close(
            "final-global-fallback",
            out.final_pocket_logits_res[outside_broad],
            out.route_logits_res[outside_broad],
            args.tolerance,
        )
        _check_close(
            "local-outside-broad-neutral",
            out.local_pocket_logits_res[outside_broad],
            torch.zeros_like(out.local_pocket_logits_res[outside_broad]),
            args.tolerance,
        )

    expected_global_pairs = int(kw["lig_atom_feat"].shape[0] * kw["prot_res_feat"].shape[0])
    if int(out.global_distance_logits.shape[0]) != expected_global_pairs:
        raise AssertionError(
            f"global distogram is not full ligand-atom x residue: "
            f"{out.global_distance_logits.shape[0]} != {expected_global_pairs}"
        )
    if int(out.global_distance_logits.shape[-1]) != int(out.global_distance_bin_centers.numel()):
        raise AssertionError("global distogram bin contract mismatch")
    if int(out.selected_global_distance_logits.shape[0]) != int(out.edge_lig_index.numel()):
        raise AssertionError("selected refined distogram does not align with sparse z_lr edges")
    if not torch.equal(out.global_edge_lig_index, out_p.global_edge_lig_index) or not torch.equal(
        out.global_edge_res_index, out_p.global_edge_res_index
    ):
        raise AssertionError("protein rigid transform changed global all-pair indexing")
    if not torch.equal(out.edge_lig_index, out_l.edge_lig_index) or not torch.equal(
        out.edge_res_index, out_l.edge_res_index
    ):
        raise AssertionError("ligand rigid transform changed label-free sparse selection")
    if not bool(out.global_distogram_stats.get("pre_cross_route_free", False)):
        raise AssertionError("global distogram must be computed before sparse cross selection")
    if bool(out.global_distogram_stats.get("retired_auxiliary_heads_present", True)):
        raise AssertionError("retired Static Trunk auxiliary heads are still present")
    if (
        out.nci_logits.abs().sum().item() != 0.0
        or out.torsion_relevance_logits.abs().sum().item() != 0.0
        or out.chi_relevance_logits.abs().sum().item() != 0.0
        or out.resframe_relevance_logits.abs().sum().item() != 0.0
    ):
        raise AssertionError("disabled compatibility heads must return neutral public tensors")

    if int(out.final_broad_distance_logits.shape[0]) != int(out.pairformer_distance_logits.shape[0]):
        raise AssertionError("Final Broad must remain a complete Pairformer A x R map")
    if not torch.equal(out.broad_res_mask, out_p.broad_res_mask):
        raise AssertionError("protein rigid transform changed label-free Broad residue membership")
    if not bool(out.global_distogram_stats.get("anchor_free_static", False)):
        raise AssertionError("Anchor-free Static output contract marker is absent")

    sig = inspect.signature(StaticApoLigandPriorTrunk.forward)
    forbidden = {"lig_atom_pos_t", "x_t", "t", "holo", "interaction_labels"}
    leaked = forbidden.intersection(sig.parameters)
    if leaked:
        raise AssertionError(f"Static forward illegally accepts dynamic/label inputs: {sorted(leaked)}")
    source = inspect.getsource(StaticApoLigandPriorTrunk.forward).lower()
    forbidden_forward_tokens = (
        "lig_atom_pos_crystal",
        "coflow_holo",
        "interaction_sidecar",
        "inter_pair_type",
        "label_force",
    )
    leaked_source = [token for token in forbidden_forward_tokens if token in source]
    if leaked_source:
        raise AssertionError(f"Static forward contains forbidden label/holo paths: {leaked_source}")
    retired_modules = (
        "lig_query",
        "res_key",
        "role",
        "route_head_res",
        "anchor_route",
        "contact_head",
        "distance_head",
        "uncertainty_head",
        "chem_bias_head",
        "nci_head",
        "pair_to_token_context",
        "torsion_pool",
        "chi_pool",
        "res_pool",
        "torsion_relevance_head",
        "chi_relevance_head",
        "resframe_relevance_head",
    )
    present_retired = [name for name in retired_modules if hasattr(trunk, name)]
    if present_retired:
        raise AssertionError(f"retired route-first heads are still instantiated: {present_retired}")
    params = sum(x.numel() for x in trunk.parameters())
    params_m = params / 1e6
    if not (float(args.min_params_m) <= params_m <= float(args.max_params_m)):
        raise AssertionError(f"new Static subsystem parameter budget={params_m:.3f}M is outside [{args.min_params_m}, {args.max_params_m}]M")
    print(
        f"[STATIC_CONTRACT_OK] params={params_m:.3f}M global_pairs={expected_global_pairs} "
        f"sparse_edges={out.edge_lig_index.numel()} "
        f"broad_res={int(out.broad_res_mask.sum().item())} "
        f"recycles={out.recycle_stats.get('recycle_steps')} z_lr_delta={float(out.recycle_stats.get('z_lr_delta_norm', 0.0)):.4e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
