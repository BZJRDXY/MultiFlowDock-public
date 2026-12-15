#!/usr/bin/env python3
from __future__ import annotations

"""Verify that static_trunk_only bypasses every dynamic generator module."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from multiflowdock.models.se3torsion_field import SE3TorsionField, SE3TorsionFieldConfig


class _ForbiddenForward(nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("static_trunk_only incorrectly entered a dynamic generator module")


def _edges(n: int, device: torch.device) -> torch.Tensor:
    pairs = [(i, i + 1) for i in range(n - 1)] + [(i + 1, i) for i in range(n - 1)]
    return torch.tensor(pairs, device=device, dtype=torch.long).t().contiguous()


def _fixture(device: torch.device) -> dict[str, torch.Tensor]:
    atom_n, res_n, anchor_n = 12, 40, 10
    return {
        "lig_atom_feat": torch.randn((atom_n, 24), device=device),
        "lig_atom_pos_t": torch.randn((atom_n, 3), device=device),
        "lig_atom_pos_seed": torch.randn((atom_n, 3), device=device),
        "lig_bond_edge_index": _edges(atom_n, device),
        "atom_batch": torch.zeros((atom_n,), device=device, dtype=torch.long),
        "n_atom": torch.tensor([atom_n], device=device),
        "anchor_feat": torch.randn((anchor_n, 16), device=device),
        "anchor_pos": torch.randn((anchor_n, 3), device=device),
        "anchor_batch": torch.zeros((anchor_n,), device=device, dtype=torch.long),
        "t": torch.tensor([0.5], device=device),
        "rotatable_bonds": torch.tensor([[0, 1], [4, 5]], device=device, dtype=torch.long),
        "torsion_batch": torch.zeros((2,), device=device, dtype=torch.long),
        "torsion_group_tid": torch.zeros((atom_n,), device=device, dtype=torch.long),
        "torsion_group_index": torch.arange(atom_n, device=device, dtype=torch.long),
        "prot_res_feat": torch.randn((res_n, 48), device=device),
        "prot_res_pos": torch.randn((res_n, 3), device=device),
        "prot_res_pos_apo": torch.randn((res_n, 3), device=device),
        "res_batch": torch.zeros((res_n,), device=device, dtype=torch.long),
        "prot_res_edge_index": _edges(res_n, device),
        "edge_anchor_res_index": torch.stack([
            torch.arange(anchor_n, device=device).repeat_interleave(4),
            torch.arange(anchor_n * 4, device=device),
        ]),
        "edge_anchor_res_weight": torch.ones((anchor_n * 4,), device=device),
        "chi_res_index": torch.tensor([0, 1, 2], device=device, dtype=torch.long),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(13)
    cfg = SE3TorsionFieldConfig(
        atom_feat_dim=24,
        anchor_feat_dim=16,
        res_feat_dim=48,
        hidden=128,
        strict_se3_hidden_dim=128,
        strict_se3_depth=2,
        strict_se3_use_e3nn_tp=False,
        static_trunk_enabled=True,
        static_trunk_use_esm=False,
        static_trunk_hidden=64,
        static_trunk_pair_hidden=32,
        static_trunk_context_hidden=48,
        static_trunk_protein_layers=1,
        static_trunk_ligand_layers=1,
        static_trunk_cross_layers=1,
        static_trunk_recycle_steps=1,
        static_trunk_checkpoint_cross_blocks=False,
        static_trunk_checkpoint_protein_tail=False,
    )
    model = SE3TorsionField(cfg).to(device).train()
    kw = _fixture(device)

    # Match trainer startup ordering: materialize legacy Lazy modules once,
    # then freeze them before the static-only warmup and training loop.
    with torch.no_grad():
        model(**kw, return_aux=False, static_trunk_only=False)
    uninitialized = [
        name for name, param in model.named_parameters()
        if isinstance(param, torch.nn.parameter.UninitializedParameter)
    ]
    if uninitialized:
        raise AssertionError("dynamic materialization left lazy parameters: " + ", ".join(uninitialized))
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("static_trunk."))

    model.backbone = _ForbiddenForward()
    model.strict_se3_decoder = _ForbiddenForward()
    model.static_fusion = _ForbiddenForward()
    out, aux = model(**kw, return_aux=True, static_trunk_only=True)
    prior = aux.get("static_prior")
    if prior is None or not bool(aux.get("static_trunk_only", False)):
        raise AssertionError("static_trunk_only did not return the static prior contract")
    if out.v_trans.abs().sum().item() != 0.0 or out.theta_dot.abs().sum().item() != 0.0:
        raise AssertionError("static_trunk_only compatibility outputs must be neutral zeros")
    loss = (
        prior.global_distance_logits.square().mean()
        + 0.25 * prior.selected_global_distance_logits.square().mean()
    )
    loss.backward()
    grad_n = sum(1 for p in model.static_trunk.parameters() if p.grad is not None)
    if grad_n == 0:
        raise AssertionError("Static Trunk received no gradient in static_trunk_only mode")
    grad_names = {
        name for name, param in model.static_trunk.named_parameters()
        if param.grad is not None and bool(torch.isfinite(param.grad).all())
    }
    if not any(name.startswith("global_lig_bin_proj.") for name in grad_names):
        raise AssertionError("global distogram projection received no finite gradient")
    if not any(name.startswith("cross_blocks.") for name in grad_names):
        raise AssertionError("sparse Cross Blocks received no finite refinement gradient")
    print(
        f"[STATIC_TRUNK_ONLY_OK] edges={prior.edge_lig_index.numel()} "
        f"static_grad_tensors={grad_n} dynamic_bypassed=1",
        flush=True,
    )


if __name__ == "__main__":
    main()
