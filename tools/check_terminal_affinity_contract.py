#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.models.static_trunk_types import StaticApoLigandPriorOutput
from multiflowdock.models.terminal_affinity_scorer import (
    TerminalAffinityScorerConfig,
    TerminalAffinityValueScorer,
    terminal_affinity_loss,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    torch.manual_seed(7)
    n_atom, n_res, n_anchor, n_edge = 24, 96, 32, 512
    n_prot_atom = n_res * 4
    edge_lig = torch.randint(0, n_atom, (n_edge,), device=device)
    edge_res = torch.randint(0, n_res, (n_edge,), device=device)
    prior = StaticApoLigandPriorOutput(
        s_lig=torch.randn(n_atom, 256, device=device),
        s_res=torch.randn(n_res, 256, device=device),
        s_anchor=torch.randn(n_anchor, 256, device=device),
        z_lr=torch.randn(n_edge, 160, device=device),
        edge_lig_index=edge_lig,
        edge_res_index=edge_res,
        edge_batch=torch.zeros(n_edge, dtype=torch.long, device=device),
        route_logits_res=torch.randn(n_res, device=device),
        route_logits_anchor=torch.randn(n_anchor, device=device),
        contact_logits=torch.randn(n_edge, device=device),
        distance_logits=torch.randn(n_edge, 8, device=device),
        nci_logits=torch.randn(n_edge, 14, device=device),
        uncertainty_logits=torch.randn(n_edge, device=device),
        torsion_context=torch.zeros(0, 256, device=device),
        chi_context=torch.randn(n_res, 256, device=device),
        res_context=torch.randn(n_res, 256, device=device),
        torsion_relevance_logits=torch.zeros(0, device=device),
        chi_relevance_logits=torch.randn(n_res, device=device),
        resframe_relevance_logits=torch.randn(n_res, device=device),
        broad_lig_query=torch.randn(n_atom, 224, device=device),
        broad_res_key=torch.randn(n_res, 224, device=device),
        recycle_stats={},
    )
    model = TerminalAffinityValueScorer(TerminalAffinityScorerConfig()).to(device)
    lig_seed = torch.randn(n_atom, 3, device=device)
    lig_pos = lig_seed + 0.05 * torch.randn(n_atom, 3, device=device)
    res_pos = torch.randn(n_res, 3, device=device) * 4.0
    prot_atom_res = torch.arange(n_res, device=device).repeat_interleave(4)
    prot_atom_pos = res_pos[prot_atom_res] + 0.4 * torch.randn(n_prot_atom, 3, device=device)
    bond_u = torch.arange(0, n_atom - 1, device=device)
    lig_bond_edge_index = torch.stack([bond_u, bond_u + 1], dim=0)
    lig_bond_edge_attr = torch.randn(n_atom - 1, 4, device=device)
    quads = torch.stack([
        torch.arange(0, n_atom - 3, device=device),
        torch.arange(1, n_atom - 2, device=device),
        torch.arange(2, n_atom - 1, device=device),
        torch.arange(3, n_atom, device=device),
    ], dim=-1)
    out = model(
        static_prior=prior,
        candidate_lig_pos=lig_pos,
        candidate_res_pos=res_pos,
        atom_batch=torch.zeros(n_atom, dtype=torch.long, device=device),
        res_batch=torch.zeros(n_res, dtype=torch.long, device=device),
        candidate_prot_atom_pos=prot_atom_pos,
        prot_atom_res_index=prot_atom_res,
        prot_atom_batch=torch.zeros(n_prot_atom, dtype=torch.long, device=device),
        prot_atom_valid=torch.ones(n_prot_atom, dtype=torch.uint8, device=device),
        prot_atom_feat=torch.randn(n_prot_atom, 12, device=device),
        prot_atom_is_sidechain=(torch.arange(n_prot_atom, device=device) % 4 >= 2).to(torch.uint8),
        prot_atom_is_backbone=(torch.arange(n_prot_atom, device=device) % 4 < 2).to(torch.uint8),
        lig_atom_pos_seed=lig_seed,
        lig_bond_edge_index=lig_bond_edge_index,
        lig_bond_edge_attr=lig_bond_edge_attr,
        torsion_dihedral_quads=quads,
        lig_partial_charge=torch.randn(n_atom, device=device),
        lig_is_hbond_donor=(torch.rand(n_atom, device=device) > 0.7).to(torch.uint8),
        lig_is_hbond_acceptor=(torch.rand(n_atom, device=device) > 0.7).to(torch.uint8),
        lig_is_aromatic=(torch.rand(n_atom, device=device) > 0.8).to(torch.uint8),
        lig_is_hydrophobe=(torch.rand(n_atom, device=device) > 0.5).to(torch.uint8),
        return_aux=True,
    )
    target = torch.tensor([7.1], device=device)
    mask = torch.tensor([1], device=device, dtype=torch.uint8)
    type_cls = torch.tensor([2], device=device, dtype=torch.long)
    loss, stats = terminal_affinity_loss(out, target, mask, type_cls)
    assert out["p_affinity"].shape == (1,)
    assert out["affinity_type_logits"].shape == (1, 2)
    assert out.get("aux", {}).get("atom_site_valid_frac", torch.zeros(1, device=device)).mean() > 0
    assert torch.isfinite(loss)
    params = sum(p.numel() for p in model.parameters())
    print(f"[TERMINAL_AFFINITY_CONTRACT_OK] params={params/1e6:.3f}M loss={float(loss.detach().cpu()):.4f} stats={stats}")


if __name__ == "__main__":
    main()
