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
from multiflowdock.models.terminal_nci_interaction_scorer import (
    TerminalEquivariantNCIConfig,
    TerminalEquivariantNCIInteractionScorer,
    terminal_nci_interaction_loss,
)


class DummyBatch:
    pass


def make_prior(device: torch.device, n_atom: int = 24, n_res: int = 96, n_anchor: int = 32, n_edge: int = 768) -> StaticApoLigandPriorOutput:
    edge_lig = torch.randint(0, n_atom, (n_edge,), device=device)
    edge_res = torch.randint(0, n_res, (n_edge,), device=device)
    return StaticApoLigandPriorOutput(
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--candidate_mode", default="sparse", choices=["sparse", "full_lig_res", "full_ligres_compact"])
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    torch.manual_seed(13)
    n_atom, n_res, n_prot_atom = 8, 24, 96
    prior = make_prior(device, n_atom=n_atom, n_res=n_res, n_anchor=8, n_edge=96)
    lig_pos = torch.randn(n_atom, 3, device=device)
    res_pos = torch.randn(n_res, 3, device=device) * 4.0
    prot_atom_res = torch.arange(n_res, device=device).repeat_interleave(4)
    prot_atom_pos = res_pos[prot_atom_res] + 0.35 * torch.randn(n_prot_atom, 3, device=device)
    dense_contract = str(args.candidate_mode) in {"full_lig_res", "full_ligres_compact"}
    label_n = 12
    contract_lig = (torch.arange(label_n, device=device) % n_atom).to(torch.long) if dense_contract else None
    contract_res = ((torch.arange(label_n, device=device) * 2) % n_res).to(torch.long) if dense_contract else None
    contract_mask = torch.zeros((label_n, 14), dtype=torch.uint8, device=device) if dense_contract else None
    if dense_contract:
        contract_mask[:, 1] = 1
        contract_mask[:, 2] = (torch.arange(label_n, device=device) % 2 == 0).to(torch.uint8)
    model = TerminalEquivariantNCIInteractionScorer(TerminalEquivariantNCIConfig(candidate_mode=str(args.candidate_mode), dense_loss_enable=True)).to(device)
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
        prot_atom_feat=torch.randn(n_prot_atom, 16, device=device),
        prot_atom_is_sidechain=(torch.arange(n_prot_atom, device=device) % 4 >= 2).to(torch.uint8),
        prot_atom_is_backbone=(torch.arange(n_prot_atom, device=device) % 4 < 2).to(torch.uint8),
        lig_partial_charge=torch.randn(n_atom, device=device),
        lig_is_hbond_donor=(torch.rand(n_atom, device=device) > 0.7).to(torch.uint8),
        lig_is_hbond_acceptor=(torch.rand(n_atom, device=device) > 0.7).to(torch.uint8),
        lig_is_aromatic=(torch.rand(n_atom, device=device) > 0.8).to(torch.uint8),
        lig_is_hydrophobe=(torch.rand(n_atom, device=device) > 0.5).to(torch.uint8),
        label_lig_atom_index=contract_lig,
        label_res_index=contract_res,
        label_type_mask=contract_mask,
        return_aux=True,
    )
    E = int(out["edge_lig_atom_index"].numel())
    assert out["interaction_exist_logit"].shape == (E,)
    assert out["interaction_type_logits"].shape == (E, 14)
    assert out["ligand_site_type_logits"].shape == (n_atom, 14)
    assert out["residue_site_type_logits"].shape == (n_res, 14)
    b = DummyBatch()
    if dense_contract:
        b.inter_pair_lig_atom_index = contract_lig.detach()
        b.inter_pair_res_index = contract_res.detach()
        b.inter_pair_type_mask = contract_mask.detach()
        pos_n = int(contract_lig.numel())
    else:
        # Use a few predicted candidate edges as labels so sparse mode verifies loss-side matching.
        pos = torch.arange(min(E, 12), device=device)
        b.inter_pair_lig_atom_index = out["edge_lig_atom_index"][pos].detach()
        b.inter_pair_res_index = out["edge_res_index"][pos].detach()
        b.inter_pair_type_mask = torch.zeros((int(pos.numel()), 14), dtype=torch.uint8, device=device)
        if pos.numel():
            b.inter_pair_type_mask[:, 1] = 1
            b.inter_pair_type_mask[:, 2] = (torch.arange(pos.numel(), device=device) % 2 == 0).to(torch.uint8)
        pos_n = int(pos.numel())
    b.inter_pair_min_dist = torch.full((pos_n,), 3.0, device=device)
    b.inter_inst_pair_index_flat = torch.zeros((0,), dtype=torch.long, device=device)
    b.inter_inst_pair_ptr = torch.zeros((1,), dtype=torch.long, device=device)
    b.atom_batch = torch.zeros(n_atom, dtype=torch.long, device=device)
    loss, stats = terminal_nci_interaction_loss(out, b, candidate_mode=str(args.candidate_mode), dense_loss_enable=(str(args.candidate_mode) in {"full_lig_res", "full_ligres_compact"}))
    assert torch.isfinite(loss)
    assert stats["positive_pair_candidate_recall"] > 0.0
    if str(args.candidate_mode) in {"full_lig_res", "full_ligres_compact"}:
        assert E <= n_atom * n_res, (E, n_atom * n_res)
        assert stats["positive_pair_candidate_recall"] == 1.0
        assert stats["dense_exist_neg_sampled_n"] > 0
        assert stats["dense_type_neg_sampled_n"] > 0
    params = sum(p.numel() for p in model.parameters())
    print(f"[TERMINAL_NCI_CONTRACT_OK] mode={args.candidate_mode} params={params/1e6:.3f}M edges={E} loss={float(loss.detach().cpu()):.4f} pair_recall={stats['positive_pair_candidate_recall']:.3f}")


if __name__ == "__main__":
    main()
