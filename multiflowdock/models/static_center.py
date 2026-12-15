"""Ligand-conditioned single-center readout; no targets or Cartesian features.

The logits are center contribution weights, NOT calibrated pocket probabilities.
Coordinates enter only the separate equivariant barycenter operation.
"""
from __future__ import annotations

import torch
from torch import nn


def center_from_logits(logits, positions, res_batch, batch_n):
    if logits.shape != res_batch.shape or positions.shape != (logits.numel(), 3):
        raise ValueError("CENTER_INPUT_SHAPE")
    if not torch.isfinite(logits).all() or not torch.isfinite(positions).all():
        raise ValueError("CENTER_NONFINITE_INPUT")
    if ((res_batch < 0) | (res_batch >= batch_n)).any():
        raise ValueError("CENTER_BATCH_INDEX")
    centers = []
    for bid in range(batch_n):
        mask = res_batch == bid
        if not mask.any():
            raise ValueError(f"CENTER_EMPTY_RECEPTOR:{bid}")
        weights = logits[mask].float().softmax(0)
        centers.append((weights[:, None] * positions[mask].float()).sum(0))
    return torch.stack(centers)


class PairResiduePool(nn.Module):
    """Normalized attention over available ligand edges, not an edge-count sum."""

    def __init__(self, pair_dim, bins, width):
        super().__init__()
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.encode = nn.Sequential(nn.Linear(pair_dim + bins, 128), nn.SiLU())
        self.attention = nn.Linear(128, 1)
        self.value = nn.Linear(128, width)

    def forward(self, pair, distance_logits, residue_index, residue_n):
        feature = self.encode(torch.cat((self.pair_norm(pair),
                                         distance_logits.float().softmax(-1).to(pair.dtype)), -1))
        score = self.attention(feature).squeeze(-1).float()
        maximum = score.new_full((residue_n,), -torch.inf)
        maximum.scatter_reduce_(0, residue_index, score.detach(), reduce="amax", include_self=True)
        weight = (score - maximum[residue_index]).exp()
        denominator = weight.new_zeros(residue_n).index_add(0, residue_index, weight)
        weight = weight / denominator[residue_index].clamp_min(1e-12)
        value = self.value(feature).float()
        pooled = value.new_zeros((residue_n, value.shape[-1])).index_add(
            0, residue_index, weight[:, None] * value)
        return pooled, denominator > 0


class StaticCenterHead(nn.Module):
    """Whole-receptor global evidence with masked PF/Sparse residual fusion."""

    def __init__(self, hidden, pair_hidden, bins, width=256):
        super().__init__()
        self.width = width
        self.global_pool = PairResiduePool(pair_hidden, bins, width)
        self.pf_pool = PairResiduePool(pair_hidden, bins, width)
        self.sparse_pool = PairResiduePool(pair_hidden, bins, width)
        self.global_single = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.final_single = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.ligand = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        # route/local/W8 scores plus explicit availability; absent local != negative.
        self.metadata = nn.Linear(6, width)
        self.gates = nn.Linear(width * 3, 2)
        self.transitions = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512), nn.SiLU(),
                          nn.Linear(512, width)) for _ in range(2)])
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                                     nn.SiLU(), nn.Linear(128, 1))

    def forward(self, *, protein_global, protein_final, ligand_final, atom_batch,
                res_batch, global_summary, pf_pair, pf_logits, pf_res,
                sparse_pair, sparse_logits, sparse_res, route_logits,
                local_logits, broad_mask, workspace_logits, workspace_active,
                return_features=False):
        residue_n = protein_global.shape[0]
        pf, pf_valid = self.pf_pool(pf_pair, pf_logits, pf_res, residue_n)
        sparse, sparse_valid = self.sparse_pool(sparse_pair, sparse_logits, sparse_res, residue_n)
        batch_n = int(res_batch.max()) + 1
        ligand_sum = ligand_final.new_zeros((batch_n, ligand_final.shape[-1])).index_add(
            0, atom_batch, ligand_final)
        counts = torch.bincount(atom_batch, minlength=batch_n).clamp_min(1)
        ligand_mean = ligand_sum / counts[:, None].to(ligand_sum)
        w8_valid = broad_mask & bool(workspace_active)
        w8 = torch.where(w8_valid, workspace_logits, torch.zeros_like(workspace_logits))
        metadata = torch.stack((route_logits.sigmoid(),
                                torch.where(broad_mask, local_logits.sigmoid(), 0.),
                                torch.where(w8_valid, w8.sigmoid(), 0.),
                                broad_mask.float(), sparse_valid.float(), w8_valid.float()), -1)
        base = (self.global_single(protein_global) + self.final_single(protein_final)
                + self.ligand(ligand_mean)[res_batch] + global_summary
                + self.metadata(metadata.to(protein_final.dtype)))
        gates = self.gates(torch.cat((base, pf, sparse), -1)).sigmoid()
        fused = (base + gates[:, :1] * pf * pf_valid[:, None]
                 + gates[:, 1:] * sparse * sparse_valid[:, None])
        for transition in self.transitions:
            fused = fused + transition(fused)
        logits = self.readout(fused).squeeze(-1).float()
        if not torch.isfinite(logits).all():
            raise ValueError("CENTER_NONFINITE_LOGITS")
        return (logits, fused) if return_features else logits
