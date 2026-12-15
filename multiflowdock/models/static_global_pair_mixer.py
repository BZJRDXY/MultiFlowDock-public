from __future__ import annotations

"""Lightweight route-free global ligand-residue pair reasoning.

The mixer propagates an ``A x R`` pair table only along sparse ligand and
protein graphs. It never constructs dense ``A x A x R`` or ``A x R x R``
activations, so whole-protein search remains substantially cheaper than the
bounded local Pairformer used after broad-pocket selection.
"""

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint


class _SparseAxisUpdate(nn.Module):
    def __init__(
        self,
        pair_hidden: int,
        edge_feature_dim: int,
        factor_hidden: int,
        *,
        factors: int = 4,
        token_chunk_size: int = 16,
        edge_chunk_size: int = 2048,
    ) -> None:
        super().__init__()
        c = int(pair_hidden)
        inner = int(max(8, factor_hidden)) * int(max(1, factors))
        self.inner = inner
        self.token_chunk_size = int(max(1, token_chunk_size))
        self.edge_chunk_size = int(max(1, edge_chunk_size))
        self.recompute_messages = False  # Opt-in engineering path; legacy unchanged.
        self.norm = nn.LayerNorm(c)
        self.source = nn.Linear(c, inner)
        self.target = nn.Linear(c, inner)
        self.edge = nn.Linear(int(edge_feature_dim), inner)
        self.output = nn.Linear(inner, c)
        self.output_gate = nn.Linear(c, c)

    @staticmethod
    def _valid_edges(edge_index: torch.Tensor, token_n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(edge_index) or edge_index.numel() == 0:
            empty = torch.zeros((0,), device=edge_index.device, dtype=torch.long)
            return empty, empty, empty
        edge = edge_index.to(dtype=torch.long).view(2, -1)
        src, dst = edge[0], edge[1]
        valid = (src >= 0) & (src < int(token_n)) & (dst >= 0) & (dst < int(token_n))
        keep = torch.nonzero(valid, as_tuple=False).view(-1)
        return src[keep], dst[keep], keep

    def forward(
        self,
        pair: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feature: torch.Tensor,
        *,
        axis: int,
    ) -> torch.Tensor:
        if pair.numel() == 0:
            return torch.zeros_like(pair)
        if int(axis) not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")
        token_n = int(pair.shape[int(axis)])
        src, dst, keep = self._valid_edges(edge_index, token_n)
        if src.numel() == 0:
            return torch.zeros_like(pair)
        edge_feature = edge_feature.to(device=pair.device, dtype=torch.float32)
        if int(edge_feature.shape[0]) != int(edge_index.reshape(2, -1).shape[1]):
            raise ValueError("global pair mixer edge feature count mismatch")
        edge_feature = edge_feature[keep]
        norm_pair = self.norm(pair)
        count = torch.bincount(dst, minlength=token_n).to(torch.float32).clamp_min(1.0)
        chunks: list[torch.Tensor] = []

        other_n = int(pair.shape[1 - int(axis)])
        for start in range(0, other_n, self.token_chunk_size):
            end = min(other_n, start + self.token_chunk_size)
            if int(axis) == 0:
                local_pair = norm_pair[:, start:end, :]
                aggregate = pair.new_zeros((token_n, end - start, self.inner))
            else:
                local_pair = norm_pair[start:end, :, :]
                aggregate = pair.new_zeros((end - start, token_n, self.inner))
            for edge_start in range(0, int(src.numel()), self.edge_chunk_size):
                edge_end = min(int(src.numel()), edge_start + self.edge_chunk_size)
                src_e, dst_e = src[edge_start:edge_end], dst[edge_start:edge_end]
                def message_block(values, features, sources, targets, _axis=axis):
                    edge_e = self.edge(features).to(values.dtype)
                    if int(_axis) == 0:
                        source = self.source(values[sources])
                        target = self.target(values[targets])
                        return source * torch.sigmoid(target + edge_e[:, None, :])
                    source = self.source(values[:, sources, :])
                    target = self.target(values[:, targets, :])
                    return source * torch.sigmoid(target + edge_e[None, :, :])
                arguments = (local_pair, edge_feature[edge_start:edge_end], src_e, dst_e)
                if self.recompute_messages and self.training and torch.is_grad_enabled():
                    message = activation_checkpoint(message_block, *arguments, use_reentrant=False)
                else:
                    message = message_block(*arguments)
                aggregate.index_add_(int(axis), dst_e, message.to(dtype=aggregate.dtype))
            if int(axis) == 0:
                aggregate = aggregate / count[:, None, None].to(aggregate.dtype)
                chunks.append(self.output(aggregate).to(dtype=pair.dtype))
            else:
                aggregate = aggregate / count[None, :, None].to(aggregate.dtype)
                chunks.append(self.output(aggregate).to(dtype=pair.dtype))
        update = torch.cat(chunks, dim=1 - int(axis))
        gate = torch.sigmoid(self.output_gate(norm_pair)).to(dtype=update.dtype)
        return (gate * update).to(dtype=pair.dtype)


class GlobalFactorizedPairMixerBlock(nn.Module):
    def __init__(
        self,
        *,
        pair_hidden: int,
        edge_feature_dim: int,
        factor_hidden: int,
        transition_mult: int,
        dropout: float,
        token_chunk_size: int,
        edge_chunk_size: int,
    ) -> None:
        super().__init__()
        c = int(pair_hidden)
        self.ligand_axis = _SparseAxisUpdate(
            c,
            edge_feature_dim,
            factor_hidden,
            token_chunk_size=token_chunk_size,
            edge_chunk_size=edge_chunk_size,
        )
        self.residue_axis = _SparseAxisUpdate(
            c,
            edge_feature_dim,
            factor_hidden,
            token_chunk_size=token_chunk_size,
            edge_chunk_size=edge_chunk_size,
        )
        # ``factor_hidden`` is the mixer bottleneck width.  Keeping the
        # transition tied to that bottleneck gives the V4 contract exactly:
        # 160 -> (128 * 4 = 512) -> 160, rather than silently expanding to
        # 160 -> 640 -> 160.
        transition_hidden = int(max(8, factor_hidden)) * int(max(2, transition_mult))
        self.transition = nn.Sequential(
            nn.LayerNorm(c),
            nn.Linear(c, transition_hidden),
            nn.SiLU(),
            nn.Dropout(float(max(0.0, dropout))),
            nn.Linear(transition_hidden, c),
        )
        self.ligand_axis_scale = nn.Parameter(torch.full((1,), 0.10))
        self.residue_axis_scale = nn.Parameter(torch.full((1,), 0.10))
        self.transition_scale = nn.Parameter(torch.full((1,), 0.10))

    def forward(
        self,
        pair: torch.Tensor,
        ligand_edge_index: torch.Tensor,
        ligand_edge_feature: torch.Tensor,
        residue_edge_index: torch.Tensor,
        residue_edge_feature: torch.Tensor,
    ) -> torch.Tensor:
        pair = pair + self.ligand_axis_scale.to(pair.dtype) * self.ligand_axis(
            pair, ligand_edge_index, ligand_edge_feature, axis=0
        )
        pair = pair + self.residue_axis_scale.to(pair.dtype) * self.residue_axis(
            pair, residue_edge_index, residue_edge_feature, axis=1
        )
        pair = pair + self.transition_scale.to(pair.dtype) * self.transition(pair)
        return pair


class GlobalFactorizedPairMixer(nn.Module):
    """Sparse-axis mixer producing a small residual over the base distogram."""

    def __init__(
        self,
        *,
        single_hidden: int,
        pair_hidden: int,
        distance_bins: int,
        chem_dim: int,
        edge_feature_dim: int,
        layers: int = 4,
        factor_hidden: int = 128,
        transition_mult: int = 4,
        dropout: float = 0.0,
        residual_scale: float = 0.01,
        activation_checkpointing: bool = True,
        token_chunk_size: int = 16,
        edge_chunk_size: int = 2048,
    ) -> None:
        super().__init__()
        c = int(pair_hidden)
        self.activation_checkpointing = bool(activation_checkpointing)
        self.ligand_init = nn.Linear(int(single_hidden), c)
        self.residue_init = nn.Linear(int(single_hidden), c)
        self.chem_init = nn.Linear(int(chem_dim), c)
        self.blocks = nn.ModuleList(
            [
                GlobalFactorizedPairMixerBlock(
                    pair_hidden=c,
                    edge_feature_dim=edge_feature_dim,
                    factor_hidden=factor_hidden,
                    transition_mult=transition_mult,
                    dropout=dropout,
                    token_chunk_size=token_chunk_size,
                    edge_chunk_size=edge_chunk_size,
                )
                for _ in range(int(max(1, layers)))
            ]
        )
        self.distance_residual = nn.Sequential(
            nn.LayerNorm(c),
            nn.Linear(c, c * 4),
            nn.SiLU(),
            nn.Linear(c * 4, int(distance_bins)),
        )
        nn.init.normal_(self.distance_residual[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.distance_residual[-1].bias)
        self.residual_scale = nn.Parameter(torch.full((1,), float(residual_scale)))

    def forward(
        self,
        *,
        ligand_single: torch.Tensor,
        residue_single: torch.Tensor,
        chemical_compatibility: torch.Tensor,
        base_distance_logits: torch.Tensor,
        ligand_edge_index: torch.Tensor,
        ligand_edge_feature: torch.Tensor,
        residue_edge_index: torch.Tensor,
        residue_edge_feature: torch.Tensor,
        initial_pair_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        pair = (
            self.ligand_init(ligand_single)[:, None, :]
            + self.residue_init(residue_single)[None, :, :]
            + self.chem_init(chemical_compatibility.to(torch.float32))
        )
        if initial_pair_bias is not None:
            if initial_pair_bias.shape != pair.shape:
                raise ValueError(
                    "Global Pair Mixer initial_pair_bias shape mismatch: "
                    f"expected {tuple(pair.shape)}, got {tuple(initial_pair_bias.shape)}"
                )
            pair = pair + initial_pair_bias.to(device=pair.device, dtype=pair.dtype)
        initial_pair = pair
        for block in self.blocks:
            if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
                pair = activation_checkpoint(
                    block,
                    pair,
                    ligand_edge_index,
                    ligand_edge_feature,
                    residue_edge_index,
                    residue_edge_feature,
                    use_reentrant=False,
                )
            else:
                pair = block(
                    pair,
                    ligand_edge_index,
                    ligand_edge_feature,
                    residue_edge_index,
                    residue_edge_feature,
                )
        raw_delta = self.distance_residual(pair).to(base_distance_logits.dtype)
        scale = self.residual_scale.to(device=raw_delta.device, dtype=raw_delta.dtype)
        mixed = base_distance_logits + scale * raw_delta
        stats = {
            "pair_update_norm": (pair - initial_pair).to(torch.float32).norm(dim=-1).mean(),
            "raw_logit_delta_norm": raw_delta.to(torch.float32).norm(dim=-1).mean(),
            "mixed_logit_delta_norm": (mixed - base_distance_logits).to(torch.float32).norm(dim=-1).mean(),
            "residual_scale": self.residual_scale.to(torch.float32).mean(),
        }
        return mixed, pair, stats
