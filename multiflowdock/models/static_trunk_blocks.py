from __future__ import annotations

"""Memory-bounded invariant building blocks for the Static Constraint Trunk."""

from typing import Optional
import math

import torch
import torch.nn as nn


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if src.numel() == 0:
        return src.new_zeros((dim_size,) + tuple(src.shape[1:]))
    out = src.new_zeros((dim_size,) + tuple(src.shape[1:]))
    out.index_add_(0, index.to(device=src.device, dtype=torch.long), src)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if src.numel() == 0:
        return src.new_zeros((dim_size,) + tuple(src.shape[1:]))
    out = scatter_sum(src, index, dim_size)
    count = src.new_zeros((dim_size,))
    count.index_add_(0, index.to(device=src.device, dtype=torch.long), torch.ones((src.shape[0],), device=src.device, dtype=src.dtype))
    view = (dim_size,) + (1,) * (src.ndim - 1)
    return out / count.clamp_min(1.0).view(view)


def grouped_softmax(score: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Stable FP32 softmax over sparse edges sharing the same token index."""
    if score.numel() == 0:
        return score.to(torch.float32)
    index = index.to(device=score.device, dtype=torch.long)
    # torch.exp is promoted to FP32 under AMP, while new_* would otherwise
    # preserve BF16. Keeping the complete reduction in FP32 prevents both an
    # index_add dtype mismatch and low-precision attention normalization.
    score_fp32 = score.to(torch.float32)
    max_per_group = torch.full(
        (dim_size,), -torch.inf, device=score.device, dtype=torch.float32
    )
    max_per_group.scatter_reduce_(
        0, index, score_fp32, reduce="amax", include_self=True
    )
    exp_score = torch.exp(score_fp32 - max_per_group[index])
    denom = torch.zeros((dim_size,), device=score.device, dtype=torch.float32)
    denom.index_add_(0, index, exp_score)
    return exp_score / denom[index].clamp_min(torch.finfo(torch.float32).tiny)


def grouped_attention_pool(value: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Learned-value sparse attention without adding a parallel parameter path."""
    if value.numel() == 0:
        return value.new_zeros((dim_size, value.shape[-1]))
    score = value.mean(dim=-1) / math.sqrt(max(int(value.shape[-1]), 1))
    weight = grouped_softmax(score, index, dim_size)
    pooled = scatter_sum(weight.unsqueeze(-1) * value.to(torch.float32), index, dim_size)
    return pooled.to(dtype=value.dtype)


class ZeroLastMLP(nn.Module):
    """An MLP whose output is exactly zero at initialization.

    A zero last projection keeps an old generator bitwise unchanged at the
    migration boundary while still giving the final projection immediate
    gradients.  It is intentionally not paired with a zero learned gate.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, *, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = int(in_dim)
        for _ in range(max(1, int(depth) - 1)):
            layers.extend([nn.Linear(d, int(hidden_dim)), nn.SiLU()])
            d = int(hidden_dim)
        self.body = nn.Sequential(*layers)
        self.last = nn.Linear(d, int(out_dim))
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(self.body(x))


class InvariantTokenPairBlock(nn.Module):
    """Sparse invariant single/pair update for protein or ligand intra graphs."""

    def __init__(self, hidden: int, pair_hidden: int, *, token_ff: int = 768, pair_ff: int = 512) -> None:
        super().__init__()
        self.token_norm = nn.LayerNorm(hidden)
        self.pair_norm = nn.LayerNorm(pair_hidden)
        self.token_ff = nn.Sequential(
            nn.Linear(hidden, token_ff), nn.SiLU(), nn.Linear(token_ff, hidden),
        )
        self.edge_to_token = nn.Sequential(
            nn.Linear(pair_hidden, pair_ff), nn.SiLU(), nn.Linear(pair_ff, hidden),
        )
        self.pair_ff = nn.Sequential(
            nn.Linear(pair_hidden + 2 * hidden, pair_ff), nn.SiLU(), nn.Linear(pair_ff, pair_hidden),
        )
        self.token_scale = nn.Parameter(torch.full((1,), 0.1))
        self.pair_scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, token: torch.Tensor, edge_index: torch.Tensor, pair: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if token.numel() == 0:
            return token, pair
        h = self.token_norm(token)
        token = token + self.token_scale * self.token_ff(h)
        if pair.numel() == 0 or edge_index.numel() == 0:
            return token, pair
        src = edge_index[0].to(device=token.device, dtype=torch.long)
        dst = edge_index[1].to(device=token.device, dtype=torch.long)
        p = self.pair_norm(pair)
        p_delta = self.pair_ff(torch.cat([p, token[src], token[dst]], dim=-1))
        pair = pair + self.pair_scale * p_delta
        msg = self.edge_to_token(pair)
        token = token + self.token_scale * scatter_mean(msg, dst, int(token.shape[0]))
        return token, pair


class SparseCrossConstraintBlock(nn.Module):
    """PairFormer-lite block over an explicitly bounded ligand-residue edge set."""

    def __init__(self, hidden: int, pair_hidden: int, *, token_ff: int = 768, pair_ff: int = 768) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.pair_hidden = int(pair_hidden)
        self.pair_norm = nn.LayerNorm(pair_hidden)
        self.lig_norm = nn.LayerNorm(hidden)
        self.res_norm = nn.LayerNorm(hidden)
        self.row_msg = nn.Sequential(
            nn.Linear(pair_hidden, token_ff), nn.SiLU(), nn.Linear(token_ff, hidden),
        )
        self.col_msg = nn.Sequential(
            nn.Linear(pair_hidden, token_ff), nn.SiLU(), nn.Linear(token_ff, hidden),
        )
        self.lig_update = nn.Sequential(
            nn.Linear(2 * hidden, token_ff), nn.SiLU(), nn.Linear(token_ff, hidden),
        )
        self.res_update = nn.Sequential(
            nn.Linear(2 * hidden, token_ff), nn.SiLU(), nn.Linear(token_ff, hidden),
        )
        self.pair_update = nn.Sequential(
            nn.Linear(pair_hidden + 2 * hidden, pair_ff), nn.SiLU(), nn.Linear(pair_ff, pair_hidden),
        )
        intra_ff = max(pair_hidden, min(pair_ff // 4, 256))
        self.intra_update = nn.Sequential(
            nn.Linear(pair_hidden * 5, intra_ff), nn.SiLU(), nn.Linear(intra_ff, pair_hidden),
        )
        self.pair_scale = nn.Parameter(torch.full((1,), 0.1))
        self.single_scale = nn.Parameter(torch.full((1,), 0.1))

    def _intra_pair_context(
        self,
        edge_index: Optional[torch.Tensor],
        pair: Optional[torch.Tensor],
        dim_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            edge_index is None
            or pair is None
            or edge_index.numel() == 0
            or pair.numel() == 0
            or int(pair.shape[0]) != int(edge_index.shape[1])
        ):
            return torch.zeros((dim_size, self.pair_hidden), device=device, dtype=dtype)
        src = edge_index[0].to(device=device, dtype=torch.long).clamp(0, max(dim_size - 1, 0))
        dst = edge_index[1].to(device=device, dtype=torch.long).clamp(0, max(dim_size - 1, 0))
        p = self.pair_norm(pair.to(device=device, dtype=dtype))
        return 0.5 * (scatter_mean(p, src, dim_size) + scatter_mean(p, dst, dim_size))

    def forward(
        self,
        lig: torch.Tensor,
        res: torch.Tensor,
        z_lr: torch.Tensor,
        lig_index: torch.Tensor,
        res_index: torch.Tensor,
        lig_edge_index: Optional[torch.Tensor] = None,
        lig_pair: Optional[torch.Tensor] = None,
        res_edge_index: Optional[torch.Tensor] = None,
        res_pair: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_lr.numel() == 0:
            return lig, res, z_lr
        li = lig_index.to(device=lig.device, dtype=torch.long)
        ri = res_index.to(device=res.device, dtype=torch.long)
        z = self.pair_norm(z_lr)
        # Row/column grouped attention mirrors the useful PairFormer
        # information flow while staying sparse and checkpoint-compatible.
        lig_msg = grouped_attention_pool(self.row_msg(z), li, int(lig.shape[0]))
        res_msg = grouped_attention_pool(self.col_msg(z), ri, int(res.shape[0]))
        lig = lig + self.single_scale * self.lig_update(torch.cat([self.lig_norm(lig), lig_msg], dim=-1))
        res = res + self.single_scale * self.res_update(torch.cat([self.res_norm(res), res_msg], dim=-1))
        z_lr = z_lr + self.pair_scale * self.pair_update(torch.cat([z, lig[li], res[ri]], dim=-1))
        lig_intra = self._intra_pair_context(lig_edge_index, lig_pair, int(lig.shape[0]), lig.device, z.dtype)
        res_intra = self._intra_pair_context(res_edge_index, res_pair, int(res.shape[0]), res.device, z.dtype)
        same_lig_context = grouped_attention_pool(z, li, int(lig.shape[0]))[li]
        same_res_context = grouped_attention_pool(z, ri, int(res.shape[0]))[ri]
        z_lr = z_lr + self.pair_scale * self.intra_update(
            torch.cat([self.pair_norm(z_lr), same_lig_context, same_res_context, lig_intra[li], res_intra[ri]], dim=-1)
        )
        return lig, res, z_lr
