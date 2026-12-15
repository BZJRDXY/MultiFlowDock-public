from __future__ import annotations

"""Bounded heterogeneous Pairformer for a predicted broad pocket.

The module is deliberately downstream of the route-free full-protein
distogram.  It reasons densely over all ligand atoms and only the residues in a
label-free predicted broad pocket.  Ligand-ligand and residue-residue pair
states are built exclusively from seed/apo internal geometry invariants.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint


def _rbf_matrix(distance: torch.Tensor, *, n: int, dmax: float) -> torch.Tensor:
    centers = torch.linspace(
        0.0, float(dmax), int(n), device=distance.device, dtype=torch.float32
    )
    width = float(dmax) / max(int(n) - 1, 1)
    value = distance.to(torch.float32).unsqueeze(-1)
    return torch.exp(-0.5 * ((value - centers) / max(width, 1e-4)).square())


def ligand_seed_geometry_reliability(
    atom_n: int,
    bond_edge_index: Optional[torch.Tensor],
    rotatable_bonds: Optional[torch.Tensor],
    *,
    device: torch.device,
    torsion_path_decay: float,
) -> torch.Tensor:
    """Return an invariant reliability gate for seed-conformer distances.

    A noncovalent distance is trusted less when every graph path between the
    atoms crosses several rotatable bonds. Disconnected pairs receive zero.
    Covalent pairs are handled separately by the caller and remain trusted.
    """

    atom_n = int(atom_n)
    if atom_n <= 0:
        return torch.zeros((0, 0), device=device, dtype=torch.float32)
    path_cost = torch.full(
        (atom_n, atom_n), float("inf"), device=device, dtype=torch.float32
    )
    diagonal = torch.arange(atom_n, device=device)
    path_cost[diagonal, diagonal] = 0.0
    if torch.is_tensor(bond_edge_index) and bond_edge_index.numel() > 0:
        edge = bond_edge_index.to(device=device, dtype=torch.long).view(2, -1)
        src, dst = edge[0], edge[1]
        valid = (src >= 0) & (src < atom_n) & (dst >= 0) & (dst < atom_n)
        src, dst = src[valid], dst[valid]
        path_cost[src, dst] = 0.0
        path_cost[dst, src] = 0.0
    if torch.is_tensor(rotatable_bonds) and rotatable_bonds.numel() > 0:
        rot = rotatable_bonds.to(device=device, dtype=torch.long).view(-1, 2)
        src, dst = rot[:, 0], rot[:, 1]
        valid = (src >= 0) & (src < atom_n) & (dst >= 0) & (dst < atom_n)
        src, dst = src[valid], dst[valid]
        path_cost[src, dst] = 1.0
        path_cost[dst, src] = 1.0
    # Ligands are small; this min-plus closure avoids constructing any
    # protein-sized dense tensor and gives the minimum rotatable-bond count.
    for pivot in range(atom_n):
        through = path_cost[:, pivot : pivot + 1] + path_cost[pivot : pivot + 1, :]
        path_cost = torch.minimum(path_cost, through)
    finite = torch.isfinite(path_cost)
    reliability = torch.zeros_like(path_cost)
    reliability[finite] = torch.exp(
        -float(max(0.0, torsion_path_decay)) * path_cost[finite]
    )
    return reliability


class _PairTransition(nn.Module):
    def __init__(self, hidden: int, expansion: int = 4) -> None:
        super().__init__()
        self.pair_chunk_size = 0  # SC53 opt-in, no parameter/schema change.
        inner = int(hidden) * int(max(2, expansion))
        self.net = nn.Sequential(
            nn.LayerNorm(int(hidden)),
            nn.Linear(int(hidden), inner),
            nn.SiLU(),
            nn.Linear(inner, int(hidden)),
        )

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        if self.pair_chunk_size and pair.numel()//pair.shape[-1] > self.pair_chunk_size:
            flat = pair.reshape(-1, pair.shape[-1])
            return torch.cat([self.net(flat[start:start+self.pair_chunk_size])
                              for start in range(0,len(flat),self.pair_chunk_size)],0).reshape_as(pair)
        return self.net(pair)


class _HeteroTriangleMultiplication(nn.Module):
    """Update cross pairs through ligand and residue triangle paths."""

    def __init__(self, pair_hidden: int, triangle_hidden: int) -> None:
        super().__init__()
        c, h = int(pair_hidden), int(triangle_hidden)
        self.norm_lr = nn.LayerNorm(c)
        self.norm_ll = nn.LayerNorm(c)
        self.norm_rr = nn.LayerNorm(c)
        self.ll_out = nn.Linear(c, h)
        self.lr_lig_out = nn.Linear(c, h)
        self.ll_in = nn.Linear(c, h)
        self.lr_lig_in = nn.Linear(c, h)
        self.lr_res_out = nn.Linear(c, h)
        self.rr_out = nn.Linear(c, h)
        self.lr_res_in = nn.Linear(c, h)
        self.rr_in = nn.Linear(c, h)
        self.output = nn.Linear(h, c)
        self.gate = nn.Linear(c, c)

    def forward(
        self, z_lr: torch.Tensor, z_ll: torch.Tensor, z_rr: torch.Tensor
    ) -> torch.Tensor:
        a, r = int(z_lr.shape[0]), int(z_lr.shape[1])
        if a == 0 or r == 0:
            return torch.zeros_like(z_lr)
        lr = self.norm_lr(z_lr)
        ll = self.norm_ll(z_ll)
        rr = self.norm_rr(z_rr)
        # i-ligand -> k-ligand -> j-residue, outgoing and incoming.
        via_lig_out = torch.einsum(
            "ikh,krh->irh", self.ll_out(ll), self.lr_lig_out(lr)
        ) / math.sqrt(max(a, 1))
        via_lig_in = torch.einsum(
            "kih,krh->irh", self.ll_in(ll), self.lr_lig_in(lr)
        ) / math.sqrt(max(a, 1))
        # i-ligand -> k-residue -> j-residue, outgoing and incoming.
        via_res_out = torch.einsum(
            "ikh,kjh->ijh", self.lr_res_out(lr), self.rr_out(rr)
        ) / math.sqrt(max(r, 1))
        via_res_in = torch.einsum(
            "ikh,jkh->ijh", self.lr_res_in(lr), self.rr_in(rr)
        ) / math.sqrt(max(r, 1))
        update = self.output(via_lig_out + via_lig_in + via_res_out + via_res_in)
        return torch.sigmoid(self.gate(lr)) * update


class _CrossToIntraTriangle(nn.Module):
    """Close ligand-residue triangles back into both intra pair tables."""

    def __init__(self, pair_hidden: int, triangle_hidden: int) -> None:
        super().__init__()
        c, h = int(pair_hidden), int(triangle_hidden)
        self.norm = nn.LayerNorm(c)
        self.left_lig = nn.Linear(c, h)
        self.right_lig = nn.Linear(c, h)
        self.left_res = nn.Linear(c, h)
        self.right_res = nn.Linear(c, h)
        self.out_ll = nn.Linear(h, c)
        self.out_rr = nn.Linear(h, c)

    def forward(self, z_lr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, r = int(z_lr.shape[0]), int(z_lr.shape[1])
        if a == 0 or r == 0:
            return (
                z_lr.new_zeros((a, a, int(z_lr.shape[-1]))),
                z_lr.new_zeros((r, r, int(z_lr.shape[-1]))),
            )
        z = self.norm(z_lr)
        ll = torch.einsum(
            "irh,krh->ikh", self.left_lig(z), self.right_lig(z)
        ) / math.sqrt(max(r, 1))
        rr = torch.einsum(
            "irh,ish->rsh", self.left_res(z), self.right_res(z)
        ) / math.sqrt(max(a, 1))
        return self.out_ll(ll), self.out_rr(rr)


class _HeteroTriangleAttention(nn.Module):
    """Triangle attention around ligand starts and residue ends."""

    def __init__(
        self, pair_hidden: int, heads: int, *, chunk_size: int
    ) -> None:
        super().__init__()
        c, n_head = int(pair_hidden), int(heads)
        if c % n_head != 0:
            raise ValueError("pair_hidden must be divisible by pairformer heads")
        self.heads = n_head
        self.head_dim = c // n_head
        self.chunk_size = int(max(1, chunk_size))
        self.bias_pair_chunk_size = 0  # SC53 opt-in; identical per-pair LN/linear.
        self.residue_query_chunk_size = 0
        self.norm_lr = nn.LayerNorm(c)
        self.norm_ll = nn.LayerNorm(c)
        self.norm_rr = nn.LayerNorm(c)
        self.q_lig = nn.Linear(c, c)
        self.k_lig = nn.Linear(c, c)
        self.v_lig = nn.Linear(c, c)
        self.q_res = nn.Linear(c, c)
        self.k_res = nn.Linear(c, c)
        self.v_res = nn.Linear(c, c)
        self.ll_bias = nn.Linear(c, n_head, bias=False)
        self.rr_bias = nn.Linear(c, n_head, bias=False)
        self.out_lig = nn.Linear(c, c)
        self.out_res = nn.Linear(c, c)

    def _reshape(self, value: torch.Tensor) -> torch.Tensor:
        return value.view(*value.shape[:-1], self.heads, self.head_dim)

    def _residue_bias(self, pair):
        flat=pair.reshape(-1,pair.shape[-1])
        chunk=self.bias_pair_chunk_size
        if not chunk or len(flat)<=chunk:
            return self.rr_bias(self.norm_rr(pair)).permute(2,0,1)
        projected=torch.cat([self.rr_bias(self.norm_rr(flat[start:start+chunk]))
            for start in range(0,len(flat),chunk)],0)
        return projected.reshape(*pair.shape[:-1],self.heads).permute(2,0,1)

    def forward(
        self, z_lr: torch.Tensor, z_ll: torch.Tensor, z_rr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a, r, c = int(z_lr.shape[0]), int(z_lr.shape[1]), int(z_lr.shape[2])
        if a == 0 or r == 0:
            return torch.zeros_like(z_lr), torch.zeros_like(z_lr)
        z = self.norm_lr(z_lr)
        scale = self.head_dim ** -0.5

        q_l = self._reshape(self.q_lig(z))
        k_l = self._reshape(self.k_lig(z))
        v_l = self._reshape(self.v_lig(z))
        bias_ll = self.ll_bias(self.norm_ll(z_ll)).permute(2, 0, 1)
        ligand_chunks: list[torch.Tensor] = []
        # Each residue owns an A x A attention matrix. Chunking bounds peak
        # activation memory without changing the exact attention result.
        for r0 in range(0, r, self.chunk_size):
            r1 = min(r, r0 + self.chunk_size)
            score = torch.einsum(
                "irhd,krhd->rhik", q_l[:, r0:r1], k_l[:, r0:r1]
            ) * scale
            score = score + bias_ll.unsqueeze(0)
            attn = torch.softmax(score.to(torch.float32), dim=-1).to(score.dtype)
            out = torch.einsum("rhik,krhd->irhd", attn, v_l[:, r0:r1])
            ligand_chunks.append(out.reshape(a, r1 - r0, c))
        ligand_update = self.out_lig(torch.cat(ligand_chunks, dim=1))

        q_r = self._reshape(self.q_res(z))
        k_r = self._reshape(self.k_res(z))
        v_r = self._reshape(self.v_res(z))
        bias_rr = self._residue_bias(z_rr)
        residue_chunks: list[torch.Tensor] = []
        # Each ligand atom owns an R_p x R_p attention matrix.
        for a0 in range(0, a, self.chunk_size):
            a1 = min(a, a0 + self.chunk_size)
            if self.residue_query_chunk_size:
                query_chunks=[]
                for r0 in range(0,r,self.residue_query_chunk_size):
                    r1=min(r,r0+self.residue_query_chunk_size)
                    score=torch.einsum('irhd,ikhd->ihrk',q_r[a0:a1,r0:r1],k_r[a0:a1])*scale
                    score=score+bias_rr[:,r0:r1,:].unsqueeze(0)
                    attn=torch.softmax(score.float(),dim=-1).to(score.dtype)
                    out=torch.einsum('ihrk,ikhd->irhd',attn,v_r[a0:a1])
                    query_chunks.append(out.reshape(a1-a0,r1-r0,c))
                residue_chunks.append(torch.cat(query_chunks,dim=1))
                continue
            score = torch.einsum(
                "irhd,ikhd->ihrk", q_r[a0:a1], k_r[a0:a1]
            ) * scale
            score = score + bias_rr.unsqueeze(0)
            attn = torch.softmax(score.to(torch.float32), dim=-1).to(score.dtype)
            out = torch.einsum("ihrk,ikhd->irhd", attn, v_r[a0:a1])
            residue_chunks.append(out.reshape(a1 - a0, r, c))
        residue_update = self.out_res(torch.cat(residue_chunks, dim=0))
        return ligand_update, residue_update


class _PairBiasedSingleUpdate(nn.Module):
    def __init__(self, single_hidden: int, pair_hidden: int, heads: int) -> None:
        super().__init__()
        s, n_head = int(single_hidden), int(heads)
        if s % n_head != 0:
            raise ValueError("single_hidden must be divisible by pairformer heads")
        self.heads = n_head
        self.head_dim = s // n_head
        self.norm_lig = nn.LayerNorm(s)
        self.norm_res = nn.LayerNorm(s)
        self.norm_pair = nn.LayerNorm(int(pair_hidden))
        self.q_lig = nn.Linear(s, s)
        self.k_res = nn.Linear(s, s)
        self.v_res = nn.Linear(s, s)
        self.q_res = nn.Linear(s, s)
        self.k_lig = nn.Linear(s, s)
        self.v_lig = nn.Linear(s, s)
        self.pair_bias_lr = nn.Linear(int(pair_hidden), n_head, bias=False)
        self.pair_bias_rl = nn.Linear(int(pair_hidden), n_head, bias=False)
        self.out_lig = nn.Linear(s, s)
        self.out_res = nn.Linear(s, s)

    def _reshape(self, value: torch.Tensor) -> torch.Tensor:
        return value.view(value.shape[0], self.heads, self.head_dim)

    def forward(
        self, ligand: torch.Tensor, residue: torch.Tensor, z_lr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ligand.numel() == 0 or residue.numel() == 0:
            return torch.zeros_like(ligand), torch.zeros_like(residue)
        lig, res, pair = self.norm_lig(ligand), self.norm_res(residue), self.norm_pair(z_lr)
        q_l, k_r, v_r = self._reshape(self.q_lig(lig)), self._reshape(self.k_res(res)), self._reshape(self.v_res(res))
        score_l = torch.einsum("ahd,rhd->har", q_l, k_r) * (self.head_dim ** -0.5)
        score_l = score_l + self.pair_bias_lr(pair).permute(2, 0, 1)
        attn_l = torch.softmax(score_l.to(torch.float32), dim=-1).to(score_l.dtype)
        out_l = torch.einsum("har,rhd->ahd", attn_l, v_r).reshape_as(ligand)

        q_r, k_l, v_l = self._reshape(self.q_res(res)), self._reshape(self.k_lig(lig)), self._reshape(self.v_lig(lig))
        score_r = torch.einsum("rhd,ahd->hra", q_r, k_l) * (self.head_dim ** -0.5)
        score_r = score_r + self.pair_bias_rl(pair).permute(2, 1, 0)
        attn_r = torch.softmax(score_r.to(torch.float32), dim=-1).to(score_r.dtype)
        out_r = torch.einsum("hra,ahd->rhd", attn_r, v_l).reshape_as(residue)
        return self.out_lig(out_l), self.out_res(out_r)


class HeteroPairformerBlock(nn.Module):
    """Complete bounded cross-Pairformer block for ligand x broad residues."""

    def __init__(
        self,
        *,
        single_hidden: int,
        pair_hidden: int,
        triangle_hidden: int,
        heads: int,
        attention_chunk_size: int,
    ) -> None:
        super().__init__()
        self.triangle_mul = _HeteroTriangleMultiplication(pair_hidden, triangle_hidden)
        self.cross_to_intra = _CrossToIntraTriangle(pair_hidden, triangle_hidden)
        self.triangle_attn = _HeteroTriangleAttention(
            pair_hidden, heads, chunk_size=attention_chunk_size
        )
        self.transition_lr = _PairTransition(pair_hidden)
        self.transition_ll = _PairTransition(pair_hidden)
        self.transition_rr = _PairTransition(pair_hidden)
        self.single_update = _PairBiasedSingleUpdate(single_hidden, pair_hidden, heads)
        self.triangle_scale = nn.Parameter(torch.full((1,), 0.10))
        self.attention_scale = nn.Parameter(torch.full((1,), 0.10))
        self.transition_scale = nn.Parameter(torch.full((1,), 0.10))
        self.single_scale = nn.Parameter(torch.full((1,), 0.10))

    def forward(
        self,
        ligand: torch.Tensor,
        residue: torch.Tensor,
        z_lr: torch.Tensor,
        z_ll: torch.Tensor,
        z_rr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        triangle_scale_lr = self.triangle_scale.to(device=z_lr.device, dtype=z_lr.dtype)
        z_lr = z_lr + triangle_scale_lr * self.triangle_mul(z_lr, z_ll, z_rr)
        delta_ll, delta_rr = self.cross_to_intra(z_lr)
        z_ll = z_ll + self.triangle_scale.to(device=z_ll.device, dtype=z_ll.dtype) * delta_ll
        z_rr = z_rr + self.triangle_scale.to(device=z_rr.device, dtype=z_rr.dtype) * delta_rr
        attn_lig, attn_res = self.triangle_attn(z_lr, z_ll, z_rr)
        z_lr = z_lr + self.attention_scale.to(device=z_lr.device, dtype=z_lr.dtype) * (attn_lig + attn_res)
        z_lr = z_lr + self.transition_scale.to(device=z_lr.device, dtype=z_lr.dtype) * self.transition_lr(z_lr)
        z_ll = z_ll + self.transition_scale.to(device=z_ll.device, dtype=z_ll.dtype) * self.transition_ll(z_ll)
        z_rr = z_rr + self.transition_scale.to(device=z_rr.device, dtype=z_rr.dtype) * self.transition_rr(z_rr)
        delta_lig, delta_res = self.single_update(ligand, residue, z_lr)
        ligand = ligand + self.single_scale.to(device=ligand.device, dtype=ligand.dtype) * delta_lig
        residue = residue + self.single_scale.to(device=residue.device, dtype=residue.dtype) * delta_res
        return ligand, residue, z_lr, z_ll, z_rr


class LocalHeteroPairformer(nn.Module):
    """Dense Pairformer over all ligand atoms x predicted broad residues."""

    def __init__(
        self,
        *,
        single_hidden: int,
        pair_hidden: int,
        distance_bins: int,
        chem_dim: int,
        layers: int = 6,
        heads: int = 4,
        triangle_hidden: int = 32,
        rbf_n: int = 16,
        attention_chunk_size: int = 16,
        ligand_geometry_dropout: float = 0.20,
        ligand_spatial_radius: float = 8.0,
        ligand_torsion_path_decay: float = 0.70,
        activation_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.single_hidden = int(single_hidden)
        self.pair_hidden = int(pair_hidden)
        self.distance_bins = int(distance_bins)
        self.rbf_n = int(rbf_n)
        self.ligand_geometry_dropout = float(min(0.95, max(0.0, ligand_geometry_dropout)))
        self.ligand_spatial_radius = float(max(1.0, ligand_spatial_radius))
        self.ligand_torsion_path_decay = float(max(0.0, ligand_torsion_path_decay))
        self.activation_checkpointing = bool(activation_checkpointing)
        self.cross_init = nn.Sequential(
            nn.Linear(int(distance_bins) + int(chem_dim), pair_hidden),
            nn.SiLU(),
            nn.Linear(pair_hidden, pair_hidden),
        )
        self.lig_single_to_pair = nn.Linear(single_hidden, pair_hidden)
        self.res_single_to_pair = nn.Linear(single_hidden, pair_hidden)
        self.lig_intra_init = nn.Sequential(
            nn.Linear(rbf_n + 2 + 7, pair_hidden), nn.SiLU(), nn.Linear(pair_hidden, pair_hidden)
        )
        self.res_intra_init = nn.Sequential(
            nn.Linear(rbf_n + 1, pair_hidden), nn.SiLU(), nn.Linear(pair_hidden, pair_hidden)
        )
        self.blocks = nn.ModuleList(
            [
                HeteroPairformerBlock(
                    single_hidden=single_hidden,
                    pair_hidden=pair_hidden,
                    triangle_hidden=triangle_hidden,
                    heads=heads,
                    attention_chunk_size=attention_chunk_size,
                )
                for _ in range(int(max(1, layers)))
            ]
        )
        self.distance_residual = nn.Sequential(
            nn.LayerNorm(pair_hidden),
            nn.Linear(pair_hidden, pair_hidden * 2),
            nn.SiLU(),
            nn.Linear(pair_hidden * 2, distance_bins),
        )
        nn.init.normal_(self.distance_residual[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.distance_residual[-1].bias)

    @staticmethod
    def _dense_bond_features(
        atom_n: int,
        edge_index: Optional[torch.Tensor],
        edge_attr: Optional[torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = torch.zeros((atom_n, atom_n), device=device, dtype=dtype)
        attr = torch.zeros((atom_n, atom_n, 7), device=device, dtype=dtype)
        if not torch.is_tensor(edge_index) or edge_index.numel() == 0:
            return mask, attr
        src, dst = edge_index[0].long(), edge_index[1].long()
        valid = (src >= 0) & (src < atom_n) & (dst >= 0) & (dst < atom_n)
        src, dst = src[valid], dst[valid]
        mask[src, dst] = 1.0
        if torch.is_tensor(edge_attr) and edge_attr.ndim == 2 and int(edge_attr.shape[0]) == int(valid.numel()):
            value = edge_attr.to(device=device, dtype=dtype)[valid]
            if int(value.shape[1]) < 7:
                value = torch.nn.functional.pad(value, (0, 7 - int(value.shape[1])))
            attr[src, dst] = value[:, :7]
        return mask, attr

    @staticmethod
    def _dense_edge_mask(
        token_n: int, edge_index: Optional[torch.Tensor], *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        mask = torch.zeros((token_n, token_n), device=device, dtype=dtype)
        if torch.is_tensor(edge_index) and edge_index.numel() > 0:
            src, dst = edge_index[0].long(), edge_index[1].long()
            valid = (src >= 0) & (src < token_n) & (dst >= 0) & (dst < token_n)
            mask[src[valid], dst[valid]] = 1.0
        return mask

    def forward(
        self,
        *,
        ligand_single: torch.Tensor,
        residue_single: torch.Tensor,
        base_distance_logits: torch.Tensor,
        chemical_compatibility: torch.Tensor,
        ligand_seed_pos: torch.Tensor,
        residue_apo_pos: torch.Tensor,
        ligand_bond_edge_index: Optional[torch.Tensor] = None,
        ligand_bond_edge_attr: Optional[torch.Tensor] = None,
        ligand_rotatable_bonds: Optional[torch.Tensor] = None,
        residue_edge_index: Optional[torch.Tensor] = None,
        instance_pair_bias: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a, r = int(ligand_single.shape[0]), int(residue_single.shape[0])
        if a == 0 or r == 0:
            empty = base_distance_logits.new_zeros((a, r, self.pair_hidden))
            return ligand_single, residue_single, empty, base_distance_logits

        log_prob = torch.log_softmax(base_distance_logits.to(torch.float32), dim=-1)
        z_lr = self.cross_init(
            torch.cat([log_prob, chemical_compatibility.to(torch.float32)], dim=-1)
        )
        z_lr = z_lr + self.lig_single_to_pair(ligand_single)[:, None, :]
        z_lr = z_lr + self.res_single_to_pair(residue_single)[None, :, :]
        if instance_pair_bias is not None:
            if instance_pair_bias.shape != (r, self.pair_hidden):
                raise ValueError('INSTANCE_PAIR_BIAS_RESIDUE_SHAPE')
            z_lr = z_lr + instance_pair_bias.to(z_lr)[None, :, :]

        lig_dist = torch.cdist(ligand_seed_pos.to(torch.float32), ligand_seed_pos.to(torch.float32))
        covalent, bond_attr = self._dense_bond_features(
            a,
            ligand_bond_edge_index,
            ligand_bond_edge_attr,
            device=lig_dist.device,
            dtype=lig_dist.dtype,
        )
        eye_lig = torch.eye(a, device=lig_dist.device, dtype=lig_dist.dtype)
        path_reliability = ligand_seed_geometry_reliability(
            a,
            ligand_bond_edge_index,
            ligand_rotatable_bonds,
            device=lig_dist.device,
            torsion_path_decay=self.ligand_torsion_path_decay,
        ).to(lig_dist.dtype)
        spatial_mask = (lig_dist <= self.ligand_spatial_radius) & (eye_lig == 0) & (covalent == 0)
        spatial_reliability = path_reliability * spatial_mask.to(lig_dist.dtype)
        if self.training and self.ligand_geometry_dropout > 0.0:
            geometry_keep = (torch.rand_like(spatial_reliability) >= self.ligand_geometry_dropout).to(
                spatial_reliability.dtype
            )
            spatial_reliability = spatial_reliability * geometry_keep
        trusted_geometry = torch.maximum(torch.maximum(covalent, eye_lig), spatial_reliability)
        lig_rbf = _rbf_matrix(lig_dist, n=self.rbf_n, dmax=16.0) * trusted_geometry.unsqueeze(-1)
        z_ll = self.lig_intra_init(
            torch.cat([lig_rbf, covalent.unsqueeze(-1), spatial_reliability.unsqueeze(-1), bond_attr], dim=-1)
        )

        res_dist = torch.cdist(residue_apo_pos.to(torch.float32), residue_apo_pos.to(torch.float32))
        res_edge_mask = self._dense_edge_mask(
            r, residue_edge_index, device=res_dist.device, dtype=res_dist.dtype
        )
        z_rr = self.res_intra_init(
            torch.cat([_rbf_matrix(res_dist, n=self.rbf_n, dmax=48.0), res_edge_mask.unsqueeze(-1)], dim=-1)
        )

        ligand, residue = ligand_single, residue_single
        for block in self.blocks:
            if self.training and self.activation_checkpointing:
                ligand, residue, z_lr, z_ll, z_rr = activation_checkpoint(
                    block,
                    ligand,
                    residue,
                    z_lr,
                    z_ll,
                    z_rr,
                    use_reentrant=False,
                )
            else:
                ligand, residue, z_lr, z_ll, z_rr = block(ligand, residue, z_lr, z_ll, z_rr)

        # The intra-pair transitions of an intermediate block naturally feed
        # the next block.  Without a final closure, however, transition_ll and
        # transition_rr in the last block would update states that are never
        # consumed by either the public output or the distance head. Reuse the
        # last block's triangle module and residual scale once so those final
        # ligand/ligand and residue/residue updates inform z_lr. This adds no
        # parameters and leaves V3 block names/shapes migration-compatible.
        last_block = self.blocks[-1]
        if self.training and self.activation_checkpointing:
            final_intra_feedback = activation_checkpoint(
                last_block.triangle_mul,
                z_lr,
                z_ll,
                z_rr,
                use_reentrant=False,
            )
        else:
            final_intra_feedback = last_block.triangle_mul(z_lr, z_ll, z_rr)
        z_lr = z_lr + last_block.triangle_scale.to(
            device=z_lr.device, dtype=z_lr.dtype
        ) * final_intra_feedback.to(dtype=z_lr.dtype)

        refined_logits = base_distance_logits + self.distance_residual(z_lr).to(base_distance_logits.dtype)
        return ligand, residue, z_lr, refined_logits
