from __future__ import annotations

"""Terminal / near-bound NCI interaction scorer for CoFlowDock.

This module is deliberately separate from the state-aware generator.  It reads
frozen apo/seed Static Trunk priors plus terminal candidate geometry and
predicts sparse ligand-atom/residue non-covalent interaction labels.  PLIP /
interaction sidecar labels are matched only in the loss; they are never used to
construct forward edges.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .static_trunk_blocks import scatter_mean, scatter_sum
from .static_trunk_types import StaticApoLigandPriorOutput, static_nci_probability


_LIG_CHEM_DIM = 5
_STATIC_EDGE_EXTRA_DIM = 4
_BASE_GEOM_EXTRA_DIM = 9
_ATOM_SITE_STATS_DIM = 12
_EDGE_ROLE_CORE = 0
_EDGE_ROLE_SHELL = 1
_EDGE_ROLE_STATIC = 2
_EDGE_ROLE_HARDNEG = 3
_EDGE_ROLE_FAR = 4


def _rbf(distance: torch.Tensor, *, n: int = 32, dmax: float = 20.0) -> torch.Tensor:
    d = distance.to(torch.float32).view(-1, 1)
    centers = torch.linspace(0.0, float(dmax), int(n), device=d.device, dtype=d.dtype).view(1, -1)
    width = float(dmax) / max(int(n) - 1, 1)
    return torch.exp(-0.5 * ((d - centers) / max(width, 1e-4)) ** 2)


def _finite(t: torch.Tensor, *, clip: float = 1.0e4) -> torch.Tensor:
    return torch.nan_to_num(t, nan=0.0, posinf=float(clip), neginf=-float(clip))


def _training_checked_logits(name: str, raw: torch.Tensor, *, clip: float) -> torch.Tensor:
    """Clamp train-time logits without silently converting NaN/Inf to zero."""
    if raw.numel() == 0:
        return raw.clamp(-float(clip), float(clip))
    finite = torch.isfinite(raw)
    if not bool(finite.all()):
        bad = int((~finite).sum().detach().cpu().item())
        nan = int(torch.isnan(raw).sum().detach().cpu().item())
        posinf = int(torch.isposinf(raw).sum().detach().cpu().item())
        neginf = int(torch.isneginf(raw).sum().detach().cpu().item())
        finite_absmax = (
            float(raw[finite].detach().to(torch.float32).abs().max().cpu().item())
            if bool(finite.any())
            else float("nan")
        )
        raise RuntimeError(
            f"[{name}] nonfinite={bad} nan={nan} posinf={posinf} "
            f"neginf={neginf} finite_absmax={finite_absmax}"
        )
    return raw.clamp(-float(clip), float(clip))


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, *, depth: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = int(in_dim)
        for _ in range(max(1, int(depth) - 1)):
            layers.extend([nn.Linear(d, int(hidden_dim)), nn.SiLU()])
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            d = int(hidden_dim)
        layers.append(nn.Linear(d, int(out_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _channel_linear(v: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    # v: [E, C, 3]. Apply the same learned channel mixing to every xyz
    # component, preserving equivariance under global rotations.
    if v.numel() == 0:
        return v
    return F.linear(v.transpose(1, 2), layer.weight, layer.bias).transpose(1, 2)


@dataclass
class TerminalEquivariantNCIConfig:
    static_hidden: int = 256
    static_pair_hidden: int = 160
    single_dim: int = 320
    pair_dim: int = 384
    ffn_dim: int = 768
    n_layers: int = 5
    dropout: float = 0.05
    geom_rbf_n: int = 32
    geom_dmax: float = 20.0
    max_pair_edges: int = 4096
    pair_radius: float = 10.0
    contact_radius: float = 4.5
    atom_site_radius: float = 8.0
    atom_shell_radius: float = 12.0
    chem_source_enable: bool = True
    donor_acceptor_radius: float = 8.0
    charge_source_radius: float = 10.0
    aromatic_source_radius: float = 10.0
    special_source_radius: float = 12.0
    max_donor_acceptor_edges: int = 1024
    max_charge_edges: int = 512
    max_aromatic_edges: int = 512
    max_special_edges: int = 256
    static_top_edges: int = 1024
    far_context_edges: int = 192
    pocket_top_res: int = 128
    role_quota_enable: bool = True
    role_quota_core_frac: float = 0.45
    role_quota_shell_frac: float = 0.30
    role_quota_static_frac: float = 0.10
    role_quota_hardneg_frac: float = 0.10
    role_quota_far_frac: float = 0.05
    atom_site_topk: int = 12
    atom_site_rbf_n: int = 24
    atom_site_hidden: int = 160
    atom_site_scalar_dim: int = 192
    atom_site_vector_channels: int = 48
    atom_site_prot_feat_dim: int = 32
    edge_role_count: int = 5
    nci_type_count: int = 14
    geom_aux_dim: int = 4
    use_ligand_chem: bool = True
    use_protein_atom_site: bool = True
    use_protein_atom_feat: bool = True

    # Candidate selection mode.  The legacy ``sparse`` path keeps the role-quota
    # edge builder.  ``full_lig_res`` enumerates every ligand atom × protein
    # residue edge in each complex and uses roles only for loss sampling /
    # diagnostics, never for candidate cropping.
    candidate_mode: str = "sparse"  # "sparse" | "full_lig_res" | "full_ligres_compact"
    max_full_lig_res_edges: int = 0  # 0 = no crop; nonzero is an emergency guard only.
    full_train_compact_enable: bool = True
    max_full_train_edges: int = 8192
    max_full_infer_edges: int = 8192
    preserve_all_positive_train: bool = True
    selector_w_geometry: float = 0.50
    selector_w_static: float = 0.35
    selector_w_role: float = 0.15
    selector_core_topk: int = 1024
    selector_near_topk: int = 2048
    selector_pocket_topk: int = 2048
    selector_static_topk: int = 2048
    selector_hardneg_topk: int = 1024
    selector_far_topk: int = 256
    full_core_radius: float = 4.5
    full_near_radius: float = 8.0
    full_pocket_radius: float = 20.0
    full_static_prior_min_score: float = 0.70
    use_static_matched_flag: bool = True

    # Dense full-ligand-residue PU/OHEM loss controls.  These are consumed by
    # the training script / loss wrapper and kept here so they are recorded in
    # scorer configs/checkpoints.
    dense_loss_enable: bool = True
    exist_core_neg_per_pos: int = 4
    exist_near_neg_per_pos: int = 8
    exist_pocket_neg_per_pos: int = 8
    exist_static_neg_per_pos: int = 4
    exist_ohem_neg_per_pos: int = 16
    exist_far_neg_per_pos: int = 2
    max_exist_neg_edges: int = 2048
    type_hard_neg_per_pos: int = 16
    max_type_neg_edges: int = 1024
    type_neg_weight_dense: float = 0.03
    exist_gamma_pos: float = 1.0
    exist_gamma_neg: float = 4.0
    type_gamma_pos: float = 0.0
    type_gamma_neg: float = 4.0
    type_asl_clip: float = 0.05
    class_balance_enable: bool = False
    class_weight_clip: float = 5.0
    ohem_warmup_steps: int = 1000
    ohem_model_weight_warmup: float = 0.25
    ohem_static_weight_warmup: float = 0.50
    ohem_geom_weight_warmup: float = 0.25
    ohem_model_weight: float = 0.70
    ohem_static_weight: float = 0.20
    ohem_geom_weight: float = 0.10
    dense_rank_hard_neg_per_pos: int = 16
    dense_rank_margin: float = 0.15
    dense_exist_neg_loss_weight: float = 0.25
    dense_type_neg_loss_weight: float = 0.10
    dense_rank_score_mode: str = "logit_sum"  # "logit_sum" | "prob_product"
    dense_rank_allpos_enable: bool = True
    pos_score_pull_enable: bool = True


class EquivariantAtomSiteEncoder(nn.Module):
    """Local ligand-atom/protein-atom encoder with vector-lite equivariance."""

    def __init__(self, cfg: TerminalEquivariantNCIConfig) -> None:
        super().__init__()
        self.cfg = cfg
        site_in = int(cfg.atom_site_rbf_n) + 7 + _LIG_CHEM_DIM + int(cfg.atom_site_prot_feat_dim) + 4
        self.scalar = _MLP(site_in, int(cfg.atom_site_hidden), int(cfg.atom_site_scalar_dim), depth=3, dropout=float(cfg.dropout))
        self.attn = nn.Linear(int(cfg.atom_site_scalar_dim), 1)
        self.vec_coeff = nn.Linear(int(cfg.atom_site_scalar_dim), int(cfg.atom_site_vector_channels))

    @staticmethod
    def _fixed_width_feature(x: Optional[torch.Tensor], width: int, ref: torch.Tensor, n: int) -> torch.Tensor:
        out = ref.new_zeros((int(n), int(width)))
        if not torch.is_tensor(x) or int(width) <= 0 or int(n) <= 0:
            return out
        xx = x.to(device=ref.device, dtype=ref.dtype)
        if xx.ndim == 1:
            xx = xx.view(-1, 1)
        if xx.ndim != 2 or int(xx.shape[0]) != int(n):
            return out
        d = min(int(width), int(xx.shape[-1]))
        if d > 0:
            out[:, :d] = xx[:, :d]
        return out

    def forward(
        self,
        edge_lig: torch.Tensor,
        edge_res: torch.Tensor,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        *,
        edge_prior_summary: torch.Tensor,
        lig_chem: torch.Tensor,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        prot_atom_feat: Optional[torch.Tensor] = None,
        prot_atom_is_sidechain: Optional[torch.Tensor] = None,
        prot_atom_is_backbone: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        E = int(edge_lig.numel())
        device = candidate_lig_pos.device
        dtype = candidate_lig_pos.dtype
        stats = candidate_lig_pos.new_zeros((E, _ATOM_SITE_STATS_DIM))
        scalar_edge = candidate_lig_pos.new_zeros((E, int(self.cfg.atom_site_scalar_dim)))
        vector_edge = candidate_lig_pos.new_zeros((E, int(self.cfg.atom_site_vector_channels), 3))
        if (
            not bool(self.cfg.use_protein_atom_site)
            or E == 0
            or not torch.is_tensor(candidate_prot_atom_pos)
            or not torch.is_tensor(prot_atom_res_index)
            or int(candidate_prot_atom_pos.numel()) == 0
            or int(prot_atom_res_index.numel()) != int(candidate_prot_atom_pos.shape[0])
        ):
            return stats, scalar_edge, vector_edge

        atom_pos = candidate_prot_atom_pos.to(device=device, dtype=torch.float32)
        atom_res = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
        valid = atom_res >= 0
        if torch.is_tensor(prot_atom_valid) and int(prot_atom_valid.numel()) == int(atom_res.numel()):
            valid = valid & prot_atom_valid.to(device=device).view(-1).bool()
        is_sc = torch.zeros_like(valid, dtype=torch.bool)
        is_bb = torch.zeros_like(valid, dtype=torch.bool)
        if torch.is_tensor(prot_atom_is_sidechain) and int(prot_atom_is_sidechain.numel()) == int(atom_res.numel()):
            is_sc = prot_atom_is_sidechain.to(device=device).view(-1).bool()
        if torch.is_tensor(prot_atom_is_backbone) and int(prot_atom_is_backbone.numel()) == int(atom_res.numel()):
            is_bb = prot_atom_is_backbone.to(device=device).view(-1).bool()
        if not bool(valid.any()):
            return stats, scalar_edge, vector_edge
        prot_feat = self._fixed_width_feature(
            prot_atom_feat if bool(self.cfg.use_protein_atom_feat) else None,
            int(self.cfg.atom_site_prot_feat_dim),
            candidate_lig_pos,
            int(atom_res.numel()),
        )
        K = max(1, int(self.cfg.atom_site_topk))
        tau = 0.50
        dmax = float(self.cfg.geom_dmax)
        unique_res = torch.unique(edge_res.to(torch.long))
        for r_t in unique_res:
            r = int(r_t.item())
            e_mask = edge_res == r
            a_mask = valid & (atom_res == r)
            if not bool(e_mask.any()) or not bool(a_mask.any()):
                continue
            e_idx = torch.nonzero(e_mask, as_tuple=False).view(-1)
            a_idx = torch.nonzero(a_mask, as_tuple=False).view(-1)
            d = torch.cdist(candidate_lig_pos[edge_lig[e_idx]].to(torch.float32), atom_pos[a_idx])
            min_all, arg = d.min(dim=-1)
            softmin = -tau * torch.logsumexp(-d / tau, dim=-1)
            sc_local = is_sc[a_idx]
            bb_local = is_bb[a_idx]
            min_sc = d[:, sc_local].min(dim=-1).values if bool(sc_local.any()) else min_all.new_full(min_all.shape, dmax)
            min_bb = d[:, bb_local].min(dim=-1).values if bool(bb_local.any()) else min_all.new_full(min_all.shape, dmax)
            stats[e_idx, 0] = min_all.clamp(max=dmax).to(dtype)
            stats[e_idx, 1] = softmin.clamp(max=dmax).to(dtype)
            stats[e_idx, 2] = min_sc.clamp(max=dmax).to(dtype)
            stats[e_idx, 3] = min_bb.clamp(max=dmax).to(dtype)
            stats[e_idx, 4] = (min_sc - min_bb).clamp(min=-dmax, max=dmax).to(dtype)
            stats[e_idx, 5] = (d < 3.5).sum(dim=-1).to(dtype).clamp_max(8.0) / 8.0
            stats[e_idx, 6] = (d < 4.5).sum(dim=-1).to(dtype).clamp_max(12.0) / 12.0
            stats[e_idx, 7] = (d < 2.0).sum(dim=-1).to(dtype).clamp_max(4.0) / 4.0
            stats[e_idx, 8] = is_sc[a_idx[arg]].to(dtype)
            stats[e_idx, 9] = is_bb[a_idx[arg]].to(dtype)
            stats[e_idx, 10] = 1.0
            stats[e_idx, 11] = torch.full_like(min_all, float(a_idx.numel())).clamp_max(16.0).to(dtype) / 16.0

            k = min(K, int(a_idx.numel()))
            top_d, top_j = torch.topk(d, k=k, dim=-1, largest=False)
            flat_atom = a_idx[top_j.reshape(-1)]
            flat_dist = top_d.reshape(-1)
            Er = int(e_idx.numel())
            lig_rep = lig_chem[edge_lig[e_idx]].repeat_interleave(k, dim=0)
            prior_rep = edge_prior_summary[e_idx].repeat_interleave(k, dim=0)
            prot_rep = prot_feat[flat_atom]
            site_flags = torch.stack([
                flat_dist,
                (flat_dist < 2.0).to(flat_dist.dtype),
                (flat_dist < 3.5).to(flat_dist.dtype),
                (flat_dist < 4.5).to(flat_dist.dtype),
                (flat_dist < 6.0).to(flat_dist.dtype),
                is_sc[flat_atom].to(flat_dist.dtype),
                is_bb[flat_atom].to(flat_dist.dtype),
            ], dim=-1).to(dtype=dtype)
            site_in = torch.cat([
                _rbf(flat_dist, n=int(self.cfg.atom_site_rbf_n), dmax=float(self.cfg.geom_dmax)).to(dtype=dtype),
                site_flags,
                lig_rep.to(dtype=dtype),
                prot_rep.to(dtype=dtype),
                prior_rep.to(dtype=dtype),
            ], dim=-1)
            h = self.scalar(site_in).view(Er, k, int(self.cfg.atom_site_scalar_dim))
            attn = self.attn(h).view(Er, k) - 0.20 * top_d.to(dtype=h.dtype)
            w = torch.softmax(attn, dim=-1).unsqueeze(-1)
            scalar_edge[e_idx] = (w * h).sum(dim=1).to(dtype=scalar_edge.dtype)
            lig_for_site = edge_lig[e_idx].repeat_interleave(k)
            rel = atom_pos[flat_atom] - candidate_lig_pos[lig_for_site].to(torch.float32)
            unit = F.normalize(rel, dim=-1, eps=1e-6).view(Er, k, 1, 3)
            coeff = self.vec_coeff(h).to(torch.float32)
            vector_edge[e_idx] = (w.to(torch.float32).unsqueeze(-1) * coeff.unsqueeze(-1) * unit).sum(dim=1).to(dtype=vector_edge.dtype)
        return stats, scalar_edge, vector_edge


class EquivariantNCIPairBlock(nn.Module):
    """Sparse scalar/vector pair update over selected ligand-residue edges."""

    def __init__(self, single_dim: int, pair_dim: int, vector_channels: int, ffn_dim: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.vector_channels = int(vector_channels)
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.lig_norm = nn.LayerNorm(single_dim)
        self.res_norm = nn.LayerNorm(single_dim)
        self.row_msg = _MLP(pair_dim, ffn_dim, single_dim, dropout=dropout)
        self.col_msg = _MLP(pair_dim, ffn_dim, single_dim, dropout=dropout)
        self.lig_update = _MLP(2 * single_dim, ffn_dim, single_dim, dropout=dropout)
        self.res_update = _MLP(2 * single_dim, ffn_dim, single_dim, dropout=dropout)
        self.pair_update = _MLP(pair_dim + 2 * single_dim + vector_channels, ffn_dim, pair_dim, dropout=dropout)
        self.intra_update = _MLP(pair_dim * 3, max(pair_dim, ffn_dim // 2), pair_dim, dropout=dropout)
        self.vector_gate = nn.Linear(pair_dim, vector_channels)
        self.vector_mix = nn.Linear(vector_channels, vector_channels, bias=False)
        self.pair_scale = nn.Parameter(torch.full((1,), 0.10))
        self.single_scale = nn.Parameter(torch.full((1,), 0.10))
        self.vector_scale = nn.Parameter(torch.full((1,), 0.10))

    def forward(
        self,
        lig: torch.Tensor,
        res: torch.Tensor,
        pair_s: torch.Tensor,
        pair_v: torch.Tensor,
        edge_lig: torch.Tensor,
        edge_res: torch.Tensor,
        rel_dir: torch.Tensor,
        edge_gate: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if pair_s.numel() == 0:
            return lig, res, pair_s, pair_v
        li = edge_lig.to(device=lig.device, dtype=torch.long)
        ri = edge_res.to(device=res.device, dtype=torch.long)
        z = self.pair_norm(pair_s)
        lig_msg = scatter_mean(self.row_msg(z), li, int(lig.shape[0]))
        res_msg = scatter_mean(self.col_msg(z), ri, int(res.shape[0]))
        lig = lig + self.single_scale * self.lig_update(torch.cat([self.lig_norm(lig), lig_msg], dim=-1))
        res = res + self.single_scale * self.res_update(torch.cat([self.res_norm(res), res_msg], dim=-1))
        gate = edge_gate.to(device=pair_s.device, dtype=pair_s.dtype).view(-1, 1) if torch.is_tensor(edge_gate) else 1.0
        v_norm = pair_v.to(torch.float32).square().sum(dim=-1).clamp_min(1e-12).sqrt().to(dtype=pair_s.dtype)
        pair_s = pair_s + self.pair_scale * gate * self.pair_update(torch.cat([z, lig[li], res[ri], v_norm], dim=-1))
        z2 = self.pair_norm(pair_s)
        same_lig = scatter_mean(z2, li, int(lig.shape[0]))[li]
        same_res = scatter_mean(z2, ri, int(res.shape[0]))[ri]
        pair_s = pair_s + self.pair_scale * gate * self.intra_update(torch.cat([z2, same_lig, same_res], dim=-1))
        coeff = self.vector_gate(z2).to(torch.float32)
        v_new = coeff.unsqueeze(-1) * rel_dir.to(torch.float32).unsqueeze(1)
        v_mix = _channel_linear(pair_v.to(torch.float32), self.vector_mix)
        pair_v = pair_v + (self.vector_scale * gate.view(-1, 1, 1).to(torch.float32) * (v_new + v_mix)).to(dtype=pair_v.dtype)
        return lig, res, pair_s, pair_v


class TerminalEquivariantNCIInteractionScorer(nn.Module):
    """Terminal NCI interaction scorer with sparse or dense full-ligand-residue edges."""

    def __init__(self, cfg: TerminalEquivariantNCIConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if cfg is None:
            cfg = TerminalEquivariantNCIConfig(**kwargs)
        self.cfg = cfg
        Hs = int(cfg.static_hidden)
        Zs = int(cfg.static_pair_hidden)
        H = int(cfg.single_dim)
        Z = int(cfg.pair_dim)
        Cv = int(cfg.atom_site_vector_channels)
        prior_dim = 1 + 8 + int(cfg.nci_type_count) + 1 + _STATIC_EDGE_EXTRA_DIM
        geom_dim = int(cfg.geom_rbf_n) + _BASE_GEOM_EXTRA_DIM + _ATOM_SITE_STATS_DIM + _LIG_CHEM_DIM
        self.prior_dim = prior_dim
        self.geom_dim = geom_dim
        self.edge_final_dim = Z + prior_dim + geom_dim + Cv
        self.lig_adapter = nn.Sequential(nn.LayerNorm(Hs), nn.Linear(Hs, H), nn.SiLU(), nn.Linear(H, H))
        self.res_adapter = nn.Sequential(nn.LayerNorm(Hs), nn.Linear(Hs, H), nn.SiLU(), nn.Linear(H, H))
        self.edge_role_emb = nn.Embedding(int(cfg.edge_role_count), Z)
        self.static_pair_adapter = nn.Sequential(
            nn.LayerNorm(Zs + prior_dim + 2 * H),
            nn.Linear(Zs + prior_dim + 2 * H, int(cfg.ffn_dim)),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.ffn_dim), Z),
        )
        self.geom_pair_adapter = nn.Sequential(
            nn.LayerNorm(geom_dim),
            nn.Linear(geom_dim, int(cfg.ffn_dim)),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.ffn_dim), Z),
        )
        self.atom_site = EquivariantAtomSiteEncoder(cfg)
        self.atom_site_pair_proj = nn.Sequential(
            nn.LayerNorm(int(cfg.atom_site_scalar_dim) + Cv),
            nn.Linear(int(cfg.atom_site_scalar_dim) + Cv, int(cfg.ffn_dim)),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.ffn_dim), Z),
        )
        self.edge_update_gate = _MLP(prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.blocks = nn.ModuleList([
            EquivariantNCIPairBlock(H, Z, Cv, int(cfg.ffn_dim), dropout=float(cfg.dropout))
            for _ in range(int(cfg.n_layers))
        ])
        self.edge_final_norm = nn.LayerNorm(self.edge_final_dim)
        self.lig_site_norm = nn.LayerNorm(H)
        self.res_site_norm = nn.LayerNorm(H)
        self.exist_head = _MLP(self.edge_final_dim, int(cfg.ffn_dim), 1, depth=3, dropout=float(cfg.dropout))
        self.type_head = _MLP(self.edge_final_dim, int(cfg.ffn_dim), int(cfg.nci_type_count), depth=3, dropout=float(cfg.dropout))
        self.geom_head = _MLP(self.edge_final_dim, int(cfg.ffn_dim), int(cfg.geom_aux_dim), depth=3, dropout=float(cfg.dropout))
        self.ligand_site_type_head = _MLP(H, int(cfg.ffn_dim), int(cfg.nci_type_count), depth=3, dropout=float(cfg.dropout))
        self.residue_site_type_head = _MLP(H, int(cfg.ffn_dim), int(cfg.nci_type_count), depth=3, dropout=float(cfg.dropout))
        self.atom_site_scale = nn.Parameter(torch.full((1,), 0.10))
        self.vector_init_scale = nn.Parameter(torch.full((1,), 0.10))
        nn.init.normal_(self.edge_role_emb.weight, std=0.02)

    @staticmethod
    def _edge_lookup(
        selected_lig: torch.Tensor,
        selected_res: torch.Tensor,
        static_lig: torch.Tensor,
        static_res: torch.Tensor,
        values: torch.Tensor,
        *,
        n_res_total: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_shape = (int(selected_lig.numel()),) + tuple(values.shape[1:])
        out = values.new_zeros(out_shape)
        if selected_lig.numel() == 0 or static_lig.numel() == 0 or values.numel() == 0:
            return out, torch.zeros((int(selected_lig.numel()),), device=selected_lig.device, dtype=torch.bool)
        static_key = static_lig.to(torch.long) * int(n_res_total) + static_res.to(torch.long)
        sel_key = selected_lig.to(torch.long) * int(n_res_total) + selected_res.to(torch.long)
        order = torch.argsort(static_key)
        sorted_key = static_key[order]
        pos = torch.searchsorted(sorted_key, sel_key)
        ok = (pos >= 0) & (pos < sorted_key.numel())
        matched = torch.zeros_like(ok)
        if bool(ok.any()):
            ok_idx = torch.nonzero(ok, as_tuple=False).view(-1)
            pos_ok = pos[ok_idx]
            eq = sorted_key[pos_ok] == sel_key[ok_idx]
            if bool(eq.any()):
                dst = ok_idx[eq]
                src = order[pos_ok[eq]]
                out[dst] = values[src].to(device=out.device, dtype=out.dtype)
                matched[dst] = True
        return out, matched

    def _ligand_chem_features(
        self,
        n_atom: int,
        ref: torch.Tensor,
        *,
        lig_partial_charge: Optional[torch.Tensor] = None,
        lig_is_hbond_donor: Optional[torch.Tensor] = None,
        lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        lig_is_aromatic: Optional[torch.Tensor] = None,
        lig_is_hydrophobe: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = ref.new_zeros((int(n_atom), _LIG_CHEM_DIM))
        if not bool(self.cfg.use_ligand_chem):
            return out
        for j, x in enumerate([lig_partial_charge, lig_is_hbond_donor, lig_is_hbond_acceptor, lig_is_aromatic, lig_is_hydrophobe]):
            if torch.is_tensor(x) and int(x.numel()) == int(n_atom):
                val = x.to(device=ref.device, dtype=ref.dtype).view(-1)
                out[:, j] = torch.tanh(val) if j == 0 else val.clamp(0, 1)
        return out

    def _apply_role_quota(
        self,
        ll: torch.Tensor,
        rr: torch.Tensor,
        dd: torch.Tensor,
        role: torch.Tensor,
        score: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        n = int(ll.numel())
        if n == 0 or not bool(cfg.role_quota_enable):
            return ll, rr, dd, role
        budget = min(n, int(cfg.max_pair_edges))
        if budget <= 0:
            return ll[:0], rr[:0], dd[:0], role[:0]
        quota_specs = (
            (_EDGE_ROLE_CORE, float(cfg.role_quota_core_frac)),
            (_EDGE_ROLE_SHELL, float(cfg.role_quota_shell_frac)),
            (_EDGE_ROLE_STATIC, float(cfg.role_quota_static_frac)),
            (_EDGE_ROLE_HARDNEG, float(cfg.role_quota_hardneg_frac)),
            (_EDGE_ROLE_FAR, float(cfg.role_quota_far_frac)),
        )
        selected = torch.zeros((n,), device=ll.device, dtype=torch.bool)
        parts: list[torch.Tensor] = []
        used = 0
        for role_id, frac in quota_specs:
            if used >= budget or frac <= 0.0:
                continue
            idx = torch.nonzero(role == int(role_id), as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            k = min(int(idx.numel()), max(1, int(round(float(budget) * frac))), budget - used)
            if k <= 0:
                continue
            if idx.numel() > k:
                idx = idx[torch.topk(score[idx], k=k, largest=True).indices]
            selected[idx] = True
            parts.append(idx)
            used += int(idx.numel())
        remaining = budget - used
        if remaining > 0:
            pool = torch.nonzero(~selected, as_tuple=False).view(-1)
            pool = pool[role[pool] != _EDGE_ROLE_FAR]
            if pool.numel() > 0:
                k = min(int(pool.numel()), remaining)
                pick = pool[torch.topk(score[pool], k=k, largest=True).indices] if pool.numel() > k else pool
                selected[pick] = True
                parts.append(pick)
        keep = torch.cat(parts, dim=0) if parts else torch.topk(score, k=budget, largest=True).indices
        keep = keep[torch.argsort(score[keep], descending=True)]
        return ll[keep], rr[keep], dd[keep], role[keep]

    @staticmethod
    def _new_select_aux(ref: torch.Tensor, n_batch: int) -> Dict[str, torch.Tensor]:
        z = lambda: ref.new_zeros((int(n_batch),))
        return {
            "raw_core_edge_n": z(),
            "raw_shell_edge_n": z(),
            "raw_static_edge_n": z(),
            "raw_hardneg_edge_n": z(),
            "raw_far_edge_n": z(),
            "raw_atom_shell_edge_n": z(),
            "raw_donor_acceptor_edge_n": z(),
            "raw_charge_edge_n": z(),
            "raw_aromatic_edge_n": z(),
            "raw_special_edge_n": z(),
            "dedup_core_edge_n": z(),
            "dedup_shell_edge_n": z(),
            "dedup_static_edge_n": z(),
            "dedup_hardneg_edge_n": z(),
            "dedup_far_edge_n": z(),
            "prequota_edge_n": z(),
            "final_edge_n": z(),
            # Full dense mode diagnostics.
            "candidate_mode_full_lig_res": z(),
            "full_edge_n": z(),
            "full_role_core_frac": z(),
            "full_role_near_frac": z(),
            "full_role_pocket_frac": z(),
            "full_role_static_frac": z(),
            "full_role_hardneg_frac": z(),
            "full_role_far_frac": z(),
            "full_edge_dist_mean": z(),
            "full_role_distance_source_atom_min_frac": z(),
            "static_matched_frac": z(),
            "static_prior_high_frac": z(),
            "static_hardneg_edge_n": z(),
            "candidate_mode_full_ligres_compact": z(),
            "full_universe_edge_n": z(),
            "selector_edge_n": z(),
            "compact_edge_n": z(),
            "edge_compression_ratio": z(),
            "positive_preserved_edge_n": z(),
            "selector_pair_recall_before_positive_union": z(),
            "selector_type_recall_before_positive_union": z(),
            "selector_missing_n_before_positive_union": z(),
            "train_positive_pair_recall": z(),
            "train_positive_type_recall": z(),
            "train_positive_missing_n": z(),
            "compact_positive_overflow": z(),
        }

    def _select_edges_full_lig_res(
        self,
        static_prior: StaticApoLigandPriorOutput,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        *,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        apply_emergency_guard: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Enumerate every ligand atom × residue edge in each complex.

        This path deliberately does no candidate cropping.  Edge roles are
        geometry/static-prior buckets used later by PU/OHEM loss sampling and
        metrics.  Atom-min distance is preferred over residue-center distance so
        long side chains are not mislabeled as far.
        """
        cfg = self.cfg
        device = candidate_lig_pos.device
        dtype = candidate_lig_pos.dtype
        atom_batch = atom_batch.to(device=device, dtype=torch.long)
        res_batch = res_batch.to(device=device, dtype=torch.long)
        n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        select_aux = self._new_select_aux(candidate_lig_pos, n_batch)
        for k in ("candidate_mode_full_lig_res",):
            select_aux[k].fill_(1.0)

        global_l = getattr(static_prior, "global_edge_lig_index", None)
        global_r = getattr(static_prior, "global_edge_res_index", None)
        global_contact = getattr(static_prior, "global_contact_logits", None)
        use_global_static = (
            torch.is_tensor(global_l)
            and torch.is_tensor(global_r)
            and torch.is_tensor(global_contact)
            and int(global_l.numel()) == int(global_r.numel())
            and int(global_l.numel()) == int(global_contact.numel())
        )
        static_l = (
            global_l.to(device=device, dtype=torch.long)
            if use_global_static
            else static_prior.edge_lig_index.to(device=device, dtype=torch.long)
        )
        static_r = (
            global_r.to(device=device, dtype=torch.long)
            if use_global_static
            else static_prior.edge_res_index.to(device=device, dtype=torch.long)
        )
        n_res_total = int(candidate_res_pos.shape[0])
        static_key = static_l * int(n_res_total) + static_r if static_l.numel() else static_l.new_zeros((0,))
        static_order = torch.argsort(static_key) if static_key.numel() else static_key.new_zeros((0,))
        static_sorted = static_key[static_order] if static_key.numel() else static_key
        contact_all = (
            global_contact.to(device=device, dtype=torch.float32).view(-1)
            if use_global_static
            else static_prior.contact_logits.to(device=device, dtype=torch.float32).view(-1)
        )
        if int(contact_all.numel()) != int(static_l.numel()):
            contact_all = candidate_lig_pos.new_zeros((int(static_l.numel()),), dtype=torch.float32)
        nci_available = bool(getattr(static_prior, "nci_available", True))
        nci_all = static_prior.nci_logits.to(device=device, dtype=torch.float32)
        if (not nci_available) or nci_all.ndim != 2 or int(nci_all.shape[0]) != int(static_l.numel()):
            nci_all = candidate_lig_pos.new_zeros((int(static_l.numel()), int(cfg.nci_type_count)), dtype=torch.float32)
        # Normalize to [0, 1]. A raw sum would mark many untrained/default prior
        # edges as high-prior because sigmoid(0) + sigmoid(0) ~= 1.0.
        nci_prior_probability = static_nci_probability(nci_all, available=nci_available)
        contact_probability = torch.sigmoid(contact_all)
        static_prior_score_all = (
            0.5 * (contact_probability + nci_prior_probability)
            if nci_available
            else contact_probability
        )

        atom_pos_all = atom_res_all = atom_batch_all = atom_valid_all = None
        if (
            torch.is_tensor(candidate_prot_atom_pos)
            and torch.is_tensor(prot_atom_res_index)
            and int(candidate_prot_atom_pos.numel()) > 0
            and int(prot_atom_res_index.numel()) == int(candidate_prot_atom_pos.shape[0])
        ):
            atom_pos_all = candidate_prot_atom_pos.to(device=device, dtype=torch.float32)
            atom_res_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
            atom_valid_all = atom_res_all >= 0
            if torch.is_tensor(prot_atom_valid) and int(prot_atom_valid.numel()) == int(atom_res_all.numel()):
                atom_valid_all = atom_valid_all & prot_atom_valid.to(device=device).view(-1).bool()
            if torch.is_tensor(prot_atom_batch) and int(prot_atom_batch.numel()) == int(atom_res_all.numel()):
                atom_batch_all = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
            else:
                atom_batch_all = torch.full_like(atom_res_all, -1)
                in_res = (atom_res_all >= 0) & (atom_res_all < int(res_batch.numel()))
                if bool(in_res.any()):
                    atom_batch_all[in_res] = res_batch[atom_res_all[in_res]]

        edge_lig_all: list[torch.Tensor] = []
        edge_res_all: list[torch.Tensor] = []
        edge_dist_all: list[torch.Tensor] = []
        edge_role_all: list[torch.Tensor] = []
        for b in range(n_batch):
            li = torch.nonzero(atom_batch == b, as_tuple=False).view(-1)
            ri = torch.nonzero(res_batch == b, as_tuple=False).view(-1)
            if li.numel() == 0 or ri.numel() == 0:
                continue
            nl, nr = int(li.numel()), int(ri.numel())
            ll = li.repeat_interleave(nr)
            rr = ri.repeat(nl)
            d_center = torch.cdist(candidate_lig_pos[li].to(torch.float32), candidate_res_pos[ri].to(torch.float32)).reshape(-1)
            dd = d_center.clone()
            atom_source = torch.zeros_like(dd, dtype=torch.bool)
            if atom_pos_all is not None and atom_res_all is not None and atom_batch_all is not None and atom_valid_all is not None:
                # Per-residue loop is slower than a custom segmented-min kernel, but
                # keeps the first full-mode implementation simple and exact.
                for local_j, r in enumerate(ri):
                    pa = torch.nonzero(atom_valid_all & (atom_batch_all == b) & (atom_res_all == int(r.item())), as_tuple=False).view(-1)
                    if pa.numel() == 0:
                        continue
                    d_la = torch.cdist(candidate_lig_pos[li].to(torch.float32), atom_pos_all[pa]).min(dim=1).values
                    sl = slice(local_j, nl * nr, nr)
                    dd[sl] = d_la
                    atom_source[sl] = True
            sel_key = ll.to(torch.long) * int(n_res_total) + rr.to(torch.long)
            static_matched = torch.zeros_like(sel_key, dtype=torch.bool)
            static_score = dd.new_zeros((int(sel_key.numel()),), dtype=torch.float32)
            if static_sorted.numel() > 0:
                pos = torch.searchsorted(static_sorted, sel_key)
                ok = pos < static_sorted.numel()
                if bool(ok.any()):
                    ok_idx = torch.nonzero(ok, as_tuple=False).view(-1)
                    pos_ok = pos[ok_idx]
                    eq = static_sorted[pos_ok] == sel_key[ok_idx]
                    if bool(eq.any()):
                        dst = ok_idx[eq]
                        src = static_order[pos_ok[eq]]
                        static_matched[dst] = True
                        static_score[dst] = static_prior_score_all[src].to(static_score.dtype)
            role = torch.full_like(ll, _EDGE_ROLE_FAR)
            role = torch.where(dd <= float(cfg.full_pocket_radius), torch.full_like(role, _EDGE_ROLE_SHELL), role)
            role = torch.where(dd <= float(cfg.full_near_radius), torch.full_like(role, _EDGE_ROLE_SHELL), role)
            role = torch.where(dd <= float(cfg.full_core_radius), torch.full_like(role, _EDGE_ROLE_CORE), role)
            static_high = static_matched & (static_score >= float(cfg.full_static_prior_min_score))
            hardneg = static_high & (dd > float(cfg.full_near_radius))
            static_role = static_high & (~hardneg) & (role != _EDGE_ROLE_CORE)
            role = torch.where(static_role, torch.full_like(role, _EDGE_ROLE_STATIC), role)
            role = torch.where(hardneg, torch.full_like(role, _EDGE_ROLE_HARDNEG), role)
            if bool(apply_emergency_guard) and int(cfg.max_full_lig_res_edges) > 0 and int(ll.numel()) > int(cfg.max_full_lig_res_edges):
                # Emergency guard only.  It should not be used in normal full-mode
                # smoke/metric runs because it reintroduces candidate recall limits.
                score = 10.0 * (role == _EDGE_ROLE_CORE).to(dd.dtype) + 5.0 * (role == _EDGE_ROLE_SHELL).to(dd.dtype) + 3.0 * static_score.to(dd.dtype) - 0.01 * dd
                keep = torch.topk(score, k=int(cfg.max_full_lig_res_edges), largest=True).indices
                ll, rr, dd, role, atom_source, static_matched, static_high, hardneg = ll[keep], rr[keep], dd[keep], role[keep], atom_source[keep], static_matched[keep], static_high[keep], hardneg[keep]
            cnt = max(int(ll.numel()), 1)
            select_aux["full_edge_n"][b] = float(ll.numel())
            select_aux["final_edge_n"][b] = float(ll.numel())
            select_aux["prequota_edge_n"][b] = float(ll.numel())
            select_aux["raw_core_edge_n"][b] = (role == _EDGE_ROLE_CORE).to(dtype).sum()
            select_aux["raw_shell_edge_n"][b] = (role == _EDGE_ROLE_SHELL).to(dtype).sum()
            select_aux["raw_static_edge_n"][b] = (role == _EDGE_ROLE_STATIC).to(dtype).sum()
            select_aux["raw_hardneg_edge_n"][b] = (role == _EDGE_ROLE_HARDNEG).to(dtype).sum()
            select_aux["raw_far_edge_n"][b] = (role == _EDGE_ROLE_FAR).to(dtype).sum()
            select_aux["dedup_core_edge_n"][b] = select_aux["raw_core_edge_n"][b]
            select_aux["dedup_shell_edge_n"][b] = select_aux["raw_shell_edge_n"][b]
            select_aux["dedup_static_edge_n"][b] = select_aux["raw_static_edge_n"][b]
            select_aux["dedup_hardneg_edge_n"][b] = select_aux["raw_hardneg_edge_n"][b]
            select_aux["dedup_far_edge_n"][b] = select_aux["raw_far_edge_n"][b]
            select_aux["full_role_core_frac"][b] = (role == _EDGE_ROLE_CORE).to(dtype).sum() / float(cnt)
            select_aux["full_role_near_frac"][b] = ((role == _EDGE_ROLE_SHELL) & (dd <= float(cfg.full_near_radius))).to(dtype).sum() / float(cnt)
            select_aux["full_role_pocket_frac"][b] = ((role == _EDGE_ROLE_SHELL) & (dd > float(cfg.full_near_radius))).to(dtype).sum() / float(cnt)
            select_aux["full_role_static_frac"][b] = (role == _EDGE_ROLE_STATIC).to(dtype).sum() / float(cnt)
            select_aux["full_role_hardneg_frac"][b] = (role == _EDGE_ROLE_HARDNEG).to(dtype).sum() / float(cnt)
            select_aux["full_role_far_frac"][b] = (role == _EDGE_ROLE_FAR).to(dtype).sum() / float(cnt)
            select_aux["full_edge_dist_mean"][b] = dd.to(dtype).mean() if dd.numel() else 0.0
            select_aux["full_role_distance_source_atom_min_frac"][b] = atom_source.to(dtype).mean() if atom_source.numel() else 0.0
            select_aux["static_matched_frac"][b] = static_matched.to(dtype).mean() if static_matched.numel() else 0.0
            select_aux["static_prior_high_frac"][b] = static_high.to(dtype).mean() if static_high.numel() else 0.0
            select_aux["static_hardneg_edge_n"][b] = hardneg.to(dtype).sum()
            edge_lig_all.append(ll)
            edge_res_all.append(rr)
            edge_dist_all.append(dd.to(dtype))
            edge_role_all.append(role)
        if not edge_lig_all:
            z = torch.zeros((0,), device=device, dtype=torch.long)
            return z, z, candidate_lig_pos.new_zeros((0,)), z, select_aux
        return torch.cat(edge_lig_all, 0), torch.cat(edge_res_all, 0), torch.cat(edge_dist_all, 0), torch.cat(edge_role_all, 0), select_aux

    @staticmethod
    def _label_positive_mask(
        edge_lig: torch.Tensor,
        edge_res: torch.Tensor,
        *,
        n_res_total: int,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        label_lig_atom_index: Optional[torch.Tensor],
        label_res_index: Optional[torch.Tensor],
        label_type_mask: Optional[torch.Tensor],
        label_pair_valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E = int(edge_lig.numel())
        device = edge_lig.device
        positive = torch.zeros((E,), device=device, dtype=torch.bool)
        label_key_unique = torch.zeros((0,), device=device, dtype=torch.long)
        if (
            E == 0
            or not torch.is_tensor(label_lig_atom_index)
            or not torch.is_tensor(label_res_index)
            or not torch.is_tensor(label_type_mask)
            or int(label_lig_atom_index.numel()) == 0
            or int(label_res_index.numel()) == 0
        ):
            return positive, label_key_unique
        li = label_lig_atom_index.to(device=device, dtype=torch.long).view(-1)
        ri = label_res_index.to(device=device, dtype=torch.long).view(-1)
        tm = label_type_mask.to(device=device, dtype=torch.float32)
        n = min(int(li.numel()), int(ri.numel()), int(tm.shape[0]) if tm.ndim == 2 else 0)
        if n <= 0:
            return positive, label_key_unique
        li = li[:n]
        ri = ri[:n]
        tm = tm[:n]
        valid = (tm.sum(dim=-1) > 0) & (li >= 0) & (li < int(atom_batch.numel())) & (ri >= 0) & (ri < int(res_batch.numel()))
        if torch.is_tensor(label_pair_valid_mask) and int(label_pair_valid_mask.numel()) >= n:
            valid = valid & label_pair_valid_mask.to(device=device).view(-1)[:n].bool()
        if bool(valid.any()):
            valid_idx = torch.nonzero(valid, as_tuple=False).view(-1)
            same_batch = atom_batch[li[valid_idx]] == res_batch[ri[valid_idx]]
            valid2 = valid_idx[same_batch]
            if int(valid2.numel()) > 0:
                label_key_unique = torch.unique(li[valid2].to(torch.long) * int(n_res_total) + ri[valid2].to(torch.long), sorted=True)
        if int(label_key_unique.numel()) == 0:
            return positive, label_key_unique
        edge_key = edge_lig.to(torch.long) * int(n_res_total) + edge_res.to(torch.long)
        pos = torch.searchsorted(label_key_unique, edge_key)
        ok = pos < int(label_key_unique.numel())
        if bool(ok.any()):
            idx = torch.nonzero(ok, as_tuple=False).view(-1)
            positive[idx] = label_key_unique[pos[idx]] == edge_key[idx]
        return positive, label_key_unique

    def _compact_full_ligres_edges(
        self,
        edge_lig: torch.Tensor,
        edge_res: torch.Tensor,
        edge_dist: torch.Tensor,
        edge_role: torch.Tensor,
        select_aux: Dict[str, torch.Tensor],
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        *,
        n_res_total: int,
        label_lig_atom_index: Optional[torch.Tensor] = None,
        label_res_index: Optional[torch.Tensor] = None,
        label_type_mask: Optional[torch.Tensor] = None,
        label_pair_valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        cfg = self.cfg
        E = int(edge_lig.numel())
        if E == 0:
            return edge_lig, edge_res, edge_dist, edge_role, select_aux
        device = edge_lig.device
        dtype = edge_dist.dtype
        n_batch = int(select_aux.get("full_edge_n", torch.zeros((0,), device=device)).numel())
        if n_batch <= 0:
            n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        for k in ("candidate_mode_full_ligres_compact",):
            if k in select_aux:
                select_aux[k].fill_(1.0)
        if "candidate_mode_full_lig_res" in select_aux:
            select_aux["candidate_mode_full_lig_res"].zero_()

        edge_batch = atom_batch[edge_lig].to(device=device, dtype=torch.long)
        geom_score = torch.exp(-edge_dist.to(torch.float32).clamp_min(0.0) / 8.0)
        role_score = torch.zeros_like(geom_score)
        role_score = torch.where(edge_role == _EDGE_ROLE_CORE, role_score.new_full(role_score.shape, 1.00), role_score)
        role_score = torch.where(edge_role == _EDGE_ROLE_SHELL, role_score.new_full(role_score.shape, 0.65), role_score)
        role_score = torch.where(edge_role == _EDGE_ROLE_STATIC, role_score.new_full(role_score.shape, 0.90), role_score)
        role_score = torch.where(edge_role == _EDGE_ROLE_HARDNEG, role_score.new_full(role_score.shape, 0.80), role_score)
        role_score = torch.where(edge_role == _EDGE_ROLE_FAR, role_score.new_full(role_score.shape, 0.10), role_score)
        static_bonus = ((edge_role == _EDGE_ROLE_STATIC) | (edge_role == _EDGE_ROLE_HARDNEG)).to(geom_score.dtype)
        priority = (
            float(cfg.selector_w_geometry) * geom_score
            + float(cfg.selector_w_static) * static_bonus
            + float(cfg.selector_w_role) * role_score
        )

        selector_keep = torch.zeros((E,), device=device, dtype=torch.bool)

        def _take(mask: torch.Tensor, k: int) -> None:
            kk = int(k)
            if kk <= 0 or not bool(mask.any()):
                return
            idx = torch.nonzero(mask, as_tuple=False).view(-1)
            if int(idx.numel()) > kk:
                idx = idx[torch.topk(priority[idx], k=kk, largest=True).indices]
            selector_keep[idx] = True

        for b in range(n_batch):
            bm = edge_batch == int(b)
            if not bool(bm.any()):
                continue
            _take(bm & (edge_role == _EDGE_ROLE_CORE), int(cfg.selector_core_topk))
            _take(bm & (edge_role == _EDGE_ROLE_SHELL) & (edge_dist <= float(cfg.full_near_radius)), int(cfg.selector_near_topk))
            _take(bm & (edge_role == _EDGE_ROLE_SHELL) & (edge_dist > float(cfg.full_near_radius)), int(cfg.selector_pocket_topk))
            _take(bm & (edge_role == _EDGE_ROLE_STATIC), int(cfg.selector_static_topk))
            _take(bm & (edge_role == _EDGE_ROLE_HARDNEG), int(cfg.selector_hardneg_topk))
            _take(bm & (edge_role == _EDGE_ROLE_FAR), int(cfg.selector_far_topk))

        positive_mask, label_key_unique = self._label_positive_mask(
            edge_lig,
            edge_res,
            n_res_total=int(n_res_total),
            atom_batch=atom_batch,
            res_batch=res_batch,
            label_lig_atom_index=label_lig_atom_index,
            label_res_index=label_res_index,
            label_type_mask=label_type_mask,
            label_pair_valid_mask=label_pair_valid_mask,
        )
        selector_pos_n = int((selector_keep & positive_mask).sum().detach().cpu().item()) if int(label_key_unique.numel()) > 0 else 0
        label_n = max(int(label_key_unique.numel()), 1)
        keep = selector_keep.clone()
        if bool(self.training) and bool(cfg.preserve_all_positive_train):
            keep = keep | positive_mask

        max_edges = int(cfg.max_full_train_edges) if bool(self.training) else int(cfg.max_full_infer_edges)
        final_keep = torch.zeros_like(keep)
        compact_overflow = 0.0
        for b in range(n_batch):
            bm_keep = keep & (edge_batch == int(b))
            if not bool(bm_keep.any()):
                continue
            if max_edges <= 0:
                final_keep |= bm_keep
                continue
            pos_b = bm_keep & positive_mask
            neg_b = bm_keep & (~positive_mask)
            pos_idx = torch.nonzero(pos_b, as_tuple=False).view(-1)
            neg_idx = torch.nonzero(neg_b, as_tuple=False).view(-1)
            if int(pos_idx.numel()) >= max_edges:
                final_keep[pos_idx] = True
                compact_overflow += float(int(pos_idx.numel()) > max_edges)
                continue
            final_keep[pos_idx] = True
            remain = max(int(max_edges) - int(pos_idx.numel()), 0)
            if int(neg_idx.numel()) > remain:
                neg_idx = neg_idx[torch.topk(priority[neg_idx], k=remain, largest=True).indices] if remain > 0 else neg_idx[:0]
            final_keep[neg_idx] = True

        idx = torch.nonzero(final_keep, as_tuple=False).view(-1)
        idx = idx[torch.argsort(edge_batch[idx] * (E + 1) + idx)] if int(idx.numel()) > 0 else idx
        compact_pos_n = int((final_keep & positive_mask).sum().detach().cpu().item()) if int(label_key_unique.numel()) > 0 else 0
        full_n = max(E, 1)
        compact_n = int(idx.numel())
        for b in range(n_batch):
            bm_full = edge_batch == int(b)
            bm_sel = selector_keep & bm_full
            bm_final = final_keep & bm_full
            full_count = int(bm_full.sum().detach().cpu().item())
            sel_count = int(bm_sel.sum().detach().cpu().item())
            final_count = int(bm_final.sum().detach().cpu().item())
            if "full_universe_edge_n" in select_aux:
                select_aux["full_universe_edge_n"][b] = float(full_count)
            if "selector_edge_n" in select_aux:
                select_aux["selector_edge_n"][b] = float(sel_count)
            if "compact_edge_n" in select_aux:
                select_aux["compact_edge_n"][b] = float(final_count)
            if "edge_compression_ratio" in select_aux:
                select_aux["edge_compression_ratio"][b] = float(final_count / max(full_count, 1))
            if "positive_preserved_edge_n" in select_aux:
                select_aux["positive_preserved_edge_n"][b] = float((bm_final & positive_mask).sum().detach().cpu().item())
            if "selector_pair_recall_before_positive_union" in select_aux:
                select_aux["selector_pair_recall_before_positive_union"][b] = float(selector_pos_n / label_n)
            if "selector_type_recall_before_positive_union" in select_aux:
                select_aux["selector_type_recall_before_positive_union"][b] = float(selector_pos_n / label_n)
            if "selector_missing_n_before_positive_union" in select_aux:
                select_aux["selector_missing_n_before_positive_union"][b] = float(max(int(label_key_unique.numel()) - selector_pos_n, 0))
            if "train_positive_pair_recall" in select_aux:
                select_aux["train_positive_pair_recall"][b] = float(compact_pos_n / label_n)
            if "train_positive_type_recall" in select_aux:
                select_aux["train_positive_type_recall"][b] = float(compact_pos_n / label_n)
            if "train_positive_missing_n" in select_aux:
                select_aux["train_positive_missing_n"][b] = float(max(int(label_key_unique.numel()) - compact_pos_n, 0))
            if "compact_positive_overflow" in select_aux:
                select_aux["compact_positive_overflow"][b] = float(compact_overflow)
            if "final_edge_n" in select_aux:
                select_aux["final_edge_n"][b] = float(final_count)
        return edge_lig[idx], edge_res[idx], edge_dist[idx], edge_role[idx], select_aux

    def _select_edges(
        self,
        static_prior: StaticApoLigandPriorOutput,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        *,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        prot_atom_feat: Optional[torch.Tensor] = None,
        prot_atom_is_sidechain: Optional[torch.Tensor] = None,
        lig_partial_charge: Optional[torch.Tensor] = None,
        lig_is_hbond_donor: Optional[torch.Tensor] = None,
        lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        lig_is_aromatic: Optional[torch.Tensor] = None,
        lig_is_hydrophobe: Optional[torch.Tensor] = None,
        label_lig_atom_index: Optional[torch.Tensor] = None,
        label_res_index: Optional[torch.Tensor] = None,
        label_type_mask: Optional[torch.Tensor] = None,
        label_pair_valid_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        cfg = self.cfg
        device = candidate_lig_pos.device
        atom_batch = atom_batch.to(device=device, dtype=torch.long)
        res_batch = res_batch.to(device=device, dtype=torch.long)
        n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        mode = str(getattr(self.cfg, "candidate_mode", "sparse"))
        if mode in {"full_lig_res", "full_ligres_compact"}:
            full = self._select_edges_full_lig_res(
                static_prior,
                candidate_lig_pos,
                candidate_res_pos,
                atom_batch,
                res_batch,
                candidate_prot_atom_pos=candidate_prot_atom_pos,
                prot_atom_res_index=prot_atom_res_index,
                prot_atom_batch=prot_atom_batch,
                prot_atom_valid=prot_atom_valid,
                apply_emergency_guard=(mode == "full_lig_res"),
            )
            if mode == "full_ligres_compact" and bool(getattr(self.cfg, "full_train_compact_enable", True)):
                return self._compact_full_ligres_edges(
                    *full,
                    atom_batch,
                    res_batch,
                    n_res_total=int(candidate_res_pos.shape[0]),
                    label_lig_atom_index=label_lig_atom_index,
                    label_res_index=label_res_index,
                    label_type_mask=label_type_mask,
                    label_pair_valid_mask=label_pair_valid_mask,
                )
            return full
        route = static_prior.route_logits_res.to(device=device, dtype=torch.float32).view(-1)
        global_l = getattr(static_prior, "global_edge_lig_index", None)
        global_r = getattr(static_prior, "global_edge_res_index", None)
        global_contact = getattr(static_prior, "global_contact_logits", None)
        use_global_static = (
            torch.is_tensor(global_l)
            and torch.is_tensor(global_r)
            and torch.is_tensor(global_contact)
            and int(global_l.numel()) == int(global_r.numel())
            and int(global_l.numel()) == int(global_contact.numel())
        )
        static_l = (
            global_l.to(device=device, dtype=torch.long)
            if use_global_static
            else static_prior.edge_lig_index.to(device=device, dtype=torch.long)
        )
        static_r = (
            global_r.to(device=device, dtype=torch.long)
            if use_global_static
            else static_prior.edge_res_index.to(device=device, dtype=torch.long)
        )
        static_contact_source = (
            global_contact.to(device=device, dtype=torch.float32).view(-1)
            if use_global_static
            else static_prior.contact_logits.to(device=device, dtype=torch.float32).view(-1)
        )
        edge_lig_all: list[torch.Tensor] = []
        edge_res_all: list[torch.Tensor] = []
        edge_dist_all: list[torch.Tensor] = []
        edge_role_all: list[torch.Tensor] = []
        select_aux = self._new_select_aux(candidate_lig_pos, n_batch)

        atom_pos_all = atom_res_all = atom_batch_all = atom_valid_all = None
        if (
            torch.is_tensor(candidate_prot_atom_pos)
            and torch.is_tensor(prot_atom_res_index)
            and int(candidate_prot_atom_pos.numel()) > 0
            and int(prot_atom_res_index.numel()) == int(candidate_prot_atom_pos.shape[0])
        ):
            atom_pos_all = candidate_prot_atom_pos.to(device=device, dtype=torch.float32)
            atom_res_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
            atom_valid_all = atom_res_all >= 0
            if torch.is_tensor(prot_atom_valid) and int(prot_atom_valid.numel()) == int(atom_res_all.numel()):
                atom_valid_all = atom_valid_all & prot_atom_valid.to(device=device).view(-1).bool()
            if torch.is_tensor(prot_atom_batch) and int(prot_atom_batch.numel()) == int(atom_res_all.numel()):
                atom_batch_all = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
            else:
                atom_batch_all = torch.full_like(atom_res_all, -1)
                in_res = (atom_res_all >= 0) & (atom_res_all < int(res_batch.numel()))
                if bool(in_res.any()):
                    atom_batch_all[in_res] = res_batch[atom_res_all[in_res]]

        def _opt_1d(x: Optional[torch.Tensor], *, dtype: torch.dtype, boolify: bool = False) -> Optional[torch.Tensor]:
            if not torch.is_tensor(x) or int(x.numel()) != int(candidate_lig_pos.shape[0]):
                return None
            y = x.to(device=device, dtype=dtype).view(-1)
            return y > 0.5 if boolify else y

        lig_q_all = _opt_1d(lig_partial_charge, dtype=torch.float32)
        lig_d_all = _opt_1d(lig_is_hbond_donor, dtype=torch.float32, boolify=True)
        lig_a_all = _opt_1d(lig_is_hbond_acceptor, dtype=torch.float32, boolify=True)
        lig_ar_all = _opt_1d(lig_is_aromatic, dtype=torch.float32, boolify=True)
        lig_hy_all = _opt_1d(lig_is_hydrophobe, dtype=torch.float32, boolify=True)

        prot_donor_all = prot_acceptor_all = prot_charge_all = None
        prot_sidechain_all = prot_carbon_like_all = prot_metal_like_all = None
        if atom_pos_all is not None and torch.is_tensor(prot_atom_feat) and prot_atom_feat.ndim == 2 and int(prot_atom_feat.shape[0]) == int(atom_pos_all.shape[0]):
            pf = prot_atom_feat.to(device=device, dtype=torch.float32)
            if int(pf.shape[1]) >= 17:
                base = 11
                prot_z = pf[:, base + 0] * 30.0
                prot_sidechain_all = pf[:, base + 2] > 0.5
                prot_donor_all = pf[:, base + 3] > 0.5
                prot_acceptor_all = pf[:, base + 4] > 0.5
                prot_charge_all = pf[:, base + 5]
                prot_carbon_like_all = pf[:, 0] > 0.5
                prot_metal_like_all = prot_z > 20.0
        if prot_sidechain_all is None and atom_pos_all is not None and torch.is_tensor(prot_atom_is_sidechain) and int(prot_atom_is_sidechain.numel()) == int(atom_pos_all.shape[0]):
            prot_sidechain_all = prot_atom_is_sidechain.to(device=device).view(-1).bool()

        for b in range(n_batch):
            li = torch.nonzero(atom_batch == b, as_tuple=False).view(-1)
            ri = torch.nonzero(res_batch == b, as_tuple=False).view(-1)
            if li.numel() == 0 or ri.numel() == 0:
                continue
            lig_pos = candidate_lig_pos[li].to(torch.float32)
            res_pos = candidate_res_pos[ri].to(torch.float32)
            d_lr = torch.cdist(lig_pos, res_pos)
            geo_mask = d_lr <= float(cfg.pair_radius)
            gl, gr = torch.nonzero(geo_mask, as_tuple=True)
            if gl.numel() > 0:
                ll = li[gl]
                rr = ri[gr]
                dd = d_lr[gl, gr]
                role = torch.where(dd <= float(cfg.contact_radius), torch.full_like(ll, _EDGE_ROLE_CORE), torch.full_like(ll, _EDGE_ROLE_SHELL))
            else:
                flat = d_lr.reshape(-1)
                keep_n = min(int(flat.numel()), max(1, min(256, int(cfg.max_pair_edges) // 8)))
                keep = torch.topk(-flat, k=keep_n, largest=True).indices
                gl = keep // int(ri.numel())
                gr = keep % int(ri.numel())
                ll = li[gl]
                rr = ri[gr]
                dd = d_lr[gl, gr]
                role = torch.full_like(ll, _EDGE_ROLE_FAR)

            if atom_pos_all is not None and atom_res_all is not None and atom_batch_all is not None and atom_valid_all is not None:
                pa = torch.nonzero(atom_valid_all & (atom_batch_all == b), as_tuple=False).view(-1)
                if pa.numel() > 0:
                    d_la = torch.cdist(lig_pos, atom_pos_all[pa])
                    atom_shell_radius = max(float(cfg.atom_site_radius), float(cfg.atom_shell_radius))
                    am = d_la <= atom_shell_radius
                    al, aa = torch.nonzero(am, as_tuple=True)
                    if al.numel() > 0:
                        flat_atom = pa[aa]
                        rr_atom = atom_res_all[flat_atom]
                        ok = (rr_atom >= 0) & (rr_atom < int(candidate_res_pos.shape[0]))
                        if bool(ok.any()):
                            ok_idx = torch.nonzero(ok, as_tuple=False).view(-1)
                            batch_ok = res_batch[rr_atom[ok_idx]] == b
                            ok2 = torch.zeros_like(ok)
                            ok2[ok_idx] = batch_ok
                            ok = ok2
                        if bool(ok.any()):
                            dd_atom = d_la[al[ok], aa[ok]]
                            ll = torch.cat([ll, li[al[ok]]], dim=0)
                            rr = torch.cat([rr, rr_atom[ok]], dim=0)
                            dd = torch.cat([dd, dd_atom], dim=0)
                            role_atom = torch.where(dd_atom <= float(cfg.contact_radius), torch.full_like(dd_atom, _EDGE_ROLE_CORE, dtype=torch.long), torch.full_like(dd_atom, _EDGE_ROLE_SHELL, dtype=torch.long))
                            role = torch.cat([role, role_atom.to(device=device)], dim=0)
                            select_aux["raw_atom_shell_edge_n"][b] += dd_atom.numel()

                    def _append_atom_source(mask: torch.Tensor, max_edges: int, raw_key: str) -> None:
                        nonlocal ll, rr, dd, role
                        if not torch.is_tensor(mask) or int(mask.numel()) == 0:
                            return
                        al2, aa2 = torch.nonzero(mask, as_tuple=True)
                        if al2.numel() == 0:
                            return
                        flat_atom2 = pa[aa2]
                        rr2 = atom_res_all[flat_atom2]
                        ok = (rr2 >= 0) & (rr2 < int(candidate_res_pos.shape[0]))
                        if bool(ok.any()):
                            ok_idx = torch.nonzero(ok, as_tuple=False).view(-1)
                            batch_ok = res_batch[rr2[ok_idx]] == b
                            ok2 = torch.zeros_like(ok)
                            ok2[ok_idx] = batch_ok
                            ok = ok2
                        if not bool(ok.any()):
                            return
                        al2 = al2[ok]
                        aa2 = aa2[ok]
                        rr2 = rr2[ok]
                        dd2 = d_la[al2, aa2]
                        if int(max_edges) > 0 and int(dd2.numel()) > int(max_edges):
                            keep = torch.topk(-dd2, k=int(max_edges), largest=True).indices
                            al2 = al2[keep]
                            rr2 = rr2[keep]
                            dd2 = dd2[keep]
                        ll2 = li[al2]
                        role2 = torch.where(
                            dd2 <= float(cfg.contact_radius),
                            torch.full_like(ll2, _EDGE_ROLE_CORE),
                            torch.full_like(ll2, _EDGE_ROLE_SHELL),
                        )
                        ll = torch.cat([ll, ll2], dim=0)
                        rr = torch.cat([rr, rr2], dim=0)
                        dd = torch.cat([dd, dd2], dim=0)
                        role = torch.cat([role, role2], dim=0)
                        select_aux[raw_key][b] += dd2.numel()

                    if bool(cfg.chem_source_enable):
                        if prot_donor_all is not None and prot_acceptor_all is not None:
                            lig_d = lig_d_all[li] if lig_d_all is not None else torch.zeros((li.numel(),), device=device, dtype=torch.bool)
                            lig_a = lig_a_all[li] if lig_a_all is not None else torch.zeros((li.numel(),), device=device, dtype=torch.bool)
                            pa_d = prot_donor_all[pa]
                            pa_a = prot_acceptor_all[pa]
                            da_mask = ((lig_d[:, None] & pa_a[None, :]) | (lig_a[:, None] & pa_d[None, :])) & (d_la <= float(cfg.donor_acceptor_radius))
                            _append_atom_source(da_mask, int(cfg.max_donor_acceptor_edges), "raw_donor_acceptor_edge_n")

                        if lig_q_all is not None and prot_charge_all is not None:
                            lig_q = lig_q_all[li]
                            pa_q = prot_charge_all[pa]
                            charge_mask = (
                                ((lig_q > 0.25)[:, None] & (pa_q < -0.25)[None, :])
                                | ((lig_q < -0.25)[:, None] & (pa_q > 0.25)[None, :])
                            ) & (d_la <= float(cfg.charge_source_radius))
                            _append_atom_source(charge_mask, int(cfg.max_charge_edges), "raw_charge_edge_n")

                        if prot_carbon_like_all is not None:
                            lig_ar = lig_ar_all[li] if lig_ar_all is not None else torch.zeros((li.numel(),), device=device, dtype=torch.bool)
                            lig_hy = lig_hy_all[li] if lig_hy_all is not None else torch.zeros((li.numel(),), device=device, dtype=torch.bool)
                            pa_carbon = prot_carbon_like_all[pa]
                            pa_sidechain = prot_sidechain_all[pa] if prot_sidechain_all is not None else torch.ones_like(pa_carbon)
                            aromatic_mask = (lig_ar[:, None] | lig_hy[:, None]) & pa_carbon[None, :] & pa_sidechain[None, :] & (d_la <= float(cfg.aromatic_source_radius))
                            _append_atom_source(aromatic_mask, int(cfg.max_aromatic_edges), "raw_aromatic_edge_n")

                        if prot_metal_like_all is not None:
                            lig_d = lig_d_all[li] if lig_d_all is not None else torch.zeros((li.numel(),), device=device, dtype=torch.bool)
                            lig_a = lig_a_all[li] if lig_a_all is not None else torch.zeros((li.numel(),), device=device, dtype=torch.bool)
                            lig_q = lig_q_all[li] if lig_q_all is not None else torch.zeros((li.numel(),), device=device)
                            pa_special = prot_metal_like_all[pa]
                            special_mask = (lig_d | lig_a | (lig_q.abs() > 0.20))[:, None] & pa_special[None, :] & (d_la <= float(cfg.special_source_radius))
                            _append_atom_source(special_mask, int(cfg.max_special_edges), "raw_special_edge_n")

            if route.numel() == int(res_batch.numel()) and int(cfg.pocket_top_res) > 0:
                rb = route[ri]
                k = min(int(cfg.pocket_top_res), int(ri.numel()))
                top_res = ri[torch.topk(rb, k=k, largest=True).indices]
                lp = candidate_lig_pos[li].to(torch.float32)
                rp = candidate_res_pos[top_res].to(torch.float32)
                d_pr = torch.cdist(lp, rp)
                grid_l = li.repeat_interleave(k)
                grid_r = top_res.repeat(int(li.numel()))
                grid_d = d_pr.reshape(-1)
                grid_role = torch.where(grid_d <= float(cfg.pair_radius), torch.full_like(grid_l, _EDGE_ROLE_STATIC), torch.full_like(grid_l, _EDGE_ROLE_FAR))
                ll = torch.cat([ll, grid_l], dim=0)
                rr = torch.cat([rr, grid_r], dim=0)
                dd = torch.cat([dd, grid_d], dim=0)
                role = torch.cat([role, grid_role], dim=0)

            sm = torch.zeros((int(static_l.numel()),), device=device, dtype=torch.bool)
            if static_l.numel() > 0:
                sm = atom_batch[static_l] == b
            if bool(sm.any()):
                ll_static = static_l[sm]
                rr_static = static_r[sm]
                dd_static = (candidate_lig_pos[ll_static].to(torch.float32) - candidate_res_pos[rr_static].to(torch.float32)).norm(dim=-1)
                contact_static = static_contact_source
                contact_static = contact_static[sm] if contact_static.numel() == static_l.numel() else torch.zeros_like(dd_static)
                nci_static = static_prior.nci_logits.to(device=device, dtype=torch.float32)
                nci_available = bool(getattr(static_prior, "nci_available", True))
                if nci_available and nci_static.ndim == 2 and int(nci_static.shape[0]) == int(static_l.numel()):
                    nci_score = static_nci_probability(nci_static[sm], available=True)
                else:
                    nci_score = torch.zeros_like(dd_static)
                rscore = route[rr_static] if route.numel() == int(res_batch.numel()) else torch.zeros_like(dd_static)
                static_score = 2.0 * torch.sigmoid(contact_static) + nci_score + 0.10 * rscore - 0.03 * dd_static
                near = dd_static <= float(cfg.pair_radius)
                if bool(near.any()) and int(cfg.static_top_edges) > 0:
                    idx = torch.nonzero(near, as_tuple=False).view(-1)
                    if idx.numel() > int(cfg.static_top_edges):
                        idx = idx[torch.topk(static_score[idx], k=int(cfg.static_top_edges), largest=True).indices]
                    ll = torch.cat([ll, ll_static[idx]], dim=0)
                    rr = torch.cat([rr, rr_static[idx]], dim=0)
                    dd = torch.cat([dd, dd_static[idx]], dim=0)
                    role = torch.cat([role, torch.full_like(ll_static[idx], _EDGE_ROLE_STATIC)], dim=0)
                far = dd_static > float(cfg.pair_radius)
                if bool(far.any()) and int(cfg.far_context_edges) > 0:
                    idx = torch.nonzero(far, as_tuple=False).view(-1)
                    if idx.numel() > int(cfg.far_context_edges):
                        idx = idx[torch.topk(static_score[idx], k=int(cfg.far_context_edges), largest=True).indices]
                    ll = torch.cat([ll, ll_static[idx]], dim=0)
                    rr = torch.cat([rr, rr_static[idx]], dim=0)
                    dd = torch.cat([dd, dd_static[idx]], dim=0)
                    # Static-prior-high but terminal-geometry-far edges are the
                    # useful hard negatives for a terminal scorer: they teach
                    # the readout not to trust apo/seed prior alone.
                    role = torch.cat([role, torch.full_like(ll_static[idx], _EDGE_ROLE_HARDNEG)], dim=0)

            select_aux["raw_core_edge_n"][b] = (role == _EDGE_ROLE_CORE).to(candidate_lig_pos.dtype).sum()
            select_aux["raw_shell_edge_n"][b] = (role == _EDGE_ROLE_SHELL).to(candidate_lig_pos.dtype).sum()
            select_aux["raw_static_edge_n"][b] = (role == _EDGE_ROLE_STATIC).to(candidate_lig_pos.dtype).sum()
            select_aux["raw_hardneg_edge_n"][b] = (role == _EDGE_ROLE_HARDNEG).to(candidate_lig_pos.dtype).sum()
            select_aux["raw_far_edge_n"][b] = (role == _EDGE_ROLE_FAR).to(candidate_lig_pos.dtype).sum()
            key = ll.to(torch.long) * int(candidate_res_pos.shape[0]) + rr.to(torch.long)
            uniq, inv = torch.unique(key, sorted=False, return_inverse=True)
            priority = (
                120.0 * (role == _EDGE_ROLE_CORE).to(dd.dtype)
                + 90.0 * (role == _EDGE_ROLE_SHELL).to(dd.dtype)
                + 70.0 * (role == _EDGE_ROLE_HARDNEG).to(dd.dtype)
                + 55.0 * (role == _EDGE_ROLE_STATIC).to(dd.dtype)
                + 10.0 * (role == _EDGE_ROLE_FAR).to(dd.dtype)
                - 0.05 * dd
            )
            best = priority.new_full((int(uniq.numel()),), -1.0e9)
            best.scatter_reduce_(0, inv, priority, reduce="amax", include_self=True)
            keep_mask = priority >= best[inv] - 1e-6
            candidates = torch.nonzero(keep_mask, as_tuple=False).view(-1)
            first = torch.full((uniq.numel(),), int(key.numel()), device=device, dtype=torch.long)
            first.scatter_reduce_(0, inv[candidates], candidates, reduce="amin", include_self=True)
            first = first[first < int(key.numel())]
            ll, rr, dd, role = ll[first], rr[first], dd[first], role[first]
            select_aux["dedup_core_edge_n"][b] = (role == _EDGE_ROLE_CORE).to(candidate_lig_pos.dtype).sum()
            select_aux["dedup_shell_edge_n"][b] = (role == _EDGE_ROLE_SHELL).to(candidate_lig_pos.dtype).sum()
            select_aux["dedup_static_edge_n"][b] = (role == _EDGE_ROLE_STATIC).to(candidate_lig_pos.dtype).sum()
            select_aux["dedup_hardneg_edge_n"][b] = (role == _EDGE_ROLE_HARDNEG).to(candidate_lig_pos.dtype).sum()
            select_aux["dedup_far_edge_n"][b] = (role == _EDGE_ROLE_FAR).to(candidate_lig_pos.dtype).sum()
            select_aux["prequota_edge_n"][b] = dd.numel()
            rscore = route[rr] if route.numel() == int(res_batch.numel()) else torch.zeros_like(dd)
            score = (
                25.0 * (role == _EDGE_ROLE_CORE).to(dd.dtype)
                + 16.0 * (role == _EDGE_ROLE_SHELL).to(dd.dtype)
                + 14.0 * (role == _EDGE_ROLE_HARDNEG).to(dd.dtype)
                + 12.0 * (role == _EDGE_ROLE_STATIC).to(dd.dtype)
                + 3.0 * (role == _EDGE_ROLE_FAR).to(dd.dtype)
                + 10.0 * (dd <= float(cfg.contact_radius)).to(dd.dtype)
                + 0.15 * rscore
                - 0.04 * dd
            )
            ll, rr, dd, role = self._apply_role_quota(ll, rr, dd, role, score)
            select_aux["final_edge_n"][b] = dd.numel()
            edge_lig_all.append(ll)
            edge_res_all.append(rr)
            edge_dist_all.append(dd)
            edge_role_all.append(role)

        if not edge_lig_all:
            z = torch.zeros((0,), device=device, dtype=torch.long)
            return z, z, candidate_lig_pos.new_zeros((0,)), z, select_aux
        return torch.cat(edge_lig_all, 0), torch.cat(edge_res_all, 0), torch.cat(edge_dist_all, 0), torch.cat(edge_role_all, 0), select_aux

    def _raw_geometry_audit(
        self,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        *,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = candidate_lig_pos.device
        n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        out = {
            "raw_lig_res_min_dist": candidate_lig_pos.new_full((n_batch,), float(self.cfg.geom_dmax)),
            "raw_lig_res_contact4p5_pair_count": candidate_lig_pos.new_zeros((n_batch,)),
            "raw_lig_prot_atom_min_dist": candidate_lig_pos.new_full((n_batch,), float(self.cfg.geom_dmax)),
            "raw_lig_prot_atom_contact4p5_pair_count": candidate_lig_pos.new_zeros((n_batch,)),
        }
        for b in range(n_batch):
            li = torch.nonzero(atom_batch.to(device=device) == b, as_tuple=False).view(-1)
            ri = torch.nonzero(res_batch.to(device=device) == b, as_tuple=False).view(-1)
            if li.numel() and ri.numel():
                d_lr = torch.cdist(candidate_lig_pos[li].to(torch.float32), candidate_res_pos[ri].to(torch.float32))
                out["raw_lig_res_min_dist"][b] = d_lr.min().to(candidate_lig_pos.dtype)
                out["raw_lig_res_contact4p5_pair_count"][b] = (d_lr < 4.5).sum().to(candidate_lig_pos.dtype)
            if not (torch.is_tensor(candidate_prot_atom_pos) and torch.is_tensor(prot_atom_res_index) and int(candidate_prot_atom_pos.numel()) > 0):
                continue
            atom_pos = candidate_prot_atom_pos.to(device=device, dtype=torch.float32)
            atom_res = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
            if int(atom_res.numel()) != int(atom_pos.shape[0]):
                continue
            valid = atom_res >= 0
            if torch.is_tensor(prot_atom_valid) and int(prot_atom_valid.numel()) == int(atom_res.numel()):
                valid = valid & prot_atom_valid.to(device=device).view(-1).bool()
            if torch.is_tensor(prot_atom_batch) and int(prot_atom_batch.numel()) == int(atom_res.numel()):
                pa = torch.nonzero(valid & (prot_atom_batch.to(device=device, dtype=torch.long).view(-1) == b), as_tuple=False).view(-1)
            else:
                in_res = (atom_res >= 0) & (atom_res < int(res_batch.numel()))
                atom_b = torch.full_like(atom_res, -1)
                if bool(in_res.any()):
                    atom_b[in_res] = res_batch.to(device=device, dtype=torch.long)[atom_res[in_res]]
                pa = torch.nonzero(valid & (atom_b == b), as_tuple=False).view(-1)
            if li.numel() and pa.numel():
                d_la = torch.cdist(candidate_lig_pos[li].to(torch.float32), atom_pos[pa])
                out["raw_lig_prot_atom_min_dist"][b] = d_la.min().to(candidate_lig_pos.dtype)
                out["raw_lig_prot_atom_contact4p5_pair_count"][b] = (d_la < 4.5).sum().to(candidate_lig_pos.dtype)
        return out

    def forward(
        self,
        *,
        static_prior: StaticApoLigandPriorOutput,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        prot_atom_feat: Optional[torch.Tensor] = None,
        prot_atom_is_sidechain: Optional[torch.Tensor] = None,
        prot_atom_is_backbone: Optional[torch.Tensor] = None,
        lig_partial_charge: Optional[torch.Tensor] = None,
        lig_is_hbond_donor: Optional[torch.Tensor] = None,
        lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        lig_is_aromatic: Optional[torch.Tensor] = None,
        lig_is_hydrophobe: Optional[torch.Tensor] = None,
        label_lig_atom_index: Optional[torch.Tensor] = None,
        label_res_index: Optional[torch.Tensor] = None,
        label_type_mask: Optional[torch.Tensor] = None,
        label_pair_valid_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        device = candidate_lig_pos.device
        nci_available = bool(getattr(static_prior, "nci_available", True))
        atom_batch = atom_batch.to(device=device, dtype=torch.long)
        res_batch = res_batch.to(device=device, dtype=torch.long)
        candidate_res_pos = candidate_res_pos.to(device=device, dtype=candidate_lig_pos.dtype)
        n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        raw_geom_aux: Dict[str, torch.Tensor] = {}
        if return_aux:
            raw_geom_aux = self._raw_geometry_audit(
                candidate_lig_pos,
                candidate_res_pos,
                atom_batch,
                res_batch,
                candidate_prot_atom_pos=candidate_prot_atom_pos,
                prot_atom_res_index=prot_atom_res_index,
                prot_atom_batch=prot_atom_batch,
                prot_atom_valid=prot_atom_valid,
            )
        lig = self.lig_adapter(static_prior.s_lig.to(device=device, dtype=candidate_lig_pos.dtype))
        res = self.res_adapter(static_prior.s_res.to(device=device, dtype=candidate_lig_pos.dtype))
        edge_lig, edge_res, edge_dist, edge_role, select_aux = self._select_edges(
            static_prior,
            candidate_lig_pos,
            candidate_res_pos,
            atom_batch,
            res_batch,
            candidate_prot_atom_pos=candidate_prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            prot_atom_valid=prot_atom_valid,
            prot_atom_feat=prot_atom_feat,
            prot_atom_is_sidechain=prot_atom_is_sidechain,
            lig_partial_charge=lig_partial_charge,
            lig_is_hbond_donor=lig_is_hbond_donor,
            lig_is_hbond_acceptor=lig_is_hbond_acceptor,
            lig_is_aromatic=lig_is_aromatic,
            lig_is_hydrophobe=lig_is_hydrophobe,
            label_lig_atom_index=label_lig_atom_index,
            label_res_index=label_res_index,
            label_type_mask=label_type_mask,
            label_pair_valid_mask=label_pair_valid_mask,
        )
        E = int(edge_lig.numel())
        n_res_total = int(candidate_res_pos.shape[0])
        Zs = int(self.cfg.static_pair_hidden)
        z_static, static_matched = self._edge_lookup(
            edge_lig,
            edge_res,
            static_prior.edge_lig_index.to(device=device, dtype=torch.long),
            static_prior.edge_res_index.to(device=device, dtype=torch.long),
            static_prior.z_lr.to(device=device, dtype=candidate_lig_pos.dtype),
            n_res_total=n_res_total,
        )
        if z_static.shape[-1] != Zs:
            z_static = candidate_lig_pos.new_zeros((E, Zs))
        z_static = _finite(z_static)
        global_l = getattr(static_prior, "global_edge_lig_index", None)
        global_r = getattr(static_prior, "global_edge_res_index", None)
        global_contact = getattr(static_prior, "global_contact_logits", None)
        global_distance = getattr(static_prior, "global_legacy_distance_logits", None)
        global_uncertainty = getattr(static_prior, "global_uncertainty_logits", None)
        use_global_views = (
            torch.is_tensor(global_l)
            and torch.is_tensor(global_r)
            and torch.is_tensor(global_contact)
            and torch.is_tensor(global_distance)
            and torch.is_tensor(global_uncertainty)
            and int(global_l.numel()) == int(global_r.numel())
            and int(global_l.numel()) == int(global_contact.numel())
            and int(global_l.numel()) == int(global_distance.shape[0])
            and int(global_l.numel()) == int(global_uncertainty.numel())
        )
        prior_l = global_l.to(device) if use_global_views else static_prior.edge_lig_index.to(device)
        prior_r = global_r.to(device) if use_global_views else static_prior.edge_res_index.to(device)
        contact_source = global_contact if use_global_views else static_prior.contact_logits
        distance_source = global_distance if use_global_views else static_prior.distance_logits
        uncertainty_source = global_uncertainty if use_global_views else static_prior.uncertainty_logits
        contact, _ = self._edge_lookup(edge_lig, edge_res, prior_l, prior_r, contact_source.to(device).view(-1, 1), n_res_total=n_res_total)
        dist_logits, _ = self._edge_lookup(edge_lig, edge_res, prior_l, prior_r, distance_source.to(device), n_res_total=n_res_total)
        if nci_available:
            nci_logits, _ = self._edge_lookup(
                edge_lig,
                edge_res,
                static_prior.edge_lig_index.to(device),
                static_prior.edge_res_index.to(device),
                static_prior.nci_logits.to(device),
                n_res_total=n_res_total,
            )
        else:
            nci_logits = candidate_lig_pos.new_zeros((E, int(self.cfg.nci_type_count)))
        if nci_logits.ndim != 2 or int(nci_logits.shape[-1]) != int(self.cfg.nci_type_count):
            nci_logits = candidate_lig_pos.new_zeros((E, int(self.cfg.nci_type_count)))
        uncert, _ = self._edge_lookup(edge_lig, edge_res, prior_l, prior_r, uncertainty_source.to(device).view(-1, 1), n_res_total=n_res_total)
        contact = _finite(contact, clip=50.0)
        dist_logits = _finite(dist_logits, clip=50.0)
        nci_logits = _finite(nci_logits, clip=50.0)
        uncert = _finite(uncert, clip=50.0)
        route_res = static_prior.route_logits_res.to(device=device, dtype=torch.float32).view(-1)
        route_edge = route_res[edge_res].view(-1, 1) if route_res.numel() == int(static_prior.s_res.shape[0]) and E else contact.new_zeros((E, 1))
        chi_rel = static_prior.chi_relevance_logits.to(device=device, dtype=torch.float32).view(-1)
        res_rel = static_prior.resframe_relevance_logits.to(device=device, dtype=torch.float32).view(-1)
        chi_edge = chi_rel[edge_res].view(-1, 1) if chi_rel.numel() == int(static_prior.s_res.shape[0]) and E else contact.new_zeros((E, 1))
        res_edge = res_rel[edge_res].view(-1, 1) if res_rel.numel() == int(static_prior.s_res.shape[0]) and E else contact.new_zeros((E, 1))
        route_edge = _finite(route_edge, clip=50.0)
        chi_edge = _finite(chi_edge, clip=50.0)
        res_edge = _finite(res_edge, clip=50.0)
        prior = torch.cat([contact, dist_logits, nci_logits, uncert, route_edge, torch.sigmoid(route_edge), chi_edge, res_edge], dim=-1).to(dtype=candidate_lig_pos.dtype)
        prior = _finite(prior)
        lig_chem = self._ligand_chem_features(
            int(candidate_lig_pos.shape[0]),
            candidate_lig_pos,
            lig_partial_charge=lig_partial_charge,
            lig_is_hbond_donor=lig_is_hbond_donor,
            lig_is_hbond_acceptor=lig_is_hbond_acceptor,
            lig_is_aromatic=lig_is_aromatic,
            lig_is_hydrophobe=lig_is_hydrophobe,
        )
        edge_lig_chem = lig_chem[edge_lig] if E else candidate_lig_pos.new_zeros((0, _LIG_CHEM_DIM))
        nci_probability = static_nci_probability(nci_logits, available=bool(nci_available and E))
        edge_prior_summary = torch.stack([
            torch.sigmoid(contact.view(-1).to(torch.float32)),
            torch.softmax(dist_logits.to(torch.float32), dim=-1).amax(dim=-1) if dist_logits.ndim == 2 and E else edge_dist.new_zeros((E,)),
            nci_probability,
            torch.sigmoid(-uncert.view(-1).to(torch.float32)),
        ], dim=-1).to(dtype=candidate_lig_pos.dtype) if E else candidate_lig_pos.new_zeros((0, 4))
        atom_stats, site_scalar, site_vector = self.atom_site(
            edge_lig,
            edge_res,
            candidate_lig_pos,
            candidate_res_pos,
            edge_prior_summary=edge_prior_summary,
            lig_chem=lig_chem,
            candidate_prot_atom_pos=candidate_prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_valid=prot_atom_valid,
            prot_atom_feat=prot_atom_feat,
            prot_atom_is_sidechain=prot_atom_is_sidechain,
            prot_atom_is_backbone=prot_atom_is_backbone,
        )
        atom_stats = _finite(atom_stats)
        site_scalar = _finite(site_scalar)
        site_vector = _finite(site_vector)
        base_geom = torch.stack([
            edge_dist,
            (edge_dist < 2.0).to(edge_dist.dtype),
            (edge_dist < 3.5).to(edge_dist.dtype),
            (edge_dist < 4.5).to(edge_dist.dtype),
            (edge_dist < 6.0).to(edge_dist.dtype),
            (edge_dist < 8.0).to(edge_dist.dtype),
            (edge_dist < 10.0).to(edge_dist.dtype),
            torch.sigmoid(contact.view(-1).to(edge_dist.dtype)),
            static_matched.to(edge_dist.dtype),
        ], dim=-1).to(dtype=candidate_lig_pos.dtype) if E else candidate_lig_pos.new_zeros((0, _BASE_GEOM_EXTRA_DIM))
        geom = torch.cat([
            _rbf(edge_dist, n=int(self.cfg.geom_rbf_n), dmax=float(self.cfg.geom_dmax)).to(dtype=candidate_lig_pos.dtype),
            base_geom,
            atom_stats.to(dtype=candidate_lig_pos.dtype),
            edge_lig_chem.to(dtype=candidate_lig_pos.dtype),
        ], dim=-1)
        geom = _finite(geom)
        pair_s = self.static_pair_adapter(torch.cat([z_static, prior, lig[edge_lig], res[edge_res]], dim=-1)) if E else candidate_lig_pos.new_zeros((0, int(self.cfg.pair_dim)))
        pair_s = pair_s + self.geom_pair_adapter(geom) if E else pair_s
        if E:
            pair_s = pair_s + self.edge_role_emb(edge_role.clamp(0, int(self.cfg.edge_role_count) - 1).to(torch.long)).to(dtype=pair_s.dtype)
            v_norm_init = site_vector.to(torch.float32).square().sum(dim=-1).clamp_min(1e-12).sqrt().to(dtype=pair_s.dtype)
            pair_s = pair_s + self.atom_site_scale * self.atom_site_pair_proj(torch.cat([site_scalar, v_norm_init], dim=-1))
        rel = candidate_res_pos[edge_res].to(torch.float32) - candidate_lig_pos[edge_lig].to(torch.float32) if E else candidate_lig_pos.new_zeros((0, 3))
        rel_dir = F.normalize(rel, dim=-1, eps=1e-6)
        pair_v = site_vector.to(dtype=candidate_lig_pos.dtype) + self.vector_init_scale * rel_dir.unsqueeze(1).expand(-1, int(self.cfg.atom_site_vector_channels), -1).to(dtype=candidate_lig_pos.dtype) if E else candidate_lig_pos.new_zeros((0, int(self.cfg.atom_site_vector_channels), 3))
        raw_gate = torch.sigmoid(self.edge_update_gate(torch.cat([prior, geom], dim=-1))).view(-1) if E else edge_dist
        atom_min = atom_stats[:, 0].to(edge_dist.dtype) if E else edge_dist
        gate_dist = torch.minimum(edge_dist, torch.where(atom_stats[:, 10].to(edge_dist.dtype) > 0, atom_min, edge_dist)) if E else edge_dist
        role_weight = torch.ones_like(edge_dist)
        role_weight = torch.where(edge_role == _EDGE_ROLE_CORE, role_weight.new_full(role_weight.shape, 1.00), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_SHELL, role_weight.new_full(role_weight.shape, 0.85), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_STATIC, role_weight.new_full(role_weight.shape, 0.65), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_HARDNEG, role_weight.new_full(role_weight.shape, 0.80), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_FAR, role_weight.new_full(role_weight.shape, 0.30), role_weight)
        edge_gate = raw_gate * (0.20 + 0.80 * torch.exp(-gate_dist.clamp_min(0.0) / 6.0)) * role_weight if E else edge_dist
        for block in self.blocks:
            lig, res, pair_s, pair_v = block(lig, res, pair_s, pair_v, edge_lig, edge_res, rel_dir, edge_gate=edge_gate)
            lig = _finite(lig)
            res = _finite(res)
            pair_s = _finite(pair_s)
            pair_v = _finite(pair_v)
        v_norm = pair_v.to(torch.float32).square().sum(dim=-1).clamp_min(1e-12).sqrt().to(dtype=pair_s.dtype) if E else candidate_lig_pos.new_zeros((0, int(self.cfg.atom_site_vector_channels)))
        raw_edge_final = torch.cat([pair_s, prior, geom, v_norm], dim=-1) if E else candidate_lig_pos.new_zeros((0, self.edge_final_dim))
        if self.training:
            if raw_edge_final.numel():
                raw_edge_finite = torch.isfinite(raw_edge_final)
                if not bool(raw_edge_finite.all()):
                    bad = int((~raw_edge_finite).sum().detach().cpu().item())
                    nan = int(torch.isnan(raw_edge_final).sum().detach().cpu().item())
                    inf = int(torch.isinf(raw_edge_final).sum().detach().cpu().item())
                    finite_absmax = (
                        float(raw_edge_final[raw_edge_finite].detach().to(torch.float32).abs().max().cpu().item())
                        if bool(raw_edge_finite.any())
                        else float("nan")
                    )
                    raise RuntimeError(
                        f"[NCI_EDGE_FINAL_NONFINITE] nonfinite={bad} nan={nan} "
                        f"inf={inf} finite_absmax={finite_absmax}"
                    )
            edge_final = raw_edge_final.clamp(-100.0, 100.0)
        else:
            edge_final = _finite(raw_edge_final).clamp(-100.0, 100.0)
        edge_final_head = self.edge_final_norm(edge_final.to(torch.float32))
        lig_head = self.lig_site_norm(lig.to(torch.float32))
        res_head = self.res_site_norm(res.to(torch.float32))
        raw_exist = self.exist_head(edge_final_head).view(-1)
        raw_typ = self.type_head(edge_final_head)
        raw_geom_pred = self.geom_head(edge_final_head)
        raw_lig_site = self.ligand_site_type_head(lig_head)
        raw_res_site = self.residue_site_type_head(res_head)
        if self.training:
            exist = _training_checked_logits("NCI_RAW_EXIST_NONFINITE", raw_exist, clip=50.0)
            typ = _training_checked_logits("NCI_RAW_TYPE_NONFINITE", raw_typ, clip=50.0)
            geom_pred = _training_checked_logits("NCI_RAW_GEOM_NONFINITE", raw_geom_pred, clip=1.0e4)
            lig_site_logits = _training_checked_logits("NCI_RAW_LIG_SITE_NONFINITE", raw_lig_site, clip=50.0)
            res_site_logits = _training_checked_logits("NCI_RAW_RES_SITE_NONFINITE", raw_res_site, clip=50.0)
        else:
            exist = _finite(raw_exist, clip=50.0).clamp(-50.0, 50.0)
            typ = _finite(raw_typ, clip=50.0).clamp(-50.0, 50.0)
            geom_pred = _finite(raw_geom_pred).clamp(-1.0e4, 1.0e4)
            lig_site_logits = _finite(raw_lig_site, clip=50.0).clamp(-50.0, 50.0)
            res_site_logits = _finite(raw_res_site, clip=50.0).clamp(-50.0, 50.0)
        out: Dict[str, torch.Tensor] = {
            "edge_lig_atom_index": edge_lig,
            "edge_res_index": edge_res,
            "edge_role": edge_role,
            "edge_dist": edge_dist,
            "edge_static_matched": static_matched,
            "interaction_exist_logit": exist,
            "interaction_type_logits": typ,
            "interaction_geom_pred": geom_pred,
            "ligand_site_type_logits": lig_site_logits,
            "residue_site_type_logits": res_site_logits,
        }
        if return_aux:
            edge_batch = atom_batch[edge_lig] if E else torch.zeros((0,), device=device, dtype=torch.long)
            count = candidate_lig_pos.new_zeros((n_batch,))
            if E:
                count.index_add_(0, edge_batch, torch.ones_like(edge_dist))
            batch_mean = lambda x: scatter_mean(x.view(-1, 1), edge_batch, n_batch).view(-1) if E else candidate_lig_pos.new_zeros((n_batch,))
            raw_exist_finite = float(torch.isfinite(raw_exist).all().detach().cpu().item()) if raw_exist.numel() else 1.0
            raw_type_finite = float(torch.isfinite(raw_typ).all().detach().cpu().item()) if raw_typ.numel() else 1.0
            raw_geom_pred_finite = float(torch.isfinite(raw_geom_pred).all().detach().cpu().item()) if raw_geom_pred.numel() else 1.0
            raw_lig_site_finite = float(torch.isfinite(raw_lig_site).all().detach().cpu().item()) if raw_lig_site.numel() else 1.0
            raw_res_site_finite = float(torch.isfinite(raw_res_site).all().detach().cpu().item()) if raw_res_site.numel() else 1.0
            edge_final_finite = float(torch.isfinite(edge_final).all().detach().cpu().item()) if edge_final.numel() else 1.0
            raw_edge_final_finite = float(torch.isfinite(raw_edge_final).all().detach().cpu().item()) if raw_edge_final.numel() else 1.0
            raw_exist_absmax = raw_exist.detach().to(torch.float32).abs().max() if raw_exist.numel() else candidate_lig_pos.new_zeros(())
            raw_type_absmax = raw_typ.detach().to(torch.float32).abs().max() if raw_typ.numel() else candidate_lig_pos.new_zeros(())
            raw_geom_pred_absmax = raw_geom_pred.detach().to(torch.float32).abs().max() if raw_geom_pred.numel() else candidate_lig_pos.new_zeros(())
            edge_final_absmax = edge_final.detach().to(torch.float32).abs().max() if edge_final.numel() else candidate_lig_pos.new_zeros(())
            raw_edge_final_absmax = raw_edge_final.detach().to(torch.float32).abs().max() if raw_edge_final.numel() else candidate_lig_pos.new_zeros(())
            edge_final_head_absmax = edge_final_head.detach().to(torch.float32).abs().max() if edge_final_head.numel() else candidate_lig_pos.new_zeros(())
            aux = {
                "n_edges": count.detach(),
                "raw_exist_finite": candidate_lig_pos.new_full((n_batch,), raw_exist_finite).detach(),
                "raw_type_finite": candidate_lig_pos.new_full((n_batch,), raw_type_finite).detach(),
                "raw_geom_pred_finite": candidate_lig_pos.new_full((n_batch,), raw_geom_pred_finite).detach(),
                "raw_lig_site_finite": candidate_lig_pos.new_full((n_batch,), raw_lig_site_finite).detach(),
                "raw_res_site_finite": candidate_lig_pos.new_full((n_batch,), raw_res_site_finite).detach(),
                "edge_final_finite": candidate_lig_pos.new_full((n_batch,), edge_final_finite).detach(),
                "raw_edge_final_finite": candidate_lig_pos.new_full((n_batch,), raw_edge_final_finite).detach(),
                "raw_exist_absmax": candidate_lig_pos.new_full((n_batch,), float(raw_exist_absmax.detach().cpu().item())).detach(),
                "raw_type_absmax": candidate_lig_pos.new_full((n_batch,), float(raw_type_absmax.detach().cpu().item())).detach(),
                "raw_geom_pred_absmax": candidate_lig_pos.new_full((n_batch,), float(raw_geom_pred_absmax.detach().cpu().item())).detach(),
                "edge_final_absmax": candidate_lig_pos.new_full((n_batch,), float(edge_final_absmax.detach().cpu().item())).detach(),
                "raw_edge_final_absmax": candidate_lig_pos.new_full((n_batch,), float(raw_edge_final_absmax.detach().cpu().item())).detach(),
                "edge_final_head_absmax": candidate_lig_pos.new_full((n_batch,), float(edge_final_head_absmax.detach().cpu().item())).detach(),
                "core_edge_frac": (scatter_sum((edge_role == _EDGE_ROLE_CORE).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1) / count.clamp_min(1.0)).detach() if E else count,
                "shell_edge_frac": (scatter_sum((edge_role == _EDGE_ROLE_SHELL).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1) / count.clamp_min(1.0)).detach() if E else count,
                "static_edge_frac": (scatter_sum((edge_role == _EDGE_ROLE_STATIC).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1) / count.clamp_min(1.0)).detach() if E else count,
                "static_global_view_used": candidate_lig_pos.new_full((n_batch,), float(use_global_views)).detach(),
                "static_nci_available": candidate_lig_pos.new_full((n_batch,), float(nci_available)).detach(),
                "hardneg_edge_frac": (scatter_sum((edge_role == _EDGE_ROLE_HARDNEG).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1) / count.clamp_min(1.0)).detach() if E else count,
                "far_edge_frac": (scatter_sum((edge_role == _EDGE_ROLE_FAR).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1) / count.clamp_min(1.0)).detach() if E else count,
                "atom_context_valid_frac": batch_mean(atom_stats[:, 10].to(edge_dist.dtype)).detach() if E else count,
                "local_vector_norm": batch_mean(v_norm.norm(dim=-1).to(edge_dist.dtype)).detach() if E else count,
                "res_edge_dist_mean": batch_mean(edge_dist).detach() if E else count,
                "res_edge_contact_frac_4p5": batch_mean((edge_dist < 4.5).to(edge_dist.dtype)).detach() if E else count,
                "atom_contact_frac_4p5": batch_mean(atom_stats[:, 6].to(edge_dist.dtype)).detach() if E else count,
                "protein_atom_feat_used": candidate_lig_pos.new_full((n_batch,), float(bool(torch.is_tensor(prot_atom_feat) and torch.is_tensor(candidate_prot_atom_pos) and prot_atom_feat.ndim >= 2 and int(prot_atom_feat.shape[0]) == int(candidate_prot_atom_pos.shape[0])))).detach(),
                "sidechain_flag_used": candidate_lig_pos.new_full((n_batch,), float(bool(torch.is_tensor(prot_atom_is_sidechain) and torch.is_tensor(candidate_prot_atom_pos) and int(prot_atom_is_sidechain.numel()) == int(candidate_prot_atom_pos.shape[0])))).detach(),
                "backbone_flag_used": candidate_lig_pos.new_full((n_batch,), float(bool(torch.is_tensor(prot_atom_is_backbone) and torch.is_tensor(candidate_prot_atom_pos) and int(prot_atom_is_backbone.numel()) == int(candidate_prot_atom_pos.shape[0])))).detach(),
                "ligand_chem_used": scatter_mean((lig_chem.abs().sum(dim=-1) > 0).to(candidate_lig_pos.dtype).view(-1, 1), atom_batch, n_batch).view(-1).detach(),
            }
            aux.update({k: v.detach() for k, v in raw_geom_aux.items()})
            aux.update({k: v.detach() for k, v in select_aux.items()})
            out["aux"] = aux
        return out


def _class_weights(device: torch.device, n_type: int) -> torch.Tensor:
    base = torch.tensor([0.7, 1.2, 1.2, 1.5, 1.5, 1.7, 1.7, 1.8, 1.8, 2.2, 2.2, 2.0, 2.0, 2.5], device=device)
    if int(n_type) <= int(base.numel()):
        return base[:n_type]
    return torch.cat([base, torch.ones((int(n_type) - int(base.numel()),), device=device)], dim=0)


def _focal_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, *, gamma_pos: float, gamma_neg: float) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.new_zeros(())
    logits = _finite(logits.to(torch.float32), clip=50.0)
    target = _finite(target.to(device=logits.device, dtype=torch.float32), clip=1.0).clamp(0.0, 1.0)
    weight = _finite(weight.to(device=logits.device, dtype=torch.float32), clip=1.0e4).clamp_min(0.0)
    prob = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = prob * target + (1.0 - prob) * (1.0 - target)
    gamma = target * float(gamma_pos) + (1.0 - target) * float(gamma_neg)
    loss = ce * (1.0 - pt).clamp_min(1e-6).pow(gamma)
    loss = loss * weight
    return loss.sum() / weight.sum().clamp_min(1.0)


def _match_candidate_edges(
    edge_lig: torch.Tensor,
    edge_res: torch.Tensor,
    label_lig: torch.Tensor,
    label_res: torch.Tensor,
    label_mask: torch.Tensor,
    *,
    n_res_total: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    E = int(edge_lig.numel())
    T = int(label_mask.shape[-1]) if label_mask.ndim == 2 else 0
    target = edge_lig.new_zeros((E, T), dtype=torch.float32)
    label_idx = edge_lig.new_full((E,), -1, dtype=torch.long)
    matched = torch.zeros((E,), device=edge_lig.device, dtype=torch.bool)
    if E == 0 or label_lig.numel() == 0 or T <= 0:
        return matched, label_idx, target
    lab_key = label_lig.to(edge_lig.device, dtype=torch.long) * int(n_res_total) + label_res.to(edge_lig.device, dtype=torch.long)
    edge_key = edge_lig.to(torch.long) * int(n_res_total) + edge_res.to(torch.long)
    order = torch.argsort(lab_key)
    sorted_key = lab_key[order]
    pos = torch.searchsorted(sorted_key, edge_key)
    ok = pos < sorted_key.numel()
    if bool(ok.any()):
        ok_idx = torch.nonzero(ok, as_tuple=False).view(-1)
        pos_ok = pos[ok_idx]
        eq = sorted_key[pos_ok] == edge_key[ok_idx]
        if bool(eq.any()):
            dst = ok_idx[eq]
            src = order[pos_ok[eq]]
            matched[dst] = True
            label_idx[dst] = src
            target[dst] = label_mask.to(edge_lig.device, dtype=torch.float32)[src]
    return matched, label_idx, target


def _instance_geom_by_pair(batch: Any, n_pair: int, device: torch.device) -> torch.Tensor:
    geom = torch.full((int(n_pair), 4), float("nan"), device=device, dtype=torch.float32)
    flat = getattr(batch, "inter_inst_pair_index_flat", None)
    ptr = getattr(batch, "inter_inst_pair_ptr", None)
    if not torch.is_tensor(flat) or not torch.is_tensor(ptr):
        return geom
    flat = flat.to(device=device, dtype=torch.long).view(-1)
    ptr = ptr.to(device=device, dtype=torch.long).view(-1)
    if ptr.numel() < 2:
        return geom
    vals = [
        getattr(batch, "inter_inst_distance", None),
        getattr(batch, "inter_inst_angle", None),
        getattr(batch, "inter_inst_angle2", None),
        getattr(batch, "inter_inst_offset", None),
    ]
    vals_t = [v.to(device=device, dtype=torch.float32).view(-1) if torch.is_tensor(v) else torch.zeros((0,), device=device) for v in vals]
    n_inst = min(int(ptr.numel()) - 1, *(int(v.numel()) for v in vals_t))
    for m in range(n_inst):
        lo, hi = int(ptr[m].item()), int(ptr[m + 1].item())
        if hi <= lo:
            continue
        pids = flat[lo:hi]
        pids = pids[(pids >= 0) & (pids < int(n_pair))]
        if pids.numel() == 0:
            continue
        cur = torch.stack([v[m] for v in vals_t], dim=0)
        unset = ~torch.isfinite(geom[pids, 0])
        if bool(unset.any()):
            geom[pids[unset]] = cur
    return geom



def _asymmetric_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    *,
    gamma_pos: float = 0.0,
    gamma_neg: float = 4.0,
    clip: float = 0.05,
) -> torch.Tensor:
    """Multi-label asymmetric loss for sparse positives / many unlabeled negatives."""
    if logits.numel() == 0:
        return logits.new_zeros(())
    logits = _finite(logits.to(torch.float32), clip=50.0)
    target = _finite(target.to(device=logits.device, dtype=torch.float32), clip=1.0).clamp(0.0, 1.0)
    weight = _finite(weight.to(device=logits.device, dtype=torch.float32), clip=1.0e4).clamp_min(0.0)
    p = torch.sigmoid(logits)
    p_neg = (p - float(clip)).clamp_min(0.0) if float(clip) > 0.0 else p
    log_pos = torch.log(p.clamp_min(1e-6))
    log_neg = torch.log((1.0 - p_neg).clamp_min(1e-6))
    loss = -(target * log_pos + (1.0 - target) * log_neg)
    pt = p * target + (1.0 - p_neg) * (1.0 - target)
    gamma = target * float(gamma_pos) + (1.0 - target) * float(gamma_neg)
    loss = loss * (1.0 - pt).clamp_min(1e-6).pow(gamma) * weight
    return loss.sum() / weight.sum().clamp_min(1.0)


def _topk_mask(mask: torch.Tensor, score: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.zeros_like(mask, dtype=torch.bool)
    if int(k) <= 0 or mask.numel() == 0:
        return out
    idx = torch.nonzero(mask, as_tuple=False).view(-1)
    if idx.numel() == 0:
        return out
    kk = min(int(k), int(idx.numel()))
    if idx.numel() > kk:
        idx = idx[torch.topk(score[idx].to(torch.float32), k=kk, largest=True).indices]
    out[idx] = True
    return out


def _batch_class_balanced_weights(
    target: torch.Tensor,
    *,
    beta: float = 0.999,
    clip: float = 5.0,
) -> torch.Tensor:
    """Small-batch fallback for type class balancing.

    This stays disabled by default because most NCI runs use very small batch
    sizes. If explicitly enabled, the result is clipped so rare-class weights
    cannot dominate a noisy single-batch update.
    """
    n_type = int(target.shape[-1]) if target.ndim > 0 else 0
    if target.ndim != 2 or target.numel() == 0 or n_type <= 0:
        return torch.ones((n_type,), device=target.device)
    counts = target.to(torch.float32).sum(dim=0).clamp_min(1.0)
    beta_f = float(beta)
    beta_t = torch.tensor(beta_f, device=target.device, dtype=torch.float32)
    eff = (1.0 - beta_t.pow(counts)) / max(1.0e-6, 1.0 - beta_f)
    w = 1.0 / eff.clamp_min(1.0)
    w = w / w.mean().clamp_min(1.0e-6)
    return w.clamp(max=float(clip))


def terminal_nci_interaction_loss(
    out: Dict[str, torch.Tensor],
    batch: Any,
    *,
    w_exist: float = 1.0,
    w_type: float = 1.0,
    w_geom: float = 0.15,
    w_rank: float = 0.20,
    w_lig_site: float = 0.15,
    w_res_site: float = 0.15,
    geom_huber_beta: float = 1.0,
    neg_far_weight: float = 0.05,
    neg_shell_weight: float = 0.35,
    neg_static_weight: float = 0.50,
    neg_core_weight: float = 0.75,
    type_negative_weight: float = 0.10,
    type_hardneg_negative_weight: float = 0.10,
    rank_margin: float = 0.35,
    min_pair_candidate_recall_for_loss: float = 0.0,
    min_type_candidate_recall_for_loss: float = 0.0,
    low_coverage_loss_scale: float = 1.0,
    candidate_mode: str = "sparse",
    dense_loss_enable: bool = False,
    exist_core_neg_per_pos: int = 4,
    exist_near_neg_per_pos: int = 8,
    exist_pocket_neg_per_pos: int = 8,
    exist_static_neg_per_pos: int = 4,
    exist_ohem_neg_per_pos: int = 16,
    exist_far_neg_per_pos: int = 2,
    max_exist_neg_edges: int = 2048,
    type_hard_neg_per_pos: int = 16,
    max_type_neg_edges: int = 1024,
    type_neg_weight_dense: float = 0.03,
    exist_gamma_pos: float = 1.0,
    exist_gamma_neg: float = 4.0,
    type_gamma_pos: float = 0.0,
    type_gamma_neg: float = 4.0,
    type_asl_clip: float = 0.05,
    class_balance_enable: bool = False,
    class_weight_clip: float = 5.0,
    ohem_warmup_steps: int = 1000,
    ohem_model_weight_warmup: float = 0.25,
    ohem_static_weight_warmup: float = 0.50,
    ohem_geom_weight_warmup: float = 0.25,
    ohem_model_weight: float = 0.70,
    ohem_static_weight: float = 0.20,
    ohem_geom_weight: float = 0.10,
    dense_rank_hard_neg_per_pos: int = 16,
    dense_rank_margin: float = 0.15,
    dense_exist_neg_loss_weight: float = 0.25,
    dense_type_neg_loss_weight: float = 0.10,
    dense_rank_score_mode: str = "logit_sum",
    dense_rank_allpos_enable: bool = True,
    w_pos_score: float = 0.0,
    pos_score_pull_enable: bool = True,
    global_step: int = 0,
) -> tuple[torch.Tensor, Dict[str, float]]:
    edge_lig = out["edge_lig_atom_index"]
    edge_res = out["edge_res_index"]
    role = out["edge_role"]
    edge_dist = out.get("edge_dist", None)
    if not torch.is_tensor(edge_dist) or int(edge_dist.numel()) != int(edge_lig.numel()):
        edge_dist = logits_dist_fallback = torch.zeros_like(out["interaction_exist_logit"].view(-1), dtype=torch.float32)
    else:
        edge_dist = edge_dist.to(device=out["interaction_exist_logit"].device, dtype=torch.float32).view(-1)
    logits_exist = out["interaction_exist_logit"].view(-1).to(torch.float32)
    logits_type = out["interaction_type_logits"].to(torch.float32)
    geom_pred = out["interaction_geom_pred"].to(torch.float32)
    lig_site_logits_for_check = out.get("ligand_site_type_logits", None)
    res_site_logits_for_check = out.get("residue_site_type_logits", None)
    device = logits_exist.device
    E = int(edge_lig.numel())
    T = int(logits_type.shape[-1]) if logits_type.ndim == 2 else 0
    li_lab = getattr(batch, "inter_pair_lig_atom_index", None)
    ri_lab = getattr(batch, "inter_pair_res_index", None)
    mask_lab = getattr(batch, "inter_pair_type_mask", None)
    if not (torch.is_tensor(li_lab) and torch.is_tensor(ri_lab) and torch.is_tensor(mask_lab) and mask_lab.ndim == 2):
        zero = logits_exist.sum() * 0.0
        return zero, {
            "loss_exist": 0.0,
            "loss_type": 0.0,
            "loss_geom": 0.0,
            "loss_rank": 0.0,
            "loss_lig_site": 0.0,
            "loss_res_site": 0.0,
            "label_pair_n": 0.0,
            "nci_loss_coverage_weight": 0.0,
        }
    li_lab = li_lab.to(device=device, dtype=torch.long).view(-1)
    ri_lab = ri_lab.to(device=device, dtype=torch.long).view(-1)
    mask_lab = _finite(mask_lab.to(device=device, dtype=torch.float32), clip=1.0).clamp(0.0, 1.0)
    raw_label_pair_n = int(li_lab.numel())
    label_orig_idx = torch.arange(raw_label_pair_n, device=device, dtype=torch.long)
    label_pair_filtered_invalid_n = 0
    label_pair_filtered_oob_lig_n = 0
    label_pair_filtered_oob_res_n = 0
    label_pair_filtered_cross_batch_n = 0
    label_pair_filtered_unrepresentable_n = 0
    positive_holo_res_valid_frac = 1.0
    pair_valid_mask = getattr(batch, "terminal_nci_pair_valid_mask", None)
    if torch.is_tensor(pair_valid_mask) and int(pair_valid_mask.numel()) == raw_label_pair_n:
        pair_valid_mask = pair_valid_mask.to(device=device, dtype=torch.bool).view(-1)
        valid_n = int(pair_valid_mask.sum().detach().cpu().item())
        label_pair_filtered_invalid_n = max(raw_label_pair_n - valid_n, 0)
        positive_holo_res_valid_frac = float(valid_n / max(raw_label_pair_n, 1))
        li_lab = li_lab[pair_valid_mask]
        ri_lab = ri_lab[pair_valid_mask]
        mask_lab = mask_lab[pair_valid_mask]
        label_orig_idx = label_orig_idx[pair_valid_mask]
    label_pair_n_after_holo_filter = int(li_lab.numel())
    if torch.is_tensor(lig_site_logits_for_check) and lig_site_logits_for_check.ndim >= 1:
        n_lig_total = int(lig_site_logits_for_check.shape[0])
    else:
        n_lig_total = int(edge_lig.max().item()) + 1 if E else 0
    if torch.is_tensor(res_site_logits_for_check) and res_site_logits_for_check.ndim >= 1:
        n_res_total_for_bounds = int(res_site_logits_for_check.shape[0])
    else:
        n_res_total_for_bounds = int(edge_res.max().item()) + 1 if E else 0
    if int(li_lab.numel()) > 0:
        in_lig = (li_lab >= 0) & (li_lab < max(n_lig_total, 0))
        in_res = (ri_lab >= 0) & (ri_lab < max(n_res_total_for_bounds, 0))
        same_batch = torch.ones_like(in_lig, dtype=torch.bool)
        pair_batch = getattr(batch, "inter_pair_batch", None)
        atom_batch = getattr(batch, "atom_batch", None)
        res_batch = getattr(batch, "res_batch", None)
        if (
            torch.is_tensor(pair_batch)
            and int(pair_batch.numel()) == raw_label_pair_n
            and torch.is_tensor(atom_batch)
            and torch.is_tensor(res_batch)
            and n_lig_total > 0
            and n_res_total_for_bounds > 0
        ):
            pair_batch = pair_batch.to(device=device, dtype=torch.long).view(-1)
            pair_batch = pair_batch[label_orig_idx]
            atom_batch = atom_batch.to(device=device, dtype=torch.long).view(-1)
            res_batch = res_batch.to(device=device, dtype=torch.long).view(-1)
            li_safe = li_lab.clamp(0, max(n_lig_total - 1, 0))
            ri_safe = ri_lab.clamp(0, max(n_res_total_for_bounds - 1, 0))
            if int(atom_batch.numel()) >= n_lig_total and int(res_batch.numel()) >= n_res_total_for_bounds:
                same_batch = in_lig & in_res & (atom_batch[li_safe] == pair_batch) & (res_batch[ri_safe] == pair_batch)
        representable_mask = in_lig & in_res & same_batch
        label_pair_filtered_oob_lig_n = int((~in_lig).sum().detach().cpu().item())
        label_pair_filtered_oob_res_n = int((in_lig & (~in_res)).sum().detach().cpu().item())
        label_pair_filtered_cross_batch_n = int((in_lig & in_res & (~same_batch)).sum().detach().cpu().item())
        label_pair_filtered_unrepresentable_n = int((~representable_mask).sum().detach().cpu().item())
        if label_pair_filtered_unrepresentable_n > 0:
            li_lab = li_lab[representable_mask]
            ri_lab = ri_lab[representable_mask]
            mask_lab = mask_lab[representable_mask]
            label_orig_idx = label_orig_idx[representable_mask]
    C = min(T, int(mask_lab.shape[-1]))
    target_mask_src = mask_lab[:, :C]
    n_res_total = max(
        int(edge_res.max().item()) + 1 if E else 0,
        int(ri_lab.max().item()) + 1 if ri_lab.numel() else 0,
        int(n_res_total_for_bounds),
    )
    matched, label_idx, target_type = _match_candidate_edges(edge_lig, edge_res, li_lab, ri_lab, target_mask_src, n_res_total=n_res_total)
    exist_target = matched.to(torch.float32)
    dense_mode = bool(dense_loss_enable and str(candidate_mode) in {"full_lig_res", "full_ligres_compact"})
    neg_w = torch.full((E,), float(neg_shell_weight), device=device)
    neg_w = torch.where(role == _EDGE_ROLE_CORE, neg_w.new_full(neg_w.shape, float(neg_core_weight)), neg_w)
    neg_w = torch.where(role == _EDGE_ROLE_STATIC, neg_w.new_full(neg_w.shape, float(neg_static_weight)), neg_w)
    neg_w = torch.where(role == _EDGE_ROLE_HARDNEG, neg_w.new_full(neg_w.shape, float(neg_core_weight)), neg_w)
    neg_w = torch.where(role == _EDGE_ROLE_FAR, neg_w.new_full(neg_w.shape, float(neg_far_weight)), neg_w)
    dense_exist_neg_mask = torch.zeros((E,), device=device, dtype=torch.bool)
    dense_type_neg_mask = torch.zeros((E,), device=device, dtype=torch.bool)
    dense_core_neg_n = dense_near_neg_n = dense_pocket_neg_n = dense_static_neg_n = dense_far_neg_n = dense_ohem_neg_n = 0
    loss_exist_pos = logits_exist.new_zeros(())
    loss_exist_neg = logits_exist.new_zeros(())
    loss_type_pos = logits_exist.new_zeros(())
    loss_type_neg = logits_exist.new_zeros(())
    loss_pos_score = logits_exist.new_zeros(())
    if dense_mode and E > 0:
        n_pos_for_sample = max(int(matched.sum().detach().item()), 1)
        unlabeled = ~matched
        model_score = torch.sigmoid(logits_exist.detach()) * torch.sigmoid(logits_type.detach()).amax(dim=-1)
        geom_score = torch.exp(-edge_dist.detach().clamp_min(0.0) / 8.0)
        # Static-prior roles remain useful as hard-negative priors even though
        # they no longer crop full candidates.
        static_role = (role == _EDGE_ROLE_STATIC) | (role == _EDGE_ROLE_HARDNEG)
        static_score = static_role.to(torch.float32)
        warm_den = max(int(ohem_warmup_steps), 1)
        warm = float(max(0, min(int(global_step), warm_den))) / float(warm_den)
        w_model = (1.0 - warm) * float(ohem_model_weight_warmup) + warm * float(ohem_model_weight)
        w_static = (1.0 - warm) * float(ohem_static_weight_warmup) + warm * float(ohem_static_weight)
        w_geom = (1.0 - warm) * float(ohem_geom_weight_warmup) + warm * float(ohem_geom_weight)
        hard_score = w_model * model_score + w_static * static_score + w_geom * geom_score
        core_u = unlabeled & (role == _EDGE_ROLE_CORE)
        near_u = unlabeled & (role == _EDGE_ROLE_SHELL) & (edge_dist <= 8.0)
        pocket_u = unlabeled & (role == _EDGE_ROLE_SHELL) & (edge_dist > 8.0)
        static_u = unlabeled & static_role
        far_u = unlabeled & (role == _EDGE_ROLE_FAR)
        hard_pool = unlabeled & (core_u | near_u | pocket_u | static_u)
        core_neg = _topk_mask(core_u, hard_score, int(exist_core_neg_per_pos) * n_pos_for_sample)
        near_neg = _topk_mask(near_u, hard_score, int(exist_near_neg_per_pos) * n_pos_for_sample)
        pocket_neg = _topk_mask(pocket_u, hard_score, int(exist_pocket_neg_per_pos) * n_pos_for_sample)
        static_neg = _topk_mask(static_u, hard_score, int(exist_static_neg_per_pos) * n_pos_for_sample)
        ohem_neg = _topk_mask(hard_pool, hard_score, int(exist_ohem_neg_per_pos) * n_pos_for_sample)
        far_neg = _topk_mask(far_u, -edge_dist.detach(), int(exist_far_neg_per_pos) * n_pos_for_sample)
        dense_exist_neg_mask = core_neg | near_neg | pocket_neg | static_neg | ohem_neg | far_neg
        if int(max_exist_neg_edges) > 0 and int(dense_exist_neg_mask.sum().detach().item()) > int(max_exist_neg_edges):
            dense_exist_neg_mask = _topk_mask(dense_exist_neg_mask, hard_score, int(max_exist_neg_edges))
        dense_type_neg_mask = (core_neg | near_neg | static_neg | ohem_neg) & (~far_neg)
        if int(max_type_neg_edges) > 0 and int(dense_type_neg_mask.sum().detach().item()) > int(max_type_neg_edges):
            dense_type_neg_mask = _topk_mask(dense_type_neg_mask, hard_score, int(max_type_neg_edges))
        dense_core_neg_n = int(core_neg.sum().detach().item())
        dense_near_neg_n = int(near_neg.sum().detach().item())
        dense_pocket_neg_n = int(pocket_neg.sum().detach().item())
        dense_static_neg_n = int(static_neg.sum().detach().item())
        dense_far_neg_n = int(far_neg.sum().detach().item())
        dense_ohem_neg_n = int(ohem_neg.sum().detach().item())
        # Dense PU/OHEM classification losses use positive/negative split normalization.
        # This prevents the few labeled positive interaction edges from being averaged away by
        # hundreds or thousands of sampled unlabeled negatives.
        pos_exist_mask = matched
        neg_exist_mask = dense_exist_neg_mask & (~matched)
        loss_exist_pos = logits_exist.new_zeros(())
        loss_exist_neg = logits_exist.new_zeros(())
        if bool(pos_exist_mask.any()):
            loss_exist_pos = _focal_bce_with_logits(
                logits_exist[pos_exist_mask],
                torch.ones_like(logits_exist[pos_exist_mask]),
                torch.ones_like(logits_exist[pos_exist_mask]),
                gamma_pos=float(exist_gamma_pos),
                gamma_neg=float(exist_gamma_neg),
            )
        if bool(neg_exist_mask.any()):
            loss_exist_neg = _focal_bce_with_logits(
                logits_exist[neg_exist_mask],
                torch.zeros_like(logits_exist[neg_exist_mask]),
                torch.ones_like(logits_exist[neg_exist_mask]),
                gamma_pos=float(exist_gamma_pos),
                gamma_neg=float(exist_gamma_neg),
            )
        loss_exist = loss_exist_pos + float(dense_exist_neg_loss_weight) * loss_exist_neg
        if C > 0:
            cw_vec = _class_weights(device, C)
            if bool(class_balance_enable):
                cw_vec = cw_vec * _batch_class_balanced_weights(target_mask_src[:, :C], clip=float(class_weight_clip))
                cw_vec = cw_vec / cw_vec.mean().clamp_min(1.0e-6)
                cw_vec = cw_vec.clamp(max=float(class_weight_clip))
            cw = cw_vec.view(1, -1)
            pos_type_mask = matched
            neg_type_mask = dense_type_neg_mask & (~matched)
            loss_type_pos = logits_exist.new_zeros(())
            loss_type_neg = logits_exist.new_zeros(())
            if bool(pos_type_mask.any()):
                loss_type_pos = _asymmetric_bce_with_logits(
                    logits_type[pos_type_mask, :C],
                    target_type[pos_type_mask, :C],
                    cw.expand(int(pos_type_mask.sum().detach().item()), C),
                    gamma_pos=float(type_gamma_pos),
                    gamma_neg=float(type_gamma_neg),
                    clip=float(type_asl_clip),
                )
            if bool(neg_type_mask.any()):
                loss_type_neg = _asymmetric_bce_with_logits(
                    logits_type[neg_type_mask, :C],
                    torch.zeros_like(logits_type[neg_type_mask, :C]),
                    cw.expand(int(neg_type_mask.sum().detach().item()), C),
                    gamma_pos=float(type_gamma_pos),
                    gamma_neg=float(type_gamma_neg),
                    clip=float(type_asl_clip),
                )
            loss_type = loss_type_pos + float(dense_type_neg_loss_weight) * loss_type_neg
            type_neg_w = torch.where(dense_type_neg_mask, neg_w.new_full(neg_w.shape, float(dense_type_neg_loss_weight)), torch.zeros_like(neg_w))
        else:
            type_neg_w = neg_w.new_zeros((0,))
            loss_type_pos = logits_exist.new_zeros(())
            loss_type_neg = logits_exist.new_zeros(())
            loss_type = logits_exist.new_zeros(())
    else:
        sample_w = torch.where(matched, torch.ones_like(neg_w), neg_w)
        loss_exist = _focal_bce_with_logits(logits_exist, exist_target, sample_w, gamma_pos=1.0, gamma_neg=2.0)
        if C > 0 and E > 0:
            cw = _class_weights(device, C).view(1, -1)
            type_neg_w = neg_w * float(type_negative_weight)
            type_neg_w = torch.where(
                role == _EDGE_ROLE_HARDNEG,
                type_neg_w.new_full(type_neg_w.shape, float(type_hardneg_negative_weight)),
                type_neg_w,
            )
            type_edge_w = torch.where(matched, torch.ones_like(type_neg_w), type_neg_w)
            type_w = type_edge_w.view(-1, 1) * torch.where(target_type[:, :C] > 0.5, torch.ones_like(target_type[:, :C]), torch.full_like(target_type[:, :C], 0.35)) * cw
            loss_type = _focal_bce_with_logits(logits_type[:, :C].reshape(-1), target_type[:, :C].reshape(-1), type_w.reshape(-1), gamma_pos=1.0, gamma_neg=3.0)
        else:
            type_neg_w = neg_w.new_zeros((0,))
            loss_type = logits_exist.new_zeros(())
    loss_geom = logits_exist.new_zeros(())
    geom_valid_n = 0
    if float(w_geom) != 0.0 and E > 0 and bool(matched.any()) and int(geom_pred.shape[-1]) >= 1:
        pair_min = getattr(batch, "inter_pair_min_dist", None)
        geom_target = torch.full((E, min(4, int(geom_pred.shape[-1]))), float("nan"), device=device, dtype=torch.float32)
        if torch.is_tensor(pair_min) and int(pair_min.numel()) == raw_label_pair_n:
            pair_min_all = _finite(pair_min.to(device=device, dtype=torch.float32).view(-1))
            pair_min_valid = pair_min_all[label_orig_idx] if int(label_orig_idx.numel()) > 0 else pair_min_all[:0]
            geom_target[:, 0] = pair_min_valid[label_idx.clamp_min(0)]
            geom_target[~matched, 0] = float("nan")
        inst_geom = _instance_geom_by_pair(batch, raw_label_pair_n, device)
        if inst_geom.numel() > 0:
            inst_valid = inst_geom[label_orig_idx] if int(label_orig_idx.numel()) > 0 else inst_geom[:0]
            mapped = inst_valid[label_idx.clamp_min(0), : geom_target.shape[-1]]
            geom_target = torch.where(torch.isfinite(mapped), mapped, geom_target)
            geom_target[~matched] = float("nan")
        valid = matched.view(-1, 1) & torch.isfinite(geom_target)
        geom_valid_n = int(valid.sum().detach().item())
        if bool(valid.any()):
            pred_g = geom_pred[:, : geom_target.shape[-1]][valid]
            tgt_g = geom_target[valid]
            if not bool(torch.isfinite(pred_g).all()):
                bad = int((~torch.isfinite(pred_g)).sum().detach().cpu().item())
                raise RuntimeError(f"[NCI_GEOM_PRED_VALID_NONFINITE] nonfinite={bad}")
            if not bool(torch.isfinite(tgt_g).all()):
                bad = int((~torch.isfinite(tgt_g)).sum().detach().cpu().item())
                raise RuntimeError(f"[NCI_GEOM_TARGET_VALID_NONFINITE] nonfinite={bad}")
            loss_geom = F.smooth_l1_loss(
                pred_g,
                tgt_g,
                beta=float(geom_huber_beta),
                reduction="mean",
            )
    prob_score = torch.sigmoid(logits_exist) * torch.sigmoid(logits_type).amax(dim=-1) if (E > 0 and C > 0) else logits_exist.new_zeros((E,))
    if str(dense_rank_score_mode).lower() == "prob_product":
        rank_score = prob_score
    else:
        # Raw-logit ranking has much stronger early gradients than a sigmoid-product
        # probability score, which otherwise sticks at 0.25 when both heads are near 0.
        rank_score = logits_exist + logits_type[:, :C].amax(dim=-1) if C > 0 else logits_exist
    if bool(pos_score_pull_enable) and float(w_pos_score) != 0.0 and E > 0 and bool(matched.any()) and C > 0:
        loss_pos_score = -torch.log(prob_score[matched].clamp_min(1.0e-6)).mean()

    loss_rank = logits_exist.new_zeros(())
    dense_rank_gap = 0.0
    dense_logit_rank_gap = 0.0
    rank_pos_n = 0.0
    rank_neg_n = 0.0
    rank_pair_n = 0.0
    if E > 0 and bool(matched.any()) and bool((~matched).any()):
        edge_batch = getattr(batch, "atom_batch", None)
        if torch.is_tensor(edge_batch):
            eb = edge_batch.to(device=device, dtype=torch.long).view(-1)[edge_lig]
            terms = []
            gaps = []
            logit_gaps = []
            for b in torch.unique(eb):
                bm = eb == b
                pm = bm & matched
                if dense_mode:
                    neg_pool = bm & (~matched) & ((dense_exist_neg_mask | dense_type_neg_mask) if E else (~matched))
                    margin = float(dense_rank_margin)
                    k_neg = max(int(dense_rank_hard_neg_per_pos) * max(int(pm.sum().detach().item()), 1), 1)
                else:
                    neg_pool = bm & (~matched) & (role != _EDGE_ROLE_FAR)
                    margin = float(rank_margin)
                    k_neg = int(neg_pool.sum().detach().item())
                if bool(pm.any()) and bool(neg_pool.any()):
                    neg_mask = _topk_mask(neg_pool, rank_score.detach(), k_neg)
                    pos_scores_b = rank_score[pm]
                    neg_scores_b = rank_score[neg_mask]
                    if bool(dense_rank_allpos_enable):
                        rank_mat = neg_scores_b.view(1, -1) - pos_scores_b.view(-1, 1) + margin
                        terms.append(F.softplus(rank_mat).mean())
                        rank_pair_n += float(pos_scores_b.numel() * neg_scores_b.numel())
                    else:
                        terms.append(F.softplus(neg_scores_b.max() - pos_scores_b.max() + margin))
                        rank_pair_n += 1.0
                    rank_pos_n += float(pos_scores_b.numel())
                    rank_neg_n += float(neg_scores_b.numel())
                    gaps.append((prob_score[pm].mean() - prob_score[neg_mask].mean()).detach())
                    logit_gaps.append((pos_scores_b.mean() - neg_scores_b.mean()).detach())
            if terms:
                loss_rank = torch.stack(terms).mean()
                dense_rank_gap = float(torch.stack(gaps).mean().detach().cpu().item()) if gaps else 0.0
                dense_logit_rank_gap = float(torch.stack(logit_gaps).mean().detach().cpu().item()) if logit_gaps else 0.0

    loss_lig_site = logits_exist.new_zeros(())
    lig_site_logits = out.get("ligand_site_type_logits", None)
    if torch.is_tensor(lig_site_logits) and lig_site_logits.ndim == 2 and C > 0:
        lig_site_logits = lig_site_logits[:, :C].to(torch.float32)
        tgt = lig_site_logits.new_zeros(lig_site_logits.shape)
        if li_lab.numel() > 0:
            tgt.index_put_((li_lab.clamp(0, lig_site_logits.shape[0] - 1),), target_mask_src[:, :C], accumulate=True)
            tgt = tgt.clamp(0, 1)
        if bool((tgt > 0.5).any()):
            tok_w = torch.where(tgt > 0.5, torch.ones_like(tgt), torch.full_like(tgt, 0.10)) * _class_weights(device, C).view(1, -1)
            loss_lig_site = _focal_bce_with_logits(lig_site_logits.reshape(-1), tgt.reshape(-1), tok_w.reshape(-1), gamma_pos=1.0, gamma_neg=3.0)

    loss_res_site = logits_exist.new_zeros(())
    res_site_logits = out.get("residue_site_type_logits", None)
    if torch.is_tensor(res_site_logits) and res_site_logits.ndim == 2 and C > 0:
        res_site_logits = res_site_logits[:, :C].to(torch.float32)
        tgt = res_site_logits.new_zeros(res_site_logits.shape)
        if ri_lab.numel() > 0:
            tgt.index_put_((ri_lab.clamp(0, res_site_logits.shape[0] - 1),), target_mask_src[:, :C], accumulate=True)
            tgt = tgt.clamp(0, 1)
        if bool((tgt > 0.5).any()):
            tok_w = torch.where(tgt > 0.5, torch.ones_like(tgt), torch.full_like(tgt, 0.10)) * _class_weights(device, C).view(1, -1)
            loss_res_site = _focal_bce_with_logits(res_site_logits.reshape(-1), tgt.reshape(-1), tok_w.reshape(-1), gamma_pos=1.0, gamma_neg=3.0)

    label_res_unique = torch.unique(ri_lab) if ri_lab.numel() else ri_lab
    cand_label_idx = label_idx[matched]
    matched_label_unique = torch.unique(cand_label_idx[cand_label_idx >= 0]) if cand_label_idx.numel() else cand_label_idx
    matched_type_pos = target_type[matched, :C].sum() if C > 0 and bool(matched.any()) else logits_exist.new_zeros(())
    label_type_pos = target_mask_src.sum() if target_mask_src.numel() else logits_exist.new_zeros(())
    matched_res = torch.unique(edge_res[matched]) if bool(matched.any()) else edge_res.new_zeros((0,))
    pair_recall = float(matched_label_unique.numel() / max(int(li_lab.numel()), 1))
    res_recall = float(matched_res.numel() / max(int(label_res_unique.numel()), 1))
    type_recall = float(matched_type_pos.detach().cpu().item() / max(float(label_type_pos.detach().cpu().item()), 1.0))
    top20_pair_precision_batch = 0.0
    top50_pair_recall_batch = 0.0
    mean_positive_rank_batch = 0.0
    dense_mean_pos_score = 0.0
    dense_mean_hard_neg_score = 0.0
    if E > 0:
        pred_score = prob_score.detach()
        if bool(matched.any()):
            dense_mean_pos_score = float(pred_score[matched].mean().detach().cpu().item())
            kk20 = min(20, E)
            top20 = torch.topk(pred_score, k=kk20, largest=True).indices
            top20_pair_precision_batch = float(matched[top20].to(torch.float32).mean().detach().cpu().item()) if kk20 > 0 else 0.0
            kk50 = min(50, E)
            top50 = torch.topk(pred_score, k=kk50, largest=True).indices
            top50_pair_recall_batch = float(matched[top50].sum().detach().cpu().item() / max(int(matched.sum().detach().cpu().item()), 1)) if kk50 > 0 else 0.0
            order = torch.argsort(pred_score, descending=True)
            ranks = torch.empty_like(order, dtype=torch.float32)
            ranks[order] = torch.arange(1, E + 1, device=device, dtype=torch.float32)
            mean_positive_rank_batch = float(ranks[matched].mean().detach().cpu().item())
        neg_for_score = dense_exist_neg_mask if dense_mode else ((~matched) & (role != _EDGE_ROLE_FAR))
        if bool(neg_for_score.any()):
            dense_mean_hard_neg_score = float(pred_score[neg_for_score].mean().detach().cpu().item())

    def _stat_mean_std(x: torch.Tensor) -> tuple[float, float]:
        if not torch.is_tensor(x) or int(x.numel()) == 0:
            return 0.0, 0.0
        xf = x.detach().to(torch.float32)
        return float(xf.mean().cpu().item()), float(xf.std(unbiased=False).cpu().item())

    exist_logit_pos_mean, exist_logit_pos_std = _stat_mean_std(logits_exist[matched]) if E else (0.0, 0.0)
    exist_logit_neg_mean, exist_logit_neg_std = _stat_mean_std(logits_exist[dense_exist_neg_mask if dense_mode else (~matched)]) if E else (0.0, 0.0)
    score_pos_mean, score_pos_std = _stat_mean_std(prob_score[matched]) if E else (0.0, 0.0)
    score_neg_mean, score_neg_std = _stat_mean_std(prob_score[dense_exist_neg_mask if dense_mode else (~matched)]) if E else (0.0, 0.0)
    rank_score_pos_mean, rank_score_pos_std = _stat_mean_std(rank_score[matched]) if E else (0.0, 0.0)
    rank_score_neg_mean, rank_score_neg_std = _stat_mean_std(rank_score[dense_exist_neg_mask if dense_mode else (~matched)]) if E else (0.0, 0.0)
    if E > 0 and C > 0 and bool(matched.any()):
        true_mask = target_type[matched, :C] > 0.5
        type_true_logit_pos_mean, type_true_logit_pos_std = _stat_mean_std(logits_type[matched, :C][true_mask])
        type_false_logit_pos_mean, type_false_logit_pos_std = _stat_mean_std(logits_type[matched, :C][~true_mask])
    else:
        type_true_logit_pos_mean = type_true_logit_pos_std = 0.0
        type_false_logit_pos_mean = type_false_logit_pos_std = 0.0
    type_neg_mask_for_stats = dense_type_neg_mask if dense_mode else (~matched)
    if E > 0 and C > 0 and bool(type_neg_mask_for_stats.any()):
        type_neg_max_logit_mean, type_neg_max_logit_std = _stat_mean_std(logits_type[type_neg_mask_for_stats, :C].amax(dim=-1))
    else:
        type_neg_max_logit_mean = type_neg_max_logit_std = 0.0

    class_recalls: list[float] = []
    class_label_n = 0
    class_recall_stats: Dict[str, float] = {}
    if C > 0 and target_mask_src.numel() > 0:
        label_by_class = target_mask_src[:, :C].sum(dim=0).to(torch.float32)
        matched_by_class = target_type[matched, :C].sum(dim=0).to(torch.float32) if bool(matched.any()) else label_by_class.new_zeros((C,))
        recall_by_class = matched_by_class / label_by_class.clamp_min(1.0)
        has_label = label_by_class > 0
        class_label_n = int(has_label.sum().detach().cpu().item())
        if class_label_n > 0:
            vals = recall_by_class[has_label].detach().cpu().tolist()
            class_recalls = [float(v) for v in vals]
        for i in range(min(C, 14)):
            class_recall_stats[f"positive_type_candidate_recall_c{i:02d}"] = float(recall_by_class[i].detach().cpu().item()) if bool(has_label[i]) else float("nan")

    coverage_weight = 1.0
    min_pair = float(min_pair_candidate_recall_for_loss)
    min_type = float(min_type_candidate_recall_for_loss)
    if (min_pair > 0.0 and pair_recall < min_pair) or (min_type > 0.0 and type_recall < min_type):
        coverage_weight = float(low_coverage_loss_scale)
    coverage_weight = max(0.0, min(1.0, coverage_weight))

    total = (
        float(w_exist) * loss_exist
        + float(w_type) * loss_type
        + float(w_geom) * loss_geom
        + float(w_rank) * loss_rank
        + float(w_pos_score) * loss_pos_score
        + float(w_lig_site) * loss_lig_site
        + float(w_res_site) * loss_res_site
    ) * float(coverage_weight)
    loss_finite = bool(torch.isfinite(total).detach().cpu().item())

    matched_core_n = int((matched & (role == _EDGE_ROLE_CORE)).sum().detach().cpu().item()) if E else 0
    matched_shell_n = int((matched & (role == _EDGE_ROLE_SHELL)).sum().detach().cpu().item()) if E else 0
    matched_static_n = int((matched & (role == _EDGE_ROLE_STATIC)).sum().detach().cpu().item()) if E else 0
    matched_hardneg_n = int((matched & (role == _EDGE_ROLE_HARDNEG)).sum().detach().cpu().item()) if E else 0
    matched_far_n = int((matched & (role == _EDGE_ROLE_FAR)).sum().detach().cpu().item()) if E else 0
    matched_n = max(int(matched.sum().detach().cpu().item()), 1)
    stats = {
        "loss_exist": float(loss_exist.detach().cpu().item()),
        "loss_type": float(loss_type.detach().cpu().item()),
        "loss_geom": float(loss_geom.detach().cpu().item()),
        "loss_rank": float(loss_rank.detach().cpu().item()),
        "loss_pos_score": float(loss_pos_score.detach().cpu().item()),
        "loss_exist_pos": float(loss_exist_pos.detach().cpu().item()),
        "loss_exist_neg": float(loss_exist_neg.detach().cpu().item()),
        "loss_type_pos": float(loss_type_pos.detach().cpu().item()),
        "loss_type_neg": float(loss_type_neg.detach().cpu().item()),
        "loss_lig_site": float(loss_lig_site.detach().cpu().item()),
        "loss_res_site": float(loss_res_site.detach().cpu().item()),
        "loss_is_finite": float(loss_finite),
        "logits_exist_finite": float(torch.isfinite(logits_exist).all().detach().cpu().item()) if E else 1.0,
        "logits_type_finite": float(torch.isfinite(logits_type).all().detach().cpu().item()) if E else 1.0,
        "geom_pred_finite": float(torch.isfinite(geom_pred).all().detach().cpu().item()) if E else 1.0,
        "lig_site_logits_finite": float(torch.isfinite(lig_site_logits_for_check).all().detach().cpu().item()) if torch.is_tensor(lig_site_logits_for_check) else 0.0,
        "res_site_logits_finite": float(torch.isfinite(res_site_logits_for_check).all().detach().cpu().item()) if torch.is_tensor(res_site_logits_for_check) else 0.0,
        "label_pair_n_raw": float(raw_label_pair_n),
        "label_pair_n": float(li_lab.numel()),
        "label_pair_filtered_invalid_holo_res_n": float(label_pair_filtered_invalid_n),
        "label_pair_filtered_oob_lig_n": float(label_pair_filtered_oob_lig_n),
        "label_pair_filtered_oob_res_n": float(label_pair_filtered_oob_res_n),
        "label_pair_filtered_cross_batch_n": float(label_pair_filtered_cross_batch_n),
        "label_pair_filtered_unrepresentable_n": float(label_pair_filtered_unrepresentable_n),
        "positive_holo_res_valid_frac": float(positive_holo_res_valid_frac),
        "terminal_label_representable_frac": float(float(li_lab.numel()) / max(label_pair_n_after_holo_filter, 1)),
        "label_type_pos_n": float(label_type_pos.detach().cpu().item()),
        "candidate_edge_n": float(E),
        "candidate_positive_edge_n": float(matched.sum().detach().cpu().item()),
        "positive_pair_candidate_recall": pair_recall,
        "positive_pair_missing_n": float(max(int(li_lab.numel()) - int(matched_label_unique.numel()), 0)),
        "positive_res_candidate_recall": res_recall,
        "positive_res_missing_n": float(max(int(label_res_unique.numel()) - int(matched_res.numel()), 0)),
        "positive_type_candidate_recall": type_recall,
        "positive_type_missing_n": float(max(float(label_type_pos.detach().cpu().item()) - float(matched_type_pos.detach().cpu().item()), 0.0)),
        "positive_type_class_recall_mean": float(sum(class_recalls) / max(len(class_recalls), 1)) if class_recalls else 0.0,
        "positive_type_class_recall_min": float(min(class_recalls)) if class_recalls else 0.0,
        "positive_type_class_label_n": float(class_label_n),
        "positive_candidate_core_n": float(matched_core_n),
        "positive_candidate_shell_n": float(matched_shell_n),
        "positive_candidate_static_n": float(matched_static_n),
        "positive_candidate_hardneg_n": float(matched_hardneg_n),
        "positive_candidate_far_n": float(matched_far_n),
        "positive_candidate_core_frac": float(matched_core_n / matched_n),
        "positive_candidate_shell_frac": float(matched_shell_n / matched_n),
        "positive_candidate_static_frac": float(matched_static_n / matched_n),
        "positive_candidate_hardneg_frac": float(matched_hardneg_n / matched_n),
        "positive_candidate_far_frac": float(matched_far_n / matched_n),
        "nci_loss_coverage_weight": float(coverage_weight),
        "nci_low_candidate_coverage": float(coverage_weight < 0.999),
        "positive_edge_frac": float(matched.to(torch.float32).mean().detach().cpu().item()) if E else 0.0,
        "type_negative_weight_effective_mean": float(type_neg_w.mean().detach().cpu().item()) if int(type_neg_w.numel()) > 0 else 0.0,
        "type_negative_edge_n": float((~matched).sum().detach().cpu().item()) if E else 0.0,
        "type_positive_edge_n": float(matched.sum().detach().cpu().item()) if E else 0.0,
        "geom_valid_n": float(geom_valid_n),
        "candidate_mode_full_lig_res": float(dense_mode and str(candidate_mode) == "full_lig_res"),
        "candidate_mode_full_ligres_compact": float(dense_mode and str(candidate_mode) == "full_ligres_compact"),
        "full_edge_n": float(E) if dense_mode and str(candidate_mode) == "full_lig_res" else 0.0,
        "full_pos_edge_n": float(matched.sum().detach().cpu().item()) if dense_mode and E else 0.0,
        "full_unlabeled_edge_n": float((~matched).sum().detach().cpu().item()) if dense_mode and E else 0.0,
        "full_pos_edge_frac": float(matched.to(torch.float32).mean().detach().cpu().item()) if dense_mode and E else 0.0,
        "dense_exist_neg_sampled_n": float(dense_exist_neg_mask.sum().detach().cpu().item()) if dense_mode else 0.0,
        "dense_type_neg_sampled_n": float(dense_type_neg_mask.sum().detach().cpu().item()) if dense_mode else 0.0,
        "dense_ohem_neg_n": float(dense_ohem_neg_n),
        "dense_core_neg_n": float(dense_core_neg_n),
        "dense_near_neg_n": float(dense_near_neg_n),
        "dense_pocket_neg_n": float(dense_pocket_neg_n),
        "dense_static_neg_n": float(dense_static_neg_n),
        "dense_far_neg_n": float(dense_far_neg_n),
        "dense_exist_train_edge_n": float(matched.sum().detach().cpu().item() + dense_exist_neg_mask.sum().detach().cpu().item()) if dense_mode else 0.0,
        "dense_type_train_edge_n": float(matched.sum().detach().cpu().item() + dense_type_neg_mask.sum().detach().cpu().item()) if dense_mode else 0.0,
        "top20_pair_precision_batch": float(top20_pair_precision_batch),
        "top50_pair_recall_batch": float(top50_pair_recall_batch),
        "mean_positive_rank_batch": float(mean_positive_rank_batch),
        "dense_mean_pos_score": float(dense_mean_pos_score),
        "dense_mean_hard_neg_score": float(dense_mean_hard_neg_score),
        "dense_rank_gap": float(dense_rank_gap),
        "dense_logit_rank_gap": float(dense_logit_rank_gap),
        "rank_pos_n": float(rank_pos_n),
        "rank_neg_n": float(rank_neg_n),
        "rank_pair_n": float(rank_pair_n),
        "exist_logit_pos_mean": float(exist_logit_pos_mean),
        "exist_logit_pos_std": float(exist_logit_pos_std),
        "exist_logit_neg_mean": float(exist_logit_neg_mean),
        "exist_logit_neg_std": float(exist_logit_neg_std),
        "type_true_logit_pos_mean": float(type_true_logit_pos_mean),
        "type_true_logit_pos_std": float(type_true_logit_pos_std),
        "type_false_logit_pos_mean": float(type_false_logit_pos_mean),
        "type_false_logit_pos_std": float(type_false_logit_pos_std),
        "type_neg_max_logit_mean": float(type_neg_max_logit_mean),
        "type_neg_max_logit_std": float(type_neg_max_logit_std),
        "score_pos_mean": float(score_pos_mean),
        "score_pos_std": float(score_pos_std),
        "score_neg_mean": float(score_neg_mean),
        "score_neg_std": float(score_neg_std),
        "rank_score_pos_mean": float(rank_score_pos_mean),
        "rank_score_pos_std": float(rank_score_pos_std),
        "rank_score_neg_mean": float(rank_score_neg_mean),
        "rank_score_neg_std": float(rank_score_neg_std),
    }
    stats.update(class_recall_stats)
    return total, stats


def count_trainable_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
