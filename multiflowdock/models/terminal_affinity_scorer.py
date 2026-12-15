from __future__ import annotations

"""Terminal / near-bound affinity value scorer for CoFlowDock.

This module is deliberately separate from the state-aware generator.  It reads a
frozen apo/seed Static Trunk prior plus terminal candidate geometry and predicts
a pAffinity value.  It is not an in-flow loss head and must not supervise
arbitrary intermediate ``x_t`` states.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .static_trunk_blocks import scatter_mean, scatter_sum
from .static_trunk_types import StaticApoLigandPriorOutput, static_nci_probability


_BASE_GEOM_EXTRA_DIM = 8
_EDGE_GLOBAL_STATS_DIM = 20
_ATOM_SITE_STATS_DIM = 12
_ATOM_GLOBAL_STATS_DIM = 8
_LIG_CHEM_DIM = 5
_STRAIN_STATS_DIM = 8
_STATIC_EDGE_EXTRA_DIM = 4
_EDGE_ROLE_NEAR = 0
_EDGE_ROLE_SHELL = 1
_EDGE_ROLE_STATIC = 2
_EDGE_ROLE_FAR = 3


def _rbf(distance: torch.Tensor, *, n: int = 32, dmax: float = 20.0) -> torch.Tensor:
    d = distance.to(torch.float32).view(-1, 1)
    centers = torch.linspace(0.0, float(dmax), int(n), device=d.device, dtype=d.dtype).view(1, -1)
    width = float(dmax) / max(int(n) - 1, 1)
    return torch.exp(-0.5 * ((d - centers) / max(width, 1e-4)) ** 2)


def _dihedral_angle(pos: torch.Tensor, quads: torch.Tensor) -> torch.Tensor:
    if quads.numel() == 0:
        return pos.new_zeros((0,))
    q = quads.to(device=pos.device, dtype=torch.long)
    p0, p1, p2, p3 = pos[q[:, 0]], pos[q[:, 1]], pos[q[:, 2]], pos[q[:, 3]]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1n = F.normalize(b1, dim=-1, eps=1e-8)
    v = b0 - (b0 * b1n).sum(dim=-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(dim=-1, keepdim=True) * b1n
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1n, v, dim=-1) * w).sum(dim=-1)
    return torch.atan2(y, x)


def _masked_softmax_pool(
    token: torch.Tensor,
    logits: torch.Tensor,
    batch: torch.Tensor,
    n_batch: int,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if token.numel() == 0:
        return token.new_zeros((int(n_batch), token.shape[-1] if token.ndim == 2 else 0))
    batch = batch.to(device=token.device, dtype=torch.long)
    logits = logits.view(-1).to(device=token.device, dtype=torch.float32)
    if torch.is_tensor(mask):
        mask = mask.to(device=token.device, dtype=torch.bool).view(-1)
    else:
        mask = torch.ones_like(logits, dtype=torch.bool)
    # Small per-complex loop keeps this dependency-free and avoids scatter max requirements.
    out = token.new_zeros((int(n_batch), int(token.shape[-1])))
    for b in range(int(n_batch)):
        m = (batch == b) & mask
        if bool(m.any()):
            w = torch.softmax(logits[m], dim=0).to(dtype=token.dtype).view(-1, 1)
            out[b] = (w * token[m]).sum(dim=0)
    return out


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


class AffinityPairBlock(nn.Module):
    """Sparse pairformer-lite update over selected ligand-residue edges."""

    def __init__(self, single_dim: int, pair_dim: int, ffn_dim: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.single_dim = int(single_dim)
        self.pair_dim = int(pair_dim)
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.lig_norm = nn.LayerNorm(single_dim)
        self.res_norm = nn.LayerNorm(single_dim)
        self.row_msg = _MLP(pair_dim, ffn_dim, single_dim, dropout=dropout)
        self.col_msg = _MLP(pair_dim, ffn_dim, single_dim, dropout=dropout)
        self.lig_update = _MLP(2 * single_dim, ffn_dim, single_dim, dropout=dropout)
        self.res_update = _MLP(2 * single_dim, ffn_dim, single_dim, dropout=dropout)
        self.pair_update = _MLP(pair_dim + 2 * single_dim, ffn_dim, pair_dim, dropout=dropout)
        self.intra_update = _MLP(pair_dim * 3, max(pair_dim, ffn_dim // 2), pair_dim, dropout=dropout)
        self.pair_scale = nn.Parameter(torch.full((1,), 0.10))
        self.single_scale = nn.Parameter(torch.full((1,), 0.10))

    def forward(
        self,
        lig: torch.Tensor,
        res: torch.Tensor,
        pair: torch.Tensor,
        edge_lig: torch.Tensor,
        edge_res: torch.Tensor,
        edge_gate: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if pair.numel() == 0:
            return lig, res, pair
        li = edge_lig.to(device=lig.device, dtype=torch.long)
        ri = edge_res.to(device=res.device, dtype=torch.long)
        z = self.pair_norm(pair)
        lig_msg = scatter_mean(self.row_msg(z), li, int(lig.shape[0]))
        res_msg = scatter_mean(self.col_msg(z), ri, int(res.shape[0]))
        lig = lig + self.single_scale * self.lig_update(torch.cat([self.lig_norm(lig), lig_msg], dim=-1))
        res = res + self.single_scale * self.res_update(torch.cat([self.res_norm(res), res_msg], dim=-1))
        gate = edge_gate.to(device=pair.device, dtype=pair.dtype).view(-1, 1) if torch.is_tensor(edge_gate) else 1.0
        pair = pair + self.pair_scale * gate * self.pair_update(torch.cat([z, lig[li], res[ri]], dim=-1))
        z2 = self.pair_norm(pair)
        same_lig = scatter_mean(z2, li, int(lig.shape[0]))[li]
        same_res = scatter_mean(z2, ri, int(res.shape[0]))[ri]
        pair = pair + self.pair_scale * gate * self.intra_update(torch.cat([z2, same_lig, same_res], dim=-1))
        return lig, res, pair


@dataclass
class TerminalAffinityScorerConfig:
    static_hidden: int = 256
    static_pair_hidden: int = 160
    single_dim: int = 352
    pair_dim: int = 352
    ffn_dim: int = 672
    n_layers: int = 5
    geom_rbf_n: int = 32
    geom_dmax: float = 20.0
    crop_radius: float = 10.0
    max_pair_edges: int = 4096
    pair_radius: float = 10.0
    contact_radius: float = 4.5
    static_top_edges: int = 768
    far_context_edges: int = 256
    dropout: float = 0.05
    predict_sigma: bool = True
    type_num_classes: int = 2  # Kd/Ki-like vs IC50-like
    use_protein_atom_site: bool = True
    atom_site_topk: int = 8
    atom_site_rbf_n: int = 16
    atom_site_hidden: int = 128
    atom_site_dim: int = 192
    atom_site_prot_feat_dim: int = 32
    use_local_equivariant_atom_site: bool = True
    local_eq_channels: int = 32
    # This is a seed-to-candidate conformational deformation proxy, not a
    # calibrated RDKit/MM ligand strain energy.
    use_ligand_strain: bool = True
    ligand_strain_hidden: int = 128
    ligand_strain_dim: int = 192
    ligand_torsion_rbf_n: int = 16
    ligand_bond_attr_dim: int = 8
    use_ligand_chem: bool = True
    use_protein_atom_feat: bool = True


class TerminalAffinityValueScorer(nn.Module):
    """Structure-aware pAffinity value scorer.

    Outputs:
      - ``p_affinity``: scalar pAffinity prediction.
      - ``affinity_log_sigma`` / ``affinity_sigma``: optional uncertainty.
      - ``affinity_type_logits``: Kd/Ki-like vs IC50-like auxiliary logits.

    Auxiliary diagnostics deliberately expose whether the supposedly
    structure/chemistry-aware inputs were actually present.  Silent fallbacks
    are dangerous for affinity training, so downstream logs should watch the
    ``*_used`` and coordinate sanity metrics in ``out["aux"]``.
    """

    def __init__(self, cfg: TerminalAffinityScorerConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if cfg is None:
            cfg = TerminalAffinityScorerConfig(**kwargs)
        self.cfg = cfg
        Hs = int(cfg.static_hidden)
        Zs = int(cfg.static_pair_hidden)
        H = int(cfg.single_dim)
        Z = int(cfg.pair_dim)
        prior_dim = 1 + 8 + 14 + 1 + _STATIC_EDGE_EXTRA_DIM
        geom_dim = int(cfg.geom_rbf_n) + _BASE_GEOM_EXTRA_DIM + _ATOM_SITE_STATS_DIM + _LIG_CHEM_DIM
        atom_site_in = int(cfg.atom_site_rbf_n) + 5 + 2 + _LIG_CHEM_DIM + int(cfg.atom_site_prot_feat_dim) + 4
        bond_in = 2 * int(cfg.ligand_torsion_rbf_n) + 2 + int(cfg.ligand_bond_attr_dim)
        torsion_in = int(cfg.ligand_torsion_rbf_n) + 3
        global_scalar_dim = _EDGE_GLOBAL_STATS_DIM + _ATOM_GLOBAL_STATS_DIM + _STRAIN_STATS_DIM
        local_eq_dim = int(cfg.atom_site_dim) + int(cfg.local_eq_channels)
        self.prior_dim = prior_dim
        self.geom_dim = geom_dim
        self.global_dim = 5 * Z + 4 * H + global_scalar_dim

        self.lig_adapter = nn.Sequential(nn.LayerNorm(Hs), nn.Linear(Hs, H), nn.SiLU(), nn.Linear(H, H))
        self.res_adapter = nn.Sequential(nn.LayerNorm(Hs), nn.Linear(Hs, H), nn.SiLU(), nn.Linear(H, H))
        self.bond_strain_encoder = _MLP(bond_in, int(cfg.ligand_strain_hidden), int(cfg.ligand_strain_dim), depth=3, dropout=float(cfg.dropout))
        self.torsion_strain_encoder = _MLP(torsion_in, int(cfg.ligand_strain_hidden), int(cfg.ligand_strain_dim), depth=3, dropout=float(cfg.dropout))
        self.strain_atom_proj = nn.Sequential(nn.LayerNorm(int(cfg.ligand_strain_dim)), nn.Linear(int(cfg.ligand_strain_dim), H), nn.SiLU(), nn.Linear(H, H))
        self.strain_pair_proj = nn.Sequential(nn.LayerNorm(int(cfg.ligand_strain_dim)), nn.Linear(int(cfg.ligand_strain_dim), int(cfg.ffn_dim)), nn.SiLU(), nn.Linear(int(cfg.ffn_dim), Z))
        self.strain_global_proj = nn.Sequential(nn.LayerNorm(int(cfg.ligand_strain_dim)), nn.Linear(int(cfg.ligand_strain_dim), H), nn.SiLU(), nn.Linear(H, H))
        self.atom_site_encoder = _MLP(atom_site_in, int(cfg.atom_site_hidden), int(cfg.atom_site_dim), depth=3, dropout=float(cfg.dropout))
        self.atom_site_attn = nn.Linear(int(cfg.atom_site_dim), 1)
        self.atom_site_proj = nn.Sequential(
            nn.LayerNorm(int(cfg.atom_site_dim)),
            nn.Linear(int(cfg.atom_site_dim), int(cfg.ffn_dim)),
            nn.SiLU(),
            nn.Linear(int(cfg.ffn_dim), Z),
        )
        self.local_eq_coeff = nn.Linear(int(cfg.atom_site_dim), int(cfg.local_eq_channels))
        self.local_eq_pair_proj = nn.Sequential(
            nn.LayerNorm(local_eq_dim),
            nn.Linear(local_eq_dim, int(cfg.ffn_dim)),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.ffn_dim), Z),
        )
        self.strain_atom_scale = nn.Parameter(torch.full((1,), 0.10))
        self.strain_pair_scale = nn.Parameter(torch.full((1,), 0.10))
        self.atom_site_scale = nn.Parameter(torch.full((1,), 0.10))
        self.local_eq_scale = nn.Parameter(torch.full((1,), 0.10))
        self.edge_role_emb = nn.Embedding(4, Z)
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
        self.blocks = nn.ModuleList(
            [AffinityPairBlock(H, Z, int(cfg.ffn_dim), dropout=float(cfg.dropout)) for _ in range(int(cfg.n_layers))]
        )
        self.contact_pool_gate = _MLP(Z + prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.nci_pool_gate = _MLP(Z + prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.static_prior_pool_gate = _MLP(Z + prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.atom_site_pool_gate = _MLP(Z + prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.local_eq_pool_gate = _MLP(Z + prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.edge_update_gate = _MLP(prior_dim + geom_dim, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.lig_pool_gate = _MLP(H, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.res_pool_gate = _MLP(H, int(cfg.ffn_dim), 1, dropout=float(cfg.dropout))
        self.value_body = nn.Sequential(
            nn.LayerNorm(self.global_dim),
            nn.Linear(self.global_dim, int(cfg.ffn_dim)),
            nn.SiLU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.ffn_dim), int(cfg.ffn_dim)),
            nn.SiLU(),
        )
        self.value_head = nn.Linear(int(cfg.ffn_dim), 1)
        self.sigma_head = nn.Linear(int(cfg.ffn_dim), 1) if bool(cfg.predict_sigma) else None
        self.type_head = nn.Linear(int(cfg.ffn_dim), int(cfg.type_num_classes))
        nn.init.normal_(self.edge_role_emb.weight, std=0.02)

    def _readout(self, body: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Legacy output contract; endpoint models override only this method."""
        value = self.value_head(body).view(-1)
        log_sigma = self.sigma_head(body).view(-1).clamp(-5.0, 3.0) if self.sigma_head is not None else value.new_zeros(value.shape)
        return {"p_affinity": value, "affinity_log_sigma": log_sigma,
                "affinity_sigma": F.softplus(log_sigma) + 1e-4,
                "affinity_type_logits": self.type_head(body)}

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
        fields = [
            lig_partial_charge,
            lig_is_hbond_donor,
            lig_is_hbond_acceptor,
            lig_is_aromatic,
            lig_is_hydrophobe,
        ]
        for j, x in enumerate(fields):
            if torch.is_tensor(x) and int(x.numel()) == int(n_atom):
                val = x.to(device=ref.device, dtype=ref.dtype).view(-1)
                out[:, j] = torch.tanh(val) if j == 0 else val.clamp(0, 1)
        return out

    def _fixed_width_feature(self, x: Optional[torch.Tensor], width: int, ref: torch.Tensor, n: int) -> torch.Tensor:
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

    def _atom_site_features(
        self,
        edge_lig: torch.Tensor,
        edge_res: torch.Tensor,
        candidate_lig_pos: torch.Tensor,
        *,
        edge_prior_summary: Optional[torch.Tensor] = None,
        lig_chem: Optional[torch.Tensor] = None,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        prot_atom_feat: Optional[torch.Tensor] = None,
        prot_atom_is_sidechain: Optional[torch.Tensor] = None,
        prot_atom_is_backbone: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        E = int(edge_lig.numel())
        stats = candidate_lig_pos.new_zeros((E, _ATOM_SITE_STATS_DIM))
        emb = candidate_lig_pos.new_zeros((E, int(self.cfg.atom_site_dim)))
        eq_emb = candidate_lig_pos.new_zeros((E, int(self.cfg.atom_site_dim) + int(self.cfg.local_eq_channels)))
        if (
            not bool(self.cfg.use_protein_atom_site)
            or E == 0
            or (not torch.is_tensor(candidate_prot_atom_pos))
            or (not torch.is_tensor(prot_atom_res_index))
            or int(candidate_prot_atom_pos.numel()) == 0
            or int(prot_atom_res_index.numel()) != int(candidate_prot_atom_pos.shape[0])
        ):
            return stats, emb, eq_emb
        atom_pos = candidate_prot_atom_pos.to(device=candidate_lig_pos.device, dtype=torch.float32)
        atom_res = prot_atom_res_index.to(device=candidate_lig_pos.device, dtype=torch.long).view(-1)
        valid = atom_res >= 0
        if torch.is_tensor(prot_atom_valid) and int(prot_atom_valid.numel()) == int(atom_res.numel()):
            valid = valid & prot_atom_valid.to(device=candidate_lig_pos.device).view(-1).bool()
        is_sc = torch.zeros_like(valid, dtype=torch.bool)
        is_bb = torch.zeros_like(valid, dtype=torch.bool)
        if torch.is_tensor(prot_atom_is_sidechain) and int(prot_atom_is_sidechain.numel()) == int(atom_res.numel()):
            is_sc = prot_atom_is_sidechain.to(device=candidate_lig_pos.device).view(-1).bool()
        if torch.is_tensor(prot_atom_is_backbone) and int(prot_atom_is_backbone.numel()) == int(atom_res.numel()):
            is_bb = prot_atom_is_backbone.to(device=candidate_lig_pos.device).view(-1).bool()
        if not bool(valid.any()):
            return stats, emb, eq_emb
        prot_feat = self._fixed_width_feature(
            prot_atom_feat if bool(self.cfg.use_protein_atom_feat) else None,
            int(self.cfg.atom_site_prot_feat_dim),
            candidate_lig_pos,
            int(atom_res.numel()),
        )
        if torch.is_tensor(lig_chem) and lig_chem.shape == (int(candidate_lig_pos.shape[0]), _LIG_CHEM_DIM):
            lig_chem_all = lig_chem.to(device=candidate_lig_pos.device, dtype=candidate_lig_pos.dtype)
        else:
            lig_chem_all = candidate_lig_pos.new_zeros((int(candidate_lig_pos.shape[0]), _LIG_CHEM_DIM))
        if torch.is_tensor(edge_prior_summary) and edge_prior_summary.shape == (E, 4):
            prior_summary = edge_prior_summary.to(device=candidate_lig_pos.device, dtype=candidate_lig_pos.dtype)
        else:
            prior_summary = candidate_lig_pos.new_zeros((E, 4))
        dmax = float(self.cfg.geom_dmax)
        tau = 0.50
        topk_cfg = max(1, int(self.cfg.atom_site_topk))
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
            nearest_sc = is_sc[a_idx[arg]].to(min_all.dtype)
            nearest_bb = is_bb[a_idx[arg]].to(min_all.dtype)
            atom_count = torch.full_like(min_all, float(a_idx.numel()))
            stats[e_idx, 0] = min_all.clamp(max=dmax).to(stats.dtype)
            stats[e_idx, 1] = softmin.clamp(max=dmax).to(stats.dtype)
            stats[e_idx, 2] = min_sc.clamp(max=dmax).to(stats.dtype)
            stats[e_idx, 3] = min_bb.clamp(max=dmax).to(stats.dtype)
            stats[e_idx, 4] = (min_sc - min_bb).clamp(min=-dmax, max=dmax).to(stats.dtype)
            stats[e_idx, 5] = (d < 3.5).sum(dim=-1).to(stats.dtype).clamp_max(8.0) / 8.0
            stats[e_idx, 6] = (d < 4.5).sum(dim=-1).to(stats.dtype).clamp_max(12.0) / 12.0
            stats[e_idx, 7] = (d < 2.0).sum(dim=-1).to(stats.dtype).clamp_max(4.0) / 4.0
            stats[e_idx, 8] = nearest_sc.to(stats.dtype)
            stats[e_idx, 9] = nearest_bb.to(stats.dtype)
            stats[e_idx, 10] = 1.0
            stats[e_idx, 11] = atom_count.clamp_max(16.0).to(stats.dtype) / 16.0

            k = min(topk_cfg, int(a_idx.numel()))
            top_d, top_j = torch.topk(d, k=k, dim=-1, largest=False)
            flat_atom = a_idx[top_j.reshape(-1)]
            flat_dist = top_d.reshape(-1)
            Er = int(e_idx.numel())
            lig_rep = lig_chem_all[edge_lig[e_idx]].repeat_interleave(k, dim=0)
            prior_rep = prior_summary[e_idx].repeat_interleave(k, dim=0)
            prot_rep = prot_feat[flat_atom]
            site_flags = torch.stack([
                flat_dist,
                (flat_dist < 2.0).to(flat_dist.dtype),
                (flat_dist < 3.5).to(flat_dist.dtype),
                (flat_dist < 4.5).to(flat_dist.dtype),
                (flat_dist < 6.0).to(flat_dist.dtype),
                is_sc[flat_atom].to(flat_dist.dtype),
                is_bb[flat_atom].to(flat_dist.dtype),
            ], dim=-1).to(dtype=candidate_lig_pos.dtype)
            site_in = torch.cat([
                _rbf(flat_dist, n=int(self.cfg.atom_site_rbf_n), dmax=float(self.cfg.geom_dmax)).to(dtype=candidate_lig_pos.dtype),
                site_flags,
                lig_rep.to(dtype=candidate_lig_pos.dtype),
                prot_rep.to(dtype=candidate_lig_pos.dtype),
                prior_rep.to(dtype=candidate_lig_pos.dtype),
            ], dim=-1)
            h = self.atom_site_encoder(site_in).view(Er, k, int(self.cfg.atom_site_dim))
            attn = self.atom_site_attn(h).view(Er, k) - 0.20 * top_d.to(dtype=h.dtype)
            w = torch.softmax(attn, dim=-1).unsqueeze(-1)
            emb[e_idx] = (w * h).sum(dim=1).to(dtype=emb.dtype)
            if bool(self.cfg.use_local_equivariant_atom_site) and int(self.cfg.local_eq_channels) > 0:
                lig_for_site = edge_lig[e_idx].repeat_interleave(k)
                rel = atom_pos[flat_atom] - candidate_lig_pos[lig_for_site].to(dtype=torch.float32)
                unit = F.normalize(rel, dim=-1, eps=1e-6).view(Er, k, 1, 3)
                coeff = self.local_eq_coeff(h).to(dtype=torch.float32)
                vec = (w.to(dtype=torch.float32).unsqueeze(-1) * coeff.unsqueeze(-1) * unit).sum(dim=1)
                vec_norm = vec.square().sum(dim=-1).clamp_min(1e-12).sqrt().to(dtype=emb.dtype)
            else:
                vec_norm = emb.new_zeros((Er, int(self.cfg.local_eq_channels)))
            eq_emb[e_idx] = torch.cat([emb[e_idx], vec_norm], dim=-1).to(dtype=eq_emb.dtype)
        return stats, emb, eq_emb

    def _ligand_strain_features(
        self,
        candidate_lig_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        *,
        lig_atom_pos_seed: Optional[torch.Tensor] = None,
        lig_bond_edge_index: Optional[torch.Tensor] = None,
        lig_bond_edge_attr: Optional[torch.Tensor] = None,
        torsion_dihedral_quads: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_atom = int(candidate_lig_pos.shape[0])
        n_batch = int(atom_batch.max().item()) + 1 if atom_batch.numel() else 0
        atom_feat = candidate_lig_pos.new_zeros((n_atom, int(self.cfg.ligand_strain_dim)))
        stats = candidate_lig_pos.new_zeros((n_batch, _STRAIN_STATS_DIM))
        if (not bool(self.cfg.use_ligand_strain)) or not (torch.is_tensor(lig_atom_pos_seed) and lig_atom_pos_seed.shape == candidate_lig_pos.shape):
            return atom_feat, stats
        seed = lig_atom_pos_seed.to(device=candidate_lig_pos.device, dtype=torch.float32)
        cand = candidate_lig_pos.to(torch.float32)
        if torch.is_tensor(lig_bond_edge_index) and lig_bond_edge_index.ndim == 2 and int(lig_bond_edge_index.shape[0]) == 2:
            edge = lig_bond_edge_index.to(device=candidate_lig_pos.device, dtype=torch.long)
            u, v = edge[0], edge[1]
            valid = (u >= 0) & (v >= 0) & (u < n_atom) & (v < n_atom) & (u != v)
            bond_attr = None
            if torch.is_tensor(lig_bond_edge_attr) and lig_bond_edge_attr.ndim >= 1 and int(lig_bond_edge_attr.shape[0]) == int(valid.numel()):
                bond_attr = lig_bond_edge_attr.to(device=candidate_lig_pos.device, dtype=candidate_lig_pos.dtype)
            u, v = u[valid], v[valid]
            if torch.is_tensor(bond_attr):
                bond_attr = bond_attr[valid]
            if u.numel() > 0:
                lo = torch.minimum(u, v)
                hi = torch.maximum(u, v)
                key = lo * max(n_atom, 1) + hi
                order = torch.argsort(key)
                sorted_key = key[order]
                first_mask = torch.ones_like(sorted_key, dtype=torch.bool)
                first_mask[1:] = sorted_key[1:] != sorted_key[:-1]
                sel = order[first_mask]
                u, v = u[sel], v[sel]
                if torch.is_tensor(bond_attr):
                    bond_attr = bond_attr[sel]
                d_seed = (seed[u] - seed[v]).norm(dim=-1)
                d_cand = (cand[u] - cand[v]).norm(dim=-1)
                signed_delta = d_cand - d_seed
                delta = signed_delta.abs()
                attr = self._fixed_width_feature(bond_attr, int(self.cfg.ligand_bond_attr_dim), candidate_lig_pos, int(u.numel()))
                bond_in = torch.cat([
                    _rbf(d_seed, n=int(self.cfg.ligand_torsion_rbf_n), dmax=3.0).to(dtype=candidate_lig_pos.dtype),
                    _rbf(d_cand, n=int(self.cfg.ligand_torsion_rbf_n), dmax=3.0).to(dtype=candidate_lig_pos.dtype),
                    torch.stack([delta, signed_delta], dim=-1).to(dtype=candidate_lig_pos.dtype),
                    attr.to(dtype=candidate_lig_pos.dtype),
                ], dim=-1)
                h_bond = self.bond_strain_encoder(bond_in)
                idx = torch.cat([u, v], dim=0)
                val = torch.cat([h_bond, h_bond], dim=0).to(dtype=atom_feat.dtype)
                atom_sum = atom_feat.new_zeros((n_atom, int(self.cfg.ligand_strain_dim)))
                atom_cnt = atom_feat.new_zeros((n_atom, 1))
                atom_sum.index_add_(0, idx, val)
                atom_cnt.index_add_(0, idx, torch.ones((int(idx.numel()), 1), device=atom_feat.device, dtype=atom_feat.dtype))
                atom_feat = atom_feat + atom_sum / atom_cnt.clamp_min(1.0)
                b_batch = atom_batch[u].to(torch.long)
                stats[:, 0] = scatter_mean(delta.view(-1, 1), b_batch, n_batch).view(-1)
                bmax = stats[:, 1].new_zeros((n_batch,))
                bmax.scatter_reduce_(0, b_batch, delta, reduce="amax", include_self=True)
                stats[:, 1] = bmax
                stats[:, 4] = scatter_mean((delta > 0.15).to(delta.dtype).view(-1, 1), b_batch, n_batch).view(-1)
        if torch.is_tensor(torsion_dihedral_quads) and torsion_dihedral_quads.ndim == 2 and int(torsion_dihedral_quads.shape[-1]) == 4:
            q = torsion_dihedral_quads.to(device=candidate_lig_pos.device, dtype=torch.long)
            valid = (q >= 0).all(dim=-1) & (q < n_atom).all(dim=-1)
            q = q[valid]
            if q.numel() > 0:
                seed_t = _dihedral_angle(seed, q)
                cand_t = _dihedral_angle(cand, q)
                signed_delta = torch.atan2(torch.sin(cand_t - seed_t), torch.cos(cand_t - seed_t))
                delta = signed_delta.abs()
                tor_in = torch.cat([
                    torch.stack([torch.sin(signed_delta), torch.cos(signed_delta), delta], dim=-1).to(dtype=candidate_lig_pos.dtype),
                    _rbf(delta, n=int(self.cfg.ligand_torsion_rbf_n), dmax=3.14159).to(dtype=candidate_lig_pos.dtype),
                ], dim=-1)
                h_tor = self.torsion_strain_encoder(tor_in)
                idx = q.reshape(-1)
                val = h_tor.view(-1, 1, int(self.cfg.ligand_strain_dim)).expand(-1, 4, -1).reshape(-1, int(self.cfg.ligand_strain_dim)).to(dtype=atom_feat.dtype)
                tor_sum = atom_feat.new_zeros((n_atom, int(self.cfg.ligand_strain_dim)))
                tor_cnt = atom_feat.new_zeros((n_atom, 1))
                tor_sum.index_add_(0, idx, val)
                tor_cnt.index_add_(0, idx, torch.ones((int(idx.numel()), 1), device=atom_feat.device, dtype=atom_feat.dtype))
                atom_feat = atom_feat + tor_sum / tor_cnt.clamp_min(1.0)
                t_batch = atom_batch[q[:, 0]].to(torch.long)
                stats[:, 2] = scatter_mean(delta.view(-1, 1), t_batch, n_batch).view(-1)
                tmax = stats[:, 3].new_zeros((n_batch,))
                tmax.scatter_reduce_(0, t_batch, delta, reduce="amax", include_self=True)
                stats[:, 3] = tmax
                stats[:, 5] = scatter_mean((delta > 0.50).to(delta.dtype).view(-1, 1), t_batch, n_batch).view(-1)
        strain_norm = atom_feat.norm(dim=-1)
        stats[:, 6] = scatter_mean(strain_norm.view(-1, 1), atom_batch.to(torch.long), n_batch).view(-1) if n_atom > 0 else stats[:, 6]
        smax = stats[:, 7].new_zeros((n_batch,))
        if n_atom > 0:
            smax.scatter_reduce_(0, atom_batch.to(torch.long), strain_norm, reduce="amax", include_self=True)
            stats[:, 7] = smax
        return atom_feat.to(candidate_lig_pos.dtype), stats.to(candidate_lig_pos.dtype)

    def _select_edges(
        self,
        static_prior: StaticApoLigandPriorOutput,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        candidate_res_valid: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        device = candidate_lig_pos.device
        atom_batch_d = atom_batch.to(device=device, dtype=torch.long)
        res_batch_d = res_batch.to(device=device, dtype=torch.long)
        edge_lig_all: list[torch.Tensor] = []
        edge_res_all: list[torch.Tensor] = []
        edge_dist_all: list[torch.Tensor] = []
        edge_role_all: list[torch.Tensor] = []
        n_batch = int(max(int(atom_batch_d.max().item()) if atom_batch_d.numel() else -1, int(res_batch_d.max().item()) if res_batch_d.numel() else -1) + 1)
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
        pair_radius = float(getattr(cfg, "pair_radius", cfg.crop_radius))
        contact_radius = float(getattr(cfg, "contact_radius", 4.5))
        atom_pos_all: Optional[torch.Tensor] = None
        atom_res_all: Optional[torch.Tensor] = None
        atom_batch_all: Optional[torch.Tensor] = None
        atom_valid_all: Optional[torch.Tensor] = None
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
                in_res = (atom_res_all >= 0) & (atom_res_all < int(res_batch_d.numel()))
                if bool(in_res.any()):
                    atom_batch_all[in_res] = res_batch_d[atom_res_all[in_res]]
        for b in range(n_batch):
            li = torch.nonzero(atom_batch_d == b, as_tuple=False).view(-1)
            ri = torch.nonzero(res_batch_d == b, as_tuple=False).view(-1)
            if candidate_res_valid is not None:
                ri = ri[candidate_res_valid[ri]]
            if li.numel() == 0 or ri.numel() == 0:
                continue
            lig_pos = candidate_lig_pos[li].to(torch.float32)
            res_pos = candidate_res_pos[ri].to(torch.float32)
            d = torch.cdist(lig_pos, res_pos)
            geo_mask = d <= pair_radius
            geo_l_local, geo_r_local = torch.nonzero(geo_mask, as_tuple=True)
            if geo_l_local.numel() > 0:
                ll_grid = li[geo_l_local]
                rr_grid = ri[geo_r_local]
                dd_grid = d[geo_l_local, geo_r_local]
                role_grid = torch.where(
                    dd_grid <= contact_radius,
                    torch.full_like(ll_grid, _EDGE_ROLE_NEAR),
                    torch.full_like(ll_grid, _EDGE_ROLE_SHELL),
                )
            else:
                # Terminal affinity should usually have near holo geometry, but
                # keep a tiny nearest fallback so rare malformed/cropped samples
                # still produce a finite scorer output.
                flat = d.reshape(-1)
                keep_n = min(int(flat.numel()), max(1, min(256, int(cfg.max_pair_edges) // 8)))
                keep = torch.topk(-flat, k=keep_n, largest=True).indices
                geo_l_local = keep // int(ri.numel())
                geo_r_local = keep % int(ri.numel())
                ll_grid = li[geo_l_local]
                rr_grid = ri[geo_r_local]
                dd_grid = d[geo_l_local, geo_r_local]
                role_grid = torch.full_like(ll_grid, _EDGE_ROLE_FAR)

            if atom_pos_all is not None and atom_res_all is not None and atom_batch_all is not None and atom_valid_all is not None:
                pa = torch.nonzero(atom_valid_all & (atom_batch_all == b), as_tuple=False).view(-1)
                if pa.numel() > 0:
                    d_la = torch.cdist(lig_pos, atom_pos_all[pa])
                    atom_mask = d_la <= pair_radius
                    atom_l_local, atom_a_local = torch.nonzero(atom_mask, as_tuple=True)
                    if atom_l_local.numel() > 0:
                        flat_atom = pa[atom_a_local]
                        rr_atom = atom_res_all[flat_atom]
                        ok = (rr_atom >= 0) & (rr_atom < int(candidate_res_pos.shape[0]))
                        if candidate_res_valid is not None:
                            idx = torch.nonzero(ok, as_tuple=False).view(-1)
                            ok[idx] &= candidate_res_valid[rr_atom[idx]]
                        if bool(ok.any()):
                            ok_idx = torch.nonzero(ok, as_tuple=False).view(-1)
                            batch_ok = res_batch_d[rr_atom[ok_idx]] == b
                            ok2 = torch.zeros_like(ok)
                            ok2[ok_idx] = batch_ok
                            ok = ok2
                        if bool(ok.any()):
                            atom_l_local = atom_l_local[ok]
                            atom_a_local = atom_a_local[ok]
                            rr_atom = rr_atom[ok]
                            dd_atom = d_la[atom_l_local, atom_a_local]
                            ll_atom = li[atom_l_local]
                            role_atom = torch.where(
                                dd_atom <= contact_radius,
                                torch.full_like(ll_atom, _EDGE_ROLE_NEAR),
                                torch.full_like(ll_atom, _EDGE_ROLE_SHELL),
                            )
                            ll_grid = torch.cat([ll_grid, ll_atom], dim=0)
                            rr_grid = torch.cat([rr_grid, rr_atom], dim=0)
                            dd_grid = torch.cat([dd_grid, dd_atom], dim=0)
                            role_grid = torch.cat([role_grid, role_atom], dim=0)

            sm = torch.zeros((int(static_l.numel()),), device=device, dtype=torch.bool)
            if static_l.numel() > 0:
                sm = atom_batch_d[static_l] == b
                if candidate_res_valid is not None:
                    sm &= candidate_res_valid[static_r]
            if bool(sm.any()):
                ll_static = static_l[sm]
                rr_static = static_r[sm]
                dd_static = (candidate_lig_pos[ll_static].to(torch.float32) - candidate_res_pos[rr_static].to(torch.float32)).norm(dim=-1)
                route_static = route[rr_static] if route.numel() == res_batch.numel() else torch.zeros_like(dd_static)
                contact_static = static_contact_source
                contact_static = contact_static[sm] if contact_static.numel() == static_l.numel() else torch.zeros_like(dd_static)
                nci_static = static_prior.nci_logits.to(device=device, dtype=torch.float32)
                nci_available = bool(getattr(static_prior, "nci_available", True))
                if nci_available and nci_static.ndim == 2 and int(nci_static.shape[0]) == int(static_l.numel()):
                    nci_score = static_nci_probability(nci_static[sm], available=True)
                else:
                    nci_score = torch.zeros_like(dd_static)
                static_score = (
                    3.0 * (dd_static <= float(cfg.crop_radius)).to(dd_static.dtype)
                    + 2.0 * (dd_static <= 6.0).to(dd_static.dtype)
                    + torch.sigmoid(contact_static)
                    + 0.5 * nci_score
                    + 0.10 * route_static
                    - 0.05 * dd_static
                )
                static_near = dd_static <= pair_radius
                static_top_edges = max(0, int(getattr(cfg, "static_top_edges", max(128, int(cfg.max_pair_edges) // 4))))
                if bool(static_near.any()) and static_top_edges > 0:
                    idx = torch.nonzero(static_near, as_tuple=False).view(-1)
                    keep_n = min(int(idx.numel()), static_top_edges)
                    if idx.numel() > keep_n:
                        idx = idx[torch.topk(static_score[idx], k=keep_n, largest=True).indices]
                    ll_grid = torch.cat([ll_grid, ll_static[idx]], dim=0)
                    rr_grid = torch.cat([rr_grid, rr_static[idx]], dim=0)
                    dd_grid = torch.cat([dd_grid, dd_static[idx]], dim=0)
                    role_grid = torch.cat([role_grid, torch.full_like(ll_static[idx], _EDGE_ROLE_STATIC)], dim=0)
                far_budget = max(0, int(getattr(cfg, "far_context_edges", 0)))
                static_far = dd_static > pair_radius
                if bool(static_far.any()) and far_budget > 0:
                    idx = torch.nonzero(static_far, as_tuple=False).view(-1)
                    keep_n = min(int(idx.numel()), far_budget)
                    if idx.numel() > keep_n:
                        idx = idx[torch.topk(static_score[idx], k=keep_n, largest=True).indices]
                    ll_grid = torch.cat([ll_grid, ll_static[idx]], dim=0)
                    rr_grid = torch.cat([rr_grid, rr_static[idx]], dim=0)
                    dd_grid = torch.cat([dd_grid, dd_static[idx]], dim=0)
                    role_grid = torch.cat([role_grid, torch.full_like(ll_static[idx], _EDGE_ROLE_FAR)], dim=0)
            key = ll_grid.to(torch.long) * int(candidate_res_pos.shape[0]) + rr_grid.to(torch.long)
            uniq_key, inv = torch.unique(key, sorted=False, return_inverse=True)
            priority = (
                100.0 * (role_grid == _EDGE_ROLE_NEAR).to(dd_grid.dtype)
                + 70.0 * (role_grid == _EDGE_ROLE_SHELL).to(dd_grid.dtype)
                + 50.0 * (role_grid == _EDGE_ROLE_STATIC).to(dd_grid.dtype)
                + 10.0 * (role_grid == _EDGE_ROLE_FAR).to(dd_grid.dtype)
                - 0.05 * dd_grid
            )
            best_score = priority.new_full((int(uniq_key.numel()),), -1.0e9)
            best_score.scatter_reduce_(0, inv, priority, reduce="amax", include_self=True)
            is_best = priority >= (best_score[inv] - 1e-6)
            best_candidates = torch.nonzero(is_best, as_tuple=False).view(-1)
            first = torch.full((uniq_key.numel(),), int(key.numel()), device=device, dtype=torch.long)
            first.scatter_reduce_(0, inv[best_candidates], best_candidates, reduce="amin", include_self=True)
            first = first[first < int(key.numel())]
            ll_grid = ll_grid[first]
            rr_grid = rr_grid[first]
            dd_grid = dd_grid[first]
            role_grid = role_grid[first]
            if ll_grid.numel() > int(cfg.max_pair_edges):
                route_score = route[rr_grid] if route.numel() == res_batch.numel() else torch.zeros_like(dd_grid)
                score = (
                    20.0 * (role_grid == _EDGE_ROLE_NEAR).to(dd_grid.dtype)
                    + 12.0 * (role_grid == _EDGE_ROLE_SHELL).to(dd_grid.dtype)
                    + 8.0 * (role_grid == _EDGE_ROLE_STATIC).to(dd_grid.dtype)
                    + 2.0 * (role_grid == _EDGE_ROLE_FAR).to(dd_grid.dtype)
                    + 8.0 * (dd_grid <= contact_radius).to(dd_grid.dtype)
                    + 5.0 * (dd_grid <= pair_radius).to(dd_grid.dtype)
                    + 0.15 * route_score
                    - 0.05 * dd_grid
                )
                keep = torch.topk(score, k=int(cfg.max_pair_edges), largest=True).indices
                ll_grid, rr_grid, dd_grid = ll_grid[keep], rr_grid[keep], dd_grid[keep]
                role_grid = role_grid[keep]
            edge_lig_all.append(ll_grid)
            edge_res_all.append(rr_grid)
            edge_dist_all.append(dd_grid)
            edge_role_all.append(role_grid)
        if not edge_lig_all:
            z = torch.zeros((0,), device=device, dtype=torch.long)
            return z, z, candidate_lig_pos.new_zeros((0,)), z
        return torch.cat(edge_lig_all, dim=0), torch.cat(edge_res_all, dim=0), torch.cat(edge_dist_all, dim=0), torch.cat(edge_role_all, dim=0)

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
        candidate_res_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = candidate_lig_pos.device
        dtype = candidate_lig_pos.dtype
        n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        out = {
            "raw_lig_res_min_dist": candidate_lig_pos.new_full((n_batch,), float(self.cfg.geom_dmax)),
            "raw_lig_res_contact4p5_pair_count": candidate_lig_pos.new_zeros((n_batch,)),
            "raw_lig_res_contact10_res_count": candidate_lig_pos.new_zeros((n_batch,)),
            "raw_lig_res_contact10_res_frac": candidate_lig_pos.new_zeros((n_batch,)),
            "raw_lig_prot_atom_min_dist": candidate_lig_pos.new_full((n_batch,), float(self.cfg.geom_dmax)),
            "raw_lig_prot_atom_contact4p5_pair_count": candidate_lig_pos.new_zeros((n_batch,)),
            "raw_lig_prot_atom_contact4p5_atom_count": candidate_lig_pos.new_zeros((n_batch,)),
            "raw_lig_prot_atom_contact4p5_atom_frac": candidate_lig_pos.new_zeros((n_batch,)),
        }
        for b in range(n_batch):
            li = torch.nonzero(atom_batch.to(device=device) == b, as_tuple=False).view(-1)
            ri = torch.nonzero(res_batch.to(device=device) == b, as_tuple=False).view(-1)
            if candidate_res_valid is not None:
                ri = ri[candidate_res_valid[ri]]
            if li.numel() > 0 and ri.numel() > 0:
                d_lr = torch.cdist(candidate_lig_pos[li].to(torch.float32), candidate_res_pos[ri].to(torch.float32))
                res_min = d_lr.min(dim=0).values
                out["raw_lig_res_min_dist"][b] = d_lr.min().to(dtype)
                out["raw_lig_res_contact4p5_pair_count"][b] = (d_lr < 4.5).sum().to(dtype)
                out["raw_lig_res_contact10_res_count"][b] = (res_min <= float(self.cfg.crop_radius)).sum().to(dtype)
                out["raw_lig_res_contact10_res_frac"][b] = (res_min <= float(self.cfg.crop_radius)).to(dtype).mean()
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
            if li.numel() == 0 or pa.numel() == 0:
                continue
            d_la = torch.cdist(candidate_lig_pos[li].to(torch.float32), atom_pos[pa])
            atom_min = d_la.min(dim=0).values
            out["raw_lig_prot_atom_min_dist"][b] = d_la.min().to(dtype)
            out["raw_lig_prot_atom_contact4p5_pair_count"][b] = (d_la < 4.5).sum().to(dtype)
            out["raw_lig_prot_atom_contact4p5_atom_count"][b] = (atom_min <= 4.5).sum().to(dtype)
            out["raw_lig_prot_atom_contact4p5_atom_frac"][b] = (atom_min <= 4.5).to(dtype).mean()
        return out

    def forward(
        self,
        *,
        static_prior: StaticApoLigandPriorOutput,
        candidate_lig_pos: torch.Tensor,
        candidate_res_pos: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: torch.Tensor,
        candidate_res_valid: Optional[torch.Tensor] = None,
        candidate_prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        prot_atom_valid: Optional[torch.Tensor] = None,
        prot_atom_feat: Optional[torch.Tensor] = None,
        prot_atom_is_sidechain: Optional[torch.Tensor] = None,
        prot_atom_is_backbone: Optional[torch.Tensor] = None,
        lig_atom_pos_seed: Optional[torch.Tensor] = None,
        lig_bond_edge_index: Optional[torch.Tensor] = None,
        lig_bond_edge_attr: Optional[torch.Tensor] = None,
        torsion_dihedral_quads: Optional[torch.Tensor] = None,
        lig_partial_charge: Optional[torch.Tensor] = None,
        lig_is_hbond_donor: Optional[torch.Tensor] = None,
        lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        lig_is_aromatic: Optional[torch.Tensor] = None,
        lig_is_hydrophobe: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        device = candidate_lig_pos.device
        nci_available = bool(getattr(static_prior, "nci_available", True))
        atom_batch = atom_batch.to(device=device, dtype=torch.long)
        res_batch = res_batch.to(device=device, dtype=torch.long)
        candidate_res_pos = candidate_res_pos.to(device=device, dtype=candidate_lig_pos.dtype)
        if candidate_res_valid is not None:
            candidate_res_valid = candidate_res_valid.to(device=device, dtype=torch.bool).view(-1)
            if candidate_res_valid.numel() != candidate_res_pos.shape[0]:
                raise ValueError("AFFINITY_RESIDUE_VALID_SHAPE")
        n_batch = int(max(int(atom_batch.max().item()) if atom_batch.numel() else -1, int(res_batch.max().item()) if res_batch.numel() else -1) + 1)
        raw_geom_aux = self._raw_geometry_audit(
            candidate_lig_pos,
            candidate_res_pos,
            atom_batch,
            res_batch,
            candidate_prot_atom_pos=candidate_prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            prot_atom_valid=prot_atom_valid,
            candidate_res_valid=candidate_res_valid,
        )
        lig = self.lig_adapter(static_prior.s_lig.to(device=device, dtype=candidate_lig_pos.dtype))
        res = self.res_adapter(static_prior.s_res.to(device=device, dtype=candidate_lig_pos.dtype))
        prot_atom_feat_used = bool(
            bool(self.cfg.use_protein_atom_feat)
            and torch.is_tensor(prot_atom_feat)
            and torch.is_tensor(candidate_prot_atom_pos)
            and prot_atom_feat.ndim >= 2
            and int(prot_atom_feat.shape[0]) == int(candidate_prot_atom_pos.shape[0])
        )
        sidechain_flag_used = bool(
            torch.is_tensor(prot_atom_is_sidechain)
            and torch.is_tensor(candidate_prot_atom_pos)
            and int(prot_atom_is_sidechain.numel()) == int(candidate_prot_atom_pos.shape[0])
        )
        backbone_flag_used = bool(
            torch.is_tensor(prot_atom_is_backbone)
            and torch.is_tensor(candidate_prot_atom_pos)
            and int(prot_atom_is_backbone.numel()) == int(candidate_prot_atom_pos.shape[0])
        )
        seed_ok = torch.is_tensor(lig_atom_pos_seed) and lig_atom_pos_seed.shape == candidate_lig_pos.shape
        bond_ok = (
            seed_ok
            and torch.is_tensor(lig_bond_edge_index)
            and lig_bond_edge_index.ndim == 2
            and int(lig_bond_edge_index.shape[0]) == 2
            and int(lig_bond_edge_index.numel()) > 0
        )
        torsion_ok = (
            seed_ok
            and torch.is_tensor(torsion_dihedral_quads)
            and torsion_dihedral_quads.ndim == 2
            and int(torsion_dihedral_quads.shape[-1]) == 4
            and int(torsion_dihedral_quads.numel()) > 0
        )
        strain_atom, strain_stats = self._ligand_strain_features(
            candidate_lig_pos,
            atom_batch,
            lig_atom_pos_seed=lig_atom_pos_seed,
            lig_bond_edge_index=lig_bond_edge_index,
            lig_bond_edge_attr=lig_bond_edge_attr,
            torsion_dihedral_quads=torsion_dihedral_quads,
        )
        if strain_atom.shape[0] == lig.shape[0]:
            lig = lig + self.strain_atom_scale * self.strain_atom_proj(strain_atom.to(dtype=lig.dtype))
        edge_lig, edge_res, edge_dist, edge_role = self._select_edges(
            static_prior,
            candidate_lig_pos,
            candidate_res_pos,
            atom_batch,
            res_batch,
            candidate_prot_atom_pos=candidate_prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            prot_atom_valid=prot_atom_valid,
            candidate_res_valid=candidate_res_valid,
        )
        Zs = int(self.cfg.static_pair_hidden)
        if edge_lig.numel() == 0:
            body = self.value_body(candidate_lig_pos.new_zeros((n_batch, int(self.global_dim))))
            out = self._readout(body)
            if return_aux:
                z = body.new_zeros((n_batch,))
                out["aux"] = {
                    "n_edges": z,
                    "static_edge_frac": z,
                    "contact_edge_frac": z,
                    "clash_edge_frac": z,
                    "near_edge_frac": z,
                    "shell_edge_frac": z,
                    "static_prior_edge_frac": z,
                    "far_context_edge_frac": z,
                    "local_eq_atomsite_used": z + float(bool(self.cfg.use_local_equivariant_atom_site)),
                    "local_eq_pool_edge_frac": z,
                    "atom_site_valid_frac": z,
                    "protein_atom_feat_used": z + float(prot_atom_feat_used),
                    "sidechain_flag_used": z + float(sidechain_flag_used),
                    "backbone_flag_used": z + float(backbone_flag_used),
                    "ligand_chem_used": z,
                    "ligand_deformation_used": z + float(bool(bond_ok or torsion_ok)),
                    "torsion_quad_used": z + float(bool(torsion_ok)),
                }
                out["aux"].update({k: v.detach() for k, v in raw_geom_aux.items()})
            return out
        n_res_total = int(static_prior.s_res.shape[0])
        z_static, matched = self._edge_lookup(
            edge_lig,
            edge_res,
            static_prior.edge_lig_index.to(device=device, dtype=torch.long),
            static_prior.edge_res_index.to(device=device, dtype=torch.long),
            static_prior.z_lr.to(device=device, dtype=candidate_lig_pos.dtype),
            n_res_total=n_res_total,
        )
        if z_static.shape[-1] != Zs:
            z_static = candidate_lig_pos.new_zeros((edge_lig.numel(), Zs))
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
            nci_logits = candidate_lig_pos.new_zeros((int(edge_lig.numel()), 14))
        uncert, _ = self._edge_lookup(edge_lig, edge_res, prior_l, prior_r, uncertainty_source.to(device).view(-1, 1), n_res_total=n_res_total)
        route_res_logits = static_prior.route_logits_res.to(device=device, dtype=torch.float32).view(-1)
        route_edge = route_res_logits[edge_res].view(-1, 1) if route_res_logits.numel() == int(static_prior.s_res.shape[0]) else contact.new_zeros((edge_lig.numel(), 1))
        chi_rel_logits = static_prior.chi_relevance_logits.to(device=device, dtype=torch.float32).view(-1)
        res_rel_logits = static_prior.resframe_relevance_logits.to(device=device, dtype=torch.float32).view(-1)
        chi_rel_edge = chi_rel_logits[edge_res].view(-1, 1) if chi_rel_logits.numel() == int(static_prior.s_res.shape[0]) else contact.new_zeros((edge_lig.numel(), 1))
        res_rel_edge = res_rel_logits[edge_res].view(-1, 1) if res_rel_logits.numel() == int(static_prior.s_res.shape[0]) else contact.new_zeros((edge_lig.numel(), 1))
        trunk_extra = torch.cat([
            route_edge,
            torch.sigmoid(route_edge),
            chi_rel_edge,
            res_rel_edge,
        ], dim=-1)
        prior = torch.cat([contact, dist_logits, nci_logits, uncert, trunk_extra], dim=-1).to(dtype=candidate_lig_pos.dtype)
        dist_rbf = _rbf(edge_dist, n=int(self.cfg.geom_rbf_n), dmax=float(self.cfg.geom_dmax)).to(dtype=candidate_lig_pos.dtype)
        lig_chem = self._ligand_chem_features(
            int(candidate_lig_pos.shape[0]),
            candidate_lig_pos,
            lig_partial_charge=lig_partial_charge,
            lig_is_hbond_donor=lig_is_hbond_donor,
            lig_is_hbond_acceptor=lig_is_hbond_acceptor,
            lig_is_aromatic=lig_is_aromatic,
            lig_is_hydrophobe=lig_is_hydrophobe,
        )
        lig_chem_used = scatter_mean(
            (lig_chem.abs().sum(dim=-1) > 0).to(candidate_lig_pos.dtype).view(-1, 1),
            atom_batch,
            n_batch,
        ).view(-1) if lig_chem.shape[0] == candidate_lig_pos.shape[0] and int(lig_chem.numel()) > 0 else candidate_lig_pos.new_zeros((n_batch,))
        ligand_deformation_used = candidate_lig_pos.new_full((n_batch,), float(bool(bond_ok or torsion_ok)))
        torsion_quad_used = candidate_lig_pos.new_full((n_batch,), float(bool(torsion_ok)))
        edge_lig_chem = lig_chem[edge_lig] if lig_chem.shape[0] == candidate_lig_pos.shape[0] else candidate_lig_pos.new_zeros((edge_lig.numel(), _LIG_CHEM_DIM))
        nci_probability = static_nci_probability(nci_logits, available=nci_available)
        edge_prior_summary = torch.stack([
            torch.sigmoid(contact.view(-1).to(torch.float32)),
            torch.softmax(dist_logits.to(torch.float32), dim=-1).amax(dim=-1),
            nci_probability,
            torch.sigmoid(-uncert.view(-1).to(torch.float32)),
        ], dim=-1).to(dtype=candidate_lig_pos.dtype)
        atom_site_stats, atom_site_emb, local_eq_emb = self._atom_site_features(
            edge_lig,
            edge_res,
            candidate_lig_pos,
            edge_prior_summary=edge_prior_summary,
            lig_chem=lig_chem,
            candidate_prot_atom_pos=candidate_prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_valid=prot_atom_valid,
            prot_atom_feat=prot_atom_feat,
            prot_atom_is_sidechain=prot_atom_is_sidechain,
            prot_atom_is_backbone=prot_atom_is_backbone,
        )
        atom_site_stats = atom_site_stats.to(dtype=candidate_lig_pos.dtype)
        atom_site_emb = atom_site_emb.to(dtype=candidate_lig_pos.dtype)
        local_eq_emb = local_eq_emb.to(dtype=candidate_lig_pos.dtype)
        base_geom = torch.stack([
            edge_dist,
            (edge_dist < 3.0).to(edge_dist.dtype),
            (edge_dist < 4.5).to(edge_dist.dtype),
            (edge_dist < 6.0).to(edge_dist.dtype),
            (edge_dist < 8.0).to(edge_dist.dtype),
            (edge_dist < 10.0).to(edge_dist.dtype),
            torch.sigmoid(contact.view(-1).to(edge_dist.dtype)),
            matched.to(edge_dist.dtype),
        ], dim=-1).to(dtype=candidate_lig_pos.dtype)
        geom = torch.cat([dist_rbf, base_geom, atom_site_stats, edge_lig_chem.to(dtype=candidate_lig_pos.dtype)], dim=-1)
        pair = self.static_pair_adapter(torch.cat([z_static, prior, lig[edge_lig], res[edge_res]], dim=-1))
        pair = pair + self.geom_pair_adapter(geom)
        pair = pair + self.edge_role_emb(edge_role.clamp(0, 3).to(device=device, dtype=torch.long)).to(dtype=pair.dtype)
        pair = pair + self.atom_site_scale * self.atom_site_proj(atom_site_emb)
        if bool(self.cfg.use_local_equivariant_atom_site):
            eq_valid = atom_site_stats[:, 10].to(dtype=pair.dtype).clamp(0, 1).view(-1, 1)
            local_eq_pair = self.local_eq_pair_proj(local_eq_emb) * eq_valid
        else:
            local_eq_pair = pair.new_zeros(pair.shape)
        pair = pair + self.local_eq_scale * local_eq_pair
        if strain_atom.shape[0] == lig.shape[0]:
            pair = pair + self.strain_pair_scale * self.strain_pair_proj(strain_atom[edge_lig].to(dtype=pair.dtype))
        raw_edge_gate = torch.sigmoid(self.edge_update_gate(torch.cat([prior, geom], dim=-1))).view(-1)
        atom_valid_pre = atom_site_stats[:, 10].to(edge_dist.dtype).clamp(0, 1)
        atom_min_for_gate = torch.where(
            atom_valid_pre > 0.0,
            atom_site_stats[:, 0].to(edge_dist.dtype).clamp(max=float(self.cfg.geom_dmax)),
            edge_dist,
        )
        gate_dist = torch.minimum(edge_dist, atom_min_for_gate)
        near_weight = torch.exp(-gate_dist.clamp_min(0.0) / 6.0).to(dtype=edge_dist.dtype)
        role_weight = torch.ones_like(edge_dist)
        role_weight = torch.where(edge_role == _EDGE_ROLE_NEAR, role_weight.new_full(role_weight.shape, 1.00), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_SHELL, role_weight.new_full(role_weight.shape, 0.80), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_STATIC, role_weight.new_full(role_weight.shape, 0.55), role_weight)
        role_weight = torch.where(edge_role == _EDGE_ROLE_FAR, role_weight.new_full(role_weight.shape, 0.25), role_weight)
        edge_gate = raw_edge_gate * (0.20 + 0.80 * near_weight) * role_weight
        for block in self.blocks:
            lig, res, pair = block(lig, res, pair, edge_lig, edge_res, edge_gate=edge_gate)
        pair_plus = torch.cat([pair, prior, geom], dim=-1)
        edge_batch = atom_batch[edge_lig]
        atom_valid = atom_site_stats[:, 10].to(edge_dist.dtype).clamp(0, 1)
        atom_min_dist = atom_site_stats[:, 0].to(edge_dist.dtype)
        near_mask = (
            (edge_role == _EDGE_ROLE_NEAR)
            | (edge_dist <= float(self.cfg.contact_radius))
            | ((atom_valid > 0.0) & (atom_min_dist <= 4.5))
        )
        shell_mask = (
            (edge_role == _EDGE_ROLE_SHELL)
            | (edge_dist <= float(self.cfg.pair_radius))
            | ((atom_valid > 0.0) & (atom_min_dist <= 8.0))
        ) & (~near_mask)
        static_mask = edge_role == _EDGE_ROLE_STATIC
        atomsite_mask = (atom_valid > 0.0) & ((atom_min_dist <= 6.0) | near_mask | static_mask)
        g_contact = _masked_softmax_pool(pair, self.contact_pool_gate(pair_plus).view(-1), edge_batch, n_batch, near_mask)
        g_nci = _masked_softmax_pool(pair, self.nci_pool_gate(pair_plus).view(-1), edge_batch, n_batch, near_mask | shell_mask)
        g_static_prior = _masked_softmax_pool(pair, self.static_prior_pool_gate(pair_plus).view(-1), edge_batch, n_batch, static_mask | near_mask)
        g_atomsite = _masked_softmax_pool(pair, self.atom_site_pool_gate(pair_plus).view(-1), edge_batch, n_batch, atomsite_mask)
        g_local_eq = _masked_softmax_pool(local_eq_pair, self.local_eq_pool_gate(pair_plus).view(-1), edge_batch, n_batch, atomsite_mask | near_mask)
        g_lig = _masked_softmax_pool(lig, self.lig_pool_gate(lig).view(-1), atom_batch, n_batch)
        g_res = _masked_softmax_pool(res, self.res_pool_gate(res).view(-1), res_batch, n_batch)
        if route_res_logits.numel() == int(res.shape[0]):
            g_route_res = _masked_softmax_pool(res, route_res_logits.to(device=device, dtype=res.dtype), res_batch, n_batch)
        else:
            g_route_res = res.new_zeros((n_batch, int(self.cfg.single_dim)))
        g_strain = scatter_mean(self.strain_global_proj(strain_atom.to(dtype=lig.dtype)), atom_batch, n_batch) if strain_atom.shape[0] == lig.shape[0] else lig.new_zeros((n_batch, int(self.cfg.single_dim)))
        count = edge_dist.new_zeros((n_batch,))
        count.index_add_(0, edge_batch, torch.ones_like(edge_dist))
        static_count = edge_dist.new_zeros((n_batch,))
        static_count.index_add_(0, edge_batch, matched.to(edge_dist.dtype))
        contact_count = edge_dist.new_zeros((n_batch,))
        contact_count.index_add_(0, edge_batch, (edge_dist < 4.5).to(edge_dist.dtype))
        clash_count = edge_dist.new_zeros((n_batch,))
        clash_count.index_add_(0, edge_batch, (edge_dist < 2.0).to(edge_dist.dtype))
        near_count = edge_dist.new_zeros((n_batch,))
        near_count.index_add_(0, edge_batch, (edge_role == _EDGE_ROLE_NEAR).to(edge_dist.dtype))
        shell_count = edge_dist.new_zeros((n_batch,))
        shell_count.index_add_(0, edge_batch, (edge_role == _EDGE_ROLE_SHELL).to(edge_dist.dtype))
        static_role_count = edge_dist.new_zeros((n_batch,))
        static_role_count.index_add_(0, edge_batch, (edge_role == _EDGE_ROLE_STATIC).to(edge_dist.dtype))
        far_count = edge_dist.new_zeros((n_batch,))
        far_count.index_add_(0, edge_batch, (edge_role == _EDGE_ROLE_FAR).to(edge_dist.dtype))
        local_eq_mask = atomsite_mask | near_mask
        local_eq_count = edge_dist.new_zeros((n_batch,))
        local_eq_count.index_add_(0, edge_batch, local_eq_mask.to(edge_dist.dtype))
        batch_mean = lambda x: scatter_mean(x.view(-1, 1), edge_batch, n_batch).view(-1)
        batch_sum = lambda x: scatter_sum(x.view(-1, 1), edge_batch, n_batch).view(-1)
        atom_valid_den = batch_sum(atom_valid).clamp_min(1.0)
        atom_valid_mean = lambda x: batch_sum(x.to(edge_dist.dtype) * atom_valid) / atom_valid_den
        stats = torch.stack([
            torch.log1p(count),
            static_count / count.clamp_min(1.0),
            contact_count / count.clamp_min(1.0),
            clash_count / count.clamp_min(1.0),
            near_count / count.clamp_min(1.0),
            shell_count / count.clamp_min(1.0),
            static_role_count / count.clamp_min(1.0),
            far_count / count.clamp_min(1.0),
            batch_mean(edge_dist),
            batch_mean(torch.sigmoid(contact.view(-1).to(edge_dist.dtype))),
            batch_mean(torch.sigmoid(-uncert.view(-1).to(edge_dist.dtype))),
            batch_mean(torch.softmax(dist_logits.to(torch.float32), dim=-1).amax(dim=-1).to(edge_dist.dtype)),
            batch_mean(nci_probability.to(edge_dist.dtype)),
            scatter_mean(static_prior.route_logits_res.to(device=device, dtype=edge_dist.dtype).view(-1, 1), res_batch, n_batch).view(-1),
            scatter_sum((edge_dist < 4.5).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1).clamp_max(64.0) / 64.0,
            scatter_sum((edge_dist < 8.0).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1).clamp_max(128.0) / 128.0,
            scatter_mean((edge_dist < 10.0).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1),
            scatter_mean(matched.to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1),
            scatter_mean(torch.relu(2.0 - edge_dist).view(-1, 1), edge_batch, n_batch).view(-1),
            torch.ones((n_batch,), device=device, dtype=edge_dist.dtype),
        ], dim=-1).to(dtype=candidate_lig_pos.dtype)
        atom_global_stats = torch.stack([
            batch_mean(atom_site_stats[:, 0].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 2].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 3].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 5].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 6].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 7].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 10].to(edge_dist.dtype)),
            batch_mean(atom_site_stats[:, 11].to(edge_dist.dtype)),
        ], dim=-1).to(dtype=candidate_lig_pos.dtype)
        body = self.value_body(torch.cat([
            g_contact,
            g_nci,
            g_static_prior,
            g_atomsite,
            g_local_eq,
            g_lig,
            g_res,
            g_route_res,
            g_strain,
            stats,
            atom_global_stats,
            strain_stats.to(dtype=candidate_lig_pos.dtype),
        ], dim=-1))
        out = self._readout(body)
        if return_aux:
            aux = {
                "n_edges": count.detach(),
                "static_edge_frac": (static_count / count.clamp_min(1.0)).detach(),
                "contact_edge_frac": (contact_count / count.clamp_min(1.0)).detach(),
                "clash_edge_frac": (clash_count / count.clamp_min(1.0)).detach(),
                "near_edge_frac": (near_count / count.clamp_min(1.0)).detach(),
                "shell_edge_frac": (shell_count / count.clamp_min(1.0)).detach(),
                "static_prior_edge_frac": (static_role_count / count.clamp_min(1.0)).detach(),
                "static_global_view_used": edge_dist.new_full((n_batch,), float(use_global_views)).detach(),
                "static_nci_available": edge_dist.new_full((n_batch,), float(nci_available)).detach(),
                "far_context_edge_frac": (far_count / count.clamp_min(1.0)).detach(),
                "local_eq_atomsite_used": edge_dist.new_full((n_batch,), float(bool(self.cfg.use_local_equivariant_atom_site))).detach(),
                "local_eq_pool_edge_frac": (local_eq_count / count.clamp_min(1.0)).detach(),
                "atom_site_valid_frac": scatter_mean(atom_site_stats[:, 10].to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1).detach(),
                "atom_site_clash_frac": scatter_mean(atom_site_stats[:, 7].to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1).detach(),
                "protein_atom_feat_used": edge_dist.new_full((n_batch,), float(prot_atom_feat_used)).detach(),
                "sidechain_flag_used": edge_dist.new_full((n_batch,), float(sidechain_flag_used)).detach(),
                "backbone_flag_used": edge_dist.new_full((n_batch,), float(backbone_flag_used)).detach(),
                "ligand_chem_used": lig_chem_used.detach(),
                "ligand_deformation_used": ligand_deformation_used.to(edge_dist.dtype).detach(),
                "torsion_quad_used": torsion_quad_used.to(edge_dist.dtype).detach(),
                "res_edge_dist_mean": batch_mean(edge_dist).detach(),
                "res_edge_contact_frac_4p5": scatter_mean((edge_dist < 4.5).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1).detach(),
                "res_edge_far_frac_gt20": scatter_mean((edge_dist > 20.0).to(edge_dist.dtype).view(-1, 1), edge_batch, n_batch).view(-1).detach(),
                "atom_min_dist_mean": atom_valid_mean(atom_min_dist).detach(),
                "atom_min_dist_lt1_frac": atom_valid_mean((atom_min_dist < 1.0).to(edge_dist.dtype)).detach(),
                "atom_min_dist_lt2_frac": atom_valid_mean((atom_min_dist < 2.0).to(edge_dist.dtype)).detach(),
                "atom_min_dist_gt19_frac": atom_valid_mean((atom_min_dist >= 19.0).to(edge_dist.dtype)).detach(),
                "atom_contact_frac_3p5": atom_valid_mean(atom_site_stats[:, 5].to(edge_dist.dtype)).detach(),
                "atom_contact_frac_4p5": atom_valid_mean(atom_site_stats[:, 6].to(edge_dist.dtype)).detach(),
                "deformation_proxy_mean": strain_stats[:, 6].detach(),
                "deformation_proxy_max": strain_stats[:, 7].detach(),
                "strain_mean": strain_stats[:, 6].detach(),
                "strain_max": strain_stats[:, 7].detach(),
            }
            aux.update({k: v.detach() for k, v in raw_geom_aux.items()})
            out["aux"] = aux
        return out


def terminal_affinity_loss(
    out: Dict[str, torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor,
    type_class_id: Optional[torch.Tensor] = None,
    *,
    w_value: float = 1.0,
    w_nll: float = 0.05,
    w_type: float = 0.03,
    huber_beta: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, float]]:
    pred = out["p_affinity"].view(-1).to(torch.float32)
    target = target.to(device=pred.device, dtype=torch.float32).view(-1)
    m = mask.to(device=pred.device).view(-1).bool()
    if not bool(m.any()):
        zero = pred.sum() * 0.0
        return zero, {"loss_value": 0.0, "loss_nll": 0.0, "loss_type": 0.0, "label_n": 0.0}
    loss_value = F.smooth_l1_loss(pred[m], target[m], beta=float(huber_beta), reduction="mean")
    loss_nll = pred.new_zeros(())
    if float(w_nll) > 0.0 and "affinity_log_sigma" in out:
        log_sigma = out["affinity_log_sigma"].view(-1).to(torch.float32)[m].clamp(-5.0, 3.0)
        sigma2 = torch.exp(2.0 * log_sigma).clamp_min(1e-6)
        loss_nll = (0.5 * (pred[m] - target[m]).square() / sigma2 + log_sigma).mean()
    loss_type = pred.new_zeros(())
    type_acc = float("nan")
    if float(w_type) > 0.0 and type_class_id is not None and "affinity_type_logits" in out:
        cls = type_class_id.to(device=pred.device, dtype=torch.long).view(-1)
        # Current binary target: Kd/Ki-like -> 0, IC50-like -> 1.
        binary = (cls == 2).to(torch.long)
        logits = out["affinity_type_logits"].to(torch.float32)
        loss_type = F.cross_entropy(logits[m], binary[m], reduction="mean")
        type_acc = float((logits[m].argmax(dim=-1) == binary[m]).to(torch.float32).mean().detach().cpu().item())
    loss = float(w_value) * loss_value + float(w_nll) * loss_nll + float(w_type) * loss_type
    err = (pred[m] - target[m]).detach()
    stats = {
        "loss_value": float(loss_value.detach().cpu().item()),
        "loss_nll": float(loss_nll.detach().cpu().item()),
        "loss_type": float(loss_type.detach().cpu().item()),
        "mae": float(err.abs().mean().cpu().item()),
        "rmse": float(err.square().mean().sqrt().cpu().item()),
        "label_n": float(m.sum().detach().cpu().item()),
        "type_acc": type_acc,
        "pred_mean": float(pred[m].detach().mean().cpu().item()),
        "target_mean": float(target[m].detach().mean().cpu().item()),
    }
    return loss, stats


def count_trainable_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))
