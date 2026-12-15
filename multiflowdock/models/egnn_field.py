from __future__ import annotations

"""E(3)/SE(3)-equivariant backbone (DiffDock-style) for MultiFlowDock.

This file replaces the previous "dependency-free" hetero field with an e3nn
tensor-product convolution backbone. It is designed to be a drop-in
replacement for the existing training code:

  - Exposes the same public classes and dataclasses:
      * FieldOutput
      * HeteroFieldOutput
      * MinimalEquivariantField (kept for compatibility)
      * HeteroConditionedField (main backbone used by SE3TorsionField)

  - Keeps the same forward() signature for HeteroConditionedField.

Core ideas (mirrors DiffDock at a high level):
  * Use spherical harmonics + tensor-product convolution (e3nn) to propagate
    equivariant information.
  * Learn a per-atom equivariant vector field f_i (R^3).
  * Maintain anchor <-> residue communication and a pocket belief p_anchor
    (softmax per complex with temperature depending on noise) and propagated
    residue belief p_res.
  * Coarse-to-fine neighborhood schedule: early/high-noise emphasizes ligand-
    anchor edges; late/low-noise increases ligand-residue neighborhood.

Notes:
  - This implementation does NOT require torch_scatter; aggregation uses
    index_add_.
  - Residue embedding supports concatenating ESM sidecar features. We keep a
    Explicit residue input projection dimension is provided by the trainer
    (including optional ESM sidecar dims), so parameters are fully initialized
    before DDP wrapping.
"""

from dataclasses import dataclass
from typing import Any, Optional

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------
# scatter helpers (no torch_scatter dependency)
# -----------------------
def _scatter_add(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Scatter-add over dim0. Works for src shape [N, ...], index shape [N]."""
    if index.numel() == 0:
        out_shape = (dim_size,) + tuple(src.shape[1:])
        return src.new_zeros(out_shape)
    if index.dtype != torch.long:
        index = index.long()
    out_shape = (dim_size,) + tuple(src.shape[1:])
    out = src.new_zeros(out_shape)
    # expand index to match src dimensions
    expand_shape = (index.shape[0],) + (1,) * (src.dim() - 1)
    idx = index.view(expand_shape).expand_as(src)
    out.scatter_add_(0, idx, src)
    return out

def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-12) -> torch.Tensor:
    """Scatter-mean over dim0. Works for src shape [N, ...], index shape [N]."""
    out = _scatter_add(src, index, dim_size)
    if index.numel() == 0:
        return out
    if index.dtype != torch.long:
        index = index.long()
    # count
    ones = torch.ones((index.shape[0],) + (1,) * (src.dim() - 1), device=src.device, dtype=src.dtype)
    cnt = _scatter_add(ones, index, dim_size)
    return out / cnt.clamp_min(eps)


def select_diverse_weighted_pairs(
    ligand_index: torch.Tensor,
    residue_index: torch.Tensor,
    score: torch.Tensor,
    quota: int,
) -> torch.Tensor:
    """Select confidence-ranked pairs with bounded atom/residue coverage.

    Half of the quota is first offered to the best edge incident to each
    ligand atom or residue; the remainder is filled by global confidence.
    Returned values index the input arrays.
    """
    pair_n = int(score.numel())
    quota = min(max(int(quota), 0), pair_n)
    if quota == 0:
        return score.new_zeros((0,), dtype=torch.long)
    order = torch.argsort(score.to(torch.float32), descending=True, stable=True)
    rank = torch.arange(pair_n, device=score.device, dtype=torch.long)
    ordered_lig = ligand_index[order].long()
    ordered_res = residue_index[order].long()

    def first_positions(index: torch.Tensor) -> torch.Tensor:
        size = int(index.max().item()) + 1 if index.numel() else 0
        if size == 0:
            return rank.new_zeros((0,))
        first = rank.new_full((size,), pair_n)
        first.scatter_reduce_(0, index, rank, reduce="amin", include_self=True)
        return first[first < pair_n]

    coverage_pos = torch.unique(
        torch.cat([first_positions(ordered_lig), first_positions(ordered_res)]), sorted=False
    )
    if coverage_pos.numel():
        coverage_pos = coverage_pos[torch.argsort(score[order[coverage_pos]], descending=True, stable=True)]
    coverage_budget = min(int(coverage_pos.numel()), max(1, quota // 2))
    chosen_pos = coverage_pos[:coverage_budget]
    chosen_mask = torch.zeros((pair_n,), device=score.device, dtype=torch.bool)
    if chosen_pos.numel():
        chosen_mask[chosen_pos] = True
    fill_pos = rank[~chosen_mask][: max(0, quota - coverage_budget)]
    return order[torch.cat([chosen_pos, fill_pos])]


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t: [N] in [0,1] -> [N,dim]."""
    t = t.to(torch.float32)
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0, device=t.device)) / (half - 1 + 1e-8))
    )
    args = t[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros((t.shape[0], 1), device=t.device, dtype=emb.dtype)], dim=-1)
    return emb


def _low_noise_gate(noise_level: torch.Tensor, start: float, end: float, pow_: float = 1.0) -> torch.Tensor:
    if noise_level.numel() == 0:
        return noise_level.new_zeros(noise_level.shape)
    s = float(start)
    e = float(end)
    if s < e:
        s, e = e, s
    if abs(s - e) < 1e-8:
        g = (noise_level <= e).to(noise_level.dtype)
    else:
        g = ((s - noise_level) / max(s - e, 1e-8)).clamp(0.0, 1.0)
    return g.pow(max(float(pow_), 1e-3))


def gaussian_rbf(d: torch.Tensor, *, dmin: float, dmax: float, n: int, gamma: float) -> torch.Tensor:
    """Gaussian RBF expansion of distances.

    d: [E]
    returns [E, n]
    """
    device = d.device
    centers = torch.linspace(dmin, dmax, n, device=device, dtype=torch.float32)
    d = d.to(torch.float32).clamp(min=dmin, max=dmax)
    return torch.exp(-gamma * (d[:, None] - centers[None, :]) ** 2)


@dataclass
class FieldOutput:
    h_lig: torch.Tensor  # [A,H]


@dataclass
class HeteroFieldOutput:
    # Stable backbone contract consumed by SE3TorsionField and the local
    # protein-flex branch. Keep these names stable across refactors.
    h_lig: torch.Tensor     # [A,H]
    h_res: torch.Tensor     # [R,H]
    h_anchor: torch.Tensor  # [K,H]
    f_lig: torch.Tensor     # [A,3] (legacy / fallback)
    p_anchor: torch.Tensor  # [K]
    p_res: torch.Tensor     # [R]
    # Optional per-DOF decoders (used by SE3TorsionField when available)
    f_lig_trans: Optional[torch.Tensor] = None  # [A,3]
    f_lig_rot: Optional[torch.Tensor] = None    # [A,3]
    f_lig_tor: Optional[torch.Tensor] = None    # [A,3]
    debug_cross: Optional[dict] = None
    debug_cross_detail: Optional[dict] = None
    # Full equivariant token channels exposed for downstream strict decoders.
    # Older checkpoints remain loadable because these are activation fields, not
    # state_dict tensors.
    v_lig: Optional[torch.Tensor] = None     # [A,C,3]
    v_res: Optional[torch.Tensor] = None     # [R,C,3]
    v_anchor: Optional[torch.Tensor] = None  # [K,C,3]


class MinimalEquivariantField(nn.Module):
    """Legacy (non-e3nn) backbone kept only for backward-compatibility.

    Some older scripts may import it; it is not used by the new SE3TorsionField.
    """

    def __init__(
        self,
        atom_feat_dim: int,
        anchor_feat_dim: int,
        res_feat_dim: int,
        hidden: int = 256,
        time_dim: int = 32,
        n_message_steps: int = 2,
        k_nearest_anchors: int = 32,
    ):
        super().__init__()
        self.atom_embed = nn.Sequential(nn.Linear(atom_feat_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.time_proj = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        lig_atom_feat: torch.Tensor,
        lig_atom_pos_t: torch.Tensor,
        lig_bond_edge_index: torch.Tensor,
        atom_batch: torch.Tensor,
        n_atom: torch.Tensor,
        anchor_feat: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        t: torch.Tensor,
    ) -> FieldOutput:
        t_atom = t[atom_batch]
        h = self.atom_embed(lig_atom_feat.to(torch.float32))
        h = self.norm(h + self.time_proj(sinusoidal_time_embedding(t_atom, self.time_proj[0].in_features)))
        return FieldOutput(h_lig=h)


class _RadialNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TPConv(nn.Module):
    """DiffDock-style tensor-product convolution without torch_scatter."""

    def __init__(self, irreps_in: str, irreps_out: str, lmax: int, radial_in: int, radial_hidden: int):
        super().__init__()
        try:
            from e3nn import o3  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "e3nn is required for the e3nn backbone. Install with: pip install e3nn"
            ) from e

        self.o3 = o3
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.lmax = int(lmax)
        self.irreps_sh = o3.Irreps.spherical_harmonics(self.lmax)

        self.tp = o3.FullyConnectedTensorProduct(self.irreps_in, self.irreps_sh, self.irreps_out, shared_weights=False)
        self.radial = _RadialNet(radial_in, radial_hidden, self.tp.weight_numel)

    def forward(
        self,
        x_src: torch.Tensor,      # [E, din]
        pos_src: torch.Tensor,    # [E, 3]
        pos_dst: torch.Tensor,    # [E, 3]
        t_edge: torch.Tensor,     # [E]
        edge_w: torch.Tensor,     # [E]
        belief: torch.Tensor,     # [E]
        time_dim: int,
        rbf_n: int,
        rbf_dmax: float,
        rbf_gamma: float,
    ) -> torch.Tensor:
        r = (pos_dst - pos_src).to(torch.float32)
        d = r.norm(dim=-1).clamp_min(1e-8)
        r_hat = r / d[:, None]

        sh = self.o3.spherical_harmonics(list(range(self.lmax + 1)), r_hat, normalize=True, normalization="component")
        rbf = gaussian_rbf(d, dmin=0.0, dmax=rbf_dmax, n=rbf_n, gamma=rbf_gamma)
        te = sinusoidal_time_embedding(t_edge.to(torch.float32), time_dim)
        rad = torch.cat([
            rbf,
            te,
            edge_w.to(torch.float32)[:, None],
            belief.to(torch.float32)[:, None],
        ], dim=-1)
        w = self.radial(rad)
        return self.tp(x_src, sh, w)


class HeteroConditionedField(nn.Module):
    """e3nn tensor-product backbone approximating DiffDock structure."""

    def __init__(
        self,
        atom_feat_dim: int,
        anchor_feat_dim: int,
        res_feat_dim: int,
        hidden: int = 256,
        time_dim: int = 32,
        n_message_steps: int = 2,
        # Backward-compat alias (older config) -> overrides k_la_max
        k_nearest_anchors: Optional[int] = None,
        # coarse-to-fine schedule
        k_la_min: int = 16,
        k_la_max: int = 128,
        k_lr_min: int = 8,
        k_lr_max: int = 96,
        anchor_anchor_k: int = 16,
        # belief temperature schedule
        belief_tau_min: float = 0.7,
        belief_tau_max: float = 3.0,
        # ligand-conditioned belief (posterior)
        belief_use_ligand: bool = True,
        belief_use_ligand_attention: bool = True,
        belief_use_ligand_geom: bool = True,
        belief_ligand_beta_min: float = 0.1,
        belief_ligand_beta_max: float = 1.0,
        belief_ligand_attn_tau_min: float = 2.0,
        belief_ligand_attn_tau_max: float = 6.0,
        belief_ligand_geom_tau: float = 2.0,
        belief_ligand_contact_r: float = 4.5,
        belief_ligand_contact_s: float = 1.0,
        # late-time ligand -> anchor feedback
        ligand_to_anchor_k: int = 8,
        ligand_to_anchor_nl_start: float = 0.6,
        ligand_to_anchor_nl_end: float = 0.2,
        ligand_to_anchor_scale: float = 0.3,
        ligand_to_residue_k: int = 4,
        ligand_to_residue_nl_start: float = 0.7,
        ligand_to_residue_nl_end: float = 0.25,
        ligand_to_residue_scale: float = 0.25,
        # sequence-conditioned ligand-specific pocket prior (optional)
        seqprior_scale: float = -1.0,
        seqprior_pow: float = 2.0,
        # e3nn specifics
        lmax: int = 2,
        rbf_n: int = 32,
        rbf_dmax: float = 20.0,
        rbf_gamma: float = 10.0,
        radial_hidden: int = 128,
        # cross-edge scheduling extras (few key knobs; keep defaults stable)
        cross_center_warmup: float = 0.25,
        cross_res_radius: float = 8.0,
        cross_anchor_explore_epoch_seed: bool = True,
        cross_anchor_fallback_dist_w: float = 0.02,
        static_route_force_anchor_topk: int = 0,
        static_route_force_res_topk: int = 0,
        static_route_high_noise_boost: float = 1.0,
        static_route_min_msg_scale: float = 0.0,
        physchem_backbone_scale: float = 0.15,
        physchem_nl_start: float = 0.55,
        physchem_nl_end: float = 0.12,
        physchem_gate_pow: float = 2.0,
        **_unused_kwargs,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.time_dim = int(time_dim)
        self.n_message_steps = int(n_message_steps)
        self.lmax = int(lmax)
        self.rbf_n = int(rbf_n)
        self.rbf_dmax = float(rbf_dmax)
        self.rbf_gamma = float(rbf_gamma)

        self.k_la_min = int(k_la_min)
        self.k_la_max = int(k_la_max)
        # Backward-compat: treat k_nearest_anchors as a deprecated alias of k_la_max
        # ONLY when user keeps default k_la_{min,max} and provides k_nearest_anchors.
        if (k_nearest_anchors is not None) and (int(k_la_max) == 128) and (int(k_la_min) == 16):
            self.k_la_max = int(k_nearest_anchors)
            self.k_la_min = min(self.k_la_min, self.k_la_max)
        self.k_lr_min = int(k_lr_min)
        self.k_lr_max = int(k_lr_max)
        self.anchor_anchor_k = int(anchor_anchor_k)

        self.belief_tau_min = float(belief_tau_min)
        self.belief_tau_max = float(belief_tau_max)
        # ligand-conditioned belief (posterior)
        self.belief_use_ligand = bool(belief_use_ligand)
        self.belief_use_ligand_attention = bool(belief_use_ligand_attention)
        self.belief_use_ligand_geom = bool(belief_use_ligand_geom)
        self.belief_ligand_beta_min = float(belief_ligand_beta_min)
        self.belief_ligand_beta_max = float(belief_ligand_beta_max)
        self.belief_ligand_attn_tau_min = float(belief_ligand_attn_tau_min)
        self.belief_ligand_attn_tau_max = float(belief_ligand_attn_tau_max)
        self.belief_ligand_geom_tau = float(belief_ligand_geom_tau)
        self.belief_ligand_contact_r = float(belief_ligand_contact_r)
        self.belief_ligand_contact_s = float(belief_ligand_contact_s)

        # late-time ligand -> anchor feedback (ligand-specific correction)
        self.ligand_to_anchor_k = int(ligand_to_anchor_k)
        self.ligand_to_anchor_nl_start = float(ligand_to_anchor_nl_start)
        self.ligand_to_anchor_nl_end = float(ligand_to_anchor_nl_end)
        self.ligand_to_anchor_scale = float(ligand_to_anchor_scale)
        self.ligand_to_residue_k = int(ligand_to_residue_k)
        self.ligand_to_residue_nl_start = float(ligand_to_residue_nl_start)
        self.ligand_to_residue_nl_end = float(ligand_to_residue_nl_end)
        self.ligand_to_residue_scale = float(ligand_to_residue_scale)

        # seq prior: if seqprior_scale < 0, derive a small default from belief beta
        if float(seqprior_scale) < 0.0:
            self.seqprior_scale = 0.15 * float(self.belief_ligand_beta_max)
        else:
            self.seqprior_scale = float(seqprior_scale)
        self.seqprior_pow = float(seqprior_pow)

        # cross-edge scheduling extras
        self.cross_center_warmup = float(cross_center_warmup)
        self.cross_res_radius = float(cross_res_radius)
        self.cross_anchor_explore_epoch_seed = bool(cross_anchor_explore_epoch_seed)
        self.cross_anchor_fallback_dist_w = float(cross_anchor_fallback_dist_w)
        self.static_route_force_anchor_topk = int(max(0, static_route_force_anchor_topk))
        self.static_route_force_res_topk = int(max(0, static_route_force_res_topk))
        self.static_route_high_noise_boost = float(max(1.0, static_route_high_noise_boost))
        self.static_route_min_msg_scale = float(max(0.0, static_route_min_msg_scale))
        self.physchem_backbone_scale = float(physchem_backbone_scale)
        self.physchem_nl_start = float(physchem_nl_start)
        self.physchem_nl_end = float(physchem_nl_end)
        self.physchem_gate_pow = float(physchem_gate_pow)

        # scalar embeddings (0e)
        self.atom_embed = nn.Sequential(nn.Linear(atom_feat_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.anchor_embed = nn.Sequential(nn.Linear(anchor_feat_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.res_feat_dim = int(res_feat_dim)
        if self.res_feat_dim <= 0:
            raise ValueError(f"res_feat_dim must be positive, got {self.res_feat_dim}")
        self.res_embed = nn.Linear(self.res_feat_dim, hidden)
        self.time_proj = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

        self.norm_l = nn.LayerNorm(hidden)
        self.norm_r = nn.LayerNorm(hidden)
        self.norm_a = nn.LayerNorm(hidden)

        # Optional energy / physchem conditioning: keep it light and late-gated so
        # coarse search is still dominated by global geometric evidence.
        self.lig_energy_proj = nn.Linear(1, hidden)
        self.lig_physchem_proj = nn.Sequential(
            nn.Linear(7, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        # e3nn irreps: hidden scalars + v vectors
        self.v_channels = max(1, hidden // 4)
        self.irreps = f"{hidden}x0e + {self.v_channels}x1o"

        radial_in = self.rbf_n + self.time_dim + 2
        # per-edge-type TP convs
        self.conv_ll = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_rr = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_ar = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_ra = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_aa = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_la = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_al = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_lr = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.conv_rl = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)

        # --- branches: pocket vs pose ---
        # Pocket branch gets its own lightweight (learnable) protein/anchor convs,
        # so pocket belief is not a byproduct of pose-specific cross updates.
        self.pocket_conv_rr = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.pocket_conv_ar = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.pocket_conv_ra = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)
        self.pocket_conv_aa = _TPConv(self.irreps, self.irreps, self.lmax, radial_in, radial_hidden)

        # Sequence-conditioned ligand-specific pocket prior (uses residue scalars that may contain ESM)
        self.seq_res_proj = nn.Linear(hidden, hidden, bias=False)
        self.seq_lig_proj = nn.Linear(hidden, hidden, bias=False)
        self.seq_gate = nn.Linear(hidden * 2, 1)

        # scalar gating for vector channels (keeps equivariance)
        self.vec_gate = nn.Sequential(nn.Linear(hidden, self.v_channels), nn.Sigmoid())
        self.scalar_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

        # pocket belief heads (scalar)
        self.anchor_score = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

        # ligand-conditioned belief: anchor queries attend over ligand atoms + geometry
        self.belief_q = nn.Linear(hidden, hidden, bias=False)
        self.belief_k = nn.Linear(hidden, hidden, bias=False)
        self.belief_v = nn.Linear(hidden, hidden, bias=False)
        self.belief_ligand_mlp = nn.Sequential(
            nn.Linear(hidden + 2, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )

        # per-atom force heads (per-DOF): scalar weights combine vector channels -> R^3 fields
        self.force_w_trans = nn.Linear(hidden, self.v_channels)
        self.force_w_rot = nn.Linear(hidden, self.v_channels)
        self.force_w_tor = nn.Linear(hidden, self.v_channels)
        # legacy / fallback: single field
        self.force_w = nn.Linear(hidden, self.v_channels)

    @staticmethod
    def _belief_temperature(noise_level: torch.Tensor, tau_min: float, tau_max: float) -> torch.Tensor:
        return (tau_min + (tau_max - tau_min) * noise_level).clamp_min(1e-3)

    def _compute_anchor_belief(
        self,
        h_anchor_scalar: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        B: int,
        noise_level: torch.Tensor,
        h_lig_scalar: Optional[torch.Tensor] = None,
        lig_pos_t: Optional[torch.Tensor] = None,
        atom_batch: Optional[torch.Tensor] = None,
        static_anchor_route_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute per-anchor belief p_anchor (softmax per complex).

        By default this is protein-only (score from anchor scalars).
        If enabled, we add a ligand-conditioned evidence term that depends on the
        current noisy ligand pose (lig_pos_t) and ligand scalars.
        """
        if h_anchor_scalar.numel() == 0:
            return torch.zeros((0,), device=h_anchor_scalar.device, dtype=torch.float32)

        device = h_anchor_scalar.device
        logits = self.anchor_score(h_anchor_scalar).squeeze(-1).to(torch.float32)  # [K]
        if torch.is_tensor(static_anchor_route_bias) and int(static_anchor_route_bias.numel()) == int(logits.numel()):
            logits = logits + static_anchor_route_bias.to(device=device, dtype=torch.float32).view(-1)

        # Optional: ligand-conditioned evidence (posterior)
        if (
            self.belief_use_ligand
            and h_lig_scalar is not None
            and lig_pos_t is not None
            and atom_batch is not None
            and h_lig_scalar.numel() > 0
            and lig_pos_t.numel() > 0
        ):
            # beta grows as noise decreases (late-time stronger correction)
            beta_c = (
                self.belief_ligand_beta_min
                + (self.belief_ligand_beta_max - self.belief_ligand_beta_min) * (1.0 - noise_level)
            ).clamp_min(0.0)  # [B]

            # distance-bias sharpness: early-time broad, late-time sharper
            tau_c = (
                self.belief_ligand_attn_tau_min
                + (self.belief_ligand_attn_tau_max - self.belief_ligand_attn_tau_min) * noise_level
            ).clamp_min(1e-3)  # [B]

            evidence = torch.zeros_like(logits, dtype=torch.float32)

            for b in range(B):
                m_a = (anchor_batch == b)
                m_l = (atom_batch == b)
                if not (torch.any(m_a) and torch.any(m_l)):
                    continue
                a_idx = torch.where(m_a)[0]
                l_idx = torch.where(m_l)[0]

                a_s = h_anchor_scalar[a_idx].to(torch.float32)
                l_s = h_lig_scalar[l_idx].to(torch.float32)

                a_p = anchor_pos[a_idx].to(torch.float32)
                l_p = lig_pos_t[l_idx].to(torch.float32)

                # [Na, Nl]
                d = torch.cdist(a_p, l_p, p=2)

                # geometry features
                if self.belief_use_ligand_geom:
                    gtau = float(self.belief_ligand_geom_tau)
                    d_soft = (-gtau * torch.logsumexp(-d / gtau, dim=1)).to(torch.float32)  # [Na]
                    contact = torch.sigmoid((self.belief_ligand_contact_r - d) / self.belief_ligand_contact_s).sum(dim=1)
                    contact = torch.log1p(contact).to(torch.float32)  # [Na]
                else:
                    d_soft = torch.zeros((a_idx.shape[0],), device=device, dtype=torch.float32)
                    contact = torch.zeros((a_idx.shape[0],), device=device, dtype=torch.float32)

                # attention context
                if self.belief_use_ligand_attention:
                    q = self.belief_q(a_s)
                    k = self.belief_k(l_s)
                    v = self.belief_v(l_s)
                    scale = float(q.shape[-1] ** 0.5)
                    attn_logits = (q @ k.t()) / max(scale, 1e-6)
                    # distance bias (Gaussian)
                    tau = tau_c[b]
                    attn_logits = attn_logits - (d ** 2) / (2.0 * (tau ** 2))
                    attn = torch.softmax(attn_logits, dim=1)
                    ctx = attn @ v  # [Na, H]
                else:
                    # pooled ligand context (fallback)
                    ctx = self.belief_v(l_s).mean(dim=0, keepdim=True).expand(a_s.shape[0], -1)

                feat = torch.cat([ctx, d_soft[:, None], contact[:, None]], dim=1)
                ev = self.belief_ligand_mlp(feat).squeeze(-1).to(torch.float32)  # [Na]
                evidence[a_idx] = ev

            logits = logits + beta_c[anchor_batch] * evidence

        # softmax per complex with temperature
        p = torch.zeros_like(logits, dtype=torch.float32)
        tau = self._belief_temperature(noise_level, self.belief_tau_min, self.belief_tau_max)
        for b in range(B):
            m = (anchor_batch == b)
            if not torch.any(m):
                continue
            z = logits[m] / tau[b]
            z = z - z.max()
            p[m] = torch.softmax(z, dim=0)
        return p

    def _pack_irreps(self, scalar: torch.Tensor) -> torch.Tensor:
        """Create irreps tensor from scalar [N,H] by padding vector part with zeros."""
        N = scalar.shape[0]
        vec = torch.zeros((N, self.v_channels * 3), device=scalar.device, dtype=torch.float32)
        return torch.cat([scalar.to(torch.float32), vec], dim=-1)

    def _split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split irreps tensor into (scalar [N,H], vec [N,C,3])."""
        s = x[:, : self.hidden]
        v = x[:, self.hidden :].reshape(x.shape[0], self.v_channels, 3)
        return s, v

    def _merge(self, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.cat([s, v.reshape(v.shape[0], self.v_channels * 3)], dim=-1)

    def _add_scalar_condition(
        self,
        x: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        scale: float,
    ) -> torch.Tensor:
        """Inject invariant conditioning without altering vector channels."""

        if (
            not torch.is_tensor(condition)
            or x.numel() == 0
            or condition.ndim != 2
            or int(condition.shape[0]) != int(x.shape[0])
            or int(condition.shape[1]) != self.hidden
        ):
            return x
        scalar, vector = self._split(x)
        scalar = scalar + float(scale) * condition.to(
            device=x.device, dtype=scalar.dtype
        )
        return self._merge(scalar, vector)

    def _apply_gate(self, x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
        s, v = self._split(x)
        s = norm(self.scalar_mlp(s))
        g = self.vec_gate(s)  # [N,C]
        v = v * g[:, :, None]
        return self._merge(s, v)

    def _build_knn_edges(
        self,
        src_pos: torch.Tensor,
        dst_pos: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (src_idx_local, dst_idx_local) for edges src->dst with per-dst topk nearest src."""
        if src_pos.numel() == 0 or dst_pos.numel() == 0 or k <= 0:
            return (
                torch.zeros((0,), device=dst_pos.device, dtype=torch.long),
                torch.zeros((0,), device=dst_pos.device, dtype=torch.long),
            )
        d2 = torch.cdist(dst_pos, src_pos, p=2) ** 2  # [Nd, Ns]
        k = min(int(k), int(src_pos.shape[0]))
        _, nn_j = torch.topk(d2, k=k, dim=1, largest=False)
        dst_ids = torch.arange(dst_pos.shape[0], device=dst_pos.device, dtype=torch.long)[:, None].expand(-1, k)
        return nn_j.reshape(-1), dst_ids.reshape(-1)

    def _build_knn_edges_no_self(
        self,
        pos: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (src_idx_local, dst_idx_local) for edges between the same set (no self edges)."""
        if pos.numel() == 0 or k <= 0:
            return (
                torch.zeros((0,), device=pos.device, dtype=torch.long),
                torch.zeros((0,), device=pos.device, dtype=torch.long),
            )
        N = int(pos.shape[0])
        if N <= 1:
            return (
                torch.zeros((0,), device=pos.device, dtype=torch.long),
                torch.zeros((0,), device=pos.device, dtype=torch.long),
            )
        k = min(int(k), N - 1)
        d2 = torch.cdist(pos, pos, p=2) ** 2  # [N, N]
        # Exclude self by setting diagonal to +inf
        d2.fill_diagonal_(float("inf"))
        _, nn_j = torch.topk(d2, k=k, dim=1, largest=False)
        dst_ids = torch.arange(N, device=pos.device, dtype=torch.long)[:, None].expand(-1, k)
        return nn_j.reshape(-1), dst_ids.reshape(-1)

    @staticmethod
    def _protein_edge_weight(
        edge_attr: Optional[torch.Tensor],
        edge_type: Optional[torch.Tensor],
        edge_index: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Checkpoint-neutral structural weighting for residue graph edges."""
        E = int(edge_index.shape[1]) if edge_index.ndim == 2 else 0
        w = torch.ones((E,), device=device, dtype=torch.float32)
        if E == 0:
            return w
        if torch.is_tensor(edge_attr) and edge_attr.ndim == 2 and int(edge_attr.shape[0]) == E and int(edge_attr.shape[1]) > 0:
            ea = edge_attr.to(device=device, dtype=torch.float32)
            dist = ea[:, -1].abs().clamp_min(1e-6)
            w = w * (0.25 + 0.75 * torch.exp(-dist / 12.0).clamp(0.0, 1.0))
        if torch.is_tensor(edge_type) and int(edge_type.numel()) == E:
            et = edge_type.to(device=device).view(-1)
            w = w * torch.where(et > 0, torch.full_like(w, 1.15), torch.ones_like(w))
        return w.clamp(0.05, 1.50)

    def forward(
        self,
        lig_atom_feat: torch.Tensor,
        lig_atom_pos_t: torch.Tensor,
        lig_bond_edge_index: torch.Tensor,
        atom_batch: torch.Tensor,
        n_atom: torch.Tensor,
        anchor_feat: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        prot_res_feat: Optional[torch.Tensor] = None,
        prot_res_pos: Optional[torch.Tensor] = None,
        res_batch: Optional[torch.Tensor] = None,
        prot_res_edge_index: Optional[torch.Tensor] = None,
        prot_res_edge_attr: Optional[torch.Tensor] = None,
        prot_res_edge_type: Optional[torch.Tensor] = None,
        edge_anchor_res_index: Optional[torch.Tensor] = None,
        edge_anchor_res_weight: Optional[torch.Tensor] = None,
        sidecar_esm_res_emb: Optional[torch.Tensor] = None,
        sidecar_lig_vdw_radius: Optional[torch.Tensor] = None,
        sidecar_lig_partial_charge: Optional[torch.Tensor] = None,
        sidecar_lig_vdw_epsilon: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_donor: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        sidecar_lig_is_aromatic: Optional[torch.Tensor] = None,
        sidecar_lig_is_hydrophobe: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        epoch: int = 0,
        static_anchor_route_bias: Optional[torch.Tensor] = None,
        static_res_route_bias: Optional[torch.Tensor] = None,
        static_route_lig_index: Optional[torch.Tensor] = None,
        static_route_res_index: Optional[torch.Tensor] = None,
        static_route_edge_weight: Optional[torch.Tensor] = None,
        static_route_quota: int = 160,
        static_conditioning: Optional[Any] = None,
    ) -> HeteroFieldOutput:
        device = lig_atom_feat.device
        B = int(n_atom.shape[0])
        if t is None:
            t = torch.zeros((B,), device=device, dtype=torch.float32)
        t = t.to(device=device, dtype=torch.float32)
        noise_level = (1.0 - t).clamp(0.0, 1.0)

        # --- init scalars
        t_atom = t[atom_batch]
        s_l = self.atom_embed(lig_atom_feat.to(torch.float32))
        # Optional ligand-level energy conditioning (vdw radius per atom).
        # We keep it very lightweight: a single linear projection added to the scalar stream.
        if sidecar_lig_vdw_radius is not None and torch.is_tensor(sidecar_lig_vdw_radius):
            try:
                vdw = sidecar_lig_vdw_radius.to(device=device, dtype=torch.float32).view(-1, 1)
                if int(vdw.shape[0]) == int(s_l.shape[0]):
                    s_l = s_l + self.lig_energy_proj(vdw)
                    charge = sidecar_lig_partial_charge.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(sidecar_lig_partial_charge) and int(sidecar_lig_partial_charge.numel()) == int(vdw.shape[0]) else torch.zeros_like(vdw)
                    eps = sidecar_lig_vdw_epsilon.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(sidecar_lig_vdw_epsilon) and int(sidecar_lig_vdw_epsilon.numel()) == int(vdw.shape[0]) else torch.zeros_like(vdw)
                    donor = sidecar_lig_is_hbond_donor.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(sidecar_lig_is_hbond_donor) and int(sidecar_lig_is_hbond_donor.numel()) == int(vdw.shape[0]) else torch.zeros_like(vdw)
                    acceptor = sidecar_lig_is_hbond_acceptor.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(sidecar_lig_is_hbond_acceptor) and int(sidecar_lig_is_hbond_acceptor.numel()) == int(vdw.shape[0]) else torch.zeros_like(vdw)
                    aromatic = sidecar_lig_is_aromatic.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(sidecar_lig_is_aromatic) and int(sidecar_lig_is_aromatic.numel()) == int(vdw.shape[0]) else torch.zeros_like(vdw)
                    hydrophobe = sidecar_lig_is_hydrophobe.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(sidecar_lig_is_hydrophobe) and int(sidecar_lig_is_hydrophobe.numel()) == int(vdw.shape[0]) else torch.zeros_like(vdw)
                    physchem = torch.cat([vdw, charge, eps, donor, acceptor, aromatic, hydrophobe], dim=-1)
                    late_gate = _low_noise_gate((1.0 - t_atom).to(torch.float32), self.physchem_nl_start, self.physchem_nl_end, self.physchem_gate_pow).unsqueeze(-1)
                    s_l = s_l + self.physchem_backbone_scale * late_gate * self.lig_physchem_proj(physchem)
            except Exception:
                # Fail-safe: never break training if shapes/sidecar are unexpected.
                pass
        s_l = self.norm_l(s_l + self.time_proj(sinusoidal_time_embedding(t_atom, self.time_dim)))

        if anchor_feat.numel() > 0:
            t_a = t[anchor_batch]
            s_a = self.anchor_embed(anchor_feat.to(torch.float32))
            s_a = self.norm_a(s_a + self.time_proj(sinusoidal_time_embedding(t_a, self.time_dim)))
        else:
            s_a = torch.zeros((0, self.hidden), device=device, dtype=torch.float32)

        if prot_res_feat is None or prot_res_pos is None or res_batch is None:
            prot_res_feat = torch.zeros((0, 0), device=device, dtype=torch.float32)
            prot_res_pos = torch.zeros((0, 3), device=device, dtype=torch.float32)
            res_batch = torch.zeros((0,), device=device, dtype=torch.long)
        R = int(prot_res_pos.shape[0])
        if R > 0:
            if sidecar_esm_res_emb is not None and torch.is_tensor(sidecar_esm_res_emb) and sidecar_esm_res_emb.ndim == 2:
                res_in = torch.cat([prot_res_feat.to(torch.float32), sidecar_esm_res_emb.to(torch.float32)], dim=-1)
            else:
                res_in = prot_res_feat.to(torch.float32)
            t_r = t[res_batch]
            s_r = self.res_embed(res_in)
            s_r = self.norm_r(s_r + self.time_proj(sinusoidal_time_embedding(t_r, self.time_dim)))
        else:
            s_r = torch.zeros((0, self.hidden), device=device, dtype=torch.float32)

        # pack to irreps tensors
        x_l = self._pack_irreps(s_l)
        x_a = self._pack_irreps(s_a)
        x_r = self._pack_irreps(s_r)
        static_repeat_scale = 1.0 / math.sqrt(float(max(self.n_message_steps + 1, 1)))
        if static_conditioning is not None:
            x_l = self._add_scalar_condition(
                x_l,
                getattr(static_conditioning, "lig_condition", None),
                scale=static_repeat_scale,
            )
            x_r = self._add_scalar_condition(
                x_r,
                getattr(static_conditioning, "res_condition", None),
                scale=static_repeat_scale,
            )
            x_a = self._add_scalar_condition(
                x_a,
                getattr(static_conditioning, "anchor_condition", None),
                scale=static_repeat_scale,
            )

        # edges
        if prot_res_edge_index is None:
            prot_res_edge_index = torch.zeros((2, 0), device=device, dtype=torch.long)
        prot_res_edge_index = prot_res_edge_index.to(device=device, dtype=torch.long)
        prot_res_edge_w = self._protein_edge_weight(prot_res_edge_attr, prot_res_edge_type, prot_res_edge_index, device)

        if edge_anchor_res_index is None or edge_anchor_res_weight is None:
            edge_anchor_res_index = torch.zeros((2, 0), device=device, dtype=torch.long)
            edge_anchor_res_weight = torch.zeros((0,), device=device, dtype=torch.float32)
        edge_anchor_res_index = edge_anchor_res_index.to(device=device, dtype=torch.long)
        edge_anchor_res_weight = edge_anchor_res_weight.to(device=device, dtype=torch.float32).view(-1)

        # precompute atom start offsets
        atom_offsets = torch.cumsum(torch.cat([torch.zeros((1,), device=device, dtype=torch.long), n_atom.to(torch.long)]), dim=0)

        # --- message passing
        p_anchor = torch.zeros((int(anchor_feat.shape[0]),), device=device, dtype=torch.float32)
        p_res = torch.zeros((R,), device=device, dtype=torch.float32)
        static_pair_query_n = 0
        static_pair_global_hit_n = 0
        static_pair_sparse_hit_n = 0
        debug_cross = None
        debug_cross_detail = None

        for _layer in range(self.n_message_steps):
            # 1) intra ligand (bonds)
            if lig_bond_edge_index.numel() > 0:
                src, dst = lig_bond_edge_index[0].long(), lig_bond_edge_index[1].long()
                msg = self.conv_ll(
                    x_src=x_l[src],
                    pos_src=lig_atom_pos_t[src],
                    pos_dst=lig_atom_pos_t[dst],
                    t_edge=t[atom_batch[dst]],
                    edge_w=torch.ones((dst.shape[0],), device=device),
                    belief=torch.zeros((dst.shape[0],), device=device),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta = torch.zeros_like(x_l)
                delta.index_add_(0, dst, msg)
                x_l = x_l + 0.2 * delta

            # 2) intra residue (protein graph)
            if prot_res_edge_index.numel() > 0 and x_r.numel() > 0:
                src, dst = prot_res_edge_index[0].long(), prot_res_edge_index[1].long()
                msg = self.conv_rr(
                    x_src=x_r[src],
                    pos_src=prot_res_pos[src],
                    pos_dst=prot_res_pos[dst],
                    t_edge=t[res_batch[dst]],
                    edge_w=prot_res_edge_w,
                    belief=torch.zeros((dst.shape[0],), device=device),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta = torch.zeros_like(x_r)
                delta.index_add_(0, dst, msg)
                x_r = x_r + 0.3 * delta

            # 3) anchor <-> residue (given edges)
            if edge_anchor_res_index.numel() > 0 and x_a.numel() > 0 and x_r.numel() > 0:
                a_idx = edge_anchor_res_index[0].long()
                r_idx = edge_anchor_res_index[1].long()
                w = edge_anchor_res_weight

                # anchor -> residue
                msg_ar = self.conv_ar(
                    x_src=x_a[a_idx],
                    pos_src=anchor_pos[a_idx],
                    pos_dst=prot_res_pos[r_idx],
                    t_edge=t[res_batch[r_idx]],
                    edge_w=w,
                    belief=torch.zeros_like(w),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta_r = torch.zeros_like(x_r)
                delta_r.index_add_(0, r_idx, msg_ar)
                x_r = x_r + 0.3 * delta_r

                # residue -> anchor
                msg_ra = self.conv_ra(
                    x_src=x_r[r_idx],
                    pos_src=prot_res_pos[r_idx],
                    pos_dst=anchor_pos[a_idx],
                    t_edge=t[anchor_batch[a_idx]],
                    edge_w=w,
                    belief=torch.zeros_like(w),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta_a = torch.zeros_like(x_a)
                delta_a.index_add_(0, a_idx, msg_ra)
                x_a = x_a + 0.3 * delta_a

            # 3.5) anchor -> anchor (kNN within complex): make anchors a global routing layer
            if self.anchor_anchor_k > 0 and x_a.numel() > 0:
                aa_src_all = []
                aa_dst_all = []
                for b in range(B):
                    a_mask = (anchor_batch == b)
                    anchor_ids = torch.nonzero(a_mask, as_tuple=False).view(-1)
                    Kb = int(anchor_ids.numel())
                    if Kb <= 1:
                        continue
                    k_aa = min(int(self.anchor_anchor_k), Kb - 1)
                    src_local, dst_local = self._build_knn_edges_no_self(anchor_pos[anchor_ids], k_aa)
                    if src_local.numel() > 0:
                        aa_src_all.append(anchor_ids[src_local])
                        aa_dst_all.append(anchor_ids[dst_local])

                if aa_src_all:
                    aa_src = torch.cat(aa_src_all, dim=0)
                    aa_dst = torch.cat(aa_dst_all, dim=0)
                    w_aa = torch.ones((aa_dst.shape[0],), device=device, dtype=torch.float32)
                    msg_aa = self.conv_aa(
                        x_src=x_a[aa_src],
                        pos_src=anchor_pos[aa_src],
                        pos_dst=anchor_pos[aa_dst],
                        t_edge=t[anchor_batch[aa_dst]],
                        edge_w=w_aa,
                        belief=torch.zeros_like(w_aa),
                        time_dim=self.time_dim,
                        rbf_n=self.rbf_n,
                        rbf_dmax=self.rbf_dmax,
                        rbf_gamma=self.rbf_gamma,
                    )
                    delta_a2 = torch.zeros_like(x_a)
                    delta_a2.index_add_(0, aa_dst, msg_aa)
                    x_a = x_a + 0.3 * delta_a2
            # 4) pocket branch: lightweight protein/anchor refinement (learnable),
            #    then compute pocket belief (anchor -> residue) used by pose cross-updates.
            #
            # Rationale:
            #   - Keep equivariance: only TP convs (same irreps) + scalar-only priors.
            #   - Keep training stable: reuse existing belief losses, avoid new losses.
            pocket_alpha = 0.15

            # 4.1) pocket-specific refinement on (anchors,residues)
            if (R > 0) and (prot_res_edge_index is not None) and (prot_res_edge_index.numel() > 0) and (x_r.numel() > 0):
                msg_rr_p = self.pocket_conv_rr(
                    x_src=x_r[prot_res_edge_index[0]],
                    pos_src=prot_res_pos[prot_res_edge_index[0]],
                    pos_dst=prot_res_pos[prot_res_edge_index[1]],
                    t_edge=t[res_batch[prot_res_edge_index[1]]],
                    edge_w=prot_res_edge_w,
                    belief=torch.zeros((prot_res_edge_index.shape[1],), device=device, dtype=torch.float32),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta_r_p = torch.zeros_like(x_r)
                delta_r_p.index_add_(0, prot_res_edge_index[1], msg_rr_p)
                x_r = x_r + pocket_alpha * delta_r_p

            if (edge_anchor_res_index is not None) and (edge_anchor_res_index.numel() > 0) and (x_a.numel() > 0) and (x_r.numel() > 0):
                a_idx = edge_anchor_res_index[0].long()
                r_idx = edge_anchor_res_index[1].long()
                w_ar = edge_anchor_res_weight

                msg_ar_p = self.pocket_conv_ar(
                    x_src=x_a[a_idx],
                    pos_src=anchor_pos[a_idx],
                    pos_dst=prot_res_pos[r_idx],
                    t_edge=t[res_batch[r_idx]],
                    edge_w=w_ar,
                    belief=torch.zeros_like(w_ar),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta_r2_p = torch.zeros_like(x_r)
                delta_r2_p.index_add_(0, r_idx, msg_ar_p)
                x_r = x_r + pocket_alpha * delta_r2_p

                msg_ra_p = self.pocket_conv_ra(
                    x_src=x_r[r_idx],
                    pos_src=prot_res_pos[r_idx],
                    pos_dst=anchor_pos[a_idx],
                    t_edge=t[anchor_batch[a_idx]],
                    edge_w=w_ar,
                    belief=torch.zeros_like(w_ar),
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta_a_p = torch.zeros_like(x_a)
                delta_a_p.index_add_(0, a_idx, msg_ra_p)
                x_a = x_a + pocket_alpha * delta_a_p

            # pocket anchor-anchor routing (kNN per complex)
            if (x_a.numel() > 0) and (anchor_batch is not None) and (anchor_pos is not None) and (anchor_pos.numel() > 0):
                aa_src_all: list[torch.Tensor] = []
                aa_dst_all: list[torch.Tensor] = []
                kAA = int(self.anchor_anchor_k)
                for b in range(B):
                    a_mask = (anchor_batch == b)
                    anchor_ids = torch.nonzero(a_mask, as_tuple=False).view(-1)
                    Kb = int(anchor_ids.numel())
                    if Kb <= 1:
                        continue
                    kk = min(kAA, max(1, Kb - 1))
                    src_local, dst_local = self._build_knn_edges(anchor_pos[anchor_ids].to(torch.float32), anchor_pos[anchor_ids].to(torch.float32), k=kk)
                    aa_src_all.append(anchor_ids[src_local])
                    aa_dst_all.append(anchor_ids[dst_local])

                if aa_src_all:
                    aa_src = torch.cat(aa_src_all, dim=0)
                    aa_dst = torch.cat(aa_dst_all, dim=0)
                    w_aa = torch.ones((aa_dst.shape[0],), device=device, dtype=torch.float32)
                    msg_aa_p = self.pocket_conv_aa(
                        x_src=x_a[aa_src],
                        pos_src=anchor_pos[aa_src],
                        pos_dst=anchor_pos[aa_dst],
                        t_edge=t[anchor_batch[aa_dst]],
                        edge_w=w_aa,
                        belief=torch.zeros_like(w_aa),
                        time_dim=self.time_dim,
                        rbf_n=self.rbf_n,
                        rbf_dmax=self.rbf_dmax,
                        rbf_gamma=self.rbf_gamma,
                    )
                    delta_a2_p = torch.zeros_like(x_a)
                    delta_a2_p.index_add_(0, aa_dst, msg_aa_p)
                    x_a = x_a + pocket_alpha * delta_a2_p

            # 4.2) sequence-conditioned ligand-specific pocket prior (scalar-only, stable under high noise)
            s_anchor, v_anchor = self._split(x_a)
            s_l_cur, _ = self._split(x_l)

            if (
                (self.seqprior_scale > 0.0)
                and (R > 0)
                and (edge_anchor_res_index is not None)
                and (edge_anchor_res_index.numel() > 0)
                and (x_r.numel() > 0)
                and (s_l_cur.numel() > 0)
            ):
                # pose-free ligand summary (per complex)
                h_lig_pool = _scatter_mean(s_l_cur, atom_batch.long(), B)  # [B,H]
                q = self.seq_lig_proj(h_lig_pool)[anchor_batch]            # [K,H]

                s_res, _ = self._split(x_r)
                k = self.seq_res_proj(s_res)                               # [R,H]

                a_idx = edge_anchor_res_index[0].long()
                r_idx = edge_anchor_res_index[1].long()
                w = edge_anchor_res_weight.to(torch.float32).clamp_min(0.0)

                Na = s_anchor.shape[0]
                num = torch.zeros((Na, self.hidden), device=device, dtype=torch.float32)
                den = torch.zeros((Na, 1), device=device, dtype=torch.float32)
                num.index_add_(0, a_idx, k[r_idx].to(torch.float32) * w[:, None])
                den.index_add_(0, a_idx, w[:, None])
                a_ctx = num / den.clamp_min(1e-8)                          # [K,H]

                seq_feat = a_ctx * q.to(torch.float32)                     # [K,H]
                gate = torch.sigmoid(self.seq_gate(torch.cat([s_anchor.to(torch.float32), seq_feat], dim=-1)))  # [K,1]
                sigma = noise_level[anchor_batch].to(torch.float32).clamp(0.0, 1.0).pow(self.seqprior_pow).unsqueeze(-1)
                s_anchor = s_anchor + (self.seqprior_scale * sigma) * gate * seq_feat.to(s_anchor.dtype)
                x_a = self._merge(s_anchor, v_anchor)

            # 4.3) compute beliefs (from anchor scalars), propagate to residues
            p_anchor = self._compute_anchor_belief(s_anchor, anchor_pos, anchor_batch, B, noise_level, s_l_cur, lig_atom_pos_t, atom_batch, static_anchor_route_bias)

            if R > 0 and edge_anchor_res_index.numel() > 0 and p_anchor.numel() > 0:
                a_idx = edge_anchor_res_index[0].long()
                r_idx = edge_anchor_res_index[1].long()
                w = edge_anchor_res_weight
                num = torch.zeros((R,), device=device, dtype=torch.float32)
                den = torch.zeros((R,), device=device, dtype=torch.float32)
                num.index_add_(0, r_idx, p_anchor[a_idx] * w)
                den.index_add_(0, r_idx, w)
                p_res = (num / den.clamp_min(1e-8)).clamp(0.0, 1.0)
            else:
                p_res = torch.zeros((R,), device=device, dtype=torch.float32)
            if torch.is_tensor(static_res_route_bias) and int(static_res_route_bias.numel()) == int(p_res.numel()):
                # Route bias enriches the belief before current-state candidate
                # selection. It never removes the dynamic/exploration routes.
                p_res = (p_res + 0.10 * torch.tanh(static_res_route_bias.to(device=device, dtype=torch.float32))).clamp(0.0, 1.0)

            # 5) cross edges: ligand <- anchors/residues (radius schedule + belief-guided exploration)
            #
            # We build a *controlled* bipartite neighborhood at each noise level:
            #   - Anchors: pick M_A(sigma) anchors (sigma = 1 - t) using two routes:
            #       (i) local: within radius r_A(sigma) around a fused center c(t)
            #      (ii) explore: a small extra set for global exploration, which anneals away late-time
            #   - Residues: fixed radius around c(t), plus residues reached from selected anchors; then cap.
            #
            # To stabilize training when the number of incoming edges changes across time, we
            # degree-normalize the aggregated delta on ligand atoms (mean aggregation).
            la_src_all: list[torch.Tensor] = []
            la_dst_all: list[torch.Tensor] = []
            lr_src_all: list[torch.Tensor] = []
            lr_dst_all: list[torch.Tensor] = []
            lr_msg_scale_all: list[torch.Tensor] = []
            rl_src_all: list[torch.Tensor] = []
            rl_dst_all: list[torch.Tensor] = []
            rl_gate_all: list[torch.Tensor] = []
            rl_msg_scale_all: list[torch.Tensor] = []
            dbg_rows: list[dict] = []
            dbg_active_anchor_index: list[torch.Tensor] = []
            dbg_active_anchor_batch: list[torch.Tensor] = []
            dbg_active_res_index: list[torch.Tensor] = []
            dbg_active_res_batch: list[torch.Tensor] = []
            dbg_static_route_res_index: list[torch.Tensor] = []
            dbg_static_route_res_batch: list[torch.Tensor] = []
            static_lig = static_route_lig_index.to(device=device, dtype=torch.long) if torch.is_tensor(static_route_lig_index) else torch.zeros((0,), device=device, dtype=torch.long)
            static_res = static_route_res_index.to(device=device, dtype=torch.long) if torch.is_tensor(static_route_res_index) else torch.zeros((0,), device=device, dtype=torch.long)
            static_weight = static_route_edge_weight.to(device=device, dtype=torch.float32).view(-1) if torch.is_tensor(static_route_edge_weight) else torch.zeros((0,), device=device, dtype=torch.float32)

            # --- schedule knobs (can be surfaced later via config if needed)
            sigma1 = 0.82
            sigma2 = 0.40

            eps_max = 0.35
            eps_pow = 2.0

            # anchor radius schedule (Å): r0 -> r1 -> r2 -> r3 via three-seg smoothstep
            r0 = float(self.rbf_dmax)
            r1 = 0.70 * r0
            r2 = 0.50 * r0
            r3 = 7.0

            # residue fixed radius (Å) around c(t)
            res_radius = float(self.cross_res_radius)

            # anchor budget schedule: M0 -> M1 -> M2 -> M3
            M0 = int(self.k_la_max)
            M3 = int(self.k_la_min)
            # choose intermediate points relative to M0 (matches 256->100->50->32 when M0=256, M3=32)
            M1 = int(round(0.39 * M0))
            M2 = int(round(0.195 * M0))
            # enforce monotonic and respect min/max
            M1 = max(M3, min(M0, M1))
            M2 = max(M3, min(M1, M2))

            # residue caps (counts), reusing k_lr_{min,max} for backward-compat
            res_cap_min = int(self.k_lr_min)
            res_cap_max = int(self.k_lr_max)

            def _smoothstep(x: float) -> float:
                x = 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)
                return x * x * (3.0 - 2.0 * x)

            def _three_seg(sigma: float, y0: float, y1: float, y2: float, y3: float) -> float:
                # sigma in [0,1], early=1, late=0
                if sigma >= sigma1:
                    u = (sigma - sigma1) / (1.0 - sigma1 + 1e-8)
                    return y1 + (y0 - y1) * _smoothstep(u)
                if sigma >= sigma2:
                    u = (sigma - sigma2) / (sigma1 - sigma2 + 1e-8)
                    return y2 + (y1 - y2) * _smoothstep(u)
                u = sigma / (sigma2 + 1e-8)
                return y3 + (y2 - y3) * _smoothstep(u)

            # Use contiguous atoms offsets for indices; anchors/res use masks.
            for b in range(B):
                a0 = int(atom_offsets[b].item())
                a1 = int(atom_offsets[b + 1].item())
                Ab = a1 - a0
                if Ab <= 0:
                    continue
                atom_ids = torch.arange(a0, a1, device=device, dtype=torch.long)

                # anchor ids (global indices)
                a_mask = (anchor_batch == b)
                anchor_ids = torch.nonzero(a_mask, as_tuple=False).view(-1)
                Kb = int(anchor_ids.numel())

                # per-complex selection holders
                active_anchor_ids = torch.zeros((0,), device=device, dtype=torch.long)
                active_res_ids = torch.zeros((0,), device=device, dtype=torch.long)
                forced_static_res_ids = torch.zeros((0,), device=device, dtype=torch.long)
                static_route_res_ids = torch.zeros((0,), device=device, dtype=torch.long)
                n_static_anchor_forced = 0
                n_static_res_forced = 0
                dbg_row_i: Optional[int] = None

                # residue ids (global indices)
                r_mask = (res_batch == b)
                res_ids = torch.nonzero(r_mask, as_tuple=False).view(-1)
                Rb = int(res_ids.numel())

                sigma = float(noise_level[b].item())  # sigma = 1 - t (early high-noise)
                t_b = 1.0 - sigma

                # --- budgets / radii
                M_A = int(round(_three_seg(sigma, float(M0), float(M1), float(M2), float(M3))))
                M_A = max(1, min(M_A, Kb)) if Kb > 0 else 0
                r_A = float(_three_seg(sigma, r0, r1, r2, r3))

                eps = float(eps_max * (sigma ** eps_pow))
                M_exp = int(math.ceil(eps * float(M_A))) if M_A > 0 else 0
                M_exp = min(M_exp, M_A)
                M_loc = M_A - M_exp

                # --- center c(t): fuse ligand centroid and belief-weighted anchor center
                lig_center = lig_atom_pos_t[atom_ids].to(torch.float32).mean(dim=0)  # [3]
                if Kb > 0 and p_anchor.numel() > 0:
                    pb = p_anchor[anchor_ids].to(torch.float32)
                    pb_sum = float(pb.sum().item())
                    if pb_sum > 1e-8:
                        anchor_center = (anchor_pos[anchor_ids].to(torch.float32) * pb[:, None]).sum(dim=0) / pb_sum
                    else:
                        anchor_center = anchor_pos[anchor_ids].to(torch.float32).mean(dim=0)
                else:
                    anchor_center = lig_center

                # Late-time trusts belief more, but keep early-time stable (avoid belief feedback loop).
                warm = float(self.cross_center_warmup)
                if warm <= 0.0:
                    t_eff = float(t_b)
                else:
                    t_eff = (float(t_b) - warm) / (1.0 - warm + 1e-8)
                    t_eff = 0.0 if t_eff < 0.0 else (1.0 if t_eff > 1.0 else t_eff)
                lam = float(t_eff * t_eff)
                center = (1.0 - lam) * lig_center + lam * anchor_center  # [3]

                # --- pick anchors (local + explore)
                if Kb > 0 and M_A > 0:
                    # local candidates: within radius
                    d_anchor = torch.norm(anchor_pos[anchor_ids].to(torch.float32) - center[None, :], dim=1)  # [Kb]
                    cand_local = torch.nonzero(d_anchor <= r_A, as_tuple=False).view(-1)  # local indices

                    # scores within complex
                    pb_all = p_anchor[anchor_ids].to(torch.float32) if p_anchor.numel() > 0 else torch.full((Kb,), 1.0 / max(Kb, 1), device=device)

                    # local selection (deterministic top by p_anchor within radius)
                    if cand_local.numel() > 0 and M_loc > 0:
                        cand_scores = pb_all[cand_local]
                        k_take = min(int(M_loc), int(cand_local.numel()))
                        _, top_idx = torch.topk(cand_scores, k=k_take, largest=True)
                        sel_local = cand_local[top_idx]
                    else:
                        sel_local = torch.zeros((0,), device=device, dtype=torch.long)

                    # fill local if not enough (by p_anchor globally)
                    if int(sel_local.numel()) < int(M_loc):
                        need = int(M_loc) - int(sel_local.numel())
                        # remaining locals
                        rem_mask = torch.ones((Kb,), device=device, dtype=torch.bool)
                        if sel_local.numel() > 0:
                            rem_mask[sel_local] = False
                        rem_local = torch.nonzero(rem_mask, as_tuple=False).view(-1)
                        if rem_local.numel() > 0 and need > 0:
                            rem_scores = pb_all[rem_local] - float(self.cross_anchor_fallback_dist_w) * d_anchor[rem_local]
                            k_take = min(int(need), int(rem_local.numel()))
                            _, top_idx = torch.topk(rem_scores, k=k_take, largest=True)
                            sel_local = torch.cat([sel_local, rem_local[top_idx]], dim=0)

                    # explore selection from remaining anchors
                    sel_mask = torch.ones((Kb,), device=device, dtype=torch.bool)
                    if sel_local.numel() > 0:
                        sel_mask[sel_local] = False
                    rem_local = torch.nonzero(sel_mask, as_tuple=False).view(-1)

                    sel_explore = torch.zeros((0,), device=device, dtype=torch.long)
                    if rem_local.numel() > 0 and M_exp > 0:
                        # anneal exploration: early more random, late more belief-guided
                        mix = float((1.0 - sigma) ** 2)  # early ~0, late ~1
                        pb_rem = pb_all[rem_local]

                        # deterministic pseudo-random score in (0,1) from global anchor ids
                        aid = anchor_ids[rem_local].to(torch.int64)
                        epoch_term = (int(epoch) + 1) * 2654435761 if self.cross_anchor_explore_epoch_seed else 0
                        h = (aid * 1103515245 + (b + 1) * 12345 + epoch_term + 12345) & 0x7FFFFFFF
                        u = h.to(torch.float32) / 2147483647.0

                        explore_score = mix * pb_rem + (1.0 - mix) * u
                        k_take = min(int(M_exp), int(rem_local.numel()))
                        _, top_idx = torch.topk(explore_score, k=k_take, largest=True)
                        sel_explore = rem_local[top_idx]

                    sel_all = sel_local
                    if sel_explore.numel() > 0:
                        sel_all = torch.cat([sel_all, sel_explore], dim=0)

                    # map to global anchor indices
                    active_anchor_ids = anchor_ids[sel_all] if sel_all.numel() > 0 else torch.zeros((0,), device=device, dtype=torch.long)
                    if (
                        self.static_route_force_anchor_topk > 0
                        and torch.is_tensor(static_anchor_route_bias)
                        and int(static_anchor_route_bias.numel()) == int(anchor_feat.shape[0])
                    ):
                        k_force = min(int(self.static_route_force_anchor_topk), int(Kb))
                        if k_force > 0:
                            sb = static_anchor_route_bias.to(device=device, dtype=torch.float32).view(-1)[anchor_ids]
                            _, top_static = torch.topk(sb, k=k_force, largest=True)
                            forced_anchor_ids = anchor_ids[top_static]
                            active_anchor_ids = torch.unique(torch.cat([active_anchor_ids, forced_anchor_ids], dim=0))
                            n_static_anchor_forced = int(forced_anchor_ids.numel())

                    # ligand <- anchor edges: fully connect ligand atoms to selected anchors (controlled by M_A)
                    if active_anchor_ids.numel() > 0:
                        la_src_all.append(active_anchor_ids.repeat_interleave(Ab))
                        la_dst_all.append(atom_ids.repeat(int(active_anchor_ids.numel())))

                # --- pick residues (fixed radius + from selected anchors + cap)
                if Rb > 0 and prot_res_pos is not None:
                    # radius candidates around center
                    d_res = torch.norm(prot_res_pos[res_ids].to(torch.float32) - center[None, :], dim=1)
                    rad_local = torch.nonzero(d_res <= res_radius, as_tuple=False).view(-1)
                    rad_res_ids = res_ids[rad_local] if rad_local.numel() > 0 else torch.zeros((0,), device=device, dtype=torch.long)

                    # anchor-derived residues: union of neighbors of active anchors (via edge_anchor_res_index)
                    fromA_res_ids = torch.zeros((0,), device=device, dtype=torch.long)
                    if (
                        edge_anchor_res_index.numel() > 0
                        and Kb > 0
                        and active_anchor_ids.numel() > 0
                    ):
                        a_idx_all = edge_anchor_res_index[0].long()
                        r_idx_all = edge_anchor_res_index[1].long()
                        # boolean selector over all anchors for this complex
                        sel_a = torch.zeros((int(anchor_feat.shape[0]),), device=device, dtype=torch.bool)
                        sel_a[active_anchor_ids] = True
                        m = sel_a[a_idx_all]
                        if torch.any(m):
                            rr = r_idx_all[m]
                            # ensure same complex (robustness)
                            rr = rr[res_batch[rr] == b]
                            if rr.numel() > 0:
                                fromA_res_ids = torch.unique(rr)

                    # union candidates
                    if rad_res_ids.numel() > 0 and fromA_res_ids.numel() > 0:
                        cand_res = torch.unique(torch.cat([rad_res_ids, fromA_res_ids], dim=0))
                    elif rad_res_ids.numel() > 0:
                        cand_res = rad_res_ids
                    else:
                        cand_res = fromA_res_ids

                    # ensure at least res_cap_min residues (fallback by p_res)
                    if cand_res.numel() < res_cap_min and p_res.numel() > 0:
                        # add high-belief residues within this complex
                        pb_r = p_res[res_ids].to(torch.float32)
                        k_take = min(int(res_cap_min - int(cand_res.numel())), int(res_ids.numel()))
                        if k_take > 0:
                            _, top_idx = torch.topk(pb_r, k=k_take, largest=True)
                            extra = res_ids[top_idx]
                            if cand_res.numel() > 0:
                                cand_res = torch.unique(torch.cat([cand_res, extra], dim=0))
                            else:
                                cand_res = torch.unique(extra)

                    if self.static_route_force_res_topk > 0 and static_lig.numel() and static_res.numel():
                        valid_static = (
                            (static_lig >= 0)
                            & (static_lig < int(lig_atom_pos_t.shape[0]))
                            & (static_res >= 0)
                            & (static_res < R)
                        )
                        sl_b = static_lig[valid_static]
                        sr_b = static_res[valid_static]
                        sw_b = static_weight[valid_static] if int(static_weight.numel()) == int(static_lig.numel()) else torch.zeros((sl_b.numel(),), device=device, dtype=torch.float32)
                        if sl_b.numel():
                            same_b = (atom_batch[sl_b] == b) & (res_batch[sr_b] == b)
                            sr_b, sw_b = sr_b[same_b], sw_b[same_b]
                            if sr_b.numel() > 0:
                                k_pair = min(max(int(self.static_route_force_res_topk) * 4, int(self.static_route_force_res_topk)), int(sr_b.numel()))
                                score_b = sw_b.to(torch.float32)
                                if int(score_b.numel()) != int(sr_b.numel()):
                                    score_b = p_res[sr_b].to(torch.float32) if p_res.numel() else torch.zeros((sr_b.numel(),), device=device, dtype=torch.float32)
                                _, top_pair = torch.topk(score_b, k=k_pair, largest=True)
                                picked_static_res = sr_b[top_pair]
                                if picked_static_res.numel() > 1:
                                    order_idx = torch.arange(
                                        int(picked_static_res.numel()),
                                        device=device,
                                        dtype=torch.long,
                                    )
                                    seen_before = (
                                        (picked_static_res[:, None] == picked_static_res[None, :])
                                        & (order_idx[None, :] < order_idx[:, None])
                                    ).any(dim=1)
                                    forced_static_res_ids = picked_static_res[~seen_before]
                                else:
                                    forced_static_res_ids = picked_static_res
                                if int(forced_static_res_ids.numel()) > int(self.static_route_force_res_topk):
                                    forced_static_res_ids = forced_static_res_ids[: int(self.static_route_force_res_topk)]
                                if forced_static_res_ids.numel() > 0:
                                    cand_res = torch.unique(torch.cat([cand_res, forced_static_res_ids], dim=0)) if cand_res.numel() else forced_static_res_ids

                    # cap by score (belief + anchor support - distance)
                    cap = max(res_cap_min, res_cap_max)
                    if cand_res.numel() > cap:
                        dist = torch.norm(prot_res_pos[cand_res].to(torch.float32) - center[None, :], dim=1)  # [Nc]
                        pb = p_res[cand_res].to(torch.float32) if p_res.numel() > 0 else torch.zeros((cand_res.shape[0],), device=device)

                        # support = number of selected-anchor connections (if available)
                        support = torch.zeros((cand_res.shape[0],), device=device, dtype=torch.float32)
                        if edge_anchor_res_index.numel() > 0 and Kb > 0 and active_anchor_ids.numel() > 0:
                            a_idx_all = edge_anchor_res_index[0].long()
                            r_idx_all = edge_anchor_res_index[1].long()
                            sel_a = torch.zeros((int(anchor_feat.shape[0]),), device=device, dtype=torch.bool)
                            sel_a[active_anchor_ids] = True
                            m = sel_a[a_idx_all]
                            if torch.any(m):
                                rr = r_idx_all[m]
                                rr = rr[res_batch[rr] == b]
                                if rr.numel() > 0:
                                    # count occurrences
                                    # build a map from residue id -> count for residues in cand_res
                                    cnt = torch.zeros((int(prot_res_pos.shape[0]),), device=device, dtype=torch.float32)
                                    cnt.index_add_(0, rr, torch.ones((rr.shape[0],), device=device, dtype=torch.float32))
                                    support = cnt[cand_res]

                        score = pb + 0.10 * torch.tanh(support / 3.0) - 0.02 * dist
                        _, top_idx = torch.topk(score, k=int(cap), largest=True)
                        active_res_ids = cand_res[top_idx]
                    else:
                        active_res_ids = cand_res
                    if forced_static_res_ids.numel() > 0:
                        active_res_ids = torch.unique(torch.cat([active_res_ids, forced_static_res_ids], dim=0)) if active_res_ids.numel() else forced_static_res_ids
                        n_static_res_forced = int(forced_static_res_ids.numel())

                    # --- debug collect per-complex scheduling stats (rank-local) ---
                    try:
                        dbg_row_i = len(dbg_rows)
                        dbg_rows.append({
                            "nl": float(noise_level[b].item()),
                            "k_la": float(M_A),
                            "k_lr": float(cap),
                            "r_A": float(r_A),
                            "lam": float(lam),
                            "M_loc": float(M_loc),
                            "M_exp": float(M_exp),
                            "nA_sel": float(active_anchor_ids.numel()),
                            "nR_rad": float(rad_res_ids.numel()) if "rad_res_ids" in locals() else 0.0,
                            "nR_fromA": float(fromA_res_ids.numel()) if "fromA_res_ids" in locals() else 0.0,
                            "nR_cand": float(cand_res.numel()) if "cand_res" in locals() else 0.0,
                            "nR_sel": float(active_res_ids.numel()),
                            "nA_static_forced": float(n_static_anchor_forced),
                            "nR_static_forced": float(n_static_res_forced),
                        })
                    except Exception:
                        pass
                    if active_res_ids.numel() > 0:
                        lr_src_all.append(active_res_ids.repeat_interleave(Ab))
                        lr_dst_all.append(atom_ids.repeat(int(active_res_ids.numel())))
                        lr_msg_scale_all.append(torch.ones((int(active_res_ids.numel()) * Ab,), device=device, dtype=torch.float32))

                        # Late-time ligand -> residue feedback makes residue
                        # tokens current-pose-aware instead of only protein/
                        # anchor-prior aware.
                        k_rl = int(max(0, self.ligand_to_residue_k))
                        if k_rl > 0:
                            nl0 = float(self.ligand_to_residue_nl_start)
                            nl1 = float(self.ligand_to_residue_nl_end)
                            denom = max(nl0 - nl1, 1e-6)
                            gate_rl = float((nl0 - sigma) / denom)
                            gate_rl = max(0.0, min(1.0, gate_rl))
                            if gate_rl > 0.0:
                                src_local, dst_local = self._build_knn_edges(
                                    lig_atom_pos_t[atom_ids].to(torch.float32),
                                    prot_res_pos[active_res_ids].to(torch.float32),
                                    k=k_rl,
                                )
                                if src_local.numel() > 0:
                                    rl_src_all.append(atom_ids[src_local])
                                    rl_dst_all.append(active_res_ids[dst_local])
                                    rl_gate_all.append(torch.full((dst_local.numel(),), gate_rl, device=device, dtype=torch.float32))
                                    rl_msg_scale_all.append(torch.ones((dst_local.numel(),), device=device, dtype=torch.float32))

                # Static route union: pose-free Trunk candidates are appended as
                # a bounded route. Their actual message geometry is always the
                # current x_t geometry inside conv_lr/conv_rl below. Dynamic
                # current-pose and exploration edges above remain untouched.
                n_static_used = 0
                route_quota_b = int(static_route_quota)
                if route_quota_b > 0 and float(self.static_route_high_noise_boost) > 1.0:
                    route_quota_b = int(round(float(route_quota_b) * (1.0 + (float(self.static_route_high_noise_boost) - 1.0) * float(sigma))))
                if static_lig.numel() and static_res.numel() and route_quota_b > 0:
                    valid_static = (
                        (static_lig >= 0)
                        & (static_lig < int(lig_atom_pos_t.shape[0]))
                        & (static_res >= 0)
                        & (static_res < R)
                    )
                    sl = static_lig[valid_static]
                    sr = static_res[valid_static]
                    sw = static_weight[valid_static] if int(static_weight.numel()) == int(static_lig.numel()) else torch.zeros((sl.numel(),), device=device, dtype=torch.float32)
                    if sl.numel():
                        same_b = (atom_batch[sl] == b) & (res_batch[sr] == b)
                        sl, sr, sw = sl[same_b], sr[same_b], sw[same_b]
                        take = min(int(route_quota_b), int(sl.numel()))
                        if take > 0:
                            keep_static = select_diverse_weighted_pairs(sl, sr, sw, take)
                            sl, sr, sw = sl[keep_static], sr[keep_static], sw[keep_static]
                            sw = sw.to(torch.float32).clamp_min(float(self.static_route_min_msg_scale))
                            lr_src_all.append(sr)
                            lr_dst_all.append(sl)
                            lr_msg_scale_all.append(sw)
                            # Current-state feedback to residues is small and
                            # bounded; it cannot make static candidates a hard
                            # destination or bypass dynamic exploration.
                            rl_src_all.append(sl)
                            rl_dst_all.append(sr)
                            rl_gate_all.append(torch.full((take,), 0.20, device=device, dtype=torch.float32))
                            rl_msg_scale_all.append(sw)
                            n_static_used = take
                            static_route_res_ids = torch.unique(sr)
                if dbg_row_i is not None and 0 <= int(dbg_row_i) < len(dbg_rows):
                    dbg_rows[int(dbg_row_i)]["n_static_route"] = float(n_static_used)
                    dbg_rows[int(dbg_row_i)]["n_static_route_quota"] = float(route_quota_b)
                if active_anchor_ids.numel() > 0:
                    dbg_active_anchor_index.append(active_anchor_ids.detach())
                    dbg_active_anchor_batch.append(torch.full((active_anchor_ids.numel(),), b, device=device, dtype=torch.long))
                if active_res_ids.numel() > 0:
                    dbg_active_res_index.append(active_res_ids.detach())
                    dbg_active_res_batch.append(torch.full((active_res_ids.numel(),), b, device=device, dtype=torch.long))
                if static_route_res_ids.numel() > 0:
                    dbg_static_route_res_index.append(static_route_res_ids.detach())
                    dbg_static_route_res_batch.append(torch.full((static_route_res_ids.numel(),), b, device=device, dtype=torch.long))

            debug_cross = None
            if len(dbg_rows) > 0:
                keys = dbg_rows[0].keys()
                debug_cross = {k: float(sum(r[k] for r in dbg_rows) / len(dbg_rows)) for k in keys}
            def _cat_long(xs: list[torch.Tensor]) -> torch.Tensor:
                return torch.cat(xs, dim=0) if xs else torch.zeros((0,), device=device, dtype=torch.long)
            debug_cross_detail = {
                "active_anchor_index": _cat_long(dbg_active_anchor_index),
                "active_anchor_batch": _cat_long(dbg_active_anchor_batch),
                "active_res_index": _cat_long(dbg_active_res_index),
                "active_res_batch": _cat_long(dbg_active_res_batch),
                "static_route_res_index": _cat_long(dbg_static_route_res_index),
                "static_route_res_batch": _cat_long(dbg_static_route_res_batch),
                "noise_level": noise_level.detach().to(torch.float32),
            }
            # --- apply cross updates (degree-normalized mean aggregation)
            if la_src_all:
                la_src = torch.cat(la_src_all, dim=0)
                la_dst = torch.cat(la_dst_all, dim=0)
                belief = p_anchor[la_src] if p_anchor.numel() > 0 else torch.zeros((la_dst.shape[0],), device=device)
                msg_la = self.conv_la(
                    x_src=x_a[la_src],
                    pos_src=anchor_pos[la_src],
                    pos_dst=lig_atom_pos_t[la_dst],
                    t_edge=t[atom_batch[la_dst]],
                    edge_w=(0.5 + 0.5 * belief.to(torch.float32)),
                    belief=belief,
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                delta = torch.zeros_like(x_l)
                delta.index_add_(0, la_dst, msg_la)
                deg = torch.zeros((x_l.shape[0],), device=device, dtype=torch.float32)
                deg.index_add_(0, la_dst, torch.ones((la_dst.shape[0],), device=device, dtype=torch.float32))
                delta = delta / deg.clamp_min(1.0)[:, None]
                x_l = x_l + 0.4 * delta

            if lr_src_all and x_r.numel() > 0:
                lr_src = torch.cat(lr_src_all, dim=0)
                lr_dst = torch.cat(lr_dst_all, dim=0)
                lr_msg_scale = torch.cat(lr_msg_scale_all, dim=0).to(torch.float32) if lr_msg_scale_all else torch.ones((lr_dst.shape[0],), device=device, dtype=torch.float32)
                belief = p_res[lr_src] if p_res.numel() > 0 else torch.zeros((lr_dst.shape[0],), device=device)
                lr_x_src = x_r[lr_src]
                if static_conditioning is not None and lr_src.numel() > 0:
                    pair_condition, global_hit, sparse_hit = static_conditioning.pair_condition(
                        lr_dst,
                        lr_src,
                        dtype=lr_x_src.dtype,
                    )
                    lr_x_src = self._add_scalar_condition(
                        lr_x_src,
                        pair_condition,
                        scale=static_repeat_scale,
                    )
                    static_pair_query_n += int(lr_src.numel())
                    static_pair_global_hit_n += int(global_hit.sum().item())
                    static_pair_sparse_hit_n += int(sparse_hit.sum().item())
                msg_lr = self.conv_lr(
                    x_src=lr_x_src,
                    pos_src=prot_res_pos[lr_src],
                    pos_dst=lig_atom_pos_t[lr_dst],
                    t_edge=t[atom_batch[lr_dst]],
                    edge_w=(0.5 + 0.5 * belief.to(torch.float32)),
                    belief=belief,
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                msg_lr = msg_lr * lr_msg_scale[:, None]
                delta = torch.zeros_like(x_l)
                delta.index_add_(0, lr_dst, msg_lr)
                deg = torch.zeros((x_l.shape[0],), device=device, dtype=torch.float32)
                deg.index_add_(0, lr_dst, lr_msg_scale.abs())
                delta = delta / deg.clamp_min(1.0)[:, None]
                x_l = x_l + 0.4 * delta

            if rl_src_all and x_r.numel() > 0:
                rl_src = torch.cat(rl_src_all, dim=0)
                rl_dst = torch.cat(rl_dst_all, dim=0)
                gate_w = torch.cat(rl_gate_all, dim=0).to(torch.float32)
                rl_msg_scale = torch.cat(rl_msg_scale_all, dim=0).to(torch.float32) if rl_msg_scale_all else torch.ones((rl_dst.shape[0],), device=device, dtype=torch.float32)
                belief = p_res[rl_dst] if p_res.numel() > 0 else torch.zeros((rl_dst.shape[0],), device=device)
                rl_x_src = x_l[rl_src]
                if static_conditioning is not None and rl_src.numel() > 0:
                    pair_condition, global_hit, sparse_hit = static_conditioning.pair_condition(
                        rl_src,
                        rl_dst,
                        dtype=rl_x_src.dtype,
                    )
                    rl_x_src = self._add_scalar_condition(
                        rl_x_src,
                        pair_condition,
                        scale=static_repeat_scale,
                    )
                    static_pair_query_n += int(rl_src.numel())
                    static_pair_global_hit_n += int(global_hit.sum().item())
                    static_pair_sparse_hit_n += int(sparse_hit.sum().item())
                msg_rl = self.conv_rl(
                    x_src=rl_x_src,
                    pos_src=lig_atom_pos_t[rl_src],
                    pos_dst=prot_res_pos[rl_dst],
                    t_edge=t[res_batch[rl_dst]],
                    edge_w=gate_w * (0.5 + 0.5 * belief.to(torch.float32)),
                    belief=belief,
                    time_dim=self.time_dim,
                    rbf_n=self.rbf_n,
                    rbf_dmax=self.rbf_dmax,
                    rbf_gamma=self.rbf_gamma,
                )
                msg_rl = msg_rl * rl_msg_scale[:, None]
                delta_r = torch.zeros_like(x_r)
                delta_r.index_add_(0, rl_dst, msg_rl)
                deg_r = torch.zeros((x_r.shape[0],), device=device, dtype=torch.float32)
                deg_r.index_add_(0, rl_dst, rl_msg_scale.abs())
                delta_r = delta_r / deg_r.clamp_min(1.0)[:, None]
                x_r = x_r + float(self.ligand_to_residue_scale) * delta_r

            # 5c) optional cross feedback: anchors <- ligand (late-time, small kNN + gate)

            if self.ligand_to_anchor_k > 0 and x_a.numel() > 0 and lig_atom_pos_t.numel() > 0:
                al_src_all = []
                al_dst_all = []
                al_gate_all = []
                nl0 = float(self.ligand_to_anchor_nl_start)
                nl1 = float(self.ligand_to_anchor_nl_end)
                denom = max(nl0 - nl1, 1e-6)
                for b in range(B):
                    # gate: 0 when nl>=nl0 (early), 1 when nl<=nl1 (late)
                    gate = float(((nl0 - float(noise_level[b].item())) / denom))
                    gate = max(0.0, min(1.0, gate))
                    if gate <= 0.0:
                        continue

                    m_a = (anchor_batch == b)
                    if not torch.any(m_a):
                        continue
                    anchor_ids = torch.where(m_a)[0]

                    a0 = int(atom_offsets[b].item())
                    a1 = int(atom_offsets[b + 1].item())
                    Ab = a1 - a0
                    if Ab <= 0:
                        continue
                    atom_ids = torch.arange(a0, a1, device=device, dtype=torch.long)

                    src_local, dst_local = self._build_knn_edges(
                        lig_atom_pos_t[atom_ids], anchor_pos[anchor_ids], int(self.ligand_to_anchor_k)
                    )
                    if src_local.numel() > 0:
                        al_src_all.append(atom_ids[src_local])
                        al_dst_all.append(anchor_ids[dst_local])
                        al_gate_all.append(torch.full((dst_local.numel(),), gate, device=device, dtype=torch.float32))

                if al_src_all:
                    al_src = torch.cat(al_src_all, dim=0)
                    al_dst = torch.cat(al_dst_all, dim=0)
                    gate_w = torch.cat(al_gate_all, dim=0)

                    msg_al = self.conv_al(
                        x_src=x_l[al_src],
                        pos_src=lig_atom_pos_t[al_src],
                        pos_dst=anchor_pos[al_dst],
                        t_edge=t[atom_batch[al_src]],
                        edge_w=gate_w,
                        belief=gate_w,
                        time_dim=self.time_dim,
                        rbf_n=self.rbf_n,
                        rbf_dmax=self.rbf_dmax,
                        rbf_gamma=self.rbf_gamma,
                    )
                    delta_a = torch.zeros_like(x_a)
                    delta_a.index_add_(0, al_dst, msg_al)
                    x_a = x_a + float(self.ligand_to_anchor_scale) * delta_a

            # 6) nonlinearity + gating
            x_l = self._apply_gate(x_l, self.norm_l)
            if x_r.numel() > 0:
                x_r = self._apply_gate(x_r, self.norm_r)
            if x_a.numel() > 0:
                x_a = self._apply_gate(x_a, self.norm_a)
            if static_conditioning is not None:
                x_l = self._add_scalar_condition(
                    x_l,
                    getattr(static_conditioning, "lig_condition", None),
                    scale=static_repeat_scale,
                )
                x_r = self._add_scalar_condition(
                    x_r,
                    getattr(static_conditioning, "res_condition", None),
                    scale=static_repeat_scale,
                )
                x_a = self._add_scalar_condition(
                    x_a,
                    getattr(static_conditioning, "anchor_condition", None),
                    scale=static_repeat_scale,
                )

        # --- outputs
        if debug_cross is None:
            debug_cross = {}
        debug_cross["static_pair_query_n"] = float(static_pair_query_n)
        debug_cross["static_global_pair_match_frac"] = float(
            static_pair_global_hit_n / max(static_pair_query_n, 1)
        )
        debug_cross["static_sparse_pair_match_frac"] = float(
            static_pair_sparse_hit_n / max(static_pair_query_n, 1)
        )
        debug_cross["static_token_conditioning_active"] = float(
            static_conditioning is not None
        )
        h_lig, v_lig = self._split(x_l)
        h_res, v_res = self._split(x_r) if x_r.numel() > 0 else (torch.zeros((0, self.hidden), device=device), torch.zeros((0, self.v_channels, 3), device=device))
        h_anchor, v_anchor = self._split(x_a) if x_a.numel() > 0 else (torch.zeros((0, self.hidden), device=device), torch.zeros((0, self.v_channels, 3), device=device))

        # per-atom forces: scalar weights over vector channels (three heads for three DOFs)
        w_t = self.force_w_trans(h_lig).to(torch.float32)  # [A,C]
        w_r = self.force_w_rot(h_lig).to(torch.float32)    # [A,C]
        w_q = self.force_w_tor(h_lig).to(torch.float32)    # [A,C]
        f_lig_trans = (v_lig * w_t[:, :, None]).sum(dim=1)  # [A,3]
        f_lig_rot = (v_lig * w_r[:, :, None]).sum(dim=1)    # [A,3]
        f_lig_tor = (v_lig * w_q[:, :, None]).sum(dim=1)    # [A,3]
        # legacy fallback field (kept for backward-compat)
        w = self.force_w(h_lig).to(torch.float32)  # [A,C]
        f_lig = (v_lig * w[:, :, None]).sum(dim=1)  # [A,3]

        return HeteroFieldOutput(
            h_lig=h_lig,
            h_res=h_res,
            h_anchor=h_anchor,
            f_lig=f_lig,
            f_lig_trans=f_lig_trans,
            f_lig_rot=f_lig_rot,
            f_lig_tor=f_lig_tor,
            p_anchor=p_anchor.to(torch.float32),
            p_res=p_res.to(torch.float32),
            debug_cross=debug_cross,
            debug_cross_detail=debug_cross_detail,
            v_lig=v_lig.to(torch.float32),
            v_res=v_res.to(torch.float32),
            v_anchor=v_anchor.to(torch.float32),
        )
