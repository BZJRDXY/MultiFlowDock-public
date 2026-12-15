from __future__ import annotations

"""Interface-preserving strict-SE(3) decoder for CoFlowDock.

This module implements the active strict-SE(3) decoder output contract after
retirement of the compatibility-named coarse-response branch. The important
implementation rule is:

* scalar MLPs receive only SE(3)-invariant scalars (distances, RBFs, norms,
  dot products / axis projections, masks/types/time/backbone scalar states);
* vector-valued outputs are formed only as invariant coefficients over
  equivariant vector / torque bases.

The module intentionally does not claim to be a full EquiformerV2 decoder.  It
is a strict scalar/vector geometric-basis decoder with a compact e3nn
tensor-product-lite block at the ligand-pocket atom interface.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

try:
    from e3nn import o3 as _e3nn_o3
    _E3NN_AVAILABLE = True
except Exception:  # pragma: no cover - allows importing on machines without e3nn.
    _e3nn_o3 = None
    _E3NN_AVAILABLE = False

from .flex_select import LocalFlexSelection
from .torsion_stateflow_v3 import TorsionStateFlowV3, TorsionStateFlowV3Output


def _scatter_sum(x: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    out = x.new_zeros((dim_size,) + x.shape[1:])
    out.index_add_(0, index.long(), x)
    return out


def _scatter_mean(x: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-8) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    s = _scatter_sum(x, index.long(), dim_size)
    c = _scatter_sum(torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype), index.long(), dim_size)
    return s / c.clamp_min(eps)


def _scatter_weighted_mean(x: torch.Tensor, weight: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-8) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    w = weight.view(-1, 1).to(dtype=x.dtype, device=x.device).clamp_min(0.0)
    num = _scatter_sum(w * x, index.long(), dim_size)
    den = _scatter_sum(w, index.long(), dim_size)
    return num / den.clamp_min(eps)


def _scatter_weighted_mean_with_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    index: torch.Tensor,
    dim_size: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted mean with unweighted per-batch fallback when weights vanish.

    Returns (center, fallback_mask).  This prevents p_res / p_anchor all-zero
    weights from producing artificial centers close to the coordinate origin.
    """
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:]), torch.ones((dim_size,), device=x.device, dtype=torch.bool)
    idx = index.long()
    w = weight.view(-1, 1).to(dtype=x.dtype, device=x.device).clamp_min(0.0)
    num = _scatter_sum(w * x, idx, dim_size)
    den = _scatter_sum(w, idx, dim_size)
    weighted = num / den.clamp_min(eps)
    fallback = _scatter_mean(x, idx, dim_size)
    mask = den.view(-1) <= eps
    if bool(mask.any()):
        weighted = torch.where(mask.view(-1, *([1] * (weighted.ndim - 1))), fallback, weighted)
    return weighted, mask


def _unit(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def _combine_vector_channels(v: Optional[torch.Tensor], coeff: torch.Tensor, out_dim: int) -> torch.Tensor:
    """Combine learned equivariant vector channels with invariant coefficients."""
    if not torch.is_tensor(v) or v.ndim != 3 or v.numel() == 0 or coeff.numel() == 0:
        return coeff.new_zeros((out_dim, 3), dtype=torch.float32)
    vv = v.to(device=coeff.device, dtype=torch.float32)
    cc = coeff.to(device=coeff.device, dtype=torch.float32)
    N = min(int(vv.shape[0]), int(cc.shape[0]), int(out_dim))
    if N <= 0:
        return coeff.new_zeros((out_dim, 3), dtype=torch.float32)
    C = min(int(vv.shape[1]), int(cc.shape[-1]))
    out = coeff.new_zeros((out_dim, 3), dtype=torch.float32)
    out[:N] = (torch.tanh(cc[:N, :C]).unsqueeze(-1) * vv[:N, :C]).sum(dim=1)
    return out


def _combine_multi_vector_channels(v: Optional[torch.Tensor], coeff: torch.Tensor, n_basis: int, out_dim: int) -> torch.Tensor:
    """Return [N,n_basis,3] equivariant bases from backbone vector channels."""
    nb = int(max(1, n_basis))
    if not torch.is_tensor(v) or v.ndim != 3 or v.numel() == 0 or coeff.numel() == 0:
        return coeff.new_zeros((out_dim, nb, 3), dtype=torch.float32)
    vv = v.to(device=coeff.device, dtype=torch.float32)
    cc = coeff.to(device=coeff.device, dtype=torch.float32)
    N = min(int(vv.shape[0]), int(cc.shape[0]), int(out_dim))
    if N <= 0:
        return coeff.new_zeros((out_dim, nb, 3), dtype=torch.float32)
    C = min(int(vv.shape[1]), int(cc.shape[-1]) // nb)
    out = coeff.new_zeros((out_dim, nb, 3), dtype=torch.float32)
    if C <= 0:
        return out
    c = torch.tanh(cc[:N, : nb * C].view(N, nb, C))
    out[:N] = (c.unsqueeze(-1) * vv[:N, None, :C]).sum(dim=2)
    return out


def _norm(v: torch.Tensor, keepdim: bool = True, scale: float = 1.0) -> torch.Tensor:
    return v.norm(dim=-1, keepdim=keepdim) / float(scale)


def _dot(a: torch.Tensor, b: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    out = (a * b).sum(dim=-1)
    return out.unsqueeze(-1) if keepdim else out


def _cos(a: torch.Tensor, b: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    out = (_unit(a) * _unit(b)).sum(dim=-1).clamp(-1.0, 1.0)
    return out.unsqueeze(-1) if keepdim else out


def _rbf(d: torch.Tensor, n: int = 16, dmax: float = 16.0) -> torch.Tensor:
    if d.ndim == 1:
        d = d[:, None]
    centers = torch.linspace(0.0, float(dmax), int(n), device=d.device, dtype=d.dtype)
    gamma = float(n) / max(float(dmax), 1e-6)
    return torch.exp(-gamma * (d - centers.view(1, -1)).square())


def _mlp(in_dim: int, hidden: int, out_dim: int, *, depth: int = 3, zero_last: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = int(in_dim)
    h = int(max(32, hidden))
    for _ in range(max(1, int(depth) - 1)):
        layers += [nn.Linear(cur, h), nn.SiLU()]
        cur = h
    last = nn.Linear(cur, int(out_dim))
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)



class E3NNTensorProductLiteBlock(nn.Module):
    """Sparse e3nn tensor-product block used inside the BRSE3 decoder.

    This is intentionally a compact Equiformer-lite block rather than a full
    EquiformerV2 stack.  It uses e3nn spherical harmonics and a learnable
    FullyConnectedTensorProduct to produce scalar messages and degree-1 vector
    messages.  Scalar token updates only consume scalar messages and vector
    norms, while vector messages are returned as equivariant basis cues for the
    downstream multi-DOF heads.  This preserves strict SE(3) behavior when the
    input scalar tokens are invariant and the input coordinates are transformed
    consistently.
    """

    def __init__(
        self,
        *,
        hidden: int,
        rbf_n: int,
        scalar_channels: int = 64,
        vector_channels: int = 16,
        lmax: int = 2,
        radial_hidden: int = 192,
    ) -> None:
        super().__init__()
        if not _E3NN_AVAILABLE:
            raise ImportError(
                "strict_se3_use_e3nn_tp=1 requires e3nn. Install it in the training environment "
                "or set --strict_se3_use_e3nn_tp 0."
            )
        self.hidden = int(hidden)
        self.rbf_n = int(max(4, rbf_n))
        self.scalar_channels = int(max(8, scalar_channels))
        self.vector_channels = int(max(1, vector_channels))
        self.lmax = int(max(1, min(2, lmax)))
        self.radial_hidden = int(max(64, radial_hidden))

        C = self.scalar_channels
        V = self.vector_channels
        self.irreps_src = _e3nn_o3.Irreps(f"{C}x0e")
        sh_parts = ["0e", "1o"]
        if self.lmax >= 2:
            sh_parts.append("2e")
        self.irreps_sh = _e3nn_o3.Irreps(" + ".join(sh_parts))
        self.irreps_out = _e3nn_o3.Irreps(f"{C}x0e + {V}x1o")
        self.src_proj = nn.Linear(self.hidden, C)
        self.tp = _e3nn_o3.FullyConnectedTensorProduct(
            self.irreps_src,
            self.irreps_sh,
            self.irreps_out,
            shared_weights=False,
        )
        self.radial = _mlp(self.rbf_n, self.radial_hidden, self.tp.weight_numel, depth=2, zero_last=False)
        # Scalar update consumes only invariant quantities: dst scalar state,
        # aggregated scalar TP messages, and norms of aggregated vector TP messages.
        self.scalar_update = _mlp(self.hidden + C + V, self.radial_hidden, self.hidden, depth=2, zero_last=False)
        self.vector_coeff = _mlp(self.hidden + C + V, self.radial_hidden, V, depth=2, zero_last=False)

    def forward(
        self,
        *,
        src_h: torch.Tensor,
        dst_h: torch.Tensor,
        src_pos: torch.Tensor,
        dst_pos: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_dist: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        Ndst = int(dst_h.shape[0])
        device = dst_h.device
        dtype = dst_h.dtype
        if edge_src.numel() == 0 or edge_dst.numel() == 0 or src_h.numel() == 0 or dst_h.numel() == 0:
            return dst_h, dst_h.new_zeros((Ndst, 3), dtype=torch.float32), {
                "tp_edges": 0,
                "tp_weight_numel": int(self.tp.weight_numel),
                "tp_scalar_channels": int(self.scalar_channels),
                "tp_vector_channels": int(self.vector_channels),
            }
        es = edge_src.to(device=device, dtype=torch.long)
        ed = edge_dst.to(device=device, dtype=torch.long)
        evec = dst_pos.to(device=device, dtype=torch.float32)[ed] - src_pos.to(device=device, dtype=torch.float32)[es]
        dist = evec.norm(dim=-1, keepdim=True).clamp_min(1e-8) if edge_dist is None else edge_dist.to(device=device, dtype=torch.float32).view(-1, 1).clamp_min(1e-8)
        sh = _e3nn_o3.spherical_harmonics(
            self.irreps_sh,
            evec,
            normalize=True,
            normalization="component",
        )
        src_scalar = self.src_proj(src_h.to(dtype=dtype)[es])
        w = self.radial(_rbf(dist, n=self.rbf_n).to(dtype))
        msg = self.tp(src_scalar, sh.to(dtype), w)
        C = self.scalar_channels
        V = self.vector_channels
        msg_s = msg[:, :C]
        msg_v = msg[:, C:].reshape(msg.shape[0], V, 3).to(torch.float32)
        agg_s = _scatter_mean(msg_s, ed, Ndst).to(dtype)
        agg_v = _scatter_mean(msg_v.reshape(msg_v.shape[0], V * 3), ed, Ndst).reshape(Ndst, V, 3)
        v_norm = agg_v.norm(dim=-1).to(dtype)
        upd_in = torch.cat([dst_h.to(dtype), agg_s, v_norm], dim=-1)
        dst_h_new = dst_h + self.scalar_update(upd_in).to(dst_h.dtype)
        coeff = torch.tanh(self.vector_coeff(upd_in)).to(torch.float32).unsqueeze(-1)
        vec = (coeff * agg_v).sum(dim=1)
        stats = {
            "tp_edges": int(es.numel()),
            "tp_weight_numel": int(self.tp.weight_numel),
            "tp_scalar_channels": int(C),
            "tp_vector_channels": int(V),
        }
        return dst_h_new, vec, stats


@dataclass
class StrictSE3DecoderResult:
    tensors: Dict[str, torch.Tensor]
    aux: Dict[str, Any]


class InterfacePreservingStrictSE3Decoder(nn.Module):
    def __init__(
        self,
        *,
        hidden: int,
        max_interaction_types: int,
        prot_atom_feat_dim: int,
        allres_chi_k: int,
        decoder_hidden: int = 1792,
        decoder_depth: int = 3,
        rbf_n: int = 16,
        max_tr_step: float = 1.5,
        max_rot_rad: float = 0.2617993878,
        ligand_max_tr_step: Optional[float] = None,
        ligand_max_rot_rad: Optional[float] = None,
        max_torsion_rad: float = 3.1415926536,
        lp_atom_topk: int = 12,
        lp_atom_cutoff: float = 6.5,
        lp_atom_max_edges: int = 8192,
        use_e3nn_tp: bool = True,
        e3nn_tp_scalar_channels: int = 64,
        e3nn_tp_vector_channels: int = 16,
        e3nn_tp_lmax: int = 2,
        e3nn_tp_radial_hidden: int = 192,
        use_backbone_vectors: bool = True,
        backbone_vector_scale: float = 0.35,
        use_global_to_local_residual: bool = True,
        global_to_local_residual_scale: float = 0.25,
        enable_torsion_stateflow_v3: bool = False,
        torsion_v3_hidden: int = 512,
        torsion_v3_graph_blocks: int = 4,
        torsion_v3_message_hidden: int = 768,
        torsion_v3_direct_residual_mix: float = 0.25,
        torsion_v3_s_min: float = 0.05,
        torsion_v3_dense_limit: int = 48,
        torsion_v3_nearest_topk: int = 24,
        torsion_v3_strict_inputs: bool = True,
        zero_last: bool = False,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        # Static pair conditioning is added to ``pair_trunk`` output tokens,
        # whose width is H (``hidden``), not the much wider internal MLP width
        # D (``decoder_hidden``).
        self.pair_condition_dim = self.hidden
        self.max_interaction_types = int(max(1, max_interaction_types))
        self.prot_atom_feat_dim = int(max(0, prot_atom_feat_dim))
        self.allres_chi_k = int(max(1, allres_chi_k))
        self.decoder_hidden = int(max(64, decoder_hidden))
        self.decoder_depth = int(max(2, decoder_depth))
        self.rbf_n = int(max(4, rbf_n))
        self.max_tr_step = float(max_tr_step)
        self.max_rot_rad = float(max_rot_rad)
        self.ligand_max_tr_step = float(self.max_tr_step if ligand_max_tr_step is None else ligand_max_tr_step)
        self.ligand_max_rot_rad = float(self.max_rot_rad if ligand_max_rot_rad is None else ligand_max_rot_rad)
        self.max_torsion_rad = float(max_torsion_rad)
        # Protein DOFs use signed state-conditioned coefficients rather than
        # multiplicative update gates.
        self.lp_atom_topk = int(max(0, lp_atom_topk))
        self.lp_atom_cutoff = float(lp_atom_cutoff)
        self.lp_atom_max_edges = int(max(0, lp_atom_max_edges))
        self.use_e3nn_tp = bool(use_e3nn_tp)
        self.e3nn_tp_scalar_channels = int(max(8, e3nn_tp_scalar_channels))
        self.e3nn_tp_vector_channels = int(max(1, e3nn_tp_vector_channels))
        self.e3nn_tp_lmax = int(max(1, min(2, e3nn_tp_lmax)))
        self.e3nn_tp_radial_hidden = int(max(64, e3nn_tp_radial_hidden))
        self.use_backbone_vectors = bool(use_backbone_vectors)
        self.backbone_vector_scale = float(max(0.0, min(2.0, backbone_vector_scale)))
        self.use_global_to_local_residual = bool(use_global_to_local_residual)
        self.global_to_local_residual_scale = float(max(0.0, min(2.0, global_to_local_residual_scale)))
        self.enable_torsion_stateflow_v3 = bool(enable_torsion_stateflow_v3)

        H = self.hidden
        D = self.decoder_hidden
        depth = self.decoder_depth
        R = self.rbf_n

        # Adapters: only invariant scalar geometric descriptors are concatenated.
        self.lig_adapter = _mlp(H + R + 5, D, H, depth=depth, zero_last=False)
        self.res_adapter = _mlp(H + R * 2 + 8, D, H, depth=depth, zero_last=False)
        self.anchor_adapter = _mlp(H + R + 5, D, H, depth=depth, zero_last=False)

        global_in = H * 5 + R * 3 + 12
        self.global_context = _mlp(global_in, D, H, depth=depth, zero_last=False)
        self.global_lig_residual = _mlp(H * 2, max(D // 2, 256), H + 1, depth=2, zero_last=True)
        self.global_res_residual = _mlp(H * 2, max(D // 2, 256), H + 1, depth=2, zero_last=True)
        self.global_anchor_residual = _mlp(H * 2, max(D // 2, 256), H + 1, depth=2, zero_last=True)

        self.trans_coeff = _mlp(H, D, 7, depth=depth, zero_last=zero_last)
        self.rot_coeff = _mlp(H, D, 6, depth=depth, zero_last=zero_last)
        self.backbone_vector_channels = int(max(1, H // 4))
        Cb = self.backbone_vector_channels
        # New protein-vector residual path. These parameters are additive only:
        # existing checkpoint tensors keep their shapes and load normally.
        self.lig_vec_pool_coeff = _mlp(H, max(D // 2, 256), Cb, depth=2, zero_last=False)
        self.res_vec_pool_coeff = _mlp(H, max(D // 2, 256), Cb, depth=2, zero_last=False)
        self.anchor_vec_pool_coeff = _mlp(H, max(D // 2, 256), Cb, depth=2, zero_last=False)
        self.trans_backbone_vec_coeff = _mlp(H, max(D // 2, 256), 3, depth=2, zero_last=zero_last)
        self.rot_backbone_vec_coeff = _mlp(H, max(D // 2, 256), 4, depth=2, zero_last=zero_last)

        # Sparse ligand atom <-> pocket protein atom micro-interaction.
        atom_feat_in = max(1, self.prot_atom_feat_dim)
        self.prot_atom_adapter = _mlp(atom_feat_in + H + R * 2 + 6, max(D // 2, 256), H, depth=2, zero_last=False)
        lp_pair_in = H * 2 + R + 8
        self.lp_msg = _mlp(lp_pair_in, max(D // 2, 256), H + 1, depth=2, zero_last=False)
        self.lp_lig_update = _mlp(H * 2, max(D // 2, 256), H, depth=2, zero_last=False)
        self.lp_atom_update = _mlp(H * 2, max(D // 2, 256), H, depth=2, zero_last=False)
        self.atom_to_res_gate = _mlp(H + R + 6, max(D // 2, 128), 1, depth=2, zero_last=False)

        if self.use_e3nn_tp:
            self.e3nn_atom_to_lig = E3NNTensorProductLiteBlock(
                hidden=H,
                rbf_n=R,
                scalar_channels=self.e3nn_tp_scalar_channels,
                vector_channels=self.e3nn_tp_vector_channels,
                lmax=self.e3nn_tp_lmax,
                radial_hidden=self.e3nn_tp_radial_hidden,
            )
            self.e3nn_lig_to_atom = E3NNTensorProductLiteBlock(
                hidden=H,
                rbf_n=R,
                scalar_channels=self.e3nn_tp_scalar_channels,
                vector_channels=self.e3nn_tp_vector_channels,
                lmax=self.e3nn_tp_lmax,
                radial_hidden=self.e3nn_tp_radial_hidden,
            )
        else:
            self.e3nn_atom_to_lig = None
            self.e3nn_lig_to_atom = None

        pair_in = H * 2 + R + 16
        pair_out = self.max_interaction_types + 5
        self.pair_trunk = _mlp(pair_in, D, H, depth=depth, zero_last=False)
        self.pair_head = _mlp(H, max(D // 2, 128), pair_out, depth=2, zero_last=zero_last)

        res_head_in = H * 2 + R * 3 + 12
        self.res_frame_head = _mlp(res_head_in, D, 12, depth=depth, zero_last=zero_last)
        self.allres_chi_head = _mlp(res_head_in, D, self.allres_chi_k * 2, depth=depth, zero_last=zero_last)
        self.res_vec_channel_coeff = _mlp(H * 2, max(D // 2, 256), Cb * 4, depth=2, zero_last=False)
        self.res_frame_vec_coeff = _mlp(res_head_in, max(D // 2, 256), 4, depth=2, zero_last=zero_last)
        pair_vec_in = 8
        self.pair_vec_head = _mlp(pair_vec_in, max(D // 4, 128), pair_out, depth=2, zero_last=zero_last)

        torsion_in = H * 4 + R + 15
        self.torsion_head = _mlp(torsion_in, D, 1, depth=depth, zero_last=zero_last)
        self.torsion_stateflow_v3 = (
            TorsionStateFlowV3(
                atom_hidden=H,
                torsion_hidden=int(torsion_v3_hidden),
                graph_blocks=int(torsion_v3_graph_blocks),
                message_hidden=int(torsion_v3_message_hidden),
                rbf_n=R,
                max_torsion_rad=self.max_torsion_rad,
                direct_residual_mix=float(torsion_v3_direct_residual_mix),
                s_min=float(torsion_v3_s_min),
                dense_torsion_limit=int(torsion_v3_dense_limit),
                nearest_topk=int(torsion_v3_nearest_topk),
                strict_inputs=bool(torsion_v3_strict_inputs),
            )
            if self.enable_torsion_stateflow_v3
            else None
        )
        chi_in = H * 2 + R + 13
        self.local_chi_head = _mlp(chi_in, D, 2, depth=depth, zero_last=zero_last)

    # ------------------------------------------------------------------
    # Token and invariant feature construction.
    # ------------------------------------------------------------------
    def _adapt_backbone_tokens(
        self,
        *,
        h_lig: torch.Tensor,
        h_res: Optional[torch.Tensor],
        h_anchor: Optional[torch.Tensor],
        lig_atom_pos_t: torch.Tensor,
        atom_batch: torch.Tensor,
        prot_res_pos: Optional[torch.Tensor],
        res_batch: Optional[torch.Tensor],
        anchor_pos: Optional[torch.Tensor],
        anchor_batch: Optional[torch.Tensor],
        p_res: Optional[torch.Tensor],
        p_anchor: Optional[torch.Tensor],
        B: int,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = lig_atom_pos_t.device
        dtype = h_lig.dtype
        atom_batch = atom_batch.to(device=device, dtype=torch.long)
        tcol = t.to(device=device, dtype=dtype).view(-1, 1)
        lig_center = _scatter_mean(lig_atom_pos_t.to(torch.float32), atom_batch, B).to(torch.float32)
        lig_rel = lig_atom_pos_t.to(torch.float32) - lig_center[atom_batch]
        lig_r = lig_rel.norm(dim=-1, keepdim=True)
        lig_geom = torch.cat([
            _rbf(lig_r, n=self.rbf_n),
            lig_r.to(dtype) / 10.0,
            tcol[atom_batch],
            torch.ones((h_lig.shape[0], 3), device=device, dtype=dtype),
        ], dim=-1)
        h_l = h_lig + self.lig_adapter(torch.cat([h_lig, lig_geom.to(dtype)], dim=-1))

        res_fallback_mask = torch.ones((B,), device=device, dtype=torch.bool)
        anchor_fallback_mask = torch.ones((B,), device=device, dtype=torch.bool)
        if h_res is not None and h_res.numel() > 0 and prot_res_pos is not None and res_batch is not None:
            res_batch_l = res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0))
            res_pos_f = prot_res_pos.to(device=device, dtype=torch.float32)
            res_vec_lig = lig_center[res_batch_l] - res_pos_f
            res_lig_d = res_vec_lig.norm(dim=-1, keepdim=True)
            p = p_res.to(device=device, dtype=dtype).view(-1, 1) if torch.is_tensor(p_res) and int(p_res.numel()) == int(h_res.shape[0]) else h_res.new_zeros((h_res.shape[0], 1))
            # Anchor distance for residues is optional; fill zero RBF if no anchors.
            if anchor_pos is not None and h_anchor is not None and h_anchor.numel() > 0 and anchor_batch is not None:
                # Temporary unweighted anchor center for invariant distance only.
                ab_tmp = anchor_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0))
                a_center_tmp = _scatter_mean(anchor_pos.to(device=device, dtype=torch.float32), ab_tmp, B)
                res_anchor_d = (a_center_tmp[res_batch_l] - res_pos_f).norm(dim=-1, keepdim=True)
            else:
                res_anchor_d = res_lig_d.new_zeros(res_lig_d.shape)
            res_geom = torch.cat([
                _rbf(res_lig_d, n=self.rbf_n),
                _rbf(res_anchor_d, n=self.rbf_n),
                res_lig_d.to(dtype) / 10.0,
                res_anchor_d.to(dtype) / 10.0,
                p,
                tcol[res_batch_l],
                torch.ones((h_res.shape[0], 4), device=device, dtype=dtype),
            ], dim=-1)
            h_r = h_res + self.res_adapter(torch.cat([h_res, res_geom.to(dtype)], dim=-1))
            res_w = p.view(-1).to(torch.float32).clamp_min(0.0)
            res_center, res_fallback_mask = _scatter_weighted_mean_with_fallback(res_pos_f, res_w, res_batch_l, B)
        else:
            h_r = h_lig.new_zeros((0, self.hidden))
            res_center = lig_center.clone()

        if h_anchor is not None and h_anchor.numel() > 0 and anchor_pos is not None and anchor_batch is not None:
            anchor_batch_l = anchor_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0))
            p = p_anchor.to(device=device, dtype=dtype).view(-1, 1) if torch.is_tensor(p_anchor) and int(p_anchor.numel()) == int(h_anchor.shape[0]) else h_anchor.new_zeros((h_anchor.shape[0], 1))
            avec = lig_center[anchor_batch_l] - anchor_pos.to(device=device, dtype=torch.float32)
            ad = avec.norm(dim=-1, keepdim=True)
            a_geom = torch.cat([
                _rbf(ad, n=self.rbf_n),
                ad.to(dtype) / 10.0,
                p,
                tcol[anchor_batch_l],
                torch.ones((h_anchor.shape[0], 2), device=device, dtype=dtype),
            ], dim=-1)
            h_a = h_anchor + self.anchor_adapter(torch.cat([h_anchor, a_geom.to(dtype)], dim=-1))
            anchor_w = p.view(-1).to(torch.float32).clamp_min(0.0)
            anchor_center, anchor_fallback_mask = _scatter_weighted_mean_with_fallback(anchor_pos.to(device=device, dtype=torch.float32), anchor_w, anchor_batch_l, B)
        else:
            h_a = h_lig.new_zeros((0, self.hidden))
            anchor_center = lig_center.clone()

        h_pool = _scatter_mean(h_l, atom_batch, B)
        if h_r.numel() > 0 and torch.is_tensor(p_res) and res_batch is not None and int(p_res.numel()) == int(h_r.shape[0]):
            res_pool, _ = _scatter_weighted_mean_with_fallback(
                h_r,
                p_res.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )
        else:
            res_pool = h_pool.new_zeros((B, self.hidden))
        if h_a.numel() > 0 and torch.is_tensor(p_anchor) and anchor_batch is not None and int(p_anchor.numel()) == int(h_a.shape[0]):
            anchor_pool, _ = _scatter_weighted_mean_with_fallback(
                h_a,
                p_anchor.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                anchor_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )
        else:
            anchor_pool = h_pool.new_zeros((B, self.hidden))
        return h_l, h_r, h_a, h_pool, res_pool, anchor_pool, lig_center, res_center, anchor_center, res_fallback_mask, anchor_fallback_mask

    def _apply_global_to_local_residual(
        self,
        *,
        h_l: torch.Tensor,
        h_r: torch.Tensor,
        h_a: torch.Tensor,
        g_ctx: torch.Tensor,
        atom_batch: torch.Tensor,
        res_batch: Optional[torch.Tensor],
        anchor_batch: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Write invariant global context back into local scalar tokens.

        This is deliberately scalar-only: it lets search/global pocket context
        recalibrate local tokens, while vector outputs remain built from
        equivariant geometric bases downstream.
        """
        device = g_ctx.device
        B = int(g_ctx.shape[0])
        stats: Dict[str, Any] = {
            "global_to_local_residual_enabled": bool(self.use_global_to_local_residual),
            "global_to_local_residual_scale": float(self.global_to_local_residual_scale),
            "global_lig_residual_norm": torch.zeros((0,), device=device),
            "global_res_residual_norm": torch.zeros((0,), device=device),
            "global_anchor_residual_norm": torch.zeros((0,), device=device),
            "global_lig_residual_gate": torch.zeros((0,), device=device),
            "global_res_residual_gate": torch.zeros((0,), device=device),
            "global_anchor_residual_gate": torch.zeros((0,), device=device),
            "global_lig_residual_coeff": torch.zeros((0,), device=device),
            "global_res_residual_coeff": torch.zeros((0,), device=device),
            "global_anchor_residual_coeff": torch.zeros((0,), device=device),
        }
        if (not self.use_global_to_local_residual) or self.global_to_local_residual_scale <= 0.0 or B <= 0:
            return h_l, h_r, h_a, stats

        scale = float(self.global_to_local_residual_scale)

        def _apply(
            h: torch.Tensor,
            batch: Optional[torch.Tensor],
            module: nn.Module,
            norm_key: str,
            gate_key: str,
            coeff_key: str,
        ) -> torch.Tensor:
            if h.numel() == 0 or batch is None or int(batch.numel()) != int(h.shape[0]):
                return h
            b = batch.to(device=device, dtype=torch.long).view(-1).clamp(min=0, max=max(B - 1, 0))
            raw = module(torch.cat([h.to(torch.float32), g_ctx[b].to(torch.float32)], dim=-1))
            delta = torch.tanh(raw[:, : self.hidden]).to(torch.float32)
            coeff = torch.tanh(raw[:, self.hidden]).to(torch.float32)
            context_residual = coeff[:, None] * torch.tanh(g_ctx[b].to(torch.float32))
            residual = scale * (delta + 0.25 * context_residual)
            stats[norm_key] = residual.detach().norm(dim=-1)
            stats[gate_key] = torch.ones_like(coeff).detach()
            stats[coeff_key] = coeff.detach()
            return h + residual.to(h.dtype)

        h_l = _apply(
            h_l,
            atom_batch,
            self.global_lig_residual,
            "global_lig_residual_norm",
            "global_lig_residual_gate",
            "global_lig_residual_coeff",
        )
        h_r = _apply(
            h_r,
            res_batch,
            self.global_res_residual,
            "global_res_residual_norm",
            "global_res_residual_gate",
            "global_res_residual_coeff",
        )
        h_a = _apply(
            h_a,
            anchor_batch,
            self.global_anchor_residual,
            "global_anchor_residual_norm",
            "global_anchor_residual_gate",
            "global_anchor_residual_coeff",
        )
        return h_l, h_r, h_a, stats

    def _build_lp_edges(
        self,
        *,
        lig_pos: torch.Tensor,
        lig_batch: torch.Tensor,
        atom_pos: torch.Tensor,
        atom_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sparse ligand atom -> pocket protein atom edges.

        Edges are selected by per-ligand top-k within each batch, with optional
        distance cutoff and global cap.  Selection uses distances only; no label
        sidecar is used.
        """
        if self.lp_atom_topk <= 0 or self.lp_atom_max_edges <= 0 or lig_pos.numel() == 0 or atom_pos.numel() == 0:
            dev = lig_pos.device
            return torch.zeros((0,), device=dev, dtype=torch.long), torch.zeros((0,), device=dev, dtype=torch.long), lig_pos.new_zeros((0, 1))
        L_list: list[torch.Tensor] = []
        P_list: list[torch.Tensor] = []
        D_list: list[torch.Tensor] = []
        for b in torch.unique(lig_batch).tolist():
            lm = (lig_batch == int(b)).nonzero(as_tuple=False).view(-1)
            pm = (atom_batch == int(b)).nonzero(as_tuple=False).view(-1)
            if lm.numel() == 0 or pm.numel() == 0:
                continue
            d = torch.cdist(lig_pos[lm].to(torch.float32), atom_pos[pm].to(torch.float32))
            k = min(int(self.lp_atom_topk), int(pm.numel()))
            vals, inds = torch.topk(d, k=k, largest=False, dim=1)
            lidx = lm[:, None].expand_as(inds).reshape(-1)
            pidx = pm[inds.reshape(-1)]
            dist = vals.reshape(-1, 1)
            if self.lp_atom_cutoff > 0:
                keep = dist.view(-1) <= float(self.lp_atom_cutoff)
                lidx, pidx, dist = lidx[keep], pidx[keep], dist[keep]
            L_list.append(lidx)
            P_list.append(pidx)
            D_list.append(dist)
        if not L_list:
            dev = lig_pos.device
            return torch.zeros((0,), device=dev, dtype=torch.long), torch.zeros((0,), device=dev, dtype=torch.long), lig_pos.new_zeros((0, 1))
        li = torch.cat(L_list, dim=0)
        pi = torch.cat(P_list, dim=0)
        di = torch.cat(D_list, dim=0)
        if li.numel() > self.lp_atom_max_edges:
            order = torch.argsort(di.view(-1))[: self.lp_atom_max_edges]
            li, pi, di = li[order], pi[order], di[order]
        return li, pi, di

    def _apply_prot_atom_context(
        self,
        *,
        h_l: torch.Tensor,
        h_r: torch.Tensor,
        selection: Optional[LocalFlexSelection],
        lig_atom_pos_t: torch.Tensor,
        atom_batch: torch.Tensor,
        prot_atom_pos: Optional[torch.Tensor],
        prot_atom_feat: Optional[torch.Tensor],
        prot_atom_res_index: Optional[torch.Tensor],
        prot_atom_batch: Optional[torch.Tensor],
        prot_res_pos: Optional[torch.Tensor],
        res_batch: Optional[torch.Tensor],
        lig_center: torch.Tensor,
        B: int,
        device: torch.device,
        sidecar_lig_vdw_radius: Optional[torch.Tensor] = None,
        sidecar_lig_partial_charge: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_donor: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        sidecar_lig_is_aromatic: Optional[torch.Tensor] = None,
        sidecar_lig_is_hydrophobe: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        R = int(h_r.shape[0])
        L = int(h_l.shape[0])
        z_force = h_r.new_zeros((R, 3), dtype=torch.float32)
        z_contact = h_r.new_zeros((R,), dtype=torch.float32)
        z_lig_force = h_l.new_zeros((L, 3), dtype=torch.float32)
        stats: Dict[str, Any] = {
            "lp_atom_edges": 0,
            "lp_atom_context_active": 0,
            "tensor_product_enabled": int(self.use_e3nn_tp),
            "e3nn_tp_edges": 0,
            "e3nn_tp_weight_numel": 0,
        }
        if (
            R <= 0
            or selection is None
            or selection.local_prot_atom_index.numel() == 0
            or prot_atom_pos is None
            or prot_atom_res_index is None
            or prot_atom_pos.numel() == 0
            or prot_atom_res_index.numel() == 0
        ):
            return h_l, h_r, z_force, z_contact, z_lig_force, stats

        idx = selection.local_prot_atom_index.to(device=device, dtype=torch.long).view(-1)
        parent_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
        valid = (idx >= 0) & (idx < int(prot_atom_pos.shape[0])) & (idx < int(parent_all.numel()))
        if not bool(valid.any()):
            return h_l, h_r, z_force, z_contact, z_lig_force, stats
        idx = idx[valid]
        parent = parent_all[idx]
        valid_parent = (parent >= 0) & (parent < R)
        if not bool(valid_parent.any()):
            return h_l, h_r, z_force, z_contact, z_lig_force, stats
        idx = idx[valid_parent]
        parent = parent[valid_parent]

        atom_feat_dim = int(max(1, self.prot_atom_feat_dim))
        if torch.is_tensor(prot_atom_feat) and prot_atom_feat.ndim == 2 and int(prot_atom_feat.shape[0]) > int(idx.max().item()):
            afe = prot_atom_feat.to(device=device, dtype=torch.float32)[idx]
            if int(afe.shape[-1]) < atom_feat_dim:
                afe = torch.cat([afe, afe.new_zeros((afe.shape[0], atom_feat_dim - int(afe.shape[-1])))], dim=-1)
            elif int(afe.shape[-1]) > atom_feat_dim:
                afe = afe[:, :atom_feat_dim]
        else:
            afe = h_r.new_zeros((idx.numel(), atom_feat_dim), dtype=torch.float32)

        if torch.is_tensor(prot_atom_batch) and int(prot_atom_batch.numel()) > int(idx.max().item()):
            ab = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)[idx].clamp(min=0, max=max(B - 1, 0))
        elif res_batch is not None and int(res_batch.numel()) == R:
            ab = res_batch.to(device=device, dtype=torch.long).view(-1)[parent].clamp(min=0, max=max(B - 1, 0))
        else:
            ab = torch.zeros((idx.numel(),), device=device, dtype=torch.long)

        apos = prot_atom_pos.to(device=device, dtype=torch.float32)[idx]
        lig_vec = lig_center.to(device=device, dtype=torch.float32)[ab] - apos
        lig_dist = lig_vec.norm(dim=-1, keepdim=True)
        if prot_res_pos is not None and int(prot_res_pos.shape[0]) == R:
            res_vec = prot_res_pos.to(device=device, dtype=torch.float32)[parent] - apos
            res_dist = res_vec.norm(dim=-1, keepdim=True)
        else:
            res_dist = lig_dist.new_zeros(lig_dist.shape)
        atom_geom = torch.cat([
            _rbf(lig_dist, n=self.rbf_n),
            _rbf(res_dist, n=self.rbf_n),
            lig_dist / 10.0,
            res_dist / 5.0,
            torch.exp(-lig_dist / 5.0).clamp(0.0, 1.0),
            torch.ones((idx.numel(), 3), device=device, dtype=torch.float32),
        ], dim=-1)
        atom_h = self.prot_atom_adapter(torch.cat([afe, h_r[parent].to(torch.float32), atom_geom], dim=-1))

        # Explicit sparse ligand atom <-> protein atom communication.
        li, pi_local, lpd = self._build_lp_edges(
            lig_pos=lig_atom_pos_t.to(torch.float32),
            lig_batch=atom_batch.to(device=device, dtype=torch.long),
            atom_pos=apos,
            atom_batch=ab,
        )
        stats["lp_atom_edges"] = int(li.numel())
        if li.numel() > 0:
            max_lig = int(li.max().item()) if li.numel() > 0 else -1
            lig_vdw = sidecar_lig_vdw_radius.to(device=device, dtype=torch.float32).view(-1, 1)[li] if torch.is_tensor(sidecar_lig_vdw_radius) and int(sidecar_lig_vdw_radius.numel()) > max_lig else lpd.new_zeros((li.numel(), 1))
            lig_q = sidecar_lig_partial_charge.to(device=device, dtype=torch.float32).view(-1, 1)[li] if torch.is_tensor(sidecar_lig_partial_charge) and int(sidecar_lig_partial_charge.numel()) > max_lig else lpd.new_zeros((li.numel(), 1))
            lig_flags = torch.cat([
                (x.to(device=device, dtype=torch.float32).view(-1, 1)[li] if torch.is_tensor(x) and int(x.numel()) > max_lig else lpd.new_zeros((li.numel(), 1)))
                for x in [sidecar_lig_is_hbond_donor, sidecar_lig_is_hbond_acceptor, sidecar_lig_is_aromatic, sidecar_lig_is_hydrophobe]
            ], dim=-1)
            overlap = torch.relu((lig_vdw.clamp_min(0.0) + 1.7) - lpd) / 5.0

            if self.use_e3nn_tp and self.e3nn_atom_to_lig is not None and self.e3nn_lig_to_atom is not None:
                h_l, tp_lig_vec, tp_stats_l = self.e3nn_atom_to_lig(
                    src_h=atom_h,
                    dst_h=h_l,
                    src_pos=apos,
                    dst_pos=lig_atom_pos_t.to(torch.float32),
                    edge_src=pi_local,
                    edge_dst=li,
                    edge_dist=lpd,
                )
                atom_h, tp_atom_vec, tp_stats_p = self.e3nn_lig_to_atom(
                    src_h=h_l,
                    dst_h=atom_h,
                    src_pos=lig_atom_pos_t.to(torch.float32),
                    dst_pos=apos,
                    edge_src=li,
                    edge_dst=pi_local,
                    edge_dist=lpd,
                )
                z_lig_force = z_lig_force + tp_lig_vec.to(z_lig_force.dtype)
                atom_tp_res_force = _scatter_mean(tp_atom_vec.to(torch.float32), parent, R)
                stats["e3nn_tp_edges"] = int(tp_stats_l.get("tp_edges", 0)) + int(tp_stats_p.get("tp_edges", 0))
                stats["e3nn_tp_weight_numel"] = int(tp_stats_l.get("tp_weight_numel", 0)) + int(tp_stats_p.get("tp_weight_numel", 0))
            else:
                atom_tp_res_force = h_r.new_zeros((R, 3), dtype=torch.float32)

            lp_feat = torch.cat([
                h_l[li].to(torch.float32),
                atom_h[pi_local].to(torch.float32),
                _rbf(lpd, n=self.rbf_n),
                lpd / 10.0,
                lig_vdw,
                lig_q,
                lig_flags,
                overlap,
            ], dim=-1)
            lp_out = self.lp_msg(lp_feat)
            edge_gate = torch.sigmoid(lp_out[:, 0]).view(-1)
            msg = lp_out[:, 1:]
            lig_msg = _scatter_weighted_mean(msg, edge_gate, li, L)
            atom_msg = _scatter_weighted_mean(msg, edge_gate, pi_local, idx.numel())
            h_l = h_l + self.lp_lig_update(torch.cat([h_l.to(torch.float32), lig_msg.to(torch.float32)], dim=-1)).to(h_l.dtype)
            atom_h = atom_h + self.lp_atom_update(torch.cat([atom_h.to(torch.float32), atom_msg.to(torch.float32)], dim=-1)).to(atom_h.dtype)
            edge_vec_atom_to_lig = lig_atom_pos_t.to(torch.float32)[li] - apos[pi_local]
            edge_unit_atom_to_lig = _unit(edge_vec_atom_to_lig)
            edge_contact = torch.exp(-lpd / 5.0).view(-1).clamp(0.0, 1.0) * edge_gate
            res_force_edges = _scatter_weighted_mean(edge_unit_atom_to_lig * edge_contact[:, None], edge_contact, pi_local, idx.numel())
            atom_res_force_extra = _scatter_weighted_mean(res_force_edges, torch.ones((idx.numel(),), device=device), parent, R) + atom_tp_res_force
            z_lig_force = z_lig_force + _scatter_weighted_mean(-edge_unit_atom_to_lig * edge_contact[:, None], edge_contact, li, L)
            stats["lp_atom_context_active"] = 1
        else:
            atom_res_force_extra = h_r.new_zeros((R, 3), dtype=torch.float32)

        contact = torch.exp(-lig_dist / 5.0).clamp(0.0, 1.0)
        gate_feat = torch.cat([atom_h.to(torch.float32), _rbf(lig_dist, n=self.rbf_n), lig_dist / 10.0, contact, torch.ones((idx.numel(), 4), device=device)], dim=-1)
        gate = torch.sigmoid(self.atom_to_res_gate(gate_feat)).view(-1)
        res_atom_ctx = _scatter_weighted_mean(atom_h, gate, parent, R)
        res_atom_force = _scatter_weighted_mean(_unit(lig_vec) * contact, gate, parent, R) + atom_res_force_extra
        res_atom_contact = _scatter_weighted_mean(contact, gate, parent, R).view(-1).clamp(0.0, 1.0)
        return h_l, h_r + res_atom_ctx.to(h_r.dtype), res_atom_force, res_atom_contact, z_lig_force, stats

    def _local_residue_force(
        self,
        *,
        selection: Optional[LocalFlexSelection],
        res_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if selection is None or selection.local_res_index.numel() == 0:
            return torch.zeros((res_count, 3), device=device, dtype=dtype), torch.zeros((res_count,), device=device, dtype=dtype)
        local_res = selection.local_res_index.to(device=device, dtype=torch.long)
        force_local = selection.local_res_force_vec.to(device=device, dtype=dtype) if selection.local_res_force_vec.numel() > 0 else torch.zeros((local_res.numel(), 3), device=device, dtype=dtype)
        contact = selection.local_res_contact_score.to(device=device, dtype=dtype).view(-1) if selection.local_res_contact_score.numel() == local_res.numel() else torch.ones((local_res.numel(),), device=device, dtype=dtype)
        out_f = torch.zeros((res_count, 3), device=device, dtype=dtype)
        out_c = torch.zeros((res_count,), device=device, dtype=dtype)
        valid = (local_res >= 0) & (local_res < int(res_count))
        if bool(valid.any()):
            out_f.index_add_(0, local_res[valid], force_local[valid])
            out_c.index_add_(0, local_res[valid], contact[valid])
        return out_f, out_c.clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # Forward.
    # ------------------------------------------------------------------
    def forward(
        self,
        *,
        backbone_out: Any,
        lig_atom_pos_t: torch.Tensor,
        atom_batch: torch.Tensor,
        n_atom: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        prot_res_pos: Optional[torch.Tensor],
        res_batch: Optional[torch.Tensor],
        t: torch.Tensor,
        rotatable_bonds: torch.Tensor,
        torsion_batch: Optional[torch.Tensor],
        torsion_group_tid: torch.Tensor,
        torsion_group_index: torch.Tensor,
        torsion_dihedral_quads: Optional[torch.Tensor],
        lig_atom_pos_seed: Optional[torch.Tensor],
        selection: Optional[LocalFlexSelection],
        chi_axis_bond_index: Optional[torch.Tensor],
        chi_res_index: Optional[torch.Tensor],
        chi_batch: Optional[torch.Tensor],
        prot_atom_pos: Optional[torch.Tensor],
        prot_atom_feat: Optional[torch.Tensor],
        prot_atom_res_index: Optional[torch.Tensor],
        prot_atom_batch: Optional[torch.Tensor],
        sidecar_lig_vdw_radius: Optional[torch.Tensor] = None,
        sidecar_lig_partial_charge: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_donor: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        sidecar_lig_is_aromatic: Optional[torch.Tensor] = None,
        sidecar_lig_is_hydrophobe: Optional[torch.Tensor] = None,
        static_conditioning: Optional[Any] = None,
    ) -> StrictSE3DecoderResult:
        pos = lig_atom_pos_t.to(torch.float32)
        device = pos.device
        dtype = lig_atom_pos_t.dtype
        B = int(n_atom.shape[0])
        atom_batch_l = atom_batch.to(device=device, dtype=torch.long)

        h_lig = backbone_out.h_lig.to(torch.float32)
        h_res = backbone_out.h_res.to(torch.float32) if getattr(backbone_out, "h_res", None) is not None else None
        h_anchor = backbone_out.h_anchor.to(torch.float32) if getattr(backbone_out, "h_anchor", None) is not None else None
        v_lig_bb = getattr(backbone_out, "v_lig", None)
        v_res_bb = getattr(backbone_out, "v_res", None)
        v_anchor_bb = getattr(backbone_out, "v_anchor", None)
        p_res = backbone_out.p_res if getattr(backbone_out, "p_res", None) is not None else None
        p_anchor = backbone_out.p_anchor if getattr(backbone_out, "p_anchor", None) is not None else None

        h_l, h_r, h_a, h_pool, res_pool, anchor_pool, lig_center, res_center, anchor_center, res_fb, anchor_fb = self._adapt_backbone_tokens(
            h_lig=h_lig,
            h_res=h_res,
            h_anchor=h_anchor,
            lig_atom_pos_t=pos,
            atom_batch=atom_batch_l,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            anchor_pos=anchor_pos,
            anchor_batch=anchor_batch,
            p_res=p_res,
            p_anchor=p_anchor,
            B=B,
            t=t,
        )
        h_l, h_r, atom_res_force, atom_res_contact, lig_atom_force, lp_stats = self._apply_prot_atom_context(
            h_l=h_l,
            h_r=h_r,
            selection=selection,
            lig_atom_pos_t=pos,
            atom_batch=atom_batch_l,
            prot_atom_pos=prot_atom_pos,
            prot_atom_feat=prot_atom_feat,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            lig_center=lig_center,
            B=B,
            device=device,
            sidecar_lig_vdw_radius=sidecar_lig_vdw_radius,
            sidecar_lig_partial_charge=sidecar_lig_partial_charge,
            sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
            sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
            sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
            sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
        )
        if h_r.numel() > 0 and torch.is_tensor(p_res) and res_batch is not None and int(p_res.numel()) == int(h_r.shape[0]):
            res_pool, res_pool_fb = _scatter_weighted_mean_with_fallback(
                h_r,
                p_res.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )
        else:
            res_pool_fb = torch.ones((B,), device=device, dtype=torch.bool)

        local_force_complex = pos.new_zeros((B, 3))
        local_center = 0.5 * (res_center + anchor_center)
        if selection is not None and selection.local_res_index.numel() > 0 and prot_res_pos is not None and res_batch is not None:
            lr = selection.local_res_index.to(device=device, dtype=torch.long)
            valid_lr = (lr >= 0) & (lr < int(prot_res_pos.shape[0])) & (lr < int(res_batch.numel()))
            if bool(valid_lr.any()):
                lr = lr[valid_lr]
                rb = res_batch.to(device=device, dtype=torch.long)[lr].clamp(min=0, max=max(B - 1, 0))
                if selection.local_res_force_vec.numel() >= valid_lr.numel():
                    lf = selection.local_res_force_vec.to(device=device, dtype=torch.float32)[valid_lr]
                    local_force_complex = _scatter_mean(lf, rb, B)
                local_center = _scatter_mean(prot_res_pos.to(device=device, dtype=torch.float32)[lr], rb, B)
        if atom_res_force.numel() > 0 and res_batch is not None and int(res_batch.numel()) == int(atom_res_force.shape[0]):
            rb_all = res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0))
            local_force_complex = local_force_complex + _scatter_mean(atom_res_force, rb_all, B)

        d_lr = (lig_center - res_center).norm(dim=-1, keepdim=True)
        d_la = (lig_center - anchor_center).norm(dim=-1, keepdim=True)
        d_llocal = (lig_center - local_center).norm(dim=-1, keepdim=True)
        local_force_norm = local_force_complex.norm(dim=-1, keepdim=True)
        g_features = torch.cat([
            h_pool,
            res_pool,
            anchor_pool,
            h_pool - res_pool,
            h_pool - anchor_pool,
            _rbf(d_lr, n=self.rbf_n),
            _rbf(d_la, n=self.rbf_n),
            _rbf(d_llocal, n=self.rbf_n),
            d_lr / 10.0,
            d_la / 10.0,
            d_llocal / 10.0,
            local_force_norm,
            _cos(lig_center - res_center, lig_center - anchor_center),
            _cos(lig_center - local_center, local_force_complex),
            t.to(device=device, dtype=torch.float32).view(-1, 1),
            res_fb.to(torch.float32).view(-1, 1),
            anchor_fb.to(torch.float32).view(-1, 1),
            torch.ones((B, 3), device=device, dtype=torch.float32),
        ], dim=-1)
        g_ctx = self.global_context(g_features)
        h_l, h_r, h_a, global_local_stats = self._apply_global_to_local_residual(
            h_l=h_l,
            h_r=h_r,
            h_a=h_a,
            g_ctx=g_ctx,
            atom_batch=atom_batch_l,
            res_batch=res_batch,
            anchor_batch=anchor_batch,
        )
        h_pool = _scatter_mean(h_l, atom_batch_l, B)
        if h_r.numel() > 0 and torch.is_tensor(p_res) and res_batch is not None and int(p_res.numel()) == int(h_r.shape[0]):
            res_pool, _ = _scatter_weighted_mean_with_fallback(
                h_r,
                p_res.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )
        if h_a.numel() > 0 and torch.is_tensor(p_anchor) and anchor_batch is not None and int(p_anchor.numel()) == int(h_a.shape[0]):
            anchor_pool, _ = _scatter_weighted_mean_with_fallback(
                h_a,
                p_anchor.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                anchor_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )

        # Vector bases.  Directions are never fed as scalar features.
        use_bb_vec = bool(self.use_backbone_vectors)
        lig_bb_vec = _combine_vector_channels(v_lig_bb, self.lig_vec_pool_coeff(h_l), int(h_l.shape[0])) if use_bb_vec else h_l.new_zeros((int(h_l.shape[0]), 3), dtype=torch.float32)
        res_bb_vec = _combine_vector_channels(v_res_bb, self.res_vec_pool_coeff(h_r), int(h_r.shape[0])) if (use_bb_vec and h_r.numel() > 0) else h_l.new_zeros((int(h_r.shape[0]), 3), dtype=torch.float32)
        anchor_bb_vec = _combine_vector_channels(v_anchor_bb, self.anchor_vec_pool_coeff(h_a), int(h_a.shape[0])) if (use_bb_vec and h_a.numel() > 0) else h_l.new_zeros((int(h_a.shape[0]), 3), dtype=torch.float32)
        lig_bb_pool = _scatter_mean(lig_bb_vec, atom_batch_l, B) if lig_bb_vec.numel() > 0 else pos.new_zeros((B, 3))
        if h_r.numel() > 0 and torch.is_tensor(p_res) and res_batch is not None and int(p_res.numel()) == int(h_r.shape[0]):
            res_bb_pool, _ = _scatter_weighted_mean_with_fallback(
                res_bb_vec,
                p_res.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )
        elif h_r.numel() > 0 and res_batch is not None:
            res_bb_pool = _scatter_mean(res_bb_vec, res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)), B)
        else:
            res_bb_pool = pos.new_zeros((B, 3))
        if h_a.numel() > 0 and torch.is_tensor(p_anchor) and anchor_batch is not None and int(p_anchor.numel()) == int(h_a.shape[0]):
            anchor_bb_pool, _ = _scatter_weighted_mean_with_fallback(
                anchor_bb_vec,
                p_anchor.to(device=device, dtype=torch.float32).view(-1).clamp_min(0.0),
                anchor_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)),
                B,
            )
        elif h_a.numel() > 0 and anchor_batch is not None:
            anchor_bb_pool = _scatter_mean(anchor_bb_vec, anchor_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)), B)
        else:
            anchor_bb_pool = pos.new_zeros((B, 3))

        dir_res = _unit(res_center - lig_center)
        dir_anchor = _unit(anchor_center - lig_center)
        dir_local = _unit(local_center - lig_center)
        f_trans_atom = (getattr(backbone_out, "f_lig_trans", None) if getattr(backbone_out, "f_lig_trans", None) is not None else getattr(backbone_out, "f_lig", None))
        f_rot_atom = (getattr(backbone_out, "f_lig_rot", None) if getattr(backbone_out, "f_lig_rot", None) is not None else getattr(backbone_out, "f_lig", None))
        f_trans_pool = _scatter_mean(f_trans_atom.to(torch.float32), atom_batch_l, B) if torch.is_tensor(f_trans_atom) else pos.new_zeros((B, 3))
        f_rot_pool = _scatter_mean(f_rot_atom.to(torch.float32), atom_batch_l, B) if torch.is_tensor(f_rot_atom) else pos.new_zeros((B, 3))
        lig_force_pool = _scatter_mean(lig_atom_force, atom_batch_l, B) if lig_atom_force.numel() > 0 else pos.new_zeros((B, 3))
        local_force_total = local_force_complex + lig_force_pool
        trans_bases = torch.stack([
            dir_res,
            dir_anchor,
            dir_local,
            _unit(local_force_total),
            _unit(f_trans_pool),
            _unit(dir_res + dir_anchor),
            _unit(dir_local + local_force_total),
        ], dim=1)
        c_t = torch.tanh(self.trans_coeff(g_ctx)).to(torch.float32)
        v_trans = (c_t.unsqueeze(-1) * trans_bases).sum(dim=1) * self.ligand_max_tr_step
        if use_bb_vec:
            bb_trans_bases = torch.stack([
                _unit(res_bb_pool),
                _unit(anchor_bb_pool),
                _unit(lig_bb_pool + res_bb_pool),
            ], dim=1)
            c_t_bb = torch.tanh(self.trans_backbone_vec_coeff(g_ctx)).to(torch.float32)
            v_trans = v_trans + self.backbone_vector_scale * (c_t_bb.unsqueeze(-1) * bb_trans_bases).sum(dim=1) * self.ligand_max_tr_step

        r_rel = pos - lig_center[atom_batch_l]
        torque_atom = torch.cross(r_rel, f_rot_atom.to(torch.float32), dim=-1) if torch.is_tensor(f_rot_atom) else pos.new_zeros(pos.shape)
        torque_pool = _scatter_mean(torque_atom, atom_batch_l, B)
        lp_torque_atom = torch.cross(r_rel, lig_atom_force, dim=-1) if lig_atom_force.numel() > 0 else pos.new_zeros(pos.shape)
        lp_torque_pool = _scatter_mean(lp_torque_atom, atom_batch_l, B)
        rot_bases = torch.stack([
            _unit(f_rot_pool),
            _unit(torque_pool),
            _unit(lp_torque_pool),
            _unit(torch.cross(dir_res, dir_anchor, dim=-1)),
            _unit(torch.cross(dir_local, local_force_total, dim=-1)),
            _unit(torch.cross(dir_anchor, local_force_total, dim=-1)),
        ], dim=1)
        c_r = torch.tanh(self.rot_coeff(g_ctx)).to(torch.float32)
        omega = (c_r.unsqueeze(-1) * rot_bases).sum(dim=1) * self.ligand_max_rot_rad
        if use_bb_vec:
            bb_rot_bases = torch.stack([
                _unit(res_bb_pool),
                _unit(anchor_bb_pool),
                _unit(torch.cross(dir_res, res_bb_pool, dim=-1)),
                _unit(torch.cross(dir_anchor, anchor_bb_pool, dim=-1)),
            ], dim=1)
            c_r_bb = torch.tanh(self.rot_backbone_vec_coeff(g_ctx)).to(torch.float32)
            omega = omega + self.backbone_vector_scale * (c_r_bb.unsqueeze(-1) * bb_rot_bases).sum(dim=1) * self.ligand_max_rot_rad

        Rn = int(h_r.shape[0])
        if Rn > 0 and prot_res_pos is not None and res_batch is not None:
            rb = res_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0))
            res_pos = prot_res_pos.to(device=device, dtype=torch.float32)
            local_res_force, local_res_contact = self._local_residue_force(selection=selection, res_count=Rn, device=device, dtype=torch.float32)
            local_res_force = local_res_force + atom_res_force
            local_res_force_base = local_res_force
            local_res_contact = torch.maximum(local_res_contact, atom_res_contact)
            if use_bb_vec:
                res_vec_basis = _combine_multi_vector_channels(
                    v_res_bb,
                    self.res_vec_channel_coeff(torch.cat([h_r, g_ctx[rb]], dim=-1)),
                    n_basis=4,
                    out_dim=Rn,
                )
                local_res_force = local_res_force + self.backbone_vector_scale * res_vec_basis[:, 0]
            else:
                res_vec_basis = pos.new_zeros((Rn, 4, 3))
            res_vec_lig = lig_center[rb] - res_pos
            res_vec_anchor = anchor_center[rb] - res_pos
            res_vec_local = local_center[rb] - res_pos
            d_res_lig = res_vec_lig.norm(dim=-1, keepdim=True)
            d_res_anchor = res_vec_anchor.norm(dim=-1, keepdim=True)
            d_res_local = res_vec_local.norm(dim=-1, keepdim=True)
            f_norm = local_res_force.norm(dim=-1, keepdim=True)
            p_res_vec = p_res.to(device=device, dtype=torch.float32).view(-1, 1) if torch.is_tensor(p_res) and int(p_res.numel()) == Rn else h_r.new_zeros((Rn, 1))
            res_feat = torch.cat([
                h_r,
                g_ctx[rb],
                _rbf(d_res_lig, n=self.rbf_n),
                _rbf(d_res_anchor, n=self.rbf_n),
                _rbf(d_res_local, n=self.rbf_n),
                d_res_lig / 10.0,
                d_res_anchor / 10.0,
                d_res_local / 10.0,
                f_norm,
                _cos(res_vec_lig, res_vec_anchor),
                _cos(res_vec_lig, local_res_force),
                _cos(res_vec_anchor, local_res_force),
                local_res_contact.view(-1, 1),
                p_res_vec,
                t.to(device=device, dtype=torch.float32).view(-1, 1)[rb],
                torch.ones((Rn, 2), device=device, dtype=torch.float32),
            ], dim=-1)
            res_raw = self.res_frame_head(res_feat)
            tr_coeff = torch.tanh(res_raw[:, :6])
            rot_coeff = torch.tanh(res_raw[:, 6:12])
            res_response_coeff = rot_coeff[:, -1]
            res_gate_raw = torch.ones_like(res_response_coeff)
            res_tr_bases = torch.stack([
                _unit(res_vec_lig),
                _unit(res_vec_anchor),
                _unit(res_vec_local),
                _unit(local_res_force),
                _unit(res_vec_lig + local_res_force),
                _unit(res_vec_anchor + res_vec_local),
            ], dim=1)
            res_rot_bases = torch.stack([
                _unit(torch.cross(res_vec_lig, local_res_force, dim=-1)),
                _unit(torch.cross(res_vec_anchor, res_vec_lig, dim=-1)),
                _unit(torch.cross(res_vec_local, local_res_force, dim=-1)),
                _unit(torch.cross(res_vec_anchor, local_res_force, dim=-1)),
                _unit(torch.cross(res_vec_lig, res_vec_local, dim=-1)),
                _unit(torch.cross(res_vec_anchor, res_vec_local, dim=-1)),
            ], dim=1)
            res_tr_update = (tr_coeff.unsqueeze(-1) * res_tr_bases).sum(dim=1) * self.max_tr_step
            res_rot_update = (rot_coeff.unsqueeze(-1) * res_rot_bases).sum(dim=1) * self.max_rot_rad
            if use_bb_vec:
                res_vec_extra = torch.tanh(self.res_frame_vec_coeff(res_feat)).to(torch.float32)
                anchor_vec_r = anchor_bb_pool[rb]
                res_tr_update = res_tr_update + self.backbone_vector_scale * self.max_tr_step * (
                    res_vec_extra[:, 0:1] * _unit(res_vec_basis[:, 0])
                    + res_vec_extra[:, 1:2] * _unit(anchor_vec_r)
                )
                res_rot_update = res_rot_update + self.backbone_vector_scale * self.max_rot_rad * (
                    res_vec_extra[:, 2:3] * _unit(res_vec_basis[:, 1])
                    + res_vec_extra[:, 3:4] * _unit(torch.cross(res_vec_lig, res_vec_basis[:, 0], dim=-1))
                )

            chi_raw = self.allres_chi_head(res_feat).view(Rn, self.allres_chi_k, 2)
            res_chi_response_coeff = torch.tanh(chi_raw[..., 1])
            res_chi_update_all = torch.tanh(chi_raw[..., 0] + chi_raw[..., 1]) * self.max_torsion_rad
            res_chi_gate_all = torch.ones_like(res_chi_update_all)

        else:
            res_tr_update = pos.new_zeros((0, 3))
            res_rot_update = pos.new_zeros((0, 3))
            res_gate_raw = pos.new_zeros((0,))
            res_response_coeff = pos.new_zeros((0,))
            res_chi_update_all = pos.new_zeros((0, self.allres_chi_k))
            res_chi_gate_all = pos.new_zeros((0, self.allres_chi_k))
            res_chi_response_coeff = pos.new_zeros((0, self.allres_chi_k))
            local_res_force = pos.new_zeros((0, 3))
            res_vec_basis = pos.new_zeros((0, 4, 3))

        # Interaction pair head on current-state candidates: scalar invariant features only.
        if selection is not None and selection.local_candidate_pair_lig_index.numel() > 0 and h_r.numel() > 0 and prot_res_pos is not None:
            pair_lig = selection.local_candidate_pair_lig_index.to(device=device, dtype=torch.long)
            pair_res = selection.local_candidate_pair_res_index.to(device=device, dtype=torch.long)
            pair_source = selection.local_candidate_pair_source.to(device=device, dtype=torch.long) if torch.is_tensor(getattr(selection, "local_candidate_pair_source", None)) and int(selection.local_candidate_pair_source.numel()) == int(pair_lig.numel()) else torch.zeros_like(pair_lig)
            valid = (pair_lig >= 0) & (pair_lig < h_l.shape[0]) & (pair_res >= 0) & (pair_res < h_r.shape[0])
            pair_lig = pair_lig[valid]
            pair_res = pair_res[valid]
            pair_source = pair_source[valid]
        else:
            pair_lig = torch.zeros((0,), device=device, dtype=torch.long)
            pair_res = torch.zeros((0,), device=device, dtype=torch.long)
            pair_source = torch.zeros((0,), device=device, dtype=torch.long)
        if pair_lig.numel() > 0:
            dvec = prot_res_pos.to(device=device, dtype=torch.float32)[pair_res] - pos[pair_lig]
            dist = dvec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            pair_force = local_res_force[pair_res] if local_res_force.numel() > 0 else dvec.new_zeros(dvec.shape)
            max_lig = int(pair_lig.max().item())
            lig_vdw = sidecar_lig_vdw_radius.to(device=device, dtype=torch.float32).view(-1, 1)[pair_lig] if torch.is_tensor(sidecar_lig_vdw_radius) and int(sidecar_lig_vdw_radius.numel()) > max_lig else dist.new_zeros((pair_lig.numel(), 1))
            lig_q = sidecar_lig_partial_charge.to(device=device, dtype=torch.float32).view(-1, 1)[pair_lig] if torch.is_tensor(sidecar_lig_partial_charge) and int(sidecar_lig_partial_charge.numel()) > max_lig else dist.new_zeros((pair_lig.numel(), 1))
            lig_flags = torch.cat([
                (x.to(device=device, dtype=torch.float32).view(-1, 1)[pair_lig] if torch.is_tensor(x) and int(x.numel()) > max_lig else dist.new_zeros((pair_lig.numel(), 1)))
                for x in [sidecar_lig_is_hbond_donor, sidecar_lig_is_hbond_acceptor, sidecar_lig_is_aromatic, sidecar_lig_is_hydrophobe]
            ], dim=-1)
            pair_feat = torch.cat([
                h_l[pair_lig],
                h_r[pair_res],
                _rbf(dist, n=self.rbf_n),
                dist / 10.0,
                pair_force.norm(dim=-1, keepdim=True),
                _cos(pair_force, dvec),
                lig_vdw,
                lig_q,
                lig_flags,
                torch.relu((lig_vdw.clamp_min(0.0) + 1.7) - dist) / 5.0,
                torch.ones((pair_lig.numel(), 6), device=device, dtype=torch.float32),
            ], dim=-1)
            pair_h = self.pair_trunk(pair_feat)
            pair_global_match = torch.zeros_like(pair_lig, dtype=torch.bool)
            pair_sparse_match = torch.zeros_like(pair_lig, dtype=torch.bool)
            if static_conditioning is not None:
                pair_condition, pair_global_match, pair_sparse_match = (
                    static_conditioning.pair_condition(
                        pair_lig,
                        pair_res,
                        dtype=pair_h.dtype,
                        target="decoder",
                    )
                )
                if pair_condition.shape != pair_h.shape:
                    raise RuntimeError(
                        "Static decoder pair-conditioning contract mismatch: "
                        f"pair_h={tuple(pair_h.shape)} condition={tuple(pair_condition.shape)}. "
                        "The conditioning adapter must emit strict decoder pair-token width "
                        f"H={self.pair_condition_dim}, not decoder MLP width D={self.decoder_hidden}."
                    )
                pair_h = pair_h + pair_condition
            pair_out = self.pair_head(pair_h)
            if use_bb_vec:
                pair_res_vec = res_vec_basis[pair_res, 0] if res_vec_basis.numel() > 0 else dvec.new_zeros(dvec.shape)
                if res_batch is not None and int(res_batch.numel()) > int(pair_res.max().item()):
                    pair_rb = res_batch.to(device=device, dtype=torch.long).view(-1)[pair_res].clamp(min=0, max=max(B - 1, 0))
                    pair_anchor_vec = anchor_bb_pool[pair_rb]
                else:
                    pair_anchor_vec = dvec.new_zeros(dvec.shape)
                p_pair = p_res.to(device=device, dtype=torch.float32).view(-1, 1)[pair_res] if torch.is_tensor(p_res) and int(p_res.numel()) > int(pair_res.max().item()) else dist.new_zeros((pair_lig.numel(), 1))
                overlap_feat = torch.relu((lig_vdw.clamp_min(0.0) + 1.7) - dist) / 5.0
                pair_vec_feat = torch.cat([
                    dist / 10.0,
                    pair_force.norm(dim=-1, keepdim=True),
                    pair_res_vec.norm(dim=-1, keepdim=True),
                    _cos(pair_res_vec, dvec),
                    _cos(pair_anchor_vec, dvec),
                    _cos(pair_res_vec, pair_force),
                    p_pair,
                    overlap_feat,
                ], dim=-1)
                pair_out = pair_out + self.backbone_vector_scale * self.pair_vec_head(pair_vec_feat)
            inter_pair_logits = pair_out[:, : self.max_interaction_types]
            inter_pair_dist_pred = torch.nn.functional.softplus(pair_out[:, self.max_interaction_types]) + 1e-3
            inter_pair_geom_dist_pred = torch.nn.functional.softplus(pair_out[:, self.max_interaction_types + 1]) + 1e-3
            inter_pair_geom_angle_pred = torch.tanh(pair_out[:, self.max_interaction_types + 2])
            inter_pair_geom_angle2_pred = torch.tanh(pair_out[:, self.max_interaction_types + 3])
            inter_pair_geom_offset_pred = torch.tanh(pair_out[:, self.max_interaction_types + 4])
        else:
            inter_pair_logits = pos.new_zeros((0, self.max_interaction_types))
            inter_pair_dist_pred = pos.new_zeros((0,))
            inter_pair_geom_dist_pred = pos.new_zeros((0,))
            inter_pair_geom_angle_pred = pos.new_zeros((0,))
            inter_pair_geom_angle2_pred = pos.new_zeros((0,))
            inter_pair_geom_offset_pred = pos.new_zeros((0,))
            pair_h = pos.new_zeros((0, self.hidden))
            pair_global_match = torch.zeros((0,), device=device, dtype=torch.bool)
            pair_sparse_match = torch.zeros((0,), device=device, dtype=torch.bool)

        torsion_v3_out: Optional[TorsionStateFlowV3Output] = None
        # The legacy scalar head remains in the state_dict for old checkpoint
        # compatibility, but V3 never executes or consumes it.
        if torch.is_tensor(rotatable_bonds) and rotatable_bonds.numel() > 0:
            bonds = rotatable_bonds.to(device=device, dtype=torch.long)
            a0 = bonds[:, 0].clamp(0, max(h_l.shape[0] - 1, 0))
            a1 = bonds[:, 1].clamp(0, max(h_l.shape[0] - 1, 0))
            tb = torsion_batch.to(device=device, dtype=torch.long).clamp(min=0, max=max(B - 1, 0)) if torch.is_tensor(torsion_batch) and int(torsion_batch.numel()) == int(bonds.shape[0]) else atom_batch_l[a0].clamp(min=0, max=max(B - 1, 0))
            if self.torsion_stateflow_v3 is None:
                axis = pos[a1] - pos[a0]
                axis_u = _unit(axis)
                axis_d = axis.norm(dim=-1, keepdim=True)
                bond_center = 0.5 * (pos[a0] + pos[a1])
                force_t = local_force_complex[tb] + 0.5 * (lig_atom_force[a0] + lig_atom_force[a1])
                if use_bb_vec:
                    force_t = force_t + self.backbone_vector_scale * 0.5 * (res_bb_pool[tb] + anchor_bb_pool[tb])
                torque_vec = torch.cross(bond_center - lig_center[tb], force_t, dim=-1)
                torque_axis = _dot(torque_vec, axis_u)
                t_feat = torch.cat([
                    h_l[a0], h_l[a1], h_pool[tb], g_ctx[tb],
                    _rbf(axis_d, n=self.rbf_n), axis_d / 10.0,
                    force_t.norm(dim=-1, keepdim=True), _dot(force_t, axis_u),
                    torque_axis,
                    (bond_center - lig_center[tb]).norm(dim=-1, keepdim=True) / 10.0,
                    _cos(force_t, bond_center - lig_center[tb]),
                    t.to(device=device, dtype=torch.float32).view(-1, 1)[tb],
                    torch.ones((bonds.shape[0], 8), device=device, dtype=torch.float32),
                ], dim=-1)
                old_theta_prior = torch.tanh(self.torsion_head(t_feat).view(-1)) * self.max_torsion_rad
            if self.torsion_stateflow_v3 is not None:
                # Preserve the trained V3 scalar-input width. The retired
                # direct-static-torsion slot is now a fixed neutral value.
                neutral_static_torsion = pos.new_zeros((int(bonds.shape[0]),))
                torsion_v3_out = self.torsion_stateflow_v3(
                    h_l=h_l,
                    v_lig=v_lig_bb,
                    pos_t=pos,
                    pos_seed=lig_atom_pos_seed,
                    atom_batch=atom_batch_l,
                    rotatable_bonds=bonds,
                    torsion_dihedral_quads=torsion_dihedral_quads,
                    torsion_group_tid=torsion_group_tid,
                    torsion_group_index=torsion_group_index,
                    torsion_batch=tb,
                    h_pool=h_pool,
                    g_ctx=g_ctx,
                    lig_atom_force=lig_atom_force,
                    static_torsion_prior=neutral_static_torsion,
                    time_t=t,
                )
                theta_dot = torsion_v3_out.theta_dot
            else:
                theta_dot = old_theta_prior
        else:
            theta_dot = pos.new_zeros((0,))

        # Local chi scalar head aligned with aux local_chi_index.
        if selection is not None and selection.local_chi_index.numel() > 0 and chi_res_index is not None and h_r.numel() > 0:
            local_chi = selection.local_chi_index.to(device=device, dtype=torch.long)
            chi_res = chi_res_index.to(device=device, dtype=torch.long).view(-1)[local_chi].clamp(0, max(h_r.shape[0] - 1, 0))
            if chi_batch is not None and int(chi_batch.numel()) > int(local_chi.max().item()):
                cb = chi_batch.to(device=device, dtype=torch.long).view(-1)[local_chi].clamp(min=0, max=max(B - 1, 0))
            elif res_batch is not None and int(res_batch.numel()) == int(h_r.shape[0]):
                cb = res_batch.to(device=device, dtype=torch.long)[chi_res].clamp(min=0, max=max(B - 1, 0))
            else:
                cb = torch.zeros((local_chi.numel(),), device=device, dtype=torch.long)
            if chi_axis_bond_index is not None and chi_axis_bond_index.numel() > 0 and int(chi_axis_bond_index.shape[0]) > int(local_chi.max().item()):
                ax_idx = chi_axis_bond_index.to(device=device, dtype=torch.long)[local_chi]
                ax0 = ax_idx[:, 0].clamp(0, max(pos.shape[0] - 1, 0))
                ax1 = ax_idx[:, 1].clamp(0, max(pos.shape[0] - 1, 0))
                chi_axis = pos[ax1] - pos[ax0]
            else:
                chi_axis = lig_center[cb] - (prot_res_pos.to(device=device, dtype=torch.float32)[chi_res] if prot_res_pos is not None else lig_center[cb])
            chi_axis_u = _unit(chi_axis)
            chi_axis_d = chi_axis.norm(dim=-1, keepdim=True)
            res_force = local_res_force[chi_res] if Rn > 0 and local_res_force.numel() > 0 else pos.new_zeros((chi_res.numel(), 3))
            cfeat = torch.cat([
                h_r[chi_res],
                g_ctx[cb],
                _rbf(chi_axis_d, n=self.rbf_n),
                chi_axis_d / 10.0,
                res_force.norm(dim=-1, keepdim=True),
                _dot(res_force, chi_axis_u),
                _cos(res_force, chi_axis),
                t.to(device=device, dtype=torch.float32).view(-1, 1)[cb],
                torch.ones((chi_res.numel(), 8), device=device, dtype=torch.float32),
            ], dim=-1)
            chi_raw = self.local_chi_head(cfeat)
            chi_response_coeff = torch.tanh(chi_raw[:, 1])
            chi_response_gate = torch.ones_like(chi_response_coeff)
            chi_dot = torch.tanh(chi_raw[:, 0] + chi_raw[:, 1]) * self.max_torsion_rad
            chi_step_dots = (chi_dot,)
        else:
            chi_dot = pos.new_zeros((0,))
            chi_response_gate = pos.new_zeros((0,))
            chi_response_coeff = pos.new_zeros((0,))
            chi_step_dots = tuple()

        inter_inst_index = torch.zeros((0,), device=device, dtype=torch.long)
        inter_inst_dist_pred = pos.new_zeros((0,))
        inter_inst_angle_pred = pos.new_zeros((0,))
        inter_inst_angle2_pred = pos.new_zeros((0,))
        inter_inst_offset_pred = pos.new_zeros((0,))

        aux: Dict[str, Any] = {
            "decoder_impl": "strict_se3_e3nn_tp_lite_v2" if self.use_e3nn_tp else "strict_se3_invariant_basis_v1",
            "decoder_vector_basis_type": "e3nn_tensor_product_plus_invariant_coeff_basis" if self.use_e3nn_tp else "invariant_coeff_times_equivariant_basis",
            "tensor_product_enabled": bool(self.use_e3nn_tp),
            "tensor_product_backend": "e3nn.o3.FullyConnectedTensorProduct" if self.use_e3nn_tp else "none",
            "e3nn_tp_scalar_channels": int(self.e3nn_tp_scalar_channels),
            "e3nn_tp_vector_channels": int(self.e3nn_tp_vector_channels),
            "e3nn_tp_lmax": int(self.e3nn_tp_lmax),
            "e3nn_available": bool(_E3NN_AVAILABLE),
            "use_backbone_vectors": bool(use_bb_vec),
            "backbone_vector_scale": float(self.backbone_vector_scale),
            "backbone_v_lig_norm": lig_bb_vec.detach().norm(dim=-1) if torch.is_tensor(lig_bb_vec) and lig_bb_vec.numel() > 0 else pos.new_zeros((0,)),
            "backbone_v_res_norm": res_bb_vec.detach().norm(dim=-1) if torch.is_tensor(res_bb_vec) and res_bb_vec.numel() > 0 else pos.new_zeros((0,)),
            "backbone_v_anchor_norm": anchor_bb_vec.detach().norm(dim=-1) if torch.is_tensor(anchor_bb_vec) and anchor_bb_vec.numel() > 0 else pos.new_zeros((0,)),
            "backbone_res_vec_basis_norm": res_vec_basis.detach().norm(dim=-1).mean(dim=-1) if torch.is_tensor(res_vec_basis) and res_vec_basis.numel() > 0 else pos.new_zeros((0,)),
            "local_res_index": selection.local_res_index if selection is not None else torch.zeros((0,), device=device, dtype=torch.long),
            "local_res_source": selection.local_res_source if selection is not None and torch.is_tensor(getattr(selection, "local_res_source", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "local_lig_atom_index": selection.local_lig_atom_index if selection is not None else torch.zeros((0,), device=device, dtype=torch.long),
            "local_prot_atom_index": selection.local_prot_atom_index if selection is not None else torch.zeros((0,), device=device, dtype=torch.long),
            "local_flex_atom_index": selection.local_flex_atom_index if selection is not None else torch.zeros((0,), device=device, dtype=torch.long),
            "local_chi_index": selection.local_chi_index if selection is not None else torch.zeros((0,), device=device, dtype=torch.long),
            "local_res_pocket_score": selection.local_res_pocket_score if selection is not None else pos.new_zeros((0,)),
            "local_res_min_dist": selection.local_res_min_dist if selection is not None else pos.new_zeros((0,)),
            "local_res_contact_score": selection.local_res_contact_score if selection is not None else pos.new_zeros((0,)),
            "local_res_interaction_score": selection.local_res_interaction_score if selection is not None else pos.new_zeros((0,)),
            "local_res_core_flag": selection.local_res_core_flag if selection is not None else pos.new_zeros((0,)),
            "local_res_physchem_feat": selection.local_res_physchem_feat if selection is not None else pos.new_zeros((0, 8)),
            "local_res_force_vec": selection.local_res_force_vec if selection is not None else pos.new_zeros((0, 3)),
            "chi_response_gate": chi_response_gate.detach(),
            "chi_response_coeff": chi_response_coeff.detach(),
            "pair_response_gate": torch.ones((pair_lig.numel(),), device=device, dtype=torch.float32),
            "flex_atom_response_gate": torch.ones((selection.local_flex_atom_index.numel(),), device=device, dtype=torch.float32) if selection is not None else pos.new_zeros((0,)),
            "res_response_gate": res_gate_raw.detach() if torch.is_tensor(res_gate_raw) else pos.new_zeros((0,)),
            "res_response_coeff": res_response_coeff.detach(),
            # Strict decoder no longer predicts residue participation gates.
            # Empty tensors disable the old gate-specific auxiliary losses.
            "res_activation_gate": pos.new_zeros((0,)),
            "res_responsibility": pos.new_zeros((0,)),
            "res_chi_response_coeff": res_chi_response_coeff.detach(),
            "res_chi_gate_mean": res_chi_gate_all.detach().mean() if torch.is_tensor(res_chi_gate_all) and res_chi_gate_all.numel() > 0 else torch.tensor(float("nan"), device=device),
            "protein_dof_gating_enabled": False,
            "legacy_gate_fields_neutral": True,
            "torsion_stateflow_v3_enabled": bool(self.torsion_stateflow_v3 is not None),
            "n_local_res": int(selection.local_res_index.numel()) if selection is not None else 0,
            "n_local_atoms": int(selection.local_prot_atom_index.numel()) if selection is not None else 0,
            "n_active_chi": int(selection.local_chi_index.numel()) if selection is not None else 0,
            "n_inter_pairs": int(pair_lig.numel()),
            "n_inter_instances": 0,
            "direct_inter_inst_prediction": 0,
            "candidate_pair_geometry_mode": 1,
            "n_candidate_pairs": int(pair_lig.numel()),
            "inter_pair_source": pair_source.detach(),
            "inter_pair_lig_raw": selection.local_candidate_pair_lig_raw.detach() if selection is not None and torch.is_tensor(getattr(selection, "local_candidate_pair_lig_raw", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "inter_pair_res_raw": selection.local_candidate_pair_res_raw.detach() if selection is not None and torch.is_tensor(getattr(selection, "local_candidate_pair_res_raw", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "inter_pair_source_raw": selection.local_candidate_pair_source_raw.detach() if selection is not None and torch.is_tensor(getattr(selection, "local_candidate_pair_source_raw", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "inter_pair_lig_before_cap": selection.local_candidate_pair_lig_before_cap.detach() if selection is not None and torch.is_tensor(getattr(selection, "local_candidate_pair_lig_before_cap", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "inter_pair_res_before_cap": selection.local_candidate_pair_res_before_cap.detach() if selection is not None and torch.is_tensor(getattr(selection, "local_candidate_pair_res_before_cap", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "inter_pair_source_before_cap": selection.local_candidate_pair_source_before_cap.detach() if selection is not None and torch.is_tensor(getattr(selection, "local_candidate_pair_source_before_cap", None)) else torch.zeros((0,), device=device, dtype=torch.long),
            "n_candidate_res_center": int(getattr(selection, "n_candidate_res_center", 0)) if selection is not None else 0,
            "n_candidate_atom_nearest": int(getattr(selection, "n_candidate_atom_nearest", 0)) if selection is not None else 0,
            "n_candidate_before_cap": int(getattr(selection, "n_candidate_before_cap", 0)) if selection is not None else 0,
            "n_candidate_after_cap": int(getattr(selection, "n_candidate_after_cap", 0)) if selection is not None else 0,
            "inter_candidate_atom_branch_active": int(bool(getattr(selection, "inter_candidate_atom_branch_active", False))) if selection is not None else 0,
            "inter_candidate_balanced_cap_active": int(bool(getattr(selection, "inter_candidate_balanced_cap_active", False))) if selection is not None else 0,
            "broad_crop_enabled": int(bool(getattr(selection, "broad_crop_enabled", False))) if selection is not None else 0,
            "n_broad_res_raw": int(getattr(selection, "n_broad_res_raw", 0)) if selection is not None else 0,
            "n_broad_res_final": int(getattr(selection, "n_broad_res_final", 0)) if selection is not None else 0,
            "broad_res_cap_hit": int(bool(getattr(selection, "broad_res_cap_hit", False))) if selection is not None else 0,
            "broad_res_min_dist_mean": float(getattr(selection, "broad_res_min_dist_mean", 0.0)) if selection is not None else 0.0,
            "broad_res_min_dist_p90": float(getattr(selection, "broad_res_min_dist_p90", 0.0)) if selection is not None else 0.0,
            "broad_fallback_used": int(bool(getattr(selection, "broad_fallback_used", False))) if selection is not None else 0,
            "broad_fallback_reason_code": int(getattr(selection, "broad_fallback_reason_code", 0)) if selection is not None else 0,
            "broad_min_res_threshold": int(getattr(selection, "broad_min_res_threshold", 0)) if selection is not None else 0,
            "n_broad_atoms_raw": int(getattr(selection, "n_broad_atoms_raw", 0)) if selection is not None else 0,
            "n_broad_atoms_final": int(getattr(selection, "n_broad_atoms_final", 0)) if selection is not None else 0,
            "broad_atom_cap_hit": int(bool(getattr(selection, "broad_atom_cap_hit", False))) if selection is not None else 0,
            "n_broad_candidate_pair_raw": int(getattr(selection, "n_broad_candidate_pair_raw", 0)) if selection is not None else 0,
            "n_broad_candidate_pair_final": int(getattr(selection, "n_broad_candidate_pair_final", 0)) if selection is not None else 0,
            "broad_candidate_pair_cap_hit": int(bool(getattr(selection, "broad_candidate_pair_cap_hit", False))) if selection is not None else 0,
            "n_hardneg_pairs_forward": 0,
            "n_hardneg_pairs_source": "trainer_loss_side",
            "lp_atom_edges": int(lp_stats.get("lp_atom_edges", 0)),
            "lp_atom_context_active": int(lp_stats.get("lp_atom_context_active", 0)),
            "e3nn_tp_edges": int(lp_stats.get("e3nn_tp_edges", 0)),
            "e3nn_tp_weight_numel": int(lp_stats.get("e3nn_tp_weight_numel", 0)),
            "p_res_center_fallback_count": int(res_fb.sum().item()),
            "p_anchor_center_fallback_count": int(anchor_fb.sum().item()),
            "flex_select_source": getattr(selection, "flex_select_source", "none") if selection is not None else "none",
            "mask_present": bool(getattr(selection, "mask_present", False)) if selection is not None else False,
            "mask_present_but_empty": bool(getattr(selection, "mask_present_but_empty", False)) if selection is not None else False,
            "topology_fallback_used": bool(getattr(selection, "topology_fallback_used", False)) if selection is not None else False,
            "guard_res_clipped": bool(getattr(selection, "guard_res_clipped", False)) if selection is not None else False,
            "guard_flex_atom_clipped": bool(getattr(selection, "guard_flex_atom_clipped", False)) if selection is not None else False,
            "guard_total_atom_clipped": bool(getattr(selection, "guard_total_atom_clipped", False)) if selection is not None else False,
            "n_active_chi_res": int(getattr(selection, "n_active_chi_res", 0)) if selection is not None else 0,
            "n_context_res_before_guard": int(getattr(selection, "n_context_res_before_guard", 0)) if selection is not None else 0,
            "n_local_flex_atoms_before_guard": int(getattr(selection, "n_local_flex_atoms_before_guard", 0)) if selection is not None else 0,
            "n_local_res_active": int(getattr(selection, "n_local_res_active", 0)) if selection is not None else 0,
            "n_local_res_center": int(getattr(selection, "n_local_res_center", 0)) if selection is not None else 0,
            "n_local_res_rescue": int(getattr(selection, "n_local_res_rescue", 0)) if selection is not None else 0,
            "n_local_rescue_raw": int(getattr(selection, "n_local_rescue_raw", 0)) if selection is not None else 0,
            "local_res_source_cap_active": int(bool(getattr(selection, "local_res_source_cap_active", False))) if selection is not None else 0,
            "local_res_rescue_cap_hit": int(bool(getattr(selection, "local_res_rescue_cap_hit", False))) if selection is not None else 0,
            "local_res_center_cap_hit": int(bool(getattr(selection, "local_res_center_cap_hit", False))) if selection is not None else 0,
            "atom_rescue_res_min_dist_mean": float(getattr(selection, "atom_rescue_res_min_dist_mean", 0.0)) if selection is not None else 0.0,
            "atom_rescue_res_min_dist_p90": float(getattr(selection, "atom_rescue_res_min_dist_p90", 0.0)) if selection is not None else 0.0,
            "strict_se3_v_trans_norm": v_trans.detach().norm(dim=-1),
            "strict_se3_omega_norm": omega.detach().norm(dim=-1),
            "strict_se3_res_tr_norm": res_tr_update.detach().norm(dim=-1),
            "strict_se3_res_rot_norm": res_rot_update.detach().norm(dim=-1),
            "strict_se3_ligand_max_tr_step": float(self.ligand_max_tr_step),
            "strict_se3_ligand_max_rot_rad": float(self.ligand_max_rot_rad),
            "strict_se3_protein_max_tr_step": float(self.max_tr_step),
            "strict_se3_protein_max_rot_rad": float(self.max_rot_rad),
            "strict_se3_atom_context_contact": atom_res_contact.detach(),
            "chi_step_dots": chi_step_dots,
            "static_conditioning_enabled": bool(static_conditioning is not None),
            "static_decoder_global_pair_match_frac": float(
                pair_global_match.to(torch.float32).mean().item()
            ) if pair_global_match.numel() else 0.0,
            "static_decoder_sparse_pair_match_frac": float(
                pair_sparse_match.to(torch.float32).mean().item()
            ) if pair_sparse_match.numel() else 0.0,
        }
        if torsion_v3_out is not None:
            # Keep differentiable endpoint tensors for the V3 auxiliary losses.
            # Diagnostics detach them when serializing, not here.
            aux.update({
                "torsion_phi_current": torsion_v3_out.phi_current,
                "torsion_phi_seed": torsion_v3_out.phi_seed,
                "torsion_endpoint_phase": torsion_v3_out.endpoint_phase,
                "torsion_endpoint_velocity": torsion_v3_out.endpoint_velocity,
                "torsion_direct_residual": torsion_v3_out.direct_residual,
                "torsion_quad_valid": torsion_v3_out.quad_valid,
                "torsion_fragment_moving_count": torsion_v3_out.fragment_moving_count,
                "torsion_fragment_fixed_count": torsion_v3_out.fragment_fixed_count,
                "torsion_state_sensitivity_proxy": torsion_v3_out.state_sensitivity_proxy,
                "torsion_v3_pair_edge_count": int(torsion_v3_out.pair_edge_count),
            })
        aux.update(global_local_stats)
        tensors = {
            "v_trans": v_trans.to(dtype),
            "omega": omega.to(dtype),
            "theta_dot": theta_dot.to(dtype),
            "chi_dot": chi_dot.to(dtype),
            "inter_pair_logits": inter_pair_logits.to(dtype),
            "inter_pair_dist_pred": inter_pair_dist_pred.to(dtype),
            "inter_pair_lig_index": pair_lig.long(),
            "inter_pair_res_index": pair_res.long(),
            "inter_pair_geom_dist_pred": inter_pair_geom_dist_pred.to(dtype),
            "inter_pair_geom_angle_pred": inter_pair_geom_angle_pred.to(dtype),
            "inter_pair_geom_angle2_pred": inter_pair_geom_angle2_pred.to(dtype),
            "inter_pair_geom_offset_pred": inter_pair_geom_offset_pred.to(dtype),
            "inter_inst_index": inter_inst_index.long(),
            "inter_inst_dist_pred": inter_inst_dist_pred.to(dtype),
            "inter_inst_angle_pred": inter_inst_angle_pred.to(dtype),
            "inter_inst_angle2_pred": inter_inst_angle2_pred.to(dtype),
            "inter_inst_offset_pred": inter_inst_offset_pred.to(dtype),
            "res_tr_update": res_tr_update.to(dtype),
            "res_rot_update": res_rot_update.to(dtype),
            "res_frame_gate": res_gate_raw.to(dtype) if torch.is_tensor(res_gate_raw) else pos.new_zeros((0,), dtype=dtype),
            "res_chi_update_all": res_chi_update_all.to(dtype),
            "res_chi_gate_all": res_chi_gate_all.to(dtype),
        }
        return StrictSE3DecoderResult(tensors=tensors, aux=aux)
