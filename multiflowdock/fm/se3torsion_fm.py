from __future__ import annotations

import math
from dataclasses import dataclass
import torch

from multiflowdock.geometry.so3_torch import axis_angle_to_matrix, random_axis_angle
from multiflowdock.geometry.torsion_torch import apply_torsions_inplace, wrap_angle_rad
from multiflowdock.geometry.protein_chi_torch import build_chi_from_sidecar, rebuild_flex_atom_pos_from_chi


@dataclass
class SE3TorsionFMConfig:
    # ---------------------------------------------------------------------
    # Time sampling
    # ---------------------------------------------------------------------
    t_eps: float = 1e-3

    # Mixed curriculum: Search (coarse pocket finding) vs Refine (pose refinement).
    # Set p_refine <= 0 to recover legacy behavior (single-stage sampling).
    p_refine: float = 0.8
    t_search_lo: float = 0.02
    t_search_hi: float = 0.65
    t_refine_lo: float = 0.15
    t_refine_hi: float = 0.85

    # ---------------------------------------------------------------------
    # Translation init distribution (Search stage)
    # ---------------------------------------------------------------------
    p_trans_anchor: float = 0.8
    trans_anchor_std: float = 2.0  # Å (jitter around chosen anchor)
    trans_global_margin: float = 5.0  # Å, expand bbox when sampling global point

    # Translation init distribution (Refine stage)
    # - With probability refine_trans_local_p: sample around GT ligand centroid
    # - Else: sample a "near-GT" anchor (top-k closest to GT centroid) + jitter
    refine_trans_local_p: float = 0.6
    refine_trans_local_std: float = 3.5  # Å (Gaussian around GT centroid)
    refine_anchor_topk: int = 16
    refine_trans_anchor_jitter: float = 1.0  # Å

    # Scale for translation velocity target (normalize Å to ~unit scale)
    trans_scale: float = 10.0  # Å

    # ---------------------------------------------------------------------
    # Rotation init distribution
    # ---------------------------------------------------------------------
    rot_mode: str = "gaussian"  # 'uniform' or 'gaussian' (mixed curriculum will use gaussian-like sampling)
    rot_sigma: float = 1.0  # rad, legacy/single-stage sigma (gaussian)

    # Stage-specific sigmas (used when p_refine > 0)
    rot_sigma_search: float = 0.35  # rad (~20°)
    rot_sigma_refine: float = 1.0   # rad (~57°)
    rot_deg_clip: float = 90.0      # deg, <=0 disables (applied to aa = s*w0)

    # ---------------------------------------------------------------------
    # Torsion init distribution
    # ---------------------------------------------------------------------
    # Legacy/single-stage torsion sampling
    p_torsion_local: float = 0.8
    torsion_local_deg: float = 60.0

    # Stage-specific torsion sampling (used when p_refine > 0)
    p_torsion_local_search: float = 0.995
    torsion_local_deg_search: float = 15.0
    p_torsion_local_refine: float = 0.98
    torsion_local_deg_refine: float = 60.0
    torsion_deg_clip: float = 75.0  # deg, <=0 disables (applied to angles = s*dtheta0)

    # Hard near-pocket refine curriculum (training-only).
    # This does not create global-search states.  It keeps the ligand near the
    # GT/local pocket but makes orientation, torsion, and contact recovery harder.
    hard_refine_enable: bool = False
    hard_refine_prob: float = 0.0
    hard_refine_t_lo: float = 0.12
    hard_refine_t_hi: float = 0.78
    hard_refine_trans_min: float = 2.0
    hard_refine_trans_max: float = 5.5
    hard_refine_anchor_jitter: float = 2.0
    hard_refine_rot_sigma: float = 1.35
    hard_refine_flip_prob: float = 0.35
    hard_refine_rot_min_deg: float = 90.0
    hard_refine_rot_max_deg: float = 180.0
    hard_refine_p_torsion_local: float = 0.70
    hard_refine_torsion_local_deg: float = 120.0

    # Optional: recenter after applying torsions to reduce coupling with rigid-body transforms
    recenter_after_torsion: bool = True

    # ---------------------------------------------------------------------
    # Protein side-chain chi corruption (training-only, optional)
    # ---------------------------------------------------------------------
    use_protein_flex: bool = False
    chi_sigma_deg: float = 25.0
    chi_deg_clip: float = 60.0
    flex_enable_nl_start: float = 0.55
    flex_enable_nl_end: float = 0.20
    flex_core_noise_scale: float = 1.0
    flex_outer_noise_scale: float = 0.5

    # ---------------------------------------------------------------------
    # Loss weights (kept here for historical compatibility; used by trainer)
    # ---------------------------------------------------------------------
    w_trans: float = 1.0
    w_rot: float = 1.0
    w_torsion: float = 0.25

    # Ligand torsion target repair controls. Defaults are safe and keep old callers compatible.
    torsion_target_repair_enable: bool = True
    rdkit_torsion_fullpose_safe_fallback: bool = True
    rdkit_torsion_fullpose_per_torsion_fallback: bool = True
    rdkit_torsion_allow_synthetic_fallback: bool = True
    torsion_delta_override_zero_eps: float = 1e-8
    torsion_delta_override_min_nonzero_frac: float = 1e-6


@dataclass
class SE3TorsionFMBatch:
    # Corrupted coordinates at time t
    lig_pos_t: torch.Tensor  # [A,3]
    t: torch.Tensor  # [B]
    refine_mask: torch.Tensor | None = None
    hard_refine_mask: torch.Tensor | None = None

    # Targets (time-derivatives)
    v_trans: torch.Tensor | None = None  # [B,3]
    w_rot: torch.Tensor | None = None  # [B,3] axis-angle velocity (rad / unit time)
    theta_dot: torch.Tensor | None = None  # [T] torsion angular velocity (rad / unit time)
    theta_dot_valid_mask: torch.Tensor | None = None  # [T] bool; valid ligand torsion targets
    theta_dot_source: torch.Tensor | None = None  # [T] int8: 0 invalid, 1 synthetic, 2 rdkit, 3 bias
    torsion_target_rdkit_n: int = 0
    torsion_target_synthetic_n: int = 0
    torsion_target_invalid_n: int = 0

    # Optional protein-flex outputs
    chi_t: torch.Tensor | None = None  # [C]
    chi_dot_target: torch.Tensor | None = None  # [C]
    flex_atom_pos_t: torch.Tensor | None = None  # [F,3]
    chi_enable_mask: torch.Tensor | None = None  # [C] bool

    # Optional full-protein FM path.  These fields are populated by the trainer
    # from apo->holo sidecars so the model can see a receptor current state,
    # not only a static apo receptor with endpoint auxiliary labels.
    prot_res_pos_t: torch.Tensor | None = None  # [R,3]
    res_tr_dot_target: torch.Tensor | None = None  # [R,3]
    res_rot_dot_target: torch.Tensor | None = None  # [R,3]
    res_frame_valid_mask: torch.Tensor | None = None  # [R] bool


class SE3TorsionFlowMatching:
    """Flow-matching path on (translation, rotation, torsion), applied to atom coordinates.

    We define an initial perturbation (translation, rotation, torsion deltas) and a path
        x(t) = T((1-t) * dt) ∘ R(exp((1-t) * w)) ∘ torsion((1-t) * dtheta) (x*),
    where x* is the projected ground-truth pose in the protein frame.

    Training target is the constant velocity in parameter space:
        d/dt dt_t     = -dt
        d/dt w_t      = -w
        d/dt theta_t  = -dtheta

    This file adds an optional, training-only curriculum to emphasize refinement:
      - Search mode (coarse): large translation noise, small rot/tors noise
      - Refine mode: small translation noise (near GT pocket), medium rot/tors noise
      - Protein chi corruption is gated to lower-noise / refine parts of the path.
    """

    def __init__(self, cfg: SE3TorsionFMConfig):
        self.cfg = cfg

    def sample_t(self, B: int, device: torch.device) -> torch.Tensor:
        # Legacy: uniform t in (eps, 1-eps)
        t = torch.rand((B,), device=device)
        if self.cfg.t_eps > 0:
            t = t * (1.0 - 2.0 * self.cfg.t_eps) + self.cfg.t_eps
        return t

    def _sample_t_mixed(self, refine_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Sample t for each complex based on mode."""
        B = int(refine_mask.shape[0])
        t = torch.empty((B,), device=device, dtype=torch.float32)

        # uniform in [lo,hi]
        lo_s, hi_s = float(self.cfg.t_search_lo), float(self.cfg.t_search_hi)
        lo_r, hi_r = float(self.cfg.t_refine_lo), float(self.cfg.t_refine_hi)

        # guard
        lo_s, hi_s = max(0.0, min(lo_s, hi_s)), min(1.0, max(lo_s, hi_s))
        lo_r, hi_r = max(0.0, min(lo_r, hi_r)), min(1.0, max(lo_r, hi_r))

        u = torch.rand((B,), device=device, dtype=torch.float32)
        # search
        t_s = lo_s + u * (hi_s - lo_s)
        # refine
        u2 = torch.rand((B,), device=device, dtype=torch.float32)
        t_r = lo_r + u2 * (hi_r - lo_r)

        t = torch.where(refine_mask, t_r, t_s)

        # eps clamp
        if float(self.cfg.t_eps) > 0:
            eps = float(self.cfg.t_eps)
            t = t.clamp(eps, 1.0 - eps)
        return t

    @staticmethod
    def _scatter_mean(x: torch.Tensor, batch: torch.Tensor, B: int) -> torch.Tensor:
        out = torch.zeros((B, x.shape[-1]), device=x.device, dtype=x.dtype)
        cnt = torch.zeros((B, 1), device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, x)
        cnt.index_add_(0, batch, torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype))
        return out / torch.clamp(cnt, min=1.0)

    def _compute_prot_bbox(
        self,
        B: int,
        prot_pos_for_bbox: torch.Tensor,
        prot_batch_for_bbox: torch.Tensor,
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        fallback_center: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = prot_pos_for_bbox.device
        dtype = prot_pos_for_bbox.dtype
        bb_min = torch.full((B, 3), float("inf"), device=device, dtype=dtype)
        bb_max = torch.full((B, 3), float("-inf"), device=device, dtype=dtype)
        for b in range(B):
            mask = prot_batch_for_bbox == b
            if bool(mask.any()):
                pts = prot_pos_for_bbox[mask]
                bb_min[b] = pts.min(dim=0).values
                bb_max[b] = pts.max(dim=0).values
            else:
                am = anchor_batch == b
                if bool(am.any()):
                    pts = anchor_pos[am]
                    bb_min[b] = pts.min(dim=0).values
                    bb_max[b] = pts.max(dim=0).values
                else:
                    bb_min[b] = fallback_center[b] - 10.0
                    bb_max[b] = fallback_center[b] + 10.0
        margin = float(self.cfg.trans_global_margin)
        return bb_min - margin, bb_max + margin

    def _sample_translation_delta_mixed(
        self,
        lig_pos_gt: torch.Tensor,
        atom_batch: torch.Tensor,
        B: int,
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        prot_pos_for_bbox: torch.Tensor,
        prot_batch_for_bbox: torch.Tensor,
        refine_mask: torch.Tensor,
        hard_refine_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample dt0 per complex. Search uses (anchor/global). Refine uses (GT-local / near-GT anchor)."""
        device = lig_pos_gt.device
        dtype = lig_pos_gt.dtype

        c_gt = self._scatter_mean(lig_pos_gt, atom_batch, B)  # [B,3]
        dt0 = torch.zeros((B, 3), device=device, dtype=dtype)

        # bbox for global translation (Search only)
        bb_min, bb_max = self._compute_prot_bbox(
            B=B,
            prot_pos_for_bbox=prot_pos_for_bbox,
            prot_batch_for_bbox=prot_batch_for_bbox,
            anchor_pos=anchor_pos,
            anchor_batch=anchor_batch,
            fallback_center=c_gt,
        )

        # search: anchor vs global
        u = torch.rand((B,), device=device)
        use_anchor_search = u < float(self.cfg.p_trans_anchor)

        # refine: local vs near-gt anchor
        u2 = torch.rand((B,), device=device)
        use_local_refine = u2 < float(self.cfg.refine_trans_local_p)

        topk = max(1, int(self.cfg.refine_anchor_topk))
        jitter = float(self.cfg.refine_trans_anchor_jitter)
        local_std = float(self.cfg.refine_trans_local_std)
        if hard_refine_mask is None or (not torch.is_tensor(hard_refine_mask)):
            hard_refine_mask = torch.zeros((B,), device=device, dtype=torch.bool)
        else:
            hard_refine_mask = hard_refine_mask.to(device=device, dtype=torch.bool).view(B)
        hard_min = max(0.0, float(getattr(self.cfg, 'hard_refine_trans_min', 2.0)))
        hard_max = max(hard_min + 1e-6, float(getattr(self.cfg, 'hard_refine_trans_max', 5.5)))
        hard_jitter = float(getattr(self.cfg, 'hard_refine_anchor_jitter', 2.0))

        for b in range(B):
            if bool(refine_mask[b]):
                if bool(hard_refine_mask[b]):
                    # Hard near-pocket translation: stay local, but avoid tiny micro-noise.
                    # Sample a shell around the GT centroid so the current-pose pocket mask
                    # remains meaningful while contact/orientation repair is non-trivial.
                    direction = torch.randn((3,), device=device, dtype=dtype)
                    direction = direction / direction.norm().clamp_min(1e-8)
                    radius = hard_min + torch.rand((), device=device, dtype=dtype) * (hard_max - hard_min)
                    if bool(use_local_refine[b]):
                        dt0[b] = direction * radius
                    else:
                        am = (anchor_batch == b)
                        if bool(am.any()):
                            a_pos = anchor_pos[am]
                            d = ((a_pos - c_gt[b].unsqueeze(0)) ** 2).sum(dim=-1)
                            k = min(topk, int(d.shape[0]))
                            idx = torch.topk(d, k=k, largest=False).indices
                            pick = idx[torch.randint(0, k, (1,), device=device)].item()
                            p = a_pos[pick] + direction * radius + torch.randn((3,), device=device, dtype=dtype) * hard_jitter
                            dt0[b] = p - c_gt[b]
                        else:
                            dt0[b] = direction * radius
                elif bool(use_local_refine[b]):
                    # sample around GT centroid
                    dt0[b] = torch.randn((3,), device=device, dtype=dtype) * local_std
                else:
                    # choose a near-GT anchor (top-k closest to GT centroid) + jitter
                    am = (anchor_batch == b)
                    if bool(am.any()):
                        a_pos = anchor_pos[am]  # [K,3]
                        d = ((a_pos - c_gt[b].unsqueeze(0)) ** 2).sum(dim=-1)  # [K]
                        k = min(topk, int(d.shape[0]))
                        idx = torch.topk(d, k=k, largest=False).indices
                        pick = idx[torch.randint(0, k, (1,), device=device)].item()
                        p = a_pos[pick] + torch.randn((3,), device=device, dtype=dtype) * jitter
                        dt0[b] = p - c_gt[b]
                    else:
                        dt0[b] = torch.randn((3,), device=device, dtype=dtype) * local_std
            else:
                if bool(use_anchor_search[b]):
                    am = (anchor_batch == b)
                    if bool(am.any()):
                        a_pos = anchor_pos[am]
                        pick = torch.randint(0, int(a_pos.shape[0]), (1,), device=device).item()
                        p = a_pos[pick] + torch.randn((3,), device=device, dtype=dtype) * float(self.cfg.trans_anchor_std)
                        dt0[b] = p - c_gt[b]
                    else:
                        r = torch.rand((3,), device=device, dtype=dtype)
                        p = bb_min[b] + r * (bb_max[b] - bb_min[b])
                        dt0[b] = p - c_gt[b]
                else:
                    r = torch.rand((3,), device=device, dtype=dtype)
                    p = bb_min[b] + r * (bb_max[b] - bb_min[b])
                    dt0[b] = p - c_gt[b]

        return dt0

    def _sample_rotation_axis_angle_mixed(self, refine_mask: torch.Tensor, device: torch.device, dtype: torch.dtype, hard_refine_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Sample w0 per complex.

        In mixed curriculum we use Gaussian axis-angle sampling with per-mode sigmas.
        Hard-refine samples stay near-pocket in translation but get stronger rotation
        errors, including occasional axis flips, to train pocket-internal refinement.
        """
        B = int(refine_mask.shape[0])
        sigma_s = float(self.cfg.rot_sigma_search)
        sigma_r = float(self.cfg.rot_sigma_refine)
        sigma = torch.where(refine_mask, torch.full((B,), sigma_r, device=device), torch.full((B,), sigma_s, device=device))
        if hard_refine_mask is None or (not torch.is_tensor(hard_refine_mask)):
            hard_refine_mask = torch.zeros((B,), device=device, dtype=torch.bool)
        else:
            hard_refine_mask = hard_refine_mask.to(device=device, dtype=torch.bool).view(B)
        if bool(hard_refine_mask.any()):
            sigma_h = float(getattr(self.cfg, 'hard_refine_rot_sigma', sigma_r))
            sigma = torch.where(hard_refine_mask, torch.full((B,), sigma_h, device=device), sigma)
        w0 = torch.randn((B, 3), device=device, dtype=dtype) * sigma.unsqueeze(-1).to(dtype)

        # Hard orientation flip: useful for pocket-center-correct but ligand-facing-wrong failures.
        if bool(hard_refine_mask.any()):
            p_flip = max(0.0, min(1.0, float(getattr(self.cfg, 'hard_refine_flip_prob', 0.0))))
            flip_mask = hard_refine_mask & (torch.rand((B,), device=device) < p_flip)
            if bool(flip_mask.any()):
                axis = torch.randn((B, 3), device=device, dtype=dtype)
                axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                lo = float(getattr(self.cfg, 'hard_refine_rot_min_deg', 90.0)) * math.pi / 180.0
                hi = float(getattr(self.cfg, 'hard_refine_rot_max_deg', 180.0)) * math.pi / 180.0
                if hi < lo:
                    lo, hi = hi, lo
                ang = lo + torch.rand((B,), device=device, dtype=dtype) * max(hi - lo, 1e-6)
                w_flip = axis * ang.unsqueeze(-1)
                w0 = torch.where(flip_mask.unsqueeze(-1), w_flip, w0)
        return w0

    def _sample_rotation_axis_angle_legacy(self, B: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.cfg.rot_mode.lower() == "uniform":
            return random_axis_angle(B, device=device, dtype=dtype)
        if self.cfg.rot_mode.lower() == "gaussian":
            return torch.randn((B, 3), device=device, dtype=dtype) * float(self.cfg.rot_sigma)
        raise ValueError(f"Unknown rot_mode: {self.cfg.rot_mode}")

    def _sample_torsion_delta_stage(self, T: int, device: torch.device, dtype: torch.dtype, *, p_local: float, local_deg: float) -> torch.Tensor:
        if T == 0:
            return torch.zeros((0,), device=device, dtype=dtype)
        u = torch.rand((T,), device=device)
        local = u < float(p_local)
        local_rad = float(local_deg) * math.pi / 180.0
        dtheta = torch.empty((T,), device=device, dtype=dtype)
        n_loc = int(local.sum().item())
        if n_loc > 0:
            dtheta[local] = (torch.rand((n_loc,), device=device, dtype=dtype) * 2.0 - 1.0) * local_rad
        n_glob = int((~local).sum().item())
        if n_glob > 0:
            dtheta[~local] = (torch.rand((n_glob,), device=device, dtype=dtype) * 2.0 - 1.0) * math.pi
        return dtheta

    def _sample_torsion_delta_legacy(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._sample_torsion_delta_stage(T, device, dtype, p_local=self.cfg.p_torsion_local, local_deg=self.cfg.torsion_local_deg)

    @staticmethod
    def _clip_axis_angle(aa: torch.Tensor, deg_clip: float) -> torch.Tensor:
        if deg_clip <= 0:
            return aa
        aa_max = float(deg_clip) * math.pi / 180.0
        ang = aa.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = (aa_max / ang).clamp(max=1.0)
        return aa * scale

    @staticmethod
    def _clip_angles(theta: torch.Tensor, deg_clip: float) -> torch.Tensor:
        if deg_clip <= 0:
            return theta
        th_max = float(deg_clip) * math.pi / 180.0
        return theta.clamp(min=-th_max, max=th_max)

    def _chi_enable_prob(self, s: torch.Tensor) -> torch.Tensor:
        """Map noise level s=(1-t) to an enable probability in [0,1]."""
        start = float(self.cfg.flex_enable_nl_start)
        end = float(self.cfg.flex_enable_nl_end)
        if start <= end:
            return (s <= end).to(dtype=torch.float32)
        prob = (start - s) / max(start - end, 1e-6)
        return prob.clamp_(0.0, 1.0).to(dtype=torch.float32)

    def _sample_chi_delta(
        self,
        *,
        chi_gt: torch.Tensor,
        chi_valid: torch.Tensor | None,
        chi_active_mask: torch.Tensor | None,
        chi_core_mask: torch.Tensor | None,
        chi_outer_mask: torch.Tensor | None,
        chi_batch: torch.Tensor | None,
        s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        C = int(chi_gt.numel())
        device = chi_gt.device
        dtype = chi_gt.dtype
        if C == 0 or (not bool(getattr(self.cfg, 'use_protein_flex', False))):
            return torch.zeros((C,), device=device, dtype=dtype), torch.zeros((C,), device=device, dtype=torch.bool)

        valid = chi_valid.to(device=device).bool().view(C) if torch.is_tensor(chi_valid) and int(chi_valid.numel()) == C else torch.ones((C,), device=device, dtype=torch.bool)
        active = chi_active_mask.to(device=device).bool().view(C) if torch.is_tensor(chi_active_mask) and int(chi_active_mask.numel()) == C else torch.ones((C,), device=device, dtype=torch.bool)
        core = chi_core_mask.to(device=device).bool().view(C) if torch.is_tensor(chi_core_mask) and int(chi_core_mask.numel()) == C else torch.zeros((C,), device=device, dtype=torch.bool)
        outer = chi_outer_mask.to(device=device).bool().view(C) if torch.is_tensor(chi_outer_mask) and int(chi_outer_mask.numel()) == C else torch.zeros((C,), device=device, dtype=torch.bool)

        sigma = torch.full((C,), float(self.cfg.chi_sigma_deg) * math.pi / 180.0, device=device, dtype=dtype)
        sigma = sigma * torch.where(core, torch.full_like(sigma, float(self.cfg.flex_core_noise_scale)), torch.ones_like(sigma))
        sigma = sigma * torch.where(outer, torch.full_like(sigma, float(self.cfg.flex_outer_noise_scale)), torch.ones_like(sigma))

        dchi0 = torch.randn((C,), device=device, dtype=dtype) * sigma
        if float(self.cfg.chi_deg_clip) > 0.0:
            dchi0 = self._clip_angles(dchi0, float(self.cfg.chi_deg_clip))

        if torch.is_tensor(chi_batch) and int(chi_batch.numel()) == C and int(s.numel()) > 0:
            prob = self._chi_enable_prob(s)[chi_batch.to(device=device, dtype=torch.long)]
        else:
            prob = torch.ones((C,), device=device, dtype=torch.float32)
        enable = valid & active & (torch.rand((C,), device=device) < prob)
        dchi0 = torch.where(enable, dchi0, torch.zeros_like(dchi0))
        return dchi0, enable

    def make_batch(
        self,
        lig_pos_gt: torch.Tensor,
        atom_batch: torch.Tensor,
        B: int,
        # torsion packed
        rotatable_bonds: torch.Tensor,
        torsion_batch: torch.Tensor,
        torsion_group_tid: torch.Tensor,
        torsion_group_index: torch.Tensor,
        # protein / anchors
        anchor_pos: torch.Tensor,
        anchor_batch: torch.Tensor,
        prot_pos_for_bbox: torch.Tensor,
        prot_batch_for_bbox: torch.Tensor,
        # optional overrides / additive bias
        t_override: torch.Tensor | None = None,
        refine_mask_override: torch.Tensor | None = None,
        torsion_bias_delta: torch.Tensor | None = None,
        torsion_delta_override: torch.Tensor | None = None,
        torsion_delta_override_mask: torch.Tensor | None = None,
        torsion_target_source: torch.Tensor | None = None,
        torsion_fallback_to_synthetic: bool = True,
        # optional protein-flex inputs
        chi_init_deg: torch.Tensor | None = None,
        chi_valid: torch.Tensor | None = None,
        chi_active_mask: torch.Tensor | None = None,
        chi_core_mask: torch.Tensor | None = None,
        chi_outer_mask: torch.Tensor | None = None,
        chi_batch: torch.Tensor | None = None,
        flex_atom_pos_gt: torch.Tensor | None = None,
        chi_axis_bond_index: torch.Tensor | None = None,
        chi_atom_index: torch.Tensor | None = None,
        chi_atom_ptr: torch.Tensor | None = None,
        chi_gt_rad: torch.Tensor | None = None,
    ) -> SE3TorsionFMBatch:
        device = lig_pos_gt.device
        dtype = lig_pos_gt.dtype

        # Mode sampling (optionally overridden to preserve t/mode when adding RDKit torsion bias)
        if (refine_mask_override is not None) and torch.is_tensor(refine_mask_override):
            refine_mask = refine_mask_override.to(device=device, dtype=torch.bool).view(B)
        elif float(self.cfg.p_refine) > 0.0:
            u = torch.rand((B,), device=device)
            refine_mask = (u < float(self.cfg.p_refine))
        else:
            refine_mask = torch.zeros((B,), device=device, dtype=torch.bool)

        hard_refine_mask = torch.zeros((B,), device=device, dtype=torch.bool)
        if bool(getattr(self.cfg, 'hard_refine_enable', False)) and float(getattr(self.cfg, 'hard_refine_prob', 0.0)) > 0.0:
            p_hard = max(0.0, min(1.0, float(getattr(self.cfg, 'hard_refine_prob', 0.0))))
            hard_refine_mask = refine_mask & (torch.rand((B,), device=device) < p_hard)

        if (t_override is not None) and torch.is_tensor(t_override):
            t = t_override.to(device=device, dtype=torch.float32).view(B)
            if float(self.cfg.t_eps) > 0:
                eps = float(self.cfg.t_eps)
                t = t.clamp(eps, 1.0 - eps)
        elif float(self.cfg.p_refine) > 0.0:
            t = self._sample_t_mixed(refine_mask, device=device)
            if bool(hard_refine_mask.any()):
                lo = float(getattr(self.cfg, 'hard_refine_t_lo', self.cfg.t_refine_lo))
                hi = float(getattr(self.cfg, 'hard_refine_t_hi', self.cfg.t_refine_hi))
                lo, hi = max(0.0, min(lo, hi)), min(1.0, max(lo, hi))
                uh = torch.rand((B,), device=device, dtype=torch.float32)
                t_h = lo + uh * (hi - lo)
                if float(self.cfg.t_eps) > 0:
                    eps = float(self.cfg.t_eps)
                    t_h = t_h.clamp(eps, 1.0 - eps)
                t = torch.where(hard_refine_mask, t_h, t)
        else:
            t = self.sample_t(B, device)

        s = (1.0 - t)  # [B]

        # Sample full perturbations at t=0 (deltas).
        if float(self.cfg.p_refine) > 0.0:
            dt0 = self._sample_translation_delta_mixed(
                lig_pos_gt=lig_pos_gt,
                atom_batch=atom_batch,
                B=B,
                anchor_pos=anchor_pos,
                anchor_batch=anchor_batch,
                prot_pos_for_bbox=prot_pos_for_bbox,
                prot_batch_for_bbox=prot_batch_for_bbox,
                refine_mask=refine_mask,
                hard_refine_mask=hard_refine_mask,
            )
            w0 = self._sample_rotation_axis_angle_mixed(refine_mask, device=device, dtype=dtype, hard_refine_mask=hard_refine_mask)
            T = int(rotatable_bonds.shape[0]) if rotatable_bonds is not None else 0
            dtheta0 = self._sample_torsion_delta_legacy(T, device=device, dtype=dtype)
            if T > 0:
                d_s = self._sample_torsion_delta_stage(
                    T, device=device, dtype=dtype,
                    p_local=float(self.cfg.p_torsion_local_search),
                    local_deg=float(self.cfg.torsion_local_deg_search),
                )
                d_r = self._sample_torsion_delta_stage(
                    T, device=device, dtype=dtype,
                    p_local=float(self.cfg.p_torsion_local_refine),
                    local_deg=float(self.cfg.torsion_local_deg_refine),
                )
                if bool(hard_refine_mask.any()):
                    d_h = self._sample_torsion_delta_stage(
                        T, device=device, dtype=dtype,
                        p_local=float(getattr(self.cfg, 'hard_refine_p_torsion_local', self.cfg.p_torsion_local_refine)),
                        local_deg=float(getattr(self.cfg, 'hard_refine_torsion_local_deg', self.cfg.torsion_local_deg_refine)),
                    )
                    d_r = torch.where(hard_refine_mask[torsion_batch], d_h, d_r)
                dtheta0 = torch.where(refine_mask[torsion_batch], d_r, d_s)
        else:
            dt0 = self._sample_translation_delta_mixed(
                lig_pos_gt=lig_pos_gt,
                atom_batch=atom_batch,
                B=B,
                anchor_pos=anchor_pos,
                anchor_batch=anchor_batch,
                prot_pos_for_bbox=prot_pos_for_bbox,
                prot_batch_for_bbox=prot_batch_for_bbox,
                refine_mask=refine_mask,
                hard_refine_mask=hard_refine_mask,
            )
            w0 = self._sample_rotation_axis_angle_legacy(B, device=device, dtype=dtype)
            T = int(rotatable_bonds.shape[0]) if rotatable_bonds is not None else 0
            dtheta0 = self._sample_torsion_delta_legacy(T, device=device, dtype=dtype)

        # Optional hard override for RDKit-like fullpose repair training.
        # Safe-default behaviour: an invalid/all-zero RDKit override must never
        # erase the synthetic torsion corruption and turn the main FM target into
        # a zero-velocity teacher.  If a per-torsion valid mask is supplied, use
        # RDKit deltas only for valid torsions and fall back to synthetic deltas
        # everywhere else.  This keeps old callers compatible while making the
        # c_rdkit_torsion_fullpose_repair route robust.
        T_eff = int(dtheta0.numel())
        theta_dot_valid_mask = torch.ones((T_eff,), device=device, dtype=torch.bool) if T_eff > 0 else torch.zeros((0,), device=device, dtype=torch.bool)
        theta_dot_source = torch.ones((T_eff,), device=device, dtype=torch.long) if T_eff > 0 else torch.zeros((0,), device=device, dtype=torch.long)  # 1=synthetic
        if (torsion_delta_override is not None) and torch.is_tensor(torsion_delta_override) and T_eff > 0:
            override = torsion_delta_override.to(device=device, dtype=dtype).view(-1)
            if int(override.numel()) == T_eff:
                use_override = False
                fallback_ok = bool(torsion_fallback_to_synthetic)
                if (torsion_delta_override_mask is not None) and torch.is_tensor(torsion_delta_override_mask):
                    mask = torsion_delta_override_mask.to(device=device, dtype=torch.bool).view(-1)
                    if int(mask.numel()) == T_eff:
                        if bool(mask.any()):
                            if fallback_ok:
                                dtheta0 = torch.where(mask, override, dtheta0)
                                theta_dot_source = torch.where(mask, theta_dot_source.new_full((T_eff,), 2), theta_dot_source)  # 2=rdkit
                                # invalid RDKit positions keep synthetic targets and remain valid
                            else:
                                dtheta0 = torch.where(mask, override, torch.zeros_like(dtheta0))
                                theta_dot_valid_mask = mask.clone()
                                theta_dot_source = torch.where(mask, theta_dot_source.new_full((T_eff,), 2), theta_dot_source.new_zeros((T_eff,)))
                                # invalid RDKit positions are masked out of the main FM torsion loss
                            use_override = True
                        elif not fallback_ok:
                            # No valid RDKit torsions and fallback was explicitly disabled:
                            # never create a silent zero-target teacher. Mark all torsions invalid.
                            dtheta0 = torch.zeros_like(dtheta0)
                            theta_dot_valid_mask = torch.zeros((T_eff,), device=device, dtype=torch.bool)
                            theta_dot_source = torch.zeros((T_eff,), device=device, dtype=torch.long)
                            use_override = True
                else:
                    eps = float(getattr(self.cfg, 'torsion_delta_override_zero_eps', 1e-8))
                    min_nz = float(getattr(self.cfg, 'torsion_delta_override_min_nonzero_frac', 1e-6))
                    nz_frac = float((override.detach().abs() > eps).to(torch.float32).mean().item()) if T_eff > 0 else 0.0
                    # Even when safe fallback is disabled, an all-zero invalid override must not
                    # silently become supervised theta_dot=0.  Use it only if it has effective
                    # nonzero content; otherwise keep synthetic targets or mask invalid.
                    if nz_frac > min_nz:
                        dtheta0 = override
                        theta_dot_source = theta_dot_source.new_full((T_eff,), 2)
                        use_override = True
                    elif not fallback_ok:
                        dtheta0 = torch.zeros_like(dtheta0)
                        theta_dot_valid_mask = torch.zeros((T_eff,), device=device, dtype=torch.bool)
                        theta_dot_source = torch.zeros((T_eff,), device=device, dtype=torch.long)
                        use_override = True

        if (torsion_bias_delta is not None) and torch.is_tensor(torsion_bias_delta) and T_eff > 0:
            bias = torsion_bias_delta.to(device=device, dtype=dtype).view(-1)
            if int(bias.numel()) == T_eff:
                dtheta0 = dtheta0 + bias
                bias_mask = bias.detach().abs() > float(getattr(self.cfg, 'torsion_delta_override_zero_eps', 1e-8))
                theta_dot_source = torch.where(bias_mask, theta_dot_source.new_full((T_eff,), 3), theta_dot_source)  # 3=synthetic+rdkit-bias

        lig_t = lig_pos_gt.clone()

        if T > 0:
            s_tors = s[torsion_batch]
            angles = s_tors * dtheta0
            if float(self.cfg.torsion_deg_clip) > 0.0:
                angles_c = self._clip_angles(angles, float(self.cfg.torsion_deg_clip))
                dtheta0 = angles_c / s_tors.clamp_min(1e-6)
                angles = angles_c
            apply_torsions_inplace(lig_t, rotatable_bonds, torsion_group_tid, torsion_group_index, angles)

            if bool(getattr(self.cfg, 'recenter_after_torsion', False)):
                c_gt = self._scatter_mean(lig_pos_gt, atom_batch, B)
                c_t = self._scatter_mean(lig_t, atom_batch, B)
                lig_t = lig_t + (c_gt - c_t)[atom_batch]

        c_gt = self._scatter_mean(lig_pos_gt, atom_batch, B)
        aa = w0 * s.unsqueeze(-1)
        if float(self.cfg.rot_deg_clip) > 0.0:
            aa_c = self._clip_axis_angle(aa, float(self.cfg.rot_deg_clip))
            w0 = aa_c / s.unsqueeze(-1).clamp_min(1e-6)
            aa = aa_c
        R = axis_angle_to_matrix(aa)

        lig_centered = lig_t - c_gt[atom_batch]
        lig_rot = torch.einsum('bij,bj->bi', R[atom_batch], lig_centered)
        lig_t = lig_rot + c_gt[atom_batch]
        lig_t = lig_t + (dt0 * s.unsqueeze(-1))[atom_batch]

        v_trans = -dt0 / float(self.cfg.trans_scale)
        w_rot = -w0
        theta_dot = -dtheta0

        chi_t = None
        chi_dot_target = None
        flex_atom_pos_t = None
        chi_enable_mask = None

        if (chi_gt_rad is not None) and torch.is_tensor(chi_gt_rad):
            chi_gt = chi_gt_rad.to(device=device, dtype=dtype).view(-1)
        else:
            chi_gt = build_chi_from_sidecar(chi_init_deg, dtype=dtype, device=device)
        C = int(chi_gt.numel())
        if C > 0:
            dchi0, chi_enable_mask = self._sample_chi_delta(
                chi_gt=chi_gt,
                chi_valid=chi_valid,
                chi_active_mask=chi_active_mask,
                chi_core_mask=chi_core_mask,
                chi_outer_mask=chi_outer_mask,
                chi_batch=chi_batch,
                s=s,
            )
            if torch.is_tensor(chi_batch) and int(chi_batch.numel()) == C:
                s_chi = s[chi_batch.to(device=device, dtype=torch.long)]
            else:
                s_chi = torch.ones((C,), device=device, dtype=dtype)
            chi_t = wrap_angle_rad(chi_gt + s_chi.to(dtype) * dchi0)
            chi_dot_target = -dchi0
            if (flex_atom_pos_gt is not None) and torch.is_tensor(flex_atom_pos_gt) and                (chi_axis_bond_index is not None) and torch.is_tensor(chi_axis_bond_index) and                (chi_atom_index is not None) and torch.is_tensor(chi_atom_index) and                (chi_atom_ptr is not None) and torch.is_tensor(chi_atom_ptr):
                flex_atom_pos_t = rebuild_flex_atom_pos_from_chi(
                    flex_atom_pos_base=flex_atom_pos_gt.to(device=device, dtype=dtype),
                    chi_angles=chi_t,
                    chi_init_deg=chi_init_deg.to(device=device) if torch.is_tensor(chi_init_deg) else chi_init_deg,
                    chi_axis_bond_index=chi_axis_bond_index.to(device=device, dtype=torch.long),
                    chi_atom_index=chi_atom_index.to(device=device, dtype=torch.long),
                    chi_atom_ptr=chi_atom_ptr.to(device=device, dtype=torch.long),
                    chi_mask=chi_enable_mask,
                )
        else:
            chi_t = torch.zeros((0,), device=device, dtype=dtype)
            chi_dot_target = torch.zeros((0,), device=device, dtype=dtype)
            chi_enable_mask = torch.zeros((0,), device=device, dtype=torch.bool)

        return SE3TorsionFMBatch(
            lig_pos_t=lig_t,
            t=t,
            refine_mask=refine_mask,
            hard_refine_mask=hard_refine_mask,
            v_trans=v_trans,
            w_rot=w_rot,
            theta_dot=theta_dot,
            theta_dot_valid_mask=theta_dot_valid_mask,
            theta_dot_source=theta_dot_source,
            torsion_target_rdkit_n=int((theta_dot_source == 2).sum().item()) if torch.is_tensor(theta_dot_source) else 0,
            torsion_target_synthetic_n=int(((theta_dot_source == 1) | (theta_dot_source == 3)).sum().item()) if torch.is_tensor(theta_dot_source) else 0,
            torsion_target_invalid_n=int((~theta_dot_valid_mask).sum().item()) if torch.is_tensor(theta_dot_valid_mask) else 0,
            chi_t=chi_t,
            chi_dot_target=chi_dot_target,
            flex_atom_pos_t=flex_atom_pos_t,
            chi_enable_mask=chi_enable_mask,
        )


SE3TorsionFlowMatcher = SE3TorsionFlowMatching
