from __future__ import annotations

"""SE(3)+torsion field for CoFlowDock.

The current branch keeps the trained equivariant backbone interface and uses an
interface-preserving strict SE(3) decoder for the active public output degrees of
freedom.
"""

from dataclasses import dataclass
import math
from typing import Optional, Any, Dict

import torch
import torch.nn as nn

from .egnn_field import HeteroConditionedField
from .flex_select import build_local_flex_selection
from .strict_se3_decoder import InterfacePreservingStrictSE3Decoder
from .static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from .static_trunk_fusion import StaticTrunkFusion




@dataclass
class SE3TorsionFieldConfig:
    atom_feat_dim: int
    anchor_feat_dim: int
    res_feat_dim: int

    hidden: int = 256
    time_dim: int = 32
    n_message_steps: int = 2

    k_nearest_anchors: int = 32
    k_la_min: int = 16
    k_la_max: int = 128
    k_lr_min: int = 8
    k_lr_max: int = 96
    anchor_anchor_k: int = 16

    belief_tau_min: float = 0.7
    belief_tau_max: float = 3.0
    belief_use_ligand: bool = True
    belief_use_ligand_attention: bool = True
    belief_use_ligand_geom: bool = True
    belief_ligand_beta_min: float = 0.1
    belief_ligand_beta_max: float = 1.0
    belief_ligand_attn_tau_min: float = 2.0
    belief_ligand_attn_tau_max: float = 6.0
    belief_ligand_geom_tau: float = 2.0
    belief_ligand_contact_r: float = 4.5
    belief_ligand_contact_s: float = 1.0

    ligand_to_anchor_k: int = 8
    ligand_to_anchor_nl_start: float = 0.6
    ligand_to_anchor_nl_end: float = 0.2
    ligand_to_anchor_scale: float = 0.3
    ligand_to_residue_k: int = 4
    ligand_to_residue_nl_start: float = 0.7
    ligand_to_residue_nl_end: float = 0.25
    ligand_to_residue_scale: float = 0.25

    lmax: int = 2
    rbf_n: int = 32
    rbf_dmax: float = 20.0
    rbf_gamma: float = 10.0
    radial_hidden: int = 128

    rot_norm_eps: float = 1e-8
    torsion_norm_eps: float = 1e-8
    torsion_divide_by_group_size: bool = True

    flex_dist_cutoff: float = 8.0
    flex_max_atoms: int = 512
    flex_max_chi: int = 64
    # No-leak local-flex selection guards.  These explicitly separate the
    # current active chi action set from the bounded residue context set.
    flex_max_flex_atoms: int = 512
    flex_context_res_top_k: int = 32
    flex_context_res_radius: float = 8.0
    flex_max_safe_res: int = 64
    flex_max_safe_flex_atoms: int = 512
    flex_max_safe_total_local_atoms: int = 1024
    flex_allow_topology_fallback_when_mask_empty: bool = False
    max_interaction_types: int = 16
    prot_atom_feat_dim: int = 0

    # forward physchem integration: keep weak in coarse search, stronger in late refinement
    forward_physchem_backbone_scale: float = 0.15
    forward_physchem_nl_start: float = 0.55
    forward_physchem_nl_end: float = 0.12
    forward_physchem_gate_pow: float = 2.0

    # local refinement capacity (compressed flex branch, stronger pose/torsion heads)
    flex_refine_steps: int = 2
    flex_refine_blocks: int = 2
    flex_branch_expansion: int = 4
    flex_gate_expansion: int = 6
    flex_interaction_expansion: int = 8
    inter_candidate_topk_per_lig: int = 6
    inter_candidate_dist_cutoff: float = 7.5
    flex_max_candidate_pairs: int = 512
    inter_candidate_res_center_branch_enable: bool = True
    inter_candidate_atom_branch_enable: bool = True
    inter_candidate_atom_topk_per_lig: int = 16
    inter_candidate_atom_dist_cutoff: float = 6.0
    inter_candidate_atom_max_res_per_lig: int = 12
    inter_candidate_balanced_cap_enable: bool = True
    inter_candidate_per_lig_atom_min_k: int = 4
    inter_candidate_source_quota_res_center: float = 0.35
    inter_candidate_source_quota_atom: float = 0.50
    flex_atom_rescue_enable: bool = False
    flex_atom_rescue_topk_per_lig: int = 24
    flex_atom_rescue_dist_cutoff: float = 7.0
    flex_atom_rescue_max_res_per_lig: int = 16
    flex_atom_rescue_max_total_res: int = 48
    flex_local_res_source_cap_enable: bool = False
    flex_local_res_rescue_quota_frac: float = 0.50
    flex_local_res_center_quota_frac: float = 0.35
    flex_local_res_active_keep_all: bool = True
    flex_local_lig_keep_all_in_batch: bool = False
    pocket_local_broad_crop_enable: bool = False
    pocket_local_broad_res_shell: float = 12.0
    pocket_local_broad_atom_shell: float = 10.0
    pocket_local_broad_pair_shell: float = 12.0
    pocket_local_broad_prior_topk: int = 32
    pocket_local_broad_keep_all_lig: bool = True
    pocket_local_broad_per_lig_pair_min_k: int = 8
    pocket_local_broad_fallback_to_old: bool = True
    pocket_local_broad_min_res: int = 8
    pocket_local_broad_active_chi_from_local_res: bool = False
    pocket_local_broad_ignore_chi_mask: bool = False
    pose_refine_expansion: int = 10
    pose_ctx_out_mult: int = 2

    # Torsion StateFlow V3: explicit signed current phase, fragment context,
    # same-ligand torsion coupling, and endpoint-phase velocity.
    enable_torsion_stateflow_v3: bool = False
    torsion_v3_hidden: int = 512
    torsion_v3_graph_blocks: int = 4
    torsion_v3_message_hidden: int = 768
    torsion_v3_direct_residual_mix: float = 0.25
    torsion_v3_s_min: float = 0.05
    torsion_v3_dense_limit: int = 48
    torsion_v3_nearest_topk: int = 24
    torsion_v3_strict_inputs: bool = True

    # CoFlowDock residue-frame endpoint adapter.  It predicts bounded local
    # apo-to-holo frame corrections and is supervised only by post-hoc training
    # sidecars, never by inference-time labels.
    enable_protein_frame_head: bool = True
    protein_frame_hidden: int = 512
    protein_frame_max_tr_step: float = 1.5
    protein_frame_max_rot_deg: float = 15.0
    # Optional independent action bounds.  A value <= 0 preserves the previous
    # behavior by inheriting protein_frame_*.
    ligand_trans_max_step: float = 0.0
    ligand_rot_max_deg: float = 0.0
    protein_frame_zero_init: bool = True
    enable_fullres_outputs: bool = True
    enable_allres_chi_head: bool = True
    allres_chi_hidden: int = 256
    allres_chi_k: int = 4
    allres_chi_max_step_deg: float = 180.0
    allres_chi_zero_init: bool = True
    learned_gate_min_scale: float = 1.0

    # CoFlowDock protein-chi residual bypass.  This is a small direct velocity
    # head for the diagnosed case where the legacy chi decoder's internal gates
    # collapse to near-zero updates under strong CoFlow supervision.
    enable_coflow_chi_residual: bool = True
    coflow_chi_residual_mix: float = 1.0
    coflow_chi_residual_hidden: int = 256
    coflow_chi_residual_max_step_deg: float = 180.0
    coflow_chi_residual_zero_init: bool = True
    legacy_chi_decoder_gate_floor: float = 0.20
    legacy_chi_decoder_direct_mix: float = 1.0
    legacy_chi_decoder_max_step_deg: float = 180.0
    legacy_chi_decoder_direct_zero_init: bool = True

    # CoFlowDock v0.5 state-dependent recognition-flow modules.  These are
    # additive/gated so old checkpoints remain shape-compatible.
    enable_coflow_state_conditioner: bool = True
    coflow_state_conditioner_hidden: int = 1024
    coflow_state_conditioner_layers: int = 2
    coflow_state_conditioner_zero_init: bool = True
    enable_unified_recognition_velocity_head: bool = True
    unified_velocity_hidden: int = 2048
    unified_velocity_mix: float = 1.0
    unified_torsion_mix: float = 1.0
    unified_velocity_max_torsion_step_deg: float = 180.0
    unified_velocity_zero_init: bool = True
    enable_mechanism_region_anchor_head: bool = True
    mechanism_anchor_hidden: int = 1024
    mechanism_anchor_loss_weight: float = 0.0
    mechanism_anchor_zero_init: bool = True

    flex_pose_nl_start: float = 0.85
    flex_pose_nl_end: float = 0.30
    flex_gate_pow: float = 1.0
    decoder_impl: str = "strict_se3"
    strict_se3_hidden_dim: int = 1632
    strict_se3_depth: int = 3
    strict_se3_rbf_n: int = 16
    strict_se3_zero_last: bool = False
    # Strict decoder stability / local atom interaction controls.
    strict_se3_lp_atom_topk: int = 12
    strict_se3_lp_atom_cutoff: float = 6.5
    strict_se3_lp_atom_max_edges: int = 8192
    strict_se3_use_e3nn_tp: bool = True
    strict_se3_e3nn_tp_scalar_channels: int = 64
    strict_se3_e3nn_tp_vector_channels: int = 16
    strict_se3_e3nn_tp_lmax: int = 2
    strict_se3_e3nn_tp_radial_hidden: int = 192
    strict_se3_use_backbone_vectors: bool = True
    strict_se3_backbone_vector_scale: float = 0.35
    strict_se3_use_global_to_local_residual: bool = True
    strict_se3_global_to_local_residual_scale: float = 0.25

    # Static apo/seed Trunk. The canonical static overlay enables this complete
    # path; the base generator keeps a phase-level off switch for dynamic-only
    # checkpoint evaluation.
    static_trunk_enabled: bool = False
    static_trunk_trainable: bool = True
    static_trunk_use_esm: bool = True
    static_trunk_hidden: int = 256
    static_trunk_pair_hidden: int = 160
    static_trunk_context_hidden: int = 224
    static_trunk_protein_layers: int = 8
    static_trunk_ligand_layers: int = 6
    static_trunk_cross_layers: int = 8
    static_trunk_recycle_steps: int = 3
    static_trunk_recycle_detach: bool = True
    static_trunk_recycle_full_grad: bool = False
    static_trunk_intra_recycle_steps: int = 3
    static_trunk_global_recycle_steps: int = 1
    static_trunk_sparse_recycle_steps: int = 3
    static_trunk_global_recycle_detach: bool = True
    static_trunk_global_recycle_full_grad: bool = False
    static_trunk_global_recycle_feedback_hidden: int = 320
    static_trunk_global_recycle_feedback_dropout: float = 0.10
    static_trunk_global_recycle_feedback_chunk_size: int = 4096
    static_trunk_global_recycle_pair_scale: float = 0.01
    static_trunk_global_recycle_distance_scale: float = 0.01
    static_trunk_global_recycle_route_scale: float = 0.01
    static_trunk_max_refined_edges: int = 768
    static_global_distance_bin_centers: str = "2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,30,32,36,40,48"
    static_global_distogram_rank: int = 24
    static_global_distogram_chunk_size: int = 128
    static_global_route_topm: int = 4
    static_global_route_sigma: float = 8.0
    static_global_route_residue_quota: float = 0.30
    static_residue_proximity_cutoff: float = 8.0
    static_residue_proximity_softness: float = 1.0
    static_ligand_spatial_k: int = 12
    static_ligand_spatial_radius: float = 8.0
    static_ligand_geometry_dropout: float = 0.20
    static_ligand_torsion_path_decay: float = 0.70
    static_global_pair_mixer_layers: int = 4
    static_global_pair_mixer_hidden: int = 128
    static_global_pair_mixer_transition_mult: int = 4
    static_global_pair_mixer_dropout: float = 0.0
    static_global_pair_mixer_residual_scale: float = 0.01
    static_global_pair_mixer_checkpointing: bool = True
    static_global_pair_mixer_token_chunk_size: int = 16
    static_global_pair_mixer_edge_chunk_size: int = 2048
    static_global_pair_mixer_residue_k: int = 24
    static_pairformer_layers: int = 6
    static_pairformer_heads: int = 4
    static_pairformer_triangle_hidden: int = 32
    static_pairformer_attention_chunk_size: int = 16
    static_pairformer_broad_min_res: int = 96
    static_pairformer_broad_max_res: int = 192
    static_pairformer_broad_res_fraction: float = 0.30
    static_pairformer_activation_checkpointing: bool = True
    static_pocket_pooling: str = "topk_mean"
    static_pocket_pool_topm: int = 4
    # V6C Workspace8 must be part of the integrated field config.  The trainer
    # filters constructor kwargs against this dataclass, so omitting these
    # fields silently disables the head even when the training config enables
    # the V6C objective.
    static_workspace8_enabled: bool = False
    static_center_enabled: bool = False
    static_workspace8_head_variant: str = "small_v1"
    static_workspace8_stage: str = "DISABLED"
    static_workspace8_threshold_logit: float = 0.0
    static_workspace8_selector_protocol: str = "threshold_v1"
    static_workspace8_tau_low_logit: float = -0.5
    # Downstream Local Interface Builder quota. This is not a Trunk selector.
    static_trunk_route_quota: int = 160
    static_trunk_checkpoint_cross_blocks: bool = True
    static_trunk_checkpoint_protein_tail: bool = True
    static_fusion_hidden: int = 384
    static_trunk_adapter_alpha: float = 0.10
    static_trunk_route_bias_scale: float = 0.35
    static_trunk_route_bias_high_noise: float = 1.0
    static_trunk_route_bias_low_noise: float = 1.0
    static_route_force_anchor_topk: int = 0
    static_route_force_res_topk: int = 0
    static_route_high_noise_boost: float = 1.0
    static_route_min_msg_scale: float = 0.0


@dataclass
class SE3TorsionFieldOutput:
    v_trans: torch.Tensor
    omega: torch.Tensor
    theta_dot: torch.Tensor
    chi_dot: torch.Tensor
    inter_pair_logits: torch.Tensor
    inter_pair_dist_pred: torch.Tensor
    inter_pair_lig_index: torch.Tensor
    inter_pair_res_index: torch.Tensor
    inter_pair_geom_dist_pred: torch.Tensor
    inter_pair_geom_angle_pred: torch.Tensor
    inter_pair_geom_angle2_pred: torch.Tensor
    inter_pair_geom_offset_pred: torch.Tensor
    inter_inst_index: torch.Tensor
    inter_inst_dist_pred: torch.Tensor
    inter_inst_angle_pred: torch.Tensor
    inter_inst_angle2_pred: torch.Tensor
    inter_inst_offset_pred: torch.Tensor
    res_tr_update: torch.Tensor
    res_rot_update: torch.Tensor
    res_frame_gate: torch.Tensor  # compatibility field; neutral ones when residues exist
    res_chi_update_all: torch.Tensor
    res_chi_gate_all: torch.Tensor  # compatibility field; neutral ones
    chi_step_dots: tuple[torch.Tensor, ...] = tuple()


class SE3TorsionField(nn.Module):
    def __init__(self, cfg: SE3TorsionFieldConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = HeteroConditionedField(
            atom_feat_dim=cfg.atom_feat_dim,
            anchor_feat_dim=cfg.anchor_feat_dim,
            res_feat_dim=cfg.res_feat_dim,
            hidden=cfg.hidden,
            time_dim=cfg.time_dim,
            n_message_steps=cfg.n_message_steps,
            k_nearest_anchors=cfg.k_nearest_anchors,
            k_la_min=cfg.k_la_min,
            k_la_max=cfg.k_la_max,
            k_lr_min=cfg.k_lr_min,
            k_lr_max=cfg.k_lr_max,
            anchor_anchor_k=cfg.anchor_anchor_k,
            belief_tau_min=cfg.belief_tau_min,
            belief_tau_max=cfg.belief_tau_max,
            belief_use_ligand=cfg.belief_use_ligand,
            belief_use_ligand_attention=cfg.belief_use_ligand_attention,
            belief_use_ligand_geom=cfg.belief_use_ligand_geom,
            belief_ligand_beta_min=cfg.belief_ligand_beta_min,
            belief_ligand_beta_max=cfg.belief_ligand_beta_max,
            belief_ligand_attn_tau_min=cfg.belief_ligand_attn_tau_min,
            belief_ligand_attn_tau_max=cfg.belief_ligand_attn_tau_max,
            belief_ligand_geom_tau=cfg.belief_ligand_geom_tau,
            belief_ligand_contact_r=cfg.belief_ligand_contact_r,
            belief_ligand_contact_s=cfg.belief_ligand_contact_s,
            ligand_to_anchor_k=cfg.ligand_to_anchor_k,
            ligand_to_anchor_nl_start=cfg.ligand_to_anchor_nl_start,
            ligand_to_anchor_nl_end=cfg.ligand_to_anchor_nl_end,
            ligand_to_anchor_scale=cfg.ligand_to_anchor_scale,
            ligand_to_residue_k=cfg.ligand_to_residue_k,
            ligand_to_residue_nl_start=cfg.ligand_to_residue_nl_start,
            ligand_to_residue_nl_end=cfg.ligand_to_residue_nl_end,
            ligand_to_residue_scale=cfg.ligand_to_residue_scale,
            static_route_force_anchor_topk=cfg.static_route_force_anchor_topk,
            static_route_force_res_topk=cfg.static_route_force_res_topk,
            static_route_high_noise_boost=cfg.static_route_high_noise_boost,
            static_route_min_msg_scale=cfg.static_route_min_msg_scale,
            lmax=cfg.lmax,
            rbf_n=cfg.rbf_n,
            rbf_dmax=cfg.rbf_dmax,
            rbf_gamma=cfg.rbf_gamma,
            radial_hidden=cfg.radial_hidden,
            physchem_backbone_scale=cfg.forward_physchem_backbone_scale,
            physchem_nl_start=cfg.forward_physchem_nl_start,
            physchem_nl_end=cfg.forward_physchem_nl_end,
            physchem_gate_pow=cfg.forward_physchem_gate_pow,
        )

        decoder_impl = str(getattr(cfg, "decoder_impl", "strict_se3") or "strict_se3").strip().lower()
        if decoder_impl != "strict_se3":
            raise ValueError(f"Unsupported decoder_impl={decoder_impl!r}; this branch uses strict_se3 only.")

        H = int(cfg.hidden)
        protein_tr_max = float(getattr(cfg, "protein_frame_max_tr_step", 1.5) or 1.5)
        protein_rot_deg = float(getattr(cfg, "protein_frame_max_rot_deg", 15.0) or 15.0)
        ligand_tr_max = float(getattr(cfg, "ligand_trans_max_step", 0.0) or protein_tr_max)
        ligand_rot_deg = float(getattr(cfg, "ligand_rot_max_deg", 0.0) or protein_rot_deg)
        self.strict_se3_decoder = InterfacePreservingStrictSE3Decoder(
            hidden=H,
            max_interaction_types=int(getattr(cfg, "max_interaction_types", 16)),
            prot_atom_feat_dim=int(getattr(cfg, "prot_atom_feat_dim", 0)),
            allres_chi_k=int(max(1, getattr(cfg, "allres_chi_k", 4))),
            decoder_hidden=int(max(64, getattr(cfg, "strict_se3_hidden_dim", 1632))),
            decoder_depth=int(max(2, getattr(cfg, "strict_se3_depth", 3))),
            rbf_n=int(max(4, getattr(cfg, "strict_se3_rbf_n", 16))),
            max_tr_step=protein_tr_max,
            max_rot_rad=math.radians(protein_rot_deg),
            ligand_max_tr_step=ligand_tr_max,
            ligand_max_rot_rad=math.radians(ligand_rot_deg),
            max_torsion_rad=math.radians(float(getattr(cfg, "allres_chi_max_step_deg", 180.0) or 180.0)),
            lp_atom_topk=int(getattr(cfg, "strict_se3_lp_atom_topk", 12)),
            lp_atom_cutoff=float(getattr(cfg, "strict_se3_lp_atom_cutoff", 6.5)),
            lp_atom_max_edges=int(getattr(cfg, "strict_se3_lp_atom_max_edges", 8192)),
            use_e3nn_tp=bool(getattr(cfg, "strict_se3_use_e3nn_tp", True)),
            e3nn_tp_scalar_channels=int(getattr(cfg, "strict_se3_e3nn_tp_scalar_channels", 64)),
            e3nn_tp_vector_channels=int(getattr(cfg, "strict_se3_e3nn_tp_vector_channels", 16)),
            e3nn_tp_lmax=int(getattr(cfg, "strict_se3_e3nn_tp_lmax", 2)),
            e3nn_tp_radial_hidden=int(getattr(cfg, "strict_se3_e3nn_tp_radial_hidden", 192)),
            use_backbone_vectors=bool(getattr(cfg, "strict_se3_use_backbone_vectors", True)),
            backbone_vector_scale=float(getattr(cfg, "strict_se3_backbone_vector_scale", 0.35)),
            use_global_to_local_residual=bool(getattr(cfg, "strict_se3_use_global_to_local_residual", True)),
            global_to_local_residual_scale=float(getattr(cfg, "strict_se3_global_to_local_residual_scale", 0.25)),
            enable_torsion_stateflow_v3=bool(getattr(cfg, "enable_torsion_stateflow_v3", False)),
            torsion_v3_hidden=int(getattr(cfg, "torsion_v3_hidden", 512)),
            torsion_v3_graph_blocks=int(getattr(cfg, "torsion_v3_graph_blocks", 4)),
            torsion_v3_message_hidden=int(getattr(cfg, "torsion_v3_message_hidden", 768)),
            torsion_v3_direct_residual_mix=float(getattr(cfg, "torsion_v3_direct_residual_mix", 0.25)),
            torsion_v3_s_min=float(getattr(cfg, "torsion_v3_s_min", 0.05)),
            torsion_v3_dense_limit=int(getattr(cfg, "torsion_v3_dense_limit", 48)),
            torsion_v3_nearest_topk=int(getattr(cfg, "torsion_v3_nearest_topk", 24)),
            torsion_v3_strict_inputs=bool(getattr(cfg, "torsion_v3_strict_inputs", True)),
            zero_last=bool(getattr(cfg, "strict_se3_zero_last", False)),
        )
        self.static_trunk = None
        self.static_fusion = None
        if bool(getattr(cfg, "static_trunk_enabled", False)):
            global_centers_raw = getattr(
                cfg,
                "static_global_distance_bin_centers",
                SE3TorsionFieldConfig.static_global_distance_bin_centers,
            )
            if isinstance(global_centers_raw, str):
                global_centers = tuple(
                    float(value.strip())
                    for value in global_centers_raw.split(",")
                    if value.strip()
                )
            else:
                global_centers = tuple(float(value) for value in global_centers_raw)
            self.static_trunk = StaticApoLigandPriorTrunk(
                hidden=int(getattr(cfg, "static_trunk_hidden", 256)),
                pair_hidden=int(getattr(cfg, "static_trunk_pair_hidden", 160)),
                context_hidden=int(getattr(cfg, "static_trunk_context_hidden", 224)),
                protein_layers=int(getattr(cfg, "static_trunk_protein_layers", 8)),
                ligand_layers=int(getattr(cfg, "static_trunk_ligand_layers", 6)),
                cross_layers=int(getattr(cfg, "static_trunk_cross_layers", 8)),
                max_refined_edges=int(getattr(cfg, "static_trunk_max_refined_edges", 768)),
                recycle_steps=int(getattr(cfg, "static_trunk_recycle_steps", 3)),
                recycle_detach=bool(getattr(cfg, "static_trunk_recycle_detach", True)) and not bool(getattr(cfg, "static_trunk_recycle_full_grad", False)),
                intra_recycle_steps=int(getattr(cfg, "static_trunk_intra_recycle_steps", 3)),
                global_recycle_steps=int(getattr(cfg, "static_trunk_global_recycle_steps", 1)),
                sparse_recycle_steps=int(getattr(cfg, "static_trunk_sparse_recycle_steps", 3)),
                global_recycle_detach=bool(getattr(cfg, "static_trunk_global_recycle_detach", True)),
                global_recycle_full_grad=bool(getattr(cfg, "static_trunk_global_recycle_full_grad", False)),
                global_recycle_feedback_hidden=int(getattr(cfg, "static_trunk_global_recycle_feedback_hidden", 320)),
                global_recycle_feedback_dropout=float(getattr(cfg, "static_trunk_global_recycle_feedback_dropout", 0.10)),
                global_recycle_feedback_chunk_size=int(getattr(cfg, "static_trunk_global_recycle_feedback_chunk_size", 4096)),
                global_recycle_pair_scale=float(getattr(cfg, "static_trunk_global_recycle_pair_scale", 0.01)),
                global_recycle_distance_scale=float(getattr(cfg, "static_trunk_global_recycle_distance_scale", 0.01)),
                global_recycle_route_scale=float(getattr(cfg, "static_trunk_global_recycle_route_scale", 0.01)),
                global_distance_bin_centers=global_centers,
                global_distogram_rank=int(getattr(cfg, "static_global_distogram_rank", 24)),
                global_distogram_chunk_size=int(getattr(cfg, "static_global_distogram_chunk_size", 128)),
                global_route_topm=int(getattr(cfg, "static_global_route_topm", 4)),
                global_route_sigma=float(getattr(cfg, "static_global_route_sigma", 8.0)),
                global_route_residue_quota=float(getattr(cfg, "static_global_route_residue_quota", 0.30)),
                residue_proximity_cutoff=float(getattr(cfg, "static_residue_proximity_cutoff", 8.0)),
                residue_proximity_softness=float(getattr(cfg, "static_residue_proximity_softness", 1.0)),
                ligand_spatial_k=int(getattr(cfg, "static_ligand_spatial_k", 12)),
                ligand_spatial_radius=float(getattr(cfg, "static_ligand_spatial_radius", 8.0)),
                ligand_geometry_dropout=float(getattr(cfg, "static_ligand_geometry_dropout", 0.20)),
                ligand_torsion_path_decay=float(getattr(cfg, "static_ligand_torsion_path_decay", 0.70)),
                global_pair_mixer_layers=int(getattr(cfg, "static_global_pair_mixer_layers", 4)),
                global_pair_mixer_hidden=int(getattr(cfg, "static_global_pair_mixer_hidden", 128)),
                global_pair_mixer_transition_mult=int(getattr(cfg, "static_global_pair_mixer_transition_mult", 4)),
                global_pair_mixer_dropout=float(getattr(cfg, "static_global_pair_mixer_dropout", 0.0)),
                global_pair_mixer_residual_scale=float(getattr(cfg, "static_global_pair_mixer_residual_scale", 0.01)),
                global_pair_mixer_checkpointing=bool(getattr(cfg, "static_global_pair_mixer_checkpointing", True)),
                global_pair_mixer_token_chunk_size=int(getattr(cfg, "static_global_pair_mixer_token_chunk_size", 16)),
                global_pair_mixer_edge_chunk_size=int(getattr(cfg, "static_global_pair_mixer_edge_chunk_size", 2048)),
                global_pair_mixer_residue_k=int(getattr(cfg, "static_global_pair_mixer_residue_k", 24)),
                pairformer_layers=int(getattr(cfg, "static_pairformer_layers", 6)),
                pairformer_heads=int(getattr(cfg, "static_pairformer_heads", 4)),
                pairformer_triangle_hidden=int(getattr(cfg, "static_pairformer_triangle_hidden", 32)),
                pairformer_attention_chunk_size=int(getattr(cfg, "static_pairformer_attention_chunk_size", 16)),
                pairformer_broad_min_res=int(getattr(cfg, "static_pairformer_broad_min_res", 96)),
                pairformer_broad_max_res=int(getattr(cfg, "static_pairformer_broad_max_res", 192)),
                pairformer_broad_res_fraction=float(getattr(cfg, "static_pairformer_broad_res_fraction", 0.30)),
                pairformer_activation_checkpointing=bool(
                    getattr(cfg, "static_pairformer_activation_checkpointing", False)
                ),
                pocket_pooling=str(getattr(cfg, "static_pocket_pooling", "topk_mean")),
                pocket_pool_topm=int(getattr(cfg, "static_pocket_pool_topm", 4)),
                workspace8_enabled=bool(getattr(cfg, "static_workspace8_enabled", False)),
                center_enabled=bool(getattr(cfg, "static_center_enabled", False)),
                workspace8_head_variant=str(
                    getattr(cfg, "static_workspace8_head_variant", "small_v1")
                ),
                workspace8_threshold_logit=float(
                    getattr(cfg, "static_workspace8_threshold_logit", 0.0)
                ),
                workspace8_selector_protocol=str(
                    getattr(cfg, "static_workspace8_selector_protocol", "threshold_v1")
                ),
                workspace8_tau_low_logit=float(
                    getattr(cfg, "static_workspace8_tau_low_logit", -0.5)
                ),
                checkpoint_cross_blocks=bool(getattr(cfg, "static_trunk_checkpoint_cross_blocks", True)),
                checkpoint_protein_tail=bool(getattr(cfg, "static_trunk_checkpoint_protein_tail", True)),
            )
            self.static_fusion = StaticTrunkFusion(
                dynamic_hidden=H,
                # Decoder pair conditions are residuals on H-wide pair tokens.
                # strict_se3_hidden_dim is the internal MLP width D and must not
                # be used as the residual width.
                decoder_hidden=int(self.strict_se3_decoder.pair_condition_dim),
                static_hidden=int(getattr(cfg, "static_trunk_hidden", 256)),
                static_pair_hidden=int(getattr(cfg, "static_trunk_pair_hidden", 160)),
                global_distance_bins=len(global_centers),
                fusion_hidden=int(getattr(cfg, "static_fusion_hidden", 384)),
                adapter_alpha=float(getattr(cfg, "static_trunk_adapter_alpha", 0.10)),
            )

    def _run_static_trunk(
        self,
        *,
        lig_atom_feat: torch.Tensor,
        lig_atom_pos_seed: Optional[torch.Tensor],
        lig_bond_edge_index: torch.Tensor,
        lig_bond_edge_attr: Optional[torch.Tensor],
        atom_batch: torch.Tensor,
        n_atom: torch.Tensor,
        static_prot_res_feat: Optional[torch.Tensor],
        prot_res_pos: Optional[torch.Tensor],
        prot_res_pos_apo: Optional[torch.Tensor],
        res_batch: Optional[torch.Tensor],
        prot_res_edge_index: Optional[torch.Tensor],
        edge_anchor_res_index: Optional[torch.Tensor],
        edge_anchor_res_weight: Optional[torch.Tensor],
        anchor_batch: Optional[torch.Tensor],
        static_sidecar_esm_res_emb: Optional[torch.Tensor],
        rotatable_bonds: Optional[torch.Tensor],
        torsion_group_tid: Optional[torch.Tensor],
        torsion_group_index: Optional[torch.Tensor],
        sidecar_lig_partial_charge: Optional[torch.Tensor],
        sidecar_lig_is_hbond_donor: Optional[torch.Tensor],
        sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor],
        sidecar_lig_is_aromatic: Optional[torch.Tensor],
        sidecar_lig_is_hydrophobe: Optional[torch.Tensor],
        return_recycle_diagnostics: bool = False,
    ) -> Any:
        """Run the apo/seed-only Trunk without touching dynamic state tensors."""
        if self.static_trunk is None:
            raise ValueError("static_trunk_only=1 requires static_trunk_enabled=1.")
        if lig_atom_pos_seed is None:
            raise ValueError("static_trunk_enabled=1 requires lig_atom_pos_seed; x_t substitution is forbidden.")
        static_apo_pos = prot_res_pos_apo if prot_res_pos_apo is not None else prot_res_pos
        if static_apo_pos is None or res_batch is None:
            raise ValueError("static_trunk_enabled=1 requires apo residue positions and res_batch.")
        return self.static_trunk(
            lig_atom_feat=lig_atom_feat,
            lig_atom_pos_seed=lig_atom_pos_seed,
            lig_bond_edge_index=lig_bond_edge_index,
            lig_bond_edge_attr=lig_bond_edge_attr,
            atom_batch=atom_batch,
            n_atom=n_atom,
            prot_res_feat=(
                static_prot_res_feat
                if static_prot_res_feat is not None
                else lig_atom_feat.new_zeros((0, 1))
            ),
            prot_res_pos=static_apo_pos,
            res_batch=res_batch,
            prot_res_edge_index=prot_res_edge_index,
            sidecar_esm_res_emb=static_sidecar_esm_res_emb if bool(getattr(self.cfg, "static_trunk_use_esm", True)) else None,
            rotatable_bonds=rotatable_bonds,
            torsion_group_tid=torsion_group_tid,
            torsion_group_index=torsion_group_index,
            sidecar_lig_partial_charge=sidecar_lig_partial_charge,
            sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
            sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
            sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
            sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
            workspace8_stage=str(getattr(self.cfg, "static_workspace8_stage", "DISABLED")),
            workspace8_threshold_logit=float(
                getattr(self.cfg, "static_workspace8_threshold_logit", 0.0)
            ),
            workspace8_selector_protocol=str(
                getattr(self.cfg, "static_workspace8_selector_protocol", "threshold_v1")
            ),
            workspace8_tau_low_logit=float(
                getattr(self.cfg, "static_workspace8_tau_low_logit", -0.5)
            ),
            return_recycle_diagnostics=bool(return_recycle_diagnostics),
        )

    def _static_only_output(
        self,
        *,
        lig_atom_pos_t: torch.Tensor,
        n_atom: torch.Tensor,
        res_batch: Optional[torch.Tensor],
        anchor_batch: Optional[torch.Tensor],
        rotatable_bonds: Optional[torch.Tensor],
        chi_res_index: Optional[torch.Tensor],
        static_prior: Any,
        return_aux: bool,
    ) -> Any:
        """Keep the public output contract while bypassing the dynamic generator."""
        device = lig_atom_pos_t.device
        dtype = lig_atom_pos_t.dtype
        n_complex = int(n_atom.numel())
        n_res = int(res_batch.numel()) if torch.is_tensor(res_batch) else 0
        n_anchor = int(anchor_batch.numel()) if torch.is_tensor(anchor_batch) else 0
        n_torsion = int(rotatable_bonds.shape[0]) if torch.is_tensor(rotatable_bonds) and rotatable_bonds.ndim >= 1 else 0
        n_chi = int(chi_res_index.numel()) if torch.is_tensor(chi_res_index) else 0
        z = lambda *shape: lig_atom_pos_t.new_zeros(shape)
        empty_long = torch.zeros((0,), device=device, dtype=torch.long)
        field_out = SE3TorsionFieldOutput(
            v_trans=z(n_complex, 3),
            omega=z(n_complex, 3),
            theta_dot=z(n_torsion),
            chi_dot=z(n_chi),
            inter_pair_logits=z(0, int(getattr(self.cfg, "max_interaction_types", 16))),
            inter_pair_dist_pred=z(0),
            inter_pair_lig_index=empty_long,
            inter_pair_res_index=empty_long,
            inter_pair_geom_dist_pred=z(0),
            inter_pair_geom_angle_pred=z(0),
            inter_pair_geom_angle2_pred=z(0),
            inter_pair_geom_offset_pred=z(0, 3),
            inter_inst_index=empty_long,
            inter_inst_dist_pred=z(0),
            inter_inst_angle_pred=z(0),
            inter_inst_angle2_pred=z(0),
            inter_inst_offset_pred=z(0, 3),
            res_tr_update=z(n_res, 3),
            res_rot_update=z(n_res, 3),
            res_frame_gate=torch.ones((n_res,), device=device, dtype=dtype),
            res_chi_update_all=z(n_chi),
            res_chi_gate_all=torch.ones((n_chi,), device=device, dtype=dtype),
        )
        if not return_aux:
            return field_out
        return field_out, {
            "p_anchor": z(n_anchor),
            "p_res": z(n_res),
            "debug_cross": {"n_static_route": 0.0},
            "static_prior": static_prior,
            "static_trunk_only": True,
        }

    def _torsion_pseudotorque(
        self,
        f_atom: torch.Tensor,
        pos: torch.Tensor,
        rotatable_bonds: torch.Tensor,
        torsion_group_index: torch.Tensor,
        torsion_group_tid: torch.Tensor,
        torsion_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = pos.device
        dtype = pos.dtype
        if rotatable_bonds.numel() == 0:
            return torch.zeros((0,), device=device, dtype=dtype)
        T = int(rotatable_bonds.shape[0])
        if torsion_group_index.numel() == 0 or torsion_group_tid.numel() == 0:
            return torch.zeros((T,), device=device, dtype=dtype)
        rotatable_bonds = rotatable_bonds.to(device=device, dtype=torch.long)
        a0 = rotatable_bonds[:, 0]
        a1 = rotatable_bonds[:, 1]
        axis = (pos[a1] - pos[a0]).to(torch.float32)
        axis_len = axis.norm(dim=-1).clamp_min(self.cfg.torsion_norm_eps)
        axis_u = (axis / axis_len[:, None]).to(dtype)
        tid = torsion_group_tid.to(device=device, dtype=torch.long)
        gid = torsion_group_index.to(device=device, dtype=torch.long)
        valid = (tid >= 0) & (tid < T) & (gid >= 0) & (gid < pos.shape[0])
        if valid.sum().item() == 0:
            return torch.zeros((T,), device=device, dtype=dtype)
        tid = tid[valid]
        gid = gid[valid]
        base = a0[tid]
        u = axis_u[tid]
        r = (pos[gid] - pos[base]).to(dtype)
        torque = torch.cross(r.to(torch.float32), f_atom[gid].to(torch.float32), dim=-1).to(dtype)
        tau = (torque * u).sum(dim=-1)
        out = torch.zeros((T,), device=device, dtype=dtype)
        out.index_add_(0, tid, tau)
        if self.cfg.torsion_divide_by_group_size:
            cnt = torch.zeros((T,), device=device, dtype=dtype)
            cnt.index_add_(0, tid, torch.ones_like(tau, dtype=dtype))
            out = out / cnt.clamp_min(1.0)
        return out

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
        rotatable_bonds: torch.Tensor,
        torsion_batch: torch.Tensor,
        torsion_group_tid: torch.Tensor,
        torsion_group_index: torch.Tensor,
        torsion_dihedral_quads: Optional[torch.Tensor] = None,
        lig_bond_edge_attr: Optional[torch.Tensor] = None,
        lig_atom_pos_seed: Optional[torch.Tensor] = None,
        prot_res_feat: Optional[torch.Tensor] = None,
        prot_res_pos: Optional[torch.Tensor] = None,
        prot_res_pos_apo: Optional[torch.Tensor] = None,
        res_batch: Optional[torch.Tensor] = None,
        prot_res_edge_index: Optional[torch.Tensor] = None,
        prot_res_edge_attr: Optional[torch.Tensor] = None,
        prot_res_edge_type: Optional[torch.Tensor] = None,
        edge_anchor_res_index: Optional[torch.Tensor] = None,
        edge_anchor_res_weight: Optional[torch.Tensor] = None,
        static_sidecar_esm_res_emb: Optional[torch.Tensor] = None,
        sidecar_esm_res_emb: Optional[torch.Tensor] = None,
        sidecar_lig_vdw_radius: Optional[torch.Tensor] = None,
        sidecar_lig_partial_charge: Optional[torch.Tensor] = None,
        sidecar_lig_vdw_epsilon: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_donor: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        sidecar_lig_is_aromatic: Optional[torch.Tensor] = None,
        sidecar_lig_is_hydrophobe: Optional[torch.Tensor] = None,
        sidecar_prot_site_pos: Optional[torch.Tensor] = None,
        sidecar_prot_site_dir: Optional[torch.Tensor] = None,
        sidecar_prot_site_type: Optional[torch.Tensor] = None,
        sidecar_prot_site_charge: Optional[torch.Tensor] = None,
        sidecar_prot_site_vdw_radius: Optional[torch.Tensor] = None,
        sidecar_prot_site_vdw_epsilon: Optional[torch.Tensor] = None,
        sidecar_prot_site_valid: Optional[torch.Tensor] = None,
        sidecar_site2res_index: Optional[torch.Tensor] = None,
        prot_site_batch: Optional[torch.Tensor] = None,
        prot_atom_pos: Optional[torch.Tensor] = None,
        prot_atom_feat: Optional[torch.Tensor] = None,
        prot_atom_res_index: Optional[torch.Tensor] = None,
        prot_atom_batch: Optional[torch.Tensor] = None,
        flex_atom_pos_t: Optional[torch.Tensor] = None,
        flex_atom_parent_res_index: Optional[torch.Tensor] = None,
        flex_atom_batch: Optional[torch.Tensor] = None,
        chi_t: Optional[torch.Tensor] = None,
        chi_axis_bond_index: Optional[torch.Tensor] = None,
        chi_atom_index: Optional[torch.Tensor] = None,
        chi_atom_ptr: Optional[torch.Tensor] = None,
        chi_res_index: Optional[torch.Tensor] = None,
        chi_valid: Optional[torch.Tensor] = None,
        chi_enable_mask: Optional[torch.Tensor] = None,
        chi_core_mask: Optional[torch.Tensor] = None,
        chi_outer_mask: Optional[torch.Tensor] = None,
        chi_batch: Optional[torch.Tensor] = None,
        coflow_region_type_by_res: Optional[torch.Tensor] = None,
        coflow_openability_score: Optional[torch.Tensor] = None,
        coflow_apo_clash_at_holo_pose: Optional[torch.Tensor] = None,
        coflow_pocket_depth: Optional[torch.Tensor] = None,
        coflow_buriedness_score: Optional[torch.Tensor] = None,
        coflow_entry_accessibility_score: Optional[torch.Tensor] = None,
        coflow_conserved_score: Optional[torch.Tensor] = None,
        coflow_key_residue_score: Optional[torch.Tensor] = None,
        coflow_mutation_sensitive_score: Optional[torch.Tensor] = None,
        inter_pair_lig_atom_index: Optional[torch.Tensor] = None,
        inter_pair_res_index: Optional[torch.Tensor] = None,
        inter_pair_type_bits: Optional[torch.Tensor] = None,
        inter_pair_type_mask: Optional[torch.Tensor] = None,
        inter_pair_min_dist: Optional[torch.Tensor] = None,
        inter_pair_conf: Optional[torch.Tensor] = None,
        inter_pair_batch: Optional[torch.Tensor] = None,
        inter_inst_type_id: Optional[torch.Tensor] = None,
        inter_inst_res_index: Optional[torch.Tensor] = None,
        inter_inst_pair_index_flat: Optional[torch.Tensor] = None,
        inter_inst_pair_ptr: Optional[torch.Tensor] = None,
        inter_inst_distance: Optional[torch.Tensor] = None,
        inter_inst_angle: Optional[torch.Tensor] = None,
        inter_inst_angle2: Optional[torch.Tensor] = None,
        inter_inst_offset: Optional[torch.Tensor] = None,
        inter_inst_batch: Optional[torch.Tensor] = None,
        epoch: int = 0,
        allow_label_interaction_forward: bool = False,
        return_aux: bool = False,
        static_trunk_only: bool = False,
        locator_only: bool = False,
        startup_dynamic_materialize: bool = False,
        static_recycle_diagnostics: bool = False,
        static_lig_atom_pos_seed: Optional[torch.Tensor] = None,
        **unused_kwargs: Any,
    ) -> Any:
        # Safety guard: GT PLIP/interaction labels may exist in the batch for
        # losses, but they must not condition model.forward unless explicitly
        # enabled for legacy ablation/debug.
        if not bool(allow_label_interaction_forward):
            inter_pair_lig_atom_index = None
            inter_pair_res_index = None
            inter_pair_type_bits = None
            inter_pair_type_mask = None
            inter_pair_min_dist = None
            inter_pair_conf = None
            inter_pair_batch = None
            inter_inst_type_id = None
            inter_inst_res_index = None
            inter_inst_pair_index_flat = None
            inter_inst_pair_ptr = None
            inter_inst_distance = None
            inter_inst_angle = None
            inter_inst_angle2 = None
            inter_inst_offset = None
            inter_inst_batch = None

        static_prot_res_feat = prot_res_feat
        if sidecar_esm_res_emb is not None:
            prot_res_feat = sidecar_esm_res_emb if prot_res_feat is None else torch.cat([prot_res_feat, sidecar_esm_res_emb], dim=-1)

        static_prior = None
        static_conditioning = None
        static_anchor_route_bias = None
        static_res_route_bias = None
        # Static and Dynamic seed contracts are intentionally separate.  The
        # legacy lig_atom_pos_seed remains available to Decoder/StateFlow, while
        # Static Trunk may consume the canonical RDKit min-energy seed.
        static_seed_for_trunk = static_lig_atom_pos_seed if static_lig_atom_pos_seed is not None else lig_atom_pos_seed
        if static_trunk_only:
            static_prior = self._run_static_trunk(
                lig_atom_feat=lig_atom_feat,
                lig_atom_pos_seed=static_seed_for_trunk,
                lig_bond_edge_index=lig_bond_edge_index,
                lig_bond_edge_attr=lig_bond_edge_attr,
                atom_batch=atom_batch,
                n_atom=n_atom,
                static_prot_res_feat=static_prot_res_feat,
                prot_res_pos=prot_res_pos,
                prot_res_pos_apo=prot_res_pos_apo,
                res_batch=res_batch,
                prot_res_edge_index=prot_res_edge_index,
                edge_anchor_res_index=edge_anchor_res_index,
                edge_anchor_res_weight=edge_anchor_res_weight,
                anchor_batch=anchor_batch,
                static_sidecar_esm_res_emb=static_sidecar_esm_res_emb,
                rotatable_bonds=rotatable_bonds,
                torsion_group_tid=torsion_group_tid,
                torsion_group_index=torsion_group_index,
                sidecar_lig_partial_charge=sidecar_lig_partial_charge,
                sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
                sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
                sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
                sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
                return_recycle_diagnostics=bool(static_recycle_diagnostics),
            )
            return self._static_only_output(
                lig_atom_pos_t=lig_atom_pos_t,
                n_atom=n_atom,
                res_batch=res_batch,
                anchor_batch=anchor_batch,
                rotatable_bonds=rotatable_bonds,
                chi_res_index=chi_res_index,
                static_prior=static_prior,
                return_aux=return_aux,
            )
        # Static-only training still materializes legacy Lazy dynamic modules
        # once before DDP. That startup-only pass must not execute the Static
        # Trunk or inject newly initialized static conditions into the frozen
        # generator.
        if (
            not bool(startup_dynamic_materialize)
            and self.static_trunk is not None
            and self.static_fusion is not None
        ):
            static_prior = self._run_static_trunk(
                lig_atom_feat=lig_atom_feat,
                lig_atom_pos_seed=static_seed_for_trunk,
                lig_bond_edge_index=lig_bond_edge_index,
                lig_bond_edge_attr=lig_bond_edge_attr,
                atom_batch=atom_batch,
                n_atom=n_atom,
                static_prot_res_feat=static_prot_res_feat,
                prot_res_pos=prot_res_pos,
                prot_res_pos_apo=prot_res_pos_apo,
                res_batch=res_batch,
                prot_res_edge_index=prot_res_edge_index,
                edge_anchor_res_index=edge_anchor_res_index,
                edge_anchor_res_weight=edge_anchor_res_weight,
                anchor_batch=anchor_batch,
                static_sidecar_esm_res_emb=static_sidecar_esm_res_emb,
                rotatable_bonds=rotatable_bonds,
                torsion_group_tid=torsion_group_tid,
                torsion_group_index=torsion_group_index,
                sidecar_lig_partial_charge=sidecar_lig_partial_charge,
                sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
                sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
                sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
                sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
                return_recycle_diagnostics=bool(static_recycle_diagnostics),
            )
            raise RuntimeError(
                "Anchor-free Static Trunk currently supports static_trunk_only=1 only. "
                "StaticTrunkFusion and Dynamic routing still consume the retired "
                "s_anchor/route_logits_anchor contract; migrate those downstream "
                "interfaces before joint or closed-loop execution."
            )
            static_conditioning = self.static_fusion.prepare(static_prior)
            raw_res_bias = static_conditioning.route_res_bias
            raw_anchor_bias = static_conditioning.route_anchor_bias
            route_scale = float(getattr(self.cfg, "static_trunk_route_bias_scale", 0.35))
            high = float(getattr(self.cfg, "static_trunk_route_bias_high_noise", 1.0))
            low = float(getattr(self.cfg, "static_trunk_route_bias_low_noise", 1.0))
            noise_level = (1.0 - t.to(device=lig_atom_pos_t.device, dtype=torch.float32)).clamp(0.0, 1.0)
            static_res_route_bias = raw_res_bias * route_scale
            if torch.is_tensor(res_batch) and int(res_batch.numel()) == int(static_res_route_bias.numel()):
                res_scale = low + (high - low) * noise_level[res_batch.to(device=lig_atom_pos_t.device, dtype=torch.long)]
                static_res_route_bias = static_res_route_bias * res_scale.to(dtype=static_res_route_bias.dtype)
            static_anchor_route_bias = raw_anchor_bias * route_scale if raw_anchor_bias.numel() else raw_anchor_bias
            if torch.is_tensor(anchor_batch) and raw_anchor_bias.numel() and int(anchor_batch.numel()) == int(static_anchor_route_bias.numel()):
                anchor_scale = low + (high - low) * noise_level[anchor_batch.to(device=lig_atom_pos_t.device, dtype=torch.long)]
                static_anchor_route_bias = static_anchor_route_bias * anchor_scale.to(dtype=static_anchor_route_bias.dtype)

        out = self.backbone(
            lig_atom_feat=lig_atom_feat,
            lig_atom_pos_t=lig_atom_pos_t,
            lig_bond_edge_index=lig_bond_edge_index,
            atom_batch=atom_batch,
            n_atom=n_atom,
            anchor_feat=anchor_feat,
            anchor_pos=anchor_pos,
            anchor_batch=anchor_batch,
            prot_res_feat=prot_res_feat,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            prot_res_edge_index=prot_res_edge_index,
            prot_res_edge_attr=prot_res_edge_attr,
            prot_res_edge_type=prot_res_edge_type,
            edge_anchor_res_index=edge_anchor_res_index,
            edge_anchor_res_weight=edge_anchor_res_weight,
            sidecar_lig_vdw_radius=sidecar_lig_vdw_radius,
            sidecar_lig_partial_charge=sidecar_lig_partial_charge,
            sidecar_lig_vdw_epsilon=sidecar_lig_vdw_epsilon,
            sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
            sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
            sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
            sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
            t=t,
            epoch=int(epoch),
            static_anchor_route_bias=static_anchor_route_bias,
            static_res_route_bias=static_res_route_bias,
            static_route_lig_index=(static_prior.edge_lig_index if static_prior is not None else None),
            static_route_res_index=(static_prior.edge_res_index if static_prior is not None else None),
            static_route_edge_weight=(
                getattr(static_prior, "selected_pair_proximity", None).to(static_res_route_bias.dtype)
                * torch.sigmoid(static_res_route_bias[static_prior.edge_res_index])
                if (
                    static_prior is not None
                    and static_prior.edge_res_index.numel()
                    and torch.is_tensor(getattr(static_prior, "selected_pair_proximity", None))
                    and int(static_prior.selected_pair_proximity.numel()) == int(static_prior.edge_res_index.numel())
                )
                else (
                    torch.sigmoid(static_res_route_bias[static_prior.edge_res_index])
                    if static_prior is not None and static_prior.edge_res_index.numel()
                    else None
                )
            ),
            static_route_quota=int(getattr(self.cfg, "static_trunk_route_quota", 160)),
            static_conditioning=static_conditioning,
        )

        if locator_only:
            field_out = self._static_only_output(
                lig_atom_pos_t=lig_atom_pos_t,
                n_atom=n_atom,
                res_batch=res_batch,
                anchor_batch=anchor_batch,
                rotatable_bonds=rotatable_bonds,
                chi_res_index=chi_res_index,
                static_prior=static_prior,
                return_aux=False,
            )
            if not return_aux:
                return field_out
            aux = {
                "p_anchor": out.p_anchor,
                "p_res": out.p_res,
                "debug_cross": out.debug_cross,
                "debug_cross_detail": getattr(out, "debug_cross_detail", None),
                "static_prior": static_prior,
                "static_trunk_only": False,
                "locator_only": True,
            }
            return field_out, aux

        selection = None
        if prot_res_pos is not None and res_batch is not None:
            selection = build_local_flex_selection(
                p_res=out.p_res,
                lig_atom_pos_t=lig_atom_pos_t,
                atom_batch=atom_batch,
                prot_res_pos=prot_res_pos,
                res_batch=res_batch,
                prot_atom_pos=prot_atom_pos,
                prot_atom_res_index=prot_atom_res_index,
                prot_atom_batch=prot_atom_batch,
                flex_atom_parent_res_index=flex_atom_parent_res_index,
                chi_res_index=chi_res_index,
                chi_valid=chi_valid,
                chi_enable_mask=chi_enable_mask,
                inter_pair_lig_atom_index=inter_pair_lig_atom_index,
                inter_pair_res_index=inter_pair_res_index,
                inter_inst_res_index=inter_inst_res_index,
                inter_inst_type_id=inter_inst_type_id,
                allow_label_interaction_forward=allow_label_interaction_forward,
                dist_cutoff=self.cfg.flex_dist_cutoff,
                max_atoms=self.cfg.flex_max_atoms,
                max_chi=self.cfg.flex_max_chi,
                candidate_topk_per_lig=self.cfg.inter_candidate_topk_per_lig,
                candidate_dist_cutoff=self.cfg.inter_candidate_dist_cutoff,
                candidate_res_center_branch_enable=bool(getattr(self.cfg, "inter_candidate_res_center_branch_enable", True)),
                candidate_atom_branch_enable=bool(getattr(self.cfg, "inter_candidate_atom_branch_enable", True)),
                candidate_atom_topk_per_lig=int(getattr(self.cfg, "inter_candidate_atom_topk_per_lig", 16)),
                candidate_atom_dist_cutoff=float(getattr(self.cfg, "inter_candidate_atom_dist_cutoff", 6.0)),
                candidate_atom_max_res_per_lig=int(getattr(self.cfg, "inter_candidate_atom_max_res_per_lig", 12)),
                candidate_balanced_cap_enable=bool(getattr(self.cfg, "inter_candidate_balanced_cap_enable", True)),
                candidate_per_lig_atom_min_k=int(getattr(self.cfg, "inter_candidate_per_lig_atom_min_k", 4)),
                candidate_source_quota_res_center=float(getattr(self.cfg, "inter_candidate_source_quota_res_center", 0.35)),
                candidate_source_quota_atom=float(getattr(self.cfg, "inter_candidate_source_quota_atom", 0.50)),
                atom_rescue_enable=bool(getattr(self.cfg, "flex_atom_rescue_enable", False)),
                atom_rescue_topk_per_lig=int(getattr(self.cfg, "flex_atom_rescue_topk_per_lig", 24)),
                atom_rescue_dist_cutoff=float(getattr(self.cfg, "flex_atom_rescue_dist_cutoff", 7.0)),
                atom_rescue_max_res_per_lig=int(getattr(self.cfg, "flex_atom_rescue_max_res_per_lig", 16)),
                atom_rescue_max_total_res=int(getattr(self.cfg, "flex_atom_rescue_max_total_res", 48)),
                local_res_source_cap_enable=bool(getattr(self.cfg, "flex_local_res_source_cap_enable", False)),
                local_res_rescue_quota_frac=float(getattr(self.cfg, "flex_local_res_rescue_quota_frac", 0.50)),
                local_res_center_quota_frac=float(getattr(self.cfg, "flex_local_res_center_quota_frac", 0.35)),
                local_res_active_keep_all=bool(getattr(self.cfg, "flex_local_res_active_keep_all", True)),
                local_lig_keep_all_in_batch=bool(getattr(self.cfg, "flex_local_lig_keep_all_in_batch", False)),
                pocket_local_broad_crop_enable=bool(getattr(self.cfg, "pocket_local_broad_crop_enable", False)),
                pocket_local_broad_res_shell=float(getattr(self.cfg, "pocket_local_broad_res_shell", 12.0)),
                pocket_local_broad_atom_shell=float(getattr(self.cfg, "pocket_local_broad_atom_shell", 10.0)),
                pocket_local_broad_pair_shell=float(getattr(self.cfg, "pocket_local_broad_pair_shell", 12.0)),
                pocket_local_broad_prior_topk=int(getattr(self.cfg, "pocket_local_broad_prior_topk", 32)),
                pocket_local_broad_keep_all_lig=bool(getattr(self.cfg, "pocket_local_broad_keep_all_lig", True)),
                pocket_local_broad_per_lig_pair_min_k=int(getattr(self.cfg, "pocket_local_broad_per_lig_pair_min_k", 8)),
                pocket_local_broad_fallback_to_old=bool(getattr(self.cfg, "pocket_local_broad_fallback_to_old", True)),
                pocket_local_broad_min_res=int(getattr(self.cfg, "pocket_local_broad_min_res", 8)),
                pocket_local_broad_active_chi_from_local_res=bool(getattr(self.cfg, "pocket_local_broad_active_chi_from_local_res", False)),
                pocket_local_broad_ignore_chi_mask=bool(getattr(self.cfg, "pocket_local_broad_ignore_chi_mask", False)),
                chi_core_mask=chi_core_mask,
                chi_outer_mask=chi_outer_mask,
                max_candidate_pairs_total=self.cfg.flex_max_candidate_pairs,
                sidecar_lig_vdw_radius=sidecar_lig_vdw_radius,
                sidecar_lig_partial_charge=sidecar_lig_partial_charge,
                sidecar_lig_vdw_epsilon=sidecar_lig_vdw_epsilon,
                sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
                sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
                sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
                sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
                sidecar_prot_site_pos=sidecar_prot_site_pos,
                sidecar_prot_site_dir=sidecar_prot_site_dir,
                sidecar_prot_site_type=sidecar_prot_site_type,
                sidecar_prot_site_charge=sidecar_prot_site_charge,
                sidecar_prot_site_vdw_radius=sidecar_prot_site_vdw_radius,
                sidecar_prot_site_vdw_epsilon=sidecar_prot_site_vdw_epsilon,
                sidecar_prot_site_valid=sidecar_prot_site_valid,
                sidecar_site2res_index=sidecar_site2res_index,
                prot_site_batch=prot_site_batch,
                allow_topology_fallback_when_mask_empty=bool(getattr(self.cfg, "flex_allow_topology_fallback_when_mask_empty", False)),
                context_res_top_k=int(getattr(self.cfg, "flex_context_res_top_k", 32)),
                context_res_radius=float(getattr(self.cfg, "flex_context_res_radius", self.cfg.flex_dist_cutoff)),
                max_flex_atoms=int(getattr(self.cfg, "flex_max_flex_atoms", getattr(self.cfg, "flex_max_atoms", 512))),
                max_safe_res=int(getattr(self.cfg, "flex_max_safe_res", 64)),
                max_safe_flex_atoms=int(getattr(self.cfg, "flex_max_safe_flex_atoms", 512)),
                max_safe_total_local_atoms=int(getattr(self.cfg, "flex_max_safe_total_local_atoms", 1024)),
            )

        dec = self.strict_se3_decoder(
            backbone_out=out,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            n_atom=n_atom,
            anchor_pos=anchor_pos,
            anchor_batch=anchor_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            t=t,
            rotatable_bonds=rotatable_bonds,
            torsion_batch=torsion_batch,
            torsion_group_tid=torsion_group_tid,
            torsion_group_index=torsion_group_index,
            torsion_dihedral_quads=torsion_dihedral_quads,
            lig_atom_pos_seed=lig_atom_pos_seed,
            selection=selection,
            chi_axis_bond_index=chi_axis_bond_index,
            chi_res_index=chi_res_index,
            chi_batch=chi_batch,
            prot_atom_pos=prot_atom_pos,
            prot_atom_feat=prot_atom_feat,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            sidecar_lig_vdw_radius=sidecar_lig_vdw_radius,
            sidecar_lig_partial_charge=sidecar_lig_partial_charge,
            sidecar_lig_is_hbond_donor=sidecar_lig_is_hbond_donor,
            sidecar_lig_is_hbond_acceptor=sidecar_lig_is_hbond_acceptor,
            sidecar_lig_is_aromatic=sidecar_lig_is_aromatic,
            sidecar_lig_is_hydrophobe=sidecar_lig_is_hydrophobe,
            static_conditioning=static_conditioning,
        )
        tensors = dec.tensors
        decoder_aux = dict(dec.aux)
        chi_step_dots_raw = decoder_aux.pop("chi_step_dots", tuple())
        chi_step_dots = tuple(
            x.to(dtype=lig_atom_pos_t.dtype, device=lig_atom_pos_t.device)
            for x in chi_step_dots_raw
            if torch.is_tensor(x)
        )
        field_out = SE3TorsionFieldOutput(
            v_trans=tensors["v_trans"],
            omega=tensors["omega"],
            theta_dot=tensors["theta_dot"],
            chi_dot=tensors["chi_dot"],
            inter_pair_logits=tensors["inter_pair_logits"],
            inter_pair_dist_pred=tensors["inter_pair_dist_pred"],
            inter_pair_lig_index=tensors["inter_pair_lig_index"],
            inter_pair_res_index=tensors["inter_pair_res_index"],
            inter_pair_geom_dist_pred=tensors["inter_pair_geom_dist_pred"],
            inter_pair_geom_angle_pred=tensors["inter_pair_geom_angle_pred"],
            inter_pair_geom_angle2_pred=tensors["inter_pair_geom_angle2_pred"],
            inter_pair_geom_offset_pred=tensors["inter_pair_geom_offset_pred"],
            inter_inst_index=tensors["inter_inst_index"],
            inter_inst_dist_pred=tensors["inter_inst_dist_pred"],
            inter_inst_angle_pred=tensors["inter_inst_angle_pred"],
            inter_inst_angle2_pred=tensors["inter_inst_angle2_pred"],
            inter_inst_offset_pred=tensors["inter_inst_offset_pred"],
            res_tr_update=tensors["res_tr_update"],
            res_rot_update=tensors["res_rot_update"],
            res_frame_gate=tensors["res_frame_gate"],
            res_chi_update_all=tensors["res_chi_update_all"],
            res_chi_gate_all=tensors["res_chi_gate_all"],
            chi_step_dots=chi_step_dots,
        )
        if return_aux:
            aux = {
                "p_anchor": out.p_anchor,
                "p_res": out.p_res,
                "debug_cross": getattr(out, "debug_cross", {}),
                "debug_cross_detail": getattr(out, "debug_cross_detail", None),
            }
            aux.update(decoder_aux)
            if static_prior is not None:
                aux["static_prior"] = static_prior
            return field_out, aux
        return field_out
