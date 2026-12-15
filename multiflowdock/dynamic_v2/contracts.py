from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


LEGACY_DYNAMIC_V2_ARCHITECTURE_ID = (
    "coflowdock-dynamic-v2-equiformerv3-pocket-joint-fm-sixdof-v1"
)
GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID = (
    "coflowdock-dynamic-v2-equiformerv3-pocket-joint-fm-sixdof-v2-geometric-readout"
)
DYNAMIC_V2_ARCHITECTURE_ID = (
    "coflowdock-dynamic-v2-equiformerv3-pocket-joint-fm-sixdof-v3-angular-axis-readout"
)
DYNAMIC_V2_PROTEIN_STATE_PROTOCOL = "independent-frame-se3-constrained-decode-v4"
LEGACY_DYNAMIC_V2_PROTEIN_STATE_PROTOCOL = "peptide-path-unconstrained-step-v1"
LEGACY_LIGAND_ENDPOINT_TARGET_POLICY = "measured_holo_minus_seed_v1"
BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY = "best_legal_reachable_v1"
LIGAND_ENDPOINT_TARGET_POLICIES = frozenset({
    LEGACY_LIGAND_ENDPOINT_TARGET_POLICY,
    BEST_LEGAL_LIGAND_ENDPOINT_TARGET_POLICY,
})


@dataclass(frozen=True)
class DynamicV2Config:
    """Single production architecture; values are initial training defaults."""

    architecture_id: str = DYNAMIC_V2_ARCHITECTURE_ID
    protein_state_protocol: str = DYNAMIC_V2_PROTEIN_STATE_PROTOCOL
    lig_atom_feat_dim: int = 0
    prot_res_feat_dim: int = 0
    prot_atom_feat_dim: int = 0
    esm_dim: int = 1280
    static_dim: int = 160
    # Legacy checkpoints use static_dim for both. New PT20 context can carry
    # wider Trunk tokens while retaining the historical sparse-pair width.
    static_token_dim: int | None = None
    static_pair_dim: int | None = None
    static_global_distance_bins: int = 24
    num_node_types: int = 4
    num_layers: int = 18
    num_channels: int = 192
    attn_hidden_channels: int = 96
    num_heads: int = 8
    attn_alpha_channels: int = 32
    attn_value_channels: int = 24
    ffn_hidden_channels: int = 384
    edge_channels: int = 192
    num_radial_basis: int = 256
    lmax: int = 2
    mmax: int = 2
    residue_radius_a: float = 12.0
    local_atom_radius_a: float = 6.0
    global_anchor_radius_a: float = 256.0
    anchor_group_size: int = 16
    max_neighbors: int = 96
    activation_checkpointing: bool = True
    use_static_context: bool = False
    frame_vector_input_channels: int = 11
    frame_head_vector_channels: int = 64
    rotation_head_vector_channels: int = 64
    chi_head_hidden_channels: int = 256
    chi_interaction_channels: int = 64
    chi_interaction_cutoff_a: float = 6.0
    expected_parameter_min: int = 70_000_000
    expected_parameter_max: int = 80_000_000

    def validate(self) -> None:
        if self.architecture_id not in {
            DYNAMIC_V2_ARCHITECTURE_ID,
            GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
        }:
            raise ValueError(f"DYNAMIC_V2_ARCHITECTURE_ID:{self.architecture_id}")
        if self.protein_state_protocol != DYNAMIC_V2_PROTEIN_STATE_PROTOCOL:
            raise ValueError(
                f"DYNAMIC_V2_PROTEIN_STATE_PROTOCOL:{self.protein_state_protocol}"
            )
        for key in ("lig_atom_feat_dim", "prot_res_feat_dim", "prot_atom_feat_dim"):
            if int(getattr(self, key)) <= 0:
                raise ValueError(f"DYNAMIC_V2_FEATURE_DIM_NOT_SET:{key}")
        if self.lmax < 1 or self.mmax < 1 or self.mmax > self.lmax:
            raise ValueError("DYNAMIC_V2_INVALID_SO3_BANDLIMIT")
        if not (0 < self.local_atom_radius_a <= self.residue_radius_a):
            raise ValueError("DYNAMIC_V2_INVALID_RADII")
        if self.static_global_distance_bins <= 0:
            raise ValueError("DYNAMIC_V2_INVALID_STATIC_DISTOGRAM_DIM")
        if (self.static_token_dim is not None and self.static_token_dim <= 0) or (
            self.static_pair_dim is not None and self.static_pair_dim <= 0
        ):
            raise ValueError("DYNAMIC_V2_INVALID_STATIC_FEATURE_DIM")
        if self.frame_vector_input_channels != 11:
            raise ValueError("DYNAMIC_V2_FRAME_STATE_INPUT_CONTRACT")
        for key in (
            "frame_head_vector_channels", "rotation_head_vector_channels",
            "chi_head_hidden_channels", "chi_interaction_channels",
        ):
            if int(getattr(self, key)) <= 0:
                raise ValueError(f"DYNAMIC_V2_READOUT_WIDTH_INVALID:{key}")
        if float(self.chi_interaction_cutoff_a) <= 0:
            raise ValueError("DYNAMIC_V2_CHI_INTERACTION_CUTOFF_INVALID")


@dataclass(frozen=True)
class StaticDynamicContext:
    """Only canonical final Static outputs; no retired anchor representation."""

    s_lig: torch.Tensor
    s_res: torch.Tensor
    z_lr: torch.Tensor | None = None
    z_lr_lig_index: torch.Tensor | None = None
    z_lr_res_index: torch.Tensor | None = None
    global_distance_logits: torch.Tensor | None = None
    global_distance_lig_index: torch.Tensor | None = None
    global_distance_res_index: torch.Tensor | None = None


def static_context_from_trunk_output(output: Any, *, detach: bool = True) -> StaticDynamicContext:
    """Adapt the canonical final Static output without reviving old Fusion.

    Dynamic V2 consumes only the maintained pose-free fields.  The default
    detach makes the frozen-Trunk ownership boundary explicit; a future joint
    training phase must opt out deliberately.
    """

    required = (
        "s_lig", "s_res", "z_lr", "edge_lig_index", "edge_res_index",
        "global_distance_logits", "global_edge_lig_index", "global_edge_res_index",
    )
    missing = [name for name in required if not torch.is_tensor(getattr(output, name, None))]
    if missing:
        raise ValueError(f"DYNAMIC_V2_TRUNK_CONTEXT_MISSING:{','.join(missing)}")

    def take(name: str) -> torch.Tensor:
        value = getattr(output, name)
        return value.detach() if detach else value

    return StaticDynamicContext(
        s_lig=take("s_lig"),
        s_res=take("s_res"),
        z_lr=take("z_lr"),
        z_lr_lig_index=take("edge_lig_index"),
        z_lr_res_index=take("edge_res_index"),
        global_distance_logits=take("global_distance_logits"),
        global_distance_lig_index=take("global_edge_lig_index"),
        global_distance_res_index=take("global_edge_res_index"),
    )


def pocket_mask_from_trunk_output(output: Any) -> torch.Tensor:
    """Use the high-recall Static Broad route as Dynamic's inference pocket."""

    mask = getattr(output, "broad_res_mask", None)
    if not torch.is_tensor(mask) or mask.ndim != 1 or not bool(mask.bool().any()):
        raise ValueError("DYNAMIC_V2_TRUNK_BROAD_MASK_INVALID")
    return mask.bool().detach()


@dataclass(frozen=True)
class DynamicV2State:
    """Six-DOF state with independent raw frames and derived physical frames."""

    t: torch.Tensor
    lig_translation: torch.Tensor
    lig_rotation: torch.Tensor
    lig_torsion: torch.Tensor
    prot_frame_translation: torch.Tensor
    prot_frame_rotation: torch.Tensor
    prot_chi: torch.Tensor
    lig_atom_pos: torch.Tensor
    prot_atom_pos: torch.Tensor
    # Independent integration variables. Physical frames above are decoded
    # from these, never fed back as the next independent state.
    prot_frame_translation_raw: torch.Tensor | None = None
    prot_frame_rotation_raw: torch.Tensor | None = None


@dataclass(frozen=True)
class DynamicV2Targets:
    lig_translation_velocity: torch.Tensor
    lig_rotation_velocity: torch.Tensor
    lig_torsion_velocity: torch.Tensor
    prot_frame_translation_velocity: torch.Tensor
    prot_frame_rotation_velocity: torch.Tensor
    prot_chi_velocity: torch.Tensor
    lig_torsion_mask: torch.Tensor
    lig_rotation_mask: torch.Tensor
    prot_frame_mask: torch.Tensor
    prot_chi_mask: torch.Tensor
    reachable_lig_target_pos: torch.Tensor
    reachable_prot_target_pos: torch.Tensor
    lig_endpoint_optimized_selected_mask: torch.Tensor | None = None
    lig_endpoint_measured_rmsd_a: torch.Tensor | None = None
    lig_endpoint_optimized_rmsd_a: torch.Tensor | None = None
    lig_endpoint_chosen_rmsd_a: torch.Tensor | None = None


@dataclass(frozen=True)
class DynamicV2Output:
    lig_translation_velocity: torch.Tensor
    lig_rotation_velocity: torch.Tensor
    lig_torsion_velocity: torch.Tensor
    prot_frame_translation_velocity: torch.Tensor
    prot_frame_rotation_velocity: torch.Tensor
    prot_chi_velocity: torch.Tensor
    node_scalar: torch.Tensor | None = None
    node_equivariant: torch.Tensor | None = None
    diagnostics: dict[str, Any] | None = None
