from __future__ import annotations

"""Typed contracts for the apo/seed-only Static Constraint Trunk.

These objects deliberately contain scalar/invariant representations only.  The
static path may predict bound-state *constraints*, but never sees a current
recognition state or returns a Cartesian coordinate update.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch


def static_nci_probability(logits: torch.Tensor, *, available: bool) -> torch.Tensor:
    """Return exact-zero retired-NCI probability when the feature is absent."""
    if logits.ndim < 2:
        return logits.new_zeros(logits.shape[:-1] if logits.ndim else (0,))
    if not bool(available):
        return logits.new_zeros(logits.shape[:-1], dtype=torch.float32)
    return torch.sigmoid(logits.to(torch.float32)).amax(dim=-1)


@dataclass
class StaticApoLigandPriorOutput:
    """Cacheable output of :class:`StaticApoLigandPriorTrunk`.

    The canonical outputs are ``s_lig``, ``s_res``, sparse refined ``z_lr``,
    the full ligand-atom x residue ``global_distance_logits``, and three
    explicit residue-score views. ``local_pocket_logits_res`` is valid only where
    ``broad_res_mask`` is true; ``final_pocket_logits_res`` is the whole-protein
    Global score with that local score overlaid inside Broad;
    ``pocket_logits_res`` is a compatibility alias of the final score. Static
    pocket-center Cartesian anchors are not part of this contract. The optional
    center head supplies invariant contribution logits, read out against apo
    coordinates by the initializer; it never changes the routing scores.
    All indices use packed batch indexing. ``z_lr`` is a pose-free predicted
    interface representation, not a measurement of the current dynamic pose.

    ``route_logits_res``, ``contact_logits``, ``distance_logits``, and
    ``uncertainty_logits`` are derived views of the same distogram/interface
    state; they are not independent canonical Trunk tasks. The retired Static
    Anchor tensors were removed deliberately, so Fusion/Dynamic consumers must
    be migrated before joint or closed-loop execution.

    ``nci_logits`` and generalized-DOF context/relevance fields are neutral
    parameter-free migration slots. Their old Trunk heads were removed; NCI
    belongs to the terminal scorer and DOF relevance to the dynamic model.
    """

    s_lig: torch.Tensor
    s_res: torch.Tensor
    z_lr: torch.Tensor
    edge_lig_index: torch.Tensor
    edge_res_index: torch.Tensor
    edge_batch: torch.Tensor
    route_logits_res: torch.Tensor
    local_pocket_logits_res: torch.Tensor
    final_pocket_logits_res: torch.Tensor
    pocket_logits_res: torch.Tensor
    broad_res_mask: torch.Tensor
    contact_logits: torch.Tensor
    distance_logits: torch.Tensor
    nci_logits: torch.Tensor
    uncertainty_logits: torch.Tensor
    torsion_context: torch.Tensor
    chi_context: torch.Tensor
    res_context: torch.Tensor
    torsion_relevance_logits: torch.Tensor
    chi_relevance_logits: torch.Tensor
    resframe_relevance_logits: torch.Tensor
    broad_lig_query: torch.Tensor
    broad_res_key: torch.Tensor
    global_distance_logits: Optional[torch.Tensor] = None
    # Opt-in SC53 same-forward features, never TARGET or Dynamic state.
    center_features_res: Optional[torch.Tensor] = None
    global_summary_res: Optional[torch.Tensor] = None
    sc53_center_inputs: Optional[dict] = None
    global_base_distance_logits: Optional[torch.Tensor] = None
    global_edge_lig_index: Optional[torch.Tensor] = None
    global_edge_res_index: Optional[torch.Tensor] = None
    global_edge_batch: Optional[torch.Tensor] = None
    global_route_logits_res: Optional[torch.Tensor] = None
    global_distance_bin_centers: Optional[torch.Tensor] = None
    global_contact_logits: Optional[torch.Tensor] = None
    global_legacy_distance_logits: Optional[torch.Tensor] = None
    global_uncertainty_logits: Optional[torch.Tensor] = None
    selected_global_distance_logits: Optional[torch.Tensor] = None
    pairformer_distance_logits: Optional[torch.Tensor] = None
    pairformer_edge_lig_index: Optional[torch.Tensor] = None
    pairformer_edge_res_index: Optional[torch.Tensor] = None
    pairformer_edge_batch: Optional[torch.Tensor] = None
    final_broad_distance_logits: Optional[torch.Tensor] = None
    final_broad_edge_lig_index: Optional[torch.Tensor] = None
    final_broad_edge_res_index: Optional[torch.Tensor] = None
    final_broad_edge_batch: Optional[torch.Tensor] = None
    selected_pair_proximity: Optional[torch.Tensor] = None
    # Ephemeral, label-free selection provenance.  These masks align exactly
    # with the final sparse edge tensors after merge/dedup/cap; they are not
    # parameters, checkpoint state, cache schema, or an inference requirement.
    selected_pair_atomwise_mask: Optional[torch.Tensor] = None
    selected_pair_route_quota_mask: Optional[torch.Tensor] = None
    # V6C Workspace8 inference outputs.  ``candidate_valid`` is constructed
    # exclusively from apo/ligand/Broad tensor availability. Numerical
    # nonfiniteness is fail-fast and is never encoded as candidate_valid=False.
    # Holo-derived target validity is deliberately absent from this forward
    # contract and is built only inside the loss/evaluation path.
    workspace8_pair_logits: Optional[torch.Tensor] = None
    workspace8_pair_candidate_valid: Optional[torch.Tensor] = None
    workspace8_pair_shadow_keep: Optional[torch.Tensor] = None
    workspace8_residue_logits: Optional[torch.Tensor] = None
    workspace8_residue_shadow_keep: Optional[torch.Tensor] = None
    selected_pair_workspace8_mask: Optional[torch.Tensor] = None
    selected_pair_workspace8_residue_anchor_mask: Optional[torch.Tensor] = None
    selected_pair_workspace8_ligand_anchor_mask: Optional[torch.Tensor] = None
    selected_pair_workspace8_core_mask: Optional[torch.Tensor] = None
    selected_pair_workspace8_boundary_mask: Optional[torch.Tensor] = None
    workspace8_stage: str = "DISABLED"
    # Optional single-center contribution logits, NOT pocket probabilities.
    # Coordinates are read out separately from apo positions; no route feedback.
    center_logits_res: Optional[torch.Tensor] = None
    nci_available: bool = False
    pairformer_stats: Dict[str, Any] = field(default_factory=dict)
    global_distogram_stats: Dict[str, Any] = field(default_factory=dict)
    recycle_stats: Dict[str, Any] = field(default_factory=dict)

@dataclass
class StaticConditioningContext:
    """Lazy, zero-impact conditioning bridge into the dynamic network.

    Token conditions are projected once. Pair conditions remain compact and are
    projected only for dynamic ligand-residue pairs that are actually queried.
    This preserves the full global distogram without materializing an
    ``A x R x H`` activation tensor.
    """

    lig_condition: torch.Tensor
    res_condition: torch.Tensor
    anchor_condition: torch.Tensor
    route_res_bias: torch.Tensor
    route_anchor_bias: torch.Tensor
    static: StaticApoLigandPriorOutput
    adapter: Any = field(repr=False)

    def pair_condition(
        self,
        pair_lig: torch.Tensor,
        pair_res: torch.Tensor,
        *,
        dtype: Optional[torch.dtype] = None,
        target: str = "backbone",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return condition plus global/sparse match masks for packed pairs."""

        return self.adapter.condition_pairs(
            self,
            pair_lig,
            pair_res,
            dtype=dtype,
            target=target,
        )
