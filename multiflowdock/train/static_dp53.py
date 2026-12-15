"""DP53 post-forward targets, explicit loss weights and trainable step.

No outside-halo/context/ranking target. Reference labels never enter forward.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask
from .static_sc53_loss import static_auxiliary_objectives, pair_balanced_distance

OBJECTIVE_ID = "dp53-pocket-radial-huber-v2"


def center_distance_loss(center, target):
    # Preserve the old near-zero quadratic scale; delta is one Angstrom.
    error = (center.float() - target.float()).norm()
    return F.huber_loss(error, torch.zeros_like(error), delta=1.) / 3


@dataclass
class PocketTargets:
    pocket: torch.Tensor
    known: torch.Tensor
    center: torch.Tensor


@torch.no_grad()
def build_pocket_targets(inputs, targets):
    # A missing part of the ligand cannot define complete negative supervision.
    if not bool(targets["target_lig_atom_valid"].all()):
        raise ValueError("DP53_INCOMPLETE_LIGAND_REFERENCE")
    pocket = build_true_pocket_training_mask(inputs, targets)
    ri = inputs["prot_atom_res_index"].long()
    heavy = inputs["prot_atom_feat"][:, 11] > .05
    observed = targets["target_prot_atom_valid"].bool()
    total = torch.bincount(ri[heavy], minlength=len(pocket))
    valid = torch.bincount(ri[heavy & observed], minlength=len(pocket))
    known = pocket | ((total > 0) & (valid == total))
    return PocketTargets(pocket, known, inputs["prot_res_pos"][pocket].float().mean(0))


def balanced_bce(logits, truth, known):
    terms = []
    for positive in (True, False):
        mask = known & (truth if positive else ~truth)
        if bool(mask.any()):
            terms.append(F.binary_cross_entropy_with_logits(logits[mask].float(), truth[mask].float()))
    return torch.stack(terms).mean() if terms else logits.sum() * 0


@dataclass(frozen=True)
class DP53LossWeights:
    initial_pocket: float
    final_pocket: float
    center: float
    auxiliary: float

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in self.__dict__.values()):
            raise ValueError("DP53_LOSS_WEIGHTS_MUST_BE_FINITE_NONNEGATIVE")
        if self.initial_pocket <= 0 or self.final_pocket <= 0:
            raise ValueError("DP53_BOTH_MEMBERSHIP_SUPERVISIONS_REQUIRED")


def pocket_objectives(result, target):
    terms = dict(initial_pocket=balanced_bce(result.initial_pocket_logits, target.pocket, target.known),
                 final_pocket=balanced_bce(result.pocket_logits, target.pocket, target.known))
    # Empty prediction is an explicit failure, not an invented center at zero
    # or a teacher-routed replacement. Membership gradients remain active.
    terms["center"] = (center_distance_loss(result.center, target.center) if result.valid
                       else result.pocket_logits.sum() * 0)
    with torch.no_grad():
        p, truth, known = result.pocket_res_mask, target.pocket, target.known
        tp, fp, fn = (p & truth & known).sum(), (p & ~truth & known).sum(), (~p & truth & known).sum()
        stats = dict(valid=result.valid, center_error_A=(float((result.center-target.center).norm())
                     if result.valid else None), predicted_residues=int(p.sum()),
                     target_residues=int(truth.sum()), known_residues=int(known.sum()),
                     true_positive=int(tp), false_positive=int(fp), false_negative=int(fn),
                     seed_index=result.seed_index, seed_tie_count=len(result.seed_tie_indices),
                     workspace_residues=int(result.workspace_res_mask.sum()),
                     center_loss_available=result.valid,
                     center_to_pocket_mean_A=(float((result.center-result.pocket_mean).norm())
                                              if result.valid else None), receptor_residues=len(p))
    return terms, stats


def loss_for(result, inputs, targets, weights, *, legacy=None, cfg=None):
    target = build_pocket_targets(inputs, targets)
    terms, stats = pocket_objectives(result, target)
    if result.global_only:
        from .static_pt_v2_loss_adapter import bind_static_heavy_targets
        from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
        if legacy is None:
            raise ValueError('DP53_GLOBAL_PHASE_REQUIRES_ENDPOINT_LABELS')
        batch = bind_static_heavy_targets(legacy, inputs, targets, complete_heavy_residues_only=True)
        endpoint = build_static_endpoint_labels(batch, device=inputs['prot_res_pos'].device)
        if endpoint is None or not endpoint.valid:
            raise ValueError('DP53_GLOBAL_ENDPOINT_UNAVAILABLE')
        o = result.static
        distance, geometry = pair_balanced_distance([(o.global_distance_logits,
            o.global_edge_lig_index, o.global_edge_res_index)], endpoint, o.global_distance_bin_centers)
        route = balanced_bce(o.global_route_logits_res, target.pocket, target.known)
        terms = dict(initial_pocket=terms['initial_pocket'], global_distance=.5*distance,
                     global_retrieval=.02*route)
        total = weights.initial_pocket*terms['initial_pocket'] + weights.auxiliary*(.5*distance+.02*route)
        if not torch.isfinite(total): raise ValueError('DP53_NONFINITE_GLOBAL_LOSS')
        stats.update(phase='global', center_loss_available=False)
        return total, terms, stats, dict(global_distance=geometry)
    total = sum(getattr(weights, k) * v for k, v in terms.items())
    auxiliary_stats = {}
    if weights.auxiliary:
        if legacy is None or cfg is None:
            raise ValueError("DP53_AUXILIARY_REQUIRES_LEGACY_AND_CFG")
        aux, auxiliary_stats = static_auxiliary_objectives([result.static], legacy, inputs, targets, cfg)
        total = total + weights.auxiliary * sum(aux.values())
        terms.update({"aux_"+k: v for k, v in aux.items()})
    if not torch.isfinite(total):
        raise ValueError("DP53_NONFINITE_LOSS")
    return total, terms, stats, auxiliary_stats


def make_optimizer(model, *, membership_lr, center_lr, shared_lr, weight_decay):
    rates = dict(membership=membership_lr, center=center_lr, shared=shared_lr)
    if any(not math.isfinite(x) or x <= 0 for x in rates.values()) or weight_decay < 0:
        raise ValueError("DP53_INVALID_OPTIMIZER_SETTINGS")
    groups = {}
    for name, param in model.named_parameters():
        family = ("membership" if name.startswith("pocket_membership.") else
                  "center" if name.startswith("center_head.") else "shared")
        decay = param.ndim > 1 and not name.endswith(".bias")
        groups.setdefault((family, decay), []).append(param)
    return torch.optim.AdamW([dict(params=params, lr=rates[family],
        weight_decay=weight_decay if decay else 0., group_name=family)
        for (family, decay), params in groups.items()])
