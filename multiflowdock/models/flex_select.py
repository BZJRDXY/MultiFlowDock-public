from __future__ import annotations

"""Utilities for building the local flexible refinement selection.

USFM-Dock v1 separates four related but distinct concepts:

- topology_flex_res: protein-only PT sidecar support describing which residues
  have chemically valid side-chain chi degrees of freedom; this is an action
  *space*, not a per-step active set.
- active_chi_res: the current-pose, no-leak residue subset whose chi torsions
  are allowed to enter model.forward at the current step.  When the current-pose
  mask is present but empty, the correct active set is empty.
- context_res: bounded ligand-neighbourhood residues used for local pocket /
  interaction context.  This may be non-empty even when active_chi_res is empty,
  but it must remain distance/top-k limited.
- supervision masks: loss targets may still use crystal/projected labels, but
  those labels must not define forward-visible residues.

The key invariant enforced here is: a present current-pose chi mask is strict.
It is never treated as missing, so an all-zero mask cannot silently fall back to
the full topology sidecar pool.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch


_TYPE_PRIOR_DEFAULT = torch.tensor([
    1.00,  # hydrophobic
    1.80,  # hbond_ligand_donor
    1.80,  # hbond_ligand_acceptor
    1.70,  # saltbridge_ligand_cation
    1.70,  # saltbridge_ligand_anion
    1.40,  # pistacking_parallel
    1.40,  # pistacking_tshape
    1.55,  # pication_ligand_ring
    1.55,  # pication_ligand_cation
    1.55,  # halogen_ligand_donor
    1.55,  # halogen_ligand_acceptor
    1.20,  # waterbridge_ligand_donor
    1.20,  # waterbridge_ligand_acceptor
    1.80,  # metal_complex
], dtype=torch.float32)


@dataclass
class LocalFlexSelection:
    local_res_index: torch.Tensor
    local_lig_atom_index: torch.Tensor
    local_prot_atom_index: torch.Tensor
    local_flex_atom_index: torch.Tensor
    local_chi_index: torch.Tensor
    local_inter_pair_index: torch.Tensor
    local_inter_inst_index: torch.Tensor
    local_candidate_pair_lig_raw: torch.Tensor
    local_candidate_pair_res_raw: torch.Tensor
    local_candidate_pair_source_raw: torch.Tensor
    local_candidate_pair_lig_before_cap: torch.Tensor
    local_candidate_pair_res_before_cap: torch.Tensor
    local_candidate_pair_source_before_cap: torch.Tensor
    local_candidate_pair_lig_index: torch.Tensor
    local_candidate_pair_res_index: torch.Tensor
    local_candidate_pair_source: torch.Tensor
    local_res_pocket_score: torch.Tensor
    local_res_min_dist: torch.Tensor
    local_res_contact_score: torch.Tensor
    local_res_interaction_score: torch.Tensor
    local_res_chi_count: torch.Tensor
    local_res_core_flag: torch.Tensor
    local_res_outer_flag: torch.Tensor
    local_res_physchem_feat: torch.Tensor
    local_res_force_vec: torch.Tensor
    local_res_source: torch.Tensor
    # Selection diagnostics / guards.  These are intentionally lightweight so
    # trainer logs can detect shape anomalies before they become native crashes.
    flex_select_source: str = "unknown"
    mask_present: bool = False
    mask_present_but_empty: bool = False
    topology_fallback_used: bool = False
    guard_res_clipped: bool = False
    guard_flex_atom_clipped: bool = False
    guard_total_atom_clipped: bool = False
    n_active_chi_res: int = 0
    n_context_res_before_guard: int = 0
    n_local_flex_atoms_before_guard: int = 0
    n_local_res_active: int = 0
    n_local_res_center: int = 0
    n_local_res_rescue: int = 0
    n_local_rescue_raw: int = 0
    local_res_source_cap_active: bool = False
    local_res_rescue_cap_hit: bool = False
    local_res_center_cap_hit: bool = False
    atom_rescue_res_min_dist_mean: float = 0.0
    atom_rescue_res_min_dist_p90: float = 0.0
    n_candidate_res_center: int = 0
    n_candidate_atom_nearest: int = 0
    n_candidate_before_cap: int = 0
    n_candidate_after_cap: int = 0
    inter_candidate_atom_branch_active: bool = False
    inter_candidate_balanced_cap_active: bool = False
    # Broad interface crop diagnostics. Source ids are kept compatible with the
    # older path: 0=center, 1=atom-rescue, 2=active, 3=broad atom shell,
    # 4=static/dynamic residue prior.
    broad_crop_enabled: bool = False
    n_broad_res_raw: int = 0
    n_broad_res_final: int = 0
    broad_res_cap_hit: bool = False
    broad_res_min_dist_mean: float = 0.0
    broad_res_min_dist_p90: float = 0.0
    broad_fallback_used: bool = False
    # 0=none, 1=too few residues from broad crop.
    broad_fallback_reason_code: int = 0
    broad_min_res_threshold: int = 0
    n_broad_atoms_raw: int = 0
    n_broad_atoms_final: int = 0
    broad_atom_cap_hit: bool = False
    n_broad_candidate_pair_raw: int = 0
    n_broad_candidate_pair_final: int = 0
    broad_candidate_pair_cap_hit: bool = False


def _type_prior_weights(device: torch.device, n_type: int) -> torch.Tensor:
    base = _TYPE_PRIOR_DEFAULT.to(device=device)
    if int(base.numel()) >= int(n_type):
        return base[:n_type]
    if int(n_type) <= 0:
        return base[:0]
    pad = torch.ones((int(n_type) - int(base.numel()),), device=device, dtype=base.dtype)
    return torch.cat([base, pad], dim=0)


@torch.no_grad()
def select_all_candidate_residues(
    *,
    flex_atom_parent_res_index: Optional[torch.Tensor],
    chi_res_index: Optional[torch.Tensor],
    chi_valid: Optional[torch.Tensor],
) -> torch.Tensor:
    """Return the full PT-sidecar flexible residue candidate pool.

    The candidate set is the union of:
    - residues owning flexible side-chain atoms in the PT sidecar
    - residues owning valid chi torsions in the PT sidecar

    No online residue scoring / top-k filtering is performed here.
    """
    device = None
    parts = []
    if flex_atom_parent_res_index is not None and flex_atom_parent_res_index.numel() > 0:
        device = flex_atom_parent_res_index.device
        parts.append(flex_atom_parent_res_index.long().view(-1))
    if chi_res_index is not None and chi_res_index.numel() > 0:
        device = chi_res_index.device if device is None else device
        chi_keep = torch.ones_like(chi_res_index, dtype=torch.bool)
        if chi_valid is not None and chi_valid.numel() == chi_res_index.numel():
            chi_keep = chi_keep & chi_valid.bool()
        if bool(chi_keep.any()):
            parts.append(chi_res_index[chi_keep].long().view(-1))
    if not parts:
        return torch.zeros((0,), device=(device if device is not None else 'cpu'), dtype=torch.long)
    return torch.unique(torch.cat(parts, dim=0), sorted=True)


def _empty_long(device: torch.device | str) -> torch.Tensor:
    return torch.zeros((0,), device=device, dtype=torch.long)


def _infer_device(*xs: Optional[torch.Tensor]) -> torch.device | str:
    for x in xs:
        if torch.is_tensor(x):
            return x.device
    return 'cpu'


@torch.no_grad()
def _residue_min_dist_to_current_ligand(
    res_index: torch.Tensor,
    *,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    res_distance_override_index: Optional[torch.Tensor] = None,
    res_distance_override: Optional[torch.Tensor] = None,
    default: float = 1.0e6,
) -> torch.Tensor:
    """Distance from each residue in ``res_index`` to current ligand atoms.

    Distances are computed within batch items only.  Missing geometry returns a
    large default value, allowing callers to fall back to stable index ordering
    without mixing batches.

    Broad interface crop precomputes ligand-atom -> protein-atom residue
    distances.  When provided, those atom-level distances take precedence over
    residue-center distances for matching residues; missing override entries
    still fall back to the legacy current-pose residue-center computation.
    """
    device = res_index.device
    n = int(res_index.numel())
    out = torch.full((n,), float(default), device=device, dtype=torch.float32)
    if n == 0:
        return out
    if res_distance_override_index is not None and res_distance_override is not None:
        override = _lookup_residue_distance_override(
            res_index,
            override_res_index=res_distance_override_index,
            override_dist=res_distance_override,
            default=float(default),
        )
        override_valid = torch.isfinite(override) & (override < float(default) * 0.5)
        if bool(override_valid.any()):
            out[override_valid] = override[override_valid].to(torch.float32)
        if bool(override_valid.all()):
            return out
    if prot_res_pos is None or res_batch is None or atom_batch is None:
        return out
    if prot_res_pos.numel() == 0 or res_batch.numel() == 0 or lig_atom_pos_t.numel() == 0 or atom_batch.numel() == 0:
        return out
    ridx = res_index.to(device=device, dtype=torch.long).view(-1)
    valid_res = (ridx >= 0) & (ridx < int(prot_res_pos.shape[0]))
    valid_res = valid_res & (out >= float(default) * 0.5)
    if not bool(valid_res.any()):
        return out
    rb_all = res_batch.to(device=device, dtype=torch.long)
    ab = atom_batch.to(device=device, dtype=torch.long)
    ppos = prot_res_pos.to(device=device, dtype=torch.float32)
    lpos_all = lig_atom_pos_t.to(device=device, dtype=torch.float32)
    for b in torch.unique(rb_all[ridx[valid_res]].long()).tolist():
        local_mask = valid_res & (rb_all[ridx].long() == int(b))
        lig_mask = ab.long() == int(b)
        if (not bool(local_mask.any())) or (not bool(lig_mask.any())):
            continue
        loc = torch.nonzero(local_mask, as_tuple=False).squeeze(-1)
        rr = ridx[loc]
        d = torch.cdist(ppos[rr], lpos_all[lig_mask]).min(dim=1).values
        out[loc] = d.to(torch.float32)
    return out


@torch.no_grad()
def _lookup_residue_distance_override(
    query_res_index: torch.Tensor,
    *,
    override_res_index: Optional[torch.Tensor],
    override_dist: Optional[torch.Tensor],
    default: float = 1.0e6,
) -> torch.Tensor:
    """Lookup precomputed residue distances, falling back to ``default``.

    Broad interface crop computes ligand-atom -> protein-atom minimum distance
    per selected residue.  This helper lets downstream cap/loss code reuse that
    atom-level distance instead of reintroducing residue-center distance.
    """
    device = query_res_index.device
    q = query_res_index.to(device=device, dtype=torch.long).view(-1)
    out = torch.full((int(q.numel()),), float(default), device=device, dtype=torch.float32)
    if (
        q.numel() == 0
        or override_res_index is None
        or override_dist is None
        or override_res_index.numel() == 0
        or override_dist.numel() != override_res_index.numel()
    ):
        return out
    src = override_res_index.to(device=device, dtype=torch.long).view(-1)
    dist = override_dist.to(device=device, dtype=torch.float32).view(-1)
    finite = torch.isfinite(dist)
    if not bool(finite.any()):
        return out
    src = src[finite]
    dist = dist[finite]
    order = torch.argsort(src, stable=True)
    src_s = src[order]
    dist_s = dist[order]
    pos = torch.searchsorted(src_s, q)
    valid = (pos >= 0) & (pos < int(src_s.numel()))
    if bool(valid.any()):
        pos_v = pos[valid]
        match = src_s[pos_v] == q[valid]
        if bool(match.any()):
            out_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)[match]
            out[out_idx] = dist_s[pos_v[match]]
    return out


@torch.no_grad()
def _limit_residues_by_current_ligand_distance(
    res_index: torch.Tensor,
    *,
    active_res_index: Optional[torch.Tensor] = None,
    max_res: int = 0,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
) -> tuple[torch.Tensor, bool]:
    """Distance-prioritized safe cap for residue context.

    Active chi residues are prioritized, but if they alone exceed the cap they
    are also distance-sorted.  This avoids unsafe ``[:N]`` truncation after
    ``torch.unique(sorted=True)``.
    """
    if res_index.numel() == 0:
        return res_index.long(), False
    res = torch.unique(res_index.long(), sorted=True)
    if int(max_res) <= 0 or int(res.numel()) <= int(max_res):
        return res, False
    d = _residue_min_dist_to_current_ligand(
        res,
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        prot_res_pos=prot_res_pos,
        res_batch=res_batch,
    )
    active = torch.zeros((int(res.numel()),), device=res.device, dtype=torch.bool)
    if active_res_index is not None and active_res_index.numel() > 0:
        active = torch.isin(res, torch.unique(active_res_index.long().to(res.device), sorted=True))
    # Active residues first, then spatial proximity.  If active is empty this is
    # simply a distance sort.
    score = d + (~active).to(torch.float32) * 1.0e5
    order = torch.argsort(score, stable=True)[: int(max_res)]
    kept = res[order]
    # Return sorted for deterministic downstream indexing, after selecting by
    # distance-aware priority.
    return torch.unique(kept, sorted=True), True


@torch.no_grad()
def _limit_flex_atoms_by_parent_distance(
    flex_atom_index: torch.Tensor,
    *,
    flex_atom_parent_res_index: Optional[torch.Tensor],
    max_flex_atoms: int,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    res_distance_override_index: Optional[torch.Tensor] = None,
    res_distance_override: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, bool]:
    if flex_atom_index.numel() == 0 or int(max_flex_atoms) <= 0 or int(flex_atom_index.numel()) <= int(max_flex_atoms):
        return flex_atom_index.long(), False
    if flex_atom_parent_res_index is None or flex_atom_parent_res_index.numel() == 0:
        return flex_atom_index.long()[: int(max_flex_atoms)], True
    idx = flex_atom_index.long()
    parent = flex_atom_parent_res_index.to(device=idx.device, dtype=torch.long)[idx]
    d_override = _lookup_residue_distance_override(
        parent,
        override_res_index=res_distance_override_index,
        override_dist=res_distance_override,
    )
    d_center = _residue_min_dist_to_current_ligand(
        parent,
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        prot_res_pos=prot_res_pos,
        res_batch=res_batch,
    )
    d = torch.where(d_override < 1.0e5, d_override, d_center)
    order = torch.argsort(d, stable=True)[: int(max_flex_atoms)]
    return idx[order], True


@torch.no_grad()
def _limit_protein_atoms_by_parent_distance(
    prot_atom_index: torch.Tensor,
    *,
    prot_atom_res_index: Optional[torch.Tensor],
    max_atoms: int,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    res_distance_override_index: Optional[torch.Tensor] = None,
    res_distance_override: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, bool]:
    if prot_atom_index.numel() == 0 or int(max_atoms) <= 0 or int(prot_atom_index.numel()) <= int(max_atoms):
        return prot_atom_index.long(), False
    if prot_atom_res_index is None or prot_atom_res_index.numel() == 0:
        return prot_atom_index.long()[: int(max_atoms)], True
    idx = prot_atom_index.long()
    parent = prot_atom_res_index.to(device=idx.device, dtype=torch.long)[idx]
    d_override = _lookup_residue_distance_override(
        parent,
        override_res_index=res_distance_override_index,
        override_dist=res_distance_override,
    )
    d_center = _residue_min_dist_to_current_ligand(
        parent,
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        prot_res_pos=prot_res_pos,
        res_batch=res_batch,
    )
    d = torch.where(d_override < 1.0e5, d_override, d_center)
    order = torch.argsort(d, stable=True)[: int(max_atoms)]
    return idx[order], True


@torch.no_grad()
def select_context_residues_by_current_pose(
    *,
    active_res_index: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    radius: float,
    top_k: int,
    max_res: int,
) -> tuple[torch.Tensor, int, bool]:
    """Build a bounded, no-leak local residue context from the current pose.

    This context is separate from the active chi action set.  It is used for
    pocket / interaction conditioning and may be non-empty when active chi is
    empty, but it is always limited by current ligand distance and a safe cap.
    """
    device = lig_atom_pos_t.device if torch.is_tensor(lig_atom_pos_t) else _infer_device(active_res_index, prot_res_pos, res_batch)
    active = active_res_index.to(device=device, dtype=torch.long).view(-1) if torch.is_tensor(active_res_index) else _empty_long(device)
    parts = [active] if active.numel() > 0 else []
    if prot_res_pos is not None and res_batch is not None and atom_batch is not None and prot_res_pos.numel() > 0 and res_batch.numel() > 0 and lig_atom_pos_t.numel() > 0:
        rb = res_batch.to(device=device, dtype=torch.long).view(-1)
        ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
        ppos = prot_res_pos.to(device=device, dtype=torch.float32)
        lpos = lig_atom_pos_t.to(device=device, dtype=torch.float32)
        for b in torch.unique(ab).tolist():
            lm = ab == int(b)
            rm = rb == int(b)
            if (not bool(lm.any())) or (not bool(rm.any())):
                continue
            ridx = torch.nonzero(rm, as_tuple=False).squeeze(-1)
            d = torch.cdist(ppos[ridx], lpos[lm]).min(dim=1).values
            keep = d <= float(radius)
            # Top-k is a hard budget for context even if the radius is sparse or
            # dense; it keeps interaction context stable across very large DockGen
            # proteins.
            if int(top_k) > 0 and int(ridx.numel()) > 0:
                k = min(int(top_k), int(ridx.numel()))
                order = torch.argsort(d, stable=True)[:k]
                keep_top = torch.zeros_like(keep)
                keep_top[order] = True
                keep = keep | keep_top
            if bool(keep.any()):
                parts.append(ridx[keep].long())
    if not parts:
        context = _empty_long(device)
    else:
        context = torch.unique(torch.cat(parts, dim=0), sorted=True)
    before = int(context.numel())
    context, clipped = _limit_residues_by_current_ligand_distance(
        context,
        active_res_index=active,
        max_res=max_res,
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        prot_res_pos=prot_res_pos,
        res_batch=res_batch,
    )
    return context, before, clipped


@torch.no_grad()
def select_atom_rescue_residues_by_ligand_atoms(
    *,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_atom_pos: Optional[torch.Tensor],
    prot_atom_res_index: Optional[torch.Tensor],
    prot_atom_batch: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    topk_per_lig: int = 24,
    dist_cutoff: float = 7.0,
    max_res_per_lig: int = 16,
    max_total_res: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Select extra local residues through ligand-atom -> protein-atom proximity.

    This is label-free and uses only the current pose plus protein atom parent
    residue metadata.  It is intentionally upstream of interaction-pair
    construction so residues whose centers are far but side-chain atoms are near
    can still enter the local refinement context.
    """
    device = lig_atom_pos_t.device if torch.is_tensor(lig_atom_pos_t) else _infer_device(prot_atom_pos, prot_atom_res_index)
    z = torch.zeros((0,), device=device, dtype=torch.long)
    zf = torch.zeros((0,), device=device, dtype=torch.float32)
    stats: dict[str, Any] = {
        "n_local_rescue_raw": 0,
        "atom_rescue_res_min_dist_mean": 0.0,
        "atom_rescue_res_min_dist_p90": 0.0,
        "local_res_rescue_cap_hit": 0,
    }
    if (
        prot_atom_pos is None
        or prot_atom_res_index is None
        or prot_atom_pos.numel() == 0
        or prot_atom_res_index.numel() != int(prot_atom_pos.shape[0])
        or lig_atom_pos_t.numel() == 0
        or atom_batch is None
        or atom_batch.numel() != int(lig_atom_pos_t.shape[0])
    ):
        return z, zf, stats

    lpos_all = lig_atom_pos_t.to(device=device, dtype=torch.float32)
    ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
    apos_all = prot_atom_pos.to(device=device, dtype=torch.float32)
    ares_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
    if prot_atom_batch is not None and prot_atom_batch.numel() == int(prot_atom_pos.shape[0]):
        pb = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
    elif res_batch is not None and ares_all.numel() > 0:
        rb = res_batch.to(device=device, dtype=torch.long).view(-1)
        pb = torch.full_like(ares_all, -1)
        valid = (ares_all >= 0) & (ares_all < int(rb.numel()))
        if bool(valid.any()):
            pb[valid] = rb[ares_all[valid]]
    else:
        pb = torch.zeros_like(ares_all)

    res_best: dict[int, float] = {}
    for b in torch.unique(ab).tolist():
        lig_idx = torch.nonzero(ab == int(b), as_tuple=False).squeeze(-1)
        atom_idx = torch.nonzero(pb == int(b), as_tuple=False).squeeze(-1)
        if int(lig_idx.numel()) == 0 or int(atom_idx.numel()) == 0:
            continue
        valid_atom = (ares_all[atom_idx] >= 0)
        if res_batch is not None:
            valid_atom = valid_atom & (ares_all[atom_idx] < int(res_batch.numel()))
        atom_idx = atom_idx[valid_atom]
        if int(atom_idx.numel()) == 0:
            continue
        d = torch.cdist(lpos_all[lig_idx], apos_all[atom_idx])
        for ii in range(int(lig_idx.numel())):
            row_parts = []
            if int(topk_per_lig) > 0:
                k = min(int(topk_per_lig), int(atom_idx.numel()))
                row_parts.append(torch.topk(d[ii], k=k, largest=False).indices)
            keep = d[ii] <= float(dist_cutoff)
            if bool(keep.any()):
                row_parts.append(torch.nonzero(keep, as_tuple=False).squeeze(-1))
            if not row_parts:
                continue
            pos = torch.unique(torch.cat(row_parts, dim=0), sorted=False)
            rr = ares_all[atom_idx[pos]]
            dd = d[ii, pos].to(torch.float32)
            order = torch.argsort(dd, stable=True)
            seen: set[int] = set()
            kept = 0
            for jj in order.tolist():
                rv = int(rr[jj].item())
                if rv in seen:
                    continue
                seen.add(rv)
                dist_v = float(dd[jj].detach().cpu().item())
                old = res_best.get(rv, None)
                if old is None or dist_v < old:
                    res_best[rv] = dist_v
                kept += 1
                if int(max_res_per_lig) > 0 and kept >= int(max_res_per_lig):
                    break

    if not res_best:
        return z, zf, stats
    items = sorted(res_best.items(), key=lambda kv: (kv[1], kv[0]))
    stats["n_local_rescue_raw"] = int(len(items))
    cap_hit = int(max_total_res) > 0 and len(items) > int(max_total_res)
    if cap_hit:
        items = items[: int(max_total_res)]
    res = torch.as_tensor([k for k, _ in items], device=device, dtype=torch.long)
    score = torch.as_tensor([v for _, v in items], device=device, dtype=torch.float32)
    if int(score.numel()) > 0:
        stats["atom_rescue_res_min_dist_mean"] = float(score.mean().detach().cpu().item())
        q_idx = min(int(score.numel()) - 1, max(0, int(round(0.90 * (int(score.numel()) - 1)))))
        stats["atom_rescue_res_min_dist_p90"] = float(torch.sort(score).values[q_idx].detach().cpu().item())
    stats["local_res_rescue_cap_hit"] = int(cap_hit)
    return res, score, stats


@torch.no_grad()
def select_broad_pocket_residues_by_atom_shell(
    *,
    active_res_index: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_atom_pos: Optional[torch.Tensor],
    prot_atom_res_index: Optional[torch.Tensor],
    prot_atom_batch: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    p_res: Optional[torch.Tensor] = None,
    shell: float = 12.0,
    max_res: int = 160,
    prior_topk: int = 0,
    min_res: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Select a broad pocket/interface residue crop from atom-level proximity.

    The selector is label-free.  A residue enters the raw broad crop when any
    of its protein atoms is within ``shell`` Angstrom of any current ligand atom
    in the same complex.  Optional residue priors (`p_res`) are unioned as a
    rescue source; caps are distance-prioritized memory guards, not semantics.

    Source ids: 2=active chi, 3=broad atom shell, 4=prior rescue.
    """
    device = lig_atom_pos_t.device if torch.is_tensor(lig_atom_pos_t) else _infer_device(active_res_index, prot_atom_pos, prot_atom_res_index, p_res)
    z = torch.zeros((0,), device=device, dtype=torch.long)
    zf = torch.zeros((0,), device=device, dtype=torch.float32)
    stats: dict[str, Any] = {
        "n_broad_res_raw": 0,
        "n_broad_res_final": 0,
        "broad_res_cap_hit": 0,
        "broad_res_min_dist_mean": 0.0,
        "broad_res_min_dist_p90": 0.0,
        "n_local_res_active": 0,
        "n_local_res_center": 0,
        "n_local_res_rescue": 0,
        "local_res_source_cap_active": 0,
        "local_res_center_cap_hit": 0,
        "local_res_rescue_cap_hit": 0,
    }
    if (
        prot_atom_pos is None
        or prot_atom_res_index is None
        or prot_atom_pos.numel() == 0
        or prot_atom_res_index.numel() != int(prot_atom_pos.shape[0])
        or lig_atom_pos_t.numel() == 0
        or atom_batch is None
        or atom_batch.numel() != int(lig_atom_pos_t.shape[0])
    ):
        active = torch.unique(active_res_index.to(device=device, dtype=torch.long).view(-1), sorted=True) if torch.is_tensor(active_res_index) and active_res_index.numel() > 0 else z
        src = torch.full((int(active.numel()),), 2, device=device, dtype=torch.long)
        score = torch.zeros((int(active.numel()),), device=device, dtype=torch.float32)
        stats["n_broad_res_final"] = int(active.numel())
        stats["n_local_res_active"] = int(active.numel())
        return active, src, score, stats

    lpos_all = lig_atom_pos_t.to(device=device, dtype=torch.float32)
    ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
    apos_all = prot_atom_pos.to(device=device, dtype=torch.float32)
    ares_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
    if prot_atom_batch is not None and prot_atom_batch.numel() == int(prot_atom_pos.shape[0]):
        pb = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
    elif res_batch is not None and ares_all.numel() > 0:
        rb = res_batch.to(device=device, dtype=torch.long).view(-1)
        pb = torch.full_like(ares_all, -1)
        valid = (ares_all >= 0) & (ares_all < int(rb.numel()))
        if bool(valid.any()):
            pb[valid] = rb[ares_all[valid]]
    else:
        pb = torch.zeros_like(ares_all)

    best_dist: dict[int, float] = {}
    source_map: dict[int, int] = {}
    active = torch.unique(active_res_index.to(device=device, dtype=torch.long).view(-1), sorted=True) if torch.is_tensor(active_res_index) and active_res_index.numel() > 0 else z
    for r in active.detach().cpu().tolist():
        rv = int(r)
        if rv >= 0:
            # Active residues are priority-preserved for caps, but their shell
            # distance should still come from atom-level ligand-protein geometry
            # when available.  Do not initialize them as zero-distance contacts.
            best_dist[rv] = min(best_dist.get(rv, 1.0e5), 1.0e5) if rv in best_dist else 1.0e5
            source_map[rv] = 2

    for b in torch.unique(ab).tolist():
        lig_idx = torch.nonzero(ab == int(b), as_tuple=False).squeeze(-1)
        atom_idx = torch.nonzero(pb == int(b), as_tuple=False).squeeze(-1)
        if int(lig_idx.numel()) == 0 or int(atom_idx.numel()) == 0:
            continue
        valid_atom = ares_all[atom_idx] >= 0
        if res_batch is not None:
            valid_atom = valid_atom & (ares_all[atom_idx] < int(res_batch.numel()))
        atom_idx = atom_idx[valid_atom]
        if int(atom_idx.numel()) == 0:
            continue
        d_atom = torch.cdist(lpos_all[lig_idx], apos_all[atom_idx]).min(dim=0).values.to(torch.float32)
        keep = d_atom <= float(shell)
        if not bool(keep.any()):
            continue
        rr = ares_all[atom_idx[keep]]
        dd = d_atom[keep]
        for rv, dv in zip(rr.detach().cpu().tolist(), dd.detach().cpu().tolist()):
            r_int = int(rv)
            d_val = float(dv)
            if r_int < 0:
                continue
            if r_int not in best_dist or d_val < best_dist[r_int] or source_map.get(r_int, 3) == 4:
                best_dist[r_int] = d_val
                if source_map.get(r_int, 3) != 2:
                    source_map[r_int] = 3

    if p_res is not None and torch.is_tensor(p_res) and p_res.numel() > 0 and int(prior_topk) > 0 and res_batch is not None and res_batch.numel() == int(p_res.numel()):
        rb = res_batch.to(device=device, dtype=torch.long).view(-1)
        prior = p_res.to(device=device, dtype=torch.float32).view(-1)
        for b in torch.unique(rb).tolist():
            ridx = torch.nonzero(rb == int(b), as_tuple=False).squeeze(-1)
            if int(ridx.numel()) == 0:
                continue
            k = min(int(prior_topk), int(ridx.numel()))
            top = torch.topk(prior[ridx], k=k, largest=True).indices
            for rv in ridx[top].detach().cpu().tolist():
                r_int = int(rv)
                if r_int < 0:
                    continue
                if r_int not in best_dist:
                    best_dist[r_int] = 1.0e5 - float(prior[r_int].detach().cpu().item())
                    source_map[r_int] = 4

    if not best_dist:
        return z, z, zf, stats
    raw_items = sorted(best_dist.items(), key=lambda kv: (kv[1], kv[0]))
    stats["n_broad_res_raw"] = int(len(raw_items))
    cap = int(max_res)
    cap_hit = cap > 0 and len(raw_items) > cap
    if cap_hit:
        # Keep active residues first, then nearest atom-shell/prior residues.
        active_set = {int(r) for r in active.detach().cpu().tolist()}
        active_items = [it for it in raw_items if int(it[0]) in active_set]
        other_items = [it for it in raw_items if int(it[0]) not in active_set]
        raw_items = (active_items + other_items)[:cap]
    if int(min_res) > 0 and len(raw_items) < int(min_res):
        # The caller may fall back to the old path; do not fabricate residues
        # here because a fabricated crop would hide missing atom metadata.
        pass
    res = torch.as_tensor([r for r, _ in raw_items], device=device, dtype=torch.long)
    score = torch.as_tensor([d for _, d in raw_items], device=device, dtype=torch.float32)
    source = torch.as_tensor([source_map.get(int(r), 3) for r, _ in raw_items], device=device, dtype=torch.long)
    if int(res.numel()) > 0:
        order = torch.argsort(res, stable=True)
        res = res[order]
        score = score[order]
        source = source[order]
        finite_score = score[torch.isfinite(score) & (score < 1.0e4)]
        if int(finite_score.numel()) > 0:
            stats["broad_res_min_dist_mean"] = float(finite_score.mean().detach().cpu().item())
            q_idx = min(int(finite_score.numel()) - 1, max(0, int(round(0.90 * (int(finite_score.numel()) - 1)))))
            stats["broad_res_min_dist_p90"] = float(torch.sort(finite_score).values[q_idx].detach().cpu().item())
    stats["n_broad_res_final"] = int(res.numel())
    stats["broad_res_cap_hit"] = int(cap_hit)
    stats["n_local_res_active"] = int((source == 2).sum().item())
    stats["n_local_res_center"] = int((source == 3).sum().item())
    stats["n_local_res_rescue"] = int((source == 4).sum().item())
    stats["local_res_source_cap_active"] = int(cap_hit)
    stats["local_res_center_cap_hit"] = int(cap_hit and stats["n_local_res_center"] < stats["n_broad_res_raw"])
    return res, source, score, stats


@torch.no_grad()
def merge_local_residues_with_source_quota(
    *,
    active_res: torch.Tensor,
    center_res: torch.Tensor,
    rescue_res: torch.Tensor,
    center_score: Optional[torch.Tensor],
    rescue_score: Optional[torch.Tensor],
    max_res: int,
    rescue_quota_frac: float = 0.50,
    center_quota_frac: float = 0.35,
    active_keep_all: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Merge active, atom-rescue, and residue-center local residues.

    Source ids are: 2=active, 1=atom-rescue, 0=residue-center.  When capped,
    active residues are prioritized, then rescue and center quotas are filled,
    then remaining slots are filled by the best mixed score.
    """
    device = _infer_device(active_res, center_res, rescue_res)
    z = torch.zeros((0,), device=device, dtype=torch.long)
    stats: dict[str, Any] = {
        "n_local_res_active": 0,
        "n_local_res_center": 0,
        "n_local_res_rescue": 0,
        "local_res_source_cap_active": 0,
        "local_res_rescue_cap_hit": 0,
        "local_res_center_cap_hit": 0,
    }
    def _dedup_with_best_score(
        res_in: torch.Tensor,
        score_in: Optional[torch.Tensor],
        *,
        fallback_offset: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(res_in) or int(res_in.numel()) == 0:
            return z, torch.zeros((0,), device=device, dtype=torch.float32)
        res_flat = res_in.to(device=device, dtype=torch.long).view(-1)
        if torch.is_tensor(score_in) and int(score_in.numel()) == int(res_flat.numel()):
            score_flat = score_in.to(device=device, dtype=torch.float32).view(-1)
        else:
            score_flat = torch.arange(int(res_flat.numel()), device=device, dtype=torch.float32) + float(fallback_offset)
        best: dict[int, float] = {}
        for rv, sv in zip(res_flat.detach().cpu().tolist(), score_flat.detach().cpu().tolist()):
            r = int(rv)
            s = float(sv)
            if r < 0:
                continue
            if r not in best or s < best[r]:
                best[r] = s
        if not best:
            return z, torch.zeros((0,), device=device, dtype=torch.float32)
        items = sorted(best.items(), key=lambda kv: kv[0])
        return (
            torch.as_tensor([r for r, _ in items], device=device, dtype=torch.long),
            torch.as_tensor([s for _, s in items], device=device, dtype=torch.float32),
        )

    active = torch.unique(active_res.to(device=device, dtype=torch.long).view(-1), sorted=True) if torch.is_tensor(active_res) and active_res.numel() > 0 else z
    center, center_score_t = _dedup_with_best_score(center_res, center_score, fallback_offset=1.0e4)
    rescue, rescue_score_t = _dedup_with_best_score(rescue_res, rescue_score, fallback_offset=0.0)

    score_map: dict[tuple[int, int], float] = {}
    if center.numel() > 0:
        for r, s in zip(center.tolist(), center_score_t.detach().cpu().tolist()):
            score_map[(0, int(r))] = float(s)
    if rescue.numel() > 0:
        for r, s in zip(rescue.tolist(), rescue_score_t.detach().cpu().tolist()):
            score_map[(1, int(r))] = float(s)
    for r in active.tolist():
        score_map[(2, int(r))] = -1.0e6

    if int(max_res) <= 0:
        all_res = torch.unique(torch.cat([x for x in (active, rescue, center) if x.numel() > 0], dim=0), sorted=True) if (active.numel() + rescue.numel() + center.numel()) > 0 else z
        src = torch.zeros((int(all_res.numel()),), device=device, dtype=torch.long)
        if all_res.numel() > 0:
            src = torch.where(torch.isin(all_res, rescue), torch.ones_like(src), src)
            src = torch.where(torch.isin(all_res, active), torch.full_like(src, 2), src)
        stats["n_local_res_active"] = int((src == 2).sum().item())
        stats["n_local_res_rescue"] = int((src == 1).sum().item())
        stats["n_local_res_center"] = int((src == 0).sum().item())
        return all_res, src, stats

    selected: list[int] = []
    selected_set: set[int] = set()

    def _add(r: int) -> bool:
        if r in selected_set or len(selected) >= int(max_res):
            return False
        selected.append(r)
        selected_set.add(r)
        return True

    if bool(active_keep_all):
        for r in sorted(active.tolist(), key=lambda rv: score_map.get((2, int(rv)), -1.0e6)):
            _add(int(r))
    remaining = max(int(max_res) - len(selected), 0)
    rescue_quota = min(int(round(float(rescue_quota_frac) * int(max_res))), remaining)
    for r in sorted(rescue.tolist(), key=lambda rv: (score_map.get((1, int(rv)), 1.0e6), int(rv))):
        if rescue_quota <= 0:
            break
        if _add(int(r)):
            rescue_quota -= 1
    remaining = max(int(max_res) - len(selected), 0)
    center_quota = min(int(round(float(center_quota_frac) * int(max_res))), remaining)
    for r in sorted(center.tolist(), key=lambda rv: (score_map.get((0, int(rv)), 1.0e6), int(rv))):
        if center_quota <= 0:
            break
        if _add(int(r)):
            center_quota -= 1

    active_set = set(active.tolist())
    rescue_set = set(rescue.tolist())
    mixed = []
    for r in torch.unique(torch.cat([x for x in (rescue, center, active) if x.numel() > 0], dim=0), sorted=True).tolist() if (active.numel() + rescue.numel() + center.numel()) > 0 else []:
        rv = int(r)
        if rv in selected_set:
            continue
        if rv in active_set:
            src = 2
        elif rv in rescue_set:
            src = 1
        else:
            src = 0
        mixed.append((score_map.get((src, rv), 1.0e6), -src, rv))
    for _, _, rv in sorted(mixed):
        if not _add(int(rv)):
            break

    out = torch.as_tensor(selected, device=device, dtype=torch.long)
    source = torch.zeros((int(out.numel()),), device=device, dtype=torch.long)
    if out.numel() > 0:
        source = torch.where(torch.isin(out, rescue), torch.ones_like(source), source)
        source = torch.where(torch.isin(out, active), torch.full_like(source, 2), source)
        order = torch.argsort(out, stable=True)
        out = out[order]
        source = source[order]
    stats["local_res_source_cap_active"] = int((active.numel() + rescue.numel() + center.numel()) > int(max_res))
    stats["local_res_rescue_cap_hit"] = int(rescue.numel() > int((source == 1).sum().item()))
    stats["local_res_center_cap_hit"] = int(center.numel() > int((source == 0).sum().item()))
    stats["n_local_res_active"] = int((source == 2).sum().item())
    stats["n_local_res_rescue"] = int((source == 1).sum().item())
    stats["n_local_res_center"] = int((source == 0).sum().item())
    return out, source, stats


@torch.no_grad()
def select_local_ligand_atoms(
    atom_batch: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    local_res_index: torch.Tensor,
    res_batch: Optional[torch.Tensor],
    prot_res_pos: Optional[torch.Tensor],
    dist_cutoff: float,
    keep_all_in_batch: bool = False,
) -> torch.Tensor:
    if local_res_index.numel() == 0 or res_batch is None or res_batch.numel() == 0:
        return atom_batch.new_zeros((0,), dtype=torch.long)
    sel_batches = torch.unique(res_batch[local_res_index])
    keep = torch.isin(atom_batch, sel_batches)
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    if bool(keep_all_in_batch):
        return idx
    if idx.numel() == 0 or prot_res_pos is None or prot_res_pos.numel() == 0:
        return idx
    res_pos = prot_res_pos[local_res_index].to(torch.float32)
    lig_pos = lig_atom_pos_t[idx].to(torch.float32)
    d = torch.cdist(lig_pos, res_pos)
    keep_local = d.min(dim=1).values <= float(max(dist_cutoff + 2.0, dist_cutoff))
    filtered = idx[keep_local]
    return filtered if filtered.numel() > 0 else idx


@torch.no_grad()
def select_local_protein_atoms(
    local_res_index: torch.Tensor,
    prot_atom_res_index: Optional[torch.Tensor],
    max_atoms: int,
    *,
    lig_atom_pos_t: Optional[torch.Tensor] = None,
    atom_batch: Optional[torch.Tensor] = None,
    prot_atom_pos: Optional[torch.Tensor] = None,
    prot_atom_batch: Optional[torch.Tensor] = None,
    res_batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if prot_atom_res_index is None or prot_atom_res_index.numel() == 0 or local_res_index.numel() == 0:
        device = local_res_index.device if local_res_index.numel() > 0 else (prot_atom_res_index.device if prot_atom_res_index is not None else 'cpu')
        return torch.zeros((0,), device=device, dtype=torch.long)
    keep = torch.isin(prot_atom_res_index.long(), local_res_index.long())
    idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
    if max_atoms > 0 and idx.numel() > max_atoms:
        if (
            lig_atom_pos_t is not None
            and atom_batch is not None
            and prot_atom_pos is not None
            and idx.numel() > 0
            and int(prot_atom_pos.shape[0]) > int(idx.max().item())
            and lig_atom_pos_t.numel() > 0
            and atom_batch.numel() == lig_atom_pos_t.shape[0]
        ):
            device = idx.device
            ap = prot_atom_pos.to(device=device, dtype=torch.float32)
            lp = lig_atom_pos_t.to(device=device, dtype=torch.float32)
            ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
            if prot_atom_batch is not None and prot_atom_batch.numel() > int(idx.max().item()):
                pb = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
            elif res_batch is not None and prot_atom_res_index.numel() > int(idx.max().item()):
                atom_res_full = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
                rb_all = res_batch.to(device=device, dtype=torch.long).view(-1)
                pb = torch.full_like(atom_res_full, -1)
                valid_ar = (atom_res_full >= 0) & (atom_res_full < int(rb_all.numel()))
                if bool(valid_ar.any()):
                    pb[valid_ar] = rb_all[atom_res_full[valid_ar]]
            else:
                pb = None
            score = torch.full((int(idx.numel()),), 1.0e6, device=device, dtype=torch.float32)
            if pb is not None and pb.numel() > int(idx.max().item()):
                for b in torch.unique(pb[idx]).tolist():
                    am = pb[idx] == int(b)
                    lm = ab == int(b)
                    if bool(am.any()) and bool(lm.any()):
                        loc = torch.nonzero(am, as_tuple=False).squeeze(-1)
                        score[loc] = torch.cdist(ap[idx[loc]], lp[lm]).min(dim=1).values
            else:
                score = torch.cdist(ap[idx], lp).min(dim=1).values
            idx = idx[torch.argsort(score, stable=True)[: int(max_atoms)]]
        else:
            idx = idx[:max_atoms]
    return idx


@torch.no_grad()
def select_broad_local_protein_atoms(
    *,
    local_res_index: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_atom_pos: Optional[torch.Tensor],
    prot_atom_res_index: Optional[torch.Tensor],
    prot_atom_batch: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    atom_shell: float = 10.0,
    max_atoms: int = 1024,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Select protein atoms inside the broad local residue crop by atom distance."""
    device = local_res_index.device if torch.is_tensor(local_res_index) else _infer_device(prot_atom_pos, prot_atom_res_index)
    z = torch.zeros((0,), device=device, dtype=torch.long)
    stats: dict[str, Any] = {
        "n_broad_atoms_raw": 0,
        "n_broad_atoms_final": 0,
        "broad_atom_cap_hit": 0,
    }
    if (
        local_res_index.numel() == 0
        or prot_atom_pos is None
        or prot_atom_res_index is None
        or prot_atom_pos.numel() == 0
        or prot_atom_res_index.numel() != int(prot_atom_pos.shape[0])
        or lig_atom_pos_t.numel() == 0
        or atom_batch is None
        or atom_batch.numel() != int(lig_atom_pos_t.shape[0])
    ):
        return z, stats

    ares = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
    keep_res = torch.isin(ares, local_res_index.to(device=device, dtype=torch.long).view(-1))
    idx_all = torch.nonzero(keep_res, as_tuple=False).squeeze(-1)
    if int(idx_all.numel()) == 0:
        return z, stats

    lpos = lig_atom_pos_t.to(device=device, dtype=torch.float32)
    ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
    apos = prot_atom_pos.to(device=device, dtype=torch.float32)
    if prot_atom_batch is not None and prot_atom_batch.numel() == int(prot_atom_pos.shape[0]):
        pb = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
    elif res_batch is not None and int(ares.numel()) > 0:
        rb = res_batch.to(device=device, dtype=torch.long).view(-1)
        pb = torch.full_like(ares, -1)
        valid = (ares >= 0) & (ares < int(rb.numel()))
        if bool(valid.any()):
            pb[valid] = rb[ares[valid]]
    else:
        pb = torch.zeros_like(ares)

    kept_parts = []
    score_parts = []
    for b in torch.unique(pb[idx_all]).tolist():
        atom_idx = idx_all[pb[idx_all] == int(b)]
        lig_idx = torch.nonzero(ab == int(b), as_tuple=False).squeeze(-1)
        if int(atom_idx.numel()) == 0 or int(lig_idx.numel()) == 0:
            continue
        d = torch.cdist(apos[atom_idx], lpos[lig_idx]).min(dim=1).values.to(torch.float32)
        keep = d <= float(atom_shell)
        if bool(keep.any()):
            kept_parts.append(atom_idx[keep])
            score_parts.append(d[keep])
    if not kept_parts:
        return z, stats
    idx = torch.cat(kept_parts, dim=0)
    score = torch.cat(score_parts, dim=0)
    stats["n_broad_atoms_raw"] = int(idx.numel())
    cap_hit = int(max_atoms) > 0 and int(idx.numel()) > int(max_atoms)
    if cap_hit:
        order = torch.argsort(score, stable=True)[: int(max_atoms)]
        idx = idx[order]
    stats["n_broad_atoms_final"] = int(idx.numel())
    stats["broad_atom_cap_hit"] = int(cap_hit)
    return idx.long(), stats


@torch.no_grad()
def select_local_flex_atoms_and_chi(
    local_res_index: torch.Tensor,
    flex_atom_parent_res_index: Optional[torch.Tensor],
    chi_res_index: Optional[torch.Tensor],
    chi_valid: Optional[torch.Tensor],
    chi_enable_mask: Optional[torch.Tensor],
    max_chi: int,
    *,
    active_res_index: Optional[torch.Tensor] = None,
    max_flex_atoms: int = 0,
    lig_atom_pos_t: Optional[torch.Tensor] = None,
    atom_batch: Optional[torch.Tensor] = None,
    prot_res_pos: Optional[torch.Tensor] = None,
    res_batch: Optional[torch.Tensor] = None,
    respect_chi_enable_mask: bool = True,
    res_distance_override_index: Optional[torch.Tensor] = None,
    res_distance_override: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, bool, int]:
    """Select active chi torsions and their movable atoms.

    ``local_res_index`` is the bounded *context* residue set.  It must not be
    used to pull every flex atom belonging to every context residue.  Flex atoms
    are tied to the actual active chi residues, i.e. the current-pose action set.
    """
    device = _infer_device(local_res_index, active_res_index, flex_atom_parent_res_index, chi_res_index)
    z = torch.zeros((0,), device=device, dtype=torch.long)
    if local_res_index.numel() == 0 and (active_res_index is None or active_res_index.numel() == 0):
        return z, z, False, 0

    action_res = active_res_index.to(device=device, dtype=torch.long).view(-1) if torch.is_tensor(active_res_index) else local_res_index.to(device=device, dtype=torch.long).view(-1)
    action_res = torch.unique(action_res, sorted=True) if action_res.numel() > 0 else z
    if action_res.numel() == 0:
        return z, z, False, 0

    if chi_res_index is None or chi_res_index.numel() == 0:
        local_chi = z
    else:
        chi_res = chi_res_index.to(device=device, dtype=torch.long).view(-1)
        keep_c = torch.isin(chi_res, action_res)
        if chi_valid is not None and chi_valid.numel() == chi_res_index.numel():
            keep_c = keep_c & chi_valid.to(device=device).bool().view(-1)
        if bool(respect_chi_enable_mask) and chi_enable_mask is not None and chi_enable_mask.numel() == chi_res_index.numel():
            # Strict current-pose action set: a present all-zero mask means no
            # forward-visible chi.  Do not silently broaden to context residues.
            keep_c = keep_c & chi_enable_mask.to(device=device).bool().view(-1)
        local_chi = torch.nonzero(keep_c, as_tuple=False).squeeze(-1)
        if max_chi > 0 and local_chi.numel() > max_chi:
            if lig_atom_pos_t is not None and atom_batch is not None and prot_res_pos is not None and res_batch is not None:
                chi_parent = chi_res[local_chi]
                d_override = _lookup_residue_distance_override(
                    chi_parent,
                    override_res_index=res_distance_override_index,
                    override_dist=res_distance_override,
                )
                d_center = _residue_min_dist_to_current_ligand(
                    chi_parent,
                    lig_atom_pos_t=lig_atom_pos_t,
                    atom_batch=atom_batch,
                    prot_res_pos=prot_res_pos,
                    res_batch=res_batch,
                )
                d = torch.where(d_override < 1.0e5, d_override, d_center)
                order = torch.argsort(d, stable=True)[: int(max_chi)]
                local_chi = local_chi[order]
            else:
                local_chi = local_chi[: int(max_chi)]

    if local_chi.numel() == 0:
        # No active chi => no movable flex atoms.  Context atoms may still be
        # selected separately through local_prot_atom_index.
        return z, z, False, 0

    active_chi_res = torch.unique(chi_res_index.to(device=device, dtype=torch.long).view(-1)[local_chi], sorted=True)
    if flex_atom_parent_res_index is None or flex_atom_parent_res_index.numel() == 0:
        local_flex = z
    else:
        parent = flex_atom_parent_res_index.to(device=device, dtype=torch.long).view(-1)
        keep_f = torch.isin(parent, active_chi_res)
        local_flex = torch.nonzero(keep_f, as_tuple=False).squeeze(-1)

    before = int(local_flex.numel())
    clipped = False
    if max_flex_atoms > 0 and local_flex.numel() > max_flex_atoms:
        if lig_atom_pos_t is not None and atom_batch is not None:
            local_flex, clipped = _limit_flex_atoms_by_parent_distance(
                local_flex,
                flex_atom_parent_res_index=flex_atom_parent_res_index,
                max_flex_atoms=int(max_flex_atoms),
                lig_atom_pos_t=lig_atom_pos_t,
                atom_batch=atom_batch,
                prot_res_pos=prot_res_pos,
                res_batch=res_batch,
                res_distance_override_index=res_distance_override_index,
                res_distance_override=res_distance_override,
            )
        else:
            local_flex = local_flex[: int(max_flex_atoms)]
            clipped = True
    return local_flex.long(), local_chi.long(), bool(clipped), before

@torch.no_grad()
def select_local_inter_pairs(
    local_res_index: torch.Tensor,
    inter_pair_res_index: Optional[torch.Tensor],
) -> torch.Tensor:
    if inter_pair_res_index is None or inter_pair_res_index.numel() == 0 or local_res_index.numel() == 0:
        device = local_res_index.device if local_res_index.numel() > 0 else (
            inter_pair_res_index.device if inter_pair_res_index is not None else 'cpu'
        )
        return torch.zeros((0,), device=device, dtype=torch.long)
    keep = torch.isin(inter_pair_res_index.long(), local_res_index.long())
    return torch.nonzero(keep, as_tuple=False).squeeze(-1)


@torch.no_grad()
def select_local_inter_instances(
    local_res_index: torch.Tensor,
    inter_inst_res_index: Optional[torch.Tensor],
) -> torch.Tensor:
    if inter_inst_res_index is None or inter_inst_res_index.numel() == 0 or local_res_index.numel() == 0:
        device = local_res_index.device if local_res_index.numel() > 0 else (
            inter_inst_res_index.device if inter_inst_res_index is not None else 'cpu'
        )
        return torch.zeros((0,), device=device, dtype=torch.long)
    keep = torch.isin(inter_inst_res_index.long(), local_res_index.long())
    return torch.nonzero(keep, as_tuple=False).squeeze(-1)


@torch.no_grad()
def build_broad_interaction_candidates(
    *,
    local_lig_atom_index: torch.Tensor,
    local_res_index: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    prot_atom_pos: Optional[torch.Tensor],
    prot_atom_res_index: Optional[torch.Tensor],
    prot_atom_batch: Optional[torch.Tensor],
    pair_shell: float = 12.0,
    max_pairs_total: int = 1024,
    per_lig_atom_min_k: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Build broad ligand-atom x residue candidate pairs with memory caps.

    Raw candidates are all current local ligand atoms crossed with all broad
    local residues in the same complex.  The cap is distance-prioritized and
    per-ligand balanced; it is a memory guard rather than a semantic selector.
    """
    device = lig_atom_pos_t.device
    z = torch.zeros((0,), device=device, dtype=torch.long)
    empty_stats = {
        "n_candidate_res_center": 0,
        "n_candidate_atom_nearest": 0,
        "n_candidate_broad": 0,
        "n_candidate_before_cap": 0,
        "n_candidate_after_cap": 0,
        "inter_candidate_atom_branch_active": 0,
        "inter_candidate_balanced_cap_active": 0,
        "n_broad_candidate_pair_raw": 0,
        "n_broad_candidate_pair_final": 0,
        "broad_candidate_pair_cap_hit": 0,
        "raw_lig": z,
        "raw_res": z,
        "raw_source": z,
        "before_cap_lig": z,
        "before_cap_res": z,
        "before_cap_source": z,
    }
    if local_lig_atom_index.numel() == 0 or local_res_index.numel() == 0 or res_batch is None or res_batch.numel() == 0:
        return z, z, z, empty_stats

    atom_res_all = None
    atom_batch_all = None
    atom_branch_valid = (
        prot_atom_pos is not None
        and prot_atom_res_index is not None
        and prot_atom_pos.numel() > 0
        and prot_atom_res_index.numel() == int(prot_atom_pos.shape[0])
    )
    if atom_branch_valid:
        atom_res_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1)
        if prot_atom_batch is not None and prot_atom_batch.numel() == int(prot_atom_pos.shape[0]):
            atom_batch_all = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
        else:
            rb_all = res_batch.to(device=device, dtype=torch.long).view(-1)
            atom_batch_all = torch.full_like(atom_res_all, -1)
            valid = (atom_res_all >= 0) & (atom_res_all < int(rb_all.numel()))
            if bool(valid.any()):
                atom_batch_all[valid] = rb_all[atom_res_all[valid]]

    raw_lig_parts = []
    raw_res_parts = []
    raw_score_parts = []
    ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
    rb = res_batch.to(device=device, dtype=torch.long).view(-1)
    lpos_all = lig_atom_pos_t.to(device=device, dtype=torch.float32)
    ppos = prot_res_pos.to(device=device, dtype=torch.float32) if prot_res_pos is not None and prot_res_pos.numel() > 0 else None
    for b in torch.unique(rb[local_res_index.long()]).tolist():
        lig_idx = local_lig_atom_index[ab[local_lig_atom_index.long()] == int(b)].long()
        res_idx = local_res_index[rb[local_res_index.long()] == int(b)].long()
        if int(lig_idx.numel()) == 0 or int(res_idx.numel()) == 0:
            continue
        n_l = int(lig_idx.numel())
        n_r = int(res_idx.numel())
        score = torch.full((n_l, n_r), 1.0e6, device=device, dtype=torch.float32)
        if atom_branch_valid and atom_res_all is not None and atom_batch_all is not None:
            atom_keep = torch.isin(atom_res_all, res_idx) & (atom_batch_all == int(b))
            atom_idx = torch.nonzero(atom_keep, as_tuple=False).squeeze(-1)
            if int(atom_idx.numel()) > 0:
                d_atom = torch.cdist(lpos_all[lig_idx], prot_atom_pos.to(device=device, dtype=torch.float32)[atom_idx])
                ares = atom_res_all[atom_idx]
                for jj, rv in enumerate(res_idx.tolist()):
                    am = ares == int(rv)
                    if bool(am.any()):
                        score[:, jj] = d_atom[:, am].min(dim=1).values
        if bool((score >= 1.0e5).all()) and ppos is not None:
            score = torch.cdist(lpos_all[lig_idx], ppos[res_idx]).to(torch.float32)
        li_grid = lig_idx.view(-1, 1).expand(n_l, n_r).reshape(-1)
        ri_grid = res_idx.view(1, -1).expand(n_l, n_r).reshape(-1)
        sc = score.reshape(-1)
        if float(pair_shell) > 0:
            keep = sc <= float(pair_shell)
            # Keep at least nearest residues per ligand even when shell is sparse.
            if int(per_lig_atom_min_k) > 0:
                keep2 = torch.zeros_like(keep)
                for ii in range(n_l):
                    row = score[ii]
                    k = min(int(per_lig_atom_min_k), int(row.numel()))
                    top = torch.topk(row, k=k, largest=False).indices
                    keep2[ii * n_r + top] = True
                keep = keep | keep2
            li_grid = li_grid[keep]
            ri_grid = ri_grid[keep]
            sc = sc[keep]
        if int(li_grid.numel()) > 0:
            raw_lig_parts.append(li_grid)
            raw_res_parts.append(ri_grid)
            raw_score_parts.append(sc)

    if not raw_lig_parts:
        return z, z, z, empty_stats
    lig = torch.cat(raw_lig_parts, dim=0)
    res = torch.cat(raw_res_parts, dim=0)
    score = torch.cat(raw_score_parts, dim=0)
    source = torch.full((int(lig.numel()),), 3, device=device, dtype=torch.long)
    order = torch.argsort(score, stable=True)
    lig = lig[order]
    res = res[order]
    source = source[order]
    score = score[order]
    seen: set[tuple[int, int]] = set()
    kept_lig: list[int] = []
    kept_res: list[int] = []
    kept_score: list[float] = []
    for ll, rr, ss in zip(lig.detach().cpu().tolist(), res.detach().cpu().tolist(), score.detach().cpu().tolist()):
        key = (int(ll), int(rr))
        if key in seen:
            continue
        seen.add(key)
        kept_lig.append(key[0])
        kept_res.append(key[1])
        kept_score.append(float(ss))
    if not kept_lig:
        return z, z, z, empty_stats

    before_cap_lig = torch.as_tensor(kept_lig, device=device, dtype=torch.long)
    before_cap_res = torch.as_tensor(kept_res, device=device, dtype=torch.long)
    before_cap_source = torch.full((int(before_cap_lig.numel()),), 3, device=device, dtype=torch.long)
    cap = int(max_pairs_total)
    selected: list[int] = list(range(len(kept_lig)))
    cap_hit = cap > 0 and len(selected) > cap
    balanced_active = False
    if cap_hit:
        balanced_active = True
        selected = []
        selected_set: set[int] = set()
        per_lig_count: dict[int, int] = {}

        def _add(i: int) -> bool:
            if i in selected_set or len(selected) >= cap:
                return False
            selected.append(i)
            selected_set.add(i)
            per_lig_count[kept_lig[i]] = per_lig_count.get(kept_lig[i], 0) + 1
            return True

        min_k = max(0, int(per_lig_atom_min_k))
        if min_k > 0:
            for i in range(len(kept_lig)):
                if per_lig_count.get(kept_lig[i], 0) < min_k:
                    _add(i)
                if len(selected) >= cap:
                    break
        for i in range(len(kept_lig)):
            _add(i)
            if len(selected) >= cap:
                break

    out_lig = torch.as_tensor([kept_lig[i] for i in selected], device=device, dtype=torch.long)
    out_res = torch.as_tensor([kept_res[i] for i in selected], device=device, dtype=torch.long)
    out_src = torch.full((int(out_lig.numel()),), 3, device=device, dtype=torch.long)
    stats = {
        **empty_stats,
        "n_candidate_broad": int(out_lig.numel()),
        "n_candidate_before_cap": int(len(kept_lig)),
        "n_candidate_after_cap": int(out_lig.numel()),
        "inter_candidate_balanced_cap_active": int(balanced_active),
        "n_broad_candidate_pair_raw": int(len(kept_lig)),
        "n_broad_candidate_pair_final": int(out_lig.numel()),
        "broad_candidate_pair_cap_hit": int(cap_hit),
        "raw_lig": before_cap_lig.detach().clone(),
        "raw_res": before_cap_res.detach().clone(),
        "raw_source": before_cap_source.detach().clone(),
        "before_cap_lig": before_cap_lig,
        "before_cap_res": before_cap_res,
        "before_cap_source": before_cap_source,
    }
    return out_lig, out_res, out_src, stats


@torch.no_grad()
def build_local_interaction_candidates(
    *,
    local_lig_atom_index: torch.Tensor,
    local_res_index: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    prot_atom_pos: Optional[torch.Tensor] = None,
    prot_atom_res_index: Optional[torch.Tensor] = None,
    prot_atom_batch: Optional[torch.Tensor] = None,
    inter_pair_lig_atom_index: Optional[torch.Tensor] = None,
    inter_pair_res_index: Optional[torch.Tensor] = None,
    local_inter_pair_index: Optional[torch.Tensor] = None,
    allow_label_interaction_forward: bool = False,
    dist_cutoff: float = 7.5,
    topk_per_lig: int = 6,
    max_pairs_total: int = 512,
    res_center_branch_enable: bool = True,
    atom_branch_enable: bool = True,
    atom_topk_per_lig: int = 16,
    atom_dist_cutoff: float = 6.0,
    atom_max_res_per_lig: int = 12,
    balanced_cap_enable: bool = True,
    per_lig_atom_min_k: int = 4,
    source_quota_res_center: float = 0.35,
    source_quota_atom: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    device = lig_atom_pos_t.device
    empty_stats = {
        "n_candidate_res_center": 0,
        "n_candidate_atom_nearest": 0,
        "n_candidate_before_cap": 0,
        "n_candidate_after_cap": 0,
        "inter_candidate_atom_branch_active": 0,
        "inter_candidate_balanced_cap_active": 0,
        "raw_lig": torch.zeros((0,), device=device, dtype=torch.long),
        "raw_res": torch.zeros((0,), device=device, dtype=torch.long),
        "raw_source": torch.zeros((0,), device=device, dtype=torch.long),
        "before_cap_lig": torch.zeros((0,), device=device, dtype=torch.long),
        "before_cap_res": torch.zeros((0,), device=device, dtype=torch.long),
        "before_cap_source": torch.zeros((0,), device=device, dtype=torch.long),
    }
    if local_lig_atom_index.numel() == 0 or local_res_index.numel() == 0 or prot_res_pos is None or res_batch is None:
        z = torch.zeros((0,), device=device, dtype=torch.long)
        return z, z, z, empty_stats

    cand_lig = []
    cand_res = []
    cand_score = []
    cand_source = []
    B = int(atom_batch.max().item()) + 1 if atom_batch.numel() > 0 else 0
    atom_branch_valid = (
        bool(atom_branch_enable)
        and prot_atom_pos is not None
        and prot_atom_res_index is not None
        and prot_atom_pos.numel() > 0
        and prot_atom_res_index.numel() == int(prot_atom_pos.shape[0])
    )
    atom_res_all = prot_atom_res_index.to(device=device, dtype=torch.long).view(-1) if atom_branch_valid else None
    atom_batch_all = None
    if atom_branch_valid:
        if prot_atom_batch is not None and prot_atom_batch.numel() == int(prot_atom_pos.shape[0]):
            atom_batch_all = prot_atom_batch.to(device=device, dtype=torch.long).view(-1)
        elif res_batch is not None and atom_res_all.numel() > 0:
            rb_all = res_batch.to(device=device, dtype=torch.long).view(-1)
            atom_batch_all = torch.full_like(atom_res_all, -1)
            valid_ar = (atom_res_all >= 0) & (atom_res_all < int(rb_all.numel()))
            if bool(valid_ar.any()):
                atom_batch_all[valid_ar] = rb_all[atom_res_all[valid_ar]]

    for b in range(B):
        lig_mask = atom_batch[local_lig_atom_index].long() == b
        res_mask = res_batch[local_res_index].long() == b
        if not bool(lig_mask.any()) or not bool(res_mask.any()):
            continue
        lig_idx = local_lig_atom_index[lig_mask].long()
        res_idx = local_res_index[res_mask].long()
        lpos = lig_atom_pos_t[lig_idx].to(torch.float32)
        if bool(res_center_branch_enable):
            rpos = prot_res_pos[res_idx].to(torch.float32)
            d = torch.cdist(lpos, rpos)
            if int(topk_per_lig) > 0:
                k = min(int(topk_per_lig), int(res_idx.numel()))
                top = torch.topk(d, k=k, largest=False).indices
                for ii in range(int(lig_idx.numel())):
                    cand_lig.append(lig_idx[ii].repeat(k))
                    cand_res.append(res_idx[top[ii]])
                    cand_score.append(d[ii, top[ii]].to(torch.float32))
                    cand_source.append(torch.zeros((k,), device=device, dtype=torch.long))
            keep = d <= float(dist_cutoff)
            if bool(keep.any()):
                ij = torch.nonzero(keep, as_tuple=False)
                cand_lig.append(lig_idx[ij[:, 0]])
                cand_res.append(res_idx[ij[:, 1]])
                cand_score.append(d[ij[:, 0], ij[:, 1]].to(torch.float32))
                cand_source.append(torch.zeros((int(ij.shape[0]),), device=device, dtype=torch.long))

        if atom_branch_valid and atom_batch_all is not None:
            atom_keep = torch.isin(atom_res_all, res_idx) & (atom_batch_all == int(b))
            atom_idx = torch.nonzero(atom_keep, as_tuple=False).squeeze(-1)
            if atom_idx.numel() > 0:
                apos = prot_atom_pos.to(device=device, dtype=torch.float32)[atom_idx]
                ares = atom_res_all[atom_idx]
                da = torch.cdist(lpos, apos)
                atom_candidates_l = []
                atom_candidates_r = []
                atom_candidates_s = []
                for ii in range(int(lig_idx.numel())):
                    row_l = []
                    row_r = []
                    row_s = []
                    if int(atom_topk_per_lig) > 0:
                        k = min(int(atom_topk_per_lig), int(atom_idx.numel()))
                        top = torch.topk(da[ii], k=k, largest=False).indices
                        row_l.append(lig_idx[ii].repeat(k))
                        row_r.append(ares[top])
                        row_s.append(da[ii, top].to(torch.float32))
                    keep_a = da[ii] <= float(atom_dist_cutoff)
                    if bool(keep_a.any()):
                        ai = torch.nonzero(keep_a, as_tuple=False).squeeze(-1)
                        row_l.append(lig_idx[ii].repeat(int(ai.numel())))
                        row_r.append(ares[ai])
                        row_s.append(da[ii, ai].to(torch.float32))
                    if not row_l:
                        continue
                    rl = torch.cat(row_l, dim=0)
                    rr = torch.cat(row_r, dim=0)
                    rs = torch.cat(row_s, dim=0)
                    order_i = torch.argsort(rs, stable=True)
                    rl = rl[order_i]
                    rr = rr[order_i]
                    rs = rs[order_i]
                    seen_res = set()
                    keep_pos = []
                    for jj, rv in enumerate(rr.tolist()):
                        rv_i = int(rv)
                        if rv_i in seen_res:
                            continue
                        seen_res.add(rv_i)
                        keep_pos.append(jj)
                        if int(atom_max_res_per_lig) > 0 and len(keep_pos) >= int(atom_max_res_per_lig):
                            break
                    if keep_pos:
                        kp = torch.as_tensor(keep_pos, device=device, dtype=torch.long)
                        atom_candidates_l.append(rl[kp])
                        atom_candidates_r.append(rr[kp])
                        atom_candidates_s.append(rs[kp])
                if atom_candidates_l:
                    al = torch.cat(atom_candidates_l, dim=0)
                    ar = torch.cat(atom_candidates_r, dim=0)
                    asc = torch.cat(atom_candidates_s, dim=0)
                    cand_lig.append(al)
                    cand_res.append(ar)
                    cand_score.append(asc - 0.25)
                    cand_source.append(torch.ones((int(al.numel()),), device=device, dtype=torch.long))

    # Legacy-only: force-including GT positive pairs makes the forward candidate
    # set label-conditioned. Keep disabled for blind docking training.
    if bool(allow_label_interaction_forward) and local_inter_pair_index is not None and local_inter_pair_index.numel() > 0 and inter_pair_lig_atom_index is not None and inter_pair_res_index is not None:
        pidx = local_inter_pair_index.long()
        cand_lig.append(inter_pair_lig_atom_index[pidx].long())
        cand_res.append(inter_pair_res_index[pidx].long())
        cand_score.append(torch.full((int(pidx.numel()),), -1.0, device=device, dtype=torch.float32))
        cand_source.append(torch.full((int(pidx.numel()),), 2, device=device, dtype=torch.long))

    if not cand_lig:
        z = torch.zeros((0,), device=device, dtype=torch.long)
        return z, z, z, empty_stats

    lig = torch.cat(cand_lig, dim=0)
    res = torch.cat(cand_res, dim=0)
    score = torch.cat(cand_score, dim=0)
    source = torch.cat(cand_source, dim=0)
    raw_lig = lig.detach().clone()
    raw_res = res.detach().clone()
    raw_source = source.detach().clone()
    priority = score - 0.20 * (source == 1).to(score.dtype) - 2.0 * (source == 2).to(score.dtype)
    order = torch.argsort(priority, dim=0, stable=True)
    lig = lig[order]
    res = res[order]
    source = source[order]
    seen = set()
    kept_lig = []
    kept_res = []
    kept_source = []
    for ll, rr, ss in zip(lig.tolist(), res.tolist(), source.tolist()):
        key = (int(ll), int(rr))
        if key in seen:
            continue
        seen.add(key)
        kept_lig.append(key[0])
        kept_res.append(key[1])
        kept_source.append(int(ss))
    if len(kept_lig) == 0:
        z = torch.zeros((0,), device=device, dtype=torch.long)
        return z, z, z, empty_stats

    before_cap_lig = torch.as_tensor(kept_lig, device=device, dtype=torch.long)
    before_cap_res = torch.as_tensor(kept_res, device=device, dtype=torch.long)
    before_cap_source = torch.as_tensor(kept_source, device=device, dtype=torch.long)
    cap = int(max_pairs_total)
    selected_idx = list(range(len(kept_lig)))
    balanced_active = bool(balanced_cap_enable and cap > 0 and len(selected_idx) > cap)
    if cap > 0 and len(selected_idx) > cap:
        if not bool(balanced_cap_enable):
            selected_idx = selected_idx[:cap]
        else:
            selected = []
            selected_set = set()
            per_lig_count: dict[int, int] = {}

            def _add(i: int) -> bool:
                if i in selected_set or len(selected) >= cap:
                    return False
                selected.append(i)
                selected_set.add(i)
                per_lig_count[kept_lig[i]] = per_lig_count.get(kept_lig[i], 0) + 1
                return True

            min_k = max(0, int(per_lig_atom_min_k))
            if min_k > 0:
                for i in range(len(kept_lig)):
                    if per_lig_count.get(kept_lig[i], 0) < min_k:
                        _add(i)
                    if len(selected) >= cap:
                        break

            def _source_count(src: int) -> int:
                return sum(1 for i in selected if kept_source[i] == src)

            quota_atom = max(0, int(round(float(source_quota_atom) * cap)))
            quota_res = max(0, int(round(float(source_quota_res_center) * cap)))
            for src, quota in ((1, quota_atom), (0, quota_res)):
                if quota <= 0:
                    continue
                for i in range(len(kept_lig)):
                    if kept_source[i] == src and _source_count(src) < quota:
                        _add(i)
                    if len(selected) >= cap or _source_count(src) >= quota:
                        break

            for i in range(len(kept_lig)):
                _add(i)
                if len(selected) >= cap:
                    break
            selected_idx = selected[:cap]

    out_lig = torch.as_tensor([kept_lig[i] for i in selected_idx], device=device, dtype=torch.long)
    out_res = torch.as_tensor([kept_res[i] for i in selected_idx], device=device, dtype=torch.long)
    out_src = torch.as_tensor([kept_source[i] for i in selected_idx], device=device, dtype=torch.long)
    stats = {
        "n_candidate_res_center": int((out_src == 0).sum().item()),
        "n_candidate_atom_nearest": int((out_src == 1).sum().item()),
        "n_candidate_before_cap": int(len(kept_lig)),
        "n_candidate_after_cap": int(out_lig.numel()),
        "inter_candidate_atom_branch_active": int(atom_branch_valid),
        "inter_candidate_balanced_cap_active": int(balanced_active),
        "raw_lig": raw_lig,
        "raw_res": raw_res,
        "raw_source": raw_source,
        "before_cap_lig": before_cap_lig,
        "before_cap_res": before_cap_res,
        "before_cap_source": before_cap_source,
    }
    return (
        out_lig,
        out_res,
        out_src,
        stats,
    )


@torch.no_grad()
def build_local_residue_conditions(
    *,
    local_res_index: torch.Tensor,
    p_res: Optional[torch.Tensor],
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    inter_pair_res_index: Optional[torch.Tensor],
    inter_inst_res_index: Optional[torch.Tensor],
    inter_inst_type_id: Optional[torch.Tensor],
    chi_res_index: Optional[torch.Tensor],
    chi_valid: Optional[torch.Tensor],
    chi_core_mask: Optional[torch.Tensor],
    chi_outer_mask: Optional[torch.Tensor],
    dist_cutoff: float,
    allow_label_interaction_forward: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = lig_atom_pos_t.device
    n = int(local_res_index.numel())
    z = torch.zeros((n,), device=device, dtype=torch.float32)
    if n == 0:
        return z, z, z, z, z, z, z

    pocket = z.clone()
    if p_res is not None and p_res.numel() > 0:
        pocket = p_res[local_res_index.long()].to(device=device, dtype=torch.float32)

    dmin = torch.full((n,), float(max(dist_cutoff + 2.0, 10.0)), device=device, dtype=torch.float32)
    contact = torch.zeros((n,), device=device, dtype=torch.float32)
    if prot_res_pos is not None and prot_res_pos.numel() > 0 and res_batch is not None and res_batch.numel() > 0:
        for b in torch.unique(res_batch[local_res_index.long()]).tolist():
            rm = (res_batch[local_res_index.long()].long() == int(b))
            lm = (atom_batch.long() == int(b))
            if not bool(rm.any()) or not bool(lm.any()):
                continue
            ridx_local = torch.nonzero(rm, as_tuple=False).squeeze(-1)
            ridx = local_res_index[ridx_local].long()
            lpos = lig_atom_pos_t[lm].to(torch.float32)
            rpos = prot_res_pos[ridx].to(torch.float32)
            d = torch.cdist(rpos, lpos)
            d_b = d.min(dim=1).values
            dmin[ridx_local] = d_b
            risk_cut = float(max(dist_cutoff + 1.5, dist_cutoff * 1.15))
            cnt = (d <= risk_cut).to(torch.float32).sum(dim=1)
            if bool((cnt > 0).any()):
                cnt = cnt / cnt.max().clamp_min(1.0)
            contact[ridx_local] = cnt

    inter = torch.zeros((n,), device=device, dtype=torch.float32)
    res2slot = {int(r): int(i) for i, r in enumerate(local_res_index.tolist())}
    if bool(allow_label_interaction_forward) and inter_inst_res_index is not None and inter_inst_res_index.numel() > 0 and inter_inst_type_id is not None and inter_inst_type_id.numel() == inter_inst_res_index.numel():
        inst_res = inter_inst_res_index.long().to(device)
        inst_tid = inter_inst_type_id.long().to(device).clamp_min(0)
        keep = torch.isin(inst_res, local_res_index.long())
        if bool(keep.any()):
            inst_res = inst_res[keep]
            inst_tid = inst_tid[keep]
            w_type = _type_prior_weights(device, int(inst_tid.max().item()) + 1 if inst_tid.numel() > 0 else 0)
            inst_w = w_type[inst_tid.clamp_max(max(int(w_type.numel()) - 1, 0))] if int(w_type.numel()) > 0 else torch.ones_like(inst_tid, dtype=torch.float32)
            uniq, inv = torch.unique(inst_res, return_inverse=True)
            pooled = torch.zeros((int(uniq.shape[0]),), device=device, dtype=torch.float32)
            pooled.index_add_(0, inv, inst_w.to(torch.float32))
            if bool((pooled > 0).any()):
                pooled = pooled / pooled.max().clamp_min(1.0)
            for rr, ww in zip(uniq.tolist(), pooled.tolist()):
                j = res2slot.get(int(rr), None)
                if j is not None:
                    inter[j] = float(ww)
    elif bool(allow_label_interaction_forward) and inter_pair_res_index is not None and inter_pair_res_index.numel() > 0:
        pr = inter_pair_res_index.long().to(device)
        keep = torch.isin(pr, local_res_index.long())
        if bool(keep.any()):
            pr = pr[keep]
            uniq, counts = torch.unique(pr, return_counts=True)
            counts = counts.to(torch.float32)
            counts = counts / counts.max().clamp_min(1.0)
            for rr, cc in zip(uniq.tolist(), counts.tolist()):
                j = res2slot.get(int(rr), None)
                if j is not None:
                    inter[j] = float(cc)

    chi_count = torch.zeros((n,), device=device, dtype=torch.float32)
    core = torch.zeros((n,), device=device, dtype=torch.float32)
    outer = torch.zeros((n,), device=device, dtype=torch.float32)
    if chi_res_index is not None and chi_res_index.numel() > 0:
        chi_res = chi_res_index.long().to(device)
        keep = torch.isin(chi_res, local_res_index.long())
        if chi_valid is not None and chi_valid.numel() == chi_res_index.numel():
            keep = keep & chi_valid.to(device=device).bool()
        if bool(keep.any()):
            chi_res = chi_res[keep]
            uniq, counts = torch.unique(chi_res, return_counts=True)
            counts = counts.to(torch.float32).clamp_max(4.0) / 4.0
            for rr, cc in zip(uniq.tolist(), counts.tolist()):
                j = res2slot.get(int(rr), None)
                if j is not None:
                    chi_count[j] = float(cc)
            if chi_core_mask is not None and chi_core_mask.numel() == chi_res_index.numel():
                core_res = chi_res_index[(torch.isin(chi_res_index.long().to(device), local_res_index.long()) & chi_core_mask.to(device=device).bool() & (chi_valid.to(device=device).bool() if chi_valid is not None and chi_valid.numel() == chi_res_index.numel() else torch.ones_like(chi_res_index, dtype=torch.bool, device=device)))].long().to(device)
                if core_res.numel() > 0:
                    for rr in torch.unique(core_res).tolist():
                        j = res2slot.get(int(rr), None)
                        if j is not None:
                            core[j] = 1.0
            if chi_outer_mask is not None and chi_outer_mask.numel() == chi_res_index.numel():
                outer_res = chi_res_index[(torch.isin(chi_res_index.long().to(device), local_res_index.long()) & chi_outer_mask.to(device=device).bool() & (chi_valid.to(device=device).bool() if chi_valid is not None and chi_valid.numel() == chi_res_index.numel() else torch.ones_like(chi_res_index, dtype=torch.bool, device=device)))].long().to(device)
                if outer_res.numel() > 0:
                    for rr in torch.unique(outer_res).tolist():
                        j = res2slot.get(int(rr), None)
                        if j is not None:
                            outer[j] = 1.0

    return pocket, dmin, contact, inter, chi_count, core, outer


@torch.no_grad()
def build_local_residue_physchem(
    *,
    local_res_index: torch.Tensor,
    local_lig_atom_index: torch.Tensor,
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    res_batch: Optional[torch.Tensor],
    sidecar_lig_vdw_radius: Optional[torch.Tensor],
    sidecar_lig_partial_charge: Optional[torch.Tensor],
    sidecar_lig_vdw_epsilon: Optional[torch.Tensor],
    sidecar_lig_is_hbond_donor: Optional[torch.Tensor],
    sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor],
    sidecar_lig_is_aromatic: Optional[torch.Tensor],
    sidecar_lig_is_hydrophobe: Optional[torch.Tensor],
    sidecar_prot_site_pos: Optional[torch.Tensor],
    sidecar_prot_site_dir: Optional[torch.Tensor],
    sidecar_prot_site_type: Optional[torch.Tensor],
    sidecar_prot_site_charge: Optional[torch.Tensor],
    sidecar_prot_site_vdw_radius: Optional[torch.Tensor],
    sidecar_prot_site_vdw_epsilon: Optional[torch.Tensor],
    sidecar_prot_site_valid: Optional[torch.Tensor],
    sidecar_site2res_index: Optional[torch.Tensor],
    prot_site_batch: Optional[torch.Tensor],
    hb_sigma: float = 2.2,
    aro_sigma: float = 3.0,
    hyd_sigma: float = 3.5,
    steric_temp: float = 0.35,
    dir_cos_margin: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = lig_atom_pos_t.device
    n = int(local_res_index.numel())
    feat = torch.zeros((n, 8), device=device, dtype=torch.float32)
    force_vec = torch.zeros((n, 3), device=device, dtype=torch.float32)
    if n == 0:
        return feat, force_vec
    req = [
        sidecar_prot_site_pos, sidecar_prot_site_type, sidecar_site2res_index, prot_site_batch,
        sidecar_lig_vdw_radius, sidecar_lig_partial_charge, sidecar_lig_is_hbond_donor,
        sidecar_lig_is_hbond_acceptor, sidecar_lig_is_aromatic, sidecar_lig_is_hydrophobe,
        sidecar_prot_site_charge, sidecar_prot_site_vdw_radius, sidecar_prot_site_valid,
    ]
    if any(x is None or (torch.is_tensor(x) and x.numel() == 0) for x in req):
        return feat, force_vec

    lig_vdw = sidecar_lig_vdw_radius.to(device=device, dtype=torch.float32).view(-1)
    lig_q = sidecar_lig_partial_charge.to(device=device, dtype=torch.float32).view(-1)
    lig_eps = sidecar_lig_vdw_epsilon.to(device=device, dtype=torch.float32).view(-1) if torch.is_tensor(sidecar_lig_vdw_epsilon) and sidecar_lig_vdw_epsilon.numel() == lig_vdw.numel() else torch.zeros_like(lig_vdw)
    lig_d = sidecar_lig_is_hbond_donor.to(device=device, dtype=torch.float32).view(-1)
    lig_a = sidecar_lig_is_hbond_acceptor.to(device=device, dtype=torch.float32).view(-1)
    lig_ar = sidecar_lig_is_aromatic.to(device=device, dtype=torch.float32).view(-1)
    lig_hy = sidecar_lig_is_hydrophobe.to(device=device, dtype=torch.float32).view(-1)

    site_pos = sidecar_prot_site_pos.to(device=device, dtype=torch.float32)
    site_type = sidecar_prot_site_type.to(device=device, dtype=torch.long).view(-1)
    site_q = sidecar_prot_site_charge.to(device=device, dtype=torch.float32).view(-1)
    site_vdw = sidecar_prot_site_vdw_radius.to(device=device, dtype=torch.float32).view(-1)
    site_eps = sidecar_prot_site_vdw_epsilon.to(device=device, dtype=torch.float32).view(-1) if torch.is_tensor(sidecar_prot_site_vdw_epsilon) and sidecar_prot_site_vdw_epsilon.numel() == site_vdw.numel() else torch.zeros_like(site_vdw)
    site_valid = sidecar_prot_site_valid.to(device=device).bool().view(-1)
    site_res = sidecar_site2res_index.to(device=device, dtype=torch.long).view(-1)
    site_batch = prot_site_batch.to(device=device, dtype=torch.long).view(-1)
    site_dir = sidecar_prot_site_dir.to(device=device, dtype=torch.float32) if torch.is_tensor(sidecar_prot_site_dir) and sidecar_prot_site_dir.numel() == int(site_pos.shape[0]) * 3 else None

    if int(site_pos.shape[0]) != int(site_res.shape[0]) or int(site_res.shape[0]) != int(site_batch.shape[0]):
        return feat, force_vec

    site_keep = torch.isin(site_res, local_res_index.long()) & site_valid
    if not bool(site_keep.any()) or int(local_lig_atom_index.numel()) == 0:
        return feat, force_vec
    site_idx_all = torch.nonzero(site_keep, as_tuple=False).squeeze(-1)
    res2slot = {int(r): i for i, r in enumerate(local_res_index.long().tolist())}
    site_count = torch.zeros((n,), device=device, dtype=torch.float32)

    for b in torch.unique(atom_batch[local_lig_atom_index.long()]).tolist():
        lig_mask = atom_batch[local_lig_atom_index.long()].long() == int(b)
        site_mask = site_batch[site_idx_all].long() == int(b)
        if (not bool(lig_mask.any())) or (not bool(site_mask.any())):
            continue
        lig_idx = local_lig_atom_index.long()[lig_mask]
        site_idx = site_idx_all[site_mask]
        if int(lig_idx.numel()) == 0 or int(site_idx.numel()) == 0:
            continue
        lp = lig_atom_pos_t[lig_idx].to(torch.float32)
        sp = site_pos[site_idx].to(torch.float32)
        dvec = sp.unsqueeze(0) - lp.unsqueeze(1)
        d = dvec.norm(dim=-1).clamp_min(1e-6)
        u = dvec / d.unsqueeze(-1)
        r_sum = lig_vdw[lig_idx].unsqueeze(1) + site_vdw[site_idx].unsqueeze(0)
        eps_mix = torch.sqrt((lig_eps[lig_idx].clamp_min(0.0).unsqueeze(1) + 1e-6) * (site_eps[site_idx].clamp_min(0.0).unsqueeze(0) + 1e-6))
        overlap = torch.relu(r_sum - d)
        steric = torch.nn.functional.softplus(overlap / max(float(steric_temp), 1e-3)) * (1.0 + 0.20 * eps_mix)
        qprod = lig_q[lig_idx].unsqueeze(1) * site_q[site_idx].unsqueeze(0)
        ele_attr = torch.relu(-qprod) / (d + 0.75)
        ele_rep = torch.relu(qprod) / (d + 0.75)
        st = site_type[site_idx].unsqueeze(0)
        hbond_mask = lig_d[lig_idx].unsqueeze(1) * (st == 3).to(torch.float32) + lig_a[lig_idx].unsqueeze(1) * (st == 2).to(torch.float32)
        hbond = hbond_mask * torch.exp(-0.5 * (d / max(float(hb_sigma), 1e-3)) ** 2)
        if site_dir is not None and int(site_dir.shape[0]) == int(site_pos.shape[0]):
            dirs = site_dir[site_idx].to(torch.float32)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            cos = (u * dirs.unsqueeze(0)).sum(dim=-1)
            directional = hbond * torch.relu(cos - float(dir_cos_margin))
        else:
            directional = torch.zeros_like(hbond)
        aromatic = lig_ar[lig_idx].unsqueeze(1) * (st == 5).to(torch.float32) * torch.exp(-0.5 * (d / max(float(aro_sigma), 1e-3)) ** 2)
        hydrophobic = lig_hy[lig_idx].unsqueeze(1) * (st == 4).to(torch.float32) * torch.exp(-0.5 * (d / max(float(hyd_sigma), 1e-3)) ** 2)
        attract = ele_attr + 1.25 * hbond + 1.00 * directional + 0.80 * aromatic + 0.60 * hydrophobic
        repel = steric + 0.75 * ele_rep
        site_res_local = site_res[site_idx].long()
        for j in range(int(site_idx.numel())):
            slot = res2slot.get(int(site_res_local[j].item()), None)
            if slot is None:
                continue
            feat[slot, 0] += steric[:, j].mean()
            feat[slot, 1] += ele_attr[:, j].mean()
            feat[slot, 2] += ele_rep[:, j].mean()
            feat[slot, 3] += hbond[:, j].mean()
            feat[slot, 4] += aromatic[:, j].mean()
            feat[slot, 5] += hydrophobic[:, j].mean()
            feat[slot, 6] += directional[:, j].mean()
            force_vec[slot] += ((attract[:, j] - repel[:, j]).unsqueeze(-1) * u[:, j, :]).mean(dim=0)
            site_count[slot] += 1.0
    denom = site_count.clamp_min(1.0).unsqueeze(-1)
    feat[:, :7] = feat[:, :7] / denom
    feat[:, 7] = torch.tanh(site_count / 4.0)
    feat[:, :7] = feat[:, :7] / (1.0 + feat[:, :7])
    force_vec = force_vec / site_count.clamp_min(1.0).unsqueeze(-1)
    force_vec = force_vec / (1.0 + force_vec.norm(dim=-1, keepdim=True))
    return feat, force_vec


@torch.no_grad()
def _select_active_candidate_residues(
    *,
    flex_atom_parent_res_index: Optional[torch.Tensor],
    chi_res_index: Optional[torch.Tensor],
    chi_valid: Optional[torch.Tensor],
    chi_enable_mask: Optional[torch.Tensor],
    allow_topology_fallback_when_mask_empty: bool = False,
) -> tuple[torch.Tensor, str, bool, bool, bool]:
    """Select the current-pose active chi residue set.

    Three-state semantics:
    1. chi_enable_mask is present and shape-matched: it is strict.  Empty mask
       returns an empty active set unless the explicit legacy escape hatch
       ``allow_topology_fallback_when_mask_empty`` is enabled.
    2. chi_enable_mask is absent/mismatched: no current action mask is available;
       use the historical topology fallback for backward compatibility.
    3. topology fallback is only an action-space fallback, not an unbounded local
       context.  build_local_flex_selection still applies distance/top-k guards.
    """
    device = _infer_device(chi_enable_mask, chi_res_index, flex_atom_parent_res_index)
    mask_present = (
        chi_res_index is not None
        and chi_enable_mask is not None
        and chi_res_index.numel() > 0
        and chi_enable_mask.numel() == chi_res_index.numel()
    )
    if mask_present:
        keep = chi_enable_mask.to(device=device).bool().view(-1)
        if chi_valid is not None and chi_valid.numel() == chi_res_index.numel():
            keep = keep & chi_valid.to(device=device).bool().view(-1)
        if bool(keep.any()):
            active = torch.unique(chi_res_index.to(device=device, dtype=torch.long).view(-1)[keep], sorted=True)
            return active, "current_mask", True, False, False
        if not bool(allow_topology_fallback_when_mask_empty):
            return _empty_long(device), "current_mask_empty", True, True, False
        # Legacy escape hatch for ablations only.
        fallback = select_all_candidate_residues(
            flex_atom_parent_res_index=flex_atom_parent_res_index,
            chi_res_index=chi_res_index,
            chi_valid=chi_valid,
        ).to(device=device)
        return fallback, "topology_fallback_after_empty_mask", True, True, True

    fallback = select_all_candidate_residues(
        flex_atom_parent_res_index=flex_atom_parent_res_index,
        chi_res_index=chi_res_index,
        chi_valid=chi_valid,
    ).to(device=device)
    return fallback, "topology_fallback_no_mask", False, False, True

@torch.no_grad()
def build_local_flex_selection(
    *,
    p_res: Optional[torch.Tensor],
    lig_atom_pos_t: torch.Tensor,
    atom_batch: torch.Tensor,
    prot_res_pos: Optional[torch.Tensor],
    res_batch: Optional[torch.Tensor],
    prot_atom_pos: Optional[torch.Tensor] = None,
    prot_atom_res_index: Optional[torch.Tensor] = None,
    prot_atom_batch: Optional[torch.Tensor] = None,
    flex_atom_parent_res_index: Optional[torch.Tensor] = None,
    chi_res_index: Optional[torch.Tensor] = None,
    chi_valid: Optional[torch.Tensor] = None,
    chi_enable_mask: Optional[torch.Tensor] = None,
    inter_pair_lig_atom_index: Optional[torch.Tensor] = None,
    inter_pair_res_index: Optional[torch.Tensor] = None,
    inter_inst_res_index: Optional[torch.Tensor] = None,
    inter_inst_type_id: Optional[torch.Tensor] = None,
    allow_label_interaction_forward: bool = False,
    dist_cutoff: float = 8.0,
    max_atoms: int = 512,
    max_chi: int = 64,
    candidate_topk_per_lig: int = 6,
    candidate_dist_cutoff: float = 7.5,
    candidate_res_center_branch_enable: bool = True,
    candidate_atom_branch_enable: bool = True,
    candidate_atom_topk_per_lig: int = 16,
    candidate_atom_dist_cutoff: float = 6.0,
    candidate_atom_max_res_per_lig: int = 12,
    candidate_balanced_cap_enable: bool = True,
    candidate_per_lig_atom_min_k: int = 4,
    candidate_source_quota_res_center: float = 0.35,
    candidate_source_quota_atom: float = 0.50,
    atom_rescue_enable: bool = False,
    atom_rescue_topk_per_lig: int = 24,
    atom_rescue_dist_cutoff: float = 7.0,
    atom_rescue_max_res_per_lig: int = 16,
    atom_rescue_max_total_res: int = 48,
    local_res_source_cap_enable: bool = False,
    local_res_rescue_quota_frac: float = 0.50,
    local_res_center_quota_frac: float = 0.35,
    local_res_active_keep_all: bool = True,
    local_lig_keep_all_in_batch: bool = False,
    pocket_local_broad_crop_enable: bool = False,
    pocket_local_broad_res_shell: float = 12.0,
    pocket_local_broad_atom_shell: float = 10.0,
    pocket_local_broad_pair_shell: float = 12.0,
    pocket_local_broad_prior_topk: int = 32,
    pocket_local_broad_keep_all_lig: bool = True,
    pocket_local_broad_per_lig_pair_min_k: int = 8,
    pocket_local_broad_fallback_to_old: bool = True,
    pocket_local_broad_min_res: int = 8,
    pocket_local_broad_active_chi_from_local_res: bool = False,
    pocket_local_broad_ignore_chi_mask: bool = False,
    chi_core_mask: Optional[torch.Tensor] = None,
    chi_outer_mask: Optional[torch.Tensor] = None,
    max_candidate_pairs_total: int = 512,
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
    # No-leak shape guards / explicit active-vs-context controls.
    allow_topology_fallback_when_mask_empty: bool = False,
    context_res_top_k: int = 32,
    context_res_radius: float = 8.0,
    max_flex_atoms: int = 512,
    max_safe_res: int = 64,
    max_safe_flex_atoms: int = 512,
    max_safe_total_local_atoms: int = 1024,
) -> LocalFlexSelection:
    # USFM-Dock v1: PT stores the protein-only movable topology (action space),
    # while forward uses a current-pose active chi set plus a bounded local
    # context.  These sets must not be conflated.
    active_res, flex_select_source, mask_present, mask_present_but_empty, topology_fallback_used = _select_active_candidate_residues(
        flex_atom_parent_res_index=flex_atom_parent_res_index,
        chi_res_index=chi_res_index,
        chi_valid=chi_valid,
        chi_enable_mask=chi_enable_mask,
        allow_topology_fallback_when_mask_empty=allow_topology_fallback_when_mask_empty,
    )
    device = _infer_device(active_res, lig_atom_pos_t, prot_res_pos, prot_atom_pos)
    center_res = _empty_long(device)
    center_score = torch.zeros((0,), device=device, dtype=torch.float32)
    rescue_res = _empty_long(device)
    rescue_score = torch.zeros((0,), device=device, dtype=torch.float32)
    n_context_res_before_guard = 0
    guard_res_clipped = False
    broad_stats: dict[str, Any] = {
        "n_broad_res_raw": 0,
        "n_broad_res_final": 0,
        "broad_res_cap_hit": 0,
        "broad_res_min_dist_mean": 0.0,
        "broad_res_min_dist_p90": 0.0,
    }
    rescue_stats: dict[str, Any] = {
        "n_local_rescue_raw": 0,
        "atom_rescue_res_min_dist_mean": 0.0,
        "atom_rescue_res_min_dist_p90": 0.0,
        "local_res_rescue_cap_hit": 0,
    }
    broad_enabled = bool(pocket_local_broad_crop_enable)
    broad_fallback_used = False
    broad_fallback_reason_code = 0
    broad_min_res_threshold = int(max(0, pocket_local_broad_min_res))
    if broad_enabled:
        local_res, local_res_source, center_score, broad_stats = select_broad_pocket_residues_by_atom_shell(
            active_res_index=active_res,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_atom_pos=prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            res_batch=res_batch,
            p_res=p_res,
            shell=float(pocket_local_broad_res_shell),
            max_res=int(max_safe_res),
            prior_topk=int(pocket_local_broad_prior_topk),
            min_res=int(pocket_local_broad_min_res),
        )
        n_context_res_before_guard = int(broad_stats.get("n_broad_res_raw", 0))
        guard_res_clipped = bool(broad_stats.get("broad_res_cap_hit", 0))
        merge_stats = {
            "n_local_res_active": int(broad_stats.get("n_local_res_active", 0)),
            "n_local_res_center": int(broad_stats.get("n_local_res_center", 0)),
            "n_local_res_rescue": int(broad_stats.get("n_local_res_rescue", 0)),
            "local_res_source_cap_active": int(broad_stats.get("local_res_source_cap_active", 0)),
            "local_res_center_cap_hit": int(broad_stats.get("local_res_center_cap_hit", 0)),
            "local_res_rescue_cap_hit": int(broad_stats.get("local_res_rescue_cap_hit", 0)),
        }
        if bool(pocket_local_broad_fallback_to_old) and int(local_res.numel()) < int(broad_min_res_threshold):
            broad_fallback_used = True
            broad_fallback_reason_code = 1
            broad_enabled = False

    if not broad_enabled:
        center_res, n_context_res_before_guard, guard_res_clipped = select_context_residues_by_current_pose(
            active_res_index=active_res,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            radius=float(context_res_radius if context_res_radius > 0 else dist_cutoff),
            top_k=int(context_res_top_k),
            max_res=int(max_safe_res),
        )
        center_score = _residue_min_dist_to_current_ligand(
            center_res,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            res_distance_override_index=(local_res if bool(broad_enabled) else None),
            res_distance_override=(center_score if bool(broad_enabled) else None),
        )
        rescue_res = _empty_long(center_res.device)
        rescue_score = torch.zeros((0,), device=center_res.device, dtype=torch.float32)
        if bool(atom_rescue_enable):
            rescue_res, rescue_score, rescue_stats = select_atom_rescue_residues_by_ligand_atoms(
                lig_atom_pos_t=lig_atom_pos_t,
                atom_batch=atom_batch,
                prot_atom_pos=prot_atom_pos,
                prot_atom_res_index=prot_atom_res_index,
                prot_atom_batch=prot_atom_batch,
                res_batch=res_batch,
                topk_per_lig=int(atom_rescue_topk_per_lig),
                dist_cutoff=float(atom_rescue_dist_cutoff),
                max_res_per_lig=int(atom_rescue_max_res_per_lig),
                max_total_res=int(atom_rescue_max_total_res),
            )
        if bool(atom_rescue_enable) or bool(local_res_source_cap_enable):
            local_res, local_res_source, merge_stats = merge_local_residues_with_source_quota(
                active_res=active_res,
                center_res=center_res,
                rescue_res=rescue_res,
                center_score=center_score,
                rescue_score=rescue_score,
                max_res=int(max_safe_res),
                rescue_quota_frac=float(local_res_rescue_quota_frac),
                center_quota_frac=float(local_res_center_quota_frac),
                active_keep_all=bool(local_res_active_keep_all),
            )
            guard_res_clipped = bool(guard_res_clipped or bool(merge_stats.get("local_res_source_cap_active", 0)))
        else:
            local_res = center_res
            local_res_source = torch.zeros((int(local_res.numel()),), device=local_res.device, dtype=torch.long)
            merge_stats = {
                "n_local_res_active": int(torch.isin(local_res, active_res.to(device=local_res.device, dtype=torch.long)).sum().item()) if active_res.numel() > 0 and local_res.numel() > 0 else 0,
                "n_local_res_center": int(local_res.numel()),
                "n_local_res_rescue": 0,
                "local_res_source_cap_active": 0,
                "local_res_center_cap_hit": int(guard_res_clipped),
                "local_res_rescue_cap_hit": 0,
            }

    local_lig = select_local_ligand_atoms(
        atom_batch,
        lig_atom_pos_t=lig_atom_pos_t,
        local_res_index=local_res,
        res_batch=res_batch,
        prot_res_pos=prot_res_pos,
        dist_cutoff=dist_cutoff,
        keep_all_in_batch=bool(local_lig_keep_all_in_batch or (broad_enabled and bool(pocket_local_broad_keep_all_lig))),
    )
    broad_atom_stats: dict[str, Any] = {
        "n_broad_atoms_raw": 0,
        "n_broad_atoms_final": 0,
        "broad_atom_cap_hit": 0,
    }
    if bool(broad_enabled):
        local_prot_atom, broad_atom_stats = select_broad_local_protein_atoms(
            local_res_index=local_res,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_atom_pos=prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            res_batch=res_batch,
            atom_shell=float(pocket_local_broad_atom_shell),
            max_atoms=int(max_atoms),
        )
    else:
        local_prot_atom = select_local_protein_atoms(
            local_res,
            prot_atom_res_index,
            max_atoms=max_atoms,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_atom_pos=prot_atom_pos,
            prot_atom_batch=prot_atom_batch,
            res_batch=res_batch,
        )
    chi_action_res = local_res if bool(broad_enabled and pocket_local_broad_active_chi_from_local_res) else active_res
    local_flex_atom, local_chi, guard_flex_atom_clipped, n_local_flex_atoms_before_guard = select_local_flex_atoms_and_chi(
        local_res,
        flex_atom_parent_res_index=flex_atom_parent_res_index,
        chi_res_index=chi_res_index,
        chi_valid=chi_valid,
        chi_enable_mask=chi_enable_mask,
        max_chi=max_chi,
        active_res_index=chi_action_res,
        max_flex_atoms=(int(max_flex_atoms) if int(max_flex_atoms) > 0 else int(max_safe_flex_atoms)),
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        prot_res_pos=prot_res_pos,
        res_batch=res_batch,
        respect_chi_enable_mask=not bool(broad_enabled and pocket_local_broad_ignore_chi_mask),
        res_distance_override_index=(local_res if bool(broad_enabled) else None),
        res_distance_override=(center_score if bool(broad_enabled) else None),
    )

    guard_total_atom_clipped = False
    if int(max_safe_flex_atoms) > 0 and int(local_flex_atom.numel()) > int(max_safe_flex_atoms):
        local_flex_atom, clipped = _limit_flex_atoms_by_parent_distance(
            local_flex_atom,
            flex_atom_parent_res_index=flex_atom_parent_res_index,
            max_flex_atoms=int(max_safe_flex_atoms),
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
        )
        guard_flex_atom_clipped = bool(guard_flex_atom_clipped or clipped)
    if int(max_safe_total_local_atoms) > 0:
        total_atoms = int(local_prot_atom.numel() + local_flex_atom.numel())
        if total_atoms > int(max_safe_total_local_atoms):
            guard_total_atom_clipped = True
            # Prefer keeping context protein atoms up to the cap, then use any
            # remaining budget for active flexible atoms.
            if int(local_prot_atom.numel()) > int(max_safe_total_local_atoms):
                local_prot_atom, _ = _limit_protein_atoms_by_parent_distance(
                    local_prot_atom,
                    prot_atom_res_index=prot_atom_res_index,
                    max_atoms=int(max_safe_total_local_atoms),
                    lig_atom_pos_t=lig_atom_pos_t,
                    atom_batch=atom_batch,
                    prot_res_pos=prot_res_pos,
                    res_batch=res_batch,
                    res_distance_override_index=(local_res if bool(broad_enabled) else None),
                    res_distance_override=(center_score if bool(broad_enabled) else None),
                )
                local_flex_atom = _empty_long(local_prot_atom.device)
            else:
                remain = int(max_safe_total_local_atoms) - int(local_prot_atom.numel())
                if remain < int(local_flex_atom.numel()):
                    local_flex_atom, _ = _limit_flex_atoms_by_parent_distance(
                        local_flex_atom,
                        flex_atom_parent_res_index=flex_atom_parent_res_index,
                        max_flex_atoms=max(0, remain),
                        lig_atom_pos_t=lig_atom_pos_t,
                        atom_batch=atom_batch,
                        prot_res_pos=prot_res_pos,
                        res_batch=res_batch,
                        res_distance_override_index=(local_res if bool(broad_enabled) else None),
                        res_distance_override=(center_score if bool(broad_enabled) else None),
                    )
                    guard_flex_atom_clipped = True

    local_pair = select_local_inter_pairs(local_res, inter_pair_res_index)
    local_inst = select_local_inter_instances(local_res, inter_inst_res_index)
    if bool(broad_enabled):
        cand_lig, cand_res, cand_source, cand_stats = build_broad_interaction_candidates(
            local_lig_atom_index=local_lig,
            local_res_index=local_res,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            prot_atom_pos=prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            pair_shell=float(pocket_local_broad_pair_shell),
            max_pairs_total=int(max_candidate_pairs_total),
            per_lig_atom_min_k=int(pocket_local_broad_per_lig_pair_min_k),
        )
    else:
        cand_lig, cand_res, cand_source, cand_stats = build_local_interaction_candidates(
            local_lig_atom_index=local_lig,
            local_res_index=local_res,
            lig_atom_pos_t=lig_atom_pos_t,
            atom_batch=atom_batch,
            prot_res_pos=prot_res_pos,
            res_batch=res_batch,
            prot_atom_pos=prot_atom_pos,
            prot_atom_res_index=prot_atom_res_index,
            prot_atom_batch=prot_atom_batch,
            inter_pair_lig_atom_index=inter_pair_lig_atom_index,
            inter_pair_res_index=inter_pair_res_index,
            local_inter_pair_index=local_pair,
            allow_label_interaction_forward=allow_label_interaction_forward,
            dist_cutoff=candidate_dist_cutoff,
            topk_per_lig=candidate_topk_per_lig,
            max_pairs_total=max_candidate_pairs_total,
            res_center_branch_enable=bool(candidate_res_center_branch_enable),
            atom_branch_enable=bool(candidate_atom_branch_enable),
            atom_topk_per_lig=int(candidate_atom_topk_per_lig),
            atom_dist_cutoff=float(candidate_atom_dist_cutoff),
            atom_max_res_per_lig=int(candidate_atom_max_res_per_lig),
            balanced_cap_enable=bool(candidate_balanced_cap_enable),
            per_lig_atom_min_k=int(candidate_per_lig_atom_min_k),
            source_quota_res_center=float(candidate_source_quota_res_center),
            source_quota_atom=float(candidate_source_quota_atom),
        )
    pocket, dmin, contact, inter, chi_count, core, outer = build_local_residue_conditions(
        local_res_index=local_res,
        p_res=p_res,
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        prot_res_pos=prot_res_pos,
        res_batch=res_batch,
        inter_pair_res_index=inter_pair_res_index,
        inter_inst_res_index=inter_inst_res_index,
        inter_inst_type_id=inter_inst_type_id,
        chi_res_index=chi_res_index,
        chi_valid=chi_valid,
        chi_core_mask=chi_core_mask,
        chi_outer_mask=chi_outer_mask,
        dist_cutoff=dist_cutoff,
        allow_label_interaction_forward=allow_label_interaction_forward,
    )
    if bool(broad_enabled) and center_score.numel() == local_res.numel():
        # Broad crop is selected by ligand-atom -> protein-atom minimum
        # distance.  Reuse that atom-level distance for shell diagnostics and
        # receptor loss weighting, instead of falling back to residue centers.
        dmin = center_score.to(device=dmin.device, dtype=dmin.dtype).view_as(dmin)
        risk_cut = float(max(dist_cutoff + 1.5, dist_cutoff * 1.15))
        contact = ((risk_cut - dmin).clamp_min(0.0) / max(risk_cut, 1.0e-6)).to(dtype=contact.dtype)
    physchem_feat, force_vec = build_local_residue_physchem(
        local_res_index=local_res,
        local_lig_atom_index=local_lig,
        lig_atom_pos_t=lig_atom_pos_t,
        atom_batch=atom_batch,
        res_batch=res_batch,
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
    )
    return LocalFlexSelection(
        local_res_index=local_res,
        local_lig_atom_index=local_lig,
        local_prot_atom_index=local_prot_atom,
        local_flex_atom_index=local_flex_atom,
        local_chi_index=local_chi,
        local_inter_pair_index=local_pair,
        local_inter_inst_index=local_inst,
        local_candidate_pair_lig_raw=cand_stats.get("raw_lig", _empty_long(lig_atom_pos_t.device)),
        local_candidate_pair_res_raw=cand_stats.get("raw_res", _empty_long(lig_atom_pos_t.device)),
        local_candidate_pair_source_raw=cand_stats.get("raw_source", _empty_long(lig_atom_pos_t.device)),
        local_candidate_pair_lig_before_cap=cand_stats.get("before_cap_lig", _empty_long(lig_atom_pos_t.device)),
        local_candidate_pair_res_before_cap=cand_stats.get("before_cap_res", _empty_long(lig_atom_pos_t.device)),
        local_candidate_pair_source_before_cap=cand_stats.get("before_cap_source", _empty_long(lig_atom_pos_t.device)),
        local_candidate_pair_lig_index=cand_lig,
        local_candidate_pair_res_index=cand_res,
        local_candidate_pair_source=cand_source,
        local_res_pocket_score=pocket,
        local_res_min_dist=dmin,
        local_res_contact_score=contact,
        local_res_interaction_score=inter,
        local_res_chi_count=chi_count,
        local_res_core_flag=core,
        local_res_outer_flag=outer,
        local_res_physchem_feat=physchem_feat,
        local_res_force_vec=force_vec,
        local_res_source=local_res_source,
        flex_select_source=flex_select_source,
        mask_present=bool(mask_present),
        mask_present_but_empty=bool(mask_present_but_empty),
        topology_fallback_used=bool(topology_fallback_used),
        guard_res_clipped=bool(guard_res_clipped),
        guard_flex_atom_clipped=bool(guard_flex_atom_clipped),
        guard_total_atom_clipped=bool(guard_total_atom_clipped),
        n_active_chi_res=int(chi_action_res.numel()),
        n_context_res_before_guard=int(n_context_res_before_guard),
        n_local_flex_atoms_before_guard=int(n_local_flex_atoms_before_guard),
        n_local_res_active=int(merge_stats.get("n_local_res_active", 0)),
        n_local_res_center=int(merge_stats.get("n_local_res_center", 0)),
        n_local_res_rescue=int(merge_stats.get("n_local_res_rescue", 0)),
        n_local_rescue_raw=int(rescue_stats.get("n_local_rescue_raw", 0)),
        local_res_source_cap_active=bool(merge_stats.get("local_res_source_cap_active", 0)),
        local_res_rescue_cap_hit=bool(int(rescue_stats.get("local_res_rescue_cap_hit", 0)) or int(merge_stats.get("local_res_rescue_cap_hit", 0))),
        local_res_center_cap_hit=bool(merge_stats.get("local_res_center_cap_hit", 0)),
        atom_rescue_res_min_dist_mean=float(rescue_stats.get("atom_rescue_res_min_dist_mean", 0.0)),
        atom_rescue_res_min_dist_p90=float(rescue_stats.get("atom_rescue_res_min_dist_p90", 0.0)),
        n_candidate_res_center=int(cand_stats.get("n_candidate_res_center", 0)),
        n_candidate_atom_nearest=int(cand_stats.get("n_candidate_atom_nearest", 0)),
        n_candidate_before_cap=int(cand_stats.get("n_candidate_before_cap", 0)),
        n_candidate_after_cap=int(cand_stats.get("n_candidate_after_cap", 0)),
        inter_candidate_atom_branch_active=bool(cand_stats.get("inter_candidate_atom_branch_active", 0)),
        inter_candidate_balanced_cap_active=bool(cand_stats.get("inter_candidate_balanced_cap_active", 0)),
        broad_crop_enabled=bool(broad_enabled),
        n_broad_res_raw=int(broad_stats.get("n_broad_res_raw", 0)),
        n_broad_res_final=int(broad_stats.get("n_broad_res_final", 0)),
        broad_res_cap_hit=bool(broad_stats.get("broad_res_cap_hit", 0)),
        broad_res_min_dist_mean=float(broad_stats.get("broad_res_min_dist_mean", 0.0)),
        broad_res_min_dist_p90=float(broad_stats.get("broad_res_min_dist_p90", 0.0)),
        broad_fallback_used=bool(broad_fallback_used),
        broad_fallback_reason_code=int(broad_fallback_reason_code),
        broad_min_res_threshold=int(broad_min_res_threshold),
        n_broad_atoms_raw=int(broad_atom_stats.get("n_broad_atoms_raw", 0)),
        n_broad_atoms_final=int(broad_atom_stats.get("n_broad_atoms_final", 0)),
        broad_atom_cap_hit=bool(broad_atom_stats.get("broad_atom_cap_hit", 0)),
        n_broad_candidate_pair_raw=int(cand_stats.get("n_broad_candidate_pair_raw", 0)),
        n_broad_candidate_pair_final=int(cand_stats.get("n_broad_candidate_pair_final", 0)),
        broad_candidate_pair_cap_hit=bool(cand_stats.get("broad_candidate_pair_cap_hit", 0)),
    )
