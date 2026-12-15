#!/usr/bin/env python3
from __future__ import annotations

"""Gate 1 + Gate 2 decision audit for MultiFlowDock Static Trunk V6B.

This script is deliberately READ-ONLY with respect to the model, checkpoint,
cache roots, and training run.  It performs one frozen forward pass per complex
and answers two architecture-decision questions under the authoritative
heavy-aware U8 workspace contract:

Gate 1 -- Broad U8 ceiling
    1) How much true U8 workspace is already visible in the CURRENT Broad set?
    2) With the SAME Broad size but GT-perfect residue ranking, what is the
       capacity ceiling?  This separates Broad capacity from Global/Route
       ranking quality.
    3) How much of current Sparse U8 miss is caused before Pairformer (missed
       by Broad) versus after Pairformer (inside Broad but not selected)?

Gate 2 -- exact current-selector Oracle floor
    1) Keep the exact current `_select_static_edges()` implementation,
       max_refined_edges, mandatory atomwise Top-K, Route quota, merge/dedup,
       and cap semantics unchanged.
    2) Replace only the selector scores with GT-perfect U8-aware geometry.
    3) Run the exact selector on:
         a) CURRENT Broad -- isolates selector structural/score ceiling given
            the actual Broad set;
         b) ORACLE Broad of the SAME size -- estimates the end-to-end
            architecture floor when Broad ranking is also perfect but all
            fixed-size selector rules remain unchanged.
    4) Report residue-level and atom-residue-pair-level U8/outside composition,
       selector provenance, and forced-fill pressure.

The script also emits a compact decision report that distinguishes:
    - Broad capacity bottleneck
    - Broad ranking bottleneck
    - Sparse score/admission bottleneck
    - fixed-fill selector architecture bottleneck
    - mixed bottleneck

U8 residue authority (mapped residues only):
    d_ws(r) = min(d_CA_like(r), d_heavy(r))
    useful  : d_ws < 8 A
    outside : d_ws >= 8 A

Oracle atom-residue pair score:
    d_pair(a,r) = min(
        distance(holo ligand atom a, holo residue representative r),
        min distance(holo ligand heavy atom a, mapped residue heavy atoms)
        if ligand atom a is heavy,
    )
    score = -d_pair, with non-authoritative/invalid pairs ranked last.

IMPORTANT:
- Holo labels are constructed only AFTER the frozen Static forward.
- No holo data is passed into the model.
- The exact model private selector is called for Oracle selection so the
  current merge/dedup/cap/provenance semantics are reused, not reimplemented.
- Place this file under PROJECT/scripts/ before running.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Iterable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from static_trunk_v5_audit_utils import (  # noqa: E402
    REQUIRED_SIDECARS,
    OPTIONAL_ENDPOINT_SIDECARS,
    V6_ARCHITECTURE_ID,
    V6C_ARCHITECTURE_ID,
    autocast_context,
    checkpoint_architecture,
    checkpoint_static_state,
    load_manifest,
    static_trunk_from_checkpoint_cfg,
    validate_manifest,
    loss_config,
)
from multiflowdock.data.cache_dataset import CacheGraphDataset  # noqa: E402
from multiflowdock.data.collate import collate_packed  # noqa: E402
from multiflowdock.data.static_trunk_features import build_static_trunk_forward_inputs  # noqa: E402
from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels  # noqa: E402
from multiflowdock.train.static_pocket_recovery_diagnostics import (  # noqa: E402
    build_static_heavy_pocket_labels,
)
from multiflowdock.train.static_workspace8_geometry import (  # noqa: E402
    build_static_workspace8_complex_geometry,
)
from multiflowdock.train.static_trunk_losses import _static_complex_coverage  # noqa: E402


BIN_SPECS = (
    ("lt4p5", 0.0, 4.5),
    ("4p5_6", 4.5, 6.0),
    ("6_7", 6.0, 7.0),
    ("7_8", 7.0, 8.0),
    ("8_9", 8.0, 9.0),
    ("9_10", 9.0, 10.0),
    ("ge10", 10.0, float("inf")),
)

VERY_LOW_SCORE = -1.0e9


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Read-only Gate1 Broad ceiling + Gate2 exact-selector U8 Oracle audit."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cache-root", action="append", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-size", type=int, default=512)
    p.add_argument(
        "--manifest-strategy",
        choices=("random", "cost_stratified", "high_cost"),
        default="cost_stratified",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--progress-every", type=int, default=16)

    # Optional one-file multi-GPU orchestration. Parent process spawns this same
    # script once per listed physical GPU, then merges per-complex rows exactly.
    p.add_argument(
        "--devices",
        default="",
        help="Optional comma-separated physical GPU ids, e.g. 0,1,2,3. "
             "When set, this process orchestrates shards and merges them.",
    )
    p.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker", type=int, default=0, help=argparse.SUPPRESS)

    # Engineering-decision thresholds. They are explicit heuristics, not model
    # training hyperparameters and not claimed to be scientific constants.
    p.add_argument("--broad-total-pass", type=float, default=0.94)
    p.add_argument("--broad-outer-pass", type=float, default=0.90)
    p.add_argument("--oracle-false-low", type=float, default=0.10)
    p.add_argument("--oracle-false-high", type=float, default=0.20)
    p.add_argument("--oracle-recall-pass", type=float, default=0.90)
    return p.parse_args()


def safe_div(a: float, b: float) -> float | None:
    return None if b <= 0 else float(a / b)


def quantile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(float(x) for x in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    w = pos - lo
    return xs[lo] * (1.0 - w) + xs[hi] * w


def distribution(values: Iterable[float]) -> dict[str, float | None]:
    xs = [float(x) for x in values]
    if not xs:
        return {"mean": None, "p10": None, "p25": None, "median": None, "p75": None, "p90": None}
    return {
        "mean": float(statistics.fmean(xs)),
        "p10": quantile(xs, 0.10),
        "p25": quantile(xs, 0.25),
        "median": quantile(xs, 0.50),
        "p75": quantile(xs, 0.75),
        "p90": quantile(xs, 0.90),
    }


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    mx = statistics.fmean(x)
    my = statistics.fmean(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    sx = math.sqrt(sum(v * v for v in dx))
    sy = math.sqrt(sum(v * v for v in dy))
    if sx <= 0 or sy <= 0:
        return None
    return float(sum(a * b for a, b in zip(dx, dy)) / (sx * sy))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_cfg_ns(checkpoint: dict[str, Any]) -> SimpleNamespace:
    raw = checkpoint.get("cfg", {})
    cfg = raw if isinstance(raw, dict) else {}
    return SimpleNamespace(**cfg)


def static_kwargs(batch: Any, device: torch.device, cfg: SimpleNamespace) -> dict[str, Any]:
    static = build_static_trunk_forward_inputs(batch, device=device, cfg=cfg)
    return {
        "lig_atom_feat": static.lig_atom_feat,
        "lig_atom_pos_seed": static.lig_atom_pos_seed,
        "lig_bond_edge_index": static.lig_bond_edge_index,
        "lig_bond_edge_attr": getattr(batch, "lig_bond_edge_attr", None),
        "atom_batch": static.atom_batch,
        "n_atom": static.n_atom,
        "prot_res_feat": static.prot_res_feat,
        "prot_res_pos": static.prot_res_pos,
        "res_batch": static.res_batch,
        "prot_res_edge_index": static.prot_res_edge_index,
        "sidecar_esm_res_emb": static.sidecar_esm_res_emb,
        "rotatable_bonds": static.rotatable_bonds,
        "torsion_group_tid": getattr(batch, "torsion_group_tid", None),
        "torsion_group_index": getattr(batch, "torsion_group_index", None),
        "sidecar_lig_partial_charge": getattr(batch, "sidecar_lig_partial_charge", None),
        "sidecar_lig_is_hbond_donor": getattr(batch, "sidecar_lig_is_hbond_donor", None),
        "sidecar_lig_is_hbond_acceptor": getattr(batch, "sidecar_lig_is_hbond_acceptor", None),
        "sidecar_lig_is_aromatic": getattr(batch, "sidecar_lig_is_aromatic", None),
        "sidecar_lig_is_hydrophobe": getattr(batch, "sidecar_lig_is_hydrophobe", None),
        "workspace8_stage": str(getattr(cfg, "static_workspace8_stage", "DISABLED")),
        "workspace8_threshold_logit": float(
            getattr(cfg, "static_workspace8_threshold_logit", 0.0)
        ),
    }


def manifest_items_with_clean_seed(rows: list[dict[str, Any]], seed_sidecar_name: str):
    by_root: dict[str, list[str]] = {}
    for row in rows:
        by_root.setdefault(str(Path(row["cache_root"])), []).append(str(row["complex_id"]))

    lookup: dict[tuple[str, str], Any] = {}
    required = tuple(dict.fromkeys(tuple(REQUIRED_SIDECARS) + (seed_sidecar_name,)))
    for root, ids in by_root.items():
        ds = CacheGraphDataset(
            root,
            ids=ids,
            require_ok=True,
            sidecar_names=required,
            optional_sidecar_names=OPTIONAL_ENDPOINT_SIDECARS,
            strict_sidecars=True,
        )
        for i in range(len(ds)):
            item = ds[i]
            item.meta = dict(item.meta)
            item.meta.setdefault("source_cache_root", root)
            lookup[(root, str(item.complex_id))] = item

    for row in rows:
        key = (str(Path(row["cache_root"])), str(row["complex_id"]))
        if key not in lookup:
            raise RuntimeError(f"MANIFEST_ITEM_MISSING:{key}")
        yield lookup[key]


def prepare_batch(item: Any, device: torch.device) -> Any:
    return collate_packed([item]).to(device)


def resolve_clean_seed_contract(checkpoint: dict[str, Any], checkpoint_path: Path, cfg: SimpleNamespace) -> str:
    raw = checkpoint.get("cfg", {})
    raw = raw if isinstance(raw, dict) else {}
    stored_source = raw.get("static_ligand_seed_source")
    stored_sidecar = raw.get("static_ligand_seed_sidecar_name")
    if stored_source is None:
        run_args_path = checkpoint_path.parent / "args.json"
        if not run_args_path.is_file():
            raise RuntimeError(
                "STATIC_SEED_SOURCE_MISSING_FROM_CHECKPOINT_AND_RUN_ARGS; "
                f"checkpoint={checkpoint_path} expected_run_args={run_args_path}"
            )
        run_args = json.loads(run_args_path.read_text(encoding="utf-8"))
        if not isinstance(run_args, dict):
            raise RuntimeError(f"RUN_ARGS_NOT_DICT:{run_args_path}")
        source = str(run_args.get("static_ligand_seed_source", "") or "").strip()
        sidecar = str(
            run_args.get("static_ligand_seed_sidecar_name", "ligand_rdkit_min_energy_sidecar.pt")
            or "ligand_rdkit_min_energy_sidecar.pt"
        ).strip()
    else:
        source = str(stored_source or "").strip()
        sidecar = str(stored_sidecar or "ligand_rdkit_min_energy_sidecar.pt").strip()
    if source != "rdkit_min_energy_sidecar":
        raise RuntimeError(
            "THIS_AUDIT_EXPECTS_CURRENT_CLEAN_STATIC_SEED; "
            f"resolved static_ligand_seed_source={source!r}"
        )
    cfg.static_ligand_seed_source = source
    cfg.static_ligand_seed_sidecar_name = sidecar
    cfg.static_require_min_energy_seed = True
    return sidecar


def build_model_and_cfg(checkpoint_path: Path, device: torch.device, first_item: Any):
    checkpoint, state = checkpoint_static_state(checkpoint_path)
    arch = checkpoint_architecture(checkpoint)
    if arch not in {V6_ARCHITECTURE_ID, V6C_ARCHITECTURE_ID}:
        raise RuntimeError(f"ARCHITECTURE_MISMATCH:{arch}")
    cfg = checkpoint_cfg_ns(checkpoint)
    seed_sidecar = resolve_clean_seed_contract(checkpoint, checkpoint_path, cfg)

    first_batch = prepare_batch(first_item, device)
    model = static_trunk_from_checkpoint_cfg(checkpoint).to(device).eval()
    with torch.no_grad(), autocast_context(device):
        model(**static_kwargs(first_batch, device, cfg))
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "STATIC_STATE_MISMATCH "
            f"missing={list(incompatible.missing_keys)[:20]} "
            f"unexpected={list(incompatible.unexpected_keys)[:20]}"
        )
    model.eval()
    return checkpoint, model, cfg, seed_sidecar


def _bin_mask(d: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return (d >= float(lo)) & (d < float(hi))


def build_geometry(
    *,
    batch: Any,
    endpoint: Any,
    labels: Any,
) -> dict[str, Any]:
    """Build residue- and pair-level authoritative U8 geometry for B=1."""
    geometry = build_static_workspace8_complex_geometry(
        batch=batch,
        endpoint=endpoint,
        labels=labels,
        complex_index=0,
    )
    return {
        "lig_ids": geometry.lig_ids,
        "res_ids": geometry.res_ids,
        "A": geometry.A,
        "R": geometry.R,
        "ligand_valid_local": geometry.ligand_valid_local,
        "analysis_mask": geometry.analysis_mask,
        "ca_pair": geometry.ca_pair,
        "heavy_pair": geometry.heavy_pair,
        "pair_d": geometry.pair_d,
        "pair_eval": geometry.pair_eval,
        "ca_dmin": geometry.ca_dmin,
        "heavy_dmin": geometry.heavy_dmin,
        "d_res": geometry.d_res,
    }


def residue_mask_stats(mask: torch.Tensor, geom: dict[str, Any]) -> dict[str, Any]:
    mask = mask.to(dtype=torch.bool, device=geom["d_res"].device)
    analysis = geom["analysis_mask"]
    d = geom["d_res"]
    selected_eval = mask & analysis
    selected_unknown = mask & ~analysis
    out: dict[str, Any] = {
        "selected_n": int(mask.sum().item()),
        "selected_evaluable_n": int(selected_eval.sum().item()),
        "selected_unknown_n": int(selected_unknown.sum().item()),
        "u8_n": int((selected_eval & (d < 8.0)).sum().item()),
        "ge8_n": int((selected_eval & (d >= 8.0)).sum().item()),
        "ge10_n": int((selected_eval & (d >= 10.0)).sum().item()),
    }
    out["precision_u8"] = safe_div(out["u8_n"], out["selected_evaluable_n"])
    out["false_ge8_frac"] = safe_div(out["ge8_n"], out["selected_evaluable_n"])
    out["bins"] = {}
    for name, lo, hi in BIN_SPECS:
        hit = int((selected_eval & _bin_mask(d, lo, hi)).sum().item())
        out["bins"][name] = {"hit_n": hit}
    return out


def selection_stats(
    *,
    edge_lig: torch.Tensor,
    edge_res: torch.Tensor,
    atomwise_mask: torch.Tensor | None,
    route_mask: torch.Tensor | None,
    geom: dict[str, Any],
) -> dict[str, Any]:
    device = geom["d_res"].device
    li_global = geom["lig_ids"]
    ri_global = geom["res_ids"]
    A, R = geom["A"], geom["R"]

    edge_lig = edge_lig.to(device=device, dtype=torch.long).view(-1)
    edge_res = edge_res.to(device=device, dtype=torch.long).view(-1)
    if edge_lig.numel() != edge_res.numel():
        raise RuntimeError("EDGE_SHAPE_MISMATCH")

    lig_lut = torch.full((int(li_global.max().item()) + 1,), -1, device=device, dtype=torch.long)
    lig_lut[li_global] = torch.arange(A, device=device)
    res_lut = torch.full((int(ri_global.max().item()) + 1,), -1, device=device, dtype=torch.long)
    res_lut[ri_global] = torch.arange(R, device=device)
    if edge_lig.numel():
        if int(edge_lig.max().item()) >= lig_lut.numel() or int(edge_res.max().item()) >= res_lut.numel():
            raise RuntimeError("SELECTED_EDGE_OUTSIDE_COMPLEX")
        ll = lig_lut[edge_lig]
        rr = res_lut[edge_res]
        if bool(((ll < 0) | (rr < 0)).any()):
            raise RuntimeError("SELECTED_EDGE_LOCAL_MAP_FAILED")
    else:
        ll = edge_lig.new_zeros((0,))
        rr = edge_res.new_zeros((0,))

    pair_eval = geom["pair_eval"][ll, rr] if ll.numel() else torch.zeros((0,), dtype=torch.bool, device=device)
    pair_d = geom["pair_d"][ll, rr] if ll.numel() else torch.zeros((0,), dtype=torch.float32, device=device)
    pair_u8 = pair_eval & (pair_d < 8.0)
    pair_ge8 = pair_eval & (pair_d >= 8.0)
    pair_ge10 = pair_eval & (pair_d >= 10.0)

    selected_res_mask = torch.zeros((R,), dtype=torch.bool, device=device)
    if rr.numel():
        selected_res_mask[torch.unique(rr, sorted=False)] = True

    out: dict[str, Any] = {
        "residue": residue_mask_stats(selected_res_mask, geom),
        "pair": {
            "selected_n": int(ll.numel()),
            "selected_evaluable_n": int(pair_eval.sum().item()),
            "selected_unknown_n": int((~pair_eval).sum().item()),
            "u8_n": int(pair_u8.sum().item()),
            "ge8_n": int(pair_ge8.sum().item()),
            "ge10_n": int(pair_ge10.sum().item()),
        },
        "provenance": {},
    }
    out["pair"]["precision_u8"] = safe_div(out["pair"]["u8_n"], out["pair"]["selected_evaluable_n"])
    out["pair"]["false_ge8_frac"] = safe_div(out["pair"]["ge8_n"], out["pair"]["selected_evaluable_n"])

    if atomwise_mask is None or route_mask is None:
        return out
    atom = atomwise_mask.to(device=device, dtype=torch.bool).view(-1)
    route = route_mask.to(device=device, dtype=torch.bool).view(-1)
    if atom.numel() != ll.numel() or route.numel() != ll.numel():
        raise RuntimeError("PROVENANCE_MASK_SHAPE_MISMATCH")
    if not bool((atom | route).all().item()) and ll.numel():
        raise RuntimeError("PROVENANCE_MASK_INCOMPLETE")

    source_pair_masks = {
        "atomwise_only": atom & ~route,
        "route_only": route & ~atom,
        "both": atom & route,
    }
    for source, pm in source_pair_masks.items():
        src_res = torch.zeros((R,), dtype=torch.bool, device=device)
        if bool(pm.any()):
            src_res[torch.unique(rr[pm], sorted=False)] = True
        ps_eval = pm & pair_eval
        out["provenance"][source] = {
            "residue": residue_mask_stats(src_res, geom),
            "pair": {
                "selected_n": int(pm.sum().item()),
                "selected_evaluable_n": int(ps_eval.sum().item()),
                "selected_unknown_n": int((pm & ~pair_eval).sum().item()),
                "u8_n": int((ps_eval & (pair_d < 8.0)).sum().item()),
                "ge8_n": int((ps_eval & (pair_d >= 8.0)).sum().item()),
                "ge10_n": int((ps_eval & (pair_d >= 10.0)).sum().item()),
            },
        }
        pp = out["provenance"][source]["pair"]
        pp["precision_u8"] = safe_div(pp["u8_n"], pp["selected_evaluable_n"])
        pp["false_ge8_frac"] = safe_div(pp["ge8_n"], pp["selected_evaluable_n"])
    return out


def current_sparse_stats(output: Any, geom: dict[str, Any]) -> dict[str, Any]:
    edge_batch = output.edge_batch.to(device=geom["d_res"].device, dtype=torch.long).view(-1)
    m = edge_batch == 0
    atom = getattr(output, "selected_pair_atomwise_mask", None)
    route = getattr(output, "selected_pair_route_quota_mask", None)
    atom_m = atom[m] if torch.is_tensor(atom) else None
    route_m = route[m] if torch.is_tensor(route) else None
    return selection_stats(
        edge_lig=output.edge_lig_index[m],
        edge_res=output.edge_res_index[m],
        atomwise_mask=atom_m,
        route_mask=route_m,
        geom=geom,
    )


def oracle_score_pair(geom: dict[str, Any], broad_local: torch.Tensor) -> torch.Tensor:
    d = geom["pair_d"][:, broad_local].to(torch.float32)
    valid = geom["pair_eval"][:, broad_local]
    score = torch.full_like(d, VERY_LOW_SCORE)
    score[valid] = -d[valid]
    return score


def oracle_score_residue(geom: dict[str, Any], broad_local: torch.Tensor) -> torch.Tensor:
    d = geom["d_res"][broad_local].to(torch.float32)
    valid = geom["analysis_mask"][broad_local]
    score = torch.full_like(d, VERY_LOW_SCORE)
    score[valid] = -d[valid]
    return score


def oracle_broad_mask_same_k(current_broad: torch.Tensor, geom: dict[str, Any]) -> torch.Tensor:
    R = geom["R"]
    k = int(current_broad.sum().item())
    mask = torch.zeros((R,), dtype=torch.bool, device=current_broad.device)
    if k <= 0:
        return mask
    score = oracle_score_residue(geom, torch.arange(R, device=current_broad.device))
    ids = torch.topk(score, k=min(k, R), sorted=True).indices
    mask[ids] = True
    return mask


def selector_budget(model: Any, broad_local: torch.Tensor, geom: dict[str, Any]) -> dict[str, Any]:
    A = int(geom["A"])
    R = int(broad_local.numel())
    cap = max(0, int(model.max_refined_edges))
    if A == 0 or R == 0:
        return {
            "A": A, "R_broad": R, "configured_cap": cap,
            "atom_budget": 0, "per_lig": 0, "atomwise_pair_target": 0,
            "route_budget": 0, "n_route_res": 0, "lig_per_res": 0,
            "atomwise_forced_non_u8_slot_lb": 0,
            "route_forced_non_u8_res_slot_lb": 0,
        }
    atom_budget = max(A, int(round(cap * (1.0 - model.global_route_residue_quota))))
    per_lig = min(R, max(1, int(math.ceil(atom_budget / max(A, 1)))))
    atomwise_target = A * per_lig
    route_budget = max(0, cap - atomwise_target)
    n_route_res = 0
    lig_per_res = 0
    if route_budget > 0:
        n_route_res = min(R, max(1, int(math.ceil(route_budget / max(min(A, 4), 1)))))
        lig_per_res = min(A, max(1, route_budget // max(n_route_res, 1)))

    pair_u8 = geom["pair_eval"][:, broad_local] & (geom["pair_d"][:, broad_local] < 8.0)
    u8_per_atom = pair_u8.sum(dim=1).to(torch.long)
    forced_atom = int(torch.clamp(per_lig - u8_per_atom, min=0).sum().item())
    u8_res = int((geom["analysis_mask"][broad_local] & (geom["d_res"][broad_local] < 8.0)).sum().item())
    forced_route_res = max(0, int(n_route_res) - int(u8_res))
    return {
        "A": A,
        "R_broad": R,
        "configured_cap": cap,
        "atom_budget": int(atom_budget),
        "per_lig": int(per_lig),
        "atomwise_pair_target": int(atomwise_target),
        "route_budget": int(route_budget),
        "n_route_res": int(n_route_res),
        "lig_per_res": int(lig_per_res),
        "u8_pair_available_mean_per_atom": float(u8_per_atom.to(torch.float32).mean().item()),
        "u8_pair_available_min_per_atom": int(u8_per_atom.min().item()) if u8_per_atom.numel() else 0,
        "atomwise_forced_non_u8_slot_lb": int(forced_atom),
        "u8_res_available_in_broad": int(u8_res),
        "route_forced_non_u8_res_slot_lb": int(forced_route_res),
    }


def run_oracle_selector(model: Any, broad_mask: torch.Tensor, geom: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    device = geom["d_res"].device
    broad_local = torch.nonzero(broad_mask, as_tuple=False).view(-1)
    if broad_local.numel() == 0:
        z = geom["lig_ids"].new_zeros((0,), dtype=torch.long)
        stats = selection_stats(
            edge_lig=z,
            edge_res=z,
            atomwise_mask=z.to(torch.bool),
            route_mask=z.to(torch.bool),
            geom=geom,
        )
        return stats, selector_budget(model, broad_local, geom)

    pair_score = oracle_score_pair(geom, broad_local)
    route_score = oracle_score_residue(geom, broad_local)
    broad_global = geom["res_ids"][broad_local]
    li, ri, atom_m, route_m, diag = model._select_static_edges(  # noqa: SLF001
        pair_score,
        route_score,
        geom["lig_ids"],
        broad_global,
        return_diagnostics=True,
    )
    stats = selection_stats(
        edge_lig=li,
        edge_res=ri,
        atomwise_mask=atom_m,
        route_mask=route_m,
        geom=geom,
    )
    budget = selector_budget(model, broad_local, geom)
    budget["selector_pre_cap_unique_pair_n"] = int(diag["pre_cap_unique_pair_n"])
    budget["selector_post_cap_pair_n"] = int(diag["post_cap_pair_n"])
    budget["selector_cap_applied"] = int(diag["cap_applied"])
    return stats, budget


def gt_stats(geom: dict[str, Any]) -> dict[str, Any]:
    analysis = geom["analysis_mask"]
    d = geom["d_res"]
    out: dict[str, Any] = {
        "residue_total_n": int(geom["R"]),
        "ligand_atom_n": int(geom["A"]),
        "mapped_evaluable_res_n": int(analysis.sum().item()),
        "u8_n": int((analysis & (d < 8.0)).sum().item()),
        "ge8_n": int((analysis & (d >= 8.0)).sum().item()),
        "bins": {},
    }
    for name, lo, hi in BIN_SPECS:
        out["bins"][name] = int((analysis & _bin_mask(d, lo, hi)).sum().item())
    return out


def analyze_one(*, model: Any, output: Any, batch: Any, checkpoint: dict[str, Any]) -> dict[str, Any]:
    device = output.s_lig.device
    endpoint = build_static_endpoint_labels(batch, device=device)
    if endpoint is None or not endpoint.valid:
        return {"status": "SKIP_ENDPOINT_INVALID"}
    B = int(endpoint.ligand_complex_valid.numel())
    if B != 1:
        raise RuntimeError(f"EXPECTED_BATCH1_GOT:{B}")

    cfg_loss = loss_config(checkpoint, selector_diagnostics=False)
    eligible, _, _ = _static_complex_coverage(endpoint, cfg_loss, B)
    if not bool(eligible[0].item()):
        return {"status": "SKIP_COVERAGE_INELIGIBLE"}

    labels = build_static_heavy_pocket_labels(
        batch=batch,
        endpoint=endpoint,
        complex_eligible=eligible,
        positive_cutoff=8.0,
        core_cutoff=4.5,
        far_cutoff=10.0,
    )
    geom = build_geometry(batch=batch, endpoint=endpoint, labels=labels)
    if not bool(geom["analysis_mask"].any()):
        return {"status": "SKIP_NO_MAPPED_RESIDUES"}

    gt = gt_stats(geom)
    if gt["u8_n"] <= 0:
        # Keep the same fail-closed interpretation as the existing heavy audit:
        # a complex without authoritative positive U8 residue is not useful for
        # recall/selector admission analysis.
        return {"status": "SKIP_NO_U8_POSITIVE"}

    broad_global = output.broad_res_mask.to(device=device, dtype=torch.bool)
    current_broad = broad_global[geom["res_ids"]]
    if int(current_broad.numel()) != int(geom["R"]):
        raise RuntimeError("BROAD_MASK_LOCAL_SHAPE_MISMATCH")
    oracle_broad = oracle_broad_mask_same_k(current_broad, geom)

    current_broad_stats = residue_mask_stats(current_broad, geom)
    oracle_broad_stats = residue_mask_stats(oracle_broad, geom)
    current_sparse = current_sparse_stats(output, geom)
    oracle_current, budget_current = run_oracle_selector(model, current_broad, geom)
    oracle_full, budget_oracle_broad = run_oracle_selector(model, oracle_broad, geom)

    gt_u8_mask = geom["analysis_mask"] & (geom["d_res"] < 8.0)
    # Convert current Sparse selected residues to a local mask from output edges.
    edge_batch = output.edge_batch.to(device=device, dtype=torch.long).view(-1)
    edge_res = output.edge_res_index.to(device=device, dtype=torch.long).view(-1)[edge_batch == 0]
    res_lut = torch.full(
        (int(geom["res_ids"].max().item()) + 1,), -1, device=device, dtype=torch.long
    )
    res_lut[geom["res_ids"]] = torch.arange(geom["R"], device=device)
    sparse_local_mask = torch.zeros((geom["R"],), dtype=torch.bool, device=device)
    if edge_res.numel():
        rr = res_lut[edge_res]
        if bool((rr < 0).any()):
            raise RuntimeError("CURRENT_SPARSE_RES_MAP_FAILED")
        sparse_local_mask[torch.unique(rr, sorted=False)] = True

    miss_broad = int((gt_u8_mask & ~current_broad).sum().item())
    miss_after_broad = int((gt_u8_mask & current_broad & ~sparse_local_mask).sum().item())

    # Oracle-current selected mask for conditional miss decomposition.
    # Reconstruct from the nested selection counts is insufficient, so invoke
    # exact selector once more only to get its residue mask. This is cheap and
    # contains no model forward.
    broad_local = torch.nonzero(current_broad, as_tuple=False).view(-1)
    pair_score = oracle_score_pair(geom, broad_local)
    route_score = oracle_score_residue(geom, broad_local)
    oli, ori = model._select_static_edges(  # noqa: SLF001
        pair_score, route_score, geom["lig_ids"], geom["res_ids"][broad_local]
    )
    oracle_current_local_mask = torch.zeros((geom["R"],), dtype=torch.bool, device=device)
    if ori.numel():
        rr = res_lut[ori]
        oracle_current_local_mask[torch.unique(rr, sorted=False)] = True
    oracle_miss_after_broad = int((gt_u8_mask & current_broad & ~oracle_current_local_mask).sum().item())

    return {
        "status": "OK",
        "gt": gt,
        "gate1": {
            "current_broad": current_broad_stats,
            "oracle_broad_same_k": oracle_broad_stats,
            "broad_size_k": int(current_broad.sum().item()),
            "u8_miss_before_broad_n": miss_broad,
            "u8_seen_by_broad_but_missed_current_sparse_n": miss_after_broad,
            "u8_seen_by_broad_but_missed_oracle_selector_n": oracle_miss_after_broad,
        },
        "current_sparse": current_sparse,
        "gate2": {
            "oracle_selector_current_broad": oracle_current,
            "oracle_selector_oracle_broad_same_k": oracle_full,
            "budget_current_broad": budget_current,
            "budget_oracle_broad_same_k": budget_oracle_broad,
        },
    }


def _sum(rows: list[dict[str, Any]], getter) -> float:
    return float(sum(float(getter(r) or 0.0) for r in rows))


def _mean(rows: list[dict[str, Any]], getter) -> float | None:
    vals = [float(getter(r) or 0.0) for r in rows]
    return None if not vals else float(statistics.fmean(vals))


def aggregate_residue_view(ok: list[dict[str, Any]], getter) -> dict[str, Any]:
    selected = _sum(ok, lambda r: getter(r)["selected_n"])
    evaluable = _sum(ok, lambda r: getter(r)["selected_evaluable_n"])
    unknown = _sum(ok, lambda r: getter(r)["selected_unknown_n"])
    u8 = _sum(ok, lambda r: getter(r)["u8_n"])
    ge8 = _sum(ok, lambda r: getter(r)["ge8_n"])
    ge10 = _sum(ok, lambda r: getter(r)["ge10_n"])
    gt_u8 = _sum(ok, lambda r: r["gt"]["u8_n"])
    out: dict[str, Any] = {
        "selected_mean": selected / len(ok),
        "selected_evaluable_mean": evaluable / len(ok),
        "selected_unknown_mean": unknown / len(ok),
        "u8_hit_mean": u8 / len(ok),
        "ge8_false_mean": ge8 / len(ok),
        "ge10_false_mean": ge10 / len(ok),
        "recall_u8_micro": safe_div(u8, gt_u8),
        "precision_u8_micro": safe_div(u8, evaluable),
        "false_ge8_frac_micro": safe_div(ge8, evaluable),
        "bins": {},
    }
    for name, _, _ in BIN_SPECS:
        gt = _sum(ok, lambda r, n=name: r["gt"]["bins"][n])
        hit = _sum(ok, lambda r, n=name: getter(r)["bins"][n]["hit_n"])
        out["bins"][name] = {
            "gt_mean": gt / len(ok),
            "hit_mean": hit / len(ok),
            "recall_micro": safe_div(hit, gt),
        }
    return out


def aggregate_pair_view(ok: list[dict[str, Any]], getter) -> dict[str, Any]:
    selected = _sum(ok, lambda r: getter(r)["selected_n"])
    evaluable = _sum(ok, lambda r: getter(r)["selected_evaluable_n"])
    unknown = _sum(ok, lambda r: getter(r)["selected_unknown_n"])
    u8 = _sum(ok, lambda r: getter(r)["u8_n"])
    ge8 = _sum(ok, lambda r: getter(r)["ge8_n"])
    ge10 = _sum(ok, lambda r: getter(r)["ge10_n"])
    return {
        "selected_mean": selected / len(ok),
        "selected_evaluable_mean": evaluable / len(ok),
        "selected_unknown_mean": unknown / len(ok),
        "u8_mean": u8 / len(ok),
        "ge8_false_mean": ge8 / len(ok),
        "ge10_false_mean": ge10 / len(ok),
        "precision_u8_micro": safe_div(u8, evaluable),
        "false_ge8_frac_micro": safe_div(ge8, evaluable),
    }


def aggregate_selection(ok: list[dict[str, Any]], getter) -> dict[str, Any]:
    out = {
        "residue": aggregate_residue_view(ok, lambda r: getter(r)["residue"]),
        "pair": aggregate_pair_view(ok, lambda r: getter(r)["pair"]),
        "provenance": {},
    }
    for source in ("atomwise_only", "route_only", "both"):
        # Provenance is always available for current V6B / exact Oracle. Keep
        # fail-closed default if an older checkpoint contract lacks it.
        if not all(source in getter(r).get("provenance", {}) for r in ok):
            continue
        out["provenance"][source] = {
            "residue": aggregate_residue_view(
                ok, lambda r, s=source: getter(r)["provenance"][s]["residue"]
            ),
            "pair": aggregate_pair_view(
                ok, lambda r, s=source: getter(r)["provenance"][s]["pair"]
            ),
        }
    return out


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "OK"]
    out: dict[str, Any] = {
        "complex_total_n": len(rows),
        "complex_ok_n": len(ok),
        "complex_skipped_n": len(rows) - len(ok),
        "skip_reasons": {},
        "skipped_complexes": [],
    }
    for r in rows:
        if r.get("status") != "OK":
            status = str(r.get("status"))
            out["skip_reasons"][status] = out["skip_reasons"].get(status, 0) + 1
            out["skipped_complexes"].append({
                "manifest_index": r.get("manifest_index"),
                "cache_root": r.get("cache_root"),
                "complex_id": r.get("complex_id"),
                "status": status,
            })
    if not ok:
        return out

    out["gt"] = {
        "u8_mean": _mean(ok, lambda r: r["gt"]["u8_n"]),
        "mapped_evaluable_res_mean": _mean(ok, lambda r: r["gt"]["mapped_evaluable_res_n"]),
        "protein_res_mean": _mean(ok, lambda r: r["gt"]["residue_total_n"]),
        "ligand_atom_mean": _mean(ok, lambda r: r["gt"]["ligand_atom_n"]),
        "u8_distribution": distribution([r["gt"]["u8_n"] for r in ok]),
    }

    current_broad = aggregate_residue_view(ok, lambda r: r["gate1"]["current_broad"])
    oracle_broad = aggregate_residue_view(ok, lambda r: r["gate1"]["oracle_broad_same_k"])
    # Broad recall denominator is GT U8; aggregate_residue_view already does it.
    out["gate1_broad_ceiling"] = {
        "current_broad": current_broad,
        "oracle_broad_same_k": oracle_broad,
        "broad_size_mean": _mean(ok, lambda r: r["gate1"]["broad_size_k"]),
        "u8_miss_before_broad_mean": _mean(ok, lambda r: r["gate1"]["u8_miss_before_broad_n"]),
        "u8_seen_by_broad_but_missed_current_sparse_mean": _mean(
            ok, lambda r: r["gate1"]["u8_seen_by_broad_but_missed_current_sparse_n"]
        ),
        "u8_seen_by_broad_but_missed_oracle_selector_mean": _mean(
            ok, lambda r: r["gate1"]["u8_seen_by_broad_but_missed_oracle_selector_n"]
        ),
    }
    out["gate1_broad_ceiling"]["ranking_regret_u8_recall"] = (
        None
        if current_broad["recall_u8_micro"] is None or oracle_broad["recall_u8_micro"] is None
        else float(oracle_broad["recall_u8_micro"] - current_broad["recall_u8_micro"])
    )

    out["current_sparse"] = aggregate_selection(ok, lambda r: r["current_sparse"])
    out["gate2_oracle"] = {
        "on_current_broad": aggregate_selection(
            ok, lambda r: r["gate2"]["oracle_selector_current_broad"]
        ),
        "on_oracle_broad_same_k": aggregate_selection(
            ok, lambda r: r["gate2"]["oracle_selector_oracle_broad_same_k"]
        ),
        "budget_current_broad": {
            key: _mean(ok, lambda r, k=key: r["gate2"]["budget_current_broad"].get(k, 0))
            for key in (
                "A", "R_broad", "configured_cap", "atom_budget", "per_lig",
                "atomwise_pair_target", "route_budget", "n_route_res", "lig_per_res",
                "u8_pair_available_mean_per_atom", "u8_pair_available_min_per_atom",
                "atomwise_forced_non_u8_slot_lb", "u8_res_available_in_broad",
                "route_forced_non_u8_res_slot_lb", "selector_pre_cap_unique_pair_n",
                "selector_post_cap_pair_n", "selector_cap_applied",
            )
        },
        "budget_oracle_broad_same_k": {
            key: _mean(ok, lambda r, k=key: r["gate2"]["budget_oracle_broad_same_k"].get(k, 0))
            for key in (
                "A", "R_broad", "configured_cap", "atom_budget", "per_lig",
                "atomwise_pair_target", "route_budget", "n_route_res", "lig_per_res",
                "u8_pair_available_mean_per_atom", "u8_pair_available_min_per_atom",
                "atomwise_forced_non_u8_slot_lb", "u8_res_available_in_broad",
                "route_forced_non_u8_res_slot_lb", "selector_pre_cap_unique_pair_n",
                "selector_post_cap_pair_n", "selector_cap_applied",
            )
        },
    }

    cur = out["current_sparse"]["residue"]
    oc = out["gate2_oracle"]["on_current_broad"]["residue"]
    oa = out["gate2_oracle"]["on_oracle_broad_same_k"]["residue"]
    out["gate2_oracle"]["selector_score_regret"] = {
        "u8_recall_gain_current_to_oracle_current_broad": (
            None if cur["recall_u8_micro"] is None or oc["recall_u8_micro"] is None
            else float(oc["recall_u8_micro"] - cur["recall_u8_micro"])
        ),
        "false_frac_drop_current_to_oracle_current_broad": (
            None if cur["false_ge8_frac_micro"] is None or oc["false_ge8_frac_micro"] is None
            else float(cur["false_ge8_frac_micro"] - oc["false_ge8_frac_micro"])
        ),
        "architecture_oracle_false_frac": oa["false_ge8_frac_micro"],
        "architecture_oracle_recall_u8": oa["recall_u8_micro"],
    }

    # Distribution evidence: fixed-fill contamination should be strongest when
    # the true U8 workspace is small relative to mandatory candidate fill.
    out["distributions"] = {
        "current_sparse_ge8_false_n": distribution([
            r["current_sparse"]["residue"]["ge8_n"] for r in ok
        ]),
        "oracle_current_broad_ge8_false_n": distribution([
            r["gate2"]["oracle_selector_current_broad"]["residue"]["ge8_n"] for r in ok
        ]),
        "oracle_oracle_broad_ge8_false_n": distribution([
            r["gate2"]["oracle_selector_oracle_broad_same_k"]["residue"]["ge8_n"] for r in ok
        ]),
        "broad_u8_miss_n": distribution([
            r["gate1"]["u8_miss_before_broad_n"] for r in ok
        ]),
    }
    gt_u8 = [float(r["gt"]["u8_n"]) for r in ok]
    lig_a = [float(r["gt"]["ligand_atom_n"]) for r in ok]
    out["correlations"] = {
        "gt_u8_vs_current_false_count_pearson": pearson(
            gt_u8, [float(r["current_sparse"]["residue"]["ge8_n"]) for r in ok]
        ),
        "gt_u8_vs_oracle_arch_false_count_pearson": pearson(
            gt_u8,
            [float(r["gate2"]["oracle_selector_oracle_broad_same_k"]["residue"]["ge8_n"]) for r in ok],
        ),
        "ligand_atom_n_vs_oracle_arch_false_count_pearson": pearson(
            lig_a,
            [float(r["gate2"]["oracle_selector_oracle_broad_same_k"]["residue"]["ge8_n"]) for r in ok],
        ),
    }

    def stratum(label: str, predicate) -> dict[str, Any]:
        ss = [r for r in ok if predicate(r)]
        if not ss:
            return {"n": 0}
        return {
            "n": len(ss),
            "gt_u8_mean": _mean(ss, lambda r: r["gt"]["u8_n"]),
            "broad_recall_u8_micro": aggregate_residue_view(ss, lambda r: r["gate1"]["current_broad"])["recall_u8_micro"],
            "current_false_frac": aggregate_selection(ss, lambda r: r["current_sparse"])["residue"]["false_ge8_frac_micro"],
            "oracle_arch_false_frac": aggregate_selection(
                ss, lambda r: r["gate2"]["oracle_selector_oracle_broad_same_k"]
            )["residue"]["false_ge8_frac_micro"],
            "oracle_arch_recall_u8": aggregate_selection(
                ss, lambda r: r["gate2"]["oracle_selector_oracle_broad_same_k"]
            )["residue"]["recall_u8_micro"],
        }

    out["strata_by_gt_u8_count"] = {
        "u8_le25": stratum("u8_le25", lambda r: r["gt"]["u8_n"] <= 25),
        "u8_26_40": stratum("u8_26_40", lambda r: 26 <= r["gt"]["u8_n"] <= 40),
        "u8_41_55": stratum("u8_41_55", lambda r: 41 <= r["gt"]["u8_n"] <= 55),
        "u8_ge56": stratum("u8_ge56", lambda r: r["gt"]["u8_n"] >= 56),
    }

    out["decision_thresholds"] = {
        "broad_total_pass": args.broad_total_pass,
        "broad_outer_pass": args.broad_outer_pass,
        "oracle_false_low": args.oracle_false_low,
        "oracle_false_high": args.oracle_false_high,
        "oracle_recall_pass": args.oracle_recall_pass,
        "note": "Engineering heuristics only; raw metrics are authoritative.",
    }
    out["decision"] = make_decision(out, args)
    return out


def make_decision(summary: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    g1 = summary["gate1_broad_ceiling"]
    cur_broad = g1["current_broad"]
    oracle_broad = g1["oracle_broad_same_k"]
    current_total = cur_broad["recall_u8_micro"] or 0.0
    current_outer = cur_broad["bins"]["7_8"]["recall_micro"] or 0.0
    cap_total = oracle_broad["recall_u8_micro"] or 0.0
    cap_outer = oracle_broad["bins"]["7_8"]["recall_micro"] or 0.0

    g2 = summary["gate2_oracle"]
    current = summary["current_sparse"]["residue"]
    oracle_current = g2["on_current_broad"]["residue"]
    oracle_arch = g2["on_oracle_broad_same_k"]["residue"]
    arch_false = oracle_arch["false_ge8_frac_micro"] or 0.0
    arch_recall = oracle_arch["recall_u8_micro"] or 0.0

    broad_pass = current_total >= args.broad_total_pass and current_outer >= args.broad_outer_pass
    capacity_pass = cap_total >= args.broad_total_pass and cap_outer >= args.broad_outer_pass

    evidence: list[str] = []
    actions: list[str] = []
    if not broad_pass:
        if capacity_pass:
            verdict = "BROAD_RANKING_BOTTLENECK"
            evidence.append(
                "Current Broad misses material U8/outer-shell residues, while a GT-ranked Broad of the same size has sufficient capacity."
            )
            actions += [
                "Do not shrink Broad or blame Sparse first.",
                "Prioritize Global/Route-to-Broad ranking semantics for U8 outer context, while preserving Broad size and Pairformer capacity.",
                "Workspace admission can still be added later, but it cannot recover residues that never enter Broad.",
            ]
        else:
            verdict = "BROAD_CAPACITY_BOTTLENECK"
            evidence.append(
                "Even a GT-ranked Broad of the same size fails the U8/7-8A ceiling heuristic."
            )
            actions += [
                "Broad candidate capacity/selection scope must be fixed before Sparse admission.",
                "Do not expect a Workspace8 head after Broad to recover missing targets.",
            ]
    else:
        if arch_false >= args.oracle_false_high:
            verdict = "SELECTOR_FIXED_FILL_ARCHITECTURE_BOTTLENECK"
            evidence.append(
                "Broad passes, but the exact current selector still produces high outside contamination under GT-perfect Broad and GT-perfect selector scores."
            )
            actions += [
                "Make 768 a true maximum capacity rather than a fill target.",
                "Change mandatory Top-K/Route quota admission to validity/confidence-gated variable-size admission.",
                "Keep Global/Broad/Pairformer/Sparse Cross and Distance supervision; add a separate heavy-aware Workspace8 admission readout instead of corrupting C-alpha distograms.",
            ]
        elif arch_false <= args.oracle_false_low and arch_recall >= args.oracle_recall_pass:
            verdict = "SELECTOR_SCORE_ADMISSION_BOTTLENECK"
            evidence.append(
                "Broad and the fixed selector structure are adequate under GT-perfect scores; the large current-vs-oracle gap is mainly a score/admission semantics problem."
            )
            actions += [
                "Keep Broad and fixed selector capacity initially.",
                "Add a separate heavy-aware Workspace8 admission readout from Pairformer representation; do not apply heavy-aware U8 loss directly to C-alpha distogram proximity.",
                "Use Route as coarse proposal/rescue evidence, not as an independently heavy-supervised classifier.",
            ]
        else:
            verdict = "MIXED_ADMISSION_AND_FIXED_FILL_BOTTLENECK"
            evidence.append(
                "Broad is adequate, but the GT-perfect fixed selector retains a non-trivial structural outside floor. Current scores add further avoidable contamination."
            )
            actions += [
                "Use a separate Workspace8 admission readout AND convert final admission to variable-size/validity-gated selection.",
                "Keep Distance heads and major trunk blocks unchanged.",
                "Route/atomwise branches should propose candidates; Workspace8 decides final residue admission; PF geometry assigns edges inside admitted residues.",
            ]

    return {
        "verdict": verdict,
        "broad_pass": broad_pass,
        "broad_capacity_pass": capacity_pass,
        "key_metrics": {
            "current_broad_recall_u8": current_total,
            "current_broad_recall_7_8": current_outer,
            "oracle_broad_same_k_recall_u8": cap_total,
            "oracle_broad_same_k_recall_7_8": cap_outer,
            "current_sparse_recall_u8": current["recall_u8_micro"],
            "current_sparse_false_ge8_frac": current["false_ge8_frac_micro"],
            "oracle_current_broad_recall_u8": oracle_current["recall_u8_micro"],
            "oracle_current_broad_false_ge8_frac": oracle_current["false_ge8_frac_micro"],
            "oracle_arch_recall_u8": oracle_arch["recall_u8_micro"],
            "oracle_arch_false_ge8_frac": oracle_arch["false_ge8_frac_micro"],
        },
        "evidence": evidence,
        "recommended_trunk_action": actions,
    }


def write_summary_csv(summary: dict[str, Any], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "metric", "value"])
        d = summary.get("decision", {})
        w.writerow(["decision", "verdict", d.get("verdict")])
        for k, v in d.get("key_metrics", {}).items():
            w.writerow(["decision", k, v])
        g1 = summary.get("gate1_broad_ceiling", {})
        for view in ("current_broad", "oracle_broad_same_k"):
            x = g1.get(view, {})
            for k in ("selected_mean", "u8_hit_mean", "recall_u8_micro", "precision_u8_micro", "false_ge8_frac_micro"):
                w.writerow([f"gate1.{view}", k, x.get(k)])
            for name, _, _ in BIN_SPECS:
                w.writerow([f"gate1.{view}.bin", f"{name}_recall", x.get("bins", {}).get(name, {}).get("recall_micro")])
        for view_name, x in (
            ("current_sparse", summary.get("current_sparse", {})),
            ("oracle_current_broad", summary.get("gate2_oracle", {}).get("on_current_broad", {})),
            ("oracle_oracle_broad", summary.get("gate2_oracle", {}).get("on_oracle_broad_same_k", {})),
        ):
            for level in ("residue", "pair"):
                z = x.get(level, {})
                for k in (
                    "selected_mean", "u8_hit_mean", "u8_mean", "ge8_false_mean", "ge10_false_mean",
                    "recall_u8_micro", "precision_u8_micro", "false_ge8_frac_micro",
                ):
                    if k in z:
                        w.writerow([f"gate2.{view_name}.{level}", k, z.get(k)])


def fmt_pct(x: float | None) -> str:
    return "NA" if x is None else f"{100.0 * x:.2f}%"


def fmt_num(x: float | None, digits: int = 2) -> str:
    return "NA" if x is None else f"{x:.{digits}f}"


def write_decision_report(summary: dict[str, Any], path: Path) -> None:
    d = summary.get("decision", {})
    g1 = summary.get("gate1_broad_ceiling", {})
    cur_b = g1.get("current_broad", {})
    cap_b = g1.get("oracle_broad_same_k", {})
    cur = summary.get("current_sparse", {}).get("residue", {})
    oc = summary.get("gate2_oracle", {}).get("on_current_broad", {}).get("residue", {})
    oa = summary.get("gate2_oracle", {}).get("on_oracle_broad_same_k", {}).get("residue", {})
    budget = summary.get("gate2_oracle", {}).get("budget_current_broad", {})

    lines = [
        "# Static Trunk Gate 1 + Gate 2 U8 Decision Report",
        "",
        f"- Valid complexes: **{summary.get('complex_ok_n', 0)} / {summary.get('complex_total_n', 0)}**",
        f"- Skipped: **{summary.get('complex_skipped_n', 0)}** — `{summary.get('skip_reasons', {})}`",
        f"- Decision: **{d.get('verdict', 'UNKNOWN')}**",
        "",
        "## Gate 1 — Broad U8 ceiling",
        "",
        "| Metric | Current Broad | GT-ranked Broad, same K |",
        "|---|---:|---:|",
        f"| Broad size / complex | {fmt_num(cur_b.get('selected_mean'))} | {fmt_num(cap_b.get('selected_mean'))} |",
        f"| U8 recall | {fmt_pct(cur_b.get('recall_u8_micro'))} | {fmt_pct(cap_b.get('recall_u8_micro'))} |",
        f"| 7–8 Å recall | {fmt_pct(cur_b.get('bins', {}).get('7_8', {}).get('recall_micro'))} | {fmt_pct(cap_b.get('bins', {}).get('7_8', {}).get('recall_micro'))} |",
        f"| 6–7 Å recall | {fmt_pct(cur_b.get('bins', {}).get('6_7', {}).get('recall_micro'))} | {fmt_pct(cap_b.get('bins', {}).get('6_7', {}).get('recall_micro'))} |",
        "",
        f"- U8 missed before Broad / complex: **{fmt_num(g1.get('u8_miss_before_broad_mean'))}**",
        f"- U8 seen by Broad but missed by current Sparse / complex: **{fmt_num(g1.get('u8_seen_by_broad_but_missed_current_sparse_mean'))}**",
        f"- U8 seen by Broad but still missed by GT-perfect current selector / complex: **{fmt_num(g1.get('u8_seen_by_broad_but_missed_oracle_selector_mean'))}**",
        "",
        "Interpretation: current-vs-GT-ranked Broad separates **ranking quality** from **Broad size/capacity**.",
        "",
        "## Gate 2 — exact current-selector Oracle floor",
        "",
        "| Metric | Current Sparse | GT selector on current Broad | GT selector + GT Broad same K |",
        "|---|---:|---:|---:|",
        f"| U8 recall | {fmt_pct(cur.get('recall_u8_micro'))} | {fmt_pct(oc.get('recall_u8_micro'))} | {fmt_pct(oa.get('recall_u8_micro'))} |",
        f"| U8 precision | {fmt_pct(cur.get('precision_u8_micro'))} | {fmt_pct(oc.get('precision_u8_micro'))} | {fmt_pct(oa.get('precision_u8_micro'))} |",
        f"| ≥8 false fraction | {fmt_pct(cur.get('false_ge8_frac_micro'))} | {fmt_pct(oc.get('false_ge8_frac_micro'))} | {fmt_pct(oa.get('false_ge8_frac_micro'))} |",
        f"| ≥8 false residues / complex | {fmt_num(cur.get('ge8_false_mean'))} | {fmt_num(oc.get('ge8_false_mean'))} | {fmt_num(oa.get('ge8_false_mean'))} |",
        f"| ≥10 false residues / complex | {fmt_num(cur.get('ge10_false_mean'))} | {fmt_num(oc.get('ge10_false_mean'))} | {fmt_num(oa.get('ge10_false_mean'))} |",
        "",
        "### Fixed-fill pressure under current Broad",
        "",
        f"- mean ligand atoms A: **{fmt_num(budget.get('A'))}**",
        f"- mean Broad residues R: **{fmt_num(budget.get('R_broad'))}**",
        f"- mean per-lig mandatory Top-K: **{fmt_num(budget.get('per_lig'))}**",
        f"- atomwise forced non-U8 slot lower bound / complex: **{fmt_num(budget.get('atomwise_forced_non_u8_slot_lb'))}**",
        f"- Route forced non-U8 residue-slot lower bound / complex: **{fmt_num(budget.get('route_forced_non_u8_res_slot_lb'))}**",
        f"- cap applied fraction (Oracle): **{fmt_pct(budget.get('selector_cap_applied'))}**",
        "",
        "The exact Oracle is more authoritative than the slot lower bounds because it reuses the unchanged `_select_static_edges()` merge/dedup/cap implementation.",
        "",
        "## Recommended Trunk action",
        "",
    ]
    for item in d.get("evidence", []):
        lines.append(f"- Evidence: {item}")
    for item in d.get("recommended_trunk_action", []):
        lines.append(f"- **Action:** {item}")
    lines += [
        "",
        "## Decision rule used",
        "",
        "The automatic verdict uses explicit engineering heuristics recorded in `gate12_summary.json`; raw metrics remain authoritative and the thresholds are not scientific constants.",
        "",
        "## Matched-evaluation contract",
        "",
        "Future comparisons should reuse the same manifest and verify the same skipped complex set. `skipped_complexes` and manifest SHA256 are saved in the JSON summary.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_outputs(rows: list[dict[str, Any]], args: argparse.Namespace, outdir: Path, *, metadata: dict[str, Any]) -> dict[str, Any]:
    rows = sorted(rows, key=lambda r: int(r.get("manifest_index", -1)))
    per_path = outdir / "gate12_per_complex.jsonl"
    with per_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = summarize(rows, args)
    summary.update(metadata)
    (outdir / "gate12_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_summary_csv(summary, outdir / "gate12_summary.csv")
    write_decision_report(summary, outdir / "gate12_decision_report.md")
    return summary


def worker_main(args: argparse.Namespace) -> int:
    outdir = Path(args.output_dir).expanduser().resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError(f"OUTPUT_DIR_NOT_EMPTY:{outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUESTED_BUT_UNAVAILABLE")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    roots = [str(Path(x).expanduser().resolve()) for x in args.cache_root]
    manifest_path = Path(args.manifest).expanduser().resolve()
    rows_all = load_manifest(manifest_path)
    validate_manifest(
        rows_all,
        roots,
        expected_size=int(args.manifest_size),
        expected_strategy=str(args.manifest_strategy),
    )
    indexed = [(i, row) for i, row in enumerate(rows_all)]
    indexed = [(i, row) for i, row in indexed if i % int(args.num_shards) == int(args.shard_index)]
    if not indexed:
        raise RuntimeError("EMPTY_SHARD")
    rows = [row for _, row in indexed]

    # Need seed sidecar before dataset loading. Read checkpoint cfg/run args first.
    checkpoint_pre, _ = checkpoint_static_state(checkpoint_path)
    cfg_pre = checkpoint_cfg_ns(checkpoint_pre)
    seed_sidecar = resolve_clean_seed_contract(checkpoint_pre, checkpoint_path, cfg_pre)
    first_item = next(manifest_items_with_clean_seed(rows[:1], seed_sidecar))
    checkpoint, model, cfg, seed_sidecar = build_model_and_cfg(checkpoint_path, device, first_item)

    items = manifest_items_with_clean_seed(rows, seed_sidecar)
    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for local_idx, ((manifest_index, manifest_row), item) in enumerate(zip(indexed, items), start=1):
            batch = prepare_batch(item, device)
            # Holo-derived labels are not built until AFTER this forward returns.
            with autocast_context(device):
                output = model(**static_kwargs(batch, device, cfg))
            stats = analyze_one(model=model, output=output, batch=batch, checkpoint=checkpoint)
            result = {
                "manifest_index": int(manifest_index),
                "complex_id": str(item.complex_id),
                "cache_root": str(item.meta.get("source_cache_root", "")),
                **stats,
            }
            results.append(result)
            if args.progress_every > 0 and local_idx % args.progress_every == 0:
                print(
                    f"[GATE12] shard={args.shard_index}/{args.num_shards} "
                    f"{local_idx}/{len(indexed)} manifest_index={manifest_index}",
                    flush=True,
                )

    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_optimizer_step": int(checkpoint.get("optimizer_step", -1)),
        "checkpoint_static_arch_update_step": int(checkpoint.get("static_arch_update_step", -1)),
        "manifest": str(manifest_path),
        "manifest_size": len(rows_all),
        "manifest_sha256": sha256_file(manifest_path),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "distance_semantics": {
            "residue_d_ws": "min(CA-like representative dmin, mapped residue-heavy-atom dmin)",
            "pair_d_ws": "min(ligand-atom to residue-representative distance, ligand-heavy-atom to residue-heavy-atom dmin when ligand atom is heavy)",
            "useful_workspace": "d < 8 A",
            "outside": "d >= 8 A on authoritative mapped/evaluable geometry",
            "bins_A": ["<4.5", "4.5-6", "6-7", "7-8", "8-9", "9-10", ">=10"],
        },
        "oracle_contract": {
            "selector_implementation": "exact model._select_static_edges()",
            "current_broad_oracle": "current Broad fixed; GT pair/residue scores only",
            "oracle_broad_same_k": "same per-complex Broad K; GT residue ranking; then exact selector with GT scores",
            "unknown_or_invalid_score": VERY_LOW_SCORE,
        },
    }
    summary = write_outputs(results, args, outdir, metadata=metadata)
    print(json.dumps(summary.get("decision", {}), indent=2, ensure_ascii=False), flush=True)
    print(f"OUTPUT_DIR={outdir}", flush=True)
    return 0


def orchestrator_main(args: argparse.Namespace) -> int:
    gpu_ids = [x.strip() for x in str(args.devices).split(",") if x.strip()]
    if not gpu_ids:
        return worker_main(args)
    outdir = Path(args.output_dir).expanduser().resolve()
    if outdir.exists() and any(outdir.iterdir()):
        raise RuntimeError(f"OUTPUT_DIR_NOT_EMPTY:{outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    shards_dir = outdir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    procs: list[tuple[int, subprocess.Popen, Any]] = []
    for i, gpu in enumerate(gpu_ids):
        shard_out = shards_dir / f"shard{i}"
        log_path = outdir / f"gpu{gpu}_shard{i}.log"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--checkpoint", args.checkpoint,
            "--manifest", args.manifest,
            "--manifest-size", str(args.manifest_size),
            "--manifest-strategy", args.manifest_strategy,
            "--device", "cuda",
            "--output-dir", str(shard_out),
            "--progress-every", str(args.progress_every),
            "--num-shards", str(len(gpu_ids)),
            "--shard-index", str(i),
            "--worker", "1",
            "--broad-total-pass", str(args.broad_total_pass),
            "--broad-outer-pass", str(args.broad_outer_pass),
            "--oracle-false-low", str(args.oracle_false_low),
            "--oracle-false-high", str(args.oracle_false_high),
            "--oracle-recall-pass", str(args.oracle_recall_pass),
        ]
        for root in args.cache_root:
            cmd += ["--cache-root", root]
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu
        log_fh = log_path.open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
        procs.append((i, p, log_fh))
        print(f"[LAUNCH] shard={i} physical_gpu={gpu} pid={p.pid} log={log_path}", flush=True)

    failed = []
    for i, p, log_fh in procs:
        rc = p.wait()
        log_fh.close()
        if rc != 0:
            failed.append((i, rc))
    if failed:
        raise RuntimeError(f"SHARD_FAILURES:{failed}; inspect {outdir}/gpu*_shard*.log")

    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    shard_meta: list[dict[str, Any]] = []
    for i in range(len(gpu_ids)):
        shard_out = shards_dir / f"shard{i}"
        p = shard_out / "gate12_per_complex.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row.get("cache_root")), str(row.get("complex_id")))
            if key in seen:
                raise RuntimeError(f"DUPLICATE_COMPLEX_ON_MERGE:{key}")
            seen.add(key)
            merged.append(row)
        shard_meta.append(json.loads((shard_out / "gate12_summary.json").read_text(encoding="utf-8")))

    if len(merged) != int(args.manifest_size):
        raise RuntimeError(f"MERGE_EXPECTED_{args.manifest_size}_ROWS_GOT:{len(merged)}")
    manifest_path = Path(args.manifest).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint, _ = checkpoint_static_state(checkpoint_path)
    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_optimizer_step": int(checkpoint.get("optimizer_step", -1)),
        "checkpoint_static_arch_update_step": int(checkpoint.get("static_arch_update_step", -1)),
        "manifest": str(manifest_path),
        "manifest_size": int(args.manifest_size),
        "manifest_sha256": sha256_file(manifest_path),
        "merge_mode": f"{len(gpu_ids)} GPU shards; exact per-complex merge",
        "physical_gpus": gpu_ids,
        "distance_semantics": shard_meta[0].get("distance_semantics", {}) if shard_meta else {},
        "oracle_contract": shard_meta[0].get("oracle_contract", {}) if shard_meta else {},
    }
    summary = write_outputs(merged, args, outdir, metadata=metadata)
    print("\n===== GATE12 FINAL DECISION =====")
    print(json.dumps(summary.get("decision", {}), indent=2, ensure_ascii=False))
    print(f"\nREPORT={outdir / 'gate12_decision_report.md'}")
    print(f"SUMMARY={outdir / 'gate12_summary.json'}")
    print(f"PER_COMPLEX={outdir / 'gate12_per_complex.jsonl'}")
    return 0


def main() -> int:
    args = parse_args()
    if int(args.num_shards) < 1 or not (0 <= int(args.shard_index) < int(args.num_shards)):
        raise ValueError("INVALID_SHARD_CONFIG")
    if args.devices and args.worker:
        raise ValueError("WORKER_MUST_NOT_RECEIVE_DEVICES")
    return orchestrator_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
