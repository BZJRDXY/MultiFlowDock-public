#!/usr/bin/env python3
from __future__ import annotations

"""Shared real-cache/checkpoint helpers for Static Trunk V5 acceptance."""

from collections import defaultdict
import json
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, Iterable

import torch

from multiflowdock.data.cache_dataset import CacheGraphDataset
from multiflowdock.data.collate import collate_packed
from multiflowdock.data.static_trunk_features import build_static_trunk_forward_inputs
from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.train.static_trunk_losses import (
    STATIC_RETRIEVAL_RAW_KEYS,
    compute_static_trunk_losses,
    derive_static_retrieval_rates,
)


REQUIRED_SIDECARS = (
    "protein_esm_sidecar.pt",
    "protein_atom_static.pt",
    "energy_sidecar.pt",
    "rdkit_torsion_sidecar.pt",
    "protein_flex_topology_sidecar.pt",
    "interaction_sidecar.pt",
)
OPTIONAL_ENDPOINT_SIDECARS = (
    "coflow_alignment_sidecar.pt",
    "coflow_bridge_sidecar.pt",
    "coflow_mapping_sidecar.pt",
    "coflow_decoy_template.pt",
    "coflow_global_anchor_sidecar.pt",
    "coflow_loss_mask.pt",
    "coflow_flex_endpoint_sidecar.pt",
    "coflow_region_mechanism_sidecar.pt",
    "coflow_path_probe_sidecar.pt",
)
V4_ARCHITECTURE_ID = "global_distogram_v4_factorized_pairmixer_pairformer6_endpoint_contract_v4"
V5_ARCHITECTURE_ID = "global_distogram_v5_global_belief_recycle3_pairformer6_endpoint_contract_v5"
V6_ARCHITECTURE_ID = (
    "global_distogram_v6_anchorfree_residue_"
    "recovery_pairformer6_endpoint_contract_v6"
)
V6C_ARCHITECTURE_ID = (
    "global_distogram_v6c_anchorfree_workspace8_"
    "pairformer6_endpoint_contract_v6c"
)


def load_excluded_ids(paths: Iterable[str | Path]) -> set[str]:
    excluded: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(path)
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            value = raw_line.split("#", 1)[0].strip()
            if value:
                excluded.add(value)
    return excluded


def checkpoint_architecture(checkpoint: dict[str, Any]) -> str:
    cfg = checkpoint.get("cfg", {})
    cfg = cfg if isinstance(cfg, dict) else {}
    return str(checkpoint.get("static_architecture_id") or cfg.get("static_architecture_id") or "")


def checkpoint_static_state(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    # Project-produced checkpoints include config and RNG metadata in addition
    # to tensors.  PyTorch 2.6+ defaults to weights_only=True, which rejects
    # that trusted training-state payload.
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint is not a dictionary: {path}")
    raw = checkpoint.get("model", checkpoint)
    if not isinstance(raw, dict):
        raise RuntimeError(f"Checkpoint has no model state: {path}")
    state: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not torch.is_tensor(value):
            continue
        normalized = str(key)
        if normalized.startswith("module."):
            normalized = normalized[len("module.") :]
        if normalized.startswith("static_trunk."):
            state[normalized[len("static_trunk.") :]] = value
    if not state:
        raise RuntimeError(f"Checkpoint contains no static_trunk tensors: {path}")
    return checkpoint, state


def build_fixed_manifest(
    cache_roots: list[str],
    output: str | Path,
    *,
    total: int = 256,
    seed: int = 20260722,
    strategy: str = "cost_stratified",
    excluded_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if total < len(cache_roots) or total % len(cache_roots) != 0:
        raise ValueError("Fixed audit total must be divisible by the number of cache roots.")
    per_root = total // len(cache_roots)
    rng = random.Random(int(seed))
    rows: list[dict[str, Any]] = []
    excluded_ids = {str(value) for value in (excluded_ids or set())}
    strategy = str(strategy).strip().lower()
    if strategy not in {"random", "cost_stratified", "high_cost"}:
        raise ValueError(f"Unknown manifest strategy: {strategy}")

    def cost_proxy(root: str, complex_id: str) -> int:
        parent = Path(root) / complex_id
        total_bytes = 0
        for name, divisor in (
            ("graph.pt", 1),
            ("protein_esm_sidecar.pt", 4),
            ("energy_sidecar.pt", 4),
            ("coflow_alignment_sidecar.pt", 4),
            ("coflow_flex_endpoint_sidecar.pt", 4),
        ):
            try:
                total_bytes += int((parent / name).stat().st_size) // divisor
            except OSError:
                pass
        return max(1, total_bytes)

    for root in cache_roots:
        dataset = CacheGraphDataset(root, require_ok=True)
        ids = [str(value) for value in dataset.ids if str(value) not in excluded_ids]
        if len(ids) < per_root:
            raise RuntimeError(f"Root {root} has only {len(ids)} valid complexes; need {per_root}.")
        ranked = sorted(((cost_proxy(root, cid), cid) for cid in ids), key=lambda row: (row[0], row[1]))
        if strategy == "random":
            chosen = list(ranked)
            rng.shuffle(chosen)
            chosen = chosen[:per_root]
        elif strategy == "high_cost":
            chosen = ranked[-per_root:]
        else:
            # One deterministic random draw from each cost quantile ensures
            # small/medium/large A x R cases are represented in the same audit.
            chosen = []
            for slot in range(per_root):
                start = slot * len(ranked) // per_root
                end = max(start + 1, (slot + 1) * len(ranked) // per_root)
                chosen.append(rng.choice(ranked[start:end]))
        rows.extend(
            {
                "cache_root": str(Path(root)),
                "complex_id": cid,
                "cost_proxy_bytes": int(cost),
                "manifest_strategy": strategy,
            }
            for cost, cid in chosen
        )
    rng.shuffle(rows)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        normalized = dict(row)
        normalized["cache_root"] = str(Path(row["cache_root"]))
        normalized["complex_id"] = str(row["complex_id"])
        rows.append(normalized)
    if not rows:
        raise RuntimeError(f"Empty fixed audit manifest: {path}")
    return rows


def validate_manifest(
    rows: list[dict[str, Any]],
    cache_roots: list[str],
    *,
    expected_size: int,
    expected_strategy: str | None = None,
) -> None:
    expected_roots = {str(Path(root)) for root in cache_roots}
    actual_roots = {row["cache_root"] for row in rows}
    if len(rows) != int(expected_size):
        raise RuntimeError(f"Manifest size mismatch: expected {expected_size}, found {len(rows)}")
    if actual_roots != expected_roots:
        raise RuntimeError(
            f"Manifest roots mismatch: expected={sorted(expected_roots)} actual={sorted(actual_roots)}"
        )
    keys = [(row["cache_root"], row["complex_id"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError("Fixed audit manifest contains duplicate root/complex entries.")
    if expected_strategy is not None:
        strategies = {str(row.get("manifest_strategy", "")) for row in rows}
        if strategies != {str(expected_strategy)}:
            raise RuntimeError(
                "Manifest strategy mismatch: "
                f"expected={expected_strategy!r} actual={sorted(strategies)!r}. "
                "Use a new manifest path instead of silently reusing an older random manifest."
            )


def manifest_items(rows: list[dict[str, Any]]) -> Iterable[Any]:
    by_root: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_root[row["cache_root"]].append(row["complex_id"])
    lookup: dict[tuple[str, str], Any] = {}
    for root, ids in by_root.items():
        dataset = CacheGraphDataset(
            root,
            ids=ids,
            require_ok=True,
            sidecar_names=REQUIRED_SIDECARS,
            optional_sidecar_names=OPTIONAL_ENDPOINT_SIDECARS,
            strict_sidecars=True,
        )
        for index in range(len(dataset)):
            item = dataset[index]
            item.meta = dict(item.meta)
            item.meta.setdefault("source_cache_root", str(Path(root)))
            item.meta.setdefault("source_root_name", Path(root).name)
            lookup[(str(Path(root)), item.complex_id)] = item
    for row in rows:
        key = (str(Path(row["cache_root"])), row["complex_id"])
        if key not in lookup:
            raise RuntimeError(f"Manifest item was filtered or missing: {key}")
        yield lookup[key]


def prepare_batch(item: Any, device: torch.device) -> Any:
    return collate_packed([item]).to(device)


def static_kwargs(batch: Any, device: torch.device, cfg: Any | None = None) -> dict[str, Any]:
    # Existing V5 checkpoints/audits were trained with graph seed geometry.
    # Clean min-energy-seed runs must opt in explicitly rather than changing
    # the semantics of fixed matched audits for an in-progress legacy run.
    static = build_static_trunk_forward_inputs(batch, device=device)
    kwargs = {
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
        "edge_anchor_res_index": static.edge_anchor_res_index,
        "edge_anchor_res_weight": static.edge_anchor_res_weight,
        "anchor_batch": static.anchor_batch,
        "sidecar_esm_res_emb": static.sidecar_esm_res_emb,
        "rotatable_bonds": static.rotatable_bonds,
        "torsion_group_tid": getattr(batch, "torsion_group_tid", None),
        "torsion_group_index": getattr(batch, "torsion_group_index", None),
        "sidecar_lig_partial_charge": getattr(batch, "sidecar_lig_partial_charge", None),
        "sidecar_lig_is_hbond_donor": getattr(batch, "sidecar_lig_is_hbond_donor", None),
        "sidecar_lig_is_hbond_acceptor": getattr(batch, "sidecar_lig_is_hbond_acceptor", None),
        "sidecar_lig_is_aromatic": getattr(batch, "sidecar_lig_is_aromatic", None),
        "sidecar_lig_is_hydrophobe": getattr(batch, "sidecar_lig_is_hydrophobe", None),
    }
    if cfg is not None:
        kwargs["workspace8_stage"] = str(getattr(cfg, "static_workspace8_stage", "DISABLED"))
        kwargs["workspace8_threshold_logit"] = float(
            getattr(cfg, "static_workspace8_threshold_logit", 0.0)
        )
    return kwargs


def materialize_and_load(
    model: StaticApoLigandPriorTrunk,
    state: dict[str, torch.Tensor],
    batch: Any,
    device: torch.device,
    *,
    allowed_missing_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    model.eval().to(device)
    with torch.no_grad():
        model(**static_kwargs(batch, device))
    incompatible = model.load_state_dict(state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    disallowed = [key for key in missing if not key.startswith(allowed_missing_prefixes)]
    if disallowed or unexpected:
        raise RuntimeError(
            f"Static checkpoint load mismatch: disallowed_missing={disallowed[:20]} "
            f"unexpected={unexpected[:20]}"
        )
    return {
        "source_tensors": len(state),
        "loaded_tensors": len(state) - len(unexpected),
        "missing": missing,
        "unexpected": unexpected,
    }


def static_trunk_from_checkpoint_cfg(
    checkpoint: dict[str, Any],
) -> StaticApoLigandPriorTrunk:
    """Rebuild only the Static Trunk using its frozen checkpoint config.

    This utility intentionally mirrors the Static construction arguments in
    ``SE3TorsionField``.  It is audit-only: it does not construct the Dynamic
    model, alter checkpoint tensors, or accept a fallback architecture.
    """

    raw_cfg = checkpoint.get("cfg", {})
    cfg = raw_cfg if isinstance(raw_cfg, dict) else {}

    def _value(name: str, default: Any) -> Any:
        return cfg.get(name, default)

    raw_centers = _value(
        "static_global_distance_bin_centers",
        StaticApoLigandPriorTrunk.DEFAULT_GLOBAL_DISTANCE_CENTERS,
    )
    if isinstance(raw_centers, str):
        centers = tuple(
            float(value.strip())
            for value in raw_centers.split(",")
            if value.strip()
        )
    else:
        centers = tuple(float(value) for value in raw_centers)
    return StaticApoLigandPriorTrunk(
        center_enabled=bool(_value("static_center_enabled", False)),
        hidden=int(_value("static_trunk_hidden", 256)),
        pair_hidden=int(_value("static_trunk_pair_hidden", 160)),
        context_hidden=int(_value("static_trunk_context_hidden", 224)),
        protein_layers=int(_value("static_trunk_protein_layers", 8)),
        ligand_layers=int(_value("static_trunk_ligand_layers", 6)),
        cross_layers=int(_value("static_trunk_cross_layers", 8)),
        max_refined_edges=int(_value("static_trunk_max_refined_edges", 768)),
        recycle_steps=int(_value("static_trunk_recycle_steps", 3)),
        recycle_detach=(
            bool(_value("static_trunk_recycle_detach", True))
            and not bool(_value("static_trunk_recycle_full_grad", False))
        ),
        intra_recycle_steps=int(_value("static_trunk_intra_recycle_steps", 3)),
        global_recycle_steps=int(_value("static_trunk_global_recycle_steps", 1)),
        sparse_recycle_steps=int(_value("static_trunk_sparse_recycle_steps", 3)),
        global_recycle_detach=bool(
            _value("static_trunk_global_recycle_detach", True)
        ),
        global_recycle_full_grad=bool(
            _value("static_trunk_global_recycle_full_grad", False)
        ),
        global_recycle_feedback_hidden=int(
            _value("static_trunk_global_recycle_feedback_hidden", 320)
        ),
        global_recycle_feedback_dropout=float(
            _value("static_trunk_global_recycle_feedback_dropout", 0.10)
        ),
        global_recycle_feedback_chunk_size=int(
            _value("static_trunk_global_recycle_feedback_chunk_size", 4096)
        ),
        global_recycle_pair_scale=float(
            _value("static_trunk_global_recycle_pair_scale", 0.01)
        ),
        global_recycle_distance_scale=float(
            _value("static_trunk_global_recycle_distance_scale", 0.01)
        ),
        global_recycle_route_scale=float(
            _value("static_trunk_global_recycle_route_scale", 0.01)
        ),
        global_distance_bin_centers=centers,
        global_distogram_rank=int(_value("static_global_distogram_rank", 24)),
        global_distogram_chunk_size=int(
            _value("static_global_distogram_chunk_size", 128)
        ),
        global_route_topm=int(_value("static_global_route_topm", 4)),
        global_route_sigma=float(_value("static_global_route_sigma", 8.0)),
        global_route_residue_quota=float(
            _value("static_global_route_residue_quota", 0.30)
        ),
        residue_proximity_cutoff=float(
            _value("static_residue_proximity_cutoff", 8.0)
        ),
        residue_proximity_softness=float(
            _value("static_residue_proximity_softness", 1.0)
        ),
        ligand_spatial_k=int(_value("static_ligand_spatial_k", 12)),
        ligand_spatial_radius=float(_value("static_ligand_spatial_radius", 8.0)),
        ligand_geometry_dropout=float(
            _value("static_ligand_geometry_dropout", 0.20)
        ),
        ligand_torsion_path_decay=float(
            _value("static_ligand_torsion_path_decay", 0.70)
        ),
        global_pair_mixer_layers=int(_value("static_global_pair_mixer_layers", 4)),
        global_pair_mixer_hidden=int(_value("static_global_pair_mixer_hidden", 128)),
        global_pair_mixer_transition_mult=int(
            _value("static_global_pair_mixer_transition_mult", 4)
        ),
        global_pair_mixer_dropout=float(_value("static_global_pair_mixer_dropout", 0.0)),
        global_pair_mixer_residual_scale=float(
            _value("static_global_pair_mixer_residual_scale", 0.01)
        ),
        global_pair_mixer_checkpointing=bool(
            _value("static_global_pair_mixer_checkpointing", True)
        ),
        global_pair_mixer_token_chunk_size=int(
            _value("static_global_pair_mixer_token_chunk_size", 16)
        ),
        global_pair_mixer_edge_chunk_size=int(
            _value("static_global_pair_mixer_edge_chunk_size", 2048)
        ),
        global_pair_mixer_residue_k=int(
            _value("static_global_pair_mixer_residue_k", 24)
        ),
        pairformer_layers=int(_value("static_pairformer_layers", 6)),
        pairformer_heads=int(_value("static_pairformer_heads", 4)),
        pairformer_triangle_hidden=int(
            _value("static_pairformer_triangle_hidden", 32)
        ),
        pairformer_attention_chunk_size=int(
            _value("static_pairformer_attention_chunk_size", 16)
        ),
        pairformer_broad_min_res=int(_value("static_pairformer_broad_min_res", 96)),
        pairformer_broad_max_res=int(_value("static_pairformer_broad_max_res", 192)),
        pairformer_broad_res_fraction=float(
            _value("static_pairformer_broad_res_fraction", 0.30)
        ),
        pairformer_activation_checkpointing=bool(
            _value("static_pairformer_activation_checkpointing", False)
        ),
        pocket_pooling=str(_value("static_pocket_pooling", "topk_mean")),
        pocket_pool_topm=int(_value("static_pocket_pool_topm", 4)),
        workspace8_enabled=bool(_value("static_workspace8_enabled", False)),
        workspace8_head_variant=str(
            _value("static_workspace8_head_variant", "small_v1")
        ),
        workspace8_threshold_logit=float(
            _value("static_workspace8_threshold_logit", 0.0)
        ),
        workspace8_selector_protocol=str(
            _value("static_workspace8_selector_protocol", "threshold_v1")
        ),
        workspace8_tau_low_logit=float(
            _value("static_workspace8_tau_low_logit", -0.5)
        ),
        checkpoint_cross_blocks=bool(
            _value("static_trunk_checkpoint_cross_blocks", True)
        ),
        checkpoint_protein_tail=bool(
            _value("static_trunk_checkpoint_protein_tail", True)
        ),
    )


def loss_config(
    checkpoint: dict[str, Any] | None = None,
    *,
    selector_diagnostics: bool = False,
) -> SimpleNamespace:
    raw_cfg = checkpoint.get("cfg", {}) if isinstance(checkpoint, dict) else {}
    source_cfg = raw_cfg if isinstance(raw_cfg, dict) else {}

    def _value(name: str, default: Any) -> Any:
        return source_cfg.get(name, default)

    return SimpleNamespace(
        static_require_complete_ligand_endpoint=True,
        static_min_holo_res_valid_frac=float(
            _value("static_min_holo_res_valid_frac", 0.50)
        ),
        static_min_holo_res_valid_n=int(_value("static_min_holo_res_valid_n", 16)),
        static_min_valid_pair_n=int(_value("static_min_valid_pair_n", 128)),
        static_coverage_full_frac=float(_value("static_coverage_full_frac", 0.90)),
        static_coverage_weight_floor=float(
            _value("static_coverage_weight_floor", 0.25)
        ),
        static_distance_pairformer_refine_weight=float(
            _value("static_distance_pairformer_refine_weight", 0.25)
        ),
        static_distance_pairformer_refine_warmup_updates=0,
        static_distance_pairformer_refine_ramp_updates=0,
        static_distance_sparse_refine_weight=float(
            _value("static_distance_sparse_refine_weight", 0.25)
        ),
        static_distance_sparse_refine_warmup_updates=0,
        static_distance_sparse_refine_ramp_updates=0,
        static_pocket_positive_cutoff=float(
            _value("static_pocket_positive_cutoff", 6.0)
        ),
        static_pocket_core_cutoff=float(_value("static_pocket_core_cutoff", 4.5)),
        static_pocket_far_cutoff=float(_value("static_pocket_far_cutoff", 10.0)),
        static_pocket_hard_positive_k=int(
            _value("static_pocket_hard_positive_k", 8)
        ),
        static_pocket_hard_negative_k=int(
            _value("static_pocket_hard_negative_k", 16)
        ),
        static_pocket_retrieval_margin=float(
            _value("static_pocket_retrieval_margin", 0.5)
        ),
        static_pocket_local_margin=float(_value("static_pocket_local_margin", 0.5)),
        static_global_route_sigma=float(_value("static_global_route_sigma", 8.0)),
        static_pf_selector_diagnostics=bool(selector_diagnostics),
        w_static_pf_selector_rank=0.0,
        static_pf_selector_rank_positive_cutoff=float(
            _value("static_pf_selector_rank_positive_cutoff", 6.0)
        ),
        static_pf_selector_rank_far_cutoff=float(
            _value("static_pf_selector_rank_far_cutoff", 10.0)
        ),
        static_pf_selector_rank_hard_positive_k=int(
            _value("static_pf_selector_rank_hard_positive_k", 4)
        ),
        static_pf_selector_rank_hard_negative_k=int(
            _value("static_pf_selector_rank_hard_negative_k", 8)
        ),
    )


def evaluate_output(
    output: Any,
    batch: Any,
    *,
    checkpoint: dict[str, Any] | None = None,
    selector_diagnostics: bool = False,
) -> dict[str, float]:
    payload = compute_static_trunk_losses(
        static=output,
        batch=batch,
        cfg=loss_config(
            checkpoint,
            selector_diagnostics=selector_diagnostics,
        ),
        optimizer_step=0,
        static_arch_update_step=0,
    )
    return {key: float(value) for key, value in payload["stats"].items() if isinstance(value, (int, float))}


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()


def additive_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {"sample_n": float(len(rows))}
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if not values:
            continue
        if key.endswith(("_sum", "_n", "_count")) or key in {
            "static_recycle_matched_n",
            "static_recycle_transition_n",
        }:
            out[key] = float(sum(values))
        else:
            out[key] = float(sum(values) / len(values))
    for pass_index in range(3):
        n = out.get("static_recycle_matched_n", 0.0)
        recall_n = out.get(f"static_recycle_pass{pass_index}_recall20_n", 0.0)
        if n > 0:
            out[f"pass{pass_index}_top1_dcc"] = out.get(
                f"static_recycle_pass{pass_index}_top1_dcc_sum", 0.0
            ) / n
            out[f"pass{pass_index}_good_rate"] = out.get(
                f"static_recycle_pass{pass_index}_top1_good_count", 0.0
            ) / n
            out[f"pass{pass_index}_bad_rate"] = out.get(
                f"static_recycle_pass{pass_index}_top1_bad_count", 0.0
            ) / n
            for k in (1, 3, 5, 10):
                out[f"pass{pass_index}_top{k}_hit"] = out.get(
                    f"static_recycle_pass{pass_index}_top{k}_hit_count", 0.0
                ) / n
        if recall_n > 0:
            out[f"pass{pass_index}_recall20"] = out.get(
                f"static_recycle_pass{pass_index}_recall20_sum", 0.0
            ) / recall_n
    transition_n = out.get("static_recycle_transition_n", 0.0)
    rescue_n = out.get("static_recycle_rescue_eligible_count", 0.0)
    harm_n = out.get("static_recycle_harm_eligible_count", 0.0)
    strict_rescue_n = out.get("static_recycle_strict_rescue_eligible_count", 0.0)
    strict_harm_n = out.get("static_recycle_strict_harm_eligible_count", 0.0)
    if rescue_n > 0:
        out["rescue_rate"] = out.get("static_recycle_rescue_count", 0.0) / rescue_n
    if harm_n > 0:
        out["harm_rate"] = out.get("static_recycle_harm_count", 0.0) / harm_n
    if strict_rescue_n > 0:
        out["strict_rescue_rate"] = out.get("static_recycle_strict_rescue_count", 0.0) / strict_rescue_n
    if strict_harm_n > 0:
        out["strict_harm_rate"] = out.get("static_recycle_strict_harm_count", 0.0) / strict_harm_n
    if transition_n > 0:
        out["improved_rate"] = out.get("static_recycle_improved_count", 0.0) / transition_n
    return out


def pooled_static_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    """Pool Static raw numerators first, then derive rates exactly once.

    Fixed-manifest comparison must not average per-complex recall, precision,
    or coverage-weighted loss ratios.  The returned payload deliberately
    retains raw components so a later audit can recompute every published
    selector/Sparse claim.
    """

    raw = {
        key: float(sum(float(row.get(key, 0.0) or 0.0) for row in rows))
        for key in STATIC_RETRIEVAL_RAW_KEYS
    }
    summary: dict[str, float] = {"sample_n": float(len(rows)), **raw}
    derive_static_retrieval_rates(summary)
    return summary


def write_json(path: str | Path, value: Any) -> None:
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
