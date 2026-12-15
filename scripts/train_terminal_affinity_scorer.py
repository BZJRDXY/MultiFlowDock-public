#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.data import CacheGraphDataset, MultiCacheGraphDataset, collate_packed, list_complex_ids
from multiflowdock.data.cache_dataset import _infer_pdb_id_from_complex_id, _parse_pdbbind_affinity_index
from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.models.terminal_affinity_scorer import (
    TerminalAffinityScorerConfig,
    TerminalAffinityValueScorer,
    count_trainable_parameters,
    terminal_affinity_loss,
)


DEFAULT_SIDECARS = [
    "protein_esm_sidecar.pt",
    "protein_atom_static.pt",
    "energy_sidecar.pt",
    "rdkit_torsion_sidecar.pt",
    "protein_flex_topology_sidecar.pt",
    "interaction_sidecar.pt",
]
DEFAULT_OPTIONAL_SIDECARS = [
    "coflow_alignment_sidecar.pt",
    "coflow_bridge_sidecar.pt",
    "coflow_flex_endpoint_sidecar.pt",
    "coflow_region_mechanism_sidecar.pt",
    "coflow_path_probe_sidecar.pt",
]

AFFINITY_MONITOR_KEYS = (
    "loss_total",
    "loss_value",
    "loss_nll",
    "loss_type",
    "mae",
    "rmse",
    "label_n",
    "type_acc",
    "pred_mean",
    "target_mean",
    "w_affinity_nll_effective",
    "n_edges",
    "static_edge_frac",
    "contact_edge_frac",
    "clash_edge_frac",
    "near_edge_frac",
    "shell_edge_frac",
    "static_prior_edge_frac",
    "static_global_view_used",
    "far_context_edge_frac",
    "local_eq_atomsite_used",
    "local_eq_pool_edge_frac",
    "atom_site_valid_frac",
    "protein_atom_feat_used",
    "protein_atom_feat_valid_frac",
    "protein_atom_feat_source_cold_frac",
    "sidechain_flag_used",
    "backbone_flag_used",
    "ligand_chem_used",
    "ligand_deformation_used",
    "torsion_quad_used",
    "atom_site_clash_frac",
    "res_edge_dist_mean",
    "res_edge_contact_frac_4p5",
    "res_edge_far_frac_gt20",
    "atom_min_dist_mean",
    "atom_min_dist_lt1_frac",
    "atom_min_dist_lt2_frac",
    "atom_min_dist_gt19_frac",
    "atom_contact_frac_3p5",
    "atom_contact_frac_4p5",
    "raw_lig_res_min_dist",
    "raw_lig_res_contact4p5_pair_count",
    "raw_lig_res_contact10_res_count",
    "raw_lig_res_contact10_res_frac",
    "raw_lig_prot_atom_min_dist",
    "raw_lig_prot_atom_contact4p5_pair_count",
    "raw_lig_prot_atom_contact4p5_atom_count",
    "raw_lig_prot_atom_contact4p5_atom_frac",
    "deformation_proxy_mean",
    "deformation_proxy_max",
)


def _parse_scalar(text: str) -> Any:
    s = str(text).strip()
    if s.lower() in {"true", "yes", "on"}:
        return True
    if s.lower() in {"false", "no", "off"}:
        return False
    if s.lower() in {"null", "none"}:
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        if any(c in s for c in [".", "e", "E"]):
            return float(s)
        return int(s)
    except Exception:
        return s


def _load_simple_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    data: Dict[str, Any] = {}
    current: Optional[str] = None
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.startswith((" ", "\t")) and current:
            item = line.strip()
            if item.startswith("- "):
                data.setdefault(current, []).append(_parse_scalar(item[2:]))
            continue
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().replace("-", "_")
        val = val.strip()
        if val == "":
            data[key] = []
            current = key
        else:
            data[key] = _parse_scalar(val)
            current = None
    return data


def _expand_config_argv(argv: list[str]) -> list[str]:
    cfg_paths: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--config":
            cfg_paths.append(argv[i + 1])
            i += 2
        elif a.startswith("--config="):
            cfg_paths.append(a.split("=", 1)[1])
            i += 1
        else:
            rest.append(a)
            i += 1
    prefix: list[str] = []
    for path in cfg_paths:
        for k, v in _load_simple_yaml(path).items():
            if v is None:
                continue
            opt = "--" + str(k)
            if isinstance(v, bool):
                if v:
                    prefix.append(opt)
            elif isinstance(v, list):
                prefix.append(opt)
                prefix.extend(str(x) for x in v)
            else:
                prefix.extend([opt, str(v)])
    return prefix + rest


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train terminal PDBbind-only CoFlowDock affinity value scorer.")
    p.add_argument("--config", action="append", default=[])
    p.add_argument("--cache_roots", nargs="*", default=None)
    p.add_argument("--cache_root", default="")
    p.add_argument("--outdir", required=True)
    p.add_argument("--static_ckpt", required=True, help="Checkpoint containing static_trunk.* tensors.")
    p.add_argument(
        "--static_ckpt_refresh_dir",
        default="",
        help="Optional locator/generator output directory. When set with --static_ckpt_refresh_every_epochs > 0, reload the newest static_trunk.* checkpoint at epoch boundaries.",
    )
    p.add_argument(
        "--static_ckpt_refresh_every_epochs",
        type=int,
        default=0,
        help="Reload the frozen Static Trunk from --static_ckpt_refresh_dir every N affinity epochs. 0 disables refresh.",
    )
    p.add_argument("--resume", default="", help="Resume a terminal affinity scorer checkpoint.")
    p.add_argument("--affinity_index_path", required=True)
    p.add_argument("--use_only_labeled_samples", type=int, default=1, choices=[0, 1])
    p.add_argument("--dedup_pdb", type=int, default=1, choices=[0, 1])
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--sidecar_names", nargs="*", default=DEFAULT_SIDECARS)
    p.add_argument("--optional_sidecar_names", nargs="*", default=DEFAULT_OPTIONAL_SIDECARS)
    p.add_argument("--strict_sidecars", type=int, default=0, choices=[0, 1])
    p.add_argument("--device", default="cuda")
    p.add_argument("--ddp", action="store_true")
    p.add_argument(
        "--ddp_find_unused_parameters",
        type=int,
        default=1,
        choices=[0, 1],
        help="Keep enabled for optional sigma/type/geometry branches whose losses may be inactive during warmup or sparse batches.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps_per_epoch", type=int, default=0)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--amp_dtype", default="bf16", choices=["bf16", "fp16"])
    p.add_argument("--log_every_steps", type=int, default=20, help="Write structured affinity step diagnostics to metrics.jsonl every N global steps; set 0 to disable.")
    p.add_argument("--save_every_steps", type=int, default=1000)
    p.add_argument("--save_latest_every_steps", type=int, default=100)
    p.add_argument("--static_trunk_use_esm", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_hidden", type=int, default=256)
    p.add_argument("--static_trunk_pair_hidden", type=int, default=160)
    p.add_argument("--static_trunk_context_hidden", type=int, default=224)
    p.add_argument("--static_trunk_protein_layers", type=int, default=8)
    p.add_argument("--static_trunk_ligand_layers", type=int, default=6)
    p.add_argument("--static_trunk_cross_layers", type=int, default=8)
    p.add_argument("--static_trunk_recycle_steps", type=int, default=3)
    p.add_argument(
        "--static_trunk_global_recycle_steps",
        type=int,
        default=0,
        choices=[0, 1, 3],
        help="0=derive from the Static checkpoint architecture; explicit values must match it.",
    )
    p.add_argument("--static_trunk_recycle_detach", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_max_refined_edges", type=int, default=768)
    p.add_argument("--static_global_distance_bin_centers", type=str, default="2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,30,32,36,40,48")
    p.add_argument("--static_global_distogram_rank", type=int, default=24)
    p.add_argument("--static_global_distogram_chunk_size", type=int, default=128)
    p.add_argument("--static_global_route_topm", type=int, default=4)
    p.add_argument("--static_global_route_sigma", type=float, default=8.0)
    p.add_argument("--static_global_route_residue_quota", type=float, default=0.30)
    p.add_argument("--static_trunk_checkpoint_cross_blocks", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_checkpoint_protein_tail", type=int, default=0, choices=[0, 1])
    p.add_argument("--affinity_single_dim", type=int, default=352)
    p.add_argument("--affinity_pair_dim", type=int, default=352)
    p.add_argument("--affinity_ffn_dim", type=int, default=672)
    p.add_argument("--affinity_layers", type=int, default=5)
    p.add_argument("--affinity_dropout", type=float, default=0.05)
    p.add_argument("--affinity_geom_rbf_n", type=int, default=32)
    p.add_argument("--affinity_geom_dmax", type=float, default=20.0)
    p.add_argument("--affinity_crop_radius", type=float, default=10.0)
    p.add_argument("--affinity_max_pair_edges", type=int, default=4096)
    p.add_argument("--affinity_pair_radius", type=float, default=10.0)
    p.add_argument("--affinity_contact_radius", type=float, default=4.5)
    p.add_argument("--affinity_static_top_edges", type=int, default=768)
    p.add_argument("--affinity_far_context_edges", type=int, default=256)
    p.add_argument("--affinity_predict_sigma", type=int, default=1, choices=[0, 1])
    p.add_argument("--use_protein_atom_site", type=int, default=1, choices=[0, 1])
    p.add_argument("--atom_site_topk", type=int, default=8)
    p.add_argument("--atom_site_rbf_n", type=int, default=16)
    p.add_argument("--atom_site_hidden", type=int, default=128)
    p.add_argument("--atom_site_dim", type=int, default=192)
    p.add_argument("--atom_site_prot_feat_dim", type=int, default=32)
    p.add_argument("--use_local_equivariant_atom_site", type=int, default=1, choices=[0, 1])
    p.add_argument("--local_eq_channels", type=int, default=32)
    p.add_argument("--use_ligand_strain", type=int, default=1, choices=[0, 1])
    p.add_argument("--ligand_strain_hidden", type=int, default=128)
    p.add_argument("--ligand_strain_dim", type=int, default=192)
    p.add_argument("--ligand_torsion_rbf_n", type=int, default=16)
    p.add_argument("--ligand_bond_attr_dim", type=int, default=8)
    p.add_argument("--use_ligand_chem", type=int, default=1, choices=[0, 1])
    p.add_argument("--use_protein_atom_feat", type=int, default=1, choices=[0, 1])
    p.add_argument(
        "--trust_cold_prot_atom_feature_order",
        type=int,
        default=0,
        choices=[0, 1],
        help="Use prot_atom_feat/sidechain/backbone flags with coflow_cold_protein_atom_pos_holo_aligned only if atom order was audited.",
    )
    p.add_argument("--init_value_bias_from_labels", type=int, default=1, choices=[0, 1])
    p.add_argument("--w_affinity_value", type=float, default=1.0)
    p.add_argument("--w_affinity_nll", type=float, default=0.01)
    p.add_argument("--affinity_nll_warmup_epochs", type=int, default=1)
    p.add_argument("--w_affinity_type_binary", type=float, default=0.03)
    p.add_argument("--affinity_huber_beta", type=float, default=1.0)
    p.add_argument("--train_binding_likelihood", type=int, default=0, choices=[0, 1], help="Reserved future 10M module; not implemented in v1.")
    return p


def setup_ddp(args: argparse.Namespace) -> tuple[int, int, int, torch.device]:
    if not args.ddp:
        device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
        return 0, 1, 0, device
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device(f"cuda:{local}")
    else:
        device = torch.device("cpu")
    return rank, world, local, device


def is_main(rank: int) -> bool:
    return int(rank) == 0


def _cache_roots(args: argparse.Namespace) -> list[str]:
    roots = [str(x) for x in (args.cache_roots or []) if str(x).strip()]
    if not roots and str(args.cache_root).strip():
        roots = [str(args.cache_root)]
    if not roots:
        raise RuntimeError("Set --cache_root or --cache_roots.")
    return roots


def _labeled_ids_by_root(cache_roots: Iterable[str], index_path: str, *, dedup_pdb: bool) -> Dict[str, list[str]]:
    labels = _parse_pdbbind_affinity_index(index_path)
    seen: set[str] = set()
    out: Dict[str, list[str]] = {}
    for root in cache_roots:
        ids: list[str] = []
        for cid in list_complex_ids(Path(root)):
            pdb = _infer_pdb_id_from_complex_id(cid)
            if not pdb or pdb not in labels:
                continue
            if dedup_pdb and pdb in seen:
                continue
            seen.add(pdb)
            ids.append(cid)
        out[str(Path(root))] = ids
    return out


def _make_dataset(args: argparse.Namespace, cache_roots: list[str]):
    ids_by_root = None
    if bool(args.use_only_labeled_samples):
        ids_by_root = _labeled_ids_by_root(cache_roots, args.affinity_index_path, dedup_pdb=bool(args.dedup_pdb))
    if len(cache_roots) == 1:
        ds = CacheGraphDataset(
            cache_roots[0],
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=bool(args.strict_sidecars),
            ids=(ids_by_root or {}).get(str(Path(cache_roots[0])), None),
            enable_affinity_labels=True,
            affinity_index_path=args.affinity_index_path,
        )
    else:
        ds = MultiCacheGraphDataset(
            cache_roots,
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=bool(args.strict_sidecars),
            ids_by_root=ids_by_root,
            enable_affinity_labels=True,
            affinity_index_path=args.affinity_index_path,
        )
    if int(args.overfit) > 0:
        ds = ds.subset_first(int(args.overfit))
    return ds, ids_by_root


def _affinity_label_stats(ids_by_root: Optional[Dict[str, list[str]]], index_path: str) -> Dict[str, float]:
    labels = _parse_pdbbind_affinity_index(index_path)
    vals: list[float] = []
    type_counts = {"kd_ki_like": 0, "ic50_like": 0}
    if ids_by_root:
        for ids in ids_by_root.values():
            for cid in ids:
                rec = labels.get(_infer_pdb_id_from_complex_id(cid))
                if rec is None:
                    continue
                vals.append(float(rec.get("p_affinity", 0.0)))
                cls = int(rec.get("affinity_type_class_id", -1))
                if cls == 2:
                    type_counts["ic50_like"] += 1
                elif cls in (0, 1):
                    type_counts["kd_ki_like"] += 1
    else:
        for rec in labels.values():
            vals.append(float(rec.get("p_affinity", 0.0)))
            cls = int(rec.get("affinity_type_class_id", -1))
            if cls == 2:
                type_counts["ic50_like"] += 1
            elif cls in (0, 1):
                type_counts["kd_ki_like"] += 1
    if not vals:
        return {"label_count": 0.0, "label_mean": float("nan"), "label_std": float("nan"), **{k: float(v) for k, v in type_counts.items()}}
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1)
    return {
        "label_count": float(len(vals)),
        "label_mean": float(mean),
        "label_std": float(math.sqrt(max(var, 0.0))),
        **{k: float(v) for k, v in type_counts.items()},
    }


def _static_kwargs(static_trunk: StaticApoLigandPriorTrunk, batch: Any, device: torch.device, *, use_esm: bool) -> Dict[str, Any]:
    def pick(name: str):
        v = getattr(batch, name, None)
        return v.to(device=device, non_blocking=True) if torch.is_tensor(v) else None

    prot_res_feat = pick("prot_res_feat")
    esm = pick("sidecar_esm_res_emb") if use_esm else None
    prot_res_feat_in = prot_res_feat
    if (
        use_esm
        and torch.is_tensor(prot_res_feat)
        and torch.is_tensor(esm)
        and int(esm.shape[0]) == int(prot_res_feat.shape[0])
    ):
        # Match SE3TorsionField._run_static_trunk exactly for checkpoint compatibility.
        prot_res_feat_in = torch.cat([prot_res_feat, esm], dim=-1)
    return dict(
        lig_atom_feat=pick("lig_atom_feat"),
        lig_atom_pos_seed=pick("lig_atom_pos_seed"),
        lig_bond_edge_index=pick("lig_bond_edge_index"),
        atom_batch=pick("atom_batch"),
        n_atom=pick("n_atom"),
        prot_res_feat=prot_res_feat_in,
        prot_res_pos=pick("prot_res_pos"),
        res_batch=pick("res_batch"),
        prot_res_edge_index=pick("prot_res_edge_index"),
        edge_anchor_res_index=pick("edge_anchor_res_index"),
        edge_anchor_res_weight=pick("edge_anchor_res_weight"),
        anchor_batch=pick("anchor_batch"),
        sidecar_esm_res_emb=esm,
        rotatable_bonds=pick("rotatable_bonds"),
        torsion_group_tid=pick("torsion_group_tid"),
        torsion_group_index=pick("torsion_group_index"),
        sidecar_lig_partial_charge=pick("sidecar_lig_partial_charge"),
        sidecar_lig_is_hbond_donor=pick("sidecar_lig_is_hbond_donor"),
        sidecar_lig_is_hbond_acceptor=pick("sidecar_lig_is_hbond_acceptor"),
        sidecar_lig_is_aromatic=pick("sidecar_lig_is_aromatic"),
        sidecar_lig_is_hydrophobe=pick("sidecar_lig_is_hydrophobe"),
    )


def _candidate_lig_pos(batch: Any, device: torch.device) -> torch.Tensor:
    n_atom = int(getattr(batch, "atom_batch").numel())
    for name in ("coflow_v05_target_lig_holo_pos_apo", "coflow_ligand_holo_pos_apo", "lig_atom_pos_crystal", "lig_atom_pos_proj"):
        v = getattr(batch, name, None)
        if torch.is_tensor(v) and v.ndim == 2 and int(v.shape[0]) == n_atom and int(v.shape[-1]) == 3:
            vv = v.to(device=device, dtype=torch.float32, non_blocking=True)
            if name.startswith("coflow") and float(vv.abs().sum().detach().cpu().item()) <= 0.0:
                continue
            return vv
    raise RuntimeError("No candidate/holo ligand coordinates found in batch.")


def _candidate_res_pos(batch: Any, device: torch.device) -> torch.Tensor:
    apo = getattr(batch, "prot_res_pos").to(device=device, dtype=torch.float32, non_blocking=True)
    holo = getattr(batch, "coflow_holo_res_pos", None)
    valid = getattr(batch, "coflow_holo_res_valid", None)
    if torch.is_tensor(holo) and holo.shape == apo.shape:
        h = holo.to(device=device, dtype=torch.float32, non_blocking=True)
        if torch.is_tensor(valid) and int(valid.numel()) == int(apo.shape[0]):
            m = valid.to(device=device, dtype=torch.bool).view(-1, 1)
            return torch.where(m, h, apo)
        if float(h.abs().sum().detach().cpu().item()) > 0.0:
            return h
    return apo


def _optional_batch_tensor(batch: Any, name: str, device: torch.device, *, dtype: Optional[torch.dtype] = None) -> Optional[torch.Tensor]:
    v = getattr(batch, name, None)
    if not torch.is_tensor(v):
        return None
    return v.to(device=device, dtype=dtype, non_blocking=True) if dtype is not None else v.to(device=device, non_blocking=True)


def _candidate_prot_atom_inputs(batch: Any, device: torch.device, *, trust_cold_feature_order: bool = False) -> Dict[str, Optional[torch.Tensor]]:
    cold_pos = _optional_batch_tensor(batch, "coflow_cold_protein_atom_pos_holo_aligned", device, dtype=torch.float32)
    cold_valid = _optional_batch_tensor(batch, "coflow_cold_protein_atom_valid", device)
    cold_res = _optional_batch_tensor(batch, "coflow_cold_protein_atom_res_index", device, dtype=torch.long)
    cold_batch = _optional_batch_tensor(batch, "coflow_cold_protein_atom_batch", device, dtype=torch.long)
    cold_feat = _optional_batch_tensor(batch, "coflow_cold_protein_atom_feat", device, dtype=torch.float32)
    cold_feat_valid = _optional_batch_tensor(batch, "coflow_cold_protein_atom_feat_valid", device)
    cold_is_sidechain = _optional_batch_tensor(batch, "coflow_cold_protein_atom_is_sidechain", device)
    cold_is_backbone = _optional_batch_tensor(batch, "coflow_cold_protein_atom_is_backbone", device)
    use_cold = (
        torch.is_tensor(cold_pos)
        and torch.is_tensor(cold_res)
        and int(cold_pos.ndim) == 2
        and int(cold_pos.shape[-1]) == 3
        and int(cold_pos.shape[0]) > 0
        and int(cold_res.numel()) == int(cold_pos.shape[0])
        and (not torch.is_tensor(cold_valid) or bool(cold_valid.bool().any()))
    )
    if use_cold:
        n = int(cold_pos.shape[0])
        prot_atom_is_sidechain = None
        prot_atom_is_backbone = None
        prot_atom_feat = None
        feat_valid_frac = 0.0
        feat_source_cold = 0.0
        if torch.is_tensor(cold_feat) and cold_feat.ndim == 2 and int(cold_feat.shape[0]) == n and int(cold_feat.shape[-1]) > 0:
            if torch.is_tensor(cold_feat_valid) and int(cold_feat_valid.numel()) == n:
                vf = cold_feat_valid.to(device=device).view(-1).bool()
                feat_valid_frac = float(vf.to(torch.float32).mean().detach().cpu().item()) if int(vf.numel()) else 0.0
                if bool(vf.any()):
                    prot_atom_feat = cold_feat
                    feat_source_cold = 1.0
            else:
                prot_atom_feat = cold_feat
                feat_valid_frac = 1.0
                feat_source_cold = 1.0
        if torch.is_tensor(cold_is_sidechain) and int(cold_is_sidechain.numel()) == n:
            prot_atom_is_sidechain = cold_is_sidechain
        if torch.is_tensor(cold_is_backbone) and int(cold_is_backbone.numel()) == n:
            prot_atom_is_backbone = cold_is_backbone
        if prot_atom_feat is None and trust_cold_feature_order:
            prot_atom_is_sidechain = _optional_batch_tensor(batch, "prot_atom_is_sidechain", device)
            prot_atom_is_backbone = _optional_batch_tensor(batch, "prot_atom_is_backbone", device)
            prot_atom_feat = _optional_batch_tensor(batch, "prot_atom_feat", device, dtype=torch.float32)
            if not (torch.is_tensor(prot_atom_is_sidechain) and int(prot_atom_is_sidechain.numel()) == n):
                prot_atom_is_sidechain = None
            if not (torch.is_tensor(prot_atom_is_backbone) and int(prot_atom_is_backbone.numel()) == n):
                prot_atom_is_backbone = None
            if not (torch.is_tensor(prot_atom_feat) and int(prot_atom_feat.shape[0]) == n):
                prot_atom_feat = None
            else:
                feat_valid_frac = 1.0
                feat_source_cold = 0.0
        return {
            "candidate_prot_atom_pos": cold_pos,
            "prot_atom_res_index": cold_res,
            "prot_atom_batch": cold_batch,
            "prot_atom_valid": cold_valid,
            "prot_atom_feat": prot_atom_feat,
            "prot_atom_is_sidechain": prot_atom_is_sidechain,
            "prot_atom_is_backbone": prot_atom_is_backbone,
            "_aux_stats": {
                "protein_atom_feat_valid_frac": float(feat_valid_frac),
                "protein_atom_feat_source_cold_frac": float(feat_source_cold),
            },
        }
    return {
        "candidate_prot_atom_pos": _optional_batch_tensor(batch, "prot_atom_pos", device, dtype=torch.float32),
        "prot_atom_res_index": _optional_batch_tensor(batch, "prot_atom_res_index", device, dtype=torch.long),
        "prot_atom_batch": _optional_batch_tensor(batch, "prot_atom_batch", device, dtype=torch.long),
        "prot_atom_valid": None,
        "prot_atom_feat": _optional_batch_tensor(batch, "prot_atom_feat", device, dtype=torch.float32),
        "prot_atom_is_sidechain": _optional_batch_tensor(batch, "prot_atom_is_sidechain", device),
        "prot_atom_is_backbone": _optional_batch_tensor(batch, "prot_atom_is_backbone", device),
        "_aux_stats": {
            "protein_atom_feat_valid_frac": 1.0,
            "protein_atom_feat_source_cold_frac": 0.0,
        },
    }


STATIC_V4_ARCHITECTURE_ID = "global_distogram_v4_factorized_pairmixer_pairformer6_endpoint_contract_v4"
STATIC_V5_ARCHITECTURE_ID = "global_distogram_v5_global_belief_recycle3_pairformer6_endpoint_contract_v5"
STATIC_V5_PARAMETER_PREFIXES = (
    "global_recycle_pair_adapter.",
    "global_recycle_distance_adapter.",
    "global_recycle_route_adapter.",
    "global_recycle_pair_scale",
    "global_recycle_distance_scale",
    "global_recycle_route_scale",
)


def _load_ckpt_payload(path: str) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint payload: {type(checkpoint).__name__}")
    return checkpoint


def _static_checkpoint_architecture(checkpoint: Dict[str, Any]) -> str:
    cfg = checkpoint.get("cfg", {})
    if not isinstance(cfg, dict):
        cfg = vars(cfg) if hasattr(cfg, "__dict__") else {}
    return str(checkpoint.get("static_architecture_id") or cfg.get("static_architecture_id") or "")


def _static_checkpoint_global_recycle_steps(path: str) -> tuple[str, int]:
    architecture = _static_checkpoint_architecture(_load_ckpt_payload(path))
    if architecture == STATIC_V4_ARCHITECTURE_ID:
        return architecture, 1
    if architecture == STATIC_V5_ARCHITECTURE_ID:
        return architecture, 3
    raise RuntimeError(
        "Terminal scorers require an explicitly versioned Static V4 or V5 checkpoint; "
        f"got architecture={architecture!r} from {path}. Recalibrate from a trained V4/V5 Trunk "
        "instead of freezing partially random Static modules."
    )


def build_static_trunk(
    args: argparse.Namespace, *, checkpoint_path: str | None = None
) -> StaticApoLigandPriorTrunk:
    global_centers = tuple(
        float(value.strip())
        for value in str(
            getattr(
                args,
                "static_global_distance_bin_centers",
                "2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,30,32,36,40,48",
            )
        ).split(",")
        if value.strip()
    )
    requested_global_steps = int(getattr(args, "static_trunk_global_recycle_steps", 0))
    source_architecture = ""
    if checkpoint_path:
        source_architecture, checkpoint_global_steps = _static_checkpoint_global_recycle_steps(checkpoint_path)
        if requested_global_steps not in (0, checkpoint_global_steps):
            raise RuntimeError(
                "Static global recycle override conflicts with checkpoint architecture: "
                f"requested={requested_global_steps} architecture={source_architecture} "
                f"requires={checkpoint_global_steps}"
            )
        requested_global_steps = checkpoint_global_steps
    elif requested_global_steps == 0:
        raise RuntimeError("build_static_trunk requires checkpoint_path when global recycle steps are auto-derived")
    trunk = StaticApoLigandPriorTrunk(
        hidden=int(args.static_trunk_hidden),
        pair_hidden=int(args.static_trunk_pair_hidden),
        context_hidden=int(args.static_trunk_context_hidden),
        protein_layers=int(args.static_trunk_protein_layers),
        ligand_layers=int(args.static_trunk_ligand_layers),
        cross_layers=int(args.static_trunk_cross_layers),
        max_refined_edges=int(args.static_trunk_max_refined_edges),
        recycle_steps=int(args.static_trunk_recycle_steps),
        intra_recycle_steps=int(args.static_trunk_recycle_steps),
        global_recycle_steps=int(requested_global_steps),
        sparse_recycle_steps=int(args.static_trunk_recycle_steps),
        recycle_detach=bool(args.static_trunk_recycle_detach),
        global_distance_bin_centers=global_centers,
        global_distogram_rank=int(getattr(args, "static_global_distogram_rank", 24)),
        global_distogram_chunk_size=int(getattr(args, "static_global_distogram_chunk_size", 128)),
        global_route_topm=int(getattr(args, "static_global_route_topm", 4)),
        global_route_sigma=float(getattr(args, "static_global_route_sigma", 8.0)),
        global_route_residue_quota=float(getattr(args, "static_global_route_residue_quota", 0.30)),
        checkpoint_cross_blocks=bool(args.static_trunk_checkpoint_cross_blocks),
        checkpoint_protein_tail=bool(args.static_trunk_checkpoint_protein_tail),
    )
    trunk.static_source_architecture_id = source_architecture
    return trunk


def _load_ckpt_model(path: str) -> Dict[str, torch.Tensor]:
    ckpt = _load_ckpt_payload(path)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        return ckpt["model"]
    if isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
        return ckpt["state_dict"]
    return ckpt


def load_static_weights(
    static_trunk: StaticApoLigandPriorTrunk,
    path: str,
    *,
    require_global_distogram: bool = True,
) -> Dict[str, Any]:
    source_architecture, expected_global_steps = _static_checkpoint_global_recycle_steps(path)
    actual_global_steps = int(getattr(static_trunk, "global_recycle_steps", -1))
    if actual_global_steps != expected_global_steps:
        raise RuntimeError(
            "Static checkpoint/model architecture mismatch: "
            f"checkpoint={source_architecture} requires global_recycle_steps={expected_global_steps}, "
            f"model has {actual_global_steps}"
        )
    src = _load_ckpt_model(path)
    sub: Dict[str, torch.Tensor] = {}
    for k, v in src.items():
        kk = str(k)
        if kk.startswith("module."):
            kk = kk[len("module.") :]
        if kk.startswith("static_trunk.") and torch.is_tensor(v):
            sub[kk[len("static_trunk.") :]] = v
    global_distogram_loaded = (
        "global_lig_bin_proj.weight" in sub
        and "global_res_bin_proj.weight" in sub
        and "global_distogram_to_pair.1.weight" in sub
    )
    if require_global_distogram and not global_distogram_loaded:
        raise RuntimeError(
            "The terminal scorer requires a trained route-free global-distogram "
            "Static Trunk checkpoint. The supplied checkpoint is from the retired "
            "route-first Trunk (or lacks static_trunk.global_* tensors). Train or "
            "migrate the new Trunk first; do not freeze random global heads."
        )
    if source_architecture == STATIC_V5_ARCHITECTURE_ID:
        missing_v5_source = [
            prefix for prefix in STATIC_V5_PARAMETER_PREFIXES
            if not any(key == prefix or key.startswith(prefix) for key in sub)
        ]
        if missing_v5_source:
            raise RuntimeError(
                "Static V5 checkpoint is missing required Global Belief Recycle tensors: "
                f"{missing_v5_source}"
            )
    incompatible = static_trunk.load_state_dict(sub, strict=False)
    disallowed_missing = list(getattr(incompatible, "missing_keys", []))
    if source_architecture == STATIC_V4_ARCHITECTURE_ID:
        disallowed_missing = [
            key for key in disallowed_missing
            if not key.startswith(STATIC_V5_PARAMETER_PREFIXES)
        ]
    if disallowed_missing or getattr(incompatible, "unexpected_keys", []):
        raise RuntimeError(
            "Terminal Static checkpoint load mismatch: "
            f"missing={disallowed_missing[:20]} unexpected={list(getattr(incompatible, 'unexpected_keys', []))[:20]}"
        )
    return {
        "loaded": int(len(sub) - len(getattr(incompatible, "unexpected_keys", []))),
        "missing": int(len(getattr(incompatible, "missing_keys", []))),
        "unexpected": int(len(getattr(incompatible, "unexpected_keys", []))),
        "source_tensors": int(len(sub)),
        "global_distogram_loaded": int(global_distogram_loaded),
        "source_architecture": source_architecture,
        "global_recycle_steps": int(expected_global_steps),
    }


def _latest_static_checkpoint(path: str | Path) -> str:
    root = Path(path)
    if not str(path).strip() or not root.exists():
        return ""
    if root.is_file():
        return str(root)
    candidates: list[Path] = []
    for pattern in ("ckpt_latest.pt", "ckpt_step*.pt", "ckpt_epoch*.pt", "ckpt_safe_latest.pt"):
        candidates.extend(root.glob(pattern))
    candidates = [p for p in candidates if p.is_file() and not p.name.endswith(".tmp")]
    if not candidates:
        return ""
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return str(candidates[0])


def save_ckpt(path: Path, scorer: torch.nn.Module, opt: torch.optim.Optimizer, args: argparse.Namespace, epoch: int, step: int) -> None:
    model = scorer.module if hasattr(scorer, "module") else scorer
    payload = {
        "schema": "coflowdock_terminal_affinity_scorer_v1",
        "epoch": int(epoch),
        "global_step": int(step),
        "scorer": model.state_dict(),
        "opt": opt.state_dict(),
        "args": vars(args),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_scorer_resume(scorer: torch.nn.Module, opt: Optional[torch.optim.Optimizer], path: str, device: torch.device) -> tuple[int, int]:
    if not str(path).strip():
        return 0, 0
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("scorer", ckpt.get("model", None)) if isinstance(ckpt, dict) else None
    if not isinstance(state, dict):
        raise RuntimeError(f"Checkpoint does not contain scorer/model state: {path}")
    target = scorer.module if hasattr(scorer, "module") else scorer
    target.load_state_dict(state, strict=True)
    if opt is not None and isinstance(ckpt, dict) and isinstance(ckpt.get("opt"), dict):
        opt.load_state_dict(ckpt["opt"])
    return int(ckpt.get("epoch", -1)) + 1, int(ckpt.get("global_step", 0))


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    if vx <= 0 or vy <= 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(vx * vy)


def _stat_tensor(
    values: Dict[str, float],
    counts: Optional[Dict[str, float]],
    keys: Iterable[str],
    device: torch.device,
) -> torch.Tensor:
    rows = []
    for key in keys:
        val = values.get(key, float("nan"))
        cnt = 1.0 if counts is None else float(counts.get(key, 0.0))
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)) or cnt <= 0.0:
            rows.append([0.0, 0.0])
        else:
            rows.append([float(val), float(cnt)])
    if not rows:
        return torch.zeros((0, 2), device=device, dtype=torch.float64)
    return torch.tensor(rows, device=device, dtype=torch.float64)


def _distributed_mean_stats(
    values: Dict[str, float],
    keys: Iterable[str],
    device: torch.device,
    world: int,
    *,
    counts: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    key_list = list(keys)
    packed = _stat_tensor(values, counts, key_list, device)
    if int(world) > 1 and dist.is_available() and dist.is_initialized() and int(packed.numel()) > 0:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    out: Dict[str, float] = {}
    for key, row in zip(key_list, packed.detach().cpu().tolist()):
        val_sum, cnt = float(row[0]), float(row[1])
        if cnt > 0.0:
            out[key] = val_sum / cnt
    return out


def _distributed_sum(value: float, device: torch.device, world: int) -> float:
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    if int(world) > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def _gather_float_lists(local_values: list[float], world: int) -> list[float]:
    if int(world) <= 1 or not (dist.is_available() and dist.is_initialized()):
        return list(local_values)
    gathered: list[list[float]] = [list() for _ in range(int(world))]
    dist.all_gather_object(gathered, list(local_values))
    out: list[float] = []
    for vals in gathered:
        out.extend(float(x) for x in vals)
    return out


def train(args: argparse.Namespace) -> None:
    if int(args.train_binding_likelihood) != 0:
        raise RuntimeError("Binding Likelihood is reserved for a future 10M module and is intentionally not implemented/trained in v1.")
    rank, world, local, device = setup_ddp(args)
    random.seed(int(args.seed) + rank)
    torch.manual_seed(int(args.seed) + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed) + rank)
    outdir = Path(args.outdir)
    if is_main(rank):
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "run_config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    if world > 1:
        dist.barrier()

    cache_roots = _cache_roots(args)
    ds, ids_by_root = _make_dataset(args, cache_roots)
    label_stats = _affinity_label_stats(ids_by_root, args.affinity_index_path)
    if int(args.batch_size) != 1 and is_main(rank):
        print("[AFFINITY][WARN] batch_size > 1 is not the recommended first-run mode; confirm prot_atom_res_index is globally collated before trusting atom-site metrics.", flush=True)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=int(args.seed), drop_last=False) if world > 1 else None
    dl = DataLoader(ds, batch_size=int(args.batch_size), shuffle=(sampler is None), sampler=sampler, num_workers=int(args.num_workers), pin_memory=True, collate_fn=collate_packed, drop_last=False)
    steps_per_epoch = int(args.steps_per_epoch) if int(args.steps_per_epoch) > 0 else len(dl)

    static_trunk = build_static_trunk(args, checkpoint_path=str(args.static_ckpt)).to(device)
    static_trunk.eval()
    # Materialize LazyLinear modules before loading the frozen trunk state.
    warm = next(iter(dl))
    with torch.no_grad():
        _ = static_trunk(**_static_kwargs(static_trunk, warm, device, use_esm=bool(args.static_trunk_use_esm)))
    active_static_ckpt = str(args.static_ckpt)
    load_report = load_static_weights(static_trunk, active_static_ckpt)
    static_trunk.eval()
    for p in static_trunk.parameters():
        p.requires_grad_(False)

    scorer_cfg = TerminalAffinityScorerConfig(
        static_hidden=int(args.static_trunk_hidden),
        static_pair_hidden=int(args.static_trunk_pair_hidden),
        single_dim=int(args.affinity_single_dim),
        pair_dim=int(args.affinity_pair_dim),
        ffn_dim=int(args.affinity_ffn_dim),
        n_layers=int(args.affinity_layers),
        geom_rbf_n=int(args.affinity_geom_rbf_n),
        geom_dmax=float(args.affinity_geom_dmax),
        crop_radius=float(args.affinity_crop_radius),
        max_pair_edges=int(args.affinity_max_pair_edges),
        pair_radius=float(args.affinity_pair_radius),
        contact_radius=float(args.affinity_contact_radius),
        static_top_edges=int(args.affinity_static_top_edges),
        far_context_edges=int(args.affinity_far_context_edges),
        dropout=float(args.affinity_dropout),
        predict_sigma=bool(args.affinity_predict_sigma),
        type_num_classes=2,
        use_protein_atom_site=bool(args.use_protein_atom_site),
        atom_site_topk=int(args.atom_site_topk),
        atom_site_rbf_n=int(args.atom_site_rbf_n),
        atom_site_hidden=int(args.atom_site_hidden),
        atom_site_dim=int(args.atom_site_dim),
        atom_site_prot_feat_dim=int(args.atom_site_prot_feat_dim),
        use_local_equivariant_atom_site=bool(args.use_local_equivariant_atom_site),
        local_eq_channels=int(args.local_eq_channels),
        use_ligand_strain=bool(args.use_ligand_strain),
        ligand_strain_hidden=int(args.ligand_strain_hidden),
        ligand_strain_dim=int(args.ligand_strain_dim),
        ligand_torsion_rbf_n=int(args.ligand_torsion_rbf_n),
        ligand_bond_attr_dim=int(args.ligand_bond_attr_dim),
        use_ligand_chem=bool(args.use_ligand_chem),
        use_protein_atom_feat=bool(args.use_protein_atom_feat),
    )
    scorer = TerminalAffinityValueScorer(scorer_cfg).to(device)
    if bool(args.init_value_bias_from_labels) and not str(args.resume).strip() and math.isfinite(float(label_stats.get("label_mean", float("nan")))):
        target_model = scorer
        with torch.no_grad():
            target_model.value_head.bias.fill_(float(label_stats["label_mean"]))
            if target_model.sigma_head is not None and math.isfinite(float(label_stats.get("label_std", float("nan")))):
                target_model.sigma_head.bias.fill_(math.log(max(float(label_stats["label_std"]), 1e-3)))
    opt = torch.optim.AdamW(scorer.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    start_epoch, global_step = load_scorer_resume(scorer, opt, args.resume, device)
    if world > 1:
        scorer = DDP(
            scorer,
            device_ids=[local] if torch.cuda.is_available() else None,
            find_unused_parameters=bool(args.ddp_find_unused_parameters),
        )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and args.amp_dtype == "fp16" and torch.cuda.is_available()))
    autocast_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    if is_main(rank):
        n_train = count_trainable_parameters(scorer.module if hasattr(scorer, "module") else scorer)
        print(f"[AFFINITY] scorer_trainable_params={n_train:,} ({n_train/1e6:.3f}M)", flush=True)
        print(f"[AFFINITY] static_load_report={load_report}", flush=True)
        if int(args.static_ckpt_refresh_every_epochs) > 0 and str(args.static_ckpt_refresh_dir).strip():
            print(
                f"[AFFINITY] static_refresh_dir={args.static_ckpt_refresh_dir} "
                f"every_epochs={int(args.static_ckpt_refresh_every_epochs)}",
                flush=True,
            )
        print(f"[AFFINITY] n_samples={len(ds)} steps_per_epoch={steps_per_epoch} world={world}", flush=True)
        print(f"[AFFINITY] label_stats={label_stats}", flush=True)
        print(f"[AFFINITY] cold_prot_atom_feature_order_trusted={int(args.trust_cold_prot_atom_feature_order)}", flush=True)
        with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "event": "run_start",
                "params": n_train,
                "static_load_report": load_report,
                "static_ckpt": active_static_ckpt,
                "static_ckpt_refresh_dir": str(args.static_ckpt_refresh_dir),
                "static_ckpt_refresh_every_epochs": int(args.static_ckpt_refresh_every_epochs),
                "n_samples": len(ds),
                "ids_by_root_counts": {k: len(v) for k, v in (ids_by_root or {}).items()},
                "label_stats": label_stats,
                "dedup_pdb": int(args.dedup_pdb),
                "init_value_bias_from_labels": int(args.init_value_bias_from_labels),
                "trust_cold_prot_atom_feature_order": int(args.trust_cold_prot_atom_feature_order),
            }, ensure_ascii=False) + "\n")

    opt.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, int(args.epochs)):
        refresh_every = int(getattr(args, "static_ckpt_refresh_every_epochs", 0))
        refresh_dir = str(getattr(args, "static_ckpt_refresh_dir", "")).strip()
        if refresh_every > 0 and refresh_dir and int(epoch) > int(start_epoch) and ((int(epoch) - int(start_epoch)) % refresh_every == 0):
            if world > 1:
                dist.barrier()
            latest = _latest_static_checkpoint(refresh_dir)
            if latest and latest != active_static_ckpt:
                refresh_report = load_static_weights(static_trunk, latest)
                static_trunk.eval()
                for p in static_trunk.parameters():
                    p.requires_grad_(False)
                active_static_ckpt = latest
                if is_main(rank):
                    print(f"[AFFINITY][static_refresh] epoch={epoch} ckpt={latest} report={refresh_report}", flush=True)
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "event": "static_refresh",
                            "epoch": int(epoch),
                            "global_step": int(global_step),
                            "static_ckpt": latest,
                            "static_load_report": refresh_report,
                        }, ensure_ascii=False) + "\n")
            elif is_main(rank):
                print(f"[AFFINITY][static_refresh] epoch={epoch} no newer static checkpoint found in {refresh_dir}", flush=True)
            if world > 1:
                dist.barrier()
        if sampler is not None:
            sampler.set_epoch(epoch)
        scorer.train()
        sums: Dict[str, float] = {}
        sum_counts: Dict[str, float] = {}
        preds: list[float] = []
        tgts: list[float] = []
        n_seen = 0
        t0 = time.time()
        for step_i, batch in enumerate(dl):
            if step_i >= steps_per_epoch:
                break
            with torch.no_grad():
                static_prior = static_trunk(**_static_kwargs(static_trunk, batch, device, use_esm=bool(args.static_trunk_use_esm)))
            lig_pos = _candidate_lig_pos(batch, device)
            res_pos = _candidate_res_pos(batch, device)
            prot_atom_kwargs = _candidate_prot_atom_inputs(batch, device, trust_cold_feature_order=bool(args.trust_cold_prot_atom_feature_order))
            prot_atom_input_stats = prot_atom_kwargs.pop("_aux_stats", {})
            atom_batch = batch.atom_batch.to(device=device, dtype=torch.long, non_blocking=True)
            res_batch = batch.res_batch.to(device=device, dtype=torch.long, non_blocking=True)
            target = batch.affinity_label.to(device=device, non_blocking=True)
            mask = batch.affinity_mask.to(device=device, non_blocking=True)
            type_cls = batch.affinity_type_class_id.to(device=device, non_blocking=True)
            amp_enabled = bool(args.amp and torch.cuda.is_available())
            with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=amp_enabled):
                out = scorer(
                    static_prior=static_prior,
                    candidate_lig_pos=lig_pos,
                    candidate_res_pos=res_pos,
                    atom_batch=atom_batch,
                    res_batch=res_batch,
                    **prot_atom_kwargs,
                    lig_atom_pos_seed=_optional_batch_tensor(batch, "lig_atom_pos_seed", device, dtype=torch.float32),
                    lig_bond_edge_index=_optional_batch_tensor(batch, "lig_bond_edge_index", device, dtype=torch.long),
                    lig_bond_edge_attr=_optional_batch_tensor(batch, "lig_bond_edge_attr", device, dtype=torch.float32),
                    torsion_dihedral_quads=_optional_batch_tensor(batch, "torsion_dihedral_quads", device, dtype=torch.long),
                    lig_partial_charge=_optional_batch_tensor(batch, "sidecar_lig_partial_charge", device, dtype=torch.float32),
                    lig_is_hbond_donor=_optional_batch_tensor(batch, "sidecar_lig_is_hbond_donor", device),
                    lig_is_hbond_acceptor=_optional_batch_tensor(batch, "sidecar_lig_is_hbond_acceptor", device),
                    lig_is_aromatic=_optional_batch_tensor(batch, "sidecar_lig_is_aromatic", device),
                    lig_is_hydrophobe=_optional_batch_tensor(batch, "sidecar_lig_is_hydrophobe", device),
                    return_aux=True,
                )
                loss, stats = terminal_affinity_loss(
                    out,
                    target,
                    mask,
                    type_cls,
                    w_value=float(args.w_affinity_value),
                    w_nll=0.0 if int(epoch) < int(args.affinity_nll_warmup_epochs) else float(args.w_affinity_nll),
                    w_type=float(args.w_affinity_type_binary),
                    huber_beta=float(args.affinity_huber_beta),
                )
                aux = out.get("aux", {}) if isinstance(out, dict) else {}
                if isinstance(aux, dict):
                    for aux_key in (
                        "n_edges",
                        "static_edge_frac",
                        "contact_edge_frac",
                        "clash_edge_frac",
                        "near_edge_frac",
                        "shell_edge_frac",
                        "static_prior_edge_frac",
                        "static_global_view_used",
                        "far_context_edge_frac",
                        "local_eq_atomsite_used",
                        "local_eq_pool_edge_frac",
                        "atom_site_valid_frac",
                        "protein_atom_feat_used",
                        "protein_atom_feat_valid_frac",
                        "protein_atom_feat_source_cold_frac",
                        "sidechain_flag_used",
                        "backbone_flag_used",
                        "ligand_chem_used",
                        "ligand_deformation_used",
                        "torsion_quad_used",
                        "atom_site_clash_frac",
                        "res_edge_dist_mean",
                        "res_edge_contact_frac_4p5",
                        "res_edge_far_frac_gt20",
                        "atom_min_dist_mean",
                        "atom_min_dist_lt1_frac",
                        "atom_min_dist_lt2_frac",
                        "atom_min_dist_gt19_frac",
                        "atom_contact_frac_3p5",
                        "atom_contact_frac_4p5",
                        "raw_lig_res_min_dist",
                        "raw_lig_res_contact4p5_pair_count",
                        "raw_lig_res_contact10_res_count",
                        "raw_lig_res_contact10_res_frac",
                        "raw_lig_prot_atom_min_dist",
                        "raw_lig_prot_atom_contact4p5_pair_count",
                        "raw_lig_prot_atom_contact4p5_atom_count",
                        "raw_lig_prot_atom_contact4p5_atom_frac",
                        "deformation_proxy_mean",
                        "deformation_proxy_max",
                    ):
                        aux_val = aux.get(aux_key, None)
                        if torch.is_tensor(aux_val) and int(aux_val.numel()) > 0:
                            stats[aux_key] = float(aux_val.detach().to(torch.float32).mean().cpu().item())
                if isinstance(prot_atom_input_stats, dict):
                    for k, v in prot_atom_input_stats.items():
                        if isinstance(v, (int, float)) and math.isfinite(float(v)):
                            stats[k] = float(v)
                stats["w_affinity_nll_effective"] = 0.0 if int(epoch) < int(args.affinity_nll_warmup_epochs) else float(args.w_affinity_nll)
                stats["loss_total"] = float(loss.detach().to(torch.float32).cpu().item())
                loss = loss / max(1, int(args.grad_accum_steps))
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if (step_i + 1) % max(1, int(args.grad_accum_steps)) == 0:
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), float(args.grad_clip))
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
            global_step += 1
            n_seen += int(stats.get("label_n", 0.0))
            for k, v in stats.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    sums[k] = sums.get(k, 0.0) + float(v)
                    sum_counts[k] = sum_counts.get(k, 0.0) + 1.0
            m = mask.bool().view(-1)
            if bool(m.any()):
                preds.extend(float(x) for x in out["p_affinity"].detach().view(-1)[m].float().cpu().tolist())
                tgts.extend(float(x) for x in target.detach().view(-1)[m].float().cpu().tolist())
            should_log_step = int(args.log_every_steps) > 0 and global_step % int(args.log_every_steps) == 0
            if should_log_step:
                step_stats = _distributed_mean_stats(stats, AFFINITY_MONITOR_KEYS, device, world)
                if is_main(rank):
                    step_row = {
                        "event": "step",
                        "epoch": int(epoch),
                        "epoch_step": int(step_i + 1),
                        "global_step": int(global_step),
                        "world": int(world),
                    }
                    step_row.update(step_stats)
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(step_row, ensure_ascii=False) + "\n")
                    print(
                        f"[AFFINITY][step] epoch={epoch} step={global_step} "
                        f"loss={float(step_stats.get('loss_total', 0.0)):.4f} "
                        f"mae={float(step_stats.get('mae', 0.0)):.3f} "
                        f"labels={float(step_stats.get('label_n', 0.0)):.1f} "
                        f"atom_valid={float(step_stats.get('atom_site_valid_frac', 0.0)):.3f} "
                        f"prot_feat={float(step_stats.get('protein_atom_feat_used', 0.0)):.1f} "
                        f"prot_feat_valid={float(step_stats.get('protein_atom_feat_valid_frac', 0.0)):.3f} "
                        f"prot_feat_cold={float(step_stats.get('protein_atom_feat_source_cold_frac', 0.0)):.1f} "
                        f"lig_chem={float(step_stats.get('ligand_chem_used', 0.0)):.1f} "
                        f"near={float(step_stats.get('near_edge_frac', 0.0)):.3f} "
                        f"eq={float(step_stats.get('local_eq_pool_edge_frac', 0.0)):.3f} "
                        f"res_c4.5={float(step_stats.get('res_edge_contact_frac_4p5', 0.0)):.4f} "
                        f"atom_c4.5={float(step_stats.get('atom_contact_frac_4p5', 0.0)):.4f}",
                        flush=True,
                    )
            if is_main(rank) and int(args.save_every_steps) > 0 and global_step % int(args.save_every_steps) == 0:
                save_ckpt(outdir / f"ckpt_step{global_step}.pt", scorer, opt, args, epoch, global_step)
            if is_main(rank) and int(args.save_latest_every_steps) > 0 and global_step % int(args.save_latest_every_steps) == 0:
                save_ckpt(outdir / "ckpt_latest.pt", scorer, opt, args, epoch, global_step)
        epoch_stats = _distributed_mean_stats(sums, AFFINITY_MONITOR_KEYS, device, world, counts=sum_counts)
        epoch_label_n_sum = _distributed_sum(float(n_seen), device, world)
        epoch_preds = _gather_float_lists(preds, world)
        epoch_tgts = _gather_float_lists(tgts, world)
        if is_main(rank):
            row = dict(epoch_stats)
            row.update({
                "event": "epoch",
                "epoch": int(epoch),
                "global_step": int(global_step),
                "label_n_sum": float(epoch_label_n_sum),
                "pearson": _pearson(epoch_preds, epoch_tgts),
                "seconds": time.time() - t0,
                "world": int(world),
            })
            print(f"[AFFINITY][epoch] {json.dumps(row, ensure_ascii=False)}", flush=True)
            with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            save_ckpt(outdir / f"ckpt_epoch{epoch}.pt", scorer, opt, args, epoch, global_step)
            save_ckpt(outdir / "ckpt_latest.pt", scorer, opt, args, epoch, global_step)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    argv = _expand_config_argv(sys.argv[1:])
    args = build_argparser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
