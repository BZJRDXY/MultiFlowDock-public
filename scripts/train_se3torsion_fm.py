#!/usr/bin/env python
"""Train SE(3)+torsion Flow Matching baseline.

Single GPU:
  python scripts/train_se3torsion_fm.py --cache_root ... --outdir ... --device cuda
  python scripts/train_se3torsion_fm.py --cache_roots rootA rootB --outdir ... --device cuda

DDP:
  torchrun --standalone --nproc_per_node 2 scripts/train_se3torsion_fm.py --ddp --cache_root ... --outdir ...
"""

from __future__ import annotations

import os
import sys
import argparse
import ast
import json
import shlex
import time
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    tomllib = None
from pathlib import Path
from datetime import datetime

# Allow running from repo root without installing as a package
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from multiflowdock.utils.retired_lowrank_contract import (
    RETIRED_LOW_RANK_CONFIG_KEYS,
    find_retired_lowrank_config_keys,
)

# Import TrainConfig/train lazily inside main() so --help and boot diagnostics work even if heavy deps are slow.


_CONFIG_COMPAT_ALIASES = {
    "hidden": "field_hidden",
    "time_dim": "field_time_dim",
    "n_message_steps": "field_n_message_steps",
    "k_nearest_anchors": "field_k_nearest_anchors",
    "k_la_min": "field_k_la_min",
    "k_la_max": "field_k_la_max",
    "k_lr_min": "field_k_lr_min",
    "k_lr_max": "field_k_lr_max",
}

_IGNORED_LEGACY_CONFIG_KEYS = {
    "sigma_min": "Legacy noise-schedule key from an older trainer; the current script no longer consumes it.",
    "sigma_max": "Legacy noise-schedule key from an older trainer; the current script no longer consumes it.",
}


class _ConfigArgParser(argparse.ArgumentParser):
    """ArgumentParser with `@args.txt` support friendly to one-arg-per-line files."""

    def convert_arg_line_to_args(self, arg_line: str) -> list[str]:
        line = arg_line.strip()
        if not line or line.startswith("#"):
            return []
        return shlex.split(line, comments=True, posix=False)


def _parse_simple_config_scalar(text: str) -> object:
    s = text.strip()
    if s == "":
        return ""
    low = s.lower()
    if low in {"null", "none", "~"}:
        return None
    if low in {"true", "yes", "on"}:
        return True
    if low in {"false", "no", "off"}:
        return False
    try:
        return ast.literal_eval(s)
    except Exception:
        pass
    try:
        if any(ch in s for ch in (".", "e", "E")):
            return float(s)
        return int(s)
    except Exception:
        return s


def _load_simple_yaml_like_mapping(path: Path) -> dict[str, object]:
    """Load a flat YAML-like mapping with optional top-level lists.

    Supports:
      key: value
      key:
        - item1
        - item2
    """
    data: dict[str, object] = {}
    current_list_key: str | None = None
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if current_list_key is not None and stripped.startswith("- "):
            assert isinstance(data[current_list_key], list)
            data[current_list_key].append(_parse_simple_config_scalar(stripped[2:].strip()))
            continue
        current_list_key = None
        if ":" not in stripped:
            raise ValueError(f"{path}:{lineno}: expected 'key: value' entry")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"{path}:{lineno}: empty config key")
        if value == "":
            data[key] = []
            current_list_key = key
        else:
            data[key] = _parse_simple_config_scalar(value)
    return data


def _expand_env_in_obj(value: object) -> object:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand_env_in_obj(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_expand_env_in_obj(v) for v in value)
    if isinstance(value, dict):
        return {str(k): _expand_env_in_obj(v) for k, v in value.items()}
    return value


def _load_config_mapping(path_str: str) -> tuple[dict[str, object], list[str]]:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".toml":
        if tomllib is None:
            raise ModuleNotFoundError(
                "TOML config loading requires Python 3.11+ or the optional 'tomli' package on Python 3.10."
            )
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    elif suffix in {".yaml", ".yml"}:
        raw = _load_simple_yaml_like_mapping(path)
    else:
        raise ValueError(f"Unsupported config file suffix for {path}. Use .json, .toml, .yaml, or .yml")

    if isinstance(raw, dict) and set(raw.keys()) == {"train"} and isinstance(raw["train"], dict):
        raw = raw["train"]
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a top-level mapping: {path}")

    normalized: dict[str, object] = {}
    warnings: list[str] = []
    for key, value in raw.items():
        dest = str(key).strip().replace("-", "_")
        if not dest:
            continue
        if dest in _CONFIG_COMPAT_ALIASES:
            warnings.append(f"[CONFIG] {path.name}: '{dest}' -> '{_CONFIG_COMPAT_ALIASES[dest]}' (legacy alias)")
            dest = _CONFIG_COMPAT_ALIASES[dest]
        if dest in _IGNORED_LEGACY_CONFIG_KEYS:
            warnings.append(f"[CONFIG] {path.name}: ignoring '{dest}' ({_IGNORED_LEGACY_CONFIG_KEYS[dest]})")
            continue
        normalized[dest] = _expand_env_in_obj(value)
    return normalized, warnings


def _strip_config_args(argv: list[str]) -> tuple[list[str], list[str]]:
    clean: list[str] = []
    config_paths: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--config":
            if i + 1 >= len(argv):
                raise ValueError("--config requires a path")
            config_paths.append(argv[i + 1])
            i += 2
            continue
        if arg.startswith("--config="):
            config_paths.append(arg.split("=", 1)[1])
            i += 1
            continue
        clean.append(arg)
        i += 1
    return clean, config_paths


def _option_string_for_action(action: argparse.Action) -> str:
    for opt in action.option_strings:
        if opt.startswith("--"):
            return opt
    return action.option_strings[0]


def _stringify_value_for_cli(value: object, action: argparse.Action) -> str:
    if isinstance(value, bool):
        if getattr(action, "type", None) is int:
            return "1" if value else "0"
        choices = getattr(action, "choices", None)
        if choices is not None and set(choices) == {0, 1}:
            return "1" if value else "0"
        return "true" if value else "false"
    return str(value)


def _config_value_to_argv(action: argparse.Action, value: object) -> list[str]:
    if value is None:
        return []
    opt = _option_string_for_action(action)
    if isinstance(action, argparse._StoreTrueAction):
        return [opt] if bool(value) else []
    if isinstance(action, argparse._StoreFalseAction):
        return [opt] if not bool(value) else []

    if isinstance(value, (list, tuple)):
        items = [_stringify_value_for_cli(v, action) for v in value if v is not None]
        if not items:
            return []
        return [opt, *items]

    return [opt, _stringify_value_for_cli(value, action)]


def _argv_bool_value(argv: list[str], dest: str) -> bool:
    option = "--" + dest.replace("_", "-")
    option_alt = "--" + dest
    value: object = False
    for index, arg in enumerate(argv):
        if arg in {option, option_alt}:
            if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                value = _parse_simple_config_scalar(argv[index + 1])
            else:
                value = True
        elif arg.startswith(option + "=") or arg.startswith(option_alt + "="):
            value = _parse_simple_config_scalar(arg.split("=", 1)[1])
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _expand_config_argv(parser: argparse.ArgumentParser, argv: list[str]) -> tuple[list[str], list[str], list[str]]:
    clean_argv, config_paths = _strip_config_args(list(argv))

    retired_cli: list[str] = []
    for arg in clean_argv:
        if not arg.startswith("--"):
            continue
        key = arg[2:].split("=", 1)[0].strip().replace("-", "_")
        if key in RETIRED_LOW_RANK_CONFIG_KEYS:
            retired_cli.append(key)
    if retired_cli:
        raise ValueError(
            "RETIRED_CONFIG_KEY is not an active CLI contract: "
            + ", ".join(sorted(set(retired_cli)))
            + ". Do not map these values to full-residue fields."
        )

    if not config_paths:
        return clean_argv, [], []

    action_by_dest = {a.dest: a for a in parser._actions if a.option_strings}
    loaded: list[tuple[str, dict[str, object], list[str]]] = []
    migration_mode = _argv_bool_value(
        clean_argv, "resume_retired_feature_migration"
    ) or _argv_bool_value(clean_argv, "resume_retired_static_exact")
    for path in config_paths:
        cfg_map, cfg_warnings = _load_config_mapping(path)
        loaded.append((path, cfg_map, cfg_warnings))
        migration_mode = migration_mode or bool(
            cfg_map.get("resume_retired_feature_migration", False)
        ) or bool(cfg_map.get("resume_retired_static_exact", False))

    expanded_prefix: list[str] = []
    warnings: list[str] = []
    for path, cfg_map, cfg_warnings in loaded:
        warnings.extend(cfg_warnings)
        retired = find_retired_lowrank_config_keys(cfg_map)
        if retired and not migration_mode:
            raise ValueError(
                f"RETIRED_CONFIG_KEY in {path}: {', '.join(retired)}. "
                "Active training configs cannot contain the removed low-rank/domain-like response fields. "
                "For checkpoint weights migration only, set resume_retired_feature_migration=1 explicitly."
            )
        if retired:
            for key in retired:
                warnings.append(
                    f"[RETIRED_CONFIG_KEY] {Path(path).name}: '{key}' listed for migration audit; "
                    "runtime semantics ignored"
                )
                cfg_map.pop(key, None)
        unknown = sorted(k for k in cfg_map.keys() if k not in action_by_dest)
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {', '.join(unknown)}")
        for key, value in cfg_map.items():
            expanded_prefix.extend(_config_value_to_argv(action_by_dest[key], value))
    return expanded_prefix + clean_argv, config_paths, warnings


def build_argparser() -> argparse.ArgumentParser:
    p = _ConfigArgParser(fromfile_prefix_chars='@')
    p.add_argument("--config", action="append", default=[], help="Load training arguments from a .toml/.json/.yaml config file. Later CLI flags override config values.")
    # IO
    p.add_argument("--cache_root", default="", help="Single cache folder produced by scripts/build_cache.py")
    p.add_argument("--cache_roots", nargs="*", default=None, help="Multiple cache folders for joint training")
    p.add_argument(
        "--data_contract_version",
        choices=["legacy_v1", "pt_v2"],
        default="legacy_v1",
        help="Explicit cache contract. PT V2 is never auto-detected into an active run.",
    )
    p.add_argument("--outdir", required=True, help="Output directory for checkpoints/logs")

    # runtime
    p.add_argument("--device", default="cuda", help="cpu|cuda (non-ddp). In ddp, LOCAL_RANK is used.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ddp", action="store_true", help="Enable torch.distributed (use torchrun)")
    p.add_argument("--ddp_timeout_sec", type=float, default=60.0, help="DDP/NCCL process-group timeout in seconds. Lower values shorten hangs after native OOM/rank failure.")
    p.add_argument("--ddp_find_unused_parameters", type=int, default=1, choices=[0, 1], help="DDP: find_unused_parameters (1 recommended if model has conditional branches)")
    p.add_argument("--overfit", type=int, default=0, help="If >0, overfit first N samples (debug)")

    # training
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10, help="Final exclusive 0-based epoch count. Example: --epochs 4 runs epochs 0,1,2,3 from scratch.")
    p.add_argument("--epochs_add", type=int, default=0, help="When >0, train this many additional epochs from the resolved start_epoch. This avoids manual epoch math when resuming.")
    p.add_argument("--steps_per_epoch", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr_mult_backbone", type=float, default=1.0, help="Optional LR multiplier for the global backbone parameter group.")
    p.add_argument("--lr_mult_strict_se3_decoder", type=float, default=1.0, help="LR multiplier for the strict SE(3) decoder parameter group.")
    p.add_argument("--lr_mult_strict_torsion_head", type=float, default=1.0, help="LR multiplier for strict_se3_decoder torsion direction parameters.")
    p.add_argument("--lr_mult_torsion_stateflow_v3", type=float, default=1.0, help="LR multiplier for the Torsion StateFlow V3 parameter group.")
    p.add_argument("--lr_mult_flex_branch", type=float, default=1.0, help="Optional LR multiplier for the local flex branch parameter group.")
    p.add_argument("--lr_mult_pose_ctx", type=float, default=1.0, help="Optional LR multiplier for pose-context and pocket-pose projection parameters.")
    p.add_argument("--lr_mult_torsion_direct", type=float, default=8.0, help="LR multiplier for the optional unified-recognition torsion path.")
    p.add_argument("--lr_mult_trans_head", type=float, default=1.0, help="Optional LR multiplier for translation head parameters.")
    p.add_argument("--lr_mult_rot_head", type=float, default=1.0, help="Optional LR multiplier for rotation head parameters.")
    p.add_argument("--lr_mult_legacy_chi_decoder", type=float, default=4.0, help="LR multiplier for the legacy protein-chi decoder activation path.")
    p.add_argument("--lr_mult_full_dof_heads", type=float, default=4.0, help="LR multiplier for cold-start full-protein all-residue chi and residue-frame heads.")
    p.add_argument("--lr_mult_coflow_modules", type=float, default=1.0, help="Optional LR multiplier for CoFlow v0.5 state/velocity/mechanism modules.")
    p.add_argument("--lr_mult_static_trunk", type=float, default=1.0, help="LR multiplier for the pretrained Static Constraint Trunk parameters.")
    p.add_argument("--lr_mult_static_trunk_reused_intra", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_reused_global", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_reused_sparse", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_reused_pairformer", type=float, default=None)
    p.add_argument("--lr_mult_static_workspace8_head", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_new_global_mixer", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_new_pairformer_tail", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_new_global_recycle", type=float, default=None)
    p.add_argument("--lr_mult_static_trunk_new", type=float, default=None)
    p.add_argument("--lr_mult_static_fusion", type=float, default=None, help="Optional LR multiplier for the lightweight Static Conditioning Adapter. Defaults to --lr_mult_static_trunk.")
    p.add_argument("--lr_mult_other", type=float, default=1.0, help="Optional LR multiplier for any trainable parameters outside the named groups.")
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--debug_bad_step_threshold", type=float, default=20.0, help="Mark step as BAD_STEP when step_loss exceeds this threshold.")
    # robust flow loss controls: prevent rare rotation/torsion target outliers from dominating a step
    p.add_argument("--trans_loss_kind", type=str, default="huber", choices=["huber", "mse"], help="Translation loss kind.")
    p.add_argument("--trans_loss_huber_beta", type=float, default=2.0, help="SmoothL1 beta for translation loss.")
    p.add_argument("--trans_loss_cap", type=float, default=50.0, help="Cap translation loss after reduction; <=0 disables.")
    p.add_argument("--rot_loss_kind", type=str, default="huber", choices=["huber", "mse"], help="Rotation/omega loss kind. huber is safer for late refine training.")
    p.add_argument("--rot_loss_huber_beta", type=float, default=1.0, help="SmoothL1 beta for rotation loss.")
    p.add_argument("--rot_loss_cap", type=float, default=50.0, help="Cap rotation loss after reduction; <=0 disables.")
    p.add_argument("--torsion_loss_kind", type=str, default="huber", choices=["huber", "mse"], help="Torsion/theta_dot loss kind. huber is safer for outlier torsion targets.")
    p.add_argument("--torsion_loss_huber_beta", type=float, default=1.0, help="SmoothL1 beta for torsion loss.")
    p.add_argument("--torsion_loss_cap", type=float, default=40.0, help="Cap torsion loss after reduction; <=0 disables.")
    p.add_argument("--w_torsion_amp", type=float, default=0.50, help="Auxiliary main-FM torsion amplitude loss weight to prevent under-rotation.")
    p.add_argument("--w_torsion_sign", type=float, default=0.20, help="Auxiliary main-FM torsion sign/margin loss weight.")
    p.add_argument("--torsion_amp_huber_beta", type=float, default=0.5, help="SmoothL1 beta for main-FM torsion amplitude auxiliary loss.")
    p.add_argument("--torsion_aux_min_abs_deg", type=float, default=5.0, help="Minimum absolute theta target in degrees for main-FM torsion aux losses.")
    p.add_argument("--torsion_sign_margin_deg", type=float, default=5.0, help="Signed margin in degrees for main-FM torsion sign auxiliary loss.")
    p.add_argument("--w_torsion_phase", type=float, default=0.0, help="Circular endpoint-phase supervision weight for Torsion StateFlow V3.")
    p.add_argument("--w_torsion_phase_velocity", type=float, default=0.0, help="Endpoint-derived velocity supervision weight for Torsion StateFlow V3.")
    p.add_argument("--w_torsion_pair_velocity", type=float, default=0.0, help="Symmetric paired-state velocity loss weight.")
    p.add_argument("--w_torsion_antisymmetry", type=float, default=0.0, help="Symmetric paired-state antisymmetry loss weight.")
    p.add_argument("--w_torsion_flip_margin", type=float, default=0.0, help="Symmetric paired-state sign-flip margin loss weight.")
    p.add_argument("--torsion_pair_aug_prob", type=float, default=0.0, help="DDP-synchronized probability of a paired torsion-state augmentation step.")
    p.add_argument("--torsion_pair_aug_delta_deg", nargs="+", type=float, default=[10.0, 20.0, 40.0, 60.0], help="Endpoint-relative paired-state displacements; late-time values are reduced to keep target velocity inside the decoder bound.")
    p.add_argument("--torsion_pair_flip_margin", type=float, default=0.05, help="Positive margin inside relu(margin + v_plus*v_minus).")
    p.add_argument("--generated_pose_repair_enable", type=int, default=0, choices=[0, 1], help="Enable offline generated-SDF pose repair loss branch.")
    p.add_argument("--generated_pose_repair_index", type=str, default="", help="Generated repair index CSV. Prefer the train-ready output from inference --artifact-profile train; legacy offline indexes from tools/build_generated_pose_repair_index.py are also supported.")
    p.add_argument("--generated_pose_repair_prob", type=float, default=0.0, help="Probability of adding generated-pose repair branch on a micro-step.")
    p.add_argument("--generated_pose_repair_weight", type=float, default=0.25, help="Global weight for generated-pose repair loss branch.")
    p.add_argument("--generated_pose_repair_t_lo", type=float, default=0.65, help="Lower t bound for generated-pose repair supervision.")
    p.add_argument("--generated_pose_repair_t_hi", type=float, default=0.90, help="Upper t bound for generated-pose repair supervision.")
    p.add_argument("--generated_pose_repair_w_trans", type=float, default=0.05, help="Translation sub-loss weight inside generated-pose repair.")
    p.add_argument("--generated_pose_repair_w_rot", type=float, default=1.0, help="Rotation sub-loss weight inside generated-pose repair.")
    p.add_argument("--generated_pose_repair_w_torsion", type=float, default=1.5, help="Torsion sub-loss weight inside generated-pose repair.")
    p.add_argument("--generated_pose_repair_max_per_complex", type=int, default=16, help="Maximum indexed generated poses kept per complex.")
    p.add_argument("--generated_pose_repair_cache_coords", type=int, default=1, choices=[0, 1], help="Cache generated SDF coordinates/features in memory.")
    p.add_argument("--generated_pose_repair_forward_mode", type=str, default="aux", choices=["aux", "inline", "replace", "main"], help="aux=legacy second forward; inline=memory-safe generated pose as main FM batch, one forward only.")
    p.add_argument("--generated_pose_repair_context_mode", type=str, default="lite", choices=["pose", "inherit", "lite", "full"], help="Inline genrep local-context mode: pose=pose-only repair; inherit=normal context caps; lite=small genrep-local flex/inter context; full=normal context caps with inherited protein-flex state.")
    p.add_argument("--generated_pose_repair_context_res_top_k", type=int, default=16, help="Lite inline genrep local context residue cap.")
    p.add_argument("--generated_pose_repair_context_res_radius", type=float, default=7.0, help="Lite inline genrep local context residue radius.")
    p.add_argument("--generated_pose_repair_flex_max_atoms", type=int, default=96, help="Lite inline genrep flex branch atom cap.")
    p.add_argument("--generated_pose_repair_flex_max_chi", type=int, default=8, help="Lite inline genrep active chi cap.")
    p.add_argument("--generated_pose_repair_flex_max_flex_atoms", type=int, default=96, help="Lite inline genrep flex-atom local cap.")
    p.add_argument("--generated_pose_repair_flex_max_safe_res", type=int, default=16, help="Lite inline genrep safe residue cap.")
    p.add_argument("--generated_pose_repair_flex_max_safe_flex_atoms", type=int, default=96, help="Lite inline genrep safe flex-atom cap.")
    p.add_argument("--generated_pose_repair_flex_max_safe_total_local_atoms", type=int, default=192, help="Lite inline genrep total local atom cap.")
    p.add_argument("--generated_pose_repair_inter_candidate_topk_per_lig", type=int, default=3, help="Lite inline genrep interaction candidate top-k per ligand atom.")
    p.add_argument("--generated_pose_repair_inter_candidate_dist_cutoff", type=float, default=7.0, help="Lite inline genrep interaction candidate distance cutoff.")
    p.add_argument("--generated_pose_repair_max_candidate_pairs", type=int, default=128, help="Lite inline genrep max interaction candidate pairs.")
    p.add_argument("--generated_pose_repair_energy_site_chunk", type=int, default=512, help="Lite inline genrep energy site chunk; <=0 uses normal energy_clash_site_chunk.")
    p.add_argument("--generated_pose_repair_current_pose_flex_top_k", type=int, default=4, help="Lite inline genrep current-pose chi active top-k.")
    p.add_argument("--generated_pose_repair_current_pose_flex_min_active", type=int, default=0, help="Lite inline genrep current-pose chi minimum active residues.")
    p.add_argument("--generated_pose_repair_aux_loss_scale", type=float, default=0.25, help="Scale flex/inter/belief/energy auxiliary losses on inline genrep steps; pose loss stays normal.")
    p.add_argument("--generated_pose_repair_rot_target_clip_deg", type=float, default=180.0, help="Clip generated-pose repair rotation target norm in degrees; <=0 disables.")
    p.add_argument("--generated_pose_repair_torsion_target_clip_deg", type=float, default=180.0, help="Clip generated-pose repair torsion target magnitude in degrees; <=0 disables.")
    p.add_argument("--generated_pose_repair_target_mode", type=str, default="auto_proj_if_risky", choices=["selected_gt", "proj_if_valid", "auto_proj_if_risky"], help="How generated-pose repair chooses its supervision target.")
    p.add_argument("--generated_pose_repair_proj_internal_conf_rmsd", type=float, default=2.5, help="If internal conf RMSD exceeds this and a valid projected pose exists, prefer projected repair target.")
    p.add_argument("--generated_pose_repair_proj_bond_len_mae", type=float, default=0.04, help="If bond length MAE exceeds this and a valid projected pose exists, prefer projected repair target.")
    p.add_argument("--generated_pose_repair_proj_severe_clash_pairs", type=float, default=8.0, help="If severe clash pairs exceed this and a valid projected pose exists, prefer projected repair target.")
    p.add_argument("--generated_pose_repair_skip_if_unreachable", type=int, default=1, choices=[0, 1], help="Skip generated repair samples that look structurally risky but have no valid projected target.")
    p.add_argument("--detail_log_every", type=int, default=200, help="Write heavy metrics_detail.jsonl every N successful steps; 0 disables periodic detail.")
    p.add_argument("--detail_bad_step_threshold", type=float, default=-1.0, help="Write hard-step detail when step_loss exceeds this value; <0 uses debug_bad_step_threshold.")
    p.add_argument("--hard_sample_topk", type=int, default=16, help="Maximum sample ids to include in hard-step detail payloads.")
    p.add_argument("--dump-fm-coflow-torsion-forensic", dest="dump_fm_coflow_torsion_forensic", action="store_true", help="Logging-only JSONL dump of overlapping FM/CoFlow torsion target forensic records. Does not affect loss or model behavior.")
    p.add_argument("--fm-coflow-torsion-forensic-limit", type=int, default=1024, help="Maximum number of per-torsion forensic records to write per run; <=0 means no per-record dump, summary logs still print when enabled.")
    p.add_argument("--fm-coflow-torsion-forensic-path", type=str, default="", help="Optional JSONL path for FM/CoFlow torsion forensic dump. Relative paths are resolved under outdir.")
    p.add_argument("--skip_catastrophic_step", type=int, default=1, choices=[0, 1], help="Synchronously skip catastrophic finite steps before backward in DDP.")
    p.add_argument("--catastrophic_any_step_loss_threshold", type=float, default=300.0)
    p.add_argument("--catastrophic_any_r_threshold", type=float, default=400.0)
    p.add_argument("--catastrophic_any_th_threshold", type=float, default=200.0)
    p.add_argument("--catastrophic_coarse_step_loss_threshold", type=float, default=40.0)
    p.add_argument("--catastrophic_coarse_t_threshold", type=float, default=45.0)
    p.add_argument("--catastrophic_coarse_r_threshold", type=float, default=40.0)
    p.add_argument("--catastrophic_coarse_th_threshold", type=float, default=20.0)
    p.add_argument("--catastrophic_coarse_ba_threshold", type=float, default=15.0)
    p.add_argument("--catastrophic_coarse_nl_threshold", type=float, default=0.60)
    p.add_argument("--catastrophic_coarse_refine_frac_max", type=float, default=0.25)
    p.add_argument("--catastrophic_coarse_flex_gate_max", type=float, default=0.10)
    p.add_argument("--catastrophic_coarse_votes_min", type=int, default=2)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every_epoch", type=int, default=1)
    p.add_argument("--save_every_steps", type=int, default=0, help="Save checkpoint every N batch/global steps (0=disabled; legacy-compatible cadence).")
    p.add_argument("--save_every_optimizer_steps", type=int, default=0, help="Save checkpoint every N completed optimizer-step counters, only at gradient-sync boundaries (0=disabled).")
    p.add_argument("--save_latest_every_steps", type=int, default=1, choices=[0, 1], help="When saving step checkpoints, also refresh the module-scoped ckpt_latest alias without re-serializing the payload.")
    p.add_argument("--save_safe_latest_every_steps", type=int, default=0, choices=[0, 1], help="When saving step checkpoints, also refresh the module-scoped ckpt_safe_latest alias. Default 0 avoids extra IO on every step-save.")
    p.add_argument("--save_optimizer_in_step_ckpt", type=int, default=0, choices=[0, 1], help="Include optimizer state in step checkpoints. Default 0 keeps step checkpoints lighter and reduces save-time crash risk.")
    p.add_argument("--save_scaler_in_step_ckpt", type=int, default=0, choices=[0, 1], help="Include AMP scaler state in step checkpoints. Default 0 keeps step checkpoints lighter.")
    p.add_argument("--save_optimizer_in_epoch_ckpt", type=int, default=0, choices=[0, 1], help="Include optimizer state in epoch checkpoints. Default 0 keeps ckpts small; enable only for exact continuation.")
    p.add_argument("--save_scaler_in_epoch_ckpt", type=int, default=0, choices=[0, 1], help="Include AMP scaler state in epoch checkpoints. Default 0 keeps ckpts small.")
    p.add_argument("--save_rng_state_in_ckpt", type=int, default=0, choices=[0, 1], help="Include torch/cuda/numpy/python RNG state in checkpoints. Default 0 keeps ckpts lean.")
    p.add_argument("--save_cfg_in_ckpt", type=int, default=1, choices=[0, 1], help="Include compact TrainConfig metadata in checkpoints.")
    p.add_argument(
        "--checkpoint_model_scope",
        type=str,
        default="auto",
        choices=["auto", "trunk-only", "denoiser-only", "joint"],
        help="Module ownership of newly saved training checkpoints. auto maps Static-only training to trunk-only.",
    )
    p.add_argument("--save_component_checkpoints", type=int, default=0, choices=[0, 1], help="Archive disjoint Static-Trunk and denoiser weights only when a terminal checkpoint is saved (normal completion, graceful interrupt, or emergency save). Regular step/epoch checkpoints remain only in outdir.")
    p.add_argument("--component_checkpoint_root", type=str, default="", help="Required with --save_component_checkpoints=1. Root containing only trunk/ and denoiser/ module directories.")
    p.add_argument("--component_checkpoint_run_name", type=str, default="", help="Optional direct-child name below component_checkpoint_root; defaults to the training outdir basename.")
    p.add_argument("--save_ema_in_ckpt", type=int, default=0, choices=[0, 1], help="Embed EMA weights in the main checkpoint. Default 0 avoids doubling checkpoint size.")
    p.add_argument("--resume", type=str, default="", help="Resume from a checkpoint .pt (path).")
    p.add_argument("--resume_static_trunk_component", type=str, default="", help="Load one exact Static-Trunk component checkpoint as weights only. Cannot be combined with --resume.")
    p.add_argument("--resume_denoiser_component", type=str, default="", help="Load one exact denoiser/static-fusion component checkpoint as weights only. Cannot be combined with --resume.")
    p.add_argument("--resume_static_trunk_component_sha256", type=str, default="", help="Optional fail-closed SHA256 for --resume_static_trunk_component.")
    p.add_argument("--resume_denoiser_component_sha256", type=str, default="", help="Optional fail-closed SHA256 for --resume_denoiser_component.")
    p.add_argument(
        "--resume_static_workspace8_head_shape_migration",
        type=int,
        default=0,
        choices=[0, 1],
        help=(
            "Explicit weights migration that may replace only "
            "static_trunk.workspace8_pair_head.* while every other requested "
            "Static-Trunk tensor remains exact."
        ),
    )
    p.add_argument("--resume_shape_safe", type=int, default=1, choices=[0, 1], help="Load only same-key same-shape tensors from old checkpoints; new/reshaped modules keep random init.")
    p.add_argument("--resume_retired_feature_migration", type=int, default=0, choices=[0, 1], help="Explicit weights-only migration mode for checkpoints containing retired feature prefixes/config keys. Optimizer/scaler and counters start fresh; exact resume is forbidden.")
    p.add_argument(
        "--resume_retired_static_exact",
        type=int,
        default=0,
        choices=[0, 1],
        help=(
            "Narrow audited exception for a checkpoint created with static_trunk_only=1. "
            "Only retired frozen-decoder tensors may disappear; active model tensors and "
            "Static optimizer membership/shapes must remain exact."
        ),
    )
    p.add_argument("--resume_load_optimizer", type=int, default=0, choices=[0, 1], help="Restore optimizer state when compatible. Default 0 treats --resume as weight initialization for a new v05 run.")
    p.add_argument("--resume_require_optimizer_state", type=int, default=0, choices=[0, 1], help="Fail fast unless --resume contains an optimizer state that is successfully restored. No-op by default.")
    p.add_argument(
        "--resume_override_optimizer_lrs_from_config",
        type=int,
        default=0,
        choices=[0, 1],
        help=(
            "After restoring optimizer moments, overwrite every param group's lr and target_lr "
            "with the absolute values built from the current config. Matching is fail-fast by "
            "group_name and is idempotent across auto-resume restarts."
        ),
    )
    p.add_argument("--resume_load_scaler", type=int, default=0, choices=[0, 1], help="Restore AMP scaler when compatible. Default 0 keeps resumed v05 runs lightweight.")
    p.add_argument("--resume_require_scaler_state", type=int, default=0, choices=[0, 1], help="When the current runtime has an active GradScaler, fail fast unless its state is present and restored. No-op for BF16/no-scaler runs.")
    p.add_argument("--load_backbone_only", type=int, default=1, choices=[0, 1], help="Load only backbone.* tensors from resume checkpoints when warm-starting a new decoder.")
    p.add_argument("--resume_force_decoder_cold_start", type=int, default=1, choices=[0, 1], help="When load_backbone_only=1, drop strict_se3_decoder.* too. Set 0 only to fully continue a checkpoint from the exact same decoder implementation.")
    p.add_argument("--resume_force_static_trunk_cold_start", type=int, default=0, choices=[0, 1], help="Drop static_trunk/static_fusion tensors on resume for an intentional Static Trunk ablation. Default 0 preserves a same-architecture Static checkpoint.")
    p.add_argument("--resume_reset_optimizer_if_partial", type=int, default=1, choices=[0, 1], help="If shape-safe model loading is partial, do not restore optimizer/scaler state.")
    p.add_argument("--resume_reset_epoch_counter", type=int, default=0, choices=[0, 1], help="Set 1 only for warm-start experiments that should restart at epoch 0. Default 0 keeps checkpoint epoch numbering continuous.")
    p.add_argument("--resume_keep_step_counters", type=int, default=1, choices=[0, 1], help="When --resume_reset_epoch_counter=1, keep global/optimizer step counters from the checkpoint if set.")
    p.add_argument("--resume_report_max_keys", type=int, default=30, help="Maximum missing/shape-skipped keys to print during shape-safe resume.")
    p.add_argument("--resume_exact_within_epoch", type=int, default=0, choices=[0, 1], help="Resume from the exact batch offset recorded in the checkpoint (or overrides below) instead of always starting the next epoch.")
    p.add_argument("--resume_epoch_override", type=int, default=-1, help="Override the epoch used by exact-within-epoch resume. -1 means use checkpoint metadata.")
    p.add_argument("--resume_completed_steps_in_epoch_override", type=int, default=-1, help="Override how many batches were already completed in the resume epoch. Example: 18400 means skip the first 18400 batches and continue from batch 18401.")
    p.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps (micro-batches).")
    p.add_argument("--amp", action="store_true", help="Enable torch autocast mixed precision.")
    p.add_argument("--amp_dtype", type=str, default="bf16", choices=["bf16", "fp16"], help="AMP dtype.")
    p.add_argument("--cpu_offload_cold_batch_fields", type=int, default=1, choices=[0, 1], help="Keep cold sidecars on CPU RAM and move them to GPU only at use sites.")
    p.add_argument("--coflow_sidecar_mode", type=str, default="required", choices=["auto", "none", "required", "optional_per_sample"], help="CoFlow sidecar loading policy. Default required for full Stage2 v05 CoFlowDock caches.")
    p.add_argument("--optimizer_state_cpu_offload", type=int, default=0, choices=[0, 1], help="Keep AdamW optimizer states on CPU RAM except during optimizer.step().")
    p.add_argument("--memory_probe", type=int, default=0, choices=[0, 1], help="Capture per-stage CUDA memory probes for diagnosis.")
    p.add_argument("--memory_probe_sync", type=int, default=0, choices=[0, 1], help="Synchronize CUDA before each memory probe for more exact stage attribution.")
    p.add_argument("--empty_cache_every_steps", type=int, default=0, help="Release cached CUDA blocks every N optimizer steps. 0 disables; useful when host RAM is abundant and allocator fragmentation pins VRAM.")
    p.add_argument("--empty_cache_on_high_reserved_mb", type=float, default=0.0, help="If current CUDA reserved memory exceeds this threshold, proactively release allocator cache before the next forward. 0 disables.")
    p.add_argument("--empty_cache_on_high_reserved_gap_mb", type=float, default=8192.0, help="Only trigger high-reserved cache release when reserved-allocated is at least this many MB.")
    p.add_argument("--empty_cache_do_gc", type=int, default=1, choices=[0, 1], help="Run Python gc.collect() before proactive CUDA cache release.")
    p.add_argument("--empty_cache_do_ipc_collect", type=int, default=1, choices=[0, 1], help="Run torch.cuda.ipc_collect() after proactive CUDA cache release when available.")
    p.add_argument("--empty_cache_sync", type=int, default=0, choices=[0, 1], help="Synchronize CUDA around proactive cache release for more deterministic memory snapshots.")
    p.add_argument("--graceful_stop_file", type=str, default="", help="Shared stop-request file checked at optimizer boundaries. When present, save a full interrupt checkpoint and exit cleanly.")
    p.add_argument("--graceful_stop_check_every_optimizer_steps", type=int, default=1, help="Check graceful_stop_file every N optimizer updates; values below 1 are clamped to 1.")
    p.add_argument("--use_ema", type=int, default=0, choices=[0, 1], help="Enable rank0-only EMA shadow weights.")
    p.add_argument("--ema_decay", type=float, default=0.999, help="EMA decay used after the start point.")
    p.add_argument("--ema_start_epoch", type=int, default=0, help="Start maintaining EMA at/after this 0-based epoch.")
    p.add_argument("--ema_start_optimizer_step", type=int, default=0, help="Optional optimizer-step threshold before EMA starts updating.")
    p.add_argument("--ema_update_every", type=int, default=1, help="Update EMA every N optimizer steps once active.")
    p.add_argument("--ema_save_separate", type=int, default=0, choices=[0, 1], help="Also save *_ema.pt checkpoints with EMA weights as model.")

    # training-time data curation / subset selection
    p.add_argument("--sample_policy", type=str, default="all", choices=["all", "curated_auto", "curated_coarse", "curated_transition", "curated_refine", "curated_core", "curated_refine_highq", "curated_energy_safe", "curated_frontier_hard"], help="Select a curated subset of the current cache_roots for this run.")
    p.add_argument("--sample_phase", type=str, default="auto", choices=["auto", "coarse", "transition", "refine"], help="Override the automatically inferred curation phase.")
    p.add_argument("--sample_budget_frac", type=float, default=0.0, help="Fraction of the current training-sample universe to retain after curation (<=0 uses stage defaults).")
    p.add_argument("--sample_manifest_in", type=str, default="", help="Optional path to an existing selected_ids_manifest.json to reuse.")
    p.add_argument("--sample_refresh_on_resume", type=int, default=0, choices=[0, 1], help="When resuming in the same outdir, recompute curated sample ids instead of reusing the existing manifest.")
    p.add_argument("--sample_feedback_recent_lines", type=int, default=120000, help="How many recent metrics/log lines to inspect for feedback-aware sample selection.")
    p.add_argument("--sample_exclude_ids", nargs="*", default=(), help="Complex IDs to exclude before DataLoader construction, e.g. known OOM outliers.")
    p.add_argument("--sample_exclude_ids_file", type=str, default="", help="Optional text file with one excluded complex ID per line. Comments after # are ignored.")
    p.add_argument("--sample_strict_dedup", type=int, default=1, choices=[0, 1], help="Enable strict crystal-supervision dedup after the original mild intra/cross-root redundancy filtering. Uses crystal supervision only, not noised training states.")
    p.add_argument("--sample_strict_dedup_max_keep", type=int, default=1, help="Maximum representatives to keep per strict duplicate component. Values above 3 are clipped.")

    # sidecars (ESM residue embeddings, energy sidecar, etc.)
    p.add_argument("--use_esm_sidecar", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--esm_sidecar_name", type=str, default="protein_esm_sidecar.pt", help=argparse.SUPPRESS)
    p.add_argument("--use_protein_atom_sidecar", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--protein_atom_sidecar_name", type=str, default="protein_atom_static.pt", help=argparse.SUPPRESS)
    p.add_argument("--use_protein_flex_sidecar", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--protein_flex_sidecar_name", type=str, default="protein_flex_topology_sidecar.pt", help=argparse.SUPPRESS)
    p.add_argument("--use_interaction_sidecar", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--interaction_sidecar_name", type=str, default="interaction_sidecar.pt", help=argparse.SUPPRESS)
    p.add_argument("--enable_affinity_labels", type=int, default=0, choices=[0, 1], help="Enable online PDB-ID-only affinity label matching from --affinity_index_path.")
    p.add_argument("--affinity_index_path", type=str, default="", help="PDBbind-style index file parsed online for pAffinity/Kd/Ki/IC50 labels.")

    # USFM-Dock v1: training/inference consistency. Keep labels in loss, not forward.
    p.add_argument("--strip_interaction_from_forward", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--strip_flex_label_masks_from_forward", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--use_current_pose_flex_masks_forward", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--current_pose_flex_core_dist", type=float, default=3.5)
    p.add_argument("--current_pose_flex_outer_dist", type=float, default=5.0)
    p.add_argument("--current_pose_flex_top_k", type=int, default=24)
    p.add_argument("--current_pose_flex_min_active", type=int, default=0)
    p.add_argument("--flex_allow_topology_fallback_when_mask_empty", type=int, default=0, choices=[0, 1], help="Legacy/debug only: allow current-pose empty flex mask to fallback to full topology pool. Default 0 preserves no-leak strictness.")
    p.add_argument("--flex_context_res_top_k", type=int, default=32, help="Bounded current-pose residue context top-k per batch for the local flex branch.")
    p.add_argument("--flex_context_res_radius", type=float, default=8.0, help="Current-pose residue context radius (A) for the local flex branch.")
    p.add_argument("--flex_max_flex_atoms", type=int, default=512, help="Maximum flexible side-chain atoms selected from active chi residues.")
    p.add_argument("--flex_max_safe_res", type=int, default=64, help="Hard cap on local residue context after distance-prioritized guard.")
    p.add_argument("--flex_max_safe_flex_atoms", type=int, default=512, help="Hard cap on local flexible side-chain atoms after distance-prioritized guard.")
    p.add_argument("--flex_max_safe_total_local_atoms", type=int, default=1024, help="Hard cap on local protein+flex atoms before LocalFlexPocketBranch.")
    p.add_argument("--log_flex_shape_anomaly", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--flex_shape_anomaly_res_th", type=int, default=128, help=argparse.SUPPRESS)
    p.add_argument("--flex_shape_anomaly_atoms_th", type=int, default=1024, help=argparse.SUPPRESS)
    p.add_argument("--allow_label_interaction_forward", type=int, default=0, choices=[0, 1], help=argparse.SUPPRESS)

    # training mode / GT selection
    p.add_argument("--train_mode", type=str, default="a_proj", choices=["a_proj", "a_crystal", "a_mix", "b_rdkit_bias", "c_rdkit_torsion_fullpose_repair"], help="Training mode: proj GT, crystal GT, mixed GT, RDKit torsion bias, or RDKit-like torsion fullpose repair.")
    p.add_argument("--proj_rmsd_max", type=float, default=-1.0, help="If >0, only allow proj GT when qc.proj_rmsd <= this threshold; otherwise fallback per --proj_invalid_action.")
    p.add_argument("--proj_invalid_action", type=str, default="fallback_crystal", choices=["fallback_crystal"], help="Action when proj GT is invalid under threshold. Current behavior: use crystal GT.")
    p.add_argument("--a_mix_proj_prob", type=float, default=0.5, help="In a_mix mode, probability of using a valid proj GT (else crystal).")

    # RDKit torsion sidecar / B-mode
    p.add_argument("--use_rdkit_torsion_sidecar", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--rdkit_torsion_sidecar_name", type=str, default="rdkit_torsion_sidecar.pt", help=argparse.SUPPRESS)
    p.add_argument("--rdkit_bias_beta_max", type=float, default=0.0, help="Maximum RDKit torsion bias strength for b_rdkit_bias mode. 0 preserves legacy behavior.")
    p.add_argument("--rdkit_bias_schedule", type=str, default="one_minus_t", choices=["constant", "linear_t", "one_minus_t"], help="Schedule for RDKit torsion bias strength beta(t).")
    p.add_argument("--rdkit_bias_gamma", type=float, default=1.0, help="Power/gamma used by some RDKit bias schedules.")
    p.add_argument("--rdkit_bias_deg_cap", type=float, default=60.0, help="Per-torsion cap (degrees) applied to RDKit torsion delta before adding bias. <=0 disables.")
    p.add_argument("--rdkit_conf_sample_mode", type=str, default="weighted", choices=["weighted", "uniform", "lowest_energy", "hard_delta", "mixed_hard_delta"], help="RDKit conformer sampling. mixed_hard_delta periodically selects conformers far from crystal torsions for hard c-mode repair.")
    p.add_argument("--rdkit_conf_temperature", type=float, default=1.0, help="Temperature applied to weighted RDKit conformer sampling.")
    p.add_argument("--rdkit_hard_frac", type=float, default=0.30, help="For mixed_hard_delta: probability of choosing a top-delta hard RDKit conformer.")
    p.add_argument("--rdkit_hard_topk", type=int, default=5, help="For hard_delta/mixed_hard_delta: sample uniformly from top-k conformers by torsion delta magnitude.")
    p.add_argument("--rdkit_hard_min_delta_deg", type=float, default=20.0, help="Minimum RMS torsion delta in degrees for a conformer to count as hard; fallback to weighted if none.")
    p.add_argument("--rdkit_torsion_curriculum_mode", type=str, default="off", choices=["off", "balanced_velocity"], help="Optional sign-preserving local/medium/hard scaling of valid v0.2 RDKit deltas.")
    p.add_argument("--rdkit_torsion_local_prob", type=float, default=0.40)
    p.add_argument("--rdkit_torsion_medium_prob", type=float, default=0.35)
    p.add_argument("--rdkit_torsion_hard_prob", type=float, default=0.25)
    p.add_argument("--rdkit_torsion_local_deg_min", type=float, default=5.0)
    p.add_argument("--rdkit_torsion_local_deg_max", type=float, default=20.0)
    p.add_argument("--rdkit_torsion_medium_deg_min", type=float, default=20.0)
    p.add_argument("--rdkit_torsion_medium_deg_max", type=float, default=60.0)
    p.add_argument("--rdkit_torsion_hard_deg_cap", type=float, default=110.0)
    p.add_argument("--torsion_target_repair_enable", type=int, default=1, choices=[0, 1], help="Default-on safe ligand torsion target repair/fallback path.")
    p.add_argument("--rdkit_torsion_fullpose_safe_fallback", type=int, default=1, choices=[0, 1], help="Do not let invalid/all-zero RDKit fullpose deltas override synthetic torsion targets.")
    p.add_argument("--rdkit_torsion_fullpose_per_torsion_fallback", type=int, default=1, choices=[0, 1], help="Use RDKit fullpose deltas only for valid torsions; fallback other torsions to synthetic targets.")
    p.add_argument("--rdkit_torsion_allow_synthetic_fallback", type=int, default=1, choices=[0, 1], help="Allow synthetic torsion targets when RDKit fullpose target is unavailable or invalid.")
    p.add_argument("--rdkit_torsion_align_by_canonical_key", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--rdkit_torsion_align_by_index_fallback", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--rdkit_torsion_require_schema_match", type=int, default=0, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--torsion_delta_override_zero_eps", type=float, default=1e-8, help=argparse.SUPPRESS)
    p.add_argument("--torsion_delta_override_min_nonzero_frac", type=float, default=1e-6, help=argparse.SUPPRESS)
    p.add_argument("--torsion_loss_use_valid_mask", type=int, default=1, choices=[0, 1], help="Mask main-FM torsion loss to valid RDKit/synthetic torsion targets.")
    p.add_argument("--torsion_target_source_logging", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--torsion_rdkit_align_diagnostics", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--torsion_target_guard", type=str, default="warn", choices=["off", "warn", "strict"], help="Guard mode for zero main-FM torsion target when nonzero torsion supervision exists.")
    p.add_argument("--torsion_zero_target_fail_after", type=int, default=50, help=argparse.SUPPRESS)
    p.add_argument("--torsion_zero_target_warn_ratio", type=float, default=0.80, help=argparse.SUPPRESS)

    # FM init distribution / sampling
    p.add_argument("--t_eps", type=float, default=1e-3)
    p.add_argument("--p_trans_anchor", type=float, default=0.8)
    p.add_argument("--trans_anchor_std", type=float, default=2.0)
    p.add_argument("--trans_global_margin", type=float, default=5.0)
    p.add_argument("--trans_scale", type=float, default=10.0, help="Normalize translation velocity target by this Å-scale")
    p.add_argument("--rot_mode", type=str, default="uniform", choices=["uniform", "gaussian"])
    p.add_argument("--rot_sigma", type=float, default=1.0)
    p.add_argument("--p_torsion_local", type=float, default=0.8)
    p.add_argument("--torsion_local_deg", type=float, default=60.0)

    # ---------------------------
    # Curriculum noise scheduling (Search vs Refine)
    # ---------------------------
    p.add_argument("--p_refine", type=float, default=0.8, help="Probability of sampling a Refine-mode FM batch element (rest is Search-mode).")
    # t ranges (t in [0,1], nl = 1-t)
    p.add_argument("--t_search_lo", type=float, default=0.02)
    p.add_argument("--t_search_hi", type=float, default=0.65)
    p.add_argument("--t_refine_lo", type=float, default=0.15)
    p.add_argument("--t_refine_hi", type=float, default=0.85)

    # Refine-mode translation: local around GT centroid vs near-GT anchors
    p.add_argument("--refine_trans_local_p", type=float, default=0.6, help="In Refine mode, probability of sampling translation delta from N(0, std^2).")
    p.add_argument("--refine_trans_local_std", type=float, default=3.5, help="Std (Å) for Refine-mode local translation delta dt0.")
    p.add_argument("--refine_anchor_topk", type=int, default=16, help="In Refine mode, sample anchors from top-k nearest to GT centroid.")
    p.add_argument("--refine_trans_anchor_jitter", type=float, default=1.0, help="Jitter (Å) added to the sampled near-GT anchor position in Refine mode.")

    # Separate rotation scales for Search/Refine (rot_mode is kept for compatibility, but curriculum uses these sigmas)
    p.add_argument("--rot_sigma_search", type=float, default=0.35, help="Rotation sigma (rad) for Search-mode w0 sampling (gaussian).")
    p.add_argument("--rot_sigma_refine", type=float, default=1.0, help="Rotation sigma (rad) for Refine-mode w0 sampling (gaussian).")
    p.add_argument("--rot_deg_clip", type=float, default=90.0, help="Clip applied axis-angle magnitude |aa| in degrees after scaling by s=1-t (0=disable).")

    # Separate torsion sampling for Search/Refine (local-only for Search, larger local for Refine)
    p.add_argument("--p_torsion_local_search", type=float, default=0.995)
    p.add_argument("--torsion_local_deg_search", type=float, default=15.0)
    p.add_argument("--p_torsion_local_refine", type=float, default=0.98)
    p.add_argument("--torsion_local_deg_refine", type=float, default=60.0)
    p.add_argument("--torsion_deg_clip", type=float, default=75.0, help="Clip applied torsion angles |dtheta| in degrees after scaling by s=1-t (0=disable).")
    p.add_argument("--hard_refine_enable", type=int, default=0, choices=[0, 1], help="Enable synthetic hard near-pocket refine states inside c_rdkit_torsion_fullpose_repair.")
    p.add_argument("--hard_refine_prob", type=float, default=0.0, help="Probability among refine-mode complexes to use hard near-pocket corruption.")
    p.add_argument("--hard_refine_t_lo", type=float, default=0.12)
    p.add_argument("--hard_refine_t_hi", type=float, default=0.78)
    p.add_argument("--hard_refine_trans_min", type=float, default=2.0, help="Hard local translation shell min radius in A.")
    p.add_argument("--hard_refine_trans_max", type=float, default=5.5, help="Hard local translation shell max radius in A.")
    p.add_argument("--hard_refine_anchor_jitter", type=float, default=2.0)
    p.add_argument("--hard_refine_rot_sigma", type=float, default=1.35)
    p.add_argument("--hard_refine_flip_prob", type=float, default=0.35, help="Within hard refine, probability of a 90-180 deg orientation flip.")
    p.add_argument("--hard_refine_rot_min_deg", type=float, default=90.0)
    p.add_argument("--hard_refine_rot_max_deg", type=float, default=180.0)
    p.add_argument("--hard_refine_p_torsion_local", type=float, default=0.70)
    p.add_argument("--hard_refine_torsion_local_deg", type=float, default=120.0)

    p.add_argument("--recenter_after_torsion", type=int, default=1, choices=[0, 1], help="1=recenter ligand COM to GT COM after torsion (reduces DOF coupling).")

    # field network
    p.add_argument("--field_hidden", type=int, default=128)
    p.add_argument("--field_time_dim", type=int, default=32)
    p.add_argument("--field_n_message_steps", type=int, default=2)
    p.add_argument("--field_k_nearest_anchors", type=int, default=32)
    p.add_argument("--field_k_la_max", type=int, default=128, help="Max active anchors per complex used for ligand<-anchor cross edges (budget upper bound).")
    p.add_argument("--field_k_la_min", type=int, default=16, help="Min active anchors per complex used for ligand<-anchor cross edges (budget lower bound).")
    p.add_argument("--field_k_lr_max", type=int, default=96, help="Max active residues per complex used for ligand<-residue cross edges (cap upper bound).")
    p.add_argument("--field_k_lr_min", type=int, default=8, help="Min active residues per complex used for ligand<-residue cross edges (cap lower bound).")
    p.add_argument("--field_anchor_anchor_k", type=int, default=16)
    # Cross-edge scheduling extras (few key knobs; others kept fixed)
    p.add_argument("--field_cross_center_warmup", type=float, default=0.25, help="Warmup t before using belief-center for cross-edge local window.")
    p.add_argument("--field_cross_res_radius", type=float, default=8.0, help="Fixed residue radius (Å) around c(t) used for ligand<->residue cross edges.")
    p.add_argument("--field_cross_anchor_explore_epoch_seed", type=int, default=1, help="1=explore branch reshuffled per epoch (deterministic), 0=fixed by anchor ids.")
    p.add_argument("--field_cross_anchor_fallback_dist_w", type=float, default=0.02, help="Distance penalty used when local anchors are insufficient and we fall back to global filling.")
    p.add_argument("--field_forward_physchem_backbone_scale", type=float, default=0.15, help="Late-stage scale for lightweight physchem conditioning in the global backbone.")
    p.add_argument("--field_forward_physchem_nl_start", type=float, default=0.55, help="Noise-level where backbone physchem conditioning begins to ramp on.")
    p.add_argument("--field_forward_physchem_nl_end", type=float, default=0.12, help="Noise-level where backbone physchem conditioning is fully on.")
    p.add_argument("--field_forward_physchem_gate_pow", type=float, default=2.0, help="Power for backbone physchem late-stage gating.")
    p.add_argument("--decoder_impl", type=str, default="strict_se3", choices=["strict_se3"], help="Decoder implementation. This branch keeps only the strict SE(3) interface-preserving decoder.")
    p.add_argument("--strict_se3_hidden_dim", type=int, default=1632, help="Hidden width for the strict SE(3) decoder heads. Default 1632 targets ~85M total params when e3nn TP-lite is enabled with field_hidden=128.")
    p.add_argument("--strict_se3_depth", type=int, default=3, help="MLP depth for strict SE(3) decoder heads.")
    p.add_argument("--strict_se3_rbf_n", type=int, default=16, help="Number of RBF bins for strict SE(3) local geometry features.")
    p.add_argument("--strict_se3_zero_last", type=int, default=0, choices=[0, 1], help="Zero-init strict decoder output heads. Default 0 keeps the new decoder active from step 0.")
    p.add_argument("--strict_se3_lp_atom_topk", type=int, default=12, help="Sparse ligand atom -> protein atom top-k edges per ligand atom inside strict decoder.")
    p.add_argument("--strict_se3_lp_atom_cutoff", type=float, default=6.5, help="Sparse ligand atom -> protein atom cutoff in Angstrom inside strict decoder.")
    p.add_argument("--strict_se3_lp_atom_max_edges", type=int, default=8192, help="Global cap for sparse ligand-protein atom micro-interaction edges per batch.")
    p.add_argument("--strict_se3_use_e3nn_tp", type=int, default=1, choices=[0, 1], help="Enable real e3nn tensor-product / spherical-harmonics Equiformer-lite block inside the strict decoder.")
    p.add_argument("--strict_se3_e3nn_tp_scalar_channels", type=int, default=64, help="Scalar multiplicity for the compact e3nn tensor-product block.")
    p.add_argument("--strict_se3_e3nn_tp_vector_channels", type=int, default=16, help="Vector multiplicity for the compact e3nn tensor-product block.")
    p.add_argument("--strict_se3_e3nn_tp_lmax", type=int, default=2, help="Maximum spherical-harmonics degree for the compact e3nn tensor-product block; use 2 for strong angular expressivity.")
    p.add_argument("--strict_se3_e3nn_tp_radial_hidden", type=int, default=192, help="Radial MLP hidden width for dynamic tensor-product weights.")
    p.add_argument("--strict_se3_use_backbone_vectors", type=int, default=1, choices=[0, 1], help="Expose and consume backbone ligand/residue/anchor vector channels in the strict decoder.")
    p.add_argument("--strict_se3_backbone_vector_scale", type=float, default=0.35, help="Scale for additive strict-decoder residuals from backbone vector channels.")
    p.add_argument("--strict_se3_use_global_to_local_residual", type=int, default=1, choices=[0, 1], help="Write invariant global context back into local scalar tokens before strict decoder heads.")
    p.add_argument("--strict_se3_global_to_local_residual_scale", type=float, default=0.25, help="Scale for global-to-local scalar residual token updates.")
    # Complete Static Constraint Trunk migration.  Defaults remain no-op for the
    # historical BRSE3 baseline; configs/train_coflowdock_static_trunk.yaml
    # enables the entire implemented surface.
    p.add_argument("--static_trunk_enabled", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_trainable", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_only", type=int, default=0, choices=[0, 1], help="Isolated Static Trunk pretraining: freeze and bypass the dynamic generator.")
    p.add_argument("--static_trunk_only_fast_path", type=int, default=1, choices=[0, 1], help="Skip dynamic FM/flex/torsion construction in Static-only mode.")
    p.add_argument("--static_ligand_seed_source", type=str, default="graph", choices=["graph", "rdkit_min_energy_sidecar"], help="Ligand geometry source used only by Static Trunk; Dynamic keeps graph lig_atom_pos_seed.")
    p.add_argument("--static_ligand_seed_sidecar_name", type=str, default="ligand_rdkit_min_energy_sidecar.pt")
    p.add_argument("--static_require_min_energy_seed", type=int, default=1, choices=[0, 1], help="Canonical source safety contract; must remain 1. Passing 0 fails fast rather than enabling graph/crystal fallback.")
    p.add_argument("--static_min_energy_seed_full_preflight", type=int, default=0, choices=[0, 1], help="Load canonical PT + named clean pool PT + graph.pt for every selected sample before a formal clean-seed run.")
    p.add_argument("--static_ddp_sampler_mode", type=str, default="cost_balanced", choices=["standard", "cost_balanced", "replicated"], help="Static-only DDP sampler. cost_balanced pairs similarly expensive complexes across ranks; replicated is debug-only.")
    p.add_argument("--static_ddp_fail_fast", type=int, default=1, choices=[0, 1], help="Avoid per-microstep health collectives in Static-only DDP and terminate on local errors.")
    p.add_argument("--static_ddp_stage_trace", type=int, default=1, choices=[0, 1], help="Write per-rank Static stage timing JSONL files.")
    p.add_argument("--static_trunk_use_esm", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_use_cache", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_cache_schema", type=str, default="static_prior_v1")
    p.add_argument("--static_trunk_hidden", type=int, default=256)
    p.add_argument("--static_trunk_pair_hidden", type=int, default=160)
    p.add_argument("--static_trunk_context_hidden", type=int, default=224)
    p.add_argument("--static_trunk_protein_layers", type=int, default=8)
    p.add_argument("--static_trunk_ligand_layers", type=int, default=6)
    p.add_argument("--static_trunk_cross_layers", type=int, default=8)
    p.add_argument("--static_trunk_recycle_steps", type=int, default=3)
    p.add_argument("--static_trunk_recycle_detach", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_recycle_full_grad", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_intra_recycle_steps", type=int, default=3)
    p.add_argument("--static_trunk_global_recycle_steps", type=int, default=1)
    p.add_argument("--static_trunk_sparse_recycle_steps", type=int, default=3)
    p.add_argument("--static_trunk_global_recycle_detach", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_global_recycle_full_grad", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_global_recycle_feedback_hidden", type=int, default=320)
    p.add_argument("--static_trunk_global_recycle_feedback_dropout", type=float, default=0.10)
    p.add_argument("--static_trunk_global_recycle_feedback_chunk_size", type=int, default=4096)
    p.add_argument("--static_trunk_global_recycle_pair_scale", type=float, default=0.01)
    p.add_argument("--static_trunk_global_recycle_distance_scale", type=float, default=0.01)
    p.add_argument("--static_trunk_global_recycle_route_scale", type=float, default=0.01)
    p.add_argument("--static_trunk_global_recycle_diagnostics", type=int, default=0, choices=[0, 1])
    p.add_argument("--static_trunk_max_refined_edges", type=int, default=768)
    p.add_argument("--static_global_distance_bin_centers", type=str, default="2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,30,32,36,40,48")
    p.add_argument("--static_global_distogram_rank", type=int, default=24)
    p.add_argument("--static_global_distogram_chunk_size", type=int, default=128)
    p.add_argument("--static_global_route_topm", type=int, default=4)
    p.add_argument("--static_global_route_sigma", type=float, default=8.0)
    p.add_argument("--static_global_route_residue_quota", type=float, default=0.30)
    p.add_argument("--static_residue_proximity_cutoff", type=float, default=8.0)
    p.add_argument("--static_residue_proximity_softness", type=float, default=1.0)
    p.add_argument("--static_ligand_spatial_k", type=int, default=12)
    p.add_argument("--static_ligand_spatial_radius", type=float, default=8.0)
    p.add_argument("--static_ligand_geometry_dropout", type=float, default=0.20)
    p.add_argument("--static_ligand_torsion_path_decay", type=float, default=0.70)
    p.add_argument("--static_global_pair_mixer_layers", type=int, default=4)
    p.add_argument("--static_global_pair_mixer_hidden", type=int, default=128)
    p.add_argument("--static_global_pair_mixer_transition_mult", type=int, default=4)
    p.add_argument("--static_global_pair_mixer_dropout", type=float, default=0.0)
    p.add_argument("--static_global_pair_mixer_residual_scale", type=float, default=0.01)
    p.add_argument("--static_global_pair_mixer_checkpointing", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_global_pair_mixer_token_chunk_size", type=int, default=16)
    p.add_argument("--static_global_pair_mixer_edge_chunk_size", type=int, default=2048)
    p.add_argument("--static_global_pair_mixer_residue_k", type=int, default=24)
    p.add_argument("--static_pairformer_layers", type=int, default=6)
    p.add_argument("--static_pairformer_heads", type=int, default=4)
    p.add_argument("--static_pairformer_triangle_hidden", type=int, default=32)
    p.add_argument("--static_pairformer_attention_chunk_size", type=int, default=16)
    p.add_argument("--static_pairformer_broad_min_res", type=int, default=96)
    p.add_argument("--static_pairformer_broad_max_res", type=int, default=192)
    p.add_argument("--static_pairformer_broad_res_fraction", type=float, default=0.30)
    p.add_argument("--static_pairformer_activation_checkpointing", type=int, default=1, choices=[0, 1])
    p.add_argument(
        "--static_pocket_pooling",
        type=str,
        default="topk_mean",
        choices=["max", "topk_mean", "normalized_logsumexp", "normalized_noisy_or"],
        help="Parameter-free ligand-atom to residue pooling for the Anchor-free pocket score.",
    )
    p.add_argument("--static_pocket_pool_topm", type=int, default=4)
    p.add_argument("--static_workspace8_enabled", type=int, default=0, choices=[0, 1])
    p.add_argument(
        "--static_workspace8_head_variant",
        type=str,
        default="small_v1",
        choices=["small_v1", "capacity_upper_bound_v1"],
        help=(
            "Workspace8 pointwise readout. capacity_upper_bound_v1 is allowed "
            "for fixed64 Head-C diagnostics and the formal Phase-II objective."
        ),
    )
    p.add_argument(
        "--static_workspace8_stage",
        type=str,
        default="DISABLED",
        choices=["DISABLED", "A1", "A2", "FRONT", "B_PROBATION", "B"],
    )
    p.add_argument("--static_workspace8_threshold_logit", type=float, default=0.0)
    p.add_argument(
        "--static_workspace8_selector_protocol",
        type=str,
        default="threshold_v1",
        choices=["threshold_v1", "recall_safety_v1"],
    )
    p.add_argument("--static_workspace8_tau_low_logit", type=float, default=-0.5)
    p.add_argument("--static_workspace8_cutoff", type=float, default=8.0)
    p.add_argument("--w_static_workspace8", type=float, default=0.0)
    p.add_argument("--w_static_workspace8_rank", type=float, default=0.0)
    p.add_argument("--static_workspace8_rank_margin", type=float, default=1.0)
    p.add_argument("--static_workspace8_rank_far_cutoff", type=float, default=10.0)
    p.add_argument("--static_workspace8_rank_hard_positive_k", type=int, default=32)
    p.add_argument("--static_workspace8_rank_hard_negative_k", type=int, default=32)
    p.add_argument("--static_workspace8_auto_transition", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_workspace8_readiness_every_updates", type=int, default=200)
    p.add_argument("--static_workspace8_readiness_min_valid_complexes", type=int, default=256)
    p.add_argument("--static_workspace8_readiness_consecutive", type=int, default=3)
    p.add_argument("--static_workspace8_a1_min_updates", type=int, default=500)
    p.add_argument("--static_workspace8_a2_min_updates", type=int, default=1000)
    p.add_argument("--static_workspace8_probation_updates", type=int, default=200)
    p.add_argument("--static_workspace8_a1_min_logit_gap", type=float, default=0.5)
    p.add_argument("--static_workspace8_a1_min_res_recall", type=float, default=0.80)
    p.add_argument("--static_workspace8_a1_min_pair_recall", type=float, default=0.70)
    p.add_argument("--static_workspace8_a1_min_selected_pairs", type=float, default=64.0)
    p.add_argument("--static_workspace8_a1_max_emergency_frac", type=float, default=0.01)
    p.add_argument("--static_workspace8_a1_max_cap_hit_frac", type=float, default=0.50)
    p.add_argument("--static_workspace8_a2_min_res_recall", type=float, default=0.85)
    p.add_argument("--static_workspace8_a2_max_res_false_frac", type=float, default=0.30)
    p.add_argument("--static_workspace8_a2_max_pair_false_frac", type=float, default=0.45)
    p.add_argument("--static_workspace8_a2_min_7_8_recall", type=float, default=0.65)
    p.add_argument("--static_workspace8_a2_max_emergency_frac", type=float, default=0.005)
    p.add_argument("--static_workspace8_a2_max_cap_hit_frac", type=float, default=0.50)
    p.add_argument("--static_workspace8_max_pf_distance_degradation", type=float, default=0.10)
    p.add_argument("--static_distance_pairformer_refine_weight", type=float, default=0.25)
    p.add_argument("--static_distance_pairformer_refine_warmup_updates", type=int, default=0)
    p.add_argument("--static_distance_pairformer_refine_ramp_updates", type=int, default=0)
    p.add_argument("--static_distance_sparse_refine_weight", type=float, default=0.25)
    p.add_argument("--static_distance_sparse_refine_warmup_updates", type=int, default=0)
    p.add_argument("--static_distance_sparse_refine_ramp_updates", type=int, default=0)
    p.add_argument("--static_require_complete_ligand_endpoint", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_min_holo_res_valid_frac", type=float, default=0.50)
    p.add_argument("--static_min_holo_res_valid_n", type=int, default=16)
    p.add_argument("--static_min_valid_pair_n", type=int, default=128)
    p.add_argument("--static_coverage_full_frac", type=float, default=0.90)
    p.add_argument("--static_coverage_weight_floor", type=float, default=0.25)
    p.add_argument("--static_trunk_route_quota", type=int, default=160, help="Static-prior edge quota used by the downstream Local Interface Builder; not a Trunk forward selector.")
    p.add_argument("--static_trunk_checkpoint_cross_blocks", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_trunk_checkpoint_protein_tail", type=int, default=1, choices=[0, 1])
    p.add_argument("--static_fusion_hidden", type=int, default=384, help="Hidden width for the lightweight Static Conditioning Adapter.")
    p.add_argument("--static_trunk_adapter_alpha", type=float, default=0.10)
    p.add_argument("--static_trunk_route_bias_scale", type=float, default=0.35, help="Base static route-bias scale.")
    p.add_argument("--static_trunk_route_bias_high_noise", type=float, default=1.0)
    p.add_argument("--static_trunk_route_bias_low_noise", type=float, default=1.0)
    p.add_argument("--field_static_route_force_anchor_topk", type=int, default=0, help="Force top static-prior anchors into backbone ligand<-anchor context per complex.")
    p.add_argument("--field_static_route_force_res_topk", type=int, default=0, help="Force top static-prior residues into backbone ligand<->residue context per complex.")
    p.add_argument("--field_static_route_high_noise_boost", type=float, default=1.0, help="Multiply static route edge quota at high noise by a linear boost from 1 to this value.")
    p.add_argument("--field_static_route_min_msg_scale", type=float, default=0.0, help="Minimum nonnegative message scale for static route edges.")
    p.add_argument("--static_arch_migration", type=int, default=0, choices=[0, 1], help="Load a legacy Static Trunk checkpoint as a controlled partial migration while preserving dynamic modules.")
    p.add_argument("--static_architecture_id", type=str, default="global_distogram_v4_factorized_pairmixer_pairformer6_endpoint_contract_v4", help="Persistent Static architecture identity used to distinguish one-time migration from exact continuation.")
    p.add_argument("--static_arch_migration_min_reuse_ratio", type=float, default=0.95)
    p.add_argument("--static_arch_migration_min_module_reuse_ratio", type=float, default=1.0)
    p.add_argument("--static_arch_migration_reset_epoch_counter", type=int, default=0, choices=[0, 1], help="Reset epoch numbering only on an actual old->new Static architecture migration; exact same-architecture resumes remain continuous.")
    p.add_argument("--static_arch_migration_reset_all_counters", type=int, default=0, choices=[0, 1], help="Reset epoch/global/optimizer/static clocks on an actual Static architecture migration.")
    p.add_argument("--static_v4_new_module_warmup_updates", type=int, default=200)
    p.add_argument("--static_v5_new_module_warmup_updates", type=int, default=200)
    p.add_argument("--pocket_locator_joint", type=int, default=0, choices=[0, 1], help="Train Static Trunk + backbone pocket belief on mixed current-state localization states; decoder can be bypassed.")
    p.add_argument("--pocket_locator_only_forward", type=int, default=1, choices=[0, 1], help="1=bypass strict decoder during pocket locator training.")
    p.add_argument("--pocket_locator_freeze_decoder", type=int, default=1, choices=[0, 1], help="Freeze non-locator modules before optimizer creation.")
    p.add_argument("--pocket_locator_train_static_trunk", type=int, default=1, choices=[0, 1])
    p.add_argument("--pocket_locator_train_static_fusion", type=int, default=1, choices=[0, 1])
    p.add_argument("--pocket_locator_train_backbone", type=int, default=1, choices=[0, 1])
    p.add_argument("--pocket_locator_true_pocket_prob", type=float, default=0.35)
    p.add_argument("--pocket_locator_pred_pocket_prob", type=float, default=0.35)
    p.add_argument("--pocket_locator_wrong_pocket_prob", type=float, default=0.20)
    p.add_argument("--pocket_locator_far_global_prob", type=float, default=0.10)
    p.add_argument("--pocket_locator_t_lo", type=float, default=0.05)
    p.add_argument("--pocket_locator_t_hi", type=float, default=0.60)
    p.add_argument("--pocket_locator_center_jitter", type=float, default=2.0)
    p.add_argument("--pocket_locator_rot_sigma", type=float, default=1.0)
    p.add_argument("--pocket_locator_pred_topk", type=int, default=8)
    p.add_argument("--pocket_locator_pred_top1_prob", type=float, default=0.0, help="If any pred-pocket bucket prob is >0, probability of using top1 static pocket.")
    p.add_argument("--pocket_locator_pred_top23_prob", type=float, default=0.0, help="Top1-biased pred-pocket sampler probability for top2/top3 static pockets.")
    p.add_argument("--pocket_locator_pred_hardneg_prob", type=float, default=0.0, help="Top1-biased pred-pocket sampler probability for high-score wrong anchors.")
    p.add_argument("--pocket_locator_positive_cutoff", type=float, default=6.0)
    p.add_argument("--pocket_locator_wrong_min_dist", type=float, default=12.0)
    p.add_argument("--pocket_locator_far_min_dist", type=float, default=18.0)
    p.add_argument("--pocket_locator_recenter_multistep_prob", type=float, default=0.0)
    p.add_argument("--pocket_locator_recenter_alpha", type=float, default=0.75)
    p.add_argument("--pocket_locator_step2_t_delta", type=float, default=0.20)
    p.add_argument("--pocket_locator_step2_loss_weight", type=float, default=0.50)
    p.add_argument("--pocket_refine_joint", type=int, default=0, choices=[0, 1], help="Pocket-local full-DOF refinement mode; keeps strict decoder active and logs pref_* coverage.")
    p.add_argument("--pocket_refine_mode", type=str, default="oracle", help="R0 supports oracle only; predicted-pocket refinement is staged after coverage smoke.")
    p.add_argument("--pocket_refine_coverage_metrics", type=int, default=1, choices=[0, 1])
    p.add_argument("--pocket_refine_full_dof_weight_enable", type=int, default=1, choices=[0, 1])
    p.add_argument("--pocket_refine_weight_oracle", type=float, default=1.0)
    p.add_argument("--pocket_refine_weight_good", type=float, default=1.0)
    p.add_argument("--pocket_refine_weight_hard", type=float, default=0.5)
    p.add_argument("--pocket_refine_weight_bad", type=float, default=0.0)
    p.add_argument("--pocket_refine_good_dcc", type=float, default=6.0)
    p.add_argument("--pocket_refine_hard_dcc", type=float, default=10.0)
    p.add_argument("--pocket_refine_min_loss_coverage", type=float, default=0.0)
    p.add_argument("--pocket_refine_low_coverage_scale", type=float, default=0.0)
    p.add_argument("--pocket_refine_residue_contact_cutoff", type=float, default=8.0)
    p.add_argument("--pocket_refine_atom_contact_cutoff", type=float, default=4.5)
    # ligand-conditioned belief (posterior) & ligand->anchor feedback (optional)
    p.add_argument("--field_belief_use_ligand", type=int, default=1, help="1=use ligand-conditioned belief (posterior), 0=protein-only belief")
    p.add_argument("--field_belief_use_ligand_attention", type=int, default=1, help="1=use ligand->anchor attention evidence")
    p.add_argument("--field_belief_use_ligand_geom", type=int, default=1, help="1=use ligand-anchor geometric evidence")
    p.add_argument("--field_belief_ligand_beta_min", type=float, default=0.1)
    p.add_argument("--field_belief_ligand_beta_max", type=float, default=1.0)
    p.add_argument("--field_belief_ligand_attn_tau_min", type=float, default=2.0)
    p.add_argument("--field_belief_ligand_attn_tau_max", type=float, default=6.0)
    p.add_argument("--field_belief_ligand_geom_tau", type=float, default=2.0)
    p.add_argument("--field_belief_ligand_contact_r", type=float, default=4.5)
    p.add_argument("--field_belief_ligand_contact_s", type=float, default=1.0)

    p.add_argument("--field_ligand_to_anchor_k", type=int, default=8, help="late-time ligand->anchor feedback kNN (0=disable)")
    p.add_argument("--field_ligand_to_anchor_nl_start", type=float, default=0.6)
    p.add_argument("--field_ligand_to_anchor_nl_end", type=float, default=0.2)
    p.add_argument("--field_ligand_to_anchor_scale", type=float, default=0.3)
    p.add_argument("--field_ligand_to_residue_k", type=int, default=4, help="late-time ligand->residue feedback kNN (0=disable)")
    p.add_argument("--field_ligand_to_residue_nl_start", type=float, default=0.7)
    p.add_argument("--field_ligand_to_residue_nl_end", type=float, default=0.25)
    p.add_argument("--field_ligand_to_residue_scale", type=float, default=0.25)


    # loss weights
    p.add_argument("--w_trans", type=float, default=1.0)
    p.add_argument("--w_rot", type=float, default=1.0)
    p.add_argument("--w_torsion", type=float, default=1.0)
    p.add_argument(
        "--w_torsion_pure",
        type=float,
        default=0.0,
        help="Weight for torsion purity regularizer (DOF-level decoupling)",
    )
    p.add_argument("--use_protein_flex", type=int, default=0, choices=[0, 1], help="Enable protein side-chain chi auxiliary supervision during training")
    p.add_argument("--w_chi", type=float, default=0.0, help="Weight for FM loss on protein chi velocities")
    p.add_argument("--w_sc_atom", type=float, default=0.0, help="Weight for side-chain atom consistency loss")
    p.add_argument("--w_inter_pair", type=float, default=0.0, help="Weight for candidate-pair interaction type focal loss")
    p.add_argument("--w_inter_dist", type=float, default=0.0, help="Weight for positive-pair minimum-distance regression")
    p.add_argument("--w_inter_geom_dist", type=float, default=0.0, help="Weight for instance-level interaction distance geometry")
    p.add_argument("--w_inter_geom_angle", type=float, default=0.0, help="Weight for instance-level interaction angle geometry")
    p.add_argument("--w_inter_geom_angle2", type=float, default=0.0, help="Weight for instance-level interaction second-angle geometry")
    p.add_argument("--w_inter_geom_offset", type=float, default=0.0, help="Weight for instance-level interaction offset geometry")
    p.add_argument("--w_static_distance", type=float, default=0.0, help="Static Trunk hierarchical global all-pair distogram loss weight; includes a smaller sparse-interface refinement term.")
    p.add_argument("--w_static_pocket_retrieval", type=float, default=0.0, help="Whole-protein hard-positive/far-negative residue retrieval loss weight.")
    p.add_argument("--w_static_pocket_local_rank", type=float, default=0.0, help="Broad-local pocket residue ranking loss weight.")
    p.add_argument("--w_static_pocket_calibration", type=float, default=0.0, help="Broad-local balanced BCE calibration loss weight.")
    p.add_argument("--static_training_objective_id", type=str, default="static_legacy_or_unspecified", help="Explicit Static training-objective protocol written into checkpoints and logs.")
    p.add_argument("--static_pf_selector_diagnostics", type=int, default=0, choices=[0, 1], help="Compute PF selector alignment/interface diagnostics even when their training weight is zero.")
    p.add_argument("--w_static_pf_selector_rank", type=float, default=0.0, help="Weight for the parameter-free PF atom-wise selector RankNet alignment objective.")
    p.add_argument("--static_pf_selector_rank_positive_cutoff", type=float, default=6.0)
    p.add_argument("--static_pf_selector_rank_far_cutoff", type=float, default=10.0)
    p.add_argument("--static_pf_selector_rank_hard_positive_k", type=int, default=4)
    p.add_argument("--static_pf_selector_rank_hard_negative_k", type=int, default=8)
    p.add_argument("--static_pf_selector_rank_ramp_updates", type=int, default=1000)
    p.add_argument("--static_pf_selector_rank_start_update", type=int, default=-1)
    p.add_argument("--static_pocket_positive_cutoff", type=float, default=6.0)
    p.add_argument("--static_pocket_core_cutoff", type=float, default=4.5)
    p.add_argument("--static_pocket_far_cutoff", type=float, default=10.0)
    p.add_argument("--static_pocket_retrieval_margin", type=float, default=0.5)
    p.add_argument("--static_pocket_local_margin", type=float, default=0.5)
    p.add_argument("--static_pocket_hard_positive_k", type=int, default=8)
    p.add_argument("--static_pocket_hard_negative_k", type=int, default=16)
    p.add_argument("--static_pocket_loss_warmup_updates", type=int, default=500)
    p.add_argument("--inter_focal_gamma_pos", type=float, default=2.0)
    p.add_argument("--inter_focal_gamma_neg", type=float, default=1.0)
    p.add_argument("--inter_hardneg_alpha", type=float, default=2.0)
    p.add_argument("--inter_hardneg_dist_cutoff", type=float, default=5.5)
    p.add_argument("--chi_sigma_deg", type=float, default=25.0, help="Stddev of chi corruption at t=0 (degrees)")
    p.add_argument("--chi_deg_clip", type=float, default=60.0, help="Clip on chi corruption magnitude in degrees")
    p.add_argument("--flex_enable_nl_start", type=float, default=0.55, help="Noise-level gate start for chi supervision")
    p.add_argument("--flex_enable_nl_end", type=float, default=0.15, help="Noise-level gate fully-on point for chi supervision")
    p.add_argument("--flex_core_noise_scale", type=float, default=1.0, help="Scale factor for core chi corruption")
    p.add_argument("--flex_outer_noise_scale", type=float, default=0.5, help="Scale factor for outer chi corruption")
    p.add_argument("--flex_dist_cutoff", type=float, default=8.0)
    p.add_argument("--flex_max_atoms", type=int, default=512)
    p.add_argument("--flex_max_chi", type=int, default=64)
    p.add_argument("--flex_max_candidate_pairs", type=int, default=512, help="Hard cap on online local-flex interaction candidate pairs.")
    p.add_argument("--max_interaction_types", type=int, default=14)
    p.add_argument("--flex_refine_steps", type=int, default=2, help="Iterative chi refinement steps inside the local refiner")
    p.add_argument("--flex_refine_blocks", type=int, default=2, help="Number of shared local tri-partite refine blocks")
    p.add_argument("--flex_branch_expansion", type=int, default=4, help="Width knob for the main local coupled refiner (chi/local context), kept separate from gate/interaction widths")
    p.add_argument("--flex_gate_expansion", type=int, default=6, help="Independent width knob for residue activation/responsibility heads only")
    p.add_argument("--flex_interaction_expansion", type=int, default=8, help="Independent width knob for interaction heads only")
    p.add_argument("--inter_candidate_topk_per_lig", type=int, default=6, help="Online candidate interaction residues per local ligand atom")
    p.add_argument("--inter_candidate_dist_cutoff", type=float, default=7.5, help="Online candidate interaction cutoff (A)")
    p.add_argument("--inter_candidate_res_center_branch_enable", type=int, default=1, choices=[0, 1], help="Use residue-center candidate branch for online local interaction pairs.")
    p.add_argument("--inter_candidate_atom_branch_enable", type=int, default=1, choices=[0, 1], help="Use protein-atom-nearest branch mapped back to residues for online local interaction pairs.")
    p.add_argument("--inter_candidate_atom_topk_per_lig", type=int, default=16, help="Protein atom top-k per local ligand atom for atom-nearest interaction candidates.")
    p.add_argument("--inter_candidate_atom_dist_cutoff", type=float, default=6.0, help="Protein atom distance cutoff for atom-nearest interaction candidates.")
    p.add_argument("--inter_candidate_atom_max_res_per_lig", type=int, default=12, help="Max unique residues contributed per ligand atom by atom-nearest candidates.")
    p.add_argument("--inter_candidate_balanced_cap_enable", type=int, default=1, choices=[0, 1], help="Balance final interaction candidate cap across per-ligand and source quotas.")
    p.add_argument("--inter_candidate_per_lig_atom_min_k", type=int, default=4, help="Minimum candidate-pair budget per local ligand atom before source quota fill.")
    p.add_argument("--inter_candidate_source_quota_res_center", type=float, default=0.35, help="Approximate final cap quota for residue-center branch.")
    p.add_argument("--inter_candidate_source_quota_atom", type=float, default=0.50, help="Approximate final cap quota for protein-atom-nearest branch.")
    p.add_argument("--flex_atom_rescue_enable", type=int, default=0, choices=[0, 1], help="Rescue local_res with ligand-atom to protein-atom nearest residues before local-flex selection.")
    p.add_argument("--flex_atom_rescue_topk_per_lig", type=int, default=24)
    p.add_argument("--flex_atom_rescue_dist_cutoff", type=float, default=7.0)
    p.add_argument("--flex_atom_rescue_max_res_per_lig", type=int, default=16)
    p.add_argument("--flex_atom_rescue_max_total_res", type=int, default=48)
    p.add_argument("--flex_local_res_source_cap_enable", type=int, default=0, choices=[0, 1], help="Use source-aware active/rescue/center cap for local_res.")
    p.add_argument("--flex_local_res_rescue_quota_frac", type=float, default=0.50)
    p.add_argument("--flex_local_res_center_quota_frac", type=float, default=0.35)
    p.add_argument("--flex_local_res_active_keep_all", type=int, default=1, choices=[0, 1])
    p.add_argument("--flex_local_lig_keep_all_in_batch", type=int, default=0, choices=[0, 1], help="Keep all ligand atoms for selected batch items before interaction/refinement local context.")
    p.add_argument("--pocket_local_broad_crop_enable", type=int, default=0, choices=[0, 1], help="Use label-free ligand-atom to protein-atom broad interface crop for pocket-local refinement.")
    p.add_argument("--pocket_local_broad_res_shell", type=float, default=12.0, help="Residue crop shell: any protein atom in residue within this distance to any ligand atom.")
    p.add_argument("--pocket_local_broad_atom_shell", type=float, default=10.0, help="Protein atom crop shell inside broad local residues.")
    p.add_argument("--pocket_local_broad_pair_shell", type=float, default=12.0, help="Ligand-atom x residue pair shell before broad candidate cap.")
    p.add_argument("--pocket_local_broad_prior_topk", type=int, default=32, help="Optional p_res/static-prior top residues per complex unioned into broad local_res.")
    p.add_argument("--pocket_local_broad_keep_all_lig", type=int, default=1, choices=[0, 1], help="Keep all ligand atoms in selected complexes under broad crop.")
    p.add_argument("--pocket_local_broad_per_lig_pair_min_k", type=int, default=8, help="Minimum broad candidate residue pairs retained per ligand atom before total pair cap.")
    p.add_argument("--pocket_local_broad_fallback_to_old", type=int, default=1, choices=[0, 1], help="Fallback to legacy local builder if broad crop produces too few residues.")
    p.add_argument("--pocket_local_broad_min_res", type=int, default=8, help="Minimum broad local residues before fallback to the legacy builder.")
    p.add_argument("--pocket_local_broad_active_chi_from_local_res", type=int, default=0, choices=[0, 1], help="Allow valid side-chain chi from broad local_res to enter the local chi action set.")
    p.add_argument("--pocket_local_broad_ignore_chi_mask", type=int, default=0, choices=[0, 1], help="When using broad chi action set, ignore current-pose chi_enable_mask and rely on valid chi plus crop/cap.")
    p.add_argument("--receptor_shell_loss_enable", type=int, default=0, choices=[0, 1], help="Apply interface/near/outer/far shell-aware weights to protein full-residue frame and chi losses.")
    p.add_argument("--receptor_shell_interface_radius", type=float, default=8.0)
    p.add_argument("--receptor_shell_near_radius", type=float, default=12.0)
    p.add_argument("--receptor_shell_outer_radius", type=float, default=18.0)
    p.add_argument("--fullres_loss_interface_weight", type=float, default=1.0)
    p.add_argument("--fullres_loss_near_weight", type=float, default=0.5)
    p.add_argument("--fullres_loss_outer_weight", type=float, default=0.15)
    p.add_argument("--fullres_loss_far_weight", type=float, default=0.02)
    p.add_argument("--fullres_chi_loss_interface_weight", type=float, default=1.0)
    p.add_argument("--fullres_chi_loss_near_weight", type=float, default=0.3)
    p.add_argument("--fullres_chi_loss_outer_weight", type=float, default=0.05)
    p.add_argument("--fullres_chi_loss_far_weight", type=float, default=0.0)
    p.add_argument("--pose_refine_expansion", type=int, default=10, help="Expansion factor for shared pose refinement context")
    p.add_argument("--pose_ctx_out_mult", type=int, default=2, help="Output multiplier for the shared pose context width")
    p.add_argument("--enable_torsion_stateflow_v3", type=int, default=0, choices=[0, 1], help="Replace the legacy strict torsion readout with signed-state Torsion StateFlow V3.")
    p.add_argument("--torsion_v3_hidden", type=int, default=512)
    p.add_argument("--torsion_v3_graph_blocks", type=int, default=4)
    p.add_argument("--torsion_v3_message_hidden", type=int, default=768)
    p.add_argument("--torsion_v3_direct_residual_mix", type=float, default=0.25)
    p.add_argument("--torsion_v3_s_min", type=float, default=0.05)
    p.add_argument("--torsion_v3_dense_limit", type=int, default=48)
    p.add_argument("--torsion_v3_nearest_topk", type=int, default=24)
    p.add_argument("--torsion_v3_strict_inputs", type=int, default=1, choices=[0, 1])
    p.add_argument("--torsion_v3_schedule_enable", type=int, default=0, choices=[0, 1], help="Use one-run V3-only warmup followed by conservative joint unfreezing.")
    p.add_argument("--torsion_v3_warmup_updates", type=int, default=500)
    p.add_argument("--torsion_v3_warmup_lr", type=float, default=3e-5)
    p.add_argument("--torsion_v3_joint_lr", type=float, default=1e-5)
    p.add_argument("--torsion_v3_joint_decoder_lr", type=float, default=3e-7)
    p.add_argument("--torsion_v3_joint_backbone_lr", type=float, default=1e-7)
    p.add_argument("--torsion_v3_joint_static_fusion_lr", type=float, default=6e-8)
    p.add_argument("--torsion_v3_milestone_updates", nargs="+", type=int, default=[200, 500, 1000, 2500, 5000], help="Relative optimizer updates that force a retained step checkpoint during a V3 run.")
    p.add_argument("--enable_protein_frame_head", type=int, default=1, choices=[0, 1], help="Enable the state-conditioned coefficient-based residue-frame endpoint head.")
    p.add_argument("--protein_frame_hidden", type=int, default=512, help="Hidden width for the residue-frame endpoint adapter.")
    p.add_argument("--protein_frame_max_tr_step", type=float, default=1.5, help="Bound on predicted residue-frame translation update.")
    p.add_argument("--protein_frame_max_rot_deg", type=float, default=15.0, help="Bound on predicted residue-frame rotation update in degrees.")
    p.add_argument("--ligand_trans_max_step", type=float, default=0.0, help="Optional ligand translation bound; <=0 inherits protein_frame_max_tr_step for compatibility.")
    p.add_argument("--ligand_rot_max_deg", type=float, default=0.0, help="Optional ligand rotation bound in degrees; <=0 inherits protein_frame_max_rot_deg for compatibility.")
    p.add_argument("--protein_frame_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init final ProteinFrameHead layer for checkpoint-safe warm start.")
    p.add_argument("--enable_fullres_outputs", type=int, default=1, choices=[0, 1], help="Keep ligand+protein full-DOF output schema active regardless of decoy source.")
    p.add_argument("--enable_allres_chi_head", type=int, default=1, choices=[0, 1], help="Enable all-residue K=4 protein chi head.")
    p.add_argument("--allres_chi_hidden", type=int, default=256, help="Hidden width for all-residue chi head.")
    p.add_argument("--allres_chi_k", type=int, default=4, help="Number of chi slots predicted per residue. v06 default is K=4.")
    p.add_argument("--allres_chi_max_step_deg", type=float, default=180.0, help="Maximum all-residue chi velocity/update in degrees.")
    p.add_argument("--allres_chi_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init all-residue chi head for checkpoint-safe warm start.")
    p.add_argument("--protein_underamp_penalty_scale", type=float, default=0.25, help="Penalty mixed into protein frame/chi losses when predicted amplitude falls below the target ratio.")
    p.add_argument("--protein_underamp_min_ratio", type=float, default=0.70, help="Minimum desired protein-DOF prediction/target amplitude ratio for the under-amplitude penalty.")
    p.add_argument("--protein_underamp_target_eps", type=float, default=1e-3, help="Ignore near-zero protein targets in the under-amplitude penalty.")
    p.add_argument("--protein_underamp_huber_beta", type=float, default=0.10, help="Huber beta for the protein under-amplitude gap penalty.")
    p.add_argument("--learned_gate_min_scale", type=float, default=1.0, help="Deprecated compatibility option; strict protein DOF outputs no longer use learned gate loss scales.")
    p.add_argument("--enable_coflow_chi_residual", type=int, default=1, choices=[0, 1], help="Enable a direct CoFlow protein-chi velocity residual bypass.")
    p.add_argument("--coflow_chi_residual_mix", type=float, default=1.0, help="Mixing weight for the direct CoFlow protein-chi residual bypass. Default makes it the main CoFlow chi path.")
    p.add_argument("--coflow_chi_residual_hidden", type=int, default=256, help="Hidden width for the CoFlow protein-chi residual bypass.")
    p.add_argument("--coflow_chi_residual_max_step_deg", type=float, default=180.0, help="Maximum absolute protein-chi residual velocity in degrees.")
    p.add_argument("--coflow_chi_residual_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init final CoFlow protein-chi residual layer for checkpoint-safe warm start.")
    p.add_argument("--legacy_chi_decoder_gate_floor", type=float, default=0.20, help="Minimum internal gate for the revived legacy protein-chi decoder.")
    p.add_argument("--legacy_chi_decoder_direct_mix", type=float, default=1.0, help="Mixing scale for the direct velocity seed inside the revived legacy chi decoder.")
    p.add_argument("--legacy_chi_decoder_max_step_deg", type=float, default=180.0, help="Bound for the revived legacy chi decoder output in degrees.")
    p.add_argument("--legacy_chi_decoder_direct_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init the revived legacy direct chi seed for checkpoint-safe warm start.")
    p.add_argument("--enable_coflow_pt_v05_fields", type=int, default=1, choices=[0, 1], help="Load/use CoFlowDock v0.5 endpoint, mechanism-region and path-probe fields. Default 1 requires v05 for Stage2 training.")
    p.add_argument("--allow_v04_pt_fallback", type=int, default=0, choices=[0, 1], help="Allow v0.4 CoFlow fields to construct equivalent targets when v0.5 sidecars are absent. Default 0 fails fast on missing v05 fields.")
    p.add_argument("--coflow_region_fallback_mode", type=str, default="none", choices=["geometry", "none"], help="Fallback mode for mechanism region fields when v0.5 region sidecar is absent.")
    p.add_argument("--enable_coflow_state_conditioner", type=int, default=1, choices=[0, 1], help="Enable gated current-state conditioner over ligand/residue hidden states.")
    p.add_argument("--coflow_state_conditioner_hidden", type=int, default=1024, help="Hidden width for CoFlowStateConditioner.")
    p.add_argument("--coflow_state_conditioner_layers", type=int, default=2, help="Number of hidden layers in CoFlowStateConditioner.")
    p.add_argument("--coflow_state_conditioner_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init final CoFlowStateConditioner layers for checkpoint-safe warm start.")
    p.add_argument("--enable_unified_recognition_velocity_head", type=int, default=1, choices=[0, 1], help="Enable additive unified recognition velocity adapter for residue frames and ligand torsions.")
    p.add_argument("--unified_velocity_hidden", type=int, default=2048, help="Hidden width for UnifiedRecognitionVelocityHead.")
    p.add_argument("--unified_velocity_mix", type=float, default=1.0, help="Mixing scale for UnifiedRecognitionVelocityHead additive residuals.")
    p.add_argument("--unified_torsion_mix", type=float, default=1.0, help="Dedicated mixing scale for unified ligand torsion residual velocity.")
    p.add_argument("--unified_velocity_max_torsion_step_deg", type=float, default=180.0, help="Bound on unified ligand torsion residual velocity.")
    p.add_argument("--unified_velocity_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init final unified velocity layers for checkpoint-safe warm start.")
    p.add_argument("--enable_mechanism_region_anchor_head", type=int, default=1, choices=[0, 1], help="Enable mechanism-region residue scores for blind flexible docking conditioning/diagnostics.")
    p.add_argument("--mechanism_anchor_hidden", type=int, default=1024, help="Hidden width for MechanismRegionAnchorHead.")
    p.add_argument("--mechanism_anchor_loss_weight", type=float, default=0.0, help="Small optional soft mechanism loss weight; 0 disables.")
    p.add_argument("--mechanism_anchor_zero_init", type=int, default=1, choices=[0, 1], help="Zero-init final mechanism head layer for checkpoint-safe warm start.")
    p.add_argument("--use_coflow_online_decoy", type=int, default=1, choices=[0, 1], help="Enable CoFlow online current-state decoy auxiliary forward.")
    p.add_argument("--coflow_online_decoy_prob", type=float, default=1.0, help="Probability of running the CoFlow online decoy aux forward per micro-step.")
    p.add_argument("--coflow_online_forward_mode", type=str, default="aux", choices=["aux"], help="CoFlow online forward mode. aux uses a second DDP-safe forward.")
    p.add_argument("--coflow_decoy_t_lo", type=float, default=0.45)
    p.add_argument("--coflow_decoy_t_hi", type=float, default=0.90)
    p.add_argument("--coflow_decoy_trans_std", type=float, default=1.5)
    p.add_argument("--coflow_decoy_atom_noise_std", type=float, default=0.15)
    p.add_argument("--coflow_decoy_res_noise_std", type=float, default=0.05)
    p.add_argument("--coflow_target_mode", type=str, default="velocity", choices=["velocity", "endpoint"], help="CoFlow aux target semantics: velocity matches flow integration; endpoint is one-step residual correction.")
    p.add_argument("--coflow_lig_tor_target_mode", type=str, default="current_geom", choices=["current_geom", "sidecar"], help="CoFlow ligand torsion target source. current_geom recomputes current->holo target from the actual online decoy coordinates; sidecar keeps legacy seed/holo deltas.")
    p.add_argument("--coflow_res_tr_target_mode", type=str, default="current_geom", choices=["current_geom", "sidecar"], help="CoFlow residue translation target source. current_geom recomputes current protein-decoy->holo velocity after noise/ColdBridge fusion.")
    p.add_argument("--enable_cb_coflow_bridge", type=int, default=1, choices=[0, 1], help="Fuse the ColdBridge B0-B5 protein path into the online CoFlow current protein state.")
    p.add_argument("--cb_coflow_near_pocket_only", type=int, default=1, choices=[0, 1], help="Apply CB-CoFlow fusion only on pocket/gate/moving residues. 0 applies it to all valid residues.")
    p.add_argument("--cb_coflow_fusion_alpha", type=float, default=1.0, help="Blend factor for replacing the online CoFlow protein decoy with the ColdBridge path state.")
    p.add_argument("--coldbridge_sample_p_min", type=float, default=0.0, help="Lower clamp for ColdBridge progress p used by CB-CoFlow fusion.")
    p.add_argument("--coldbridge_sample_p_max", type=float, default=1.0, help="Upper clamp for ColdBridge progress p used by CB-CoFlow fusion.")
    p.add_argument("--coflow_forward_use_decoy_chi_masks", type=int, default=1, choices=[0, 1], help="OR online-decoy chi masks into the current-pose flex mask for CoFlow aux forward.")
    p.add_argument("--coflow_lig_tr_target_clip", type=float, default=5.0)
    p.add_argument("--coflow_lig_rot_target_clip_deg", type=float, default=120.0)
    p.add_argument("--coflow_lig_torsion_target_clip_deg", type=float, default=180.0)
    p.add_argument("--coflow_res_tr_target_clip", type=float, default=3.0)
    p.add_argument("--coflow_res_rot_target_clip_deg", type=float, default=25.0)
    p.add_argument("--coflow_chi_target_clip_deg", type=float, default=180.0)
    p.add_argument("--coflow_chi_min_abs_deg", type=float, default=0.0)
    p.add_argument("--coflow_chi_diag", type=int, default=1, choices=[0, 1], help="Print high-precision CoFlow chi output/gate/gradient diagnostics.")
    p.add_argument("--coflow_chi_nonzero_eps", type=float, default=1e-8, help="Absolute threshold used by CoFlow chi diagnostic nonzero fractions.")
    p.add_argument("--w_coflow_endpoint", type=float, default=0.35, help="Global weight for the online CoFlow endpoint loss branch.")
    p.add_argument("--w_coflow_lig_tr", type=float, default=0.05)
    p.add_argument("--w_coflow_lig_rot", type=float, default=0.10)
    p.add_argument("--w_coflow_lig_tor", type=float, default=0.20)
    p.add_argument("--w_coflow_lig_tor_amp", type=float, default=0.20, help="Auxiliary amplitude loss weight for ligand torsion velocity.")
    p.add_argument("--w_coflow_lig_tor_sign", type=float, default=0.05, help="Auxiliary sign/margin loss weight for ligand torsion velocity.")
    p.add_argument("--w_coflow_lig_tor_underamp", type=float, default=0.15, help="Penalty weight for ligand torsion predictions that stay below a target-relative amplitude ratio.")
    p.add_argument("--w_coflow_res_tr", type=float, default=0.05)
    p.add_argument("--w_coflow_res_rot", type=float, default=0.05)
    p.add_argument("--w_coflow_chi", type=float, default=0.05)
    p.add_argument("--w_fullres_res_tr", type=float, default=0.01, help="Endpoint/current-state all-residue frame translation auxiliary weight.")
    p.add_argument("--w_fullres_res_rot", type=float, default=0.01, help="Endpoint/current-state all-residue frame rotation auxiliary weight.")
    p.add_argument("--w_fullres_chi", type=float, default=0.01, help="All-residue K=4 chi auxiliary weight.")
    p.add_argument("--chi_valid_fallback_from_target_enable", type=int, default=1, choices=[0, 1], help="If chi-valid sidecar masks are all closed but finite nonzero chi targets exist, use target-derived validity and log a fallback flag.")
    p.add_argument("--enable_fm_protein_fullres_path", type=int, default=1, choices=[0, 1], help="Feed an apo->holo interpolated protein current state into the main FM forward when v05 fullres targets exist.")
    p.add_argument("--fm_protein_fullres_path_noise_std", type=float, default=0.0, help="Optional Gaussian noise on the FM protein current-state path in Angstrom. 0 keeps deterministic interpolation.")
    p.add_argument("--fm_protein_fullres_target_clip", type=float, default=0.0, help="Optional norm clip for FM fullres translation velocity targets. 0 disables clipping.")
    p.add_argument("--fm_protein_fullres_rot_clip_deg", type=float, default=0.0, help="Optional norm clip for FM fullres rotation velocity targets in degrees. 0 disables clipping.")
    p.add_argument("--coflow_lig_tor_conflict_damp_enable", type=int, default=1, choices=[0, 1], help="Adaptively downweight CoFlow ligand torsion when its target conflicts with the main FM torsion target.")
    p.add_argument("--coflow_lig_tor_conflict_damp_min", type=float, default=0.20, help="Minimum scale kept for CoFlow ligand torsion under FM/CoFlow conflict.")
    p.add_argument("--coflow_lig_tor_conflict_damp_strength", type=float, default=1.0, help="Strength of conflict-based CoFlow ligand torsion damping.")
    p.add_argument("--coflow_lig_tor_conflict_min_overlap", type=int, default=3, help="Minimum overlapping torsions before applying conflict-based damping.")
    p.add_argument("--fullres_res_huber_beta", type=float, default=0.5, help="Huber beta for fullres frame losses.")
    p.add_argument("--fullres_chi_huber_beta", type=float, default=0.5, help="Huber beta for allres chi periodic loss.")
    p.add_argument("--fullres_loss_res_topk", type=int, default=128, help="Cost-aware top-k residues for fullres frame loss. 0 means all valid.")
    p.add_argument("--fullres_chi_active_topk", type=int, default=128, help="Cost-aware top-k chi entries for allres chi loss. 0 means all valid.")
    p.add_argument("--learned_gate_in_main_loss", type=int, default=0, choices=[0, 1], help="Use learned fullres gates as loss multipliers. Default 0 to avoid suppressing learning.")
    p.add_argument("--learned_gate_detach_in_warmup", type=int, default=1, choices=[0, 1], help="Detach learned gates when they are used for diagnostics/loss weighting in warmup.")
    p.add_argument("--warn_target_nonzero_but_weight_zero_frac", type=float, default=0.02, help="Warn threshold for nonzero targets hidden by zero effective fullres weights.")
    p.add_argument("--dof_schedule_enable", type=int, default=1, choices=[0, 1], help="Enable smooth global/local/search/refine DOF curriculum. Model outputs stay enabled; only supervision and sampling strengths are scheduled.")
    p.add_argument("--dof_schedule_state_file", type=str, default="training_schedule_state.json", help="Outdir-relative state file anchoring the DOF schedule across auto-resume restarts.")
    p.add_argument("--dof_schedule_power", type=float, default=1.0, help="Power applied after smoothstep for all DOF ramps.")
    p.add_argument("--dof_global_ramp_start_epoch", type=float, default=0.0)
    p.add_argument("--dof_global_ramp_end_epoch", type=float, default=0.75)
    p.add_argument("--dof_global_min_scale", type=float, default=0.10)
    p.add_argument("--dof_local_ramp_start_epoch", type=float, default=0.25)
    p.add_argument("--dof_local_ramp_end_epoch", type=float, default=1.75)
    p.add_argument("--dof_local_min_scale", type=float, default=0.05)
    p.add_argument("--dof_coflow_ramp_start_epoch", type=float, default=0.10)
    p.add_argument("--dof_coflow_ramp_end_epoch", type=float, default=1.25)
    p.add_argument("--dof_coflow_min_scale", type=float, default=0.10)
    p.add_argument("--dof_cb_ramp_start_epoch", type=float, default=0.0)
    p.add_argument("--dof_cb_ramp_end_epoch", type=float, default=1.0)
    p.add_argument("--dof_cb_min_scale", type=float, default=0.0)
    p.add_argument("--dof_refine_ramp_start_epoch", type=float, default=0.0)
    p.add_argument("--dof_refine_ramp_end_epoch", type=float, default=1.25)
    p.add_argument("--dof_refine_min_scale", type=float, default=0.35)
    p.add_argument("--dof_hard_refine_ramp_start_epoch", type=float, default=0.75)
    p.add_argument("--dof_hard_refine_ramp_end_epoch", type=float, default=2.25)
    p.add_argument("--dof_hard_refine_min_scale", type=float, default=0.0)
    p.add_argument("--w_coflow_chi_legacy_direct", type=float, default=0.50, help="Auxiliary CoFlow velocity loss for the revived direct legacy protein-chi path.")
    p.add_argument("--w_coflow_chi_legacy_raw", type=float, default=0.35, help="Auxiliary CoFlow velocity loss for the legacy raw protein-chi decoder.")
    p.add_argument("--w_coflow_chi_legacy_step", type=float, default=0.15, help="Auxiliary CoFlow velocity loss for legacy hierarchical chi decoder intermediate steps.")
    p.add_argument("--w_coflow_chi_gate_open", type=float, default=0.0, help="Deprecated compatibility weight; strict protein chi no longer has a response gate.")
    p.add_argument("--coflow_chi_gate_open_target", type=float, default=0.35, help="Deprecated compatibility target for legacy gated decoders.")
    p.add_argument("--w_coflow_stable_core", type=float, default=0.02)
    p.add_argument("--coflow_lig_torsion_amp_huber_beta", type=float, default=0.5)
    p.add_argument("--coflow_lig_tor_aux_min_abs_deg", type=float, default=5.0, help="Minimum absolute torsion target in degrees for amplitude/sign auxiliary losses.")
    p.add_argument("--coflow_lig_tor_sign_margin_deg", type=float, default=5.0, help="Signed torsion margin in degrees for sign auxiliary loss.")
    p.add_argument("--coflow_lig_tor_min_amp_ratio", type=float, default=0.75, help="Target-relative ligand torsion amplitude floor used by the under-amplitude auxiliary loss.")
    p.add_argument("--flex_pose_nl_start", type=float, default=0.85, help="Local refiner contribution starts ramping on when nl=(1-t) <= this value")
    p.add_argument("--flex_pose_nl_end", type=float, default=0.30, help="Local refiner is fully on when nl=(1-t) <= this value")
    p.add_argument("--flex_gate_pow", type=float, default=1.0, help="Power for low-noise gating of local refinement")
    p.add_argument("--w_chi_step", type=float, default=0.25, help="Auxiliary weight for intermediate iterative chi steps")
    p.add_argument("--chi_step_decay", type=float, default=0.7, help="Geometric decay for earlier chi refinement steps")
    p.add_argument("--w_res_activation", type=float, default=0.05, help="Weight for residue participation-gate supervision")
    p.add_argument("--w_responsibility", type=float, default=0.05, help="Weight for residue responsibility-distribution supervision")
    p.add_argument("--resp_teacher_chi_w", type=float, default=0.40, help="Teacher weight: chi correction demand")
    p.add_argument("--resp_teacher_contact_w", type=float, default=0.20, help="Teacher weight: ligand-contact signal")
    p.add_argument("--resp_teacher_inter_w", type=float, default=0.15, help="Teacher weight: interaction signal")
    p.add_argument("--resp_teacher_phys_w", type=float, default=0.10, help="Teacher weight: physchem signal")
    p.add_argument("--resp_teacher_core_w", type=float, default=0.10, help="Teacher weight: core-residue prior")
    p.add_argument("--resp_teacher_pocket_w", type=float, default=0.05, help="Teacher weight: pocket relevance prior")
    p.add_argument("--resp_teacher_tau_hi", type=float, default=1.50, help="High-noise teacher temperature for responsibility targets")
    p.add_argument("--resp_teacher_tau_lo", type=float, default=0.55, help="Low-noise teacher temperature for responsibility targets")

    # belief supervision (pocket localization)
    p.add_argument("--w_belief_anchor", type=float, default=0.0)
    p.add_argument("--w_belief_res", type=float, default=0.0)
    p.add_argument("--w_belief_center", type=float, default=0.0)
    p.add_argument("--w_belief_rank", type=float, default=0.0)
    p.add_argument("--w_belief_top1_ce", type=float, default=0.0, help="Hard/label-smoothed nearest-anchor CE for top1 pocket sharpening.")
    p.add_argument("--w_belief_bad_anchor", type=float, default=0.0, help="Penalize probability mass assigned to anchors farther than belief_bad_anchor_min_dist.")
    p.add_argument("--w_belief_pairwise_top1_margin", type=float, default=0.0, help="Hardest positive-vs-negative log-prob margin for top1 pocket ranking.")
    p.add_argument("--w_belief_static_consistency", type=float, default=0.0, help="KL(static anchor prior || dynamic p_anchor) on wrong/far or high-noise locator states.")
    p.add_argument("--belief_static_consistency_temp", type=float, default=1.0)
    p.add_argument("--belief_static_consistency_wrong_far_only", type=int, default=1, choices=[0, 1])
    p.add_argument("--belief_static_consistency_noise_min", type=float, default=0.75)
    p.add_argument("--belief_sigma", type=float, default=2.0)
    p.add_argument("--belief_cutoff", type=float, default=5.0)
    p.add_argument("--belief_enable_nl_th", type=float, default=0.0)
    p.add_argument("--belief_center_topm", type=int, default=32)
    p.add_argument("--belief_center_temp", type=float, default=1.0)
    p.add_argument("--belief_rank_margin", type=float, default=1.0)
    p.add_argument("--belief_rank_negative_min_dist", type=float, default=10.0)
    p.add_argument("--belief_top1_ce_label_smoothing", type=float, default=0.05)
    p.add_argument("--belief_bad_anchor_min_dist", type=float, default=10.0)
    p.add_argument("--belief_pairwise_top1_margin", type=float, default=1.0)

    # belief entropy regularizer (optional)
    p.add_argument("--w_belief_entropy", type=float, default=0.0, help="maximize early p_anchor entropy (0=disable)")
    p.add_argument("--belief_entropy_enable_nl_th", type=float, default=0.7, help="enable entropy only when (1-t) >= th")

    # OOM handling (DDP-safe)
    p.add_argument("--skip_oom", type=int, default=1, help="1=retry/skip Python-visible CUDA OOM batches safely, including multi-rank DDP manual-grad-sync mode; 0=raise. Native faults such as SIGSEGV/SIGKILL cannot be skipped in-process.")
    p.add_argument("--oom_max_retries", type=int, default=0, help="retry once with reduced graph before skipping")
    p.add_argument("--oom_shrink_k_factor", type=float, default=0.5)
    p.add_argument("--oom_disable_belief_ligand", type=int, default=1, help="disable ligand-conditioned belief on OOM retry")
    p.add_argument("--oom_shrink_ligand_to_anchor_k", type=int, default=1, help="shrink ligand->anchor feedback k on OOM retry")
    p.add_argument("--oom_shrink_flex_max_atoms", type=int, default=1, help="shrink flex_max_atoms on OOM retry")
    p.add_argument("--oom_shrink_flex_max_chi", type=int, default=1, help="shrink flex_max_chi on OOM retry")
    p.add_argument("--oom_shrink_inter_candidate_topk", type=int, default=1, help="shrink interaction candidate top-k on OOM retry")
    p.add_argument("--oom_shrink_flex_max_candidate_pairs", type=int, default=1, help="shrink flex max candidate pairs on OOM retry")
    p.add_argument("--oom_disable_energy_physchem_on_retry", type=int, default=1, help="disable physchem energy loss on retry")
    p.add_argument("--oom_disable_energy_chi_torque_on_retry", type=int, default=1, help="disable chi-energy torque loss on retry")
    p.add_argument("--oom_shrink_energy_site_chunk", type=int, default=1, help="shrink energy site chunk on OOM retry")

    # ------------------------------------------------------------
    # Energy / clash awareness (training-time)
    # ------------------------------------------------------------
    p.add_argument("--use_energy_clash_loss", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--use_energy_physchem_loss", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--use_energy_chi_torque_loss", type=int, default=1, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--use_energy_chi_local_loss", type=int, default=None, choices=[0, 1], help=argparse.SUPPRESS)
    p.add_argument("--energy_sidecar_name", type=str, default="energy_sidecar.pt", help=argparse.SUPPRESS)
    p.add_argument("--w_energy_clash", type=float, default=0.0, help="Total weight for energy alignment loss")
    p.add_argument("--w_energy_repulsion", type=float, default=1.0, help="Relative repulsion weight inside the energy teacher")
    p.add_argument("--w_energy_electrostatic", type=float, default=0.0, help="Relative electrostatic weight inside the energy teacher")
    p.add_argument("--w_energy_attraction", type=float, default=0.0, help="Relative type-aware attraction weight inside the energy teacher")
    p.add_argument("--w_energy_directional", type=float, default=0.0, help="Relative directional weight inside the energy teacher")
    p.add_argument("--w_energy_chi_torque", type=float, default=0.0, help="Weight for chi-energy torque teacher")
    p.add_argument("--w_energy_chi_local", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--w_energy_clash_trans", type=float, default=1.0, help="Relative weight for translation alignment")
    p.add_argument("--w_energy_clash_rot", type=float, default=1.0, help="Relative weight for rotation alignment")
    p.add_argument("--w_energy_clash_torsion", type=float, default=1.0, help="Relative weight for torsion alignment")
    p.add_argument("--energy_gate_nl_start", type=float, default=0.30, help="Enable energy loss when nl=(1-t) <= start (gating ramp begins)")
    p.add_argument("--energy_gate_nl_end", type=float, default=0.15, help="Fully enable energy loss when nl=(1-t) <= end")
    p.add_argument("--energy_gate_pow", type=float, default=2.0, help="Gating curve power (larger => later/steeper enable)")
    p.add_argument("--energy_gate_torsion_nl_start", type=float, default=0.22, help="Torsion energy gate: ramp begins when nl <= start")
    p.add_argument("--energy_gate_torsion_nl_end", type=float, default=0.10, help="Torsion energy gate: fully on when nl <= end")
    p.add_argument("--energy_phys_nl_start", type=float, default=0.22, help="Weak physchem gate start (low-noise)")
    p.add_argument("--energy_phys_nl_end", type=float, default=0.10, help="Weak physchem fully-on threshold")
    p.add_argument("--energy_gate_e_tau", type=float, default=0.02, help="Magnitude gate threshold on mean normalized clash energy (per-atom)")
    p.add_argument("--energy_gate_e_alpha", type=float, default=25.0, help="Magnitude gate sharpness (sigmoid alpha)")
    p.add_argument("--energy_local_trust_alpha", type=float, default=10.0, help="Local trust gate sharpness from interaction confidence")
    p.add_argument("--energy_local_trust_th", type=float, default=0.35, help="Local trust gate threshold from interaction confidence")
    p.add_argument("--energy_force_clip", type=float, default=20.0, help="Clamp per-atom |fE| for stability (<=0 disables)")
    p.add_argument("--energy_torsion_weight_pow", type=float, default=0.5, help="Weight torsion alignment by (force_norm^pow) aggregated to torsions")
    p.add_argument("--energy_clash_cutoff", type=float, default=6.0, help="Cutoff radius (Å) for ligand-ProteinSite pairs")
    p.add_argument("--energy_clash_beta", type=float, default=10.0, help="Softplus beta for clash energy")
    p.add_argument("--energy_clash_site_chunk", type=int, default=12000, help="Chunk size on protein sites to limit memory")
    p.add_argument("--energy_ligand_atom_chunk", type=int, default=256, help="Chunk size on ligand atoms for energy cdist blocks; <=0 disables atom-side chunking.")
    p.add_argument("--energy_elec_cutoff", type=float, default=6.0)
    p.add_argument("--energy_elec_tau", type=float, default=0.75)
    p.add_argument("--energy_elec_scale", type=float, default=0.10)
    p.add_argument("--energy_attr_cutoff", type=float, default=5.5)
    p.add_argument("--energy_attr_sigma", type=float, default=1.25)
    p.add_argument("--energy_attr_scale", type=float, default=0.08)
    p.add_argument("--energy_dir_scale", type=float, default=0.05)
    p.add_argument("--energy_dir_cos_margin", type=float, default=0.15)
    p.add_argument("--energy_chi_margin", type=float, default=0.0)
    p.add_argument("--energy_chi_local_radius", type=float, default=5.5)
    p.add_argument("--energy_chi_enable_nl_start", type=float, default=0.30)
    p.add_argument("--energy_chi_enable_nl_end", type=float, default=0.15)
    p.add_argument("--energy_chi_atom_radius", type=float, default=1.7)
    p.add_argument("--energy_chi_ligand_chunk", type=int, default=128, help="Ligand-atom chunk size for chi energy torque local pair computation; <=0 disables.")
    p.add_argument("--energy_chi_flex_atom_chunk", type=int, default=128, help="Flex-atom chunk size for chi energy torque local pair computation; <=0 disables.")
    p.add_argument("--energy_chi_abs_w", type=float, default=0.25)
    p.add_argument("--energy_chi_topk_frac", type=float, default=0.5, help="Top fraction of strongest chi torque targets to keep (legacy name retained)")
    p.add_argument("--energy_chi_torque_clip", type=float, default=1.5, help="Clip |chi torque teacher| for stable supervision")
    p.add_argument("--energy_chi_torque_weight_pow", type=float, default=0.5, help="Weight chi torque entries by |tau|^pow")

    return p


def _normalize_and_validate_args(args: argparse.Namespace) -> tuple[argparse.Namespace, dict[str, object]]:
    """Resolve deprecated aliases and normalize CLI values before TrainConfig construction."""
    deprecated_used: dict[str, object] = {}
    argv = sys.argv[1:]
    torque_flag_explicit = any(a == "--use_energy_chi_torque_loss" or a.startswith("--use_energy_chi_torque_loss=") for a in argv)
    torque_weight_explicit = any(a == "--w_energy_chi_torque" or a.startswith("--w_energy_chi_torque=") for a in argv)

    if getattr(args, "use_energy_chi_local_loss", None) is not None:
        deprecated_used["use_energy_chi_local_loss"] = int(args.use_energy_chi_local_loss)
        if not torque_flag_explicit:
            args.use_energy_chi_torque_loss = int(args.use_energy_chi_local_loss)
        elif int(args.use_energy_chi_torque_loss) != int(args.use_energy_chi_local_loss):
            print("[WARN] Both --use_energy_chi_torque_loss and deprecated --use_energy_chi_local_loss were provided; using the canonical torque flag.", flush=True)

    if getattr(args, "w_energy_chi_local", None) is not None:
        deprecated_used["w_energy_chi_local"] = float(args.w_energy_chi_local)
        if not torque_weight_explicit:
            args.w_energy_chi_torque = float(args.w_energy_chi_local)
        elif float(args.w_energy_chi_torque) != float(args.w_energy_chi_local):
            print("[WARN] Both --w_energy_chi_torque and deprecated --w_energy_chi_local were provided; using the canonical torque weight.", flush=True)

    args.cache_roots = tuple(args.cache_roots or ())

    if str(args.train_mode).strip().lower() in ("b_rdkit_bias", "c_rdkit_torsion_fullpose_repair"):
        args.use_rdkit_torsion_sidecar = 1
        if float(args.rdkit_bias_beta_max) == 0.0:
            args.rdkit_bias_beta_max = 0.5 if str(args.train_mode).strip().lower() == "b_rdkit_bias" else 1.0

    for _name in (
        "torsion_target_repair_enable",
        "rdkit_torsion_fullpose_safe_fallback",
        "rdkit_torsion_fullpose_per_torsion_fallback",
        "rdkit_torsion_allow_synthetic_fallback",
        "rdkit_torsion_align_by_canonical_key",
        "rdkit_torsion_align_by_index_fallback",
        "rdkit_torsion_require_schema_match",
        "torsion_loss_use_valid_mask",
        "torsion_target_source_logging",
        "torsion_rdkit_align_diagnostics",
    ):
        if hasattr(args, _name):
            setattr(args, _name, int(bool(getattr(args, _name))))
    args.torsion_delta_override_zero_eps = float(max(0.0, float(getattr(args, "torsion_delta_override_zero_eps", 1e-8))))
    args.torsion_delta_override_min_nonzero_frac = float(max(0.0, float(getattr(args, "torsion_delta_override_min_nonzero_frac", 1e-6))))
    args.torsion_target_guard = str(getattr(args, "torsion_target_guard", "warn") or "warn").strip().lower()
    if args.torsion_target_guard not in {"off", "warn", "strict"}:
        raise ValueError("--torsion_target_guard must be one of: off, warn, strict")
    args.torsion_zero_target_fail_after = int(max(0, int(getattr(args, "torsion_zero_target_fail_after", 50))))
    args.torsion_zero_target_warn_ratio = float(max(0.0, min(1.0, float(getattr(args, "torsion_zero_target_warn_ratio", 0.80)))))

    # Hard c-mode defaults and guards.  This keeps launch commands short while
    # preventing the common failure mode where hard-refine flags are parsed but
    # ineffective because the run is not in c-mode or RDKit sidecar mode.
    args.rdkit_hard_frac = float(max(0.0, min(1.0, float(getattr(args, "rdkit_hard_frac", 0.30)))))
    args.rdkit_hard_topk = int(max(1, int(getattr(args, "rdkit_hard_topk", 5))))
    args.rdkit_hard_min_delta_deg = float(max(0.0, float(getattr(args, "rdkit_hard_min_delta_deg", 20.0))))
    if int(getattr(args, "hard_refine_enable", 0)) == 1:
        args.hard_refine_prob = float(max(0.0, min(1.0, float(getattr(args, "hard_refine_prob", 0.0)))))
        if args.hard_refine_prob <= 0.0:
            raise ValueError("--hard_refine_enable=1 requires --hard_refine_prob > 0")
        if str(args.train_mode).strip().lower() not in ("c_rdkit_torsion_fullpose_repair", "c_rdkit_torsion_repair", "c"):
            raise ValueError("--hard_refine_enable=1 is intended for --train_mode c_rdkit_torsion_fullpose_repair")
        lo = float(args.hard_refine_t_lo); hi = float(args.hard_refine_t_hi)
        if hi < lo:
            lo, hi = hi, lo
        args.hard_refine_t_lo, args.hard_refine_t_hi = max(0.0, lo), min(1.0, hi)
        args.hard_refine_trans_min = float(max(0.0, float(args.hard_refine_trans_min)))
        args.hard_refine_trans_max = float(max(args.hard_refine_trans_min + 1e-6, float(args.hard_refine_trans_max)))
        args.hard_refine_flip_prob = float(max(0.0, min(1.0, float(args.hard_refine_flip_prob))))

    if int(getattr(args, "generated_pose_repair_enable", 0)) == 1:
        if not str(getattr(args, "generated_pose_repair_index", "")).strip():
            raise ValueError("--generated_pose_repair_enable=1 requires --generated_pose_repair_index")
        args.generated_pose_repair_prob = float(max(0.0, min(1.0, float(args.generated_pose_repair_prob))))
        args.generated_pose_repair_weight = float(max(0.0, float(args.generated_pose_repair_weight)))
        t_lo = float(args.generated_pose_repair_t_lo)
        t_hi = float(args.generated_pose_repair_t_hi)
        if t_hi < t_lo:
            t_lo, t_hi = t_hi, t_lo
        args.generated_pose_repair_t_lo = t_lo
        args.generated_pose_repair_t_hi = t_hi
        args.generated_pose_repair_max_per_complex = int(max(1, int(args.generated_pose_repair_max_per_complex)))
        args.generated_pose_repair_context_mode = str(getattr(args, "generated_pose_repair_context_mode", "lite") or "lite").strip().lower()
        if args.generated_pose_repair_context_mode not in {"pose", "inherit", "lite", "full"}:
            raise ValueError("--generated_pose_repair_context_mode must be one of: pose, inherit, lite, full")
        for _name in (
            "generated_pose_repair_context_res_top_k",
            "generated_pose_repair_flex_max_atoms",
            "generated_pose_repair_flex_max_chi",
            "generated_pose_repair_flex_max_flex_atoms",
            "generated_pose_repair_flex_max_safe_res",
            "generated_pose_repair_flex_max_safe_flex_atoms",
            "generated_pose_repair_flex_max_safe_total_local_atoms",
            "generated_pose_repair_inter_candidate_topk_per_lig",
            "generated_pose_repair_max_candidate_pairs",
            "generated_pose_repair_current_pose_flex_top_k",
            "generated_pose_repair_current_pose_flex_min_active",
        ):
            setattr(args, _name, int(max(0, int(getattr(args, _name)))))
        args.generated_pose_repair_context_res_radius = float(args.generated_pose_repair_context_res_radius)
        args.generated_pose_repair_inter_candidate_dist_cutoff = float(args.generated_pose_repair_inter_candidate_dist_cutoff)
        args.generated_pose_repair_energy_site_chunk = int(getattr(args, "generated_pose_repair_energy_site_chunk", 512))
        args.generated_pose_repair_aux_loss_scale = float(max(0.0, float(getattr(args, "generated_pose_repair_aux_loss_scale", 0.25))))
        args.generated_pose_repair_rot_target_clip_deg = float(args.generated_pose_repair_rot_target_clip_deg)
        args.generated_pose_repair_torsion_target_clip_deg = float(args.generated_pose_repair_torsion_target_clip_deg)
        args.generated_pose_repair_target_mode = str(getattr(args, "generated_pose_repair_target_mode", "auto_proj_if_risky") or "auto_proj_if_risky").strip().lower()
        if args.generated_pose_repair_target_mode not in {"selected_gt", "proj_if_valid", "auto_proj_if_risky"}:
            raise ValueError("--generated_pose_repair_target_mode must be one of: selected_gt, proj_if_valid, auto_proj_if_risky")
        args.generated_pose_repair_proj_internal_conf_rmsd = float(args.generated_pose_repair_proj_internal_conf_rmsd)
        args.generated_pose_repair_proj_bond_len_mae = float(args.generated_pose_repair_proj_bond_len_mae)
        args.generated_pose_repair_proj_severe_clash_pairs = float(args.generated_pose_repair_proj_severe_clash_pairs)
        args.generated_pose_repair_skip_if_unreachable = int(bool(args.generated_pose_repair_skip_if_unreachable))

    if int(getattr(args, "use_coflow_online_decoy", 0)) == 1:
        args.coflow_online_decoy_prob = float(max(0.0, min(1.0, float(getattr(args, "coflow_online_decoy_prob", 0.0)))))
        args.w_coflow_endpoint = float(max(0.0, float(getattr(args, "w_coflow_endpoint", 0.0))))
        args.coflow_target_mode = str(getattr(args, "coflow_target_mode", "velocity") or "velocity").strip().lower()
        if args.coflow_target_mode not in {"velocity", "endpoint"}:
            raise ValueError("--coflow_target_mode must be one of: velocity, endpoint")
        args.coflow_lig_tor_target_mode = str(getattr(args, "coflow_lig_tor_target_mode", "current_geom") or "current_geom").strip().lower()
        if args.coflow_lig_tor_target_mode in {"geom", "current", "state", "state_consistent"}:
            args.coflow_lig_tor_target_mode = "current_geom"
        if args.coflow_lig_tor_target_mode not in {"current_geom", "sidecar"}:
            raise ValueError("--coflow_lig_tor_target_mode must be one of: current_geom, sidecar")
        args.coflow_forward_use_decoy_chi_masks = int(bool(getattr(args, "coflow_forward_use_decoy_chi_masks", 1)))
        args.coflow_chi_diag = int(bool(getattr(args, "coflow_chi_diag", 0)))
        args.coflow_chi_nonzero_eps = float(max(1e-12, float(getattr(args, "coflow_chi_nonzero_eps", 1e-8))))
        args.enable_coflow_chi_residual = int(bool(getattr(args, "enable_coflow_chi_residual", 0)))
        args.coflow_chi_residual_zero_init = int(bool(getattr(args, "coflow_chi_residual_zero_init", 1)))
        args.coflow_chi_residual_mix = float(max(0.0, float(getattr(args, "coflow_chi_residual_mix", 0.0))))
        args.coflow_chi_residual_hidden = int(max(32, int(getattr(args, "coflow_chi_residual_hidden", 256))))
        args.coflow_chi_residual_max_step_deg = float(max(1e-3, float(getattr(args, "coflow_chi_residual_max_step_deg", 180.0))))
        args.legacy_chi_decoder_gate_floor = float(max(0.0, min(0.95, float(getattr(args, "legacy_chi_decoder_gate_floor", 0.20)))))
        args.legacy_chi_decoder_direct_mix = float(max(0.0, float(getattr(args, "legacy_chi_decoder_direct_mix", 1.0))))
        args.legacy_chi_decoder_max_step_deg = float(max(1e-3, float(getattr(args, "legacy_chi_decoder_max_step_deg", 180.0))))
        args.legacy_chi_decoder_direct_zero_init = int(bool(getattr(args, "legacy_chi_decoder_direct_zero_init", 1)))
        lo = float(getattr(args, "coflow_decoy_t_lo", 0.45))
        hi = float(getattr(args, "coflow_decoy_t_hi", 0.90))
        if hi < lo:
            lo, hi = hi, lo
        args.coflow_decoy_t_lo = max(1e-3, min(0.999, lo))
        args.coflow_decoy_t_hi = max(args.coflow_decoy_t_lo, min(0.999, hi))
        for _name in (
            "coflow_decoy_trans_std",
            "coflow_decoy_atom_noise_std",
            "coflow_decoy_res_noise_std",
            "coflow_lig_tr_target_clip",
            "coflow_lig_rot_target_clip_deg",
            "coflow_lig_torsion_target_clip_deg",
            "coflow_lig_torsion_amp_huber_beta",
            "coflow_lig_tor_aux_min_abs_deg",
            "coflow_lig_tor_sign_margin_deg",
            "coflow_lig_tor_min_amp_ratio",
            "torsion_amp_huber_beta",
            "torsion_aux_min_abs_deg",
            "torsion_sign_margin_deg",
            "w_torsion_amp",
            "w_torsion_sign",
            "coflow_res_tr_target_clip",
            "coflow_res_rot_target_clip_deg",
            "coflow_chi_target_clip_deg",
            "coflow_chi_min_abs_deg",
            "w_coflow_lig_tr",
            "w_coflow_lig_rot",
            "w_coflow_lig_tor",
            "w_coflow_lig_tor_amp",
            "w_coflow_lig_tor_sign",
            "w_coflow_lig_tor_underamp",
            "w_coflow_res_tr",
            "w_coflow_res_rot",
            "w_coflow_chi",
            "w_coflow_chi_legacy_direct",
            "w_coflow_chi_legacy_raw",
            "w_coflow_chi_legacy_step",
            "w_coflow_chi_gate_open",
            "w_coflow_stable_core",
        ):
            setattr(args, _name, float(max(0.0, float(getattr(args, _name)))))
        args.coflow_chi_gate_open_target = float(max(0.0, min(1.0, float(getattr(args, "coflow_chi_gate_open_target", 0.35)))))

    for _name in (
        "enable_fullres_outputs",
        "enable_allres_chi_head",
        "allres_chi_zero_init",
        "chi_valid_fallback_from_target_enable",
        "enable_fm_protein_fullres_path",
        "coflow_lig_tor_conflict_damp_enable",
        "learned_gate_in_main_loss",
        "learned_gate_detach_in_warmup",
        "dof_schedule_enable",
        "enable_affinity_labels",
        "static_trunk_enabled",
        "static_trunk_trainable",
        "static_require_min_energy_seed",
        "static_trunk_use_esm",
        "static_trunk_use_cache",
        "static_trunk_recycle_detach",
        "static_trunk_recycle_full_grad",
        "static_trunk_global_recycle_detach",
        "static_trunk_global_recycle_full_grad",
        "static_trunk_global_recycle_diagnostics",
        "static_trunk_checkpoint_cross_blocks",
        "static_trunk_checkpoint_protein_tail",
        "static_arch_migration",
        "static_arch_migration_reset_epoch_counter",
        "static_arch_migration_reset_all_counters",
        "belief_static_consistency_wrong_far_only",
        "pocket_refine_joint",
        "pocket_refine_coverage_metrics",
        "pocket_refine_full_dof_weight_enable",
        "resume_force_static_trunk_cold_start",
        "resume_retired_feature_migration",
        "resume_retired_static_exact",
    ):
        if hasattr(args, _name):
            setattr(args, _name, int(bool(getattr(args, _name, 0))))
    for _name in (
        "w_fullres_res_tr",
        "w_fullres_res_rot",
        "w_fullres_chi",
        "fm_protein_fullres_path_noise_std",
        "fm_protein_fullres_target_clip",
        "fm_protein_fullres_rot_clip_deg",
        "coflow_lig_tor_conflict_damp_min",
        "coflow_lig_tor_conflict_damp_strength",
        "fullres_res_huber_beta",
        "fullres_chi_huber_beta",
        "learned_gate_min_scale",
        "dof_schedule_power",
        "dof_global_ramp_start_epoch",
        "dof_global_ramp_end_epoch",
        "dof_global_min_scale",
        "dof_local_ramp_start_epoch",
        "dof_local_ramp_end_epoch",
        "dof_local_min_scale",
        "dof_coflow_ramp_start_epoch",
        "dof_coflow_ramp_end_epoch",
        "dof_coflow_min_scale",
        "dof_cb_ramp_start_epoch",
        "dof_cb_ramp_end_epoch",
        "dof_cb_min_scale",
        "dof_refine_ramp_start_epoch",
        "dof_refine_ramp_end_epoch",
        "dof_refine_min_scale",
        "dof_hard_refine_ramp_start_epoch",
        "dof_hard_refine_ramp_end_epoch",
        "dof_hard_refine_min_scale",
        "warn_target_nonzero_but_weight_zero_frac",
        "w_static_distance",
        "w_static_pocket_retrieval",
        "w_static_pocket_local_rank",
        "w_static_pocket_calibration",
        "static_pocket_positive_cutoff",
        "static_pocket_core_cutoff",
        "static_pocket_far_cutoff",
        "static_pocket_retrieval_margin",
        "static_pocket_local_margin",
        "pocket_locator_true_pocket_prob",
        "pocket_locator_pred_pocket_prob",
        "pocket_locator_wrong_pocket_prob",
        "pocket_locator_far_global_prob",
        "pocket_locator_pred_top1_prob",
        "pocket_locator_pred_top23_prob",
        "pocket_locator_pred_hardneg_prob",
        "pocket_locator_t_lo",
        "pocket_locator_t_hi",
        "pocket_locator_center_jitter",
        "pocket_locator_rot_sigma",
        "pocket_locator_positive_cutoff",
        "pocket_locator_wrong_min_dist",
        "pocket_locator_far_min_dist",
        "pocket_locator_recenter_multistep_prob",
        "pocket_locator_recenter_alpha",
        "pocket_locator_step2_t_delta",
        "pocket_locator_step2_loss_weight",
        "w_belief_static_consistency",
        "w_belief_center",
        "w_belief_rank",
        "w_belief_top1_ce",
        "w_belief_bad_anchor",
        "w_belief_pairwise_top1_margin",
        "belief_center_temp",
        "belief_rank_margin",
        "belief_rank_negative_min_dist",
        "belief_top1_ce_label_smoothing",
        "belief_bad_anchor_min_dist",
        "belief_pairwise_top1_margin",
        "belief_static_consistency_temp",
        "belief_static_consistency_noise_min",
        "pocket_refine_weight_oracle",
        "pocket_refine_weight_good",
        "pocket_refine_weight_hard",
        "pocket_refine_weight_bad",
        "pocket_refine_good_dcc",
        "pocket_refine_hard_dcc",
        "pocket_refine_min_loss_coverage",
        "pocket_refine_low_coverage_scale",
        "pocket_refine_residue_contact_cutoff",
        "pocket_refine_atom_contact_cutoff",
        "static_global_route_sigma",
        "static_global_route_residue_quota",
        "static_residue_proximity_cutoff",
        "static_residue_proximity_softness",
        "static_ligand_torsion_path_decay",
        "static_distance_pairformer_refine_weight",
        "static_distance_sparse_refine_weight",
        "static_trunk_adapter_alpha",
        "static_trunk_route_bias_scale",
        "static_trunk_route_bias_high_noise",
        "static_trunk_route_bias_low_noise",
        "field_static_route_high_noise_boost",
        "field_static_route_min_msg_scale",
    ):
        if hasattr(args, _name):
            setattr(args, _name, float(getattr(args, _name)))
    for _name in ("allres_chi_hidden", "allres_chi_k", "fullres_loss_res_topk", "fullres_chi_active_topk", "coflow_lig_tor_conflict_min_overlap", "static_pocket_pool_topm", "static_pocket_hard_positive_k", "static_pocket_hard_negative_k", "static_pocket_loss_warmup_updates", "belief_center_topm"):
        if hasattr(args, _name):
            setattr(args, _name, int(max(0, int(getattr(args, _name)))))
    args.allres_chi_k = int(max(1, min(4, int(getattr(args, "allres_chi_k", 4)))))
    args.learned_gate_min_scale = float(max(0.0, min(1.0, float(getattr(args, "learned_gate_min_scale", 1.0)))))
    args.protein_underamp_penalty_scale = float(max(0.0, float(getattr(args, "protein_underamp_penalty_scale", 0.25))))
    args.protein_underamp_min_ratio = float(max(0.0, min(2.0, float(getattr(args, "protein_underamp_min_ratio", 0.70)))))
    args.protein_underamp_target_eps = float(max(0.0, float(getattr(args, "protein_underamp_target_eps", 1e-3))))
    args.protein_underamp_huber_beta = float(max(1e-6, float(getattr(args, "protein_underamp_huber_beta", 0.10))))
    args.coflow_lig_tor_conflict_damp_min = float(max(0.0, min(1.0, float(getattr(args, "coflow_lig_tor_conflict_damp_min", 0.20)))))
    args.coflow_lig_tor_conflict_damp_strength = float(max(0.0, float(getattr(args, "coflow_lig_tor_conflict_damp_strength", 1.0))))
    args.dof_schedule_power = float(max(1e-6, float(getattr(args, "dof_schedule_power", 1.0))))
    for _base in ("global", "local", "coflow", "cb", "refine", "hard_refine"):
        _s = f"dof_{_base}_ramp_start_epoch"
        _e = f"dof_{_base}_ramp_end_epoch"
        if hasattr(args, _s) and hasattr(args, _e):
            start = float(getattr(args, _s))
            end = float(getattr(args, _e))
            if end < start:
                start, end = end, start
            setattr(args, _s, start)
            setattr(args, _e, end)
        _m = f"dof_{_base}_min_scale"
        if hasattr(args, _m):
            setattr(args, _m, float(max(0.0, min(1.0, float(getattr(args, _m))))))

    for _name in (
        "enable_coflow_pt_v05_fields",
        "allow_v04_pt_fallback",
        "enable_coflow_state_conditioner",
        "coflow_state_conditioner_zero_init",
        "enable_unified_recognition_velocity_head",
        "unified_velocity_zero_init",
        "enable_mechanism_region_anchor_head",
        "mechanism_anchor_zero_init",
    ):
        setattr(args, _name, int(bool(getattr(args, _name, 0))))
    args.coflow_state_conditioner_hidden = int(max(64, int(getattr(args, "coflow_state_conditioner_hidden", 1024))))
    args.coflow_state_conditioner_layers = int(max(1, int(getattr(args, "coflow_state_conditioner_layers", 2))))
    args.unified_velocity_hidden = int(max(64, int(getattr(args, "unified_velocity_hidden", 2048))))
    args.unified_velocity_mix = float(max(0.0, float(getattr(args, "unified_velocity_mix", 1.0))))
    args.unified_torsion_mix = float(max(0.0, float(getattr(args, "unified_torsion_mix", 1.0))))
    args.unified_velocity_max_torsion_step_deg = float(max(1e-3, float(getattr(args, "unified_velocity_max_torsion_step_deg", 180.0))))
    args.mechanism_anchor_hidden = int(max(64, int(getattr(args, "mechanism_anchor_hidden", 1024))))
    args.mechanism_anchor_loss_weight = float(max(0.0, float(getattr(args, "mechanism_anchor_loss_weight", 0.0))))
    args.coflow_region_fallback_mode = str(getattr(args, "coflow_region_fallback_mode", "geometry") or "geometry").strip().lower()
    if args.coflow_region_fallback_mode not in {"geometry", "none"}:
        raise ValueError("--coflow_region_fallback_mode must be one of: geometry, none")
    args.decoder_impl = str(getattr(args, "decoder_impl", "strict_se3") or "strict_se3").strip().lower()
    if args.decoder_impl != "strict_se3":
        raise ValueError("--decoder_impl must be strict_se3 in this upgraded branch")
    args.strict_se3_hidden_dim = int(max(64, int(getattr(args, "strict_se3_hidden_dim", 1632))))
    args.strict_se3_depth = int(max(2, int(getattr(args, "strict_se3_depth", 3))))
    args.strict_se3_rbf_n = int(max(4, int(getattr(args, "strict_se3_rbf_n", 16))))
    args.strict_se3_zero_last = int(bool(getattr(args, "strict_se3_zero_last", 0)))
    args.strict_se3_lp_atom_topk = int(max(0, int(getattr(args, "strict_se3_lp_atom_topk", 12))))
    args.strict_se3_lp_atom_cutoff = float(max(0.0, float(getattr(args, "strict_se3_lp_atom_cutoff", 6.5))))
    args.strict_se3_lp_atom_max_edges = int(max(0, int(getattr(args, "strict_se3_lp_atom_max_edges", 8192))))
    args.strict_se3_use_e3nn_tp = int(bool(getattr(args, "strict_se3_use_e3nn_tp", 1)))
    args.strict_se3_e3nn_tp_scalar_channels = int(max(8, int(getattr(args, "strict_se3_e3nn_tp_scalar_channels", 64))))
    args.strict_se3_e3nn_tp_vector_channels = int(max(1, int(getattr(args, "strict_se3_e3nn_tp_vector_channels", 16))))
    args.strict_se3_e3nn_tp_lmax = int(max(1, min(2, int(getattr(args, "strict_se3_e3nn_tp_lmax", 2)))))
    args.strict_se3_e3nn_tp_radial_hidden = int(max(64, int(getattr(args, "strict_se3_e3nn_tp_radial_hidden", 192))))
    args.strict_se3_use_backbone_vectors = int(bool(getattr(args, "strict_se3_use_backbone_vectors", 1)))
    args.strict_se3_backbone_vector_scale = float(max(0.0, min(2.0, float(getattr(args, "strict_se3_backbone_vector_scale", 0.35)))))
    args.strict_se3_use_global_to_local_residual = int(bool(getattr(args, "strict_se3_use_global_to_local_residual", 1)))
    args.strict_se3_global_to_local_residual_scale = float(max(0.0, min(2.0, float(getattr(args, "strict_se3_global_to_local_residual_scale", 0.25)))))
    args.static_pocket_pooling = str(
        getattr(args, "static_pocket_pooling", "topk_mean") or "topk_mean"
    ).strip().lower()
    if args.static_pocket_pooling not in {
        "max", "topk_mean", "normalized_logsumexp", "normalized_noisy_or"
    }:
        raise ValueError(
            "--static_pocket_pooling must be one of: max, topk_mean, "
            "normalized_logsumexp, normalized_noisy_or"
        )
    args.static_pocket_pool_topm = int(max(1, int(args.static_pocket_pool_topm)))
    args.static_pocket_hard_positive_k = int(max(1, int(args.static_pocket_hard_positive_k)))
    args.static_pocket_hard_negative_k = int(max(1, int(args.static_pocket_hard_negative_k)))
    args.static_pocket_loss_warmup_updates = int(max(0, int(args.static_pocket_loss_warmup_updates)))
    if not (
        0.0 < args.static_pocket_core_cutoff
        <= args.static_pocket_positive_cutoff
        < args.static_pocket_far_cutoff
    ):
        raise ValueError(
            "Static pocket cutoffs must satisfy 0 < core <= positive < far."
        )
    args.belief_center_topm = int(max(1, int(getattr(args, "belief_center_topm", 32))))
    args.belief_center_temp = float(max(1e-4, float(getattr(args, "belief_center_temp", 1.0))))
    args.belief_rank_margin = float(max(0.0, float(getattr(args, "belief_rank_margin", 1.0))))
    args.belief_rank_negative_min_dist = float(max(0.0, float(getattr(args, "belief_rank_negative_min_dist", 10.0))))
    args.belief_top1_ce_label_smoothing = float(max(0.0, min(0.5, float(getattr(args, "belief_top1_ce_label_smoothing", 0.05)))))
    args.belief_bad_anchor_min_dist = float(max(0.0, float(getattr(args, "belief_bad_anchor_min_dist", 10.0))))
    args.belief_pairwise_top1_margin = float(max(0.0, float(getattr(args, "belief_pairwise_top1_margin", 1.0))))
    args.static_trunk_hidden = int(max(64, int(getattr(args, "static_trunk_hidden", 256))))
    args.static_trunk_only = int(bool(getattr(args, "static_trunk_only", 0)))
    args.static_trunk_only_fast_path = int(bool(getattr(args, "static_trunk_only_fast_path", 1)))
    args.static_ligand_seed_source = str(getattr(args, "static_ligand_seed_source", "graph") or "graph").strip().lower()
    args.static_ligand_seed_sidecar_name = str(getattr(args, "static_ligand_seed_sidecar_name", "ligand_rdkit_min_energy_sidecar.pt") or "ligand_rdkit_min_energy_sidecar.pt").strip()
    args.static_require_min_energy_seed = int(bool(getattr(args, "static_require_min_energy_seed", 1)))
    args.static_min_energy_seed_full_preflight = int(bool(getattr(args, "static_min_energy_seed_full_preflight", 0)))
    args.static_ddp_sampler_mode = str(getattr(args, "static_ddp_sampler_mode", "cost_balanced") or "cost_balanced").strip().lower()
    args.static_ddp_fail_fast = int(bool(getattr(args, "static_ddp_fail_fast", 1)))
    args.static_ddp_stage_trace = int(bool(getattr(args, "static_ddp_stage_trace", 1)))
    args.pocket_locator_joint = int(bool(getattr(args, "pocket_locator_joint", 0)))
    args.pocket_locator_only_forward = int(bool(getattr(args, "pocket_locator_only_forward", 1)))
    args.pocket_locator_freeze_decoder = int(bool(getattr(args, "pocket_locator_freeze_decoder", 1)))
    args.pocket_locator_train_static_trunk = int(bool(getattr(args, "pocket_locator_train_static_trunk", 1)))
    args.pocket_locator_train_static_fusion = int(bool(getattr(args, "pocket_locator_train_static_fusion", 1)))
    args.pocket_locator_train_backbone = int(bool(getattr(args, "pocket_locator_train_backbone", 1)))
    args.pocket_locator_pred_topk = int(max(1, int(getattr(args, "pocket_locator_pred_topk", 8))))
    args.pocket_locator_pred_top1_prob = float(max(0.0, min(1.0, float(getattr(args, "pocket_locator_pred_top1_prob", 0.0)))))
    args.pocket_locator_pred_top23_prob = float(max(0.0, min(1.0, float(getattr(args, "pocket_locator_pred_top23_prob", 0.0)))))
    args.pocket_locator_pred_hardneg_prob = float(max(0.0, min(1.0, float(getattr(args, "pocket_locator_pred_hardneg_prob", 0.0)))))
    args.pocket_locator_recenter_multistep_prob = float(max(0.0, min(1.0, float(getattr(args, "pocket_locator_recenter_multistep_prob", 0.0)))))
    args.pocket_locator_recenter_alpha = float(max(0.0, min(1.0, float(getattr(args, "pocket_locator_recenter_alpha", 0.75)))))
    args.pocket_refine_joint = int(bool(getattr(args, "pocket_refine_joint", 0)))
    args.pocket_refine_mode = str(getattr(args, "pocket_refine_mode", "oracle") or "oracle").strip().lower()
    args.pocket_refine_coverage_metrics = int(bool(getattr(args, "pocket_refine_coverage_metrics", 1)))
    args.pocket_refine_full_dof_weight_enable = int(bool(getattr(args, "pocket_refine_full_dof_weight_enable", 1)))
    args.pocket_refine_weight_oracle = float(max(0.0, float(getattr(args, "pocket_refine_weight_oracle", 1.0))))
    args.pocket_refine_weight_good = float(max(0.0, float(getattr(args, "pocket_refine_weight_good", 1.0))))
    args.pocket_refine_weight_hard = float(max(0.0, float(getattr(args, "pocket_refine_weight_hard", 0.5))))
    args.pocket_refine_weight_bad = float(max(0.0, float(getattr(args, "pocket_refine_weight_bad", 0.0))))
    args.pocket_refine_good_dcc = float(max(0.0, float(getattr(args, "pocket_refine_good_dcc", 6.0))))
    args.pocket_refine_hard_dcc = float(max(args.pocket_refine_good_dcc, float(getattr(args, "pocket_refine_hard_dcc", 10.0))))
    args.pocket_refine_min_loss_coverage = float(max(0.0, min(1.0, float(getattr(args, "pocket_refine_min_loss_coverage", 0.0)))))
    args.pocket_refine_low_coverage_scale = float(max(0.0, min(1.0, float(getattr(args, "pocket_refine_low_coverage_scale", 0.0)))))
    args.pocket_refine_residue_contact_cutoff = float(max(1.0, float(getattr(args, "pocket_refine_residue_contact_cutoff", 8.0))))
    args.pocket_refine_atom_contact_cutoff = float(max(1.0, float(getattr(args, "pocket_refine_atom_contact_cutoff", 4.5))))
    args.static_trunk_pair_hidden = int(max(32, int(getattr(args, "static_trunk_pair_hidden", 160))))
    args.static_trunk_context_hidden = int(max(32, int(getattr(args, "static_trunk_context_hidden", 224))))
    args.static_trunk_protein_layers = int(max(1, int(getattr(args, "static_trunk_protein_layers", 8))))
    args.static_trunk_ligand_layers = int(max(1, int(getattr(args, "static_trunk_ligand_layers", 6))))
    args.static_trunk_cross_layers = int(max(1, int(getattr(args, "static_trunk_cross_layers", 8))))
    args.static_trunk_recycle_steps = int(max(1, int(getattr(args, "static_trunk_recycle_steps", 3))))
    args.static_trunk_max_refined_edges = int(max(32, int(getattr(args, "static_trunk_max_refined_edges", 768))))
    args.static_global_distogram_rank = int(max(4, int(getattr(args, "static_global_distogram_rank", 24))))
    args.static_global_distogram_chunk_size = int(max(1, int(getattr(args, "static_global_distogram_chunk_size", 128))))
    args.static_global_route_topm = int(max(1, int(getattr(args, "static_global_route_topm", 4))))
    args.static_global_route_sigma = float(max(1e-3, float(getattr(args, "static_global_route_sigma", 8.0))))
    args.static_global_route_residue_quota = float(max(0.0, min(0.75, float(getattr(args, "static_global_route_residue_quota", 0.30)))))
    args.static_residue_proximity_cutoff = float(max(1e-3, float(getattr(args, "static_residue_proximity_cutoff", 8.0))))
    args.static_residue_proximity_softness = float(max(1e-3, float(getattr(args, "static_residue_proximity_softness", 1.0))))
    args.static_ligand_spatial_k = int(max(0, int(getattr(args, "static_ligand_spatial_k", 12))))
    args.static_ligand_spatial_radius = float(max(1.0, float(getattr(args, "static_ligand_spatial_radius", 8.0))))
    args.static_ligand_geometry_dropout = float(max(0.0, min(0.95, float(getattr(args, "static_ligand_geometry_dropout", 0.20)))))
    args.static_ligand_torsion_path_decay = float(max(0.0, float(getattr(args, "static_ligand_torsion_path_decay", 0.70))))
    args.static_global_pair_mixer_layers = int(max(1, int(getattr(args, "static_global_pair_mixer_layers", 4))))
    args.static_global_pair_mixer_hidden = int(max(8, int(getattr(args, "static_global_pair_mixer_hidden", 128))))
    args.static_global_pair_mixer_transition_mult = int(max(2, int(getattr(args, "static_global_pair_mixer_transition_mult", 4))))
    args.static_global_pair_mixer_dropout = float(max(0.0, min(0.95, float(getattr(args, "static_global_pair_mixer_dropout", 0.0)))))
    args.static_global_pair_mixer_residual_scale = float(max(0.0, float(getattr(args, "static_global_pair_mixer_residual_scale", 0.01))))
    args.static_global_pair_mixer_checkpointing = int(bool(getattr(args, "static_global_pair_mixer_checkpointing", 1)))
    args.static_global_pair_mixer_token_chunk_size = int(max(1, int(getattr(args, "static_global_pair_mixer_token_chunk_size", 16))))
    args.static_global_pair_mixer_edge_chunk_size = int(max(1, int(getattr(args, "static_global_pair_mixer_edge_chunk_size", 2048))))
    args.static_global_pair_mixer_residue_k = int(max(1, int(getattr(args, "static_global_pair_mixer_residue_k", 24))))
    args.static_pairformer_layers = int(max(1, int(getattr(args, "static_pairformer_layers", 6))))
    args.static_pairformer_heads = int(max(1, int(getattr(args, "static_pairformer_heads", 4))))
    args.static_pairformer_triangle_hidden = int(max(4, int(getattr(args, "static_pairformer_triangle_hidden", 32))))
    args.static_pairformer_attention_chunk_size = int(max(1, int(getattr(args, "static_pairformer_attention_chunk_size", 16))))
    args.static_pairformer_broad_min_res = int(max(1, int(getattr(args, "static_pairformer_broad_min_res", 96))))
    args.static_pairformer_broad_max_res = int(max(args.static_pairformer_broad_min_res, int(getattr(args, "static_pairformer_broad_max_res", 192))))
    args.static_pairformer_broad_res_fraction = float(max(0.01, min(1.0, float(getattr(args, "static_pairformer_broad_res_fraction", 0.30)))))
    args.static_pairformer_activation_checkpointing = int(bool(getattr(args, "static_pairformer_activation_checkpointing", 1)))
    args.static_v4_new_module_warmup_updates = int(max(0, int(getattr(args, "static_v4_new_module_warmup_updates", 200))))
    args.static_distance_pairformer_refine_weight = float(max(0.0, float(getattr(args, "static_distance_pairformer_refine_weight", 0.25))))
    args.static_distance_pairformer_refine_warmup_updates = int(max(0, int(getattr(args, "static_distance_pairformer_refine_warmup_updates", 0))))
    args.static_distance_pairformer_refine_ramp_updates = int(max(0, int(getattr(args, "static_distance_pairformer_refine_ramp_updates", 0))))
    args.static_distance_sparse_refine_weight = float(max(0.0, float(getattr(args, "static_distance_sparse_refine_weight", 0.25))))
    args.static_distance_sparse_refine_warmup_updates = int(max(0, int(getattr(args, "static_distance_sparse_refine_warmup_updates", 0))))
    args.static_distance_sparse_refine_ramp_updates = int(max(0, int(getattr(args, "static_distance_sparse_refine_ramp_updates", 0))))
    args.static_require_complete_ligand_endpoint = int(bool(getattr(args, "static_require_complete_ligand_endpoint", 1)))
    args.static_min_holo_res_valid_frac = float(max(0.0, min(1.0, float(getattr(args, "static_min_holo_res_valid_frac", 0.50)))))
    args.static_min_holo_res_valid_n = int(max(0, int(getattr(args, "static_min_holo_res_valid_n", 16))))
    args.static_min_valid_pair_n = int(max(0, int(getattr(args, "static_min_valid_pair_n", 128))))
    args.static_coverage_full_frac = float(max(args.static_min_holo_res_valid_frac + 1e-6, min(1.0, float(getattr(args, "static_coverage_full_frac", 0.90)))))
    args.static_coverage_weight_floor = float(max(0.0, min(1.0, float(getattr(args, "static_coverage_weight_floor", 0.25)))))
    args.static_arch_migration_min_reuse_ratio = float(max(0.0, min(1.0, float(getattr(args, "static_arch_migration_min_reuse_ratio", 0.95)))))
    args.static_arch_migration_min_module_reuse_ratio = float(max(0.0, min(1.0, float(getattr(args, "static_arch_migration_min_module_reuse_ratio", 1.0)))))
    args.static_trunk_route_quota = int(max(0, int(getattr(args, "static_trunk_route_quota", 160))))
    args.field_static_route_force_anchor_topk = int(max(0, int(getattr(args, "field_static_route_force_anchor_topk", 0))))
    args.field_static_route_force_res_topk = int(max(0, int(getattr(args, "field_static_route_force_res_topk", 0))))
    args.static_fusion_hidden = int(max(128, int(getattr(args, "static_fusion_hidden", 384))))
    args.static_trunk_adapter_alpha = float(max(0.0, min(1.0, float(getattr(args, "static_trunk_adapter_alpha", 0.10)))) )
    args.static_trunk_route_bias_scale = float(max(0.0, min(2.0, float(getattr(args, "static_trunk_route_bias_scale", 0.35)))) )
    args.static_trunk_route_bias_high_noise = float(max(0.0, min(2.0, float(getattr(args, "static_trunk_route_bias_high_noise", 1.0)))) )
    args.static_trunk_route_bias_low_noise = float(max(0.0, min(2.0, float(getattr(args, "static_trunk_route_bias_low_noise", 1.0)))) )
    args.field_static_route_high_noise_boost = float(max(1.0, min(4.0, float(getattr(args, "field_static_route_high_noise_boost", 1.0)))) )
    args.field_static_route_min_msg_scale = float(max(0.0, min(1.0, float(getattr(args, "field_static_route_min_msg_scale", 0.0)))) )
    args.w_belief_static_consistency = float(max(0.0, float(getattr(args, "w_belief_static_consistency", 0.0))))
    args.belief_static_consistency_temp = float(max(1e-4, float(getattr(args, "belief_static_consistency_temp", 1.0))))
    args.belief_static_consistency_noise_min = float(max(0.0, min(1.0, float(getattr(args, "belief_static_consistency_noise_min", 0.75)))))
    args.belief_static_consistency_wrong_far_only = int(bool(getattr(args, "belief_static_consistency_wrong_far_only", 1)))
    args.field_belief_use_ligand = int(bool(getattr(args, "field_belief_use_ligand", 1)))
    args.field_belief_use_ligand_attention = int(bool(getattr(args, "field_belief_use_ligand_attention", 1)))
    args.field_belief_use_ligand_geom = int(bool(getattr(args, "field_belief_use_ligand_geom", 1)))
    args.field_ligand_to_anchor_k = int(max(0, int(getattr(args, "field_ligand_to_anchor_k", 8))))
    args.field_ligand_to_residue_k = int(max(0, int(getattr(args, "field_ligand_to_residue_k", 4))))
    args.field_ligand_to_anchor_scale = float(max(0.0, min(2.0, float(getattr(args, "field_ligand_to_anchor_scale", 0.3)))))
    args.field_ligand_to_residue_scale = float(max(0.0, min(2.0, float(getattr(args, "field_ligand_to_residue_scale", 0.25)))))
    args.load_backbone_only = int(bool(getattr(args, "load_backbone_only", 1)))
    args.resume_force_decoder_cold_start = int(bool(getattr(args, "resume_force_decoder_cold_start", 1)))
    args.ddp_timeout_sec = float(max(1.0, float(getattr(args, "ddp_timeout_sec", 60.0))))
    args.graceful_stop_check_every_optimizer_steps = int(
        max(1, int(getattr(args, "graceful_stop_check_every_optimizer_steps", 1)))
    )

    return args, deprecated_used


def _build_cfg_kwargs(args: argparse.Namespace) -> dict[str, object]:
    parsed = vars(args).copy()
    cfg_kwargs: dict[str, object] = {}
    for name, field in TrainConfig.__dataclass_fields__.items():
        if name not in parsed:
            continue
        value = parsed[name]
        ftype = field.type
        ftype_s = str(ftype)
        if (ftype is bool or ftype_s == "bool" or ftype_s.endswith(".bool")) and not isinstance(value, bool):
            value = bool(int(value)) if isinstance(value, int) else (str(value).strip().lower() in ("1", "true", "yes", "y", "on"))
        cfg_kwargs[name] = value
    return cfg_kwargs


def _user_visible_args(args: argparse.Namespace, deprecated_used: dict[str, object]) -> dict[str, object]:
    payload = dict(vars(args))
    payload.pop("use_energy_chi_local_loss", None)
    payload.pop("w_energy_chi_local", None)
    config_files = payload.get("config", None)
    if config_files:
        payload["config"] = list(config_files)
    if deprecated_used:
        payload["deprecated_alias_overrides"] = deprecated_used
    return payload


def _write_runtime_status(
    outdir: Path,
    *,
    started_at: datetime,
    started_monotonic: float,
    status: str,
    error_type: str | None = None,
    error: str | None = None,
) -> None:
    now = datetime.now()
    payload = {
        "start_time": started_at.isoformat(),
        "last_update_time": now.isoformat(),
        "status": str(status),
        "elapsed_sec": max(0.0, float(time.monotonic() - started_monotonic)),
    }
    if status != "running":
        payload["end_time"] = now.isoformat()
    if error_type:
        payload["error_type"] = str(error_type)
    if error:
        payload["error"] = str(error)[-4000:]
    (outdir / "run_time.txt").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    print("[BOOT] train_se3torsion_fm.py entered", flush=True)
    started_at = datetime.now()
    started_monotonic = time.monotonic()
    parser = build_argparser()
    effective_argv, config_paths, config_warnings = _expand_config_argv(parser, sys.argv[1:])
    for msg in config_warnings:
        print(msg, flush=True)
    args = parser.parse_args(effective_argv)
    args.config = list(config_paths)
    args, deprecated_used = _normalize_and_validate_args(args)
    if int(getattr(args, "resume_retired_feature_migration", 0)) == 1 and not str(getattr(args, "resume", "") or "").strip():
        raise ValueError(
            "--resume_retired_feature_migration 1 requires --resume <old_dynamic_checkpoint.pt>; "
            "it is not an active-training mode."
        )
    if int(getattr(args, "resume_retired_static_exact", 0)) == 1 and not str(
        getattr(args, "resume", "") or ""
    ).strip():
        raise ValueError(
            "--resume_retired_static_exact 1 requires --resume <static_only_checkpoint.pt>."
        )
    if int(getattr(args, "resume_retired_feature_migration", 0)) == 1 and int(
        getattr(args, "resume_retired_static_exact", 0)
    ) == 1:
        raise ValueError(
            "--resume_retired_feature_migration and --resume_retired_static_exact "
            "are mutually exclusive."
        )

    # --- Save run configuration (rank0 only) ---
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        try:
            (outdir / "cmd.txt").write_text(
                " ".join(shlex.quote(s) for s in sys.argv) + "\n",
                encoding="utf-8",
            )
            (outdir / "cmd_effective.txt").write_text(
                " ".join(shlex.quote(s) for s in [sys.argv[0], *effective_argv]) + "\n",
                encoding="utf-8",
            )
            (outdir / "args.json").write_text(
                json.dumps(_user_visible_args(args, deprecated_used), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            _write_runtime_status(
                outdir,
                started_at=started_at,
                started_monotonic=started_monotonic,
                status="running",
            )
        except Exception as e:
            print(f"[WARN] failed to write run config to outdir: {e}")

    global TrainConfig
    from multiflowdock.train.trainer_se3torsion_fm import TrainConfig, train
    print("[BOOT] trainer imported; about to build TrainConfig", flush=True)
    cfg = TrainConfig(**_build_cfg_kwargs(args))
    print("[BOOT] about to call train()", flush=True)
    status = "ok"
    error_type = None
    error = None
    try:
        train(cfg)
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            status = "keyboard_interrupt"
        elif isinstance(e, SystemExit):
            status = "system_exit"
        else:
            status = "error"
        error_type = type(e).__name__
        error = str(e)
        raise
    finally:
        if rank == 0:
            try:
                _write_runtime_status(
                    outdir,
                    started_at=started_at,
                    started_monotonic=started_monotonic,
                    status=status,
                    error_type=error_type,
                    error=error,
                )
            except Exception as e:
                print(f"[WARN] failed to update run_time.txt: {e}", flush=True)


if __name__ == "__main__":
    main()
