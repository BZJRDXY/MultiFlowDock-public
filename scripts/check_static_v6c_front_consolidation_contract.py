#!/usr/bin/env python3
from __future__ import annotations

"""Fail-closed contracts for V6C Phase-I Static-front consolidation."""

import importlib.util
import sys
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_front_consolidation.yaml"
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"
FRONT_LAUNCHER = PROJECT / "scripts/launch_static_v6c_front_consolidation_long.py"

sys.path.insert(0, str(PROJECT))

from multiflowdock.train.static_workspace8_stage import (  # noqa: E402
    StaticWorkspace8StageState,
    configure_workspace8_optimizer_stage,
    observe_workspace8_readiness,
)


def _load_train_entry():
    spec = importlib.util.spec_from_file_location("mfd_front_contract_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_front_launcher():
    spec = importlib.util.spec_from_file_location(
        "mfd_front_contract_launcher", FRONT_LAUNCHER
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {FRONT_LAUNCHER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_overlay_contract() -> None:
    module = _load_train_entry()
    mapping, warnings = module._load_config_mapping(str(CONFIG))
    assert not warnings, warnings
    expected = {
        "static_training_objective_id": "v6c_front_global_route_pf_workspace8_v1_global_ddp",
        "static_workspace8_stage": "FRONT",
        "static_workspace8_auto_transition": 0,
        "w_static_distance": 0.5,
        "static_distance_pairformer_refine_weight": 0.25,
        "static_distance_sparse_refine_weight": 0.0,
        "w_static_pocket_retrieval": 0.02,
        "w_static_pocket_local_rank": 0.0,
        "w_static_pocket_calibration": 0.0,
        "w_static_pf_selector_rank": 0.0,
        "w_static_workspace8": 0.01,
        "lr_mult_static_trunk_reused_sparse": 0.0,
        "ddp_find_unused_parameters": 1,
        "steps_per_epoch": 0,
        "save_every_optimizer_steps": 2000,
    }
    actual = {key: mapping.get(key) for key in expected}
    assert actual == expected, {"expected": expected, "actual": actual}

    parser = module.build_argparser()
    effective, config_paths, config_warnings = module._expand_config_argv(
        parser,
        [
            "--cache_root", "unused",
            "--outdir", "unused",
            "--config", str(CONFIG),
        ],
    )
    assert not config_warnings, config_warnings
    parsed = parser.parse_args(effective)
    assert parsed.static_workspace8_stage == "FRONT"
    assert parsed.static_training_objective_id == expected["static_training_objective_id"]
    assert str(config_paths[-1]) == str(CONFIG)


def check_optimizer_freeze_contract() -> None:
    names = (
        "static_trunk_reused_global",
        "static_trunk_reused_pairformer",
        "static_workspace8_head",
        "static_trunk_reused_sparse",
    )
    params = [torch.nn.Parameter(torch.ones(())) for _ in names]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [parameter],
                "group_name": name,
                "lr": 1.0e-6,
                "target_lr": 1.0e-6,
            }
            for name, parameter in zip(names, params)
        ]
    )
    state = StaticWorkspace8StageState(stage="FRONT")
    report = configure_workspace8_optimizer_stage(optimizer, state)
    assert report["static_trunk_reused_global"] > 0.0
    assert report["static_trunk_reused_pairformer"] > 0.0
    assert report["static_workspace8_head"] > 0.0
    assert report["static_trunk_reused_sparse"] == 0.0

    class Cfg:
        static_workspace8_auto_transition = True

    assert observe_workspace8_readiness(
        state, stats={}, optimizer_step=2000, cfg=Cfg()
    ) is None


def check_collapsed_optimizer_rejected() -> None:
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW(
        [{"params": [parameter], "group_name": "all", "lr": 1.0e-6}]
    )
    try:
        configure_workspace8_optimizer_stage(
            optimizer, StaticWorkspace8StageState(stage="FRONT")
        )
    except RuntimeError as exc:
        assert "explicit Static optimizer groups" in str(exc)
    else:
        raise AssertionError("FRONT accepted a collapsed optimizer group")


def check_two_gpu_transition_contract() -> None:
    module = _load_front_launcher()
    args = module.argparse.Namespace(
        cuda_visible_devices="2,3",
        world_size=2,
        batch_size=1,
        grad_accum_steps=2,
    )
    assert module._validate_target_resources(args) == 4
    assert module._get_nproc(["torchrun", "--nproc_per_node=4", "train.py"]) == 4
    checkpoint = {
        "epoch": 2,
        "resume_epoch_exact": 2,
        "resume_completed_steps_in_epoch_exact": 3050,
        "steps_per_epoch_at_save": 7791,
    }
    assert module._checkpoint_resume_position(checkpoint) == (2, 3050)

    args.grad_accum_steps = 1
    try:
        module._validate_target_resources(args)
    except ValueError as exc:
        assert "EFFECTIVE_GLOBAL_BATCH_4" in str(exc)
    else:
        raise AssertionError("two-GPU FRONT accepted effective global batch 2")


def main() -> int:
    check_overlay_contract()
    check_optimizer_freeze_contract()
    check_collapsed_optimizer_rejected()
    check_two_gpu_transition_contract()
    print("[PASS] Static V6C Phase-I front-consolidation contracts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
