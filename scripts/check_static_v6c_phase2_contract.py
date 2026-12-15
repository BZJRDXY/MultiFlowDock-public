#!/usr/bin/env python3
from __future__ import annotations

"""Executable fail-closed contracts for V6C Phase-II recall-first Sparse routing."""

import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_phase2_sparse.yaml"
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"
LAUNCHER = PROJECT / "scripts/launch_static_v6c_phase2_sparse.py"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.check_static_v6c_workspace8_contract import _fixture, _small_trunk  # noqa: E402
from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk  # noqa: E402
from multiflowdock.train.static_workspace8_stage import (  # noqa: E402
    StaticWorkspace8StageState,
    configure_workspace8_optimizer_stage,
)
from multiflowdock.train.trainer_se3torsion_fm import (  # noqa: E402
    _STATIC_PHASE2_RECALL_SAFETY_OBJECTIVE_V1,
    _configure_static_trunk_only_mode,
    _load_exact_scoped_training_state,
    _normalize_legacy_split_resume_scope,
    _phase2_migration_unsafe_resume_flags,
    _validate_integrated_workspace8_model,
    _workspace8_head_variant_from_state_dict,
    train as run_training,
)

TARGET_HEAD_VARIANT = "capacity_upper_bound_v1"
TARGET_HEAD_PARAMETERS = 247_105
WORKSPACE8_HEAD_PREFIX = "static_trunk.workspace8_pair_head."


def _load_train_entry():
    spec = importlib.util.spec_from_file_location("mfd_phase2_contract_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_launcher():
    spec = importlib.util.spec_from_file_location("mfd_phase2_contract_launcher", LAUNCHER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {LAUNCHER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_overlay_contract() -> None:
    module = _load_train_entry()
    mapping, warnings = module._load_config_mapping(str(CONFIG))
    assert not warnings, warnings
    expected = {
        "static_training_objective_id": _STATIC_PHASE2_RECALL_SAFETY_OBJECTIVE_V1,
        "static_workspace8_stage": "B",
        "static_workspace8_auto_transition": 0,
        "static_workspace8_head_variant": TARGET_HEAD_VARIANT,
        "resume_static_workspace8_head_shape_migration": 1,
        "static_workspace8_selector_protocol": "recall_safety_v1",
        "static_workspace8_threshold_logit": 0.0,
        "static_workspace8_tau_low_logit": -1.0,
        "static_trunk_max_refined_edges": 2048,
        "static_distance_sparse_refine_weight": 0.05,
        "static_distance_sparse_refine_warmup_updates": 500,
        "static_distance_sparse_refine_ramp_updates": 1000,
        "w_static_pf_selector_rank": 0.0,
        "w_static_workspace8_rank": 0.0,
        "w_static_pocket_local_rank": 0.0,
        "w_static_pocket_calibration": 0.0,
        "resume_load_optimizer": 0,
        "resume_load_scaler": 0,
        "resume_reset_epoch_counter": 1,
        "resume_keep_step_counters": 0,
        "static_trunk_only": 1,
    }
    actual = {k: mapping.get(k) for k in expected}
    assert actual == expected, {"expected": expected, "actual": actual}
    parser = module.build_argparser()
    effective, _, config_warnings = module._expand_config_argv(
        parser,
        ["--cache_root", "unused", "--outdir", "unused", "--config", str(CONFIG)],
    )
    assert not config_warnings, config_warnings
    parsed = parser.parse_args(effective)
    _configure_static_trunk_only_mode(parsed)
    assert parsed.static_workspace8_selector_protocol == "recall_safety_v1"
    assert parsed.static_workspace8_stage == "B"
    assert parsed.static_workspace8_head_variant == TARGET_HEAD_VARIANT
    assert parsed.resume_static_workspace8_head_shape_migration == 1
    assert parsed.static_workspace8_tau_low_logit == -1.0
    assert parsed.static_trunk_max_refined_edges == 2048
    assert parsed.w_static_workspace8_rank == 0.0
    assert parsed.static_trunk_only == 1


def _selector_trunk(cap: int = 8) -> StaticApoLigandPriorTrunk:
    trunk = object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(trunk)
    trunk.max_refined_edges = int(cap)
    trunk.workspace8_tau_low_logit = -0.5
    return trunk


def check_selector_contract() -> None:
    trunk = _selector_trunk(8)
    lig = torch.tensor([10, 11, 12], dtype=torch.long)
    res = torch.tensor([20, 21, 22, 23], dtype=torch.long)
    valid = torch.ones((3, 4), dtype=torch.bool)
    logits = torch.tensor(
        [
            [-1.0, -0.2, -0.7, -2.0],
            [-1.5, -0.3, -0.8, -2.1],
            [-1.2, -0.4, -0.9, -2.2],
        ],
        dtype=torch.float32,
    )
    sl, sr, _, prov, diag = trunk._select_workspace8_edges(  # noqa: SLF001
        logits,
        valid,
        lig,
        res,
        threshold_logit=0.0,
        selector_protocol="recall_safety_v1",
        tau_low_logit=-0.5,
        return_provenance=True,
        return_diagnostics=True,
    )
    assert set(sr.tolist()) == set(res.tolist())
    assert set(sl.tolist()) == set(lig.tolist())
    assert sl.numel() <= 8
    assert diag["pre_cap_candidate_n"] <= 8  # no fill-to-cap behavior
    assert all(mask.numel() == sl.numel() for mask in prov.values())
    assert int(prov["residue_anchor"].sum()) >= 4
    assert int(prov["ligand_anchor"].sum()) >= 3
    assert not bool(prov["core"].any())

    signature = inspect.signature(StaticApoLigandPriorTrunk._select_workspace8_edges)
    forbidden = {"holo", "target_valid", "gt_u8", "true_pocket", "heavy_distance", "target_mask"}
    assert not forbidden.intersection(signature.parameters)

    # Anchors are never silently truncated.
    trunk.max_refined_edges = 3
    try:
        trunk._select_workspace8_edges(  # noqa: SLF001
            logits,
            valid,
            lig,
            res,
            threshold_logit=0.0,
            selector_protocol="recall_safety_v1",
            tau_low_logit=-0.5,
        )
    except RuntimeError as exc:
        assert "WORKSPACE8_ANCHOR_CAP_INFEASIBLE" in str(exc)
    else:
        raise AssertionError("anchor-infeasible routing did not fail closed")


def check_state_dict_shape_contract() -> None:
    threshold = _small_trunk("cpu").eval()
    recall = _small_trunk("cpu").eval()
    recall.workspace8_selector_protocol = "recall_safety_v1"
    fixture = _fixture("cpu")
    with torch.no_grad():
        threshold(**fixture, workspace8_stage="FRONT", workspace8_selector_protocol="threshold_v1")
        recall(**fixture, workspace8_stage="FRONT", workspace8_selector_protocol="recall_safety_v1")
    a = threshold.state_dict()
    b = recall.state_dict()
    assert list(a) == list(b)
    assert {k: tuple(v.shape) for k, v in a.items()} == {k: tuple(v.shape) for k, v in b.items()}


def check_phase2_forward_backward(device: torch.device) -> None:
    trunk = _small_trunk(
        device,
        workspace8_head_variant=TARGET_HEAD_VARIANT,
    ).train()
    trunk.max_refined_edges = 32
    fixture = _fixture(device)
    out = trunk(
        **fixture,
        workspace8_stage="B",
        workspace8_threshold_logit=0.0,
        workspace8_selector_protocol="recall_safety_v1",
        workspace8_tau_low_logit=-0.5,
    )
    assert out.edge_lig_index.numel() > 0
    assert out.z_lr.numel() > 0 and bool(torch.isfinite(out.z_lr).all())
    assert out.distance_logits.numel() > 0 and bool(torch.isfinite(out.distance_logits).all())
    assert bool(out.selected_pair_workspace8_mask.all())
    assert not bool(out.selected_pair_atomwise_mask.any())
    assert not bool(out.selected_pair_route_quota_mask.any())
    for name in (
        "selected_pair_workspace8_residue_anchor_mask",
        "selected_pair_workspace8_ligand_anchor_mask",
        "selected_pair_workspace8_core_mask",
        "selected_pair_workspace8_boundary_mask",
    ):
        mask = getattr(out, name)
        assert torch.is_tensor(mask) and mask.numel() == out.edge_lig_index.numel()

    joint_loss = out.z_lr.to(torch.float32).square().mean()
    joint_loss = joint_loss + 0.01 * out.workspace8_pair_logits.to(torch.float32).square().mean()
    joint_loss.backward()
    sparse_grad = sum(
        float(p.grad.abs().sum())
        for module in (
            trunk.cross_init,
            trunk.cross_blocks,
            trunk.sparse_recycle_single,
            trunk.recycle_pair,
            trunk.sparse_distance_residual,
        )
        for p in module.parameters()
        if p.grad is not None
    )
    workspace_grad = sum(
        float(p.grad.abs().sum())
        for p in trunk.workspace8_pair_head.parameters()
        if p.grad is not None
    )
    pairformer_grad = sum(
        float(p.grad.abs().sum())
        for p in trunk.local_pairformer.parameters()
        if p.grad is not None
    )
    assert sparse_grad > 0.0
    assert workspace_grad > 0.0
    assert pairformer_grad > 0.0


def check_formal_head_and_scoped_migration_contract() -> None:
    source_holder = torch.nn.Module()
    source_holder.static_trunk = _small_trunk(
        "cpu", workspace8_head_variant="small_v1"
    )
    target_holder = torch.nn.Module()
    target_holder.static_trunk = _small_trunk(
        "cpu", workspace8_head_variant=TARGET_HEAD_VARIANT
    )

    # Materialize every LazyModule before inspecting or cloning state_dict tensors.
    # This mirrors the trainer's pre-DDP materialization and keeps this fixture from
    # mistaking an uninitialized synthetic model for a checkpoint-migration failure.
    source_holder.static_trunk.eval()
    target_holder.static_trunk.eval()
    with torch.no_grad():
        source_holder.static_trunk(
            **_fixture("cpu"),
            workspace8_stage="FRONT",
            workspace8_selector_protocol="threshold_v1",
        )
        target_holder.static_trunk(
            **_fixture("cpu"),
            workspace8_stage="FRONT",
            workspace8_selector_protocol="threshold_v1",
        )

    report = _validate_integrated_workspace8_model(
        target_holder,
        SimpleNamespace(
            static_workspace8_enabled=True,
            static_workspace8_head_variant=TARGET_HEAD_VARIANT,
            static_workspace8_selector_protocol="threshold_v1",
            static_workspace8_threshold_logit=0.0,
            static_workspace8_tau_low_logit=-0.5,
            static_trunk_max_refined_edges=32,
        ),
    )
    assert report == {"enabled": 1, "head_parameter_n": TARGET_HEAD_PARAMETERS}

    # Formal Phase-II must fail closed if TrainConfig requests recall-safety but
    # the integrated model silently retained constructor defaults.  This is the
    # exact regression that previously made a 10-epoch run execute threshold_v1.
    mismatch_cfg = SimpleNamespace(
        static_workspace8_enabled=True,
        static_workspace8_head_variant=TARGET_HEAD_VARIANT,
        static_workspace8_selector_protocol="recall_safety_v1",
        static_workspace8_threshold_logit=0.0,
        static_workspace8_tau_low_logit=-1.0,
        static_trunk_max_refined_edges=2048,
    )
    try:
        _validate_integrated_workspace8_model(target_holder, mismatch_cfg)
    except RuntimeError as exc:
        assert "Integrated Workspace8 selector protocol mismatch" in str(exc)
    else:
        raise AssertionError("Integrated selector protocol drift did not fail closed")

    source_state = source_holder.state_dict()
    source_variant, source_parameter_n = _workspace8_head_variant_from_state_dict(
        source_state
    )
    assert (source_variant, source_parameter_n) == ("small_v1", 13_281)
    target_variant, target_parameter_n = _workspace8_head_variant_from_state_dict(
        target_holder.state_dict()
    )
    assert (target_variant, target_parameter_n) == (
        TARGET_HEAD_VARIANT,
        TARGET_HEAD_PARAMETERS,
    )

    source_non_head = {
        key: value.detach().clone()
        for key, value in source_state.items()
        if not key.startswith(WORKSPACE8_HEAD_PREFIX)
    }
    try:
        _load_exact_scoped_training_state(
            target_holder,
            source_state,
            scope="trunk-only",
        )
    except RuntimeError as exc:
        assert "SCOPED_TRAINING_CHECKPOINT_MODEL_MISMATCH" in str(exc)
    else:
        raise AssertionError("Head shape change loaded without explicit migration")

    migration = _load_exact_scoped_training_state(
        target_holder,
        source_state,
        scope="trunk-only",
        allow_prefix_migration=(WORKSPACE8_HEAD_PREFIX,),
    )
    assert migration["partial"] is False
    assert migration["authorized_prefix_migration"] is True
    assert migration["allowed_migration_prefixes"] == [WORKSPACE8_HEAD_PREFIX]
    assert migration["migration_shape_mismatch"]
    assert all(
        key.startswith(WORKSPACE8_HEAD_PREFIX)
        for key in migration["migration_shape_mismatch"]
    )
    assert all(
        key.startswith(WORKSPACE8_HEAD_PREFIX)
        for key in migration["migration_missing"]
    )
    for key, expected in source_non_head.items():
        assert torch.equal(target_holder.state_dict()[key], expected), key




def check_phase2_migration_resume_contract() -> None:
    safe = SimpleNamespace(
        resume_load_optimizer=False,
        resume_load_scaler=False,
        resume_exact_within_epoch=False,
        resume_epoch_override=-1,
        resume_completed_steps_in_epoch_override=-1,
        resume_reset_epoch_counter=True,
        resume_keep_step_counters=False,
    )
    assert _phase2_migration_unsafe_resume_flags(safe) == []
    unsafe = SimpleNamespace(
        resume_load_optimizer=True,
        resume_load_scaler=True,
        resume_exact_within_epoch=True,
        resume_epoch_override=6,
        resume_completed_steps_in_epoch_override=123,
        resume_reset_epoch_counter=False,
        resume_keep_step_counters=True,
    )
    flags = _phase2_migration_unsafe_resume_flags(unsafe)
    assert "resume_load_optimizer" in flags
    assert "resume_load_scaler" in flags
    assert "resume_reset_epoch_counter" in flags
    assert "resume_keep_step_counters" in flags


def check_launcher_source_and_cap_contract() -> None:
    launcher = _load_launcher()
    assert launcher.SUPPORTED_CAPS == (768, 1024, 1536, 2048)
    assert launcher.ALLOWED_SOURCE_OBJECTIVES == {
        launcher.FRONT_OBJECTIVE,
        launcher.TARGET_OBJECTIVE,
    }
    front = launcher._resolve_source_contract(
        launcher.FRONT_OBJECTIVE,
        launcher.SOURCE_HEAD_PARAMETERS,
    )
    assert front["source_variant"] == launcher.SOURCE_HEAD_VARIANT
    assert front["head_shape_migration_active"] is True
    phase2 = launcher._resolve_source_contract(
        launcher.TARGET_OBJECTIVE,
        launcher.TARGET_HEAD_PARAMETERS,
    )
    assert phase2["source_variant"] == launcher.TARGET_HEAD_VARIANT
    assert phase2["head_shape_migration_active"] is False
    for objective, head_n in (
        (launcher.FRONT_OBJECTIVE, launcher.TARGET_HEAD_PARAMETERS),
        (launcher.TARGET_OBJECTIVE, launcher.SOURCE_HEAD_PARAMETERS),
    ):
        try:
            launcher._resolve_source_contract(objective, head_n)
        except RuntimeError as exc:
            assert "PHASE2_SOURCE_WORKSPACE8_HEAD_MISMATCH" in str(exc)
        else:
            raise AssertionError("mismatched source objective/head pair was accepted")


def check_legacy_split_component_resume_contract() -> None:
    assert _normalize_legacy_split_resume_scope(
        {
            "checkpoint_scope": "legacy-split",
            "component": "static_trunk",
            "weights_only": True,
        }
    ) == "trunk-only"
    assert _normalize_legacy_split_resume_scope(
        {
            "checkpoint_scope": "legacy-split",
            "component": "denoiser",
            "weights_only": True,
        }
    ) == "denoiser-only"
    try:
        _normalize_legacy_split_resume_scope(
            {
                "checkpoint_scope": "legacy-split",
                "component": "static_trunk",
                "weights_only": False,
            }
        )
    except ValueError as exc:
        assert "LEGACY_SPLIT_RESUME_REQUIRES_WEIGHTS_ONLY_PAYLOAD" in str(exc)
    else:
        raise AssertionError("non-weights-only legacy split must fail closed")


def check_resume_model_state_binding_order_contract() -> None:
    source = inspect.getsource(run_training)
    binding = source.index('ckpt_model_state = ckpt.get("model")')
    migration_read = source.index(
        "_workspace8_head_variant_from_state_dict(ckpt_model_state)"
    )
    assert binding < migration_read


def check_trainer_field_config_propagation_contract() -> None:
    """Guard the TrainConfig -> integrated SE3 field boundary used by training."""
    source = inspect.getsource(run_training)
    start = source.index("cfg_kwargs = {")
    end = source.index("model = SE3TorsionField(**cfg_kwargs)", start)
    cfg_block = source[start:end]
    assert '"static_workspace8_selector_protocol"' in cfg_block
    assert '"static_workspace8_tau_low_logit"' in cfg_block


def check_optimizer_stage_b_contract() -> None:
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
                "lr": 1e-6,
                "target_lr": 1e-6,
            }
            for name, parameter in zip(names, params)
        ]
    )
    report = configure_workspace8_optimizer_stage(
        optimizer, StaticWorkspace8StageState(stage="B")
    )
    assert report["static_trunk_reused_sparse"] > 0.0


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[NOT_RUN_NO_CUDA] CUDA Phase-II forward/backward contract")
        device = torch.device("cpu")
    check_overlay_contract()
    check_selector_contract()
    check_state_dict_shape_contract()
    check_optimizer_stage_b_contract()
    check_phase2_migration_resume_contract()
    check_launcher_source_and_cap_contract()
    check_legacy_split_component_resume_contract()
    check_resume_model_state_binding_order_contract()
    check_trainer_field_config_propagation_contract()
    check_formal_head_and_scoped_migration_contract()
    check_phase2_forward_backward(device)
    print(f"[PASS] Static V6C Phase-II recall-safety contracts device={device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
