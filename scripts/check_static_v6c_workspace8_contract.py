#!/usr/bin/env python3
from __future__ import annotations

"""Executable synthetic contracts for Static Trunk V6C Workspace8."""

import inspect
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.check_static_v6c_real_e17_migration import _source_input_dims
from multiflowdock.models.static_apo_ligand_prior_trunk import (
    StaticApoLigandPriorTrunk,
)
from multiflowdock.models.se3torsion_field import SE3TorsionFieldConfig
from multiflowdock.models.static_trunk_types import StaticApoLigandPriorOutput
from multiflowdock.train.static_workspace8_stage import (
    StaticWorkspace8StageState,
    observe_workspace8_readiness,
)
from multiflowdock.train.static_workspace8_geometry import (
    build_static_workspace8_complex_geometry,
)
from multiflowdock.train.static_pocket_recovery_diagnostics import (
    StaticHeavyPocketLabels,
    stable_heavy_atom_cdist,
)
from multiflowdock.train.trainer_se3torsion_fm import (
    _audit_static_arch_migration_reuse,
    _apply_static_v4_new_module_lr_warmup,
    _filter_static_arch_migration_state,
    _resolve_static_arch_migration_active,
    _shape_safe_load_model_state_dict,
    _validate_integrated_workspace8_model,
)


def _small_trunk(
    device: torch.device | str = "cpu",
    *,
    workspace8_head_variant: str = "small_v1",
) -> StaticApoLigandPriorTrunk:
    return StaticApoLigandPriorTrunk(
        hidden=64,
        pair_hidden=160,
        context_hidden=48,
        protein_layers=1,
        ligand_layers=1,
        cross_layers=1,
        recycle_steps=1,
        global_recycle_steps=1,
        sparse_recycle_steps=1,
        global_pair_mixer_layers=1,
        pairformer_layers=1,
        pairformer_broad_min_res=8,
        pairformer_broad_max_res=16,
        max_refined_edges=32,
        checkpoint_cross_blocks=False,
        checkpoint_protein_tail=False,
        global_pair_mixer_checkpointing=False,
        pairformer_activation_checkpointing=False,
        workspace8_enabled=True,
        workspace8_head_variant=workspace8_head_variant,
    ).to(device)


def _fixture(device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    torch.manual_seed(17)
    atom_n, residue_n = 6, 12
    lig_edges = torch.tensor(
        [[i, i + 1] for i in range(atom_n - 1)]
        + [[i + 1, i] for i in range(atom_n - 1)],
        dtype=torch.long,
    ).T.contiguous()
    res_edges = torch.tensor(
        [[i, i + 1] for i in range(residue_n - 1)]
        + [[i + 1, i] for i in range(residue_n - 1)],
        dtype=torch.long,
    ).T.contiguous()
    return {key: value.to(device) for key, value in {
        "lig_atom_feat": torch.randn(atom_n, 24),
        "lig_atom_pos_seed": torch.randn(atom_n, 3),
        "lig_bond_edge_index": lig_edges,
        "atom_batch": torch.zeros(atom_n, dtype=torch.long),
        "n_atom": torch.tensor([atom_n]),
        "prot_res_feat": torch.randn(residue_n, 48),
        "prot_res_pos": torch.randn(residue_n, 3),
        "res_batch": torch.zeros(residue_n, dtype=torch.long),
        "prot_res_edge_index": res_edges,
        "sidecar_esm_res_emb": torch.randn(residue_n, 32),
        "rotatable_bonds": torch.tensor([[0, 1], [3, 4]], dtype=torch.long),
    }.items()}


def check_head_and_no_leak_contract(device: torch.device) -> None:
    trunk = _small_trunk(device)
    assert trunk.workspace8_pair_head is not None
    parameter_n = sum(p.numel() for p in trunk.workspace8_pair_head.parameters())
    assert parameter_n == 13_281, parameter_n
    signature = inspect.signature(StaticApoLigandPriorTrunk.forward)
    forbidden = {"target_valid", "holo", "heavy_labels", "true_pocket", "x_t", "t"}
    assert not forbidden.intersection(signature.parameters)


def check_integrated_field_config_contract() -> None:
    cfg = SE3TorsionFieldConfig(
        atom_feat_dim=24,
        anchor_feat_dim=16,
        res_feat_dim=48,
        static_trunk_enabled=True,
        static_workspace8_enabled=True,
        static_workspace8_stage="A1",
        static_workspace8_threshold_logit=0.25,
    )
    assert cfg.static_workspace8_enabled is True
    assert cfg.static_workspace8_stage == "A1"
    assert cfg.static_workspace8_threshold_logit == 0.25
    holder = torch.nn.Module()
    holder.static_trunk = _small_trunk("cpu")
    report = _validate_integrated_workspace8_model(
        holder,
        SimpleNamespace(
            static_workspace8_enabled=True,
            static_workspace8_head_variant="small_v1",
            static_workspace8_selector_protocol="threshold_v1",
            static_workspace8_threshold_logit=0.0,
            static_workspace8_tau_low_logit=-0.5,
            static_trunk_max_refined_edges=32,
        ),
    )
    assert report == {"enabled": 1, "head_parameter_n": 13_281}
    annotations = StaticApoLigandPriorOutput.__annotations__
    assert not any("target_valid" in str(name) for name in annotations)
    source = inspect.getsource(StaticApoLigandPriorTrunk.forward).lower()
    assert "target_valid" not in source and "heavy_labels" not in source


def check_variable_selector_contract(device: torch.device) -> None:
    trunk = object.__new__(StaticApoLigandPriorTrunk)
    torch.nn.Module.__init__(trunk)
    trunk.max_refined_edges = 4
    trunk.to(device)
    lig = torch.tensor([10, 11], device=device)
    res = torch.tensor([20, 21, 22], device=device)
    valid = torch.ones((2, 3), dtype=torch.bool, device=device)

    sl, sr, _, diag = trunk._select_workspace8_edges(
        torch.full((2, 3), -2.0, device=device), valid, lig, res,
        threshold_logit=0.0, return_diagnostics=True,
    )
    assert sl.numel() == sr.numel() == 1
    assert diag["workspace8_emergency"] == 1.0

    logits = torch.tensor(
        [[2.0, -1.0, 1.0], [-2.0, -3.0, -4.0]], device=device
    )
    sl, sr, _, diag = trunk._select_workspace8_edges(
        logits, valid, lig, res,
        threshold_logit=0.0, return_diagnostics=True,
    )
    assert sl.numel() == 2 and set(sr.tolist()) == {20, 22}
    assert diag["cap_applied"] == 0.0

    sl, sr, _, diag = trunk._select_workspace8_edges(
        torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3), valid, lig, res,
        threshold_logit=-100.0, return_diagnostics=True,
    )
    assert sl.numel() == 4 and diag["cap_applied"] == 1.0
    # Coverage-aware cap protects all three admitted residues before filling.
    assert len(set(sr.tolist())) == 3


def check_broad_restricted_geometry_equivalence(device: torch.device) -> None:
    endpoint = SimpleNamespace(
        atom_batch=torch.zeros(2, dtype=torch.long),
        res_batch=torch.zeros(3, dtype=torch.long),
        ligand_valid=torch.ones(2, dtype=torch.bool),
        residue_valid=torch.ones(3, dtype=torch.bool),
        ligand_pos=torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        residue_pos=torch.tensor(
            [[0.0, 2.0, 0.0], [5.0, 2.0, 0.0], [12.0, 0.0, 0.0]]
        ),
    )
    for name, value in vars(endpoint).items():
        setattr(endpoint, name, value.to(device))
    lig_feat = torch.zeros((2, 21), device=device)
    lig_feat[:, 20] = 1.0
    prot_feat = torch.zeros((6, 12), device=device)
    prot_feat[:, 11] = 1.0
    prot_pos = torch.tensor(
        [
            [0.0, 1.0, 0.0], [0.0, 2.0, 0.0],
            [5.0, 1.0, 0.0], [5.0, 2.0, 0.0],
            [12.0, 0.0, 0.0], [12.0, 1.0, 0.0],
        ]
    , device=device)
    batch = SimpleNamespace(
        lig_atom_feat=lig_feat,
        coflow_cold_protein_atom_pos_holo_aligned=prot_pos,
        coflow_cold_protein_atom_valid=torch.ones(6, dtype=torch.bool, device=device),
        coflow_cold_protein_atom_res_index=torch.tensor([0, 0, 1, 1, 2, 2], device=device),
        coflow_cold_protein_atom_batch=torch.zeros(6, dtype=torch.long, device=device),
        coflow_cold_protein_atom_feat=prot_feat,
        coflow_cold_protein_atom_feat_valid=torch.ones(6, dtype=torch.bool, device=device),
    )
    heavy_dmin = torch.tensor([1.0, 1.0, 7.0], device=device)
    labels = StaticHeavyPocketLabels(
        residue_dmin=heavy_dmin,
        mapped_mask=torch.ones(3, dtype=torch.bool, device=device),
        positive_mask=heavy_dmin < 6.0,
        core_mask=heavy_dmin < 4.5,
        shell_mask=(heavy_dmin >= 6.0) & (heavy_dmin < 10.0),
        far_mask=heavy_dmin >= 10.0,
        evaluable_complex=torch.tensor([True], device=device),
        stats={},
    )
    full = build_static_workspace8_complex_geometry(
        batch=batch, endpoint=endpoint, labels=labels, complex_index=0
    )
    subset = build_static_workspace8_complex_geometry(
        batch=batch,
        endpoint=endpoint,
        labels=labels,
        complex_index=0,
        residue_subset_global=torch.tensor([0, 1], device=device),
    )
    assert torch.equal(
        subset.analysis_mask,
        torch.tensor([True, True, False], device=device),
    )
    assert torch.allclose(full.pair_d[:, :2], subset.pair_d[:, :2])
    assert torch.allclose(full.d_res[:2], subset.d_res[:2])


def check_heavy_cdist_subset_invariance(device: torch.device) -> None:
    """The same pairs must not depend on full-protein versus Broad shape."""
    torch.manual_seed(29)
    ligand = torch.randn((32, 3), device=device, dtype=torch.float32) + 1000.0
    protein = torch.randn((64, 3), device=device, dtype=torch.float32) + 1000.0
    subset_index = torch.arange(0, 64, 3, device=device)
    full = stable_heavy_atom_cdist(ligand, protein)
    subset = stable_heavy_atom_cdist(ligand, protein[subset_index])
    max_abs = float((full[:, subset_index] - subset).abs().max().item())
    assert max_abs <= 1e-6, max_abs


def check_a1_a2_gradient_contract(device: torch.device) -> None:
    trunk = _small_trunk(device).train()
    fixture = _fixture(device)
    out = trunk(**fixture, workspace8_stage="A1", workspace8_threshold_logit=0.0)
    out.workspace8_pair_logits.sum().backward()
    head_grad = sum(
        float(p.grad.abs().sum()) for p in trunk.workspace8_pair_head.parameters()
        if p.grad is not None
    )
    pf_grad = sum(
        float(p.grad.abs().sum()) for p in trunk.local_pairformer.parameters()
        if p.grad is not None
    )
    assert head_grad > 0.0 and pf_grad == 0.0

    trunk.zero_grad(set_to_none=True)
    out = trunk(**fixture, workspace8_stage="A2", workspace8_threshold_logit=0.0)
    out.workspace8_pair_logits.sum().backward()
    pf_grad = sum(
        float(p.grad.abs().sum()) for p in trunk.local_pairformer.parameters()
        if p.grad is not None
    )
    assert pf_grad > 0.0

    trunk.zero_grad(set_to_none=True)
    out = trunk(**fixture, workspace8_stage="FRONT", workspace8_threshold_logit=0.0)
    out.workspace8_pair_logits.sum().backward()
    pf_grad = sum(
        float(p.grad.abs().sum()) for p in trunk.local_pairformer.parameters()
        if p.grad is not None
    )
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
    assert pf_grad > 0.0 and sparse_grad == 0.0
    assert out.edge_lig_index.numel() == 0
    assert out.edge_res_index.numel() == 0
    assert out.z_lr.numel() == 0


def check_stage_takeover_and_nonfinite_contract(device: torch.device) -> None:
    trunk = _small_trunk(device).eval()
    fixture = _fixture(device)
    outputs = {}
    with torch.no_grad():
        for stage in ("A1", "A2", "FRONT", "B_PROBATION", "B"):
            outputs[stage] = trunk(
                **fixture,
                workspace8_stage=stage,
                workspace8_threshold_logit=0.0,
            )
    for stage, output in outputs.items():
        assert output.workspace8_stage == stage
        assert bool(torch.isfinite(output.workspace8_pair_logits).all().item())
        assert bool(output.workspace8_pair_candidate_valid.all().item())
        assert int(output.edge_lig_index.numel()) <= int(trunk.max_refined_edges)
    for stage in ("A1", "A2"):
        mask = outputs[stage].selected_pair_workspace8_mask
        assert int(mask.numel()) == int(outputs[stage].edge_lig_index.numel())
        assert not bool(mask.any().item())
    assert outputs["FRONT"].edge_lig_index.numel() == 0
    assert outputs["FRONT"].edge_res_index.numel() == 0
    assert outputs["FRONT"].z_lr.numel() == 0
    assert outputs["FRONT"].selected_pair_workspace8_mask.numel() == 0
    for stage in ("B_PROBATION", "B"):
        mask = outputs[stage].selected_pair_workspace8_mask
        assert int(mask.numel()) == int(outputs[stage].edge_lig_index.numel())
        assert bool(mask.all().item())
    assert torch.equal(
        outputs["B_PROBATION"].edge_lig_index,
        outputs["B"].edge_lig_index,
    )
    assert torch.equal(
        outputs["B_PROBATION"].edge_res_index,
        outputs["B"].edge_res_index,
    )

    def inject_nonfinite(_module, _inputs, value):
        return torch.full_like(value, float("nan"))

    handle = trunk.workspace8_pair_head.register_forward_hook(inject_nonfinite)
    try:
        try:
            with torch.no_grad():
                trunk(
                    **fixture,
                    workspace8_stage="A1",
                    workspace8_threshold_logit=0.0,
                )
        except RuntimeError as exc:
            assert "WORKSPACE8_NONFINITE_LOGIT" in str(exc)
        else:
            raise AssertionError("Nonfinite Workspace8 logits were silently masked")
    finally:
        handle.remove()


def _readiness_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        static_workspace8_auto_transition=True,
        static_workspace8_readiness_every_updates=200,
        static_workspace8_readiness_min_valid_complexes=256,
        static_workspace8_readiness_consecutive=3,
        static_workspace8_a1_min_updates=500,
        static_workspace8_a2_min_updates=1000,
        static_workspace8_probation_updates=200,
        static_workspace8_a1_min_logit_gap=0.5,
        static_workspace8_a1_min_res_recall=0.8,
        static_workspace8_a1_min_pair_recall=0.7,
        static_workspace8_a1_min_selected_pairs=64.0,
        static_workspace8_a1_max_emergency_frac=0.01,
        static_workspace8_a1_max_cap_hit_frac=0.5,
        static_workspace8_a2_min_res_recall=0.85,
        static_workspace8_a2_max_res_false_frac=0.3,
        static_workspace8_a2_max_pair_false_frac=0.45,
        static_workspace8_a2_min_7_8_recall=0.65,
        static_workspace8_a2_max_emergency_frac=0.005,
        static_workspace8_a2_max_cap_hit_frac=0.5,
        static_workspace8_max_pf_distance_degradation=0.1,
    )


def _passing_stats() -> dict[str, float]:
    return {
        "static_workspace8_valid_complex_n": 300.0,
        "static_workspace8_pair_positive_n": 100.0,
        "static_workspace8_pair_tp_n": 90.0,
        "static_workspace8_pair_fp_n": 10.0,
        "static_workspace8_res_positive_n": 100.0,
        "static_workspace8_res_tp_n": 90.0,
        "static_workspace8_res_fp_n": 10.0,
        "static_workspace8_res_7_8_n": 100.0,
        "static_workspace8_res_7_8_hit_n": 80.0,
        "static_workspace8_positive_logit_sum": 100.0,
        "static_workspace8_positive_logit_n": 100.0,
        "static_workspace8_negative_logit_sum": -100.0,
        "static_workspace8_negative_logit_n": 100.0,
        "static_workspace8_shadow_selected_pair_sum": 30_000.0,
        "static_workspace8_shadow_complex_n": 300.0,
        "static_workspace8_shadow_emergency_n": 0.0,
        "static_workspace8_shadow_cap_hit_n": 0.0,
        "static_workspace8_forward_complex_n": 300.0,
        "static_workspace8_forward_emergency_n": 0.0,
        "static_workspace8_forward_cap_hit_n": 0.0,
        "static_pairformer_distance_abs_error_sum": 500.0,
        "static_pairformer_distance_pair_n": 100.0,
    }


def check_500_update_readiness_contract() -> None:
    cfg = _readiness_cfg()
    state = StaticWorkspace8StageState(stage="A1")
    for step in (200, 400):
        event = observe_workspace8_readiness(
            state, stats=_passing_stats(), optimizer_step=step, cfg=cfg
        )
        assert event is not None and not event["transitioned"]
        assert state.stage == "A1"
    event = observe_workspace8_readiness(
        state, stats=_passing_stats(), optimizer_step=600, cfg=cfg
    )
    assert event is not None and event["transitioned"] and state.stage == "A2"

    probation = StaticWorkspace8StageState(stage="B_PROBATION")
    event = observe_workspace8_readiness(
        probation, stats=_passing_stats(), optimizer_step=200, cfg=cfg
    )
    assert event is not None and event["transitioned"] and probation.stage == "B"


def check_a1_lr_schedule_precedence() -> None:
    head = torch.nn.Parameter(torch.ones(()))
    recycle = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [head],
                "lr": 1e-6,
                "target_lr": 1e-6,
                "group_name": "static_workspace8_head",
            },
            {
                "params": [recycle],
                "lr": 1e-6,
                "target_lr": 1e-6,
                "group_name": "static_trunk_new_global_recycle",
            },
        ]
    )
    cfg = SimpleNamespace(
        static_trunk_only=True,
        static_architecture_id="global_distogram_v6c_test",
        static_v5_new_module_warmup_updates=200,
        static_workspace8_enabled=True,
        static_workspace8_stage="A1",
    )
    rates = _apply_static_v4_new_module_lr_warmup(
        optimizer, cfg, static_arch_update_step=0
    )
    assert rates["static_workspace8_head"] == 1e-6
    assert rates["static_trunk_new_global_recycle"] == 0.0


def check_v6b_to_v6c_migration_contract() -> None:
    class TinyV6C(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.static_trunk = torch.nn.Module()
            self.static_trunk.reused = torch.nn.Linear(3, 2)
            self.static_trunk.workspace8_pair_head = torch.nn.Linear(2, 1)

    model = TinyV6C()
    source = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if not key.startswith("static_trunk.workspace8_pair_head.")
    }
    filtered, dropped, reused = _filter_static_arch_migration_state(
        source,
        source_architecture_id=(
            "global_distogram_v6_anchorfree_residue_"
            "recovery_pairformer6_endpoint_contract_v6"
        ),
    )
    assert dropped == 0 and reused == len(source)
    report = _shape_safe_load_model_state_dict(model, filtered)
    missing = set(report["missing_all"])
    assert missing and all(
        key.startswith("static_trunk.workspace8_pair_head.") for key in missing
    )
    audit = _audit_static_arch_migration_reuse(
        model,
        report,
        SimpleNamespace(
            static_architecture_id="global_distogram_v6c_test",
            static_arch_migration_min_reuse_ratio=1.0,
            static_arch_migration_min_module_reuse_ratio=1.0,
        ),
        source_architecture_id="global_distogram_v6_source",
    )
    assert audit["reuse_ratio"] == 1.0
    assert audit["excluded_new_prefixes"] == [
        "static_trunk.workspace8_pair_head."
    ]
    assert _resolve_static_arch_migration_active(
        source_architecture_id="global_distogram_v6_source",
        current_architecture_id="global_distogram_v6c_target",
        requested=True,
    )
    assert not _resolve_static_arch_migration_active(
        source_architecture_id="global_distogram_v6c_target",
        current_architecture_id="global_distogram_v6c_target",
        requested=True,
    )


def check_config_contract() -> None:
    config = (
        PROJECT_ROOT / "configs" / "train_coflowdock_static_trunk_v6c_workspace8.yaml"
    ).read_text(encoding="utf-8")
    required = (
        "static_workspace8_a1_min_updates: 500",
        "static_workspace8_a2_min_updates: 1000",
        "static_workspace8_probation_updates: 200",
        "static_workspace8_threshold_logit: 0.0",
        "static_trunk_pair_hidden: 160",
        "static_trunk_max_refined_edges: 768",
        "resume_reset_epoch_counter: 0",
        "resume_keep_step_counters: 1",
        "resume_require_optimizer_state: 1",
        "static_arch_migration_reset_all_counters: 1",
        "steps_per_epoch: 0",
        "save_every_optimizer_steps: 2000",
    )
    for token in required:
        assert token in config, token


def check_real_migration_input_key_contract() -> None:
    dims = _source_input_dims(
        {
            "ligand_input.weight": torch.empty(64, 24),
            "protein_input.weight": torch.empty(64, 48),
            "esm_input.0.weight": torch.empty(64, 32),
        }
    )
    assert dims == {
        "ligand_dim": 24,
        "protein_dim": 48,
        "esm_dim": 32,
    }


def check_ddp_zero_touch_contract() -> None:
    """Do not combine fixed zero-touch with Workspace8 unused traversal."""
    import multiflowdock.train.trainer_se3torsion_fm as trainer

    # trainer_se3torsion_fm is a library module whose executable entry delegates
    # to train(); it intentionally has no main() symbol.  Read the owning source
    # file so this contract remains about the DDP constructor itself rather than
    # the spelling of the public entry function.
    source = Path(trainer.__file__).read_text(encoding="utf-8")
    assert (
        'find_unused_parameters=bool(getattr(cfg, "ddp_find_unused_parameters", False))'
        in source
    )
    assert (
        'find_unused_parameters=bool(getattr(cfg, "static_workspace8_enabled", False))'
        not in source
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    check_head_and_no_leak_contract(device)
    check_integrated_field_config_contract()
    check_variable_selector_contract(device)
    check_broad_restricted_geometry_equivalence(device)
    check_heavy_cdist_subset_invariance(device)
    check_a1_a2_gradient_contract(device)
    check_stage_takeover_and_nonfinite_contract(device)
    check_500_update_readiness_contract()
    check_a1_lr_schedule_precedence()
    check_v6b_to_v6c_migration_contract()
    check_config_contract()
    check_real_migration_input_key_contract()
    check_ddp_zero_touch_contract()
    print(f"[PASS] Static Trunk V6C Workspace8 contracts device={device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
