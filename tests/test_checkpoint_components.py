from __future__ import annotations

from pathlib import Path

import pytest
import torch

from multiflowdock.train.checkpoint_components import (
    COMPONENT_CHECKPOINT_CONTRACT,
    DENOISER_COMPONENT,
    STATIC_TRUNK_COMPONENT,
    build_component_payloads,
    checkpoint_component_for_key,
    load_component_checkpoint,
    load_component_states_into_model,
    merge_component_checkpoint_states,
    partition_model_state_dict,
    validate_component_checkpoint_root_layout,
    write_component_checkpoint_bundle,
)
from multiflowdock.train.trainer_se3torsion_fm import (
    _load_exact_scoped_training_state,
    _normalize_legacy_split_resume_scope,
    _resolve_training_checkpoint_scope,
    _scoped_checkpoint_path,
    _training_checkpoint_model_state,
)


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.static_trunk = torch.nn.Linear(3, 4)
        self.static_fusion = torch.nn.Linear(4, 5)
        self.backbone = torch.nn.Linear(5, 2)


class _TinyMigratingTrunkModel(torch.nn.Module):
    def __init__(self, head_hidden: int) -> None:
        super().__init__()
        self.static_trunk = torch.nn.Module()
        self.static_trunk.encoder = torch.nn.Linear(3, 4)
        self.static_trunk.workspace8_pair_head = torch.nn.Sequential(
            torch.nn.LayerNorm(4),
            torch.nn.Linear(4, head_hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(head_hidden, 1),
        )


def _full_payload(model: torch.nn.Module) -> dict:
    return {
        "checkpoint_format": "coflowdock_light_v1",
        "tag": "unit",
        "epoch": 6,
        "global_step": 63228,
        "optimizer_step": 63228,
        "static_architecture_id": "unit-static-v1",
        "static_training_objective_id": "unit-objective-v1",
        "cfg": {"static_trunk_enabled": True},
        "model": model.state_dict(),
    }


def test_component_key_ownership_keeps_static_fusion_with_denoiser():
    assert checkpoint_component_for_key("static_trunk.layer.weight") == STATIC_TRUNK_COMPONENT
    assert checkpoint_component_for_key("module.static_trunk.layer.weight") == STATIC_TRUNK_COMPONENT
    assert checkpoint_component_for_key("static_fusion.lig_adapter.weight") == DENOISER_COMPONENT
    assert checkpoint_component_for_key("backbone.layer.weight") == DENOISER_COMPONENT


def test_partition_is_disjoint_and_closes_over_source_state():
    model = _TinyModel()
    source = model.state_dict()
    parts = partition_model_state_dict(source)
    static_keys = set(parts[STATIC_TRUNK_COMPONENT])
    denoiser_keys = set(parts[DENOISER_COMPONENT])
    assert static_keys
    assert denoiser_keys
    assert static_keys.isdisjoint(denoiser_keys)
    assert static_keys | denoiser_keys == set(source)
    assert all(key.startswith("static_trunk.") for key in static_keys)
    assert "static_fusion.weight" in denoiser_keys


def test_component_bundle_round_trip_and_exact_component_load(tmp_path: Path):
    source_model = _TinyModel()
    source_checkpoint = tmp_path / "source.pt"
    payload = _full_payload(source_model)
    torch.save(payload, source_checkpoint)

    manifest = write_component_checkpoint_bundle(
        payload,
        source_checkpoint_path=source_checkpoint,
        output_dir=tmp_path / "components",
        run_name="unit_run",
    )
    assert manifest["status"] == "PASS"
    assert manifest["checkpoint_scope"] == "legacy-split"
    assert len(manifest["checkpoint_pair_uid"]) == 64
    assert manifest["partition"]["union_equals_source_model"] is True
    assert manifest["reload_verification"]["status"] == "PASS"
    assert Path(manifest["manifest_paths"][STATIC_TRUNK_COMPONENT]).is_file()
    assert Path(manifest["manifest_paths"][DENOISER_COMPONENT]).is_file()

    static_path = Path(manifest["components"][STATIC_TRUNK_COMPONENT]["path"])
    denoiser_path = Path(manifest["components"][DENOISER_COMPONENT]["path"])
    assert static_path.name.startswith("trunk__legacy-split__")
    assert denoiser_path.name.startswith("denoiser__legacy-split__")
    static_payload = load_component_checkpoint(
        static_path,
        expected_component=STATIC_TRUNK_COMPONENT,
    )
    assert static_payload["component_contract"] == COMPONENT_CHECKPOINT_CONTRACT
    assert static_payload["weights_only"] is True
    assert "opt" not in static_payload

    merged, provenance = merge_component_checkpoint_states(
        static_trunk_path=static_path,
        denoiser_path=denoiser_path,
    )
    assert set(merged) == set(source_model.state_dict())
    assert provenance["merged_tensor_count"] == len(source_model.state_dict())

    target = _TinyModel()
    report = load_component_states_into_model(
        target,
        merged,
        components={STATIC_TRUNK_COMPONENT, DENOISER_COMPONENT},
    )
    assert report["exact_component_coverage"] is True
    for key, value in source_model.state_dict().items():
        assert torch.equal(value, target.state_dict()[key])


def test_single_component_load_does_not_touch_other_component(tmp_path: Path):
    source = _TinyModel()
    source_checkpoint = tmp_path / "source.pt"
    payload = _full_payload(source)
    torch.save(payload, source_checkpoint)
    outputs = build_component_payloads(
        payload,
        source_checkpoint_path=source_checkpoint,
    )

    target = _TinyModel()
    denoiser_before = {
        key: value.detach().clone()
        for key, value in target.state_dict().items()
        if not key.startswith("static_trunk.")
    }
    report = load_component_states_into_model(
        target,
        outputs[STATIC_TRUNK_COMPONENT]["model"],
        components={STATIC_TRUNK_COMPONENT},
    )
    assert report["components"] == [STATIC_TRUNK_COMPONENT]
    for key, value in source.state_dict().items():
        if key.startswith("static_trunk."):
            assert torch.equal(value, target.state_dict()[key])
    for key, value in denoiser_before.items():
        assert torch.equal(value, target.state_dict()[key])


def test_component_loader_rejects_wrong_kind(tmp_path: Path):
    source = _TinyModel()
    source_checkpoint = tmp_path / "source.pt"
    payload = _full_payload(source)
    torch.save(payload, source_checkpoint)
    manifest = write_component_checkpoint_bundle(
        payload,
        source_checkpoint_path=source_checkpoint,
        output_dir=tmp_path / "components",
        run_name="unit_run",
    )
    static_path = manifest["components"][STATIC_TRUNK_COMPONENT]["path"]
    with pytest.raises(ValueError, match="COMPONENT_CHECKPOINT_KIND_MISMATCH"):
        load_component_checkpoint(
            static_path,
            expected_component=DENOISER_COMPONENT,
        )


def test_component_root_rejects_unrelated_top_level_entries(tmp_path: Path):
    root = tmp_path / "ckpt"
    root.mkdir()
    (root / "unexpected.txt").write_text("no", encoding="utf-8")
    with pytest.raises(RuntimeError, match="COMPONENT_CHECKPOINT_ROOT_LAYOUT_VIOLATION"):
        validate_component_checkpoint_root_layout(root)


def test_training_checkpoint_scope_tracks_only_the_trained_component():
    model = _TinyModel()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.static_trunk.parameters():
        parameter.requires_grad_(True)
    cfg = type("Cfg", (), {"checkpoint_model_scope": "auto"})()
    assert _resolve_training_checkpoint_scope(model, cfg) == "trunk-only"
    state = _training_checkpoint_model_state(model, scope="trunk-only")
    assert state
    assert all(key.startswith("static_trunk.") for key in state)
    path = _scoped_checkpoint_path(Path("ckpt_step10.pt"), "trunk-only")
    assert path.name == "trunk__trunk-only__ckpt_step10.pt"
    target = _TinyModel()
    report = _load_exact_scoped_training_state(target, state, scope="trunk-only")
    assert report["frozen_other_component_not_serialized"] is True


def test_scoped_loader_allows_only_explicit_workspace8_head_shape_migration():
    source = _TinyMigratingTrunkModel(head_hidden=2)
    target = _TinyMigratingTrunkModel(head_hidden=8)
    source_state = source.state_dict()

    with pytest.raises(
        RuntimeError, match="SCOPED_TRAINING_CHECKPOINT_MODEL_MISMATCH"
    ):
        _load_exact_scoped_training_state(
            target,
            source_state,
            scope="trunk-only",
        )

    report = _load_exact_scoped_training_state(
        target,
        source_state,
        scope="trunk-only",
        allow_prefix_migration=("static_trunk.workspace8_pair_head.",),
    )
    assert report["authorized_prefix_migration"] is True
    assert report["migration_shape_mismatch"]
    assert all(
        key.startswith("static_trunk.workspace8_pair_head.")
        for key in report["migration_shape_mismatch"]
    )
    assert torch.equal(
        target.static_trunk.encoder.weight,
        source.static_trunk.encoder.weight,
    )
    assert torch.equal(
        target.static_trunk.encoder.bias,
        source.static_trunk.encoder.bias,
    )

    bad_source_state = dict(source_state)
    bad_source_state["static_trunk.encoder.weight"] = torch.zeros(5, 3)
    with pytest.raises(
        RuntimeError, match="SCOPED_TRAINING_CHECKPOINT_MODEL_MISMATCH"
    ):
        _load_exact_scoped_training_state(
            _TinyMigratingTrunkModel(head_hidden=8),
            bad_source_state,
            scope="trunk-only",
            allow_prefix_migration=("static_trunk.workspace8_pair_head.",),
        )


def test_legacy_split_resume_scope_normalizes_only_verified_component_payloads():
    assert _normalize_legacy_split_resume_scope(
        {
            "checkpoint_scope": "legacy-split",
            "component": STATIC_TRUNK_COMPONENT,
            "weights_only": True,
        }
    ) == "trunk-only"
    assert _normalize_legacy_split_resume_scope(
        {
            "checkpoint_scope": "legacy-split",
            "component": DENOISER_COMPONENT,
            "weights_only": True,
        }
    ) == "denoiser-only"
    assert _normalize_legacy_split_resume_scope(
        {"checkpoint_scope": "trunk-only", "component": STATIC_TRUNK_COMPONENT}
    ) == "trunk-only"

    with pytest.raises(ValueError, match="LEGACY_SPLIT_RESUME_REQUIRES_WEIGHTS_ONLY_PAYLOAD"):
        _normalize_legacy_split_resume_scope(
            {
                "checkpoint_scope": "legacy-split",
                "component": STATIC_TRUNK_COMPONENT,
                "weights_only": False,
            }
        )
    with pytest.raises(ValueError, match="LEGACY_SPLIT_RESUME_REQUIRES_KNOWN_COMPONENT"):
        _normalize_legacy_split_resume_scope(
            {
                "checkpoint_scope": "legacy-split",
                "component": "unknown",
                "weights_only": True,
            }
        )
