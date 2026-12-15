#!/usr/bin/env python
from __future__ import annotations

"""Deterministic contract audit for the retired domain-like coarse response."""

import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.utils.retired_lowrank import audit_retired_lowrank_state_dict
from multiflowdock.utils.retired_lowrank_contract import (
    RETIRED_LOW_RANK_CONFIG_KEYS,
    find_retired_lowrank_config_keys,
)

MANIFEST_PATH = ROOT / "validation/remove_lowrank_manifest_v1.json"
ACTIVE_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".json"}
SCAN_ROOTS = (
    ROOT / "multiflowdock",
    ROOT / "scripts",
    ROOT / "configs",
    ROOT / "tools",
)
TOKEN_RE = re.compile(r"low[-_ ]?rank|domain[-_ ]?motion", re.IGNORECASE)


def _dashboard_historical_range(lines: list[str]) -> range:
    start = next(i for i, line in enumerate(lines) if line.startswith("HISTORICAL_RETIRED_LOWRANK_ALIASES ="))
    end = next(i for i, line in enumerate(lines[start + 1 :], start + 1) if line.startswith("STATIC_ALIASES ="))
    return range(start, end)


def _allowed_reference(path: Path, line_index: int, line: str, all_lines: list[str]) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    if rel in {
        "multiflowdock/utils/retired_lowrank.py",
        "multiflowdock/utils/retired_lowrank_contract.py",
        "tools/check_remove_lowrank_contract.py",
        "tools/count_remove_lowrank_model_contract.py",
    }:
        return True
    if rel == "tools/live_metrics_mega_dashboard.py":
        return line_index in _dashboard_historical_range(all_lines) or "HISTORICAL_RETIRED_LOWRANK_ALIASES" in line
    if rel == "scripts/train_se3torsion_fm.py":
        allowed = (
            "retired_lowrank",
            "RETIRED_LOW_RANK",
            "RETIRED_CONFIG_KEY",
            "low-rank weights migration",
            "removed low-rank/domain-like",
        )
        return any(token.lower() in line.lower() for token in allowed)
    if rel == "multiflowdock/train/trainer_se3torsion_fm.py":
        allowed = (
            "retired_lowrank",
            "retired low-rank",
            "compatibility-named low-rank",
            "RETIRED_LOWRANK",
            "RETIRED_CONFIG_KEY",
            "RETIRED_WEIGHT_PREFIX",
            "static_lowrank_torque_coeff.",
        )
        return any(token.lower() in line.lower() for token in allowed)
    return False


def audit_active_tree() -> dict[str, object]:
    violations: list[str] = []
    references: list[str] = []
    for root in SCAN_ROOTS:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in ACTIVE_SUFFIXES:
                continue
            if "__pycache__" in path.parts:
                continue
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for index, line in enumerate(lines):
                if not TOKEN_RE.search(line):
                    continue
                item = f"{path.relative_to(ROOT).as_posix()}:{index + 1}:{line.strip()}"
                references.append(item)
                if not _allowed_reference(path, index, line, lines):
                    violations.append(item)
    if violations:
        raise AssertionError("active no-lowrank scan failed:\n" + "\n".join(violations[:100]))
    return {"reference_count": len(references), "allowed_references": references}


def audit_model_and_output_contract() -> dict[str, object]:
    from multiflowdock.models.se3torsion_field import SE3TorsionFieldOutput
    from multiflowdock.models.strict_se3_decoder import InterfacePreservingStrictSE3Decoder

    annotations = getattr(SE3TorsionFieldOutput, "__annotations__", {})
    retired_output_fields = sorted(name for name in annotations if TOKEN_RE.search(name))
    if retired_output_fields:
        raise AssertionError(f"retired output dataclass fields remain: {retired_output_fields}")
    required_output_fields = {
        "res_tr_update",
        "res_rot_update",
        "res_chi_update_all",
        "res_frame_gate",
        "res_chi_gate_all",
    }
    missing_required_output_fields = sorted(required_output_fields - set(annotations))
    if missing_required_output_fields:
        raise AssertionError(
            f"preserved fullres/all-residue output fields disappeared: {missing_required_output_fields}"
        )

    model = InterfacePreservingStrictSE3Decoder(
        hidden=128,
        max_interaction_types=8,
        prot_atom_feat_dim=5,
        allres_chi_k=4,
        decoder_hidden=512,
        rbf_n=16,
        lp_atom_topk=8,
        use_e3nn_tp=False,
    )
    state_keys = tuple(model.state_dict())
    retired_param_keys = sorted(key for key in state_keys if TOKEN_RE.search(key))
    if retired_param_keys:
        raise AssertionError(f"retired strict-decoder state keys remain: {retired_param_keys}")
    required_state_prefixes = ("res_frame_head.", "allres_chi_head.")
    missing_required_state_prefixes = [
        prefix for prefix in required_state_prefixes if not any(key.startswith(prefix) for key in state_keys)
    ]
    if missing_required_state_prefixes:
        raise AssertionError(
            f"preserved fullres/all-residue parameter modules disappeared: {missing_required_state_prefixes}"
        )
    return {
        "strict_decoder_parameter_numel": sum(p.numel() for p in model.parameters()),
        "strict_decoder_state_dict_key_count": len(state_keys),
        "retired_output_fields": retired_output_fields,
        "retired_strict_decoder_state_keys": retired_param_keys,
        "preserved_output_fields": sorted(required_output_fields),
        "preserved_state_prefixes": list(required_state_prefixes),
    }


def audit_checkpoint_migration(seed: int) -> dict[str, object]:
    from multiflowdock.models.strict_se3_decoder import InterfacePreservingStrictSE3Decoder

    torch.manual_seed(seed)
    model = InterfacePreservingStrictSE3Decoder(
        hidden=128,
        max_interaction_types=8,
        prot_atom_feat_dim=5,
        allres_chi_k=4,
        decoder_hidden=512,
        rbf_n=16,
        lp_atom_topk=8,
        use_e3nn_tp=False,
    )
    current = {f"module.{key}": value.detach().clone() for key, value in model.state_dict().items()}
    current["module.strict_se3_decoder.lowrank_head.0.weight"] = torch.randn(5, 5)
    current["module.strict_se3_decoder.lowrank_vec_coeff.0.bias"] = torch.randn(3)

    cleaned, audit = audit_retired_lowrank_state_dict(model, current)
    model.load_state_dict(cleaned, strict=True)
    assert audit.partial and not audit.exact_resume_allowed
    assert not audit.optimizer_restored and not audit.scaler_restored
    assert audit.loaded_tensor_count == len(model.state_dict())
    assert len(audit.retired_weight_keys) == 2

    ema_current = {key: value.detach().clone() for key, value in current.items()}
    _, ema_audit = audit_retired_lowrank_state_dict(model, ema_current)
    assert ema_audit.loaded_tensor_count == len(model.state_dict())
    assert len(ema_audit.retired_weight_keys) == 2

    with tempfile.TemporaryDirectory(prefix="remove_lowrank_pt_fixture_") as tmp:
        fixture_path = Path(tmp) / "old_dynamic_fixture.pt"
        fixture_payload = {
            "checkpoint_format": "coflowdock_light_v1",
            "model": current,
            "model_ema": ema_current,
            "cfg": {
                "enable_lowrank_domain_motion_head": 1,
                "lowrank_domain_mix": 1.0,
                "w_lowrank_res_tr": 0.01,
            },
            "opt": {"state": {0: {"step": torch.tensor(17.0)}}, "param_groups": [{"params": [0]}]},
            "scaler": {"scale": 65536.0},
            "epoch": 7,
            "global_step": 1234,
            "optimizer_step": 411,
        }
        torch.save(fixture_payload, fixture_path)
        loaded_fixture = torch.load(fixture_path, map_location="cpu", weights_only=False)
        _, serialized_model_audit = audit_retired_lowrank_state_dict(model, loaded_fixture["model"])
        _, serialized_ema_audit = audit_retired_lowrank_state_dict(model, loaded_fixture["model_ema"])
        serialized_retired_cfg = find_retired_lowrank_config_keys(loaded_fixture["cfg"])
        serialized_checkpoint_contract = {
            "checkpoint_format": loaded_fixture["checkpoint_format"],
            "retired_cfg_keys": serialized_retired_cfg,
            "model_audit_status": serialized_model_audit.status,
            "model_ema_audit_status": serialized_ema_audit.status,
            "optimizer_present_but_policy": "FRESH_NOT_RESTORED",
            "scaler_present_but_policy": "FRESH_NOT_RESTORED",
            "counters_present_but_policy": "RESET_TO_ZERO",
            "exact_resume": "FORBIDDEN",
        }

    def must_fail(label: str, state: dict[str, object]) -> str:
        try:
            audit_retired_lowrank_state_dict(model, state)
        except RuntimeError as exc:
            return f"{label}:{type(exc).__name__}:{exc}"
        raise AssertionError(f"{label} unexpectedly passed")

    base = dict(current)
    first_key = next(iter(model.state_dict()))
    module_first_key = f"module.{first_key}"
    failures: list[str] = []
    bad_unexpected = dict(base)
    bad_unexpected["module.unrelated_old_head.weight"] = torch.randn(1)
    failures.append(must_fail("unrelated_unexpected", bad_unexpected))

    bad_ema_unexpected = dict(ema_current)
    bad_ema_unexpected["module.unrelated_ema_head.weight"] = torch.randn(1)
    failures.append(must_fail("ema_unrelated_unexpected", bad_ema_unexpected))

    bad_missing = dict(base)
    bad_missing.pop(module_first_key)
    failures.append(must_fail("unrelated_missing", bad_missing))

    bad_shape = dict(base)
    old_value = bad_shape[module_first_key]
    bad_shape[module_first_key] = torch.randn(*(tuple(old_value.shape) + (1,)))
    failures.append(must_fail("shape_mismatch", bad_shape))

    bad_nontensor = dict(base)
    bad_nontensor[module_first_key] = "not-a-tensor"
    failures.append(must_fail("nontensor", bad_nontensor))

    no_retired = {key: value for key, value in base.items() if "lowrank" not in key}
    failures.append(must_fail("migration_without_retired_prefix", no_retired))

    cfg_keys = find_retired_lowrank_config_keys(
        {"enable_lowrank_domain_motion_head": 1, "w_lowrank_res_tr": 0.1, "lr": 1e-4}
    )
    assert cfg_keys == ["enable_lowrank_domain_motion_head", "w_lowrank_res_tr"]
    return {
        "audit": audit.to_dict(),
        "ema_audit": ema_audit.to_dict(),
        "ema_policy": "AUDITED_NOT_RESTORED_FRESH_FROM_MIGRATED_MODEL_IF_ENABLED",
        "serialized_checkpoint_contract": serialized_checkpoint_contract,
        "negative_cases": failures,
        "retired_cfg_keys": cfg_keys,
    }


def _load_launcher_module():
    script = ROOT / "scripts/train_se3torsion_fm.py"
    spec = importlib.util.spec_from_file_location("remove_lowrank_launcher_contract", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_retired_config_contract() -> dict[str, object]:
    module = _load_launcher_module()
    parser = module.build_argparser()
    failures: list[str] = []

    try:
        module._expand_config_argv(parser, ["--lowrank-domain-mix", "1"])
    except ValueError as exc:
        failures.append(f"retired_cli:{exc}")
    else:
        raise AssertionError("retired CLI key unexpectedly accepted")

    with tempfile.TemporaryDirectory(prefix="remove_lowrank_cfg_") as tmp:
        tmp_path = Path(tmp)
        old_cfg = tmp_path / "old.yaml"
        old_cfg.write_text("enable_lowrank_domain_motion_head: 1\noutdir: /tmp/x\n", encoding="utf-8")
        try:
            module._expand_config_argv(parser, ["--config", str(old_cfg)])
        except ValueError as exc:
            failures.append(f"retired_yaml_without_mode:{exc}")
        else:
            raise AssertionError("retired YAML key unexpectedly accepted without migration mode")

        migration_cfg = tmp_path / "migration.yaml"
        migration_cfg.write_text(
            "resume_retired_feature_migration: 1\n"
            "enable_lowrank_domain_motion_head: 1\n"
            "lowrank_domain_mix: 0.5\n"
            "resume: /tmp/old.pt\n"
            "outdir: /tmp/x\n",
            encoding="utf-8",
        )
        expanded, _, warnings = module._expand_config_argv(parser, ["--config", str(migration_cfg)])
        expanded_text = " ".join(expanded)
        if "enable-lowrank" in expanded_text or "lowrank-domain-mix" in expanded_text or "lowrank_domain_mix" in expanded_text:
            raise AssertionError(f"retired semantics leaked into effective argv: {expanded_text}")
        if len([w for w in warnings if "RETIRED_CONFIG_KEY" in w]) != 2:
            raise AssertionError(f"retired config keys not fully reported: {warnings}")

    for path in sorted((ROOT / "configs").glob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        found = sorted(key for key in RETIRED_LOW_RANK_CONFIG_KEYS if re.search(rf"(?m)^\s*{re.escape(key)}\s*:", text))
        if found:
            raise AssertionError(f"active config {path.name} retains retired keys: {found}")
    return {"negative_cases": failures, "migration_warnings": warnings, "migration_effective_argv": expanded}


def audit_preserved_runtime_contract() -> dict[str, object]:
    field_path = ROOT / "multiflowdock/models/se3torsion_field.py"
    decoder_path = ROOT / "multiflowdock/models/strict_se3_decoder.py"
    trainer_path = ROOT / "multiflowdock/train/trainer_se3torsion_fm.py"
    field_text = field_path.read_text(encoding="utf-8")
    decoder_text = decoder_path.read_text(encoding="utf-8")
    trainer_text = trainer_path.read_text(encoding="utf-8")

    required_source_contracts = {
        "dynamic_p_anchor_output": (field_text, '"p_anchor": out.p_anchor'),
        "dynamic_anchor_route_bias": (field_text, "static_anchor_route_bias"),
        "decoder_p_anchor_consumer": (decoder_text, "p_anchor = backbone_out.p_anchor"),
        "fullres_translation_loss_consumer": (trainer_text, 'getattr(preds, "res_tr_update", None)'),
        "fullres_rotation_loss_consumer": (trainer_text, 'getattr(preds, "res_rot_update", None)'),
        "allres_chi_loss_consumer": (trainer_text, 'getattr(preds, "res_chi_update_all", None)'),
        "dynamic_anchor_calibration": (trainer_text, "_static_dynamic_anchor_agreement_metrics"),
    }
    missing = [name for name, (text, token) in required_source_contracts.items() if token not in text]
    if missing:
        raise AssertionError(f"preserved runtime contract disappeared: {missing}")
    return {name: "PRESENT" for name in required_source_contracts}


def audit_pt_contract() -> dict[str, object]:
    data_roots = [ROOT / "multiflowdock/data", ROOT / "scripts"]
    retired_data_refs: list[str] = []
    preserved_counts = {"target_res_tr_by_res": 0, "target_res_rot_by_res": 0}
    for root in data_roots:
        for path in sorted(root.rglob("*.py")):
            if path.name == "train_se3torsion_fm.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for key in preserved_counts:
                preserved_counts[key] += text.count(key)
            for line_no, line in enumerate(text.splitlines(), start=1):
                if TOKEN_RE.search(line):
                    retired_data_refs.append(f"{path.relative_to(ROOT)}:{line_no}:{line.strip()}")
    # The current trainer remains a consumer of the preserved full-residue targets.
    trainer_text = (ROOT / "multiflowdock/train/trainer_se3torsion_fm.py").read_text(encoding="utf-8")
    for key in preserved_counts:
        preserved_counts[key] += trainer_text.count(key)
        if preserved_counts[key] <= 0:
            raise AssertionError(f"preserved PT field disappeared: {key}")
    if retired_data_refs:
        raise AssertionError("independent retired PT/data path remains:\n" + "\n".join(retired_data_refs[:50]))
    return {
        "preserved_field_reference_counts": preserved_counts,
        "independent_retired_data_refs": retired_data_refs,
        "pt_rebuild_required_only_for_removal": False,
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report = {
        "manifest_id": manifest["manifest_id"],
        "active_tree": audit_active_tree(),
        "model_contract": audit_model_and_output_contract(),
        "checkpoint_migration": audit_checkpoint_migration(int(manifest["checkpoint_migration_fixture"]["seed"])),
        "retired_config": audit_retired_config_contract(),
        "preserved_runtime_contract": audit_preserved_runtime_contract(),
        "pt_contract": audit_pt_contract(),
        "status": "PASS",
    }
    print(json.dumps(report, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()

