#!/usr/bin/env python3
from __future__ import annotations

"""Read-only real-checkpoint V6B-E17 -> V6C migration/CUDA forward gate."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.static_trunk_v5_audit_utils import (
    V6_ARCHITECTURE_ID,
    V6C_ARCHITECTURE_ID,
    checkpoint_architecture,
    checkpoint_static_state,
    static_trunk_from_checkpoint_cfg,
)


def _fixture(
    *,
    device: torch.device,
    ligand_dim: int,
    protein_dim: int,
    esm_dim: int,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(20260809)
    atom_n, residue_n = 6, 128
    ligand_edges = torch.tensor(
        [[i, i + 1] for i in range(atom_n - 1)]
        + [[i + 1, i] for i in range(atom_n - 1)],
        device=device,
        dtype=torch.long,
    ).T.contiguous()
    residue_edges = torch.tensor(
        [[i, i + 1] for i in range(residue_n - 1)]
        + [[i + 1, i] for i in range(residue_n - 1)],
        device=device,
        dtype=torch.long,
    ).T.contiguous()
    return {
        "lig_atom_feat": torch.randn(atom_n, ligand_dim, device=device),
        "lig_atom_pos_seed": torch.randn(atom_n, 3, device=device),
        "lig_bond_edge_index": ligand_edges,
        "atom_batch": torch.zeros(atom_n, device=device, dtype=torch.long),
        "n_atom": torch.tensor([atom_n], device=device, dtype=torch.long),
        "prot_res_feat": torch.randn(residue_n, protein_dim, device=device),
        "prot_res_pos": torch.randn(residue_n, 3, device=device),
        "res_batch": torch.zeros(residue_n, device=device, dtype=torch.long),
        "prot_res_edge_index": residue_edges,
        "sidecar_esm_res_emb": torch.randn(residue_n, esm_dim, device=device),
        "rotatable_bonds": torch.tensor(
            [[0, 1], [3, 4]], device=device, dtype=torch.long
        ),
    }


def _input_dim(state: dict[str, torch.Tensor], key: str) -> int:
    value = state.get(key)
    if not torch.is_tensor(value) or value.ndim != 2:
        raise RuntimeError(f"SOURCE_INPUT_WEIGHT_MISSING_OR_INVALID:{key}")
    return int(value.shape[1])


def _source_input_dims(state: dict[str, torch.Tensor]) -> dict[str, int]:
    """Resolve input widths from the actual Static Trunk module layout."""
    return {
        "ligand_dim": _input_dim(state, "ligand_input.weight"),
        "protein_dim": _input_dim(state, "protein_input.weight"),
        "esm_dim": _input_dim(state, "esm_input.0.weight"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    args_path = checkpoint_path.parent / "args.json"
    if not checkpoint_path.is_file() or not args_path.is_file():
        raise FileNotFoundError(
            f"checkpoint={checkpoint_path} args={args_path}"
        )
    checkpoint, source_state = checkpoint_static_state(checkpoint_path)
    source_architecture = checkpoint_architecture(checkpoint)
    if source_architecture != V6_ARCHITECTURE_ID:
        raise RuntimeError(
            "REAL_MIGRATION_SOURCE_ARCHITECTURE_MISMATCH:"
            f"expected={V6_ARCHITECTURE_ID}:actual={source_architecture}"
        )

    source_args = json.loads(args_path.read_text(encoding="utf-8"))
    target_cfg = dict(source_args)
    target_cfg.update(
        {
            "static_architecture_id": V6C_ARCHITECTURE_ID,
            "static_workspace8_enabled": True,
            "static_workspace8_stage": "A1",
            "static_workspace8_threshold_logit": 0.0,
            "static_trunk_pair_hidden": 160,
            "static_trunk_max_refined_edges": 768,
        }
    )
    model = static_trunk_from_checkpoint_cfg({"cfg": target_cfg})
    incompatible = model.load_state_dict(source_state, strict=False)
    missing = sorted(str(key) for key in incompatible.missing_keys)
    unexpected = sorted(str(key) for key in incompatible.unexpected_keys)
    expected_missing_prefix = "workspace8_pair_head."
    disallowed_missing = [
        key for key in missing if not key.startswith(expected_missing_prefix)
    ]
    if unexpected or disallowed_missing or not missing:
        raise RuntimeError(
            "REAL_E17_TO_V6C_STATE_MIGRATION_FAILED:"
            f"unexpected={unexpected[:20]}:missing={missing[:20]}:"
            f"disallowed_missing={disallowed_missing[:20]}"
        )

    loaded_state = model.state_dict()
    mismatched = [
        key
        for key, value in source_state.items()
        if key not in loaded_state
        or tuple(loaded_state[key].shape) != tuple(value.shape)
        or not torch.equal(loaded_state[key].detach().cpu(), value.detach().cpu())
    ]
    if mismatched:
        raise RuntimeError(
            f"REAL_E17_REUSED_TENSOR_MISMATCH:{mismatched[:20]}"
        )
    source_numel = sum(int(value.numel()) for value in source_state.values())
    reused_numel = sum(int(source_state[key].numel()) for key in source_state if key in loaded_state)
    reuse_ratio = float(reused_numel / max(source_numel, 1))
    if abs(reuse_ratio - 1.0) > 1e-12:
        raise RuntimeError(f"REAL_E17_REUSE_RATIO_NOT_ONE:{reuse_ratio}")
    head_params = sum(
        int(parameter.numel()) for parameter in model.workspace8_pair_head.parameters()
    )
    if head_params != 13_281:
        raise RuntimeError(f"WORKSPACE8_HEAD_PARAMETER_MISMATCH:{head_params}")

    optimizer = checkpoint.get("opt")
    optimizer_groups = optimizer.get("param_groups", []) if isinstance(optimizer, dict) else []
    has_parameter_names = any(
        isinstance(group, dict) and bool(group.get("param_names"))
        for group in optimizer_groups
    )
    if has_parameter_names:
        raise RuntimeError(
            "SOURCE_OPTIMIZER_UNEXPECTEDLY_HAS_NAME_BOUND_MAPPING; "
            "re-audit migration policy before training"
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model = model.to(device).eval()
    fixture = _fixture(device=device, **_source_input_dims(source_state))
    forward = {}
    with torch.no_grad():
        for stage in ("A1", "B_PROBATION"):
            output = model(
                **fixture,
                workspace8_stage=stage,
                workspace8_threshold_logit=0.0,
            )
            if not bool(torch.isfinite(output.workspace8_pair_logits).all().item()):
                raise RuntimeError(f"REAL_MIGRATION_NONFINITE_WORKSPACE8_LOGIT:{stage}")
            if not bool(output.workspace8_pair_candidate_valid.all().item()):
                raise RuntimeError(f"REAL_MIGRATION_INVALID_STRUCTURAL_CANDIDATE:{stage}")
            workspace_mask = output.selected_pair_workspace8_mask
            takeover_expected = stage == "B_PROBATION"
            if bool(workspace_mask.any().item()) != takeover_expected:
                raise RuntimeError(f"REAL_MIGRATION_TAKEOVER_MISMATCH:{stage}")
            if int(output.edge_lig_index.numel()) > 768:
                raise RuntimeError(f"REAL_MIGRATION_CAP_VIOLATION:{stage}")
            forward[stage] = {
                "workspace_pair_n": int(output.workspace8_pair_logits.numel()),
                "selected_pair_n": int(output.edge_lig_index.numel()),
                "selected_residue_n": int(torch.unique(output.edge_res_index).numel()),
                "takeover": takeover_expected,
            }

    report = {
        "status": "REAL_E17_TO_V6C_MIGRATION_CUDA_FORWARD_PASS",
        "checkpoint": str(checkpoint_path),
        "source_architecture": source_architecture,
        "target_architecture": V6C_ARCHITECTURE_ID,
        "source_static_tensor_n": len(source_state),
        "new_missing_keys": missing,
        "unexpected_keys": unexpected,
        "reused_numel": reused_numel,
        "source_numel": source_numel,
        "reuse_ratio": reuse_ratio,
        "workspace8_head_parameter_n": head_params,
        "source_optimizer_group_n": len(optimizer_groups),
        "source_optimizer_has_param_names": has_parameter_names,
        "optimizer_policy": "fresh_for_one_shot_v6b_to_v6c_migration",
        "device": str(device),
        "forward": forward,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
