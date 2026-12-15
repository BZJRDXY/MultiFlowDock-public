from __future__ import annotations

"""Strict, loss-only contracts for apo-aligned holo endpoints.

The collator must never infer endpoint validity from coordinate magnitude. A
coordinate tensor is accepted only when its source field is present, its schema
or cache metadata proves that it is in the apo-aligned holo frame, its size
matches the graph, and the explicitly valid coordinates are finite.

These helpers are intentionally data-only. Holo endpoint tensors are consumed
by the Static Trunk loss after forward; they are never fed into Static Trunk
candidate construction, routing, or recycling.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from multiflowdock.data_v2.contracts import PT_V2_CONTRACT


V05_SCHEMA_PREFIXES = ("coflowdock_pt_v05_",)
V04_SCHEMA_PREFIXES = (
    "coflow_alignment_sidecar_",
    "coflow_bridge_sidecar_",
    "coflow_decoy_template_",
)


@dataclass(frozen=True)
class StaticLigandEndpointSelection:
    position: torch.Tensor
    atom_valid: torch.Tensor
    complex_valid: bool
    frame_contract_valid: bool
    source_id: int
    source: str
    schema: str
    reason: str


@dataclass(frozen=True)
class StaticResidueEndpointSelection:
    position: torch.Tensor
    residue_valid: torch.Tensor
    complex_valid: bool
    frame_contract_valid: bool
    source_id: int
    source: str
    schema: str
    reason: str


def _as_exact_position(value: Any, n_item: int) -> torch.Tensor | None:
    if value is None:
        return None
    try:
        pos = torch.as_tensor(value, dtype=torch.float32)
    except Exception:
        return None
    if pos.ndim != 2 or tuple(pos.shape) != (int(n_item), 3):
        return None
    return pos.contiguous()


def _as_exact_mask(value: Any, n_item: int) -> torch.Tensor | None:
    if value is None:
        return None
    try:
        mask = torch.as_tensor(value, dtype=torch.bool).view(-1)
    except Exception:
        return None
    if int(mask.numel()) != int(n_item):
        return None
    return mask.contiguous()


def _schema_has_prefix(schema: str, prefixes: tuple[str, ...]) -> bool:
    text = str(schema or "").strip()
    return bool(text) and any(text.startswith(prefix) for prefix in prefixes)


def _accepted_alignment_schema(graph: Mapping[str, Any]) -> tuple[bool, str, int, str]:
    """Return accepted schema metadata for apo-aligned residue endpoints."""
    if "sidecar_pt_v2_endpoint_contract" in graph:
        valid, schema = _pt_v2_endpoint_provenance(graph)
        return valid, schema, 4 if valid else 0, "pt_v2_apo_alignment" if valid else "invalid"
    v05_schema = str(graph.get("sidecar_v05_schema_version", "") or "").strip()
    if _schema_has_prefix(v05_schema, V05_SCHEMA_PREFIXES):
        return True, v05_schema, 1, "coflow_v05_apo_alignment"
    v04_schema = str(graph.get("sidecar_schema", "") or "").strip()
    if _schema_has_prefix(v04_schema, V04_SCHEMA_PREFIXES):
        return True, v04_schema, 2, "coflow_v04_apo_alignment"
    return False, v05_schema or v04_schema, 0, "invalid"


def _pt_v2_endpoint_provenance(graph: Mapping[str, Any]) -> tuple[bool, str]:
    """PT V2 is admitted by the strict loader, not by a fabricated V1 schema.

    Keep identity/order and TARGET-only gauge evidence in the loss adapter.
    Coordinate shape, explicit validity and finiteness are checked separately.
    """
    schema = str(graph.get("sidecar_pt_v2_endpoint_contract", ""))
    valid = (
        schema == PT_V2_CONTRACT
        and graph.get("alignment_visibility") == "TARGET_ONLY_ALIGNMENT_GAUGE"
    )
    for input_key, target_key in (
        ("ligand_identity_uid", "target_ligand_identity_uid"),
        ("ligand_atom_order_uid", "target_ligand_atom_order_uid"),
    ):
        identity = graph.get(input_key)
        valid = valid and isinstance(identity, str) and bool(identity) and identity == graph.get(target_key)
    return bool(valid), schema


def _verified_crystal_apo_contract(meta: Mapping[str, Any]) -> bool:
    prepared = bool(meta.get("coflow_legacy_inputs_prepared", False))
    ligand_path = str(meta.get("input_ligand_sdf", "") or "")
    return prepared and Path(ligand_path).name == "coflow_ligand_holo_apo.sdf"


def _finish_ligand(
    pos: torch.Tensor | None,
    *,
    n_atom: int,
    source_id: int,
    source: str,
    schema: str,
    frame_contract_valid: bool,
    reason: str,
) -> StaticLigandEndpointSelection:
    if pos is None:
        return StaticLigandEndpointSelection(
            position=torch.zeros((int(n_atom), 3), dtype=torch.float32),
            atom_valid=torch.zeros((int(n_atom),), dtype=torch.bool),
            complex_valid=False,
            frame_contract_valid=False,
            source_id=0,
            source="invalid",
            schema=str(schema or ""),
            reason=reason,
        )
    finite = torch.isfinite(pos).all(dim=-1)
    complete = bool(int(finite.numel()) == int(n_atom) and bool(finite.all().item()))
    # Sanitize invalid values so a malformed cache row cannot create NaNs
    # before the explicit validity mask is applied by the loss.
    safe_pos = torch.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
    valid = bool(complete and frame_contract_valid)
    return StaticLigandEndpointSelection(
        position=safe_pos,
        atom_valid=(finite if valid else torch.zeros_like(finite)),
        complex_valid=valid,
        frame_contract_valid=bool(frame_contract_valid and complete),
        source_id=int(source_id if valid else 0),
        source=str(source if valid else "invalid"),
        schema=str(schema or ""),
        reason="ok" if valid else ("nonfinite_or_partial_endpoint" if not complete else reason),
    )


def select_static_ligand_endpoint(
    graph: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    n_atom: int,
) -> StaticLigandEndpointSelection:
    """Select one verified apo-aligned holo ligand endpoint for a complex.

    Priority:
      1. Strict PT V2 canonical target with explicit identity/order/gauge proof.
      2. CoFlowDock PT v0.5 endpoint with an accepted v0.5 schema.
      3. Legacy CoFlow alignment/bridge endpoint with an accepted schema.
      4. ``lig_atom_pos_crystal`` only when cache metadata explicitly proves
         that it was written from ``coflow_ligand_holo_apo.sdf``.

    A present-but-invalid higher-priority endpoint fails closed instead of
    silently changing target semantics by falling through to another source.
    Coordinate magnitude is never used as a validity signal; an all-zero but
    explicitly verified endpoint remains valid.
    """

    n_atom = int(n_atom)
    if "sidecar_pt_v2_endpoint_contract" in graph:
        verified, schema = _pt_v2_endpoint_provenance(graph)
        mask = _as_exact_mask(graph.get("target_lig_atom_valid"), n_atom)
        verified = verified and mask is not None and bool(mask.all())
        return _finish_ligand(
            _as_exact_position(graph.get("target_lig_atom_pos_holo_apo"), n_atom),
            n_atom=n_atom, source_id=4, source="pt_v2_apo_aligned_holo",
            schema=schema, frame_contract_valid=verified,
            reason="invalid_pt_v2_endpoint_shape_or_provenance",
        )
    v05_schema = str(graph.get("sidecar_v05_schema_version", "") or "").strip()
    v05_raw_present = "sidecar_target_lig_holo_pos_apo" in graph
    if v05_raw_present:
        if not _schema_has_prefix(v05_schema, V05_SCHEMA_PREFIXES):
            return _finish_ligand(
                None,
                n_atom=n_atom,
                source_id=0,
                source="invalid",
                schema=v05_schema,
                frame_contract_valid=False,
                reason=f"unverified_v05_schema:{v05_schema or 'missing'}",
            )
        pos = _as_exact_position(graph.get("sidecar_target_lig_holo_pos_apo"), n_atom)
        return _finish_ligand(
            pos,
            n_atom=n_atom,
            source_id=1,
            source="coflow_v05_apo_aligned_holo",
            schema=v05_schema,
            frame_contract_valid=True,
            reason="invalid_v05_shape",
        )

    v04_schema = str(graph.get("sidecar_schema", "") or "").strip()
    v04_raw_present = "sidecar_ligand_holo_pos_apo" in graph
    if v04_raw_present:
        if not _schema_has_prefix(v04_schema, V04_SCHEMA_PREFIXES):
            return _finish_ligand(
                None,
                n_atom=n_atom,
                source_id=0,
                source="invalid",
                schema=v04_schema,
                frame_contract_valid=False,
                reason=f"unverified_v04_schema:{v04_schema or 'missing'}",
            )
        pos = _as_exact_position(graph.get("sidecar_ligand_holo_pos_apo"), n_atom)
        return _finish_ligand(
            pos,
            n_atom=n_atom,
            source_id=2,
            source="coflow_v04_apo_aligned_holo",
            schema=v04_schema,
            frame_contract_valid=True,
            reason="invalid_v04_shape",
        )

    if _verified_crystal_apo_contract(meta):
        pos = _as_exact_position(graph.get("lig_atom_pos_crystal"), n_atom)
        return _finish_ligand(
            pos,
            n_atom=n_atom,
            source_id=3,
            source="verified_crystal_apo_aligned_holo",
            schema="meta:coflow_legacy_inputs_prepared+coflow_ligand_holo_apo.sdf",
            frame_contract_valid=True,
            reason="invalid_verified_crystal_shape",
        )

    reasons = ["missing_v05_endpoint", "missing_v04_endpoint"]
    if not _verified_crystal_apo_contract(meta):
        reasons.append("unverified_crystal_frame")
    return _finish_ligand(
        None,
        n_atom=n_atom,
        source_id=0,
        source="invalid",
        schema=v05_schema or v04_schema,
        frame_contract_valid=False,
        reason=";".join(reasons),
    )


def select_static_residue_endpoint(
    graph: Mapping[str, Any],
    *,
    n_res: int,
) -> StaticResidueEndpointSelection:
    """Select the verified holo-residue endpoint in the apo reference frame.

    Partial residue mappings are expected and retained through an explicit
    residue-valid mask. The complex frame contract is valid only when an
    accepted alignment schema, exact coordinate/mask shapes, at least one valid
    residue, and finite coordinates for every marked-valid residue are present.
    """

    n_res = int(n_res)
    schema_ok, schema, source_id, source = _accepted_alignment_schema(graph)
    if "sidecar_pt_v2_endpoint_contract" in graph:
        pos = _as_exact_position(graph.get("target_res_frame_t"), n_res)
        valid_mask = _as_exact_mask(graph.get("target_res_frame_valid"), n_res)
    else:
        pos = _as_exact_position(graph.get("sidecar_holo_res_pos_aligned"), n_res)
        valid_mask = _as_exact_mask(graph.get("sidecar_holo_res_valid"), n_res)
    if not schema_ok:
        reason = f"unverified_residue_alignment_schema:{schema or 'missing'}"
    elif pos is None:
        reason = "invalid_holo_res_position_shape"
    elif valid_mask is None:
        reason = "invalid_holo_res_valid_shape"
    else:
        reason = "ok"

    if pos is None or valid_mask is None:
        return StaticResidueEndpointSelection(
            position=torch.zeros((n_res, 3), dtype=torch.float32),
            residue_valid=torch.zeros((n_res,), dtype=torch.bool),
            complex_valid=False,
            frame_contract_valid=False,
            source_id=0,
            source="invalid",
            schema=schema,
            reason=reason,
        )

    finite = torch.isfinite(pos).all(dim=-1)
    invalid_marked = valid_mask & ~finite
    safe_valid = valid_mask & finite
    has_valid = bool(safe_valid.any().item())
    frame_valid = bool(schema_ok and not bool(invalid_marked.any().item()) and has_valid)
    safe_pos = torch.nan_to_num(pos, nan=0.0, posinf=0.0, neginf=0.0)
    if not frame_valid:
        safe_valid = torch.zeros_like(safe_valid)
        source_id = 0
        source = "invalid"
        if bool(invalid_marked.any().item()):
            reason = "nonfinite_marked_valid_holo_residue"
        elif not has_valid:
            reason = "no_valid_holo_residue"
    return StaticResidueEndpointSelection(
        position=safe_pos,
        residue_valid=safe_valid,
        complex_valid=frame_valid,
        frame_contract_valid=frame_valid,
        source_id=int(source_id),
        source=source,
        schema=schema,
        reason=reason,
    )
