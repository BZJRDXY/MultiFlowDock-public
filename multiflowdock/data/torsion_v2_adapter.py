"""Minimal adapters for attaching opt-in torsion V2 payloads.

This module deliberately does not define a general Data-V2 registry, publisher,
loader, collate framework, sample UID, or INPUT/TARGET ownership model.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Protocol, Sequence, runtime_checkable

import numpy as np
import torch

from multiflowdock.chemistry.torsion_v2.schema import (
    TORSION_V2_PROTOCOL_VERSION,
    TORSION_V2_SCHEMA_VERSION,
    build_action_uid_from_components,
    build_topology_uid_from_components,
)


@runtime_checkable
class TorsionV2SampleLike(Protocol):
    """Synthetic interface expected from the future generic V2 loader."""

    def __getitem__(self, key: str) -> Any: ...


TORSION_V2_REQUIRED_KEYS = (
    "torsion_v2_schema_version",
    "torsion_v2_protocol_version",
    "torsion_v2_protocol_signature",
    "torsion_v2_topology_uid",
    "torsion_v2_identity_uid",
    "torsion_v2_mapping_uid",
    "torsion_v2_atom_count",
    "torsion_v2_fragment_id",
    "torsion_v2_root_atom",
    "torsion_v2_rotatable_bonds",
    "torsion_v2_group_offsets",
    "torsion_v2_group_indices",
    "torsion_v2_dihedral_quads",
    "torsion_v2_parent_index",
    "torsion_v2_depth",
    "torsion_v2_apply_order",
    "torsion_v2_axis_sign",
    "torsion_v2_action_valid_mask",
    "torsion_v2_action_uid",
)


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())


def validate_torsion_v2_payload(
    payload: Mapping[str, Any],
    *,
    expected_identity_uid: str | None = None,
    expected_mapping_uid: str | None = None,
    expected_protocol_signature: str | None = None,
) -> None:
    missing = [key for key in TORSION_V2_REQUIRED_KEYS if key not in payload]
    if missing:
        raise KeyError(f"torsion V2 payload missing keys: {missing}")
    bonds = np.asarray(payload["torsion_v2_rotatable_bonds"], dtype=np.int64).reshape(-1, 2)
    quads = np.asarray(payload["torsion_v2_dihedral_quads"], dtype=np.int64).reshape(-1, 4)
    offsets = np.asarray(payload["torsion_v2_group_offsets"], dtype=np.int64).reshape(-1)
    indices = np.asarray(payload["torsion_v2_group_indices"], dtype=np.int64).reshape(-1)
    atom_count = int(payload["torsion_v2_atom_count"])
    T = len(bonds)
    if str(payload["torsion_v2_schema_version"]) != TORSION_V2_SCHEMA_VERSION:
        raise ValueError("torsion V2 schema version mismatch")
    if str(payload["torsion_v2_protocol_version"]) != TORSION_V2_PROTOCOL_VERSION:
        raise ValueError("torsion V2 protocol version mismatch")
    protocol_signature = str(payload["torsion_v2_protocol_signature"])
    identity_uid = str(payload["torsion_v2_identity_uid"])
    mapping_uid = str(payload["torsion_v2_mapping_uid"])
    if not _is_sha256(protocol_signature):
        raise ValueError("torsion V2 protocol signature is not sha256")
    if not _is_sha256(identity_uid) or not _is_sha256(mapping_uid):
        raise ValueError("torsion V2 identity/mapping UID is not sha256")
    if expected_identity_uid is not None and identity_uid != str(expected_identity_uid):
        raise ValueError("torsion V2 identity UID does not match the loaded ligand identity")
    if expected_mapping_uid is not None and mapping_uid != str(expected_mapping_uid):
        raise ValueError("torsion V2 mapping UID does not match the loaded atom mapping")
    if (
        expected_protocol_signature is not None
        and protocol_signature != str(expected_protocol_signature)
    ):
        raise ValueError("torsion V2 protocol signature mismatch")
    if atom_count <= 0:
        raise ValueError("torsion V2 atom_count must be positive")
    if len(quads) != T or len(offsets) != T + 1:
        raise ValueError("torsion V2 payload action dimensions disagree")
    if len(offsets) and (int(offsets[0]) != 0 or int(offsets[-1]) != len(indices) or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("torsion V2 group offsets are invalid")
    for key in ("torsion_v2_parent_index", "torsion_v2_depth", "torsion_v2_apply_order", "torsion_v2_axis_sign", "torsion_v2_action_valid_mask"):
        if len(np.asarray(payload[key]).reshape(-1)) != T:
            raise ValueError(f"torsion V2 payload {key} length disagrees with T={T}")
    fragment_id = np.asarray(payload["torsion_v2_fragment_id"], dtype=np.int64).reshape(-1)
    root_atom = np.asarray(payload["torsion_v2_root_atom"], dtype=np.int64).reshape(-1)
    if len(fragment_id) != T or len(root_atom) != T:
        raise ValueError("torsion V2 fragment/root length disagrees with action count")
    if np.any(fragment_id < 0) or np.any((root_atom < 0) | (root_atom >= atom_count)):
        raise ValueError("torsion V2 fragment/root values are invalid")
    if T and (
        np.any(bonds < 0)
        or np.any(bonds >= atom_count)
        or np.any(bonds[:, 0] == bonds[:, 1])
    ):
        raise ValueError("torsion V2 axis bond indices are invalid")
    if len(indices) and (np.any(indices < 0) or np.any(indices >= atom_count)):
        raise ValueError("torsion V2 rotating-group atom index is out of bounds")
    valid_mask = np.asarray(payload["torsion_v2_action_valid_mask"], dtype=bool).reshape(-1)
    group_sizes = offsets[1:] - offsets[:-1]
    if np.any(valid_mask & (group_sizes <= 0)):
        raise ValueError("torsion V2 valid action has an empty rotating group")
    if T and np.any(valid_mask & (np.min(quads, axis=1) < 0)):
        raise ValueError("torsion V2 valid action has an invalid quad")
    axis_sign = np.asarray(payload["torsion_v2_axis_sign"], dtype=np.int64).reshape(-1)
    if np.any(~np.isin(axis_sign, (-1, 1))):
        raise ValueError("torsion V2 axis_sign must be -1 or +1")
    apply_order = np.asarray(payload["torsion_v2_apply_order"], dtype=np.int64).reshape(-1)
    if sorted(apply_order.tolist()) != list(range(T)):
        raise ValueError("torsion V2 apply_order must be a permutation of [0,T)")
    parent = np.asarray(payload["torsion_v2_parent_index"], dtype=np.int64).reshape(-1)
    if np.any((parent < -1) | (parent >= T)) or np.any(parent == np.arange(T, dtype=np.int64)):
        raise ValueError("torsion V2 parent_index is invalid")
    depth = np.asarray(payload["torsion_v2_depth"], dtype=np.int64).reshape(-1)
    if np.any(depth < 0):
        raise ValueError("torsion V2 depth must be non-negative")
    groups: list[set[int]] = []
    for action_index in range(T):
        start, stop = int(offsets[action_index]), int(offsets[action_index + 1])
        group_values = [int(x) for x in indices[start:stop]]
        if len(group_values) != len(set(group_values)):
            raise ValueError("torsion V2 rotating group contains duplicate atoms")
        group = set(group_values)
        groups.append(group)
        a, b = (int(x) for x in bonds[action_index])
        if valid_mask[action_index] and (a in group or b not in group):
            raise ValueError("torsion V2 axis/group orientation contract is invalid")
        quad = [int(x) for x in quads[action_index]]
        if valid_mask[action_index]:
            if (
                len(set(quad)) != 4
                or min(quad) < 0
                or max(quad) >= atom_count
                or quad[1:3] != [a, b]
                or quad[0] in group
                or quad[3] not in group
            ):
                raise ValueError("torsion V2 valid action has an invalid oriented quad")
        p = int(parent[action_index])
        if p < 0:
            if int(depth[action_index]) != 0:
                raise ValueError("torsion V2 root action depth must be zero")
        else:
            if int(depth[action_index]) != int(depth[p]) + 1:
                raise ValueError("torsion V2 parent/depth contract is invalid")
            if not group < groups[p]:
                raise ValueError("torsion V2 child rotating group must be a strict parent subset")
    for i, left in enumerate(groups):
        for right in groups[i + 1 :]:
            intersection = left & right
            if intersection and not (left <= right or right <= left):
                raise ValueError("torsion V2 rotating groups are not laminar")
    for action_index, p in enumerate(parent.tolist()):
        if p >= 0 and int(apply_order[p]) >= int(apply_order[action_index]):
            raise ValueError("torsion V2 apply order must place parent before child")
    action_uids = [str(x) for x in payload["torsion_v2_action_uid"]]
    if len(action_uids) != T:
        raise ValueError("torsion V2 action UID length disagrees")
    if any(not uid for uid in action_uids) or len(set(action_uids)) != len(action_uids):
        raise ValueError("torsion V2 action UIDs must be non-empty and unique")
    for action_index, actual_uid in enumerate(action_uids):
        start, stop = int(offsets[action_index]), int(offsets[action_index + 1])
        expected_uid = build_action_uid_from_components(
            identity_uid=identity_uid,
            mapping_uid=mapping_uid,
            protocol_version=str(payload["torsion_v2_protocol_version"]),
            protocol_signature=protocol_signature,
            fragment_id=int(fragment_id[action_index]),
            root_atom=int(root_atom[action_index]),
            oriented_bond=bonds[action_index],
            rotating_group=indices[start:stop],
            quad=quads[action_index],
            axis_sign=int(axis_sign[action_index]),
            parent_index=int(parent[action_index]),
            depth=int(depth[action_index]),
            apply_order=int(apply_order[action_index]),
        )
        if actual_uid != expected_uid:
            raise ValueError(f"torsion V2 action UID mismatch at action={action_index}")
    expected_topology_uid = build_topology_uid_from_components(
        schema_version=str(payload["torsion_v2_schema_version"]),
        identity_uid=identity_uid,
        mapping_uid=mapping_uid,
        protocol_signature=protocol_signature,
        action_uids=action_uids,
    )
    if str(payload["torsion_v2_topology_uid"]) != expected_topology_uid:
        raise ValueError("torsion V2 topology UID mismatch")


def load_torsion_v2_payload(
    path: str | Path,
    *,
    expected_identity_uid: str | None = None,
    expected_mapping_uid: str | None = None,
    expected_protocol_signature: str | None = None,
    allow_trusted_pt_pickle: bool = False,
) -> dict[str, Any]:
    """Load a dedicated candidate sidecar. Source graph/PT is never rewritten."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as handle:
            payload = {key: handle[key] for key in handle.files}
    else:
        if not allow_trusted_pt_pickle:
            raise ValueError(
                "torsion V2 .pt loading requires allow_trusted_pt_pickle=True; "
                "prefer the allow_pickle=False NPZ artifact in strict data paths"
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError("torsion V2 sidecar must contain a mapping")
    payload = dict(payload)
    validate_torsion_v2_payload(
        payload,
        expected_identity_uid=expected_identity_uid,
        expected_mapping_uid=expected_mapping_uid,
        expected_protocol_signature=expected_protocol_signature,
    )
    return payload


def attach_torsion_v2_payload_copy(sample: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy with a namespaced payload; legacy fields remain untouched."""
    validate_torsion_v2_payload(payload)
    result = deepcopy(dict(sample))
    if "torsion_v2" in result:
        raise KeyError("sample already contains torsion_v2")
    result["torsion_v2"] = deepcopy(dict(payload))
    return result


def _to_tensor(value: Any, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype)


def collate_torsion_v2_payloads(
    payloads: Sequence[Mapping[str, Any]],
    *,
    atom_offsets: Sequence[int],
) -> dict[str, Any]:
    """Torsion-specific collation stub for a future generic collate owner.

    ``atom_offsets`` must be supplied by the generic collator. This function
    owns only the torsion-specific index offset and action/group bookkeeping.
    """
    if len(payloads) != len(atom_offsets):
        raise ValueError("payload and atom_offsets lengths differ")
    for payload in payloads:
        validate_torsion_v2_payload(payload)
    bonds_rows: list[torch.Tensor] = []
    quads_rows: list[torch.Tensor] = []
    group_indices_rows: list[torch.Tensor] = []
    group_tid_rows: list[torch.Tensor] = []
    batch_rows: list[torch.Tensor] = []
    parent_rows: list[torch.Tensor] = []
    depth_rows: list[torch.Tensor] = []
    order_rows: list[torch.Tensor] = []
    axis_rows: list[torch.Tensor] = []
    valid_rows: list[torch.Tensor] = []
    action_uids: list[str] = []
    topology_uids: list[str] = []
    identity_uids: list[str] = []
    mapping_uids: list[str] = []
    protocol_signatures: list[str] = []
    action_offsets = [0]
    action_base = 0
    for batch_id, (payload, atom_offset) in enumerate(zip(payloads, atom_offsets)):
        bonds = _to_tensor(payload["torsion_v2_rotatable_bonds"], torch.long).reshape(-1, 2)
        quads = _to_tensor(payload["torsion_v2_dihedral_quads"], torch.long).reshape(-1, 4)
        offsets = _to_tensor(payload["torsion_v2_group_offsets"], torch.long).reshape(-1)
        indices = _to_tensor(payload["torsion_v2_group_indices"], torch.long).reshape(-1)
        T = int(bonds.shape[0])
        bonds_rows.append(bonds + int(atom_offset))
        quads_global = quads.clone()
        quads_global[quads_global >= 0] += int(atom_offset)
        quads_rows.append(quads_global)
        if T:
            sizes = offsets[1:] - offsets[:-1]
            local_tid = torch.repeat_interleave(torch.arange(T, dtype=torch.long), sizes)
            group_tid_rows.append(local_tid + int(action_base))
            group_indices_rows.append(indices + int(atom_offset))
            batch_rows.append(torch.full((T,), int(batch_id), dtype=torch.long))
        parent = _to_tensor(payload["torsion_v2_parent_index"], torch.long).reshape(-1)
        parent_rows.append(torch.where(parent >= 0, parent + int(action_base), parent))
        depth_rows.append(_to_tensor(payload["torsion_v2_depth"], torch.long).reshape(-1))
        order_rows.append(
            _to_tensor(payload["torsion_v2_apply_order"], torch.long).reshape(-1)
            + int(action_base)
        )
        axis_rows.append(_to_tensor(payload["torsion_v2_axis_sign"], torch.int8).reshape(-1))
        valid_rows.append(_to_tensor(payload["torsion_v2_action_valid_mask"], torch.bool).reshape(-1))
        action_uids.extend(str(x) for x in payload["torsion_v2_action_uid"])
        topology_uids.append(str(payload["torsion_v2_topology_uid"]))
        identity_uids.append(str(payload["torsion_v2_identity_uid"]))
        mapping_uids.append(str(payload["torsion_v2_mapping_uid"]))
        protocol_signatures.append(str(payload["torsion_v2_protocol_signature"]))
        action_base += T
        action_offsets.append(action_base)

    def cat(rows: list[torch.Tensor], shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.cat(rows, dim=0) if rows else torch.empty(shape, dtype=dtype)

    return {
        "torsion_v2_rotatable_bonds": cat(bonds_rows, (0, 2), torch.long),
        "torsion_v2_dihedral_quads": cat(quads_rows, (0, 4), torch.long),
        "torsion_v2_group_tid": cat(group_tid_rows, (0,), torch.long),
        "torsion_v2_group_indices": cat(group_indices_rows, (0,), torch.long),
        "torsion_v2_action_batch": cat(batch_rows, (0,), torch.long),
        "torsion_v2_parent_index": cat(parent_rows, (0,), torch.long),
        "torsion_v2_depth": cat(depth_rows, (0,), torch.long),
        "torsion_v2_apply_order": cat(order_rows, (0,), torch.long),
        "torsion_v2_axis_sign": cat(axis_rows, (0,), torch.int8),
        "torsion_v2_action_valid_mask": cat(valid_rows, (0,), torch.bool),
        "torsion_v2_action_uid": action_uids,
        "torsion_v2_topology_uid_by_sample": topology_uids,
        "torsion_v2_identity_uid_by_sample": identity_uids,
        "torsion_v2_mapping_uid_by_sample": mapping_uids,
        "torsion_v2_protocol_signature_by_sample": protocol_signatures,
        "torsion_v2_action_offsets": torch.as_tensor(action_offsets, dtype=torch.long),
    }

