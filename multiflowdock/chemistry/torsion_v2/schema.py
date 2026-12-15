from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


TORSION_V2_SCHEMA_VERSION = "coflowdock_ligand_torsion_v2_schema_v1"
TORSION_V2_PROTOCOL_VERSION = "coflowdock_ligand_torsion_v2_protocol_v3"
ROTOR_GRAPH_SEPARATION_POLICY = (
    "candidate_bond_must_disconnect_selected_heavy_fragment"
)
ANGLE_CONVENTION = "rdkit_signed_dihedral_positive_increment"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_array(value: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(tuple(arr.shape)).encode("ascii"))
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


@dataclass(frozen=True)
class TorsionV2Protocol:
    version: str = TORSION_V2_PROTOCOL_VERSION
    rdkit_version: str = "AUTO_RUNTIME"
    rotor_candidate: str = "rdkit_strict_post_9096_source_smarts"
    rotor_rule_signature: str = "AUTO_FROM_RULE"
    rotor_graph_separation_policy: str = ROTOR_GRAPH_SEPARATION_POLICY
    fragment_policy: str = "single_heavy_fragment_required"
    root_policy: str = "largest_rigid_fragment_then_canonical_rank"
    quad_policy: str = "topology_heavy_neighbor_canonical_rank"
    action_order_policy: str = "depth_then_oriented_bond"
    hydrogen_policy: str = "heavy_only_action_topology"
    angle_convention: str = ANGLE_CONVENTION
    application_semantics: str = (
        "positive_angle_rotates_group_about_oriented_axis"
    )
    centroid_policy: str = "preserve_heavy_centroid"
    canonical_seed_hydrogen_mode: str = "temporary_add_hs"
    strict_validation: bool = True

    def payload(self) -> dict[str, Any]:
        return asdict(self)

    def signature(self) -> str:
        return sha256_json(self.payload())


@dataclass(frozen=True)
class HeavyIdentity:
    identity_uid: str
    mapping_uid: str
    canonical_smiles: str
    atom_order_uid: str
    source_atom_count: int
    heavy_atom_count: int
    explicit_h_count: int
    canonical_to_source: tuple[int, ...]
    source_to_canonical_heavy: tuple[int, ...]
    fragment_count: int
    selected_fragment_canonical_atoms: tuple[int, ...]
    formal_charge: int
    stereo_status: str
    rdkit_version: str

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TorsionAction:
    action_index: int
    fragment_id: int
    root_atom: int
    oriented_bond: tuple[int, int]
    rotating_group: tuple[int, ...]
    quad: tuple[int, int, int, int]
    axis_sign: int
    parent_index: int
    depth: int
    apply_order: int
    chemistry_class: str
    topology_valid: bool
    topology_reasons: tuple[str, ...] = field(default_factory=tuple)
    action_uid: str = ""

    def uid_payload(
        self,
        *,
        identity_uid: str,
        mapping_uid: str,
        protocol_version: str,
        protocol_signature: str,
    ) -> dict[str, Any]:
        return {
            "identity_uid": identity_uid,
            "mapping_uid": mapping_uid,
            "protocol_version": protocol_version,
            "protocol_signature": protocol_signature,
            "fragment_id": int(self.fragment_id),
            "root_atom": int(self.root_atom),
            "oriented_bond": [int(x) for x in self.oriented_bond],
            "rotating_group": [int(x) for x in self.rotating_group],
            "quad": [int(x) for x in self.quad],
            "axis_sign": int(self.axis_sign),
            "parent_index": int(self.parent_index),
            "depth": int(self.depth),
            "apply_order": int(self.apply_order),
            "angle_convention": ANGLE_CONVENTION,
        }

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TorsionTopology:
    schema_version: str
    protocol: TorsionV2Protocol
    identity: HeavyIdentity
    actions: tuple[TorsionAction, ...]
    topology_uid: str
    public_rdkit_strict_count: int
    public_rdkit_strict_linkages_count: int
    candidate_bond_count: int
    candidate_count_matches_public_strict: bool
    action_valid_mask: tuple[bool, ...]
    validation_counters: Mapping[str, int]

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol": self.protocol.payload(),
            "protocol_signature": self.protocol.signature(),
            "identity": self.identity.payload(),
            "actions": [a.payload() for a in self.actions],
            "topology_uid": self.topology_uid,
            "public_rdkit_strict_count": self.public_rdkit_strict_count,
            "public_rdkit_strict_linkages_count": self.public_rdkit_strict_linkages_count,
            "candidate_bond_count": self.candidate_bond_count,
            "candidate_count_matches_public_strict": self.candidate_count_matches_public_strict,
            "action_valid_mask": list(self.action_valid_mask),
            "validation_counters": dict(self.validation_counters),
        }

    def tensor_payload(self) -> dict[str, Any]:
        groups: list[int] = []
        offsets = [0]
        for action in self.actions:
            groups.extend(int(x) for x in action.rotating_group)
            offsets.append(len(groups))
        return {
            "torsion_v2_schema_version": self.schema_version,
            "torsion_v2_protocol_version": self.protocol.version,
            "torsion_v2_protocol_signature": self.protocol.signature(),
            "torsion_v2_topology_uid": self.topology_uid,
            "torsion_v2_identity_uid": self.identity.identity_uid,
            "torsion_v2_mapping_uid": self.identity.mapping_uid,
            "torsion_v2_atom_count": int(self.identity.heavy_atom_count),
            "torsion_v2_fragment_id": np.asarray([a.fragment_id for a in self.actions], dtype=np.int64),
            "torsion_v2_root_atom": np.asarray([a.root_atom for a in self.actions], dtype=np.int64),
            "torsion_v2_rotatable_bonds": np.asarray([a.oriented_bond for a in self.actions], dtype=np.int64).reshape(-1, 2),
            "torsion_v2_group_offsets": np.asarray(offsets, dtype=np.int64),
            "torsion_v2_group_indices": np.asarray(groups, dtype=np.int64),
            "torsion_v2_dihedral_quads": np.asarray([a.quad for a in self.actions], dtype=np.int64).reshape(-1, 4),
            "torsion_v2_parent_index": np.asarray([a.parent_index for a in self.actions], dtype=np.int64),
            "torsion_v2_depth": np.asarray([a.depth for a in self.actions], dtype=np.int64),
            "torsion_v2_apply_order": np.asarray([a.apply_order for a in self.actions], dtype=np.int64),
            "torsion_v2_axis_sign": np.asarray([a.axis_sign for a in self.actions], dtype=np.int8),
            "torsion_v2_action_valid_mask": np.asarray(self.action_valid_mask, dtype=np.bool_),
            "torsion_v2_action_uid": [a.action_uid for a in self.actions],
        }


def build_action_uid(
    action: TorsionAction,
    *,
    identity_uid: str,
    mapping_uid: str,
    protocol: TorsionV2Protocol,
) -> str:
    return sha256_json(
        action.uid_payload(
            identity_uid=identity_uid,
            mapping_uid=mapping_uid,
            protocol_version=protocol.version,
            protocol_signature=protocol.signature(),
        )
    )


def build_topology_uid(
    *, identity: HeavyIdentity, protocol: TorsionV2Protocol, actions: Sequence[TorsionAction]
) -> str:
    return sha256_json(
        {
            "schema_version": TORSION_V2_SCHEMA_VERSION,
            "identity_uid": identity.identity_uid,
            "mapping_uid": identity.mapping_uid,
            "protocol_signature": protocol.signature(),
            "action_uids": [str(a.action_uid) for a in actions],
        }
    )


def build_action_uid_from_components(
    *,
    identity_uid: str,
    mapping_uid: str,
    protocol_version: str,
    protocol_signature: str,
    fragment_id: int,
    root_atom: int,
    oriented_bond: Sequence[int],
    rotating_group: Sequence[int],
    quad: Sequence[int],
    axis_sign: int,
    parent_index: int,
    depth: int,
    apply_order: int,
) -> str:
    """Recompute an action UID from a serialized tensor payload."""
    return sha256_json(
        {
            "identity_uid": str(identity_uid),
            "mapping_uid": str(mapping_uid),
            "protocol_version": str(protocol_version),
            "protocol_signature": str(protocol_signature),
            "fragment_id": int(fragment_id),
            "root_atom": int(root_atom),
            "oriented_bond": [int(x) for x in oriented_bond],
            "rotating_group": [int(x) for x in rotating_group],
            "quad": [int(x) for x in quad],
            "axis_sign": int(axis_sign),
            "parent_index": int(parent_index),
            "depth": int(depth),
            "apply_order": int(apply_order),
            "angle_convention": ANGLE_CONVENTION,
        }
    )


def build_topology_uid_from_components(
    *,
    schema_version: str,
    identity_uid: str,
    mapping_uid: str,
    protocol_signature: str,
    action_uids: Sequence[str],
) -> str:
    """Recompute a topology UID without trusting serialized UID fields."""
    return sha256_json(
        {
            "schema_version": str(schema_version),
            "identity_uid": str(identity_uid),
            "mapping_uid": str(mapping_uid),
            "protocol_signature": str(protocol_signature),
            "action_uids": [str(x) for x in action_uids],
        }
    )
