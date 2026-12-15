"""Versioned ligand torsion V2 identity, action and replay components.

Legacy/default PT paths remain unchanged. PT V2 callers opt in explicitly and
must carry the frozen schema/protocol payload and UIDs.
"""

from .identity import canonical_heavy_identity
from .schema import (
    ANGLE_CONVENTION,
    ROTOR_GRAPH_SEPARATION_POLICY,
    TORSION_V2_PROTOCOL_VERSION,
    TORSION_V2_SCHEMA_VERSION,
    HeavyIdentity,
    TorsionAction,
    TorsionTopology,
    TorsionV2Protocol,
)
from .topology import build_torsion_v2_topology


def __getattr__(name: str):
    """Load geometry validators only when they are actually requested.

    The RAW -> AIDocking V2 stage needs RDKit/Gemmi but must not acquire a
    PyTorch dependency merely because Python initializes this package.  The
    validators intentionally remain part of the public API; their heavier
    geometry dependencies are imported at the PT-building/validation boundary.
    """

    if name in {
        "validate_conformer_geometry",
        "validate_torsion_topology_strict",
    }:
        from . import validator

        return getattr(validator, name)
    raise AttributeError(name)

__all__ = [
    "ANGLE_CONVENTION",
    "ROTOR_GRAPH_SEPARATION_POLICY",
    "TORSION_V2_PROTOCOL_VERSION",
    "TORSION_V2_SCHEMA_VERSION",
    "HeavyIdentity",
    "TorsionAction",
    "TorsionTopology",
    "TorsionV2Protocol",
    "canonical_heavy_identity",
    "build_torsion_v2_topology",
    "validate_conformer_geometry",
    "validate_torsion_topology_strict",
]
