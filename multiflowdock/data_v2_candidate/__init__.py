"""Explicit opt-in candidate infrastructure for the CoFlowDock Data V2 workstream.

This package is intentionally isolated from the legacy/default training path.
It owns only data discovery, provenance, artifact publication, strict loading,
and generic collation. It does not define ligand torsion chemistry, protein
motion targets, model architecture, losses, checkpoint promotion, or V2
production readiness.
"""

from .contracts import ArtifactRegistry, ArtifactSpec, ArtifactVisibility
from .identity import (
    artifact_uid,
    build_uid,
    sample_uid,
    source_snapshot_uid,
)
from .loader import StrictV2Loader

__all__ = [
    "ArtifactRegistry",
    "ArtifactSpec",
    "ArtifactVisibility",
    "StrictV2Loader",
    "artifact_uid",
    "build_uid",
    "sample_uid",
    "source_snapshot_uid",
]

