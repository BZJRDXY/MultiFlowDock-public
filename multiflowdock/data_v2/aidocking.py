from __future__ import annotations

import json
import math
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from enum import Enum
import importlib
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from rdkit import Chem

from multiflowdock.chemistry.torsion_v2.identity import (
    heavy_identity_in_source_order,
)
from multiflowdock.data_v2_candidate.discovery import (
    CandidateRecord,
    DockingCapability,
    DatasetKind,
    DiscoveryReason,
    get_dataset_adapter,
    iter_candidate_records,
)
from multiflowdock.data_v2_candidate.identity import (
    artifact_uid,
    build_uid,
    canonical_json_bytes,
    runtime_versions,
    sample_uid,
    sha256_bytes,
    sha256_file,
    source_snapshot_uid,
)
from multiflowdock.data_v2_candidate.selection import load_fixed_sample_manifest

from .contracts import (
    AIDOCKING_V2_CONTRACT,
    require_manifest_keys,
    resolved_within,
    safe_raw_sample_component,
)
from .protein_components import ProteinComponentPolicy, normalize_protein_component


class LigandDecisionStatus(str, Enum):
    RAW_PRESERVED_STRICT_VALID = "RAW_PRESERVED_STRICT_VALID"
    CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED = (
        "CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED"
    )
    CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED = (
        "CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED"
    )


_PUBLISHABLE_LIGAND_DECISIONS = frozenset(item.value for item in LigandDecisionStatus)
AIDOCKING_LIGAND_ADMISSION_CONTRACT = (
    "coflowdock-aidocking-ligand-admission-v2-strict-single-heavy-fragment"
)
AIDOCKING_EXECUTION_SUPERVISOR_CONTRACT = (
    "coflowdock-aidocking-bounded-worker-supervisor-v2"
)
AIDOCKING_EXECUTION_SUPERVISOR_LEGACY_CONTRACTS = {
    "coflowdock-aidocking-bounded-worker-supervisor-v1",
}


class IdentitySdfSerializationRoundtripUnsupported(ValueError):
    """The admitted identity cannot survive the production SDF codec exactly."""


@dataclass(frozen=True)
class AuthorityRecord:
    raw_sample_id: str = ""
    component_identity: str = ""
    identity_sdf: str = ""
    raw_ligand_sdf: str = ""
    apo_pdb: str = ""
    holo_pdb: str = ""
    ligand_target_sdf: str = ""
    authority: str = ""
    authority_decision_status: str = ""
    authority_evidence_uid: str = ""
    entry_id: str = ""
    entity_id: str = ""
    asym_id: str = ""
    comp_id: str = ""
    entry_mmcif: str = ""
    ccd_cif: str = ""
    raw_to_ccd_mapping_uid: str = ""
    artifact_to_raw_atom_json: str = ""
    artifact_to_raw_mapping_uid: str = ""
    authority_manifest_sha256: str = ""
    ligand_decision_status: str = (
        LigandDecisionStatus.CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED.value
    )


def _expected_authority_evidence_uid(
    record: AuthorityRecord,
    *,
    resolved_paths: Mapping[str, str],
) -> str:
    """Bind a recovered-ligand decision to its exact source evidence.

    This is a tamper-evidence contract, not a claim that the scientific
    identity decision is correct.  The upstream authority compiler remains
    responsible for producing only reviewed PASS rows.
    """

    return sha256_bytes(
        canonical_json_bytes(
            {
                "protocol": "ligand-authority-evidence-v2",
                "raw_sample_id": record.raw_sample_id,
                "component_identity": record.component_identity,
                "authority": record.authority,
                "authority_decision_status": record.authority_decision_status,
                "ligand_decision_status": record.ligand_decision_status,
                "entry_id": record.entry_id,
                "entity_id": record.entity_id,
                "asym_id": record.asym_id,
                "comp_id": record.comp_id,
                "raw_to_ccd_mapping_uid": record.raw_to_ccd_mapping_uid,
                "artifact_to_raw_atom_json": record.artifact_to_raw_atom_json,
                "artifact_to_raw_mapping_uid": record.artifact_to_raw_mapping_uid,
                "source_sha256": {
                    field: sha256_file(Path(resolved_paths[field]))
                    for field in sorted(resolved_paths)
                },
            }
        )
    )


def _artifact_to_raw_mapping_uid(
    raw_sample_id: str,
    artifact_to_raw_atom: Sequence[int],
) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "protocol": "aidocking-artifact-to-raw-atom-map-v1",
                "raw_sample_id": str(raw_sample_id),
                "artifact_to_raw_atom": [int(value) for value in artifact_to_raw_atom],
            }
        )
    )


def load_authority_manifest(path: str | Path | None) -> dict[str, AuthorityRecord]:
    if path is None or not str(path).strip():
        return {}
    p = Path(path).expanduser().resolve()
    rows: dict[str, AuthorityRecord] = {}
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        required = {
            "raw_sample_id",
            "component_identity",
            "identity_sdf",
            "raw_ligand_sdf",
            "ligand_target_sdf",
            "authority",
            "authority_decision_status",
            "authority_evidence_uid",
            "entry_id",
            "entity_id",
            "asym_id",
            "comp_id",
            "entry_mmcif",
            "ccd_cif",
            "raw_to_ccd_mapping_uid",
            "artifact_to_raw_atom_json",
            "artifact_to_raw_mapping_uid",
        }
        missing = sorted(required - set(obj))
        if missing:
            raise ValueError(f"authority manifest line={line_no} missing={missing}")
        rec_values = {
            key: str(obj.get(key, ""))
            for key in AuthorityRecord.__dataclass_fields__
        }
        rec_values["authority_manifest_sha256"] = ""
        rec_values["ligand_decision_status"] = str(
            obj.get(
                "ligand_decision_status",
                LigandDecisionStatus.CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED.value,
            )
        )
        rec = AuthorityRecord(**rec_values)
        if not rec.raw_sample_id.strip() or not rec.component_identity.strip():
            raise ValueError(
                f"authority manifest line={line_no} has empty sample/component identity"
            )
        if not rec.authority.strip():
            raise ValueError(f"authority manifest line={line_no} has empty authority")
        if rec.authority_decision_status != "PASS":
            raise ValueError(
                f"authority manifest line={line_no} decision is not PASS"
            )
        if rec.ligand_decision_status not in {
            LigandDecisionStatus.CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED.value,
            LigandDecisionStatus.CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED.value,
        }:
            raise ValueError(
                f"authority manifest line={line_no} invalid ligand_decision_status="
                f"{rec.ligand_decision_status!r}"
            )
        for field in (
            "authority_evidence_uid",
            "raw_to_ccd_mapping_uid",
            "artifact_to_raw_mapping_uid",
        ):
            value = str(getattr(rec, field)).lower()
            if len(value) != 64 or any(
                c not in "0123456789abcdef" for c in value
            ):
                raise ValueError(
                    f"authority manifest line={line_no} invalid {field}"
                )
        try:
            artifact_to_raw = [
                int(value) for value in json.loads(rec.artifact_to_raw_atom_json)
            ]
        except Exception as exc:
            raise ValueError(
                f"authority manifest line={line_no} invalid artifact_to_raw_atom_json"
            ) from exc
        if len(set(artifact_to_raw)) != len(artifact_to_raw) or any(
            value < 0 for value in artifact_to_raw
        ):
            raise ValueError(
                f"authority manifest line={line_no} artifact-to-RAW map is not injective"
            )
        expected_mapping_uid = _artifact_to_raw_mapping_uid(
            rec.raw_sample_id,
            artifact_to_raw,
        )
        if rec.artifact_to_raw_mapping_uid != expected_mapping_uid:
            raise ValueError(
                f"authority manifest line={line_no} artifact-to-RAW mapping UID mismatch"
            )
        if rec.raw_sample_id in rows:
            raise ValueError(f"duplicate authority raw_sample_id={rec.raw_sample_id}")
        resolved_paths: dict[str, str] = {}
        for field in (
            "identity_sdf",
            "raw_ligand_sdf",
            "apo_pdb",
            "holo_pdb",
            "ligand_target_sdf",
            "entry_mmcif",
            "ccd_cif",
        ):
            if not str(getattr(rec, field)).strip():
                if field in {"apo_pdb", "holo_pdb"}:
                    continue
                raise ValueError(
                    f"authority manifest line={line_no} has empty {field}"
                )
            source_path = Path(getattr(rec, field)).expanduser()
            if not source_path.is_absolute():
                source_path = (p.parent / source_path).resolve()
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            resolved_paths[field] = str(source_path)
        values = {
            field: str(getattr(rec, field))
            for field in AuthorityRecord.__dataclass_fields__
            if field != "authority_manifest_sha256"
        }
        values.update(resolved_paths)
        values["authority_manifest_sha256"] = sha256_file(p)
        resolved_record = AuthorityRecord(**values)
        expected_evidence_uid = _expected_authority_evidence_uid(
            resolved_record,
            resolved_paths=resolved_paths,
        )
        if resolved_record.authority_evidence_uid != expected_evidence_uid:
            raise ValueError(
                "authority manifest evidence UID mismatch "
                f"line={line_no} expected={expected_evidence_uid} "
                f"actual={resolved_record.authority_evidence_uid}"
            )
        rows[rec.raw_sample_id] = resolved_record
    return rows


def read_admitted_ligand_identity(path: Path):
    """Read the exact heavy-atom identity admitted by the V2 publisher.

    Production selection and publication must call this same function.  A
    strict-valid SDF is not sufficient on its own: the current production
    policy admits exactly one connected heavy-atom component.
    """

    mol = _read_first_sdf_molecule(path)
    if mol is None:
        raise ValueError(f"STRICT_IDENTITY_PARSE_FAILED:{path}")
    heavy, identity = heavy_identity_in_source_order(mol)
    if int(identity.graph_identity.fragment_count) != 1:
        raise ValueError(
            "MULTI_FRAGMENT_LIGAND_REQUIRES_EXPLICIT_V2_COMPONENT_POLICY:"
            f"{path}:fragment_count={identity.graph_identity.fragment_count}"
        )
    heavy.RemoveAllConformers()
    return heavy, identity


# Private compatibility alias retained for existing imports/tests.
_read_identity = read_admitted_ligand_identity


def read_admitted_ligand_pair(
    identity_path: Path,
    target_path: Path,
    *,
    bind_target_coordinates_to_identity: bool = False,
):
    """Validate the build-visible identity/target pair with one shared gate.

    ``bind_target_coordinates_to_identity`` is reserved for artifacts emitted
    by this publisher.  Their target SDF is a coordinate carrier, while the
    paired identity SDF is the chemistry authority.  The binding still requires
    exact ordered non-stereo chemistry before copying target coordinates onto
    the identity graph.  RAW/authority admission must leave this disabled.
    """

    identity_source = identity_path.expanduser().resolve()
    target_source = target_path.expanduser().resolve()
    if identity_source == target_source:
        # RAW-preserved ligands use one SDF as both the accepted chemistry and
        # experimental-coordinate authority.  Parse it exactly once and derive
        # the conformer-free identity plus conformer-bearing target from that
        # one admitted molecule.  Parsing an ambiguous-stereo mol block twice
        # can otherwise produce two RDKit perceptions for what is contractually
        # one source artifact.
        target_mol = _read_single_sdf_molecule(target_source)
        if target_mol is None or target_mol.GetNumConformers() != 1:
            raise ValueError("LIGAND_HOLO_TARGET_PARSE_OR_CONFORMER_FAILED")
        target_heavy, target_identity = heavy_identity_in_source_order(target_mol)
        identity_mol = Chem.Mol(target_heavy)
        identity_mol.RemoveAllConformers()
        identity = target_identity
    else:
        identity_mol, identity = read_admitted_ligand_identity(identity_source)
        target_mol = _read_single_sdf_molecule(target_source)
        if target_mol is None or target_mol.GetNumConformers() != 1:
            raise ValueError("LIGAND_HOLO_TARGET_PARSE_OR_CONFORMER_FAILED")
        target_heavy, target_identity = heavy_identity_in_source_order(target_mol)
    if int(target_identity.graph_identity.fragment_count) != 1:
        raise ValueError(
            "MULTI_FRAGMENT_LIGAND_REQUIRES_EXPLICIT_V2_COMPONENT_POLICY:"
            f"{target_source}:fragment_count="
            f"{target_identity.graph_identity.fragment_count}"
        )
    if target_heavy.GetNumConformers() != 1:
        raise ValueError("LIGAND_HOLO_TARGET_CONFORMER_MISSING")
    if bind_target_coordinates_to_identity:
        target_heavy = _bind_target_coordinates_to_identity_graph(
            identity_mol=identity_mol,
            target_mol=target_heavy,
        )
        target_identity = identity
    else:
        if (
            target_identity.graph_identity.identity_uid
            != identity.graph_identity.identity_uid
        ):
            raise ValueError("IDENTITY_TARGET_CHEMISTRY_UID_MISMATCH")
        if (
            target_identity.artifact_atom_order_uid
            != identity.artifact_atom_order_uid
        ):
            raise ValueError("IDENTITY_TARGET_PHYSICAL_ATOM_ORDER_MISMATCH")
    if identity_mol.GetNumAtoms() != target_heavy.GetNumAtoms():
        raise ValueError("IDENTITY_TARGET_HEAVY_ATOM_COUNT_MISMATCH")
    conformer = target_heavy.GetConformer()
    for atom_index in range(target_heavy.GetNumAtoms()):
        point = conformer.GetAtomPosition(atom_index)
        if not all(
            math.isfinite(value)
            for value in (float(point.x), float(point.y), float(point.z))
        ):
            raise ValueError(
                f"LIGAND_HOLO_TARGET_NONFINITE_COORDINATE:atom={atom_index}"
            )
    return identity_mol, identity, target_heavy, target_identity




def validate_aidocking_atom_mapping_provenance(
    provenance: Mapping[str, Any],
    *,
    identity_atom_count: int,
    target_atom_count: int,
) -> dict[str, Any]:
    """Validate published AIDocking source/raw/artifact atom mappings.

    AIDocking mappings describe how admitted source/raw atoms were projected
    into the published heavy-atom artifacts. They are intentionally distinct
    from the later AIDocking-artifact <-> PT-canonical mapping.
    """

    def _ints(key: str) -> list[int]:
        value = provenance.get(key)
        if not isinstance(value, list):
            raise ValueError(f"AIDOCKING_MAPPING_FIELD_MISSING:{key}")
        try:
            return [int(x) for x in value]
        except Exception as exc:
            raise ValueError(f"AIDOCKING_MAPPING_FIELD_NONINTEGER:{key}") from exc

    def _partial_inverse(
        *,
        label: str,
        artifact_to_source: list[int],
        source_to_artifact: list[int],
        artifact_count: int,
    ) -> dict[str, int]:
        if len(artifact_to_source) != int(artifact_count):
            raise ValueError(
                f"AIDOCKING_MAPPING_ARTIFACT_LENGTH:{label}:"
                f"actual={len(artifact_to_source)}:expected={artifact_count}"
            )
        if len(set(artifact_to_source)) != len(artifact_to_source):
            raise ValueError(f"AIDOCKING_MAPPING_ARTIFACT_NOT_UNIQUE:{label}")
        if artifact_to_source and (
            min(artifact_to_source) < 0
            or max(artifact_to_source) >= len(source_to_artifact)
        ):
            raise ValueError(f"AIDOCKING_MAPPING_ARTIFACT_RANGE:{label}")
        for source_index, artifact_index in enumerate(source_to_artifact):
            if artifact_index < -1 or artifact_index >= artifact_count:
                raise ValueError(f"AIDOCKING_MAPPING_INVERSE_RANGE:{label}")
            if artifact_index >= 0 and artifact_to_source[artifact_index] != source_index:
                raise ValueError(f"AIDOCKING_MAPPING_INVERSE_CLOSURE:{label}")
        for artifact_index, source_index in enumerate(artifact_to_source):
            if source_to_artifact[source_index] != artifact_index:
                raise ValueError(f"AIDOCKING_MAPPING_FORWARD_CLOSURE:{label}")
        return {
            "artifact_count": int(artifact_count),
            "source_count": int(len(source_to_artifact)),
            "retained_source_count": int(
                sum(1 for value in source_to_artifact if value >= 0)
            ),
            "dropped_source_count": int(
                sum(1 for value in source_to_artifact if value < 0)
            ),
        }

    identity_artifact_to_source = _ints("identity_artifact_to_source_atom")
    identity_source_to_artifact = _ints("identity_source_to_artifact_atom")
    target_artifact_to_source = _ints("target_artifact_to_source_atom")
    target_source_to_artifact = _ints("target_source_to_artifact_atom")
    identity_artifact_to_raw = _ints("identity_artifact_to_raw_atom")
    identity_raw_to_artifact = _ints("identity_raw_to_artifact_atom")
    target_artifact_to_raw = _ints("target_artifact_to_raw_atom")
    target_raw_to_artifact = _ints("target_raw_to_artifact_atom")
    identity_to_target = _ints("identity_to_target_atom_map")

    if int(identity_atom_count) != int(target_atom_count):
        raise ValueError("AIDOCKING_MAPPING_IDENTITY_TARGET_ATOM_COUNT_MISMATCH")
    identity_source = _partial_inverse(
        label="identity_source",
        artifact_to_source=identity_artifact_to_source,
        source_to_artifact=identity_source_to_artifact,
        artifact_count=identity_atom_count,
    )
    target_source = _partial_inverse(
        label="target_source",
        artifact_to_source=target_artifact_to_source,
        source_to_artifact=target_source_to_artifact,
        artifact_count=target_atom_count,
    )
    identity_raw = _partial_inverse(
        label="identity_raw",
        artifact_to_source=identity_artifact_to_raw,
        source_to_artifact=identity_raw_to_artifact,
        artifact_count=identity_atom_count,
    )
    target_raw = _partial_inverse(
        label="target_raw",
        artifact_to_source=target_artifact_to_raw,
        source_to_artifact=target_raw_to_artifact,
        artifact_count=target_atom_count,
    )
    if len(identity_to_target) != int(identity_atom_count):
        raise ValueError("AIDOCKING_MAPPING_IDENTITY_TARGET_LENGTH")
    if sorted(identity_to_target) != list(range(int(target_atom_count))):
        raise ValueError("AIDOCKING_MAPPING_IDENTITY_TARGET_NOT_BIJECTION")
    # Published manifest-6 target coordinates are serialized in identity artifact
    # order.  A non-identity permutation here would contradict the current
    # artifact semantics even if it happened to remain a mathematical bijection.
    if identity_to_target != list(range(int(identity_atom_count))):
        raise ValueError("AIDOCKING_MAPPING_IDENTITY_TARGET_ORDER_MISMATCH")

    raw_id = str(provenance.get("raw_sample_id", ""))
    raw_mapping_uid = str(provenance.get("artifact_to_raw_mapping_uid", ""))
    expected_raw_uid = _artifact_to_raw_mapping_uid(
        raw_id,
        identity_artifact_to_raw,
    )
    if raw_mapping_uid != expected_raw_uid:
        raise ValueError("AIDOCKING_MAPPING_RAW_UID_MISMATCH")
    if identity_artifact_to_raw != target_artifact_to_raw:
        raise ValueError("AIDOCKING_MAPPING_IDENTITY_TARGET_RAW_ORDER_MISMATCH")

    return {
        "status": "PASS",
        "identity_source": identity_source,
        "target_source": target_source,
        "identity_raw": identity_raw,
        "target_raw": target_raw,
        "identity_to_target_bijection": True,
        "artifact_to_raw_mapping_uid": raw_mapping_uid,
    }

def _ordered_nonstereo_chemistry_payload(mol: Chem.Mol) -> dict[str, Any]:
    atoms = [
        {
            "atomic_number": int(atom.GetAtomicNum()),
            "isotope": int(atom.GetIsotope()),
            "formal_charge": int(atom.GetFormalCharge()),
            "aromatic": bool(atom.GetIsAromatic()),
        }
        for atom in mol.GetAtoms()
    ]
    bonds = [
        {
            "begin": min(int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())),
            "end": max(int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())),
            "type": str(bond.GetBondType()),
            "aromatic": bool(bond.GetIsAromatic()),
            "conjugated": bool(bond.GetIsConjugated()),
        }
        for bond in mol.GetBonds()
    ]
    bonds.sort(key=lambda row: (row["begin"], row["end"], row["type"]))
    return {"atoms": atoms, "bonds": bonds}


def _bind_target_coordinates_to_identity_graph(
    *,
    identity_mol: Chem.Mol,
    target_mol: Chem.Mol,
) -> Chem.Mol:
    """Use published target XYZ without treating it as chemistry authority."""

    if target_mol.GetNumConformers() != 1:
        raise ValueError("LIGAND_HOLO_TARGET_CONFORMER_MISSING")
    if identity_mol.GetNumAtoms() != target_mol.GetNumAtoms():
        raise ValueError("IDENTITY_TARGET_HEAVY_ATOM_COUNT_MISMATCH")
    if _ordered_nonstereo_chemistry_payload(
        identity_mol
    ) != _ordered_nonstereo_chemistry_payload(target_mol):
        raise ValueError("IDENTITY_TARGET_NONSTEREO_CHEMISTRY_MISMATCH")

    bound = Chem.Mol(identity_mol)
    bound.RemoveAllConformers()
    source_conformer = target_mol.GetConformer()
    conformer = Chem.Conformer(bound.GetNumAtoms())
    conformer.Set3D(bool(source_conformer.Is3D()))
    for atom_index in range(bound.GetNumAtoms()):
        conformer.SetAtomPosition(
            atom_index,
            source_conformer.GetAtomPosition(atom_index),
        )
    bound.AddConformer(conformer, assignId=True)
    return bound


def _identity_sdf_bytes(mol: Chem.Mol) -> bytes:
    work = Chem.Mol(mol)
    work.RemoveAllConformers()
    payload = (Chem.MolToMolBlock(work) + "\n$$$$\n").encode("utf-8")
    try:
        # Supplying payload prevents recursion through the default writer.
        validate_identity_sdf_serialization_roundtrip(work, serialized_payload=payload)
        return payload
    except IdentitySdfSerializationRoundtripUnsupported:
        # Some bridged rings overlap in RDKit's default 2D drawing, losing
        # wedge-defined centers on readback. CoordGen uses graph-only 2D
        # coordinates; never reuse bound/observed coordinates in identity SDF.
        from rdkit.Chem import rdCoordGen
        alternative = Chem.Mol(work)
        rdCoordGen.AddCoords(alternative)
        payload = (Chem.MolToMolBlock(alternative) + "\n$$$$\n").encode("utf-8")
        validate_identity_sdf_serialization_roundtrip(work, serialized_payload=payload)
        return payload


def _write_identity_sdf(
    mol: Chem.Mol,
    path: Path,
    *,
    expected_identity: Any | None = None,
) -> None:
    payload = _identity_sdf_bytes(mol)
    validate_identity_sdf_serialization_roundtrip(
        mol,
        expected_identity=expected_identity,
        serialized_payload=payload,
    )
    _write_bytes(path, payload)


def _validate_published_ligand_semantics(
    sample_dir: Path,
    manifest: Mapping[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Recompute semantic UIDs from the exact serialized SDF artifacts."""

    identity_mol, identity_meta, target_mol, target_meta = (
        read_admitted_ligand_pair(
            sample_dir / "input" / "ligand_identity.sdf",
            sample_dir / "target" / "ligand_holo_target.sdf",
            bind_target_coordinates_to_identity=True,
        )
    )
    bindings = {
        "ligand_identity_uid": identity_meta.graph_identity.identity_uid,
        "ligand_atom_order_uid": identity_meta.artifact_atom_order_uid,
        "target_atom_order_uid": target_meta.artifact_atom_order_uid,
    }
    for field, expected in bindings.items():
        actual = str(manifest.get(field, ""))
        if actual != str(expected):
            raise ValueError(
                "AIDOCKING_V2_PUBLISHED_LIGAND_SEMANTIC_MISMATCH:"
                f"field={field}:expected={expected}:actual={actual}"
            )
    return identity_mol, identity_meta, target_mol, target_meta


def _read_single_sdf_molecule_bytes(
    raw: bytes,
    *,
    source_label: str,
    sanitize: bool = True,
) -> Chem.Mol | None:
    records = [part for part in raw.split(b"$$$$") if part.strip()]
    if len(records) != 1:
        raise ValueError(
            "AMBIGUOUS_MULTIRECORD_LIGAND:"
            f"{source_label}:record_count={len(records)}"
        )
    first = records[0]
    try:
        block = first.decode("utf-8")
    except UnicodeDecodeError:
        block = first.decode("latin-1")
    return Chem.MolFromMolBlock(
        block,
        sanitize=bool(sanitize),
        removeHs=False,
        strictParsing=True,
    )


def _read_single_sdf_molecule(
    path: Path,
    *,
    sanitize: bool = True,
) -> Chem.Mol | None:
    """Read exactly one SDF record without passing a Unicode path to RDKit.

    Some Windows RDKit builds still fail to open non-ASCII filesystem paths.
    Reading the UTF-8/Latin-1-compatible mol block in Python keeps the exact
    strict chemistry parsing semantics while making the V2 builder portable.
    """

    return _read_single_sdf_molecule_bytes(
        path.read_bytes(),
        source_label=str(path),
        sanitize=sanitize,
    )


def validate_identity_sdf_serialization_roundtrip(
    identity_mol: Chem.Mol,
    *,
    expected_identity: Any | None = None,
    serialized_payload: bytes | None = None,
) -> Any:
    """Require the production SDF codec to preserve identity and atom order.

    A molecule can be a valid RDKit in-memory identity while carrying stereo
    that the current MolBlock writer/parser round trip cannot represent.  Such
    rows must be excluded before a production manifest is frozen; silently
    publishing a weaker graph would corrupt chemistry, while switching to a
    canonical string would break the RAW coordinate-index contract.
    """

    source = Chem.Mol(identity_mol)
    source.RemoveAllConformers()
    if expected_identity is None:
        source, expected_identity = heavy_identity_in_source_order(source)
        source.RemoveAllConformers()
    payload = (
        bytes(serialized_payload)
        if serialized_payload is not None
        else _identity_sdf_bytes(source)
    )
    try:
        parsed = _read_single_sdf_molecule_bytes(
            payload,
            source_label="<serialized-ligand-identity>",
            sanitize=True,
        )
    except Exception as exc:
        raise IdentitySdfSerializationRoundtripUnsupported(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED:parse_failed:"
            f"{type(exc).__name__}:{exc}"
        ) from exc
    if parsed is None:
        raise IdentitySdfSerializationRoundtripUnsupported(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED:parse_returned_none"
        )
    try:
        roundtrip_heavy, roundtrip_identity = heavy_identity_in_source_order(parsed)
    except Exception as exc:
        raise IdentitySdfSerializationRoundtripUnsupported(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED:identity_failed:"
            f"{type(exc).__name__}:{exc}"
        ) from exc
    roundtrip_heavy.RemoveAllConformers()
    mismatch: list[str] = []
    if roundtrip_heavy.GetNumAtoms() != source.GetNumAtoms():
        mismatch.append("heavy_atom_count")
    if (
        roundtrip_identity.graph_identity.identity_uid
        != expected_identity.graph_identity.identity_uid
    ):
        mismatch.append("chemistry_identity_uid")
    # ``ordered_graph_uid`` records RDKit's begin/end orientation for each
    # bond.  MolBlock parsing may reverse that orientation without renumbering
    # either atom or changing the undirected chemical graph.  It is therefore
    # not a valid codec round-trip test.  Compare the per-index atom payload and
    # normalized undirected bonds instead; together with the graph-invariant
    # identity UID this detects real atom-order/chemistry changes without a
    # false failure on a harmless bond endpoint reversal.
    if _ordered_nonstereo_chemistry_payload(
        roundtrip_heavy
    ) != _ordered_nonstereo_chemistry_payload(source):
        mismatch.append("physical_atom_order_or_nonstereo_chemistry")
    if mismatch:
        raise IdentitySdfSerializationRoundtripUnsupported(
            "IDENTITY_SDF_SERIALIZATION_ROUNDTRIP_UNSUPPORTED:"
            + ",".join(mismatch)
        )
    return roundtrip_identity


# Private compatibility alias for callers outside the V2 package.  The
# semantics are deliberately strict despite the historical name.
_read_first_sdf_molecule = _read_single_sdf_molecule


_ARTIFACT_RAW_COORDINATE_TOLERANCE_ANGSTROM = 5.0e-4


def _verify_artifact_to_raw_coordinate_contract(
    *,
    raw_ligand_path: Path,
    artifact_mol: Chem.Mol,
    artifact_to_raw_atom: Sequence[int],
) -> tuple[tuple[int, ...], float]:
    """Verify that a recovered artifact still carries the selected RAW XYZ.

    RAW chemistry may be unsanitizable, so the RAW molecule is deliberately
    read without sanitization.  Only its record cardinality, atom elements,
    physical coordinate indices and finite coordinates are trusted here.
    """

    raw_mol = _read_single_sdf_molecule(raw_ligand_path, sanitize=False)
    if raw_mol is None or raw_mol.GetNumConformers() != 1:
        raise ValueError("RAW_LIGAND_COORDINATE_AUTHORITY_PARSE_FAILED")
    mapping = tuple(int(value) for value in artifact_to_raw_atom)
    if len(mapping) != artifact_mol.GetNumAtoms():
        raise ValueError("ARTIFACT_TO_RAW_ATOM_MAP_LENGTH_MISMATCH")
    if len(set(mapping)) != len(mapping):
        raise ValueError("ARTIFACT_TO_RAW_ATOM_MAP_NOT_INJECTIVE")
    raw_atom_count = int(raw_mol.GetNumAtoms())
    if any(value < 0 or value >= raw_atom_count for value in mapping):
        raise ValueError("ARTIFACT_TO_RAW_ATOM_MAP_OUT_OF_RANGE")
    if artifact_mol.GetNumConformers() != 1:
        raise ValueError("ARTIFACT_TARGET_CONFORMER_MISSING")

    raw_conf = raw_mol.GetConformer()
    artifact_conf = artifact_mol.GetConformer()
    max_error = 0.0
    for artifact_index, raw_index in enumerate(mapping):
        artifact_atom = artifact_mol.GetAtomWithIdx(artifact_index)
        raw_atom = raw_mol.GetAtomWithIdx(raw_index)
        if int(raw_atom.GetAtomicNum()) == 1:
            raise ValueError("ARTIFACT_HEAVY_ATOM_MAPS_TO_RAW_HYDROGEN")
        if int(artifact_atom.GetAtomicNum()) != int(raw_atom.GetAtomicNum()):
            raise ValueError("ARTIFACT_TO_RAW_ATOM_ELEMENT_MISMATCH")
        artifact_pos = artifact_conf.GetAtomPosition(artifact_index)
        raw_pos = raw_conf.GetAtomPosition(raw_index)
        values = (
            float(artifact_pos.x),
            float(artifact_pos.y),
            float(artifact_pos.z),
            float(raw_pos.x),
            float(raw_pos.y),
            float(raw_pos.z),
        )
        if not all(value == value and abs(value) != float("inf") for value in values):
            raise ValueError("ARTIFACT_OR_RAW_COORDINATE_NONFINITE")
        error = (
            (values[0] - values[3]) ** 2
            + (values[1] - values[4]) ** 2
            + (values[2] - values[5]) ** 2
        ) ** 0.5
        max_error = max(max_error, float(error))
    if max_error > _ARTIFACT_RAW_COORDINATE_TOLERANCE_ANGSTROM:
        raise ValueError(
            "ARTIFACT_TARGET_COORDINATES_DO_NOT_MATCH_RAW_AUTHORITY:"
            f"max_error={max_error:.8g}:"
            f"tolerance={_ARTIFACT_RAW_COORDINATE_TOLERANCE_ANGSTROM:.8g}"
        )

    raw_to_artifact = [-1] * raw_atom_count
    for artifact_index, raw_index in enumerate(mapping):
        raw_to_artifact[raw_index] = artifact_index
    return tuple(int(value) for value in raw_to_artifact), float(max_error)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_fsync(source: Path, target: Path) -> None:
    _write_bytes(target, source.read_bytes())


def _artifact_entry(
    sample_dir: Path,
    relative_path: str,
    visibility: str,
    *,
    sample_uid_value: str,
    source_snapshot_uid_value: str,
    build_uid_value: str,
) -> dict[str, Any]:
    path = sample_dir / relative_path
    artifact_type = {
        "input/apo.pdb": "protein_input",
        "input/holo.pdb": "protein_input",
        "input/ligand_identity.sdf": "ligand_identity_input",
        "target/holo.pdb": "protein_holo_target",
        "target/ligand_holo_target.sdf": "ligand_holo_target",
        "provenance.json": "source_provenance",
    }[relative_path]
    schema_version = f"{artifact_type}-v1"
    producer_protocol = f"{AIDOCKING_V2_CONTRACT}-{artifact_type}-v1"
    digest = sha256_file(path)
    dependencies = [
        sample_uid_value,
        source_snapshot_uid_value,
        build_uid_value,
    ]
    return {
        "artifact_type": artifact_type,
        "schema_version": schema_version,
        "producer_protocol": producer_protocol,
        "relative_path": relative_path,
        "visibility": visibility,
        "content_sha256": digest,
        "artifact_uid": artifact_uid(
            artifact_type=artifact_type,
            schema_version=schema_version,
            producer_protocol=producer_protocol,
            dependency_uids=dependencies,
            content_sha256=digest,
        ),
        "dependency_uids": dependencies,
    }


def verify_aidocking_v2_root(
    root: str | Path,
    *,
    root_manifest_path: str | Path | None = None,
) -> dict[str, int]:
    """Verify the published root index and every sample/artifact hash."""

    root = Path(root).expanduser().resolve()
    manifest_path = (
        Path(root_manifest_path).expanduser().resolve()
        if root_manifest_path is not None
        else root / "root_manifest.json"
    )
    if manifest_path.parent != root:
        raise ValueError("AIDOCKING_V2_ROOT_MANIFEST_OUTSIDE_ROOT")
    root_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    require_manifest_keys(
        root_manifest,
        contract=AIDOCKING_V2_CONTRACT,
        required={
            "dataset",
            "dataset_adapter_protocol",
            "release",
            "n_published",
            "n_selected",
            "selection_limit",
            "samples",
            "sample_manifest_sha256",
            "root_build_uid",
            "root_protocol_bundle",
            "root_software_versions",
            "root_build_parameters",
        },
    )
    expected_rows = root_manifest["samples"]
    if not isinstance(expected_rows, list):
        raise TypeError("AIDOCKING_V2_ROOT_SAMPLE_INDEX_MISSING")
    if sha256_bytes(canonical_json_bytes(expected_rows)) != str(
        root_manifest["sample_manifest_sha256"]
    ):
        raise ValueError("AIDOCKING_V2_ROOT_SAMPLE_INDEX_HASH_MISMATCH")
    if len(expected_rows) != int(root_manifest["n_published"]):
        raise ValueError("AIDOCKING_V2_ROOT_SAMPLE_COUNT_MISMATCH")
    expected_root_uid = build_uid(
        manifest_sha256=str(root_manifest["sample_manifest_sha256"]),
        protocol_bundle=dict(root_manifest["root_protocol_bundle"]),
        software_versions=dict(root_manifest["root_software_versions"]),
        build_parameters=dict(root_manifest["root_build_parameters"]),
    )
    if str(root_manifest["root_build_uid"]) != expected_root_uid:
        raise ValueError("AIDOCKING_V2_ROOT_BUILD_UID_MISMATCH")
    protocol_bundle = dict(root_manifest["root_protocol_bundle"])
    expected_protocol_bundle = {
        "aidocking": AIDOCKING_V2_CONTRACT,
        "ligand_admission": AIDOCKING_LIGAND_ADMISSION_CONTRACT,
        "execution_supervisor": AIDOCKING_EXECUTION_SUPERVISOR_CONTRACT,
    }
    accepted_protocol_bundles = [
        {"aidocking": AIDOCKING_V2_CONTRACT},
        expected_protocol_bundle,
        *[
            {
                "aidocking": AIDOCKING_V2_CONTRACT,
                "ligand_admission": AIDOCKING_LIGAND_ADMISSION_CONTRACT,
                "execution_supervisor": legacy_supervisor,
            }
            for legacy_supervisor in sorted(
                AIDOCKING_EXECUTION_SUPERVISOR_LEGACY_CONTRACTS
            )
        ],
    ]
    if protocol_bundle not in accepted_protocol_bundles:
        raise ValueError("AIDOCKING_V2_ROOT_PROTOCOL_BUNDLE_MISMATCH")
    build_parameters = dict(root_manifest["root_build_parameters"])
    for key in (
        "dataset",
        "dataset_adapter_protocol",
        "release",
        "selection_limit",
        "fixed_sample_manifest_sha256",
        "authority_manifest_sha256",
    ):
        if build_parameters.get(key) != root_manifest.get(key):
            raise ValueError(f"AIDOCKING_V2_ROOT_SEMANTIC_METADATA_MISMATCH:{key}")
    count_bindings = {
        "n_raw_discovered": "n_discovered",
        "n_selected": "n_selected",
    }
    for parameter_key, manifest_key in count_bindings.items():
        if int(build_parameters.get(parameter_key, -1)) != int(
            root_manifest.get(manifest_key, -2)
        ):
            raise ValueError(
                f"AIDOCKING_V2_ROOT_SEMANTIC_METADATA_MISMATCH:{manifest_key}"
            )
    samples_root = root / "samples"
    discovered = sorted(path for path in samples_root.iterdir() if path.is_dir())
    if len(discovered) != len(expected_rows):
        raise ValueError("AIDOCKING_V2_ROOT_DIRECTORY_COUNT_MISMATCH")
    seen_dirs: set[Path] = set()
    verified_artifacts = 0
    for row in expected_rows:
        uid = str(row.get("sample_uid", ""))
        raw_sample_id = str(row.get("raw_sample_id", ""))
        sample_name = safe_raw_sample_component(raw_sample_id)
        if str(row.get("sample_directory", "")) != sample_name:
            raise ValueError(
                f"AIDOCKING_V2_ROOT_SAMPLE_DIRECTORY_BINDING_MISMATCH:{uid}"
            )
        sample_dir = samples_root / sample_name
        if not resolved_within(samples_root, sample_dir) or not sample_dir.is_dir():
            raise ValueError(f"AIDOCKING_V2_SAMPLE_DIRECTORY_MISSING:{uid}")
        if sample_dir in seen_dirs:
            raise ValueError(f"AIDOCKING_V2_DUPLICATE_SAMPLE_UID:{uid}")
        seen_dirs.add(sample_dir)
        manifest = json.loads(
            (sample_dir / "artifact_manifest.json").read_text(encoding="utf-8")
        )
        require_manifest_keys(
            manifest,
            contract=AIDOCKING_V2_CONTRACT,
            required={
                "sample_uid",
                "source_snapshot_uid",
                "build_uid",
                "raw_sample_id",
                "sample_directory",
                "ligand_identity_uid",
                "ligand_atom_order_uid",
                "ligand_decision_status",
                "protein_input_state",
                "docking_capability",
                "protein_input_relative_path",
                "protein_target_relative_path",
                "artifacts",
            },
        )
        for key in (
            "sample_uid",
            "source_snapshot_uid",
            "build_uid",
            "raw_sample_id",
            "sample_directory",
            "ligand_decision_status",
            "protein_input_state",
            "docking_capability",
        ):
            if str(manifest.get(key, "")) != str(row.get(key, "")):
                raise ValueError(f"AIDOCKING_V2_ROOT_SAMPLE_ROW_MISMATCH:{uid}:{key}")
        manifest_hash = sha256_file(sample_dir / "artifact_manifest.json")
        if manifest_hash != str(row.get("sample_manifest_sha256", "")):
            raise ValueError(f"AIDOCKING_V2_SAMPLE_MANIFEST_HASH_MISMATCH:{uid}")
        if "target_atom_order_uid" in manifest:
            identity_mol, identity_meta, target_mol, target_meta = read_admitted_ligand_pair(
                sample_dir / "input" / "ligand_identity.sdf",
                sample_dir / "target" / "ligand_holo_target.sdf",
                bind_target_coordinates_to_identity=True,
            )
            if identity_meta.graph_identity.identity_uid != str(
                manifest.get("ligand_identity_uid", "")
            ):
                raise ValueError(f"AIDOCKING_V2_IDENTITY_UID_SEMANTIC_MISMATCH:{uid}")
            if identity_meta.artifact_atom_order_uid != str(
                manifest.get("ligand_atom_order_uid", "")
            ):
                raise ValueError(f"AIDOCKING_V2_IDENTITY_ORDER_UID_SEMANTIC_MISMATCH:{uid}")
            if target_meta.artifact_atom_order_uid != str(
                manifest.get("target_atom_order_uid", "")
            ):
                raise ValueError(f"AIDOCKING_V2_TARGET_ORDER_UID_SEMANTIC_MISMATCH:{uid}")
            if identity_mol.GetNumAtoms() != target_mol.GetNumAtoms():
                raise ValueError(f"AIDOCKING_V2_IDENTITY_TARGET_ATOM_COUNT_MISMATCH:{uid}")
        entries = manifest["artifacts"]
        if not isinstance(entries, list):
            raise TypeError("AIDOCKING_V2_ARTIFACT_LIST_REQUIRED")
        protein_input_relative_path = str(
            manifest["protein_input_relative_path"]
        )
        if protein_input_relative_path not in {"input/apo.pdb", "input/holo.pdb"}:
            raise ValueError(
                f"AIDOCKING_V2_PROTEIN_INPUT_PATH_INVALID:{uid}:"
                f"{protein_input_relative_path}"
            )
        protein_target_relative_path = str(
            manifest.get("protein_target_relative_path", "")
        )
        if protein_target_relative_path not in {"", "target/holo.pdb"}:
            raise ValueError(
                f"AIDOCKING_V2_PROTEIN_TARGET_PATH_INVALID:{uid}:"
                f"{protein_target_relative_path}"
            )
        decision = str(manifest["ligand_decision_status"])
        if decision not in _PUBLISHABLE_LIGAND_DECISIONS:
            raise ValueError(f"AIDOCKING_V2_LIGAND_DECISION_INVALID:{uid}:{decision}")
        capability = str(manifest["docking_capability"])
        input_state = str(manifest["protein_input_state"])
        if capability == DockingCapability.FLEXIBLE_APO_TO_HOLO.value:
            if (
                input_state != "APO"
                or protein_input_relative_path != "input/apo.pdb"
                or protein_target_relative_path != "target/holo.pdb"
            ):
                raise ValueError(f"AIDOCKING_V2_FLEXIBLE_ROLE_CONTRACT_INVALID:{uid}")
        elif capability == DockingCapability.RIGID_HOLO_RECEPTOR.value:
            if (
                input_state != "HOLO"
                or protein_input_relative_path != "input/holo.pdb"
                or protein_target_relative_path
            ):
                raise ValueError(f"AIDOCKING_V2_RIGID_ROLE_CONTRACT_INVALID:{uid}")
        else:
            raise ValueError(f"AIDOCKING_V2_CAPABILITY_INVALID:{uid}:{capability}")
        expected_visibility = {
            protein_input_relative_path: "INPUT",
            "input/ligand_identity.sdf": "INPUT",
            "target/ligand_holo_target.sdf": "TARGET",
            "provenance.json": "METADATA",
        }
        if protein_target_relative_path:
            expected_visibility[protein_target_relative_path] = "TARGET"
        if len(entries) != len(expected_visibility):
            raise ValueError(f"AIDOCKING_V2_ARTIFACT_COUNT_MISMATCH:{uid}")
        actual_visibility = {
            str(entry.get("relative_path", "")): str(entry.get("visibility", ""))
            for entry in entries
        }
        if actual_visibility != expected_visibility:
            raise ValueError(f"AIDOCKING_V2_ARTIFACT_VISIBILITY_MISMATCH:{uid}")
        verified_artifacts += len(entries)
        for entry in entries:
            rel = str(entry["relative_path"])
            path = sample_dir / rel
            if not resolved_within(sample_dir, path) or not path.is_file():
                raise ValueError(f"AIDOCKING_V2_ARTIFACT_PATH_INVALID:{uid}:{rel}")
            if sha256_file(path) != str(entry.get("content_sha256", "")):
                raise ValueError(f"AIDOCKING_V2_ARTIFACT_HASH_MISMATCH:{uid}:{rel}")
            dependencies = [str(x) for x in entry.get("dependency_uids", [])]
            expected_dependencies = [
                str(manifest["sample_uid"]),
                str(manifest["source_snapshot_uid"]),
                str(manifest["build_uid"]),
            ]
            if dependencies != expected_dependencies:
                raise ValueError(
                    f"AIDOCKING_V2_ARTIFACT_DEPENDENCY_UID_MISMATCH:{uid}:{rel}"
                )
            expected_uid = artifact_uid(
                artifact_type=str(entry.get("artifact_type", "")),
                schema_version=str(entry.get("schema_version", "")),
                producer_protocol=str(entry.get("producer_protocol", "")),
                dependency_uids=dependencies,
                content_sha256=str(entry.get("content_sha256", "")),
            )
            if str(entry.get("artifact_uid", "")) != expected_uid:
                raise ValueError(f"AIDOCKING_V2_ARTIFACT_UID_MISMATCH:{uid}:{rel}")
    if set(discovered) != seen_dirs:
        raise ValueError("AIDOCKING_V2_UNINDEXED_SAMPLE_DIRECTORY")
    return {
        "n_samples_verified": len(expected_rows),
        "n_artifacts_verified": verified_artifacts,
    }


def _publish_aidocking_sample(
    *,
    record: CandidateRecord,
    raw_root: Path,
    output_root: Path,
    release: str,
    authority: AuthorityRecord | None,
    recover_incomplete: bool,
    stage_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def stage(name: str) -> None:
        if stage_callback is not None:
            stage_callback(str(name))

    stage("validate_sources")
    if record.reason_code != DiscoveryReason.OK.value:
        raise ValueError(f"RAW_DISCOVERY_{record.reason_code}")

    protein_input_path = Path(record.protein_input_candidate)
    protein_target_path = (
        Path(record.protein_target_candidate)
        if str(record.protein_target_candidate).strip()
        else None
    )
    protein_input_state = str(record.protein_input_state)
    docking_capability = str(record.docking_capability)
    if docking_capability == DockingCapability.FLEXIBLE_APO_TO_HOLO.value:
        if protein_input_state != "APO" or protein_target_path is None:
            raise ValueError("FLEXIBLE_SAMPLE_REQUIRES_APO_INPUT_AND_HOLO_TARGET")
        protein_input_relative_path = "input/apo.pdb"
        protein_target_relative_path = "target/holo.pdb"
    elif docking_capability == DockingCapability.RIGID_HOLO_RECEPTOR.value:
        if protein_input_state != "HOLO":
            raise ValueError("RIGID_HOLO_SAMPLE_REQUIRES_HOLO_INPUT_STATE")
        protein_input_relative_path = "input/holo.pdb"
        protein_target_relative_path = ""
        protein_target_path = None
    else:
        raise ValueError(f"UNSUPPORTED_DOCKING_CAPABILITY:{docking_capability}")
    if not protein_input_path.is_file():
        raise FileNotFoundError(protein_input_path)

    raw_target_path = Path(record.ligand_target_candidate)
    if not raw_target_path.is_file():
        raise FileNotFoundError(raw_target_path)
    raw_strict_mol = _read_single_sdf_molecule(raw_target_path, sanitize=True)
    raw_chemistry_strict_valid = raw_strict_mol is not None
    if authority is not None and raw_chemistry_strict_valid:
        raise ValueError("AUTHORITY_RECOVERY_FOR_STRICT_VALID_RAW_IS_FORBIDDEN")
    if authority is None:
        identity_path = Path(record.ligand_identity_candidate)
        target_path = raw_target_path
        component_identity = str(record.component_identity)
        authority_label = "DATASET_RAW_STRICT_CHEMISTRY"
        ligand_decision_status = (
            LigandDecisionStatus.RAW_PRESERVED_STRICT_VALID.value
        )
    else:
        identity_path = Path(authority.identity_sdf)
        target_path = Path(authority.ligand_target_sdf)
        component_identity = authority.component_identity
        authority_label = authority.authority
        ligand_decision_status = authority.ligand_decision_status
        if sha256_file(Path(authority.raw_ligand_sdf)) != sha256_file(
            raw_target_path
        ):
            raise ValueError("AUTHORITY_RAW_LIGAND_IS_NOT_SELECTED_RAW_LIGAND")
        declared_protein_paths = {
            "apo_pdb": authority.apo_pdb,
            "holo_pdb": authority.holo_pdb,
        }
        expected_protein_paths = {
            "apo_pdb": protein_input_path
            if protein_input_state == "APO"
            else None,
            "holo_pdb": protein_target_path
            if protein_target_path is not None
            else protein_input_path,
        }
        for field, declared in declared_protein_paths.items():
            if not str(declared).strip():
                continue
            expected = expected_protein_paths[field]
            if expected is None or sha256_file(Path(declared)) != sha256_file(expected):
                raise ValueError(f"AUTHORITY_{field.upper()}_SOURCE_MISMATCH")

    stage("ligand_identity_target_admission")
    try:
        identity_mol, identity, target_heavy, target_identity = (
            read_admitted_ligand_pair(identity_path, target_path)
        )
    except Exception as exc:
        if authority is None:
            raise ValueError(
                "STRICT_INVALID_LIGAND_REQUIRES_VERIFIED_AUTHORITY:"
                f"{type(exc).__name__}:{exc}"
            ) from exc
        raise
    stage("raw_coordinate_contract")
    if authority is None:
        artifact_to_raw_atom = tuple(
            int(value) for value in target_identity.artifact_to_source_atom
        )
        artifact_to_raw_mapping_uid = _artifact_to_raw_mapping_uid(
            record.raw_sample_id,
            artifact_to_raw_atom,
        )
    else:
        artifact_to_raw_atom = tuple(
            int(value)
            for value in json.loads(authority.artifact_to_raw_atom_json)
        )
        artifact_to_raw_mapping_uid = authority.artifact_to_raw_mapping_uid
    raw_to_artifact_atom, artifact_raw_coordinate_max_error = (
        _verify_artifact_to_raw_coordinate_contract(
            raw_ligand_path=raw_target_path,
            artifact_mol=target_heavy,
            artifact_to_raw_atom=artifact_to_raw_atom,
        )
    )

    stage("protein_component_normalization")
    protein_policy = ProteinComponentPolicy()
    protein_input_bytes, protein_input_report = normalize_protein_component(
        protein_input_path,
        policy=protein_policy,
    )
    protein_target_bytes = None
    protein_target_report = None
    if protein_target_path is not None:
        protein_target_bytes, protein_target_report = normalize_protein_component(
            protein_target_path,
            policy=protein_policy,
        )

    suid = sample_uid(
        dataset=record.dataset,
        release=release,
        raw_sample_id=record.raw_sample_id,
        component_identity=component_identity,
    )
    sources = [
        {"role": "protein_input", "content_sha256": sha256_file(protein_input_path)},
        {"role": "ligand_identity_authority", "content_sha256": sha256_file(identity_path)},
        {"role": "ligand_holo_target", "content_sha256": sha256_file(target_path)},
    ]
    if protein_target_path is not None:
        sources.append(
            {"role": "protein_holo_target", "content_sha256": sha256_file(protein_target_path)}
        )
    if authority is not None:
        sources.extend(
            [
                {
                    "role": "raw_ligand_coordinate_authority",
                    "content_sha256": sha256_file(Path(authority.raw_ligand_sdf)),
                },
                {
                    "role": "ligand_authority_manifest",
                    "content_sha256": authority.authority_manifest_sha256,
                },
                {
                    "role": "pdb_entry_mmcif_authority",
                    "content_sha256": sha256_file(Path(authority.entry_mmcif)),
                },
                {
                    "role": "ccd_component_authority",
                    "content_sha256": sha256_file(Path(authority.ccd_cif)),
                },
            ]
        )

    def source_locator(
        path: Path,
        *,
        role: str,
        selection_reason: str,
    ) -> dict[str, str]:
        resolved = path.expanduser().resolve()
        dataset_relative_path = ""
        workspace_relative_path = ""
        locator_scope = "DATASET_RAW"
        try:
            dataset_relative_path = resolved.relative_to(raw_root).as_posix()
        except ValueError:
            locator_scope = "FROZEN_WORKSPACE"
            try:
                workspace_relative_path = resolved.relative_to(
                    output_root.parent
                ).as_posix()
            except ValueError:
                locator_scope = "CONTENT_ONLY_EXTERNAL_AUDIT"
        return {
            "role": role,
            "locator_scope": locator_scope,
            "dataset_relative_path": dataset_relative_path,
            "workspace_relative_path": workspace_relative_path,
            "selected_filename": resolved.name,
            "selection_reason": selection_reason,
            "content_sha256": sha256_file(resolved),
        }

    source_locators = [
        source_locator(
            protein_input_path,
            role="protein_input",
            selection_reason=(
                f"dataset_adapter={record.dataset_adapter_protocol};"
                f"protein_input_state={protein_input_state}"
            ),
        ),
        source_locator(
            identity_path,
            role="ligand_identity_authority",
            selection_reason=ligand_decision_status,
        ),
        source_locator(
            target_path,
            role="ligand_holo_target",
            selection_reason="manifest_selected_raw_experimental_target",
        ),
    ]
    if protein_target_path is not None:
        source_locators.append(
            source_locator(
                protein_target_path,
                role="protein_holo_target",
                selection_reason=(
                    f"dataset_adapter={record.dataset_adapter_protocol};"
                    "protein_target_state=HOLO"
                ),
            )
        )
    if authority is not None:
        for role, path in (
            ("raw_ligand_coordinate_authority", Path(authority.raw_ligand_sdf)),
            ("pdb_entry_mmcif_authority", Path(authority.entry_mmcif)),
            ("ccd_component_authority", Path(authority.ccd_cif)),
        ):
            source_locators.append(
                source_locator(
                    path,
                    role=role,
                    selection_reason="frozen_verified_authority_manifest",
                )
            )
    ssuid = source_snapshot_uid(sample_uid_value=suid, sources=sources)
    protocol_bundle = {
        "aidocking": AIDOCKING_V2_CONTRACT,
        "ligand_identity": (
            "source-order-heavy-chemistry-remove-all-explicit-h-conformer-discard-v2"
        ),
        "protein_component": protein_policy.protocol,
        "dataset_adapter": str(record.dataset_adapter_protocol),
        "ligand_admission": AIDOCKING_LIGAND_ADMISSION_CONTRACT,
    }
    build_manifest_sha = sha256_bytes(
        canonical_json_bytes(
            {
                "sample_uid": suid,
                "source_snapshot_uid": ssuid,
                "protocol_bundle": protocol_bundle,
            }
        )
    )
    buid = build_uid(
        manifest_sha256=build_manifest_sha,
        protocol_bundle=protocol_bundle,
        software_versions=runtime_versions(),
        build_parameters={
            "dataset": record.dataset,
            "release": release,
            "ligand_decision_status": ligand_decision_status,
            "protein_input_state": protein_input_state,
            "docking_capability": docking_capability,
        },
    )

    samples_root = output_root / "samples"
    stage_root = output_root / ".staging"
    samples_root.mkdir(parents=True, exist_ok=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    sample_name = safe_raw_sample_component(record.raw_sample_id)
    final = samples_root / sample_name
    if final.exists():
        quarantine_reason = "incomplete"
        if (final / "artifact_manifest.json").is_file():
            existing = json.loads(
                (final / "artifact_manifest.json").read_text(encoding="utf-8")
            )
            if (
                str(existing.get("sample_uid", "")) == suid
                and str(existing.get("source_snapshot_uid", "")) == ssuid
                and str(existing.get("build_uid", "")) == buid
            ):
                try:
                    for entry in existing.get("artifacts", []):
                        path = final / str(entry["relative_path"])
                        if not path.is_file() or sha256_file(path) != str(
                            entry["content_sha256"]
                        ):
                            raise RuntimeError(
                                f"PUBLISHED_AIDOCKING_ARTIFACT_CORRUPT:{path}"
                            )
                    _validate_published_ligand_semantics(final, existing)
                except Exception:
                    if not recover_incomplete:
                        raise
                    quarantine_reason = "invalid_published_semantics"
                else:
                    return dict(existing) | {
                        "sample_dir": str(final),
                        "sample_manifest_sha256": sha256_file(
                            final / "artifact_manifest.json"
                        ),
                        "reused": True,
                    }
            else:
                raise FileExistsError(
                    "published sample exists with different source/build identity: "
                    f"{final}"
                )
        if not recover_incomplete:
            raise RuntimeError(f"INCOMPLETE_AIDOCKING_SAMPLE_EXISTS:{final}")
        quarantine = output_root / ".quarantine"
        quarantine.mkdir(parents=True, exist_ok=True)
        os.replace(
            final,
            quarantine
            / f"{quarantine_reason}.{sample_name}.{uuid.uuid4().hex}",
        )
    stage_path = stage_root / f"{sample_name[:16]}.{os.getpid()}.{uuid.uuid4().hex[:10]}"
    stage_path.mkdir(parents=False, exist_ok=False)
    stage("artifact_publish")
    try:
        _write_bytes(stage_path / protein_input_relative_path, protein_input_bytes)
        _write_identity_sdf(
            identity_mol,
            stage_path / "input" / "ligand_identity.sdf",
            expected_identity=identity,
        )
        if protein_target_relative_path:
            assert protein_target_bytes is not None
            _write_bytes(stage_path / protein_target_relative_path, protein_target_bytes)
        _write_bytes(
            stage_path / "target" / "ligand_holo_target.sdf",
            (Chem.MolToMolBlock(target_heavy) + "\n$$$$\n").encode("utf-8"),
        )
        (
            published_identity_mol,
            published_identity,
            published_target_mol,
            published_target_identity,
        ) = read_admitted_ligand_pair(
            stage_path / "input" / "ligand_identity.sdf",
            stage_path / "target" / "ligand_holo_target.sdf",
            bind_target_coordinates_to_identity=True,
        )
        if (
            published_identity.graph_identity.identity_uid
            != identity.graph_identity.identity_uid
        ):
            raise ValueError("LIGAND_IDENTITY_CHANGED_DURING_SDF_SERIALIZATION")
        original_atomic_numbers = [
            int(atom.GetAtomicNum()) for atom in identity_mol.GetAtoms()
        ]
        published_atomic_numbers = [
            int(atom.GetAtomicNum()) for atom in published_identity_mol.GetAtoms()
        ]
        if published_atomic_numbers != original_atomic_numbers:
            raise ValueError("LIGAND_ATOM_ORDER_CHANGED_DURING_SDF_SERIALIZATION")
        if published_target_mol.GetNumAtoms() != target_heavy.GetNumAtoms():
            raise ValueError("LIGAND_TARGET_CHANGED_DURING_SDF_SERIALIZATION")
        provenance = {
            "contract_version": AIDOCKING_V2_CONTRACT,
            "dataset": record.dataset,
            "release": release,
            "raw_sample_id": record.raw_sample_id,
            "sample_directory": sample_name,
            "component_identity": component_identity,
            "component_authority": authority_label,
            "ligand_decision_status": ligand_decision_status,
            "ligand_parser_protocol": "rdkit-strict-single-record-source-order-v1",
            "authority_evidence": (
                {
                    "decision_status": authority.authority_decision_status,
                    "evidence_uid": authority.authority_evidence_uid,
                    "entry_id": authority.entry_id,
                    "entity_id": authority.entity_id,
                    "asym_id": authority.asym_id,
                    "comp_id": authority.comp_id,
                    "raw_to_ccd_mapping_uid": authority.raw_to_ccd_mapping_uid,
                    "artifact_to_raw_atom": list(artifact_to_raw_atom),
                    "artifact_to_raw_mapping_uid": artifact_to_raw_mapping_uid,
                    "authority_manifest_sha256": authority.authority_manifest_sha256,
                }
                if authority is not None
                else None
            ),
            "sample_uid": suid,
            "source_snapshot_uid": ssuid,
            "build_uid": buid,
            "ligand_identity_uid": published_identity.graph_identity.identity_uid,
            "ligand_atom_order_uid": published_identity.artifact_atom_order_uid,
            "ligand_canonical_atom_order_uid": (
                published_identity.graph_identity.atom_order_uid
            ),
            "target_atom_order_uid": (
                published_target_identity.artifact_atom_order_uid
            ),
            "identity_artifact_to_source_atom": list(identity.artifact_to_source_atom),
            "identity_source_to_artifact_atom": list(identity.source_to_artifact_atom),
            "target_artifact_to_source_atom": list(target_identity.artifact_to_source_atom),
            "target_source_to_artifact_atom": list(target_identity.source_to_artifact_atom),
            "identity_artifact_to_raw_atom": list(artifact_to_raw_atom),
            "identity_raw_to_artifact_atom": list(raw_to_artifact_atom),
            "target_artifact_to_raw_atom": list(artifact_to_raw_atom),
            "target_raw_to_artifact_atom": list(raw_to_artifact_atom),
            "artifact_to_raw_mapping_uid": artifact_to_raw_mapping_uid,
            "artifact_raw_coordinate_max_error_angstrom": (
                artifact_raw_coordinate_max_error
            ),
            "artifact_raw_coordinate_tolerance_angstrom": (
                _ARTIFACT_RAW_COORDINATE_TOLERANCE_ANGSTROM
            ),
            "identity_to_target_atom_map": list(
                range(published_identity_mol.GetNumAtoms())
            ),
            "target_atom_order_semantics": "RAW_COORDINATE_INDEX_ORDER_PRESERVED",
            "identity_geometry_semantics": "NONE_COORDINATES_MUST_BE_DISCARDED_ON_READ",
            "target_visibility": "TARGET_ONLY",
            "protein_input_state": protein_input_state,
            "docking_capability": docking_capability,
            "protein_input_relative_path": protein_input_relative_path,
            "protein_target_relative_path": protein_target_relative_path,
            "protein_component_policy": protein_policy.protocol,
            "protein_input_component_report": protein_input_report.as_dict(),
            "protein_target_component_report": (
                protein_target_report.as_dict()
                if protein_target_report is not None
                else None
            ),
            "default_component_scope": "PROTEIN_PLUS_TARGET_LIGAND_ONLY",
            "source_hashes": sources,
            "source_locators": source_locators,
        }
        _write_bytes(stage_path / "provenance.json", canonical_json_bytes(provenance))
        entries = [
            _artifact_entry(stage_path, protein_input_relative_path, "INPUT", sample_uid_value=suid, source_snapshot_uid_value=ssuid, build_uid_value=buid),
            _artifact_entry(stage_path, "input/ligand_identity.sdf", "INPUT", sample_uid_value=suid, source_snapshot_uid_value=ssuid, build_uid_value=buid),
            _artifact_entry(stage_path, "target/ligand_holo_target.sdf", "TARGET", sample_uid_value=suid, source_snapshot_uid_value=ssuid, build_uid_value=buid),
            _artifact_entry(stage_path, "provenance.json", "METADATA", sample_uid_value=suid, source_snapshot_uid_value=ssuid, build_uid_value=buid),
        ]
        if protein_target_relative_path:
            entries.insert(
                2,
                _artifact_entry(stage_path, protein_target_relative_path, "TARGET", sample_uid_value=suid, source_snapshot_uid_value=ssuid, build_uid_value=buid),
            )
        manifest = {
            "contract_version": AIDOCKING_V2_CONTRACT,
            "sample_uid": suid,
            "source_snapshot_uid": ssuid,
            "build_uid": buid,
            "dataset": record.dataset,
            "release": release,
            "raw_sample_id": record.raw_sample_id,
            "sample_directory": sample_name,
            "ligand_identity_uid": published_identity.graph_identity.identity_uid,
            "ligand_atom_order_uid": published_identity.artifact_atom_order_uid,
            "ligand_canonical_atom_order_uid": (
                published_identity.graph_identity.atom_order_uid
            ),
            "target_atom_order_uid": (
                published_target_identity.artifact_atom_order_uid
            ),
            "ligand_decision_status": ligand_decision_status,
            "protein_input_state": protein_input_state,
            "docking_capability": docking_capability,
            "protein_input_relative_path": protein_input_relative_path,
            "protein_target_relative_path": protein_target_relative_path,
            "artifacts": entries,
        }
        _write_bytes(stage_path / ".artifact_manifest.pending.json", canonical_json_bytes(manifest))
        os.replace(stage_path, final)
        os.replace(
            final / ".artifact_manifest.pending.json",
            final / "artifact_manifest.json",
        )
        return manifest | {
            "sample_dir": str(final),
            "sample_manifest_sha256": sha256_file(final / "artifact_manifest.json"),
        }
    except Exception:
        if stage_path.exists():
            shutil.rmtree(stage_path, ignore_errors=True)
        raise


def _publish_aidocking_task(
    payload: tuple[Any, ...],
    *,
    stage_callback: Callable[[str], None] | None = None,
) -> tuple[bool, dict[str, Any]]:
    record, raw_root, output_root, release, authority, recover_incomplete = payload
    try:
        row = _publish_aidocking_sample(
            record=record,
            raw_root=raw_root,
            output_root=output_root,
            release=release,
            authority=authority,
            recover_incomplete=recover_incomplete,
            stage_callback=stage_callback,
        )
        return True, row
    except Exception as exc:
        return False, {
            "raw_sample_id": record.raw_sample_id,
            "reason": f"{type(exc).__name__}:{exc}",
        }


def _cleanup_aidocking_abnormal_worker(
    task: tuple[Any, ...],
    worker_pid: int,
    reason: str,
) -> None:
    """Quarantine stage directories left by a timed-out/crashed publisher."""

    if worker_pid <= 0:
        return
    output_root = Path(task[2])
    staging_root = output_root / ".staging"
    if not staging_root.is_dir():
        return
    quarantine = output_root / ".quarantine"
    for partial in staging_root.glob(f"*.{worker_pid}.*"):
        quarantine.mkdir(parents=True, exist_ok=True)
        os.replace(
            partial,
            quarantine / f"{reason}.{partial.name}.{uuid.uuid4().hex[:8]}",
        )


def _run_aidocking_tasks_bounded(
    tasks: Sequence[tuple[Any, ...]],
    *,
    workers: int,
    sample_timeout_sec: float,
    supervisor_poll_sec: float,
    terminate_grace_sec: float,
    max_tasks_per_worker: int,
    progress_every: int,
) -> tuple[dict[str, tuple[bool, dict[str, Any]]], dict[str, Any]]:
    """Compatibility adapter over the shared data-v2 bounded executor."""

    from .bounded_executor import run_bounded_tasks

    keyed = [(str(task[0].raw_sample_id), task) for task in tasks]
    envelopes, supervisor = run_bounded_tasks(
        keyed,
        worker_callable=_publish_aidocking_task,
        workers=workers,
        sample_timeout_sec=sample_timeout_sec,
        supervisor_poll_sec=supervisor_poll_sec,
        terminate_grace_sec=terminate_grace_sec,
        max_tasks_per_worker=max_tasks_per_worker,
        progress_every=progress_every,
        progress_label="AIDOCKING",
        abnormal_cleanup=_cleanup_aidocking_abnormal_worker,
    )
    out: dict[str, tuple[bool, dict[str, Any]]] = {}
    for raw_id, envelope in envelopes.items():
        if envelope.get("status") == "OK":
            value = envelope.get("value")
            if (
                not isinstance(value, (tuple, list))
                or len(value) != 2
                or not isinstance(value[1], dict)
            ):
                out[raw_id] = (
                    False,
                    {
                        "raw_sample_id": raw_id,
                        "reason": "RuntimeError:AIDOCKING_WORKER_RESULT_CONTRACT",
                    },
                )
            else:
                out[raw_id] = (bool(value[0]), dict(value[1]))
            continue
        status = str(envelope.get("status", ""))
        stage = str(envelope.get("stage", "UNKNOWN"))
        if status == "TIMEOUT":
            # Preserve the established AIDocking public failure taxonomy even
            # though execution is now delegated to the generic supervisor.
            reason = (
                "TimeoutError:AIDOCKING_SAMPLE_TIMEOUT:"
                f"stage={stage}:timeout_sec={float(sample_timeout_sec):g}"
            )
        elif status == "WORKER_CRASH":
            reason = (
                "RuntimeError:AIDOCKING_WORKER_EXITED:"
                f"stage={stage}:exitcode={envelope.get('exitcode')}"
            )
        else:
            error = str(envelope.get("error", "BOUNDED_EXECUTOR_FAILURE"))
            error_type = str(envelope.get("error_type", "RuntimeError"))
            reason = f"{error_type}:{error}"
        out[raw_id] = (
            False,
            {
                "raw_sample_id": raw_id,
                "reason": reason,
            },
        )
    return out, {
        "contract": AIDOCKING_EXECUTION_SUPERVISOR_CONTRACT,
        "sample_timeout_sec": float(supervisor.get("sample_timeout_sec", sample_timeout_sec)),
        "supervisor_poll_sec": float(supervisor.get("supervisor_poll_sec", supervisor_poll_sec)),
        "terminate_grace_sec": float(supervisor.get("terminate_grace_sec", terminate_grace_sec)),
        "max_tasks_per_worker": int(supervisor.get("max_tasks_per_worker", max_tasks_per_worker)),
        "timeout_n": int(supervisor.get("timeout_n", 0)),
        "worker_crash_n": int(supervisor.get("worker_crash_n", 0)),
        "worker_recycle_n": int(supervisor.get("worker_recycle_n", 0)),
    }


def build_aidocking_v2_root(
    *,
    raw_root: str | Path,
    output_root: str | Path,
    dataset: DatasetKind | str,
    release: str,
    authority_manifest: str | Path | None = None,
    fixed_sample_manifest: str | Path | None = None,
    dataset_adapter_modules: Sequence[str] = (),
    workers: int = 24,
    progress_every: int = 50,
    limit: int = 0,
    recover_incomplete: bool = False,
    sample_timeout_sec: float = 900.0,
    supervisor_poll_sec: float = 2.0,
    terminate_grace_sec: float = 10.0,
    max_tasks_per_worker: int = 250,
) -> dict[str, Any]:
    # Keep the sample-level budget at one native thread per worker. This is
    # deliberate: the default 24 workers must not fan out into 24x threaded
    # RDKit/BLAS processes on the server.
    for variable in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    for module_name in dataset_adapter_modules:
        name = str(module_name).strip()
        if not name:
            raise ValueError("EMPTY_DATASET_ADAPTER_MODULE")
        importlib.import_module(name)
    dataset_id = dataset.value if isinstance(dataset, DatasetKind) else str(dataset)
    dataset_id = dataset_id.strip().lower()
    adapter = get_dataset_adapter(dataset_id)
    root = Path(output_root).expanduser().resolve()
    published_manifest = root / "root_manifest.json"
    recovery_history: dict[str, str] = {}
    if published_manifest.exists():
        if not recover_incomplete:
            raise FileExistsError(
                "AIDOCKING_V2_ROOT_ALREADY_PUBLISHED_IMMUTABLE:"
                f"{published_manifest}. Use the verify command for an existing root "
                "or choose a fresh output root."
            )
        try:
            verify_aidocking_v2_root(root)
        except Exception as exc:
            invalid_manifest_sha256 = sha256_file(published_manifest)
            history_root = root / "recovery_history"
            history_root.mkdir(parents=True, exist_ok=True)
            history_manifest = history_root / (
                f"invalid_root_manifest.{invalid_manifest_sha256[:16]}.json"
            )
            if history_manifest.exists():
                if sha256_file(history_manifest) != invalid_manifest_sha256:
                    raise RuntimeError(
                        "AIDOCKING_RECOVERY_HISTORY_HASH_COLLISION:"
                        f"{history_manifest}"
                    )
                published_manifest.unlink()
            else:
                os.replace(published_manifest, history_manifest)
            recovery_history.update(
                {
                    "invalid_root_manifest": (
                        history_manifest.relative_to(root).as_posix()
                    ),
                    "invalid_root_manifest_sha256": invalid_manifest_sha256,
                    "invalid_root_verification_error": f"{type(exc).__name__}:{exc}",
                }
            )
            print(
                "[AIDOCKING_INVALID_ROOT_REOPENED_FOR_RECOVERY] "
                f"manifest={history_manifest} error={type(exc).__name__}:{exc}",
                flush=True,
            )
        else:
            existing_root = json.loads(
                published_manifest.read_text(encoding="utf-8")
            )
            existing_root["reused_verified_immutable_root"] = True
            return existing_root
    previous_build_report = root / "build_report.json"
    if previous_build_report.is_file():
        previous_sha256 = sha256_file(previous_build_report)
        history_root = root / "recovery_history"
        history_root.mkdir(parents=True, exist_ok=True)
        history_report = history_root / f"build_report.{previous_sha256[:16]}.json"
        if history_report.exists():
            if sha256_file(history_report) != previous_sha256:
                raise RuntimeError(
                    f"AIDOCKING_RECOVERY_HISTORY_HASH_COLLISION:{history_report}"
                )
        else:
            _write_bytes(history_report, previous_build_report.read_bytes())
        recovery_history.update(
            {
                "previous_build_report": history_report.relative_to(root).as_posix(),
                "previous_build_report_sha256": previous_sha256,
            }
        )
    authority = load_authority_manifest(authority_manifest)
    fixed_raw_ids, fixed_manifest_sha256 = load_fixed_sample_manifest(
        fixed_sample_manifest
    )
    if fixed_raw_ids and limit > 0:
        raise ValueError("FIXED_SAMPLE_MANIFEST_AND_LIMIT_ARE_MUTUALLY_EXCLUSIVE")
    discovered_records = iter_candidate_records(
        raw_root, dataset=dataset_id, release=release
    )
    n_raw_discovered = len(discovered_records)
    records_by_id = {record.raw_sample_id: record for record in discovered_records}
    if len(records_by_id) != n_raw_discovered:
        raise ValueError("RAW_DISCOVERY_DUPLICATE_SAMPLE_ID")
    if fixed_raw_ids:
        missing_raw = [raw_id for raw_id in fixed_raw_ids if raw_id not in records_by_id]
        if missing_raw:
            raise ValueError(
                "FIXED_SAMPLE_MANIFEST_RAW_IDS_NOT_DISCOVERED:"
                + ",".join(missing_raw[:20])
            )
        records = [records_by_id[raw_id] for raw_id in fixed_raw_ids]
    else:
        records = list(discovered_records)
    if limit > 0:
        records = records[: int(limit)]
    if not records:
        raise RuntimeError(
            f"AIDOCKING_V2_NO_SAMPLES_DISCOVERED:{Path(raw_root).expanduser().resolve()}"
        )
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    worker_count = max(1, int(workers))
    tasks = [
        (
            record,
            Path(raw_root).expanduser().resolve(),
            root,
            release,
            authority.get(record.raw_sample_id),
            recover_incomplete,
        )
        for record in records
    ]
    progress_every = max(1, int(progress_every))
    results_by_id: dict[str, tuple[bool, dict[str, Any]]] = {}
    if worker_count == 1 or len(tasks) == 1:
        supervisor_report = {
            "contract": AIDOCKING_EXECUTION_SUPERVISOR_CONTRACT,
            "mode": "serial",
            "sample_timeout_sec": float(sample_timeout_sec),
            "supervisor_poll_sec": float(supervisor_poll_sec),
            "terminate_grace_sec": float(terminate_grace_sec),
            "max_tasks_per_worker": int(max_tasks_per_worker),
            "timeout_n": 0,
            "worker_crash_n": 0,
            "worker_recycle_n": 0,
        }
    else:
        supervisor_report = None
    if worker_count == 1 or len(tasks) == 1:
        for completed, task in enumerate(tasks, 1):
            result = _publish_aidocking_task(task)
            raw_id = str(task[0].raw_sample_id)
            results_by_id[raw_id] = result
            if completed % progress_every == 0 or completed == len(tasks):
                print(
                    "[AIDOCKING_PROGRESS] "
                    f"completed={completed}/{len(tasks)} workers=1",
                    flush=True,
                )
    else:
        results_by_id, supervisor_report = _run_aidocking_tasks_bounded(
            tasks,
            workers=min(worker_count, len(tasks)),
            sample_timeout_sec=sample_timeout_sec,
            supervisor_poll_sec=supervisor_poll_sec,
            terminate_grace_sec=terminate_grace_sec,
            max_tasks_per_worker=max_tasks_per_worker,
            progress_every=progress_every,
        )
    for record in records:
        ok, payload = results_by_id[record.raw_sample_id]
        (rows if ok else failures).append(payload)
    decision_counts = {
        decision: sum(
            int(str(row.get("ligand_decision_status", "")) == decision)
            for row in rows
        )
        for decision in sorted(_PUBLISHABLE_LIGAND_DECISIONS)
    }
    capability_counts = {
        capability: sum(
            int(str(row.get("docking_capability", "")) == capability)
            for row in rows
        )
        for capability in (
            DockingCapability.FLEXIBLE_APO_TO_HOLO.value,
            DockingCapability.RIGID_HOLO_RECEPTOR.value,
        )
    }
    summary = {
        "contract_version": AIDOCKING_V2_CONTRACT,
        "dataset": dataset_id,
        "dataset_adapter_protocol": str(adapter.protocol),
        "release": release,
        "raw_root": str(Path(raw_root).expanduser().resolve()),
        "n_discovered": n_raw_discovered,
        "n_selected": len(records),
        "n_authority_rows_loaded": len(authority),
        "n_authority_rows_selected": sum(
            int(record.raw_sample_id in authority) for record in records
        ),
        "selection_limit": int(limit),
        "fixed_sample_manifest_sha256": fixed_manifest_sha256,
        "authority_manifest_sha256": (
            sha256_file(Path(authority_manifest).expanduser().resolve())
            if authority_manifest
            else ""
        ),
        "n_published": len(rows),
        "n_failed": len(failures),
        "execution_workers": min(worker_count, len(tasks)),
        "execution_supervisor": supervisor_report,
        "recovery_history": recovery_history,
        "ligand_admission_contract": AIDOCKING_LIGAND_ADMISSION_CONTRACT,
        "ligand_decision_counts": decision_counts,
        "docking_capability_counts": capability_counts,
        "samples": [
            {
                "sample_uid": row["sample_uid"],
                "source_snapshot_uid": row["source_snapshot_uid"],
                "build_uid": row["build_uid"],
                "raw_sample_id": row["raw_sample_id"],
                "sample_directory": row["sample_directory"],
                "ligand_decision_status": row["ligand_decision_status"],
                "protein_input_state": row["protein_input_state"],
                "docking_capability": row["docking_capability"],
                "sample_manifest_sha256": row["sample_manifest_sha256"],
            }
            for row in rows
        ],
        "failures": failures,
    }
    sample_index = summary["samples"]
    summary["sample_manifest_sha256"] = sha256_bytes(
        canonical_json_bytes(sample_index)
    )
    root_protocol_bundle = {
        "aidocking": AIDOCKING_V2_CONTRACT,
        "ligand_admission": AIDOCKING_LIGAND_ADMISSION_CONTRACT,
        "execution_supervisor": AIDOCKING_EXECUTION_SUPERVISOR_CONTRACT,
    }
    root_software_versions = runtime_versions()
    root_build_parameters = {
        "dataset": dataset_id,
        "dataset_adapter_protocol": str(adapter.protocol),
        "release": release,
        "selection_limit": int(limit),
        "fixed_sample_manifest_sha256": fixed_manifest_sha256,
        "authority_manifest_sha256": summary["authority_manifest_sha256"],
        "n_raw_discovered": n_raw_discovered,
        "n_selected": len(records),
        "sample_timeout_sec": float(sample_timeout_sec),
        "supervisor_poll_sec": float(supervisor_poll_sec),
        "terminate_grace_sec": float(terminate_grace_sec),
        "max_tasks_per_worker": int(max_tasks_per_worker),
    }
    summary["root_protocol_bundle"] = root_protocol_bundle
    summary["root_software_versions"] = root_software_versions
    summary["root_build_parameters"] = root_build_parameters
    summary["root_build_uid"] = build_uid(
        manifest_sha256=str(summary["sample_manifest_sha256"]),
        protocol_bundle=root_protocol_bundle,
        software_versions=root_software_versions,
        build_parameters=root_build_parameters,
    )
    _write_bytes(root / "build_report.json", canonical_json_bytes(summary))
    if failures:
        reason_counts = Counter(
            str(row.get("reason", "<missing-reason>")) for row in failures
        )
        print(
            "[AIDOCKING_FAILURE_SUMMARY] "
            f"n_failed={len(failures)} unique_reasons={len(reason_counts)}",
            flush=True,
        )
        for reason, count in sorted(
            reason_counts.items(), key=lambda item: (-item[1], item[0])
        ):
            print(
                f"[AIDOCKING_FAILURE_REASON] count={count} reason={reason}",
                flush=True,
            )
        for row in failures:
            print(
                "[AIDOCKING_FAILED_SAMPLE] "
                f"raw_sample_id={row.get('raw_sample_id', '<missing-id>')} "
                f"reason={row.get('reason', '<missing-reason>')}",
                flush=True,
            )
        raise RuntimeError(
            f"AIDOCKING_V2_BUILD_FAILED n_failed={len(failures)} report={root / 'build_report.json'}"
        )
    pending = root / ".root_manifest.pending.json"
    _write_bytes(pending, canonical_json_bytes(summary))
    # Validate the exact pending root index before making it visible as the
    # publication marker.  A failed verifier must never leave a formally
    # published-but-invalid root_manifest.json behind.
    publication_verify = verify_aidocking_v2_root(
        root,
        root_manifest_path=pending,
    )
    os.replace(pending, root / "root_manifest.json")
    return dict(summary) | {"publication_verify": publication_verify}
