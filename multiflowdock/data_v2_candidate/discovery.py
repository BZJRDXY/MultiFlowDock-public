from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable

from .identity import sample_uid, sha256_file, source_snapshot_uid


class DatasetKind(str, Enum):
    APO2MOL = "apo2mol"
    APOBIND = "apobind"


class ProteinInputState(str, Enum):
    APO = "APO"
    HOLO = "HOLO"


class DockingCapability(str, Enum):
    FLEXIBLE_APO_TO_HOLO = "FLEXIBLE_APO_TO_HOLO"
    RIGID_HOLO_RECEPTOR = "RIGID_HOLO_RECEPTOR"


class DiscoveryReason(str, Enum):
    OK = "OK"
    SAMPLE_DIR_NOT_DIRECTORY = "SAMPLE_DIR_NOT_DIRECTORY"
    MISSING_APO = "MISSING_APO"
    AMBIGUOUS_APO = "AMBIGUOUS_APO"
    MISSING_HOLO = "MISSING_HOLO"
    AMBIGUOUS_HOLO = "AMBIGUOUS_HOLO"
    MISSING_LIGAND = "MISSING_LIGAND"
    AMBIGUOUS_LIGAND = "AMBIGUOUS_LIGAND"
    WRONG_NAMED_LIGAND_ONLY = "WRONG_NAMED_LIGAND_ONLY"


@dataclass(frozen=True)
class CandidateRecord:
    dataset: str
    release: str
    raw_sample_id: str
    component_identity: str
    component_identity_kind: str
    sample_uid_status: str
    sample_uid: str
    reason_code: str
    apo_candidate: str
    apo_added_candidate: str
    holo_candidate: str
    ligand_identity_candidate: str
    ligand_target_candidate: str
    apo_candidates: tuple[str, ...]
    holo_candidates: tuple[str, ...]
    ligand_candidates: tuple[str, ...]
    source_candidate_hashes: tuple[dict[str, str], ...]
    source_snapshot_uid: str
    apo_sha256: str
    apo_added_sha256: str
    holo_sha256: str
    ligand_sha256: str
    protein_input_candidate: str = ""
    protein_target_candidate: str = ""
    protein_input_state: str = ProteinInputState.APO.value
    docking_capability: str = DockingCapability.FLEXIBLE_APO_TO_HOLO.value
    dataset_adapter_protocol: str = "legacy-candidate-record-v1"

    def as_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def _existing_sorted(paths: Sequence[Path]) -> tuple[Path, ...]:
    return tuple(sorted((p for p in paths if p.is_file()), key=lambda x: x.name))


def _hash_or_blank(path: Path | None) -> str:
    return sha256_file(path) if path is not None and path.is_file() else ""


def build_candidate_record(
    *,
    dataset: DatasetKind | str,
    release: str,
    raw_sample_id: str,
    component_identity: str,
    component_identity_kind: str,
    sample_uid_status: str,
    reason: DiscoveryReason,
    apo: Path | None,
    apo_added: Path | None,
    holo: Path | None,
    ligand: Path | None,
    ligand_identity: Path | None = None,
    ligand_target: Path | None = None,
    apo_candidates: Sequence[Path] = (),
    holo_candidates: Sequence[Path] = (),
    ligand_candidates: Sequence[Path] = (),
    protein_input: Path | None = None,
    protein_target: Path | None = None,
    protein_input_state: ProteinInputState = ProteinInputState.APO,
    docking_capability: DockingCapability = DockingCapability.FLEXIBLE_APO_TO_HOLO,
    dataset_adapter_protocol: str = "builtin-explicit-layout-v1",
) -> CandidateRecord:
    dataset_id = dataset.value if isinstance(dataset, DatasetKind) else str(dataset)
    dataset_id = dataset_id.strip().lower()
    if not dataset_id:
        raise ValueError("dataset id is empty")
    suid = sample_uid(
        dataset=dataset_id,
        release=release,
        raw_sample_id=raw_sample_id,
        component_identity=component_identity,
    )
    source_rows: list[dict[str, str]] = []
    candidate_hashes: list[dict[str, str]] = []
    grouped = (
        ("apo", _existing_sorted(tuple(apo_candidates))),
        ("holo", _existing_sorted(tuple(holo_candidates))),
        ("ligand", _existing_sorted(tuple(ligand_candidates))),
    )
    for role, paths in grouped:
        for path in paths:
            digest = sha256_file(path)
            locator_role = f"{role}_candidate:{path.name}"
            source_rows.append({"role": locator_role, "content_sha256": digest})
            candidate_hashes.append(
                {
                    "role": role,
                    "candidate_name": path.name,
                    "candidate_path": str(path),
                    "content_sha256": digest,
                }
            )
    if apo_added is not None and apo_added.is_file():
        digest = sha256_file(apo_added)
        source_rows.append(
            {"role": f"apo_added_candidate:{apo_added.name}", "content_sha256": digest}
        )
        candidate_hashes.append(
            {
                "role": "apo_added",
                "candidate_name": apo_added.name,
                "candidate_path": str(apo_added),
                "content_sha256": digest,
            }
        )
    ssuid = source_snapshot_uid(sample_uid_value=suid, sources=source_rows)
    selected_ligand_identity = ligand_identity or ligand
    selected_ligand_target = ligand_target or ligand
    return CandidateRecord(
        dataset=dataset_id,
        release=release,
        raw_sample_id=raw_sample_id,
        component_identity=component_identity,
        component_identity_kind=component_identity_kind,
        sample_uid_status=sample_uid_status,
        sample_uid=suid,
        reason_code=reason.value,
        apo_candidate=str(apo) if apo else "",
        apo_added_candidate=str(apo_added) if apo_added else "",
        holo_candidate=str(holo) if holo else "",
        ligand_identity_candidate=(
            str(selected_ligand_identity) if selected_ligand_identity else ""
        ),
        ligand_target_candidate=(
            str(selected_ligand_target) if selected_ligand_target else ""
        ),
        apo_candidates=tuple(str(p) for p in _existing_sorted(tuple(apo_candidates))),
        holo_candidates=tuple(str(p) for p in _existing_sorted(tuple(holo_candidates))),
        ligand_candidates=tuple(str(p) for p in _existing_sorted(tuple(ligand_candidates))),
        source_candidate_hashes=tuple(
            sorted(
                candidate_hashes,
                key=lambda x: (x["role"], x["candidate_name"], x["content_sha256"]),
            )
        ),
        source_snapshot_uid=ssuid,
        apo_sha256=_hash_or_blank(apo),
        apo_added_sha256=_hash_or_blank(apo_added),
        holo_sha256=_hash_or_blank(holo),
        ligand_sha256=_hash_or_blank(selected_ligand_target),
        protein_input_candidate=str(protein_input or apo or ""),
        protein_target_candidate=str(protein_target or holo or ""),
        protein_input_state=protein_input_state.value,
        docking_capability=docking_capability.value,
        dataset_adapter_protocol=str(dataset_adapter_protocol),
    )


def discover_apo2mol_sample(sample_dir: str | Path, *, release: str) -> CandidateRecord:
    d = Path(sample_dir)
    raw_id = d.name
    component_identity = "CANDIDATE_SINGLE_LIGAND_SLOT"
    component_identity_kind = "DATASET_SINGLE_LIGAND_SLOT_CANDIDATE"
    sample_uid_status = "CANDIDATE_ONLY_COMPONENT_AUTHORITY_UNRESOLVED"
    if not d.is_dir():
        return build_candidate_record(
            dataset=DatasetKind.APO2MOL,
            release=release,
            raw_sample_id=raw_id,
            component_identity=component_identity,
            component_identity_kind=component_identity_kind,
            sample_uid_status=sample_uid_status,
            reason=DiscoveryReason.SAMPLE_DIR_NOT_DIRECTORY,
            apo=None,
            apo_added=None,
            holo=None,
            ligand=None,
        )
    apo_path = d / "receptor_apo_prot.pdb"
    holo_path = d / "receptor_holo_prot.pdb"
    apo_candidates = _existing_sorted((apo_path,))
    holo_candidates = _existing_sorted((holo_path,))
    ligand_candidates = _existing_sorted(
        tuple(p for p in d.glob("*.sdf") if not p.name.startswith("."))
    )
    if len(apo_candidates) == 0:
        reason = DiscoveryReason.MISSING_APO
    elif len(apo_candidates) > 1:
        reason = DiscoveryReason.AMBIGUOUS_APO
    elif len(holo_candidates) == 0:
        reason = DiscoveryReason.MISSING_HOLO
    elif len(holo_candidates) > 1:
        reason = DiscoveryReason.AMBIGUOUS_HOLO
    elif len(ligand_candidates) == 0:
        reason = DiscoveryReason.MISSING_LIGAND
    elif len(ligand_candidates) > 1:
        reason = DiscoveryReason.AMBIGUOUS_LIGAND
    else:
        reason = DiscoveryReason.OK
    apo = apo_candidates[0] if len(apo_candidates) == 1 else None
    holo = holo_candidates[0] if len(holo_candidates) == 1 else None
    ligand = ligand_candidates[0] if len(ligand_candidates) == 1 else None
    return build_candidate_record(
        dataset=DatasetKind.APO2MOL,
        release=release,
        raw_sample_id=raw_id,
        component_identity=component_identity,
        component_identity_kind=component_identity_kind,
        sample_uid_status=sample_uid_status,
        reason=reason,
        apo=apo,
        apo_added=None,
        holo=holo,
        ligand=ligand,
        apo_candidates=apo_candidates,
        holo_candidates=holo_candidates,
        ligand_candidates=ligand_candidates,
    )


def discover_apobind_sample(sample_dir: str | Path, *, release: str) -> CandidateRecord:
    d = Path(sample_dir)
    raw_id = d.name
    exact_ligand_name = f"{raw_id}_ligand.sdf"
    component_identity = f"raw-ligand-file-role:{exact_ligand_name}"
    component_identity_kind = "RAW_LIGAND_FILE_ROLE_CANDIDATE"
    sample_uid_status = "CANDIDATE_ONLY_COMPONENT_AUTHORITY_UNRESOLVED"
    if not d.is_dir():
        return build_candidate_record(
            dataset=DatasetKind.APOBIND,
            release=release,
            raw_sample_id=raw_id,
            component_identity=component_identity,
            component_identity_kind=component_identity_kind,
            sample_uid_status=sample_uid_status,
            reason=DiscoveryReason.SAMPLE_DIR_NOT_DIRECTORY,
            apo=None,
            apo_added=None,
            holo=None,
            ligand=None,
        )
    apo_path = d / f"{raw_id}_apo.pdb"
    apo_added_path = d / f"{raw_id}_apo_added.pdb"
    exact_holos = (
        d / f"{raw_id}_protein_nowat.pdb",
        d / f"{raw_id}_protein.pdb",
    )
    exact_ligand = d / exact_ligand_name
    apo_candidates = _existing_sorted((apo_path,))
    holo_candidates = _existing_sorted(exact_holos)
    preferred_holo = (
        exact_holos[0]
        if exact_holos[0].is_file()
        else exact_holos[1]
        if exact_holos[1].is_file()
        else None
    )
    all_sdfs = _existing_sorted(tuple(d.glob("*.sdf")))
    exact_ligand_exists = exact_ligand.is_file()
    wrong_named = tuple(p for p in all_sdfs if p != exact_ligand)
    if len(apo_candidates) == 0:
        reason = DiscoveryReason.MISSING_APO
    elif len(apo_candidates) > 1:
        reason = DiscoveryReason.AMBIGUOUS_APO
    elif len(holo_candidates) == 0:
        reason = DiscoveryReason.MISSING_HOLO
    elif not exact_ligand_exists and wrong_named:
        reason = DiscoveryReason.WRONG_NAMED_LIGAND_ONLY
    elif not exact_ligand_exists:
        reason = DiscoveryReason.MISSING_LIGAND
    elif len(all_sdfs) > 1:
        # The exact file exists, but additional ligand candidates are present.
        reason = DiscoveryReason.AMBIGUOUS_LIGAND
    else:
        reason = DiscoveryReason.OK
    apo = apo_candidates[0] if len(apo_candidates) == 1 else None
    # APObind owns an explicit dataset rule: protein_nowat is preferred and
    # protein is its sole fallback. Their simultaneous presence is not an
    # ambiguity and must not depend on lexical file ordering.
    holo = preferred_holo
    ligand = exact_ligand if exact_ligand_exists and len(all_sdfs) == 1 else None
    return build_candidate_record(
        dataset=DatasetKind.APOBIND,
        release=release,
        raw_sample_id=raw_id,
        component_identity=component_identity,
        component_identity_kind=component_identity_kind,
        sample_uid_status=sample_uid_status,
        reason=reason,
        apo=apo,
        apo_added=apo_added_path if apo_added_path.is_file() else None,
        holo=holo,
        ligand=ligand,
        apo_candidates=apo_candidates,
        holo_candidates=holo_candidates,
        ligand_candidates=all_sdfs,
    )


@runtime_checkable
class DatasetAdapter(Protocol):
    """Small extension point for RAW layouts.

    The generic AIDocking publisher owns chemistry validation, component
    filtering, provenance and atomic publication.  An adapter owns only RAW
    sample discovery and role assignment.  New datasets therefore add one
    adapter instead of branching the production builder.
    """

    dataset_id: str
    protocol: str

    def discover_sample(self, sample_dir: str | Path, *, release: str) -> CandidateRecord:
        ...


@dataclass(frozen=True)
class _FunctionDatasetAdapter:
    dataset_id: str
    protocol: str
    discover: Callable[..., CandidateRecord]

    def discover_sample(self, sample_dir: str | Path, *, release: str) -> CandidateRecord:
        return self.discover(sample_dir, release=release)


_DATASET_ADAPTERS: dict[str, DatasetAdapter] = {}


def register_dataset_adapter(
    adapter: DatasetAdapter,
    *,
    replace: bool = False,
) -> None:
    dataset_id = str(adapter.dataset_id).strip().lower()
    if not dataset_id:
        raise ValueError("dataset adapter has empty dataset_id")
    if dataset_id in _DATASET_ADAPTERS and not replace:
        raise ValueError(f"dataset adapter already registered: {dataset_id}")
    _DATASET_ADAPTERS[dataset_id] = adapter


def get_dataset_adapter(dataset: DatasetKind | str) -> DatasetAdapter:
    dataset_id = dataset.value if isinstance(dataset, DatasetKind) else str(dataset)
    dataset_id = dataset_id.strip().lower()
    try:
        return _DATASET_ADAPTERS[dataset_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown dataset adapter={dataset_id!r}; "
            f"registered={sorted(_DATASET_ADAPTERS)}"
        ) from exc


def registered_dataset_adapters() -> tuple[str, ...]:
    return tuple(sorted(_DATASET_ADAPTERS))


def iter_candidate_records(
    root: str | Path,
    *,
    dataset: DatasetKind | str,
    release: str,
) -> list[CandidateRecord]:
    root_p = Path(root)
    if not root_p.is_dir():
        return []
    adapter = get_dataset_adapter(dataset)
    records = []
    for d in sorted(root_p.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        record = adapter.discover_sample(d, release=release)
        if str(record.dataset).strip().lower() != str(adapter.dataset_id).strip().lower():
            raise ValueError(
                "dataset adapter returned mismatched dataset id: "
                f"adapter={adapter.dataset_id!r} record={record.dataset!r}"
            )
        if record.dataset_adapter_protocol != str(adapter.protocol):
            record = dataclasses.replace(
                record,
                dataset_adapter_protocol=str(adapter.protocol),
            )
        records.append(record)
    return sorted(records, key=lambda x: (x.dataset, x.release, x.raw_sample_id))


register_dataset_adapter(
    _FunctionDatasetAdapter(
        dataset_id=DatasetKind.APO2MOL.value,
        protocol="apo2mol-explicit-layout-v2",
        discover=discover_apo2mol_sample,
    )
)
register_dataset_adapter(
    _FunctionDatasetAdapter(
        dataset_id=DatasetKind.APOBIND.value,
        protocol="apobind-explicit-layout-v2",
        discover=discover_apobind_sample,
    )
)
