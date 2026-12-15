from __future__ import annotations

import csv
import gzip
import json
import os
import platform
import re
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

try:
    import gemmi
except Exception:  # pragma: no cover
    gemmi = None

from .identity import sha256_file


RCSB_ENTRY_MMCIF_BASE_URL = "https://files.rcsb.org/download"
AUTHORITY_SOURCE_MANIFEST_CONTRACT = (
    "coflowdock-apobind-authority-source-bundle-v1"
)
_LEGACY_PDB_ID = re.compile(r"^[0-9][a-z0-9]{3}$")


@dataclass(frozen=True)
class AuthorityEntryRequest:
    raw_sample_id: str
    pdb_entry_id: str


def _require_gemmi() -> None:
    if gemmi is None:
        raise RuntimeError("gemmi is required for APObind authority preparation")


def _manifest_rows(path: Path) -> list[Any]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            payload = payload.get("samples", payload.get("rows"))
        if not isinstance(payload, list):
            raise TypeError("FIXED_SAMPLE_MANIFEST_JSON_LIST_REQUIRED")
        return list(payload)
    if suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=delimiter))
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _normalize_legacy_pdb_id(value: Any) -> str:
    entry_id = str(value).strip().lower()
    if not _LEGACY_PDB_ID.fullmatch(entry_id):
        raise ValueError(f"INVALID_OR_UNSUPPORTED_PDB_ENTRY_ID:{value!r}")
    return entry_id


def load_authority_entry_requests(
    fixed_sample_manifest: str | Path,
) -> tuple[list[AuthorityEntryRequest], str]:
    """Load fixed samples without guessing a PDB entry from a compound ID.

    A plain four-character APObind sample ID is accepted because it is already
    an exact legacy PDB entry identifier.  Any other sample naming scheme must
    provide an explicit ``pdb_entry_id`` column.
    """

    path = Path(fixed_sample_manifest).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = _manifest_rows(path)
    requests: list[AuthorityEntryRequest] = []
    seen: set[str] = set()
    for row_no, row in enumerate(rows, 1):
        if isinstance(row, Mapping):
            raw_sample_id = str(row.get("raw_sample_id", "")).strip()
            explicit_entry_id = str(row.get("pdb_entry_id", "")).strip()
        else:
            raw_sample_id = str(row).strip()
            explicit_entry_id = ""
        if not raw_sample_id:
            raise ValueError(
                f"FIXED_SAMPLE_MANIFEST_EMPTY_RAW_SAMPLE_ID:row={row_no}"
            )
        if raw_sample_id in seen:
            raise ValueError(
                f"FIXED_SAMPLE_MANIFEST_DUPLICATE_RAW_SAMPLE_ID:{raw_sample_id}"
            )
        seen.add(raw_sample_id)
        if explicit_entry_id:
            pdb_entry_id = _normalize_legacy_pdb_id(explicit_entry_id)
        elif _LEGACY_PDB_ID.fullmatch(raw_sample_id.lower()):
            pdb_entry_id = raw_sample_id.lower()
        else:
            raise ValueError(
                "APOBIND_PDB_ENTRY_ID_REQUIRED_FOR_NONCANONICAL_SAMPLE_ID:"
                f"row={row_no}:raw_sample_id={raw_sample_id!r}"
            )
        requests.append(
            AuthorityEntryRequest(
                raw_sample_id=raw_sample_id,
                pdb_entry_id=pdb_entry_id,
            )
        )
    if not requests:
        raise ValueError("FIXED_SAMPLE_MANIFEST_EMPTY")
    return requests, sha256_file(path)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )


def _entry_block(path: Path):
    _require_gemmi()
    doc = gemmi.cif.read(str(path))
    if len(doc) != 1:
        raise ValueError(f"ENTRY_MMCIF_EXPECTED_ONE_BLOCK:{path}:blocks={len(doc)}")
    return doc.sole_block()


def _declared_entry_id(block: Any) -> str:
    declared = str(block.find_value("_entry.id") or "").strip().lower()
    if not declared:
        declared = str(block.name).strip().lower()
    if declared.startswith("data_"):
        declared = declared[5:]
    return declared


def validate_entry_mmcif(path: str | Path, *, expected_entry_id: str) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    expected = _normalize_legacy_pdb_id(expected_entry_id)
    try:
        with gzip.open(resolved, "rb") as handle:
            while handle.read(1024 * 1024):
                pass
    except Exception as exc:
        raise ValueError(
            f"ENTRY_MMCIF_GZIP_INVALID:{resolved}:{type(exc).__name__}:{exc}"
        ) from exc
    block = _entry_block(resolved)
    declared = _declared_entry_id(block)
    if declared != expected:
        raise ValueError(
            f"ENTRY_MMCIF_ID_MISMATCH:path={resolved}:actual={declared!r}:"
            f"expected={expected!r}"
        )
    return {
        "pdb_entry_id": expected,
        "declared_entry_id": declared,
        "entry_mmcif_path": str(resolved),
        "entry_mmcif_sha256": sha256_file(resolved),
        "entry_mmcif_size": resolved.stat().st_size,
    }


def _download_one_entry(
    *,
    entry_id: str,
    destination: Path,
    base_url: str,
    timeout_sec: float,
    retries: int,
    opener: Callable[..., Any],
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/{entry_id}.cif.gz"
    if destination.exists():
        result = validate_entry_mmcif(
            destination,
            expected_entry_id=entry_id,
        )
        return result | {"download_url": url, "reused": True}
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp = destination.with_name(
            f".{destination.stem}.{uuid.uuid4().hex}.tmp.cif.gz"
        )
        try:
            with opener(url, timeout=timeout_sec) as response, tmp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            result = validate_entry_mmcif(tmp, expected_entry_id=entry_id)
            os.replace(tmp, destination)
            return (
                result
                | {
                    "entry_mmcif_path": str(destination.resolve()),
                    "download_url": url,
                    "reused": False,
                    "attempt": attempt,
                }
            )
        except Exception as exc:
            last_error = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < retries:
                time.sleep(min(2.0 ** (attempt - 1), 8.0))
    assert last_error is not None
    raise RuntimeError(
        f"ENTRY_MMCIF_DOWNLOAD_FAILED:{entry_id}:{url}:"
        f"{type(last_error).__name__}:{last_error}"
    ) from last_error


def _entry_nonpolymer_comp_ids(path: Path) -> set[str]:
    block = _entry_block(path)
    values = block.find_values("_pdbx_entity_nonpoly.comp_id")
    return {
        str(value).strip().upper()
        for value in values
        if str(value).strip() not in {"", ".", "?"}
    }


def extract_ccd_subset(
    *,
    components_cif_gz: str | Path,
    component_ids: set[str],
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Parse the consolidated CCD once and publish one file per component."""

    _require_gemmi()
    source = Path(components_cif_gz).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    doc = gemmi.cif.read(str(source))
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for comp_id in sorted(component_ids):
        block = doc.find_block(comp_id) or doc.find_block(comp_id.upper())
        if block is None:
            missing.append(comp_id)
            continue
        path = out / f"{comp_id}.cif"
        text = block.as_string()
        if not text.endswith("\n"):
            text += "\n"
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            if existing != text:
                raise FileExistsError(
                    f"CCD_SUBSET_COMPONENT_EXISTS_WITH_DIFFERENT_CONTENT:{path}"
                )
        else:
            _atomic_write_text(path, text)
        rows.append(
            {
                "comp_id": comp_id,
                "relative_path": f"ccd_subset/{path.name}",
                "content_sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    if missing:
        raise ValueError(
            "CCD_COMPONENTS_MISSING_FROM_CONSOLIDATED_SNAPSHOT:"
            + ",".join(missing)
        )
    return rows


def prepare_apobind_authority_sources(
    *,
    fixed_sample_manifest: str | Path,
    components_cif_gz: str | Path,
    output_root: str | Path,
    workers: int = 24,
    base_url: str = RCSB_ENTRY_MMCIF_BASE_URL,
    timeout_sec: float = 60.0,
    retries: int = 3,
    expected_components_sha256: str = "",
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    requests, fixed_manifest_sha256 = load_authority_entry_requests(
        fixed_sample_manifest
    )
    workers = int(workers)
    if workers < 1 or workers > 24:
        raise ValueError("workers must be in [1, 24]")
    retries = int(retries)
    if retries < 1:
        raise ValueError("retries must be >= 1")
    components_path = Path(components_cif_gz).expanduser().resolve()
    if not components_path.is_file():
        raise FileNotFoundError(components_path)
    components_sha256 = sha256_file(components_path)
    expected_components_sha256 = str(expected_components_sha256).strip().lower()
    if expected_components_sha256:
        if (
            len(expected_components_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_components_sha256)
        ):
            raise ValueError("EXPECTED_COMPONENTS_SHA256_INVALID")
        if components_sha256 != expected_components_sha256:
            raise ValueError(
                "COMPONENTS_CIF_SHA256_MISMATCH:"
                f"actual={components_sha256}:expected={expected_components_sha256}"
            )
    root = Path(output_root).expanduser().resolve()
    final_manifest = root / "authority_source_manifest.json"
    if final_manifest.exists():
        raise FileExistsError(
            f"APOBIND_AUTHORITY_SOURCE_BUNDLE_ALREADY_PUBLISHED:{final_manifest}"
        )
    root.mkdir(parents=True, exist_ok=True)
    entries_root = root / "entry_mmcif"
    entries_root.mkdir(parents=True, exist_ok=True)

    unique_entry_ids = sorted({request.pdb_entry_id for request in requests})
    downloaded: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(unique_entry_ids))) as pool:
        future_by_id = {
            pool.submit(
                _download_one_entry,
                entry_id=entry_id,
                destination=entries_root / f"{entry_id}.cif.gz",
                base_url=base_url,
                timeout_sec=float(timeout_sec),
                retries=retries,
                opener=opener,
            ): entry_id
            for entry_id in unique_entry_ids
        }
        for future in as_completed(future_by_id):
            entry_id = future_by_id[future]
            downloaded[entry_id] = future.result()

    component_ids: set[str] = set()
    for entry_id in unique_entry_ids:
        component_ids.update(
            _entry_nonpolymer_comp_ids(
                Path(downloaded[entry_id]["entry_mmcif_path"])
            )
        )
    if not component_ids:
        raise ValueError("NO_NONPOLYMER_COMPONENTS_FOUND_IN_FIXED_ENTRY_MMCIF")
    ccd_rows = extract_ccd_subset(
        components_cif_gz=components_path,
        component_ids=component_ids,
        output_dir=root / "ccd_subset",
    )

    index_path = root / "entry_index.tsv"
    lines = [
        "raw_sample_id\tpdb_entry_id\tentry_mmcif_path\t"
        "entry_mmcif_sha256\tdownload_url"
    ]
    for request in requests:
        row = downloaded[request.pdb_entry_id]
        lines.append(
            "\t".join(
                [
                    request.raw_sample_id,
                    request.pdb_entry_id,
                    str(row["entry_mmcif_path"]),
                    str(row["entry_mmcif_sha256"]),
                    str(row["download_url"]),
                ]
            )
        )
    _atomic_write_text(index_path, "\n".join(lines) + "\n")

    manifest: dict[str, Any] = {
        "contract_version": AUTHORITY_SOURCE_MANIFEST_CONTRACT,
        "fixed_sample_manifest": str(
            Path(fixed_sample_manifest).expanduser().resolve()
        ),
        "fixed_sample_manifest_sha256": fixed_manifest_sha256,
        "components_cif_gz": str(components_path),
        "components_cif_gz_sha256": components_sha256,
        "entry_download_base_url": base_url,
        "entry_index_tsv": str(index_path.resolve()),
        "entry_index_sha256": sha256_file(index_path),
        "n_samples": len(requests),
        "n_unique_entries": len(unique_entry_ids),
        "n_ccd_components": len(ccd_rows),
        "entries": [downloaded[entry_id] for entry_id in unique_entry_ids],
        "ccd_components": ccd_rows,
        "official_source_basis": {
            "entry_mmcif": "RCSB PDB official file download service",
            "ccd": "user-supplied wwPDB consolidated components.cif.gz snapshot",
        },
        "software_versions": {
            "python": sys.version.split()[0],
            "gemmi": getattr(gemmi, "__version__", "unknown"),
            "platform": platform.platform(),
        },
    }
    _atomic_write_json(final_manifest, manifest)
    return manifest
