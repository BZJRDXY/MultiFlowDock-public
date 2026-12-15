from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import queue
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from rdkit import RDLogger

from .chemistry import compare_ligand_chemistry, identity_graph_from_mol, parse_ligand_identity
from .discovery import (
    DatasetKind,
    DiscoveryReason,
    discover_apo2mol_sample,
    discover_apobind_sample,
)
from .identity import canonical_json_bytes, runtime_versions, sha256_bytes, sha256_file
from .mmcif_ccd import audit_ccd_recovery_feasibility
from .protein_audit import audit_raw_apo_vs_added
from .selection import load_fixed_sample_manifest


REQUIRED_SERVER_OUTPUT_PREFIX = Path("/srv/multiflowdock/outputs")
_AUDIT_STAGE_QUEUE: Any | None = None


def _configure_audit_worker(stage_queue: Any | None = None) -> None:
    """Keep each process single-threaded and route chemistry failures to tables."""

    global _AUDIT_STAGE_QUEUE
    _AUDIT_STAGE_QUEUE = stage_queue
    if os.name == "posix":
        # Linux server contract: workers must die if the audit parent is
        # terminated externally instead of getting a Python KeyboardInterrupt.
        import ctypes
        import signal

        parent_pid = os.getppid()
        try:
            libc = ctypes.CDLL(None)
            if libc.prctl(1, signal.SIGTERM) == 0 and os.getppid() != parent_pid:
                os.kill(os.getpid(), signal.SIGTERM)
        except Exception:
            # Parent-side forced cleanup remains the primary portable path.
            pass

    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")


def _report_worker_stage(raw_sample_id: str, stage: str) -> None:
    if _AUDIT_STAGE_QUEUE is None:
        return
    try:
        _AUDIT_STAGE_QUEUE.put_nowait(
            (str(raw_sample_id), str(stage), float(time.monotonic()))
        )
    except Exception:
        # Stage reporting is diagnostic-only and must not change audit truth.
        pass


def _write_json(path: Path, obj: Any) -> None:
    path.write_bytes(canonical_json_bytes(obj) + b"\n")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("wb") as f:
        for row in rows:
            f.write(canonical_json_bytes(dict(row)) + b"\n")


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _write_tsv(path: Path, rows: list[Mapping[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _scalar(row.get(k, "")) for k in fields})


def _load_entry_index(path: str | Path | None) -> dict[str, str]:
    if path is None or not Path(path).is_file():
        return {}
    out: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"raw_sample_id", "entry_mmcif_path"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"entry index missing fields={sorted(required)}")
        for row in reader:
            rid = str(row["raw_sample_id"])
            if rid in out:
                raise ValueError(f"duplicate raw_sample_id in entry index: {rid}")
            raw_value = str(row["entry_mmcif_path"]).strip()
            candidate = Path(raw_value)
            if not candidate.is_absolute():
                candidate = (Path(path).resolve().parent / candidate).resolve()
            out[rid] = str(candidate)
    return out


def _entry_path_for_manifest(value: str | None, index_tsv: str | Path | None) -> str:
    if not value:
        return ""
    path = Path(value)
    if index_tsv is not None:
        try:
            return path.resolve().relative_to(Path(index_tsv).resolve().parent).as_posix()
        except Exception:
            pass
    return str(path)


def _legacy_ligand_path(legacy_root: Path | None, raw_id: str) -> Path | None:
    if legacy_root is None:
        return None
    exact = legacy_root / raw_id / "ligand.sdf"
    return exact if exact.is_file() else None


def _relative_candidate_path(value: str, raw_root: Path) -> str:
    if not value:
        return ""
    try:
        return Path(value).resolve().relative_to(raw_root.resolve()).as_posix()
    except Exception:
        return value


def _nested_get(obj: Mapping[str, Any], *keys: str, default: Any = "") -> Any:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _audit_one_record(
    payload: tuple[
        Any,
        DatasetKind,
        str,
        str,
        dict[str, str],
        str,
        str,
        str,
    ],
    stage_reporter: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Audit one sample in an isolated process.

    The worker returns plain dictionaries so the parent can merge results in
    fixed-manifest order.  This keeps the audit deterministic while allowing
    RDKit/PDB/SDF parsing and source reads to use multiple CPU processes.
    """

    (
        rec,
        dataset,
        raw_root,
        legacy_root,
        entry_index,
        ccd_root,
        entry_index_tsv,
        protein_mapping_mode,
    ) = payload
    raw_root_p = Path(raw_root)
    legacy_root_p = Path(legacy_root) if legacy_root else None
    report_stage = stage_reporter or (lambda _stage: None)
    report_stage("manifest_normalization")
    row = rec.as_dict()
    for path_field in (
        "apo_candidate",
        "apo_added_candidate",
        "holo_candidate",
        "ligand_identity_candidate",
        "ligand_target_candidate",
    ):
        row[path_field] = _relative_candidate_path(
            str(row.get(path_field, "")), raw_root_p
        )
    for list_field in ("apo_candidates", "holo_candidates", "ligand_candidates"):
        row[list_field] = [
            _relative_candidate_path(str(value), raw_root_p)
            for value in row.get(list_field, [])
        ]
    normalized_hash_rows = []
    for item in row.get("source_candidate_hashes", []):
        normalized = dict(item)
        normalized["candidate_path"] = _relative_candidate_path(
            str(normalized.get("candidate_path", "")), raw_root_p
        )
        normalized_hash_rows.append(normalized)
    row["source_candidate_hashes"] = normalized_hash_rows

    ligand_path = (
        Path(rec.ligand_identity_candidate)
        if rec.ligand_identity_candidate
        else None
    )
    parse_result = None
    identity_graph_status = "NOT_EVALUATED_DISCOVERY_REASON"
    identity_rows: list[dict[str, Any]] = []
    if ligand_path is not None and ligand_path.is_file():
        report_stage("ligand_identity_parse")
        parse_result, mol = parse_ligand_identity(ligand_path)
        row.update(
            {f"ligand_parser_{k}": v for k, v in parse_result.as_dict().items()}
        )
        if mol is not None:
            try:
                report_stage("identity_graph")
                graph = identity_graph_from_mol(mol)
                identity_graph_status = "PASS_IDENTITY_ONLY_NO_TARGET_OPEN"
                identity_rows.append(
                    {
                        "sample_uid": rec.sample_uid,
                        "status": identity_graph_status,
                        "atom_count": len(graph["lig_atom_atomic_num"]),
                        "bond_edge_count": len(graph["lig_bond_edge_index"]),
                        "target_opened": False,
                    }
                )
            except Exception as exc:
                identity_graph_status = f"FAIL:{type(exc).__name__}:{exc}"
    else:
        row["ligand_parser_status"] = "NOT_EVALUATED_MISSING_SOURCE"
    row["identity_graph_status"] = identity_graph_status

    legacy_ligand = _legacy_ligand_path(legacy_root_p, rec.raw_sample_id)
    if ligand_path is not None and ligand_path.is_file() and legacy_ligand is not None:
        report_stage("legacy_chemistry_compare")
        comp = compare_ligand_chemistry(ligand_path, legacy_ligand)
        chemistry_row = {
            "sample_uid": rec.sample_uid,
            "raw_sample_id": rec.raw_sample_id,
            **comp,
        }
    else:
        chemistry_row = {
            "sample_uid": rec.sample_uid,
            "raw_sample_id": rec.raw_sample_id,
            "source_parser_status": "NOT_EVALUATED_MISSING_SOURCE",
            "legacy_parser_status": (
                "NOT_EVALUATED_MISSING_SOURCE"
                if legacy_ligand is None
                else "NOT_EVALUATED_SOURCE_MISSING"
            ),
        }

    protein_row: dict[str, Any] | None = None
    ccd_row: dict[str, Any] | None = None
    if dataset is DatasetKind.APOBIND:
        report_stage("protein_source_summary")
        protein = audit_raw_apo_vs_added(
            raw_apo=rec.apo_candidate or None,
            apo_added=rec.apo_added_candidate or None,
            holo=rec.holo_candidate or None,
            include_mapping=protein_mapping_mode == "full",
        )
        protein_row = {
            "sample_uid": rec.sample_uid,
            "raw_sample_id": rec.raw_sample_id,
            "raw_source_status": _nested_get(protein, "raw_apo_source", "status"),
            "raw_source_error": _nested_get(protein, "raw_apo_source", "error"),
            "raw_residue_count": _nested_get(
                protein, "raw_apo_source", "residue_count", default=0
            ),
            "raw_backbone_complete_count": _nested_get(
                protein, "raw_apo_source", "backbone_complete_count", default=0
            ),
            "added_source_status": _nested_get(
                protein, "apo_added_source", "status"
            ),
            "added_source_error": _nested_get(protein, "apo_added_source", "error"),
            "added_residue_count": _nested_get(
                protein, "apo_added_source", "residue_count", default=0
            ),
            "raw_mapping_status": _nested_get(
                protein, "raw_apo_to_holo_mapping", "status"
            ),
            "raw_mapping_error": _nested_get(
                protein, "raw_apo_to_holo_mapping", "error"
            ),
            "raw_mapping_denominator": _nested_get(
                protein, "raw_apo_to_holo_mapping", "apo_residue_denominator", default=0
            ),
            "raw_mapped_residue_fraction": _nested_get(
                protein, "raw_apo_to_holo_mapping", "mapped_residue_fraction", default=""
            ),
            "raw_mapped_atom_name_fraction": _nested_get(
                protein, "raw_apo_to_holo_mapping", "mapped_atom_name_fraction", default=""
            ),
            "raw_frame_eligible_fraction": _nested_get(
                protein, "raw_apo_to_holo_mapping", "frame_eligible_fraction", default=""
            ),
            "added_mapping_status": _nested_get(
                protein, "apo_added_to_holo_mapping", "status"
            ),
            "added_mapping_error": _nested_get(
                protein, "apo_added_to_holo_mapping", "error"
            ),
            "added_mapping_denominator": _nested_get(
                protein, "apo_added_to_holo_mapping", "apo_residue_denominator", default=0
            ),
            "added_mapped_residue_fraction": _nested_get(
                protein, "apo_added_to_holo_mapping", "mapped_residue_fraction", default=""
            ),
            "added_mapped_atom_name_fraction": _nested_get(
                protein, "apo_added_to_holo_mapping", "mapped_atom_name_fraction", default=""
            ),
            "added_frame_eligible_fraction": _nested_get(
                protein, "apo_added_to_holo_mapping", "frame_eligible_fraction", default=""
            ),
            "scope_boundary": protein["scope_boundary"],
        }
        report_stage("ccd_authority_audit")
        mmcif_path = entry_index.get(rec.raw_sample_id)
        ccd_result = audit_ccd_recovery_feasibility(
            raw_ligand_sdf=ligand_path or "",
            entry_mmcif=mmcif_path,
            ccd_root=ccd_root,
        )
        ccd_row = {
            "sample_uid": rec.sample_uid,
            "raw_sample_id": rec.raw_sample_id,
            "status": ccd_result["status"],
            "missing_source": ccd_result.get("missing_source", ""),
            "missing_sources": ccd_result.get("missing_sources", []),
            "candidate_count": ccd_result.get("candidate_count", 0),
            "error": ccd_result.get("error", ""),
            "examples": ccd_result.get("examples", []),
            "entry_mmcif_path": _entry_path_for_manifest(
                mmcif_path, entry_index_tsv or None
            ),
        }
    return {
        "row": row,
        "chemistry": chemistry_row,
        "protein": protein_row,
        "ccd": ccd_row,
        "identity": identity_rows,
    }


def _discover_and_audit_one(
    payload: tuple[
        str,
        str,
        DatasetKind,
        str,
        str,
        dict[str, str],
        str,
        str,
        str,
    ],
) -> dict[str, Any]:
    """Discover, hash and audit only one selected RAW sample."""

    (
        raw_root,
        raw_sample_id,
        dataset,
        release,
        legacy_root,
        entry_index,
        ccd_root,
        entry_index_tsv,
        protein_mapping_mode,
    ) = payload
    started_at = time.perf_counter()
    stage_started_at = started_at
    stage_timings: dict[str, float] = {}
    current_stage = "worker_start"

    def report_stage(stage: str) -> None:
        nonlocal current_stage, stage_started_at
        now = time.perf_counter()
        stage_timings[current_stage] = stage_timings.get(current_stage, 0.0) + (
            now - stage_started_at
        )
        current_stage = str(stage)
        stage_started_at = now
        _report_worker_stage(raw_sample_id, current_stage)

    report_stage("source_discovery")
    sample_dir = Path(raw_root) / raw_sample_id
    if dataset is DatasetKind.APO2MOL:
        record = discover_apo2mol_sample(sample_dir, release=release)
    elif dataset is DatasetKind.APOBIND:
        record = discover_apobind_sample(sample_dir, release=release)
    else:  # pragma: no cover
        raise ValueError(dataset)
    result = _audit_one_record(
        (
            record,
            dataset,
            raw_root,
            legacy_root,
            entry_index,
            ccd_root,
            entry_index_tsv,
            protein_mapping_mode,
        ),
        stage_reporter=report_stage,
    )
    report_stage("result_serialization")
    finished_at = time.perf_counter()
    stage_timings[current_stage] = stage_timings.get(current_stage, 0.0) + (
        finished_at - stage_started_at
    )
    elapsed = finished_at - started_at
    slowest_stage = max(stage_timings, key=stage_timings.get, default="")
    result["row"].update(
        {
            "audit_status": "PASS",
            "audit_elapsed_sec": float(elapsed),
            "audit_slowest_stage": slowest_stage,
            "audit_stage_timings_sec": {
                key: float(value) for key, value in sorted(stage_timings.items())
            },
            "audit_error": "",
        }
    )
    return result


def _audit_timeout_result(
    payload: tuple[Any, ...],
    *,
    stage: str,
    elapsed_sec: float,
) -> dict[str, Any]:
    raw_sample_id = str(payload[1])
    dataset = payload[2]
    release = str(payload[3])
    row = {
        "dataset": dataset.value,
        "release": release,
        "raw_sample_id": raw_sample_id,
        "component_identity": "",
        "component_identity_kind": "",
        "sample_uid_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
        "sample_uid": "",
        "reason_code": "AUDIT_SAMPLE_TIMEOUT",
        "apo_candidate": "",
        "apo_added_candidate": "",
        "holo_candidate": "",
        "ligand_identity_candidate": "",
        "ligand_target_candidate": "",
        "apo_candidates": [],
        "holo_candidates": [],
        "ligand_candidates": [],
        "source_candidate_hashes": [],
        "source_snapshot_uid": "",
        "audit_status": "TIMEOUT",
        "audit_elapsed_sec": float(elapsed_sec),
        "audit_slowest_stage": str(stage),
        "audit_stage_timings_sec": {},
        "audit_error": "worker stall timeout",
    }
    chemistry = {
        "sample_uid": "",
        "raw_sample_id": raw_sample_id,
        "source_parser_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
        "legacy_parser_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
        "audit_status": "TIMEOUT",
        "audit_stage": str(stage),
    }
    protein = None
    ccd = None
    if dataset is DatasetKind.APOBIND:
        protein = {
            "sample_uid": "",
            "raw_sample_id": raw_sample_id,
            "raw_source_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
            "added_source_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
            "raw_mapping_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
            "added_mapping_status": "NOT_EVALUATED_AUDIT_TIMEOUT",
            "audit_status": "TIMEOUT",
            "audit_stage": str(stage),
            "scope_boundary": "DATA_EVIDENCE_ONLY_NO_PROTEIN_MOTION_DECISION",
        }
        ccd = {
            "sample_uid": "",
            "raw_sample_id": raw_sample_id,
            "status": "NOT_EVALUATED_AUDIT_TIMEOUT",
            "missing_source": "",
            "missing_sources": [],
            "candidate_count": 0,
            "error": f"worker stall timeout at stage={stage}",
            "examples": [],
            "entry_mmcif_path": "",
        }
    return {
        "row": row,
        "chemistry": chemistry,
        "protein": protein,
        "ccd": ccd,
        "identity": [],
    }


def _force_shutdown_executor(executor: ProcessPoolExecutor) -> None:
    """Best-effort hard cleanup so Ctrl+C/timeouts cannot leave CPU orphans."""

    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.join(timeout=2.0)
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join(timeout=2.0)


def _resolve_cpu_workers(value: int | None) -> int:
    requested = value
    if requested is None:
        requested = int(os.environ.get("MFD_CPU_WORKERS", "24"))
    if requested < 1:
        raise ValueError("cpu_workers must be >= 1")
    available = os.cpu_count() or requested
    return min(int(requested), int(available))


def run_candidate_audit(
    *,
    dataset: DatasetKind,
    release: str,
    raw_root: str | Path,
    output_dir: str | Path,
    legacy_root: str | Path | None = None,
    entry_index_tsv: str | Path | None = None,
    ccd_root: str | Path | None = None,
    fixed_sample_manifest: str | Path | None = None,
    allow_test_output_root: bool = False,
    max_examples_per_reason: int = 5,
    cpu_workers: int | None = None,
    progress_every: int = 16,
    protein_mapping_mode: str = "source_only",
    worker_stall_timeout_sec: float = 60.0,
    slow_sample_sec: float = 5.0,
) -> dict[str, Any]:
    outdir = Path(output_dir)
    if not allow_test_output_root:
        try:
            outdir.resolve().relative_to(REQUIRED_SERVER_OUTPUT_PREFIX.resolve())
        except Exception as e:
            raise ValueError(
                f"output_dir must be under {REQUIRED_SERVER_OUTPUT_PREFIX}; "
                "use allow_test_output_root only for deterministic fixtures"
            ) from e
    outdir.mkdir(parents=True, exist_ok=False)
    raw_root_p = Path(raw_root)
    legacy_root_p = Path(legacy_root) if legacy_root else None
    entry_index = _load_entry_index(entry_index_tsv)
    fixed_raw_ids, fixed_manifest_sha256 = load_fixed_sample_manifest(
        fixed_sample_manifest
    )
    raw_directory_ids = (
        sorted(path.name for path in raw_root_p.iterdir() if path.is_dir())
        if raw_root_p.is_dir()
        else []
    )
    raw_directory_id_set = set(raw_directory_ids)
    if fixed_raw_ids:
        missing = [
            raw_id for raw_id in fixed_raw_ids if raw_id not in raw_directory_id_set
        ]
        if missing:
            raise ValueError(
                "FIXED_SAMPLE_MANIFEST_RAW_IDS_NOT_DISCOVERED:"
                + ",".join(missing[:20])
            )
        selected_raw_ids = list(fixed_raw_ids)
    else:
        selected_raw_ids = raw_directory_ids
    requested_workers = (
        int(cpu_workers)
        if cpu_workers is not None
        else (
            1
            if allow_test_output_root
            else int(os.environ.get("MFD_CPU_WORKERS", "24"))
        )
    )
    effective_workers = _resolve_cpu_workers(requested_workers)
    if progress_every < 1:
        raise ValueError("progress_every must be >= 1")
    if worker_stall_timeout_sec <= 0:
        raise ValueError("worker_stall_timeout_sec must be > 0")
    if slow_sample_sec < 0:
        raise ValueError("slow_sample_sec must be >= 0")
    if protein_mapping_mode not in {"source_only", "full"}:
        raise ValueError("protein_mapping_mode must be source_only or full")
    payloads = [
        (
            str(raw_root_p),
            raw_sample_id,
            dataset,
            release,
            str(legacy_root_p or ""),
            entry_index,
            str(ccd_root or ""),
            str(entry_index_tsv or ""),
            protein_mapping_mode,
        )
        for raw_sample_id in selected_raw_ids
    ]
    results: list[dict[str, Any] | None] = [None] * len(payloads)
    audit_started_at = time.perf_counter()

    def _report_progress(completed: int) -> None:
        if completed % progress_every == 0 or completed == len(payloads):
            elapsed = max(1.0e-9, time.perf_counter() - audit_started_at)
            rate = float(completed) / elapsed
            eta = float(len(payloads) - completed) / max(rate, 1.0e-9)
            print(
                "[AUDIT_PROGRESS] "
                f"dataset={dataset.value} completed={completed}/{len(payloads)} "
                f"workers={effective_workers} elapsed_sec={elapsed:.1f} "
                f"samples_per_sec={rate:.2f} eta_sec={eta:.1f}",
                flush=True,
            )

    if effective_workers == 1 or len(payloads) <= 1:
        _configure_audit_worker()
        for index, payload in enumerate(payloads):
            results[index] = _discover_and_audit_one(payload)
            _report_progress(index + 1)
    else:
        context = mp.get_context("spawn")
        pending = deque(range(len(payloads)))
        completed = 0
        while pending:
            stage_queue = context.Queue()
            stage_by_raw_id: dict[str, str] = {}
            started_by_index: dict[int, float] = {}
            executor = ProcessPoolExecutor(
                max_workers=effective_workers,
                mp_context=context,
                initializer=_configure_audit_worker,
                initargs=(stage_queue,),
            )
            active: dict[Any, int] = {}

            def submit_until_full() -> None:
                while pending and len(active) < effective_workers:
                    index = pending.popleft()
                    future = executor.submit(
                        _discover_and_audit_one, payloads[index]
                    )
                    active[future] = index
                    started_by_index[index] = time.monotonic()

            def drain_stage_queue() -> None:
                while True:
                    try:
                        raw_id, stage, _timestamp = stage_queue.get_nowait()
                    except queue.Empty:
                        break
                    stage_by_raw_id[str(raw_id)] = str(stage)

            submit_until_full()
            last_completion_at = time.monotonic()
            forced_shutdown = False
            try:
                while active:
                    done, _not_done = wait(
                        active,
                        timeout=min(1.0, worker_stall_timeout_sec),
                        return_when=FIRST_COMPLETED,
                    )
                    drain_stage_queue()
                    if done:
                        for future in done:
                            index = active.pop(future)
                            result = future.result()
                            results[index] = result
                            completed += 1
                            elapsed = float(
                                result["row"].get("audit_elapsed_sec", 0.0)
                            )
                            if elapsed >= slow_sample_sec:
                                print(
                                    "[AUDIT_SLOW_SAMPLE] "
                                    f"dataset={dataset.value} "
                                    f"raw_sample_id={payloads[index][1]} "
                                    f"elapsed_sec={elapsed:.2f} "
                                    "slowest_stage="
                                    f"{result['row'].get('audit_slowest_stage', '')} "
                                    "stage_timings="
                                    f"{json.dumps(result['row'].get('audit_stage_timings_sec', {}), sort_keys=True)}",
                                    flush=True,
                                )
                            _report_progress(completed)
                        last_completion_at = time.monotonic()
                        submit_until_full()
                        continue

                    now = time.monotonic()
                    if now - last_completion_at < worker_stall_timeout_sec:
                        continue
                    drain_stage_queue()
                    timed_out = list(active.items())
                    for _future, index in timed_out:
                        raw_id = str(payloads[index][1])
                        stage = stage_by_raw_id.get(raw_id, "worker_start")
                        elapsed = now - started_by_index[index]
                        results[index] = _audit_timeout_result(
                            payloads[index],
                            stage=stage,
                            elapsed_sec=elapsed,
                        )
                        completed += 1
                        print(
                            "[AUDIT_SAMPLE_TIMEOUT] "
                            f"dataset={dataset.value} raw_sample_id={raw_id} "
                            f"stage={stage} elapsed_sec={elapsed:.1f}",
                            flush=True,
                        )
                        _report_progress(completed)
                    active.clear()
                    forced_shutdown = True
                    _force_shutdown_executor(executor)
                    break
            except BaseException:
                forced_shutdown = True
                _force_shutdown_executor(executor)
                raise
            finally:
                if not forced_shutdown:
                    executor.shutdown(wait=True, cancel_futures=False)
                stage_queue.close()
                stage_queue.join_thread()

    ordered_results = [result for result in results if result is not None]
    if len(ordered_results) != len(payloads):
        raise RuntimeError("AUDIT_RESULT_COUNT_MISMATCH")

    rows = [result["row"] for result in ordered_results]
    chemistry_rows = [result["chemistry"] for result in ordered_results]
    protein_rows = [
        result["protein"]
        for result in ordered_results
        if result["protein"] is not None
    ]
    ccd_rows = [
        result["ccd"] for result in ordered_results if result["ccd"] is not None
    ]
    identity_rows = [
        item for result in ordered_results for item in result["identity"]
    ]

    manifest_fields = [
        "dataset", "release", "raw_sample_id", "component_identity",
        "component_identity_kind", "sample_uid_status", "sample_uid",
        "reason_code", "apo_candidate", "apo_added_candidate", "holo_candidate",
        "ligand_identity_candidate", "ligand_target_candidate",
        "apo_candidates", "holo_candidates", "ligand_candidates",
        "source_candidate_hashes", "source_snapshot_uid",
        "apo_sha256", "apo_added_sha256", "holo_sha256", "ligand_sha256",
        "ligand_parser_status", "ligand_parser_record_count",
        "ligand_parser_strict_ok", "ligand_parser_lax_ok",
        "ligand_parser_atom_count", "ligand_parser_heavy_atom_count",
        "ligand_parser_bond_count", "ligand_parser_fragment_count",
        "ligand_parser_net_formal_charge", "identity_graph_status",
        "audit_status", "audit_elapsed_sec", "audit_slowest_stage",
        "audit_stage_timings_sec", "audit_error",
    ]
    _write_tsv(outdir / "candidate_audit_manifest.tsv", rows, manifest_fields)
    _write_jsonl(outdir / "candidate_audit_manifest.jsonl", rows)
    chemistry_fields = sorted({k for r in chemistry_rows for k in r})
    _write_tsv(outdir / "chemistry_comparison.tsv", chemistry_rows, chemistry_fields)
    _write_jsonl(outdir / "chemistry_comparison.jsonl", chemistry_rows)
    if protein_rows:
        protein_fields = sorted({k for r in protein_rows for k in r})
        _write_tsv(outdir / "protein_source_mapping.tsv", protein_rows, protein_fields)
        _write_jsonl(outdir / "protein_source_mapping.jsonl", protein_rows)
    if ccd_rows:
        ccd_fields = [
            "sample_uid", "raw_sample_id", "status", "missing_source",
            "missing_sources", "candidate_count", "entry_mmcif_path", "error", "examples",
        ]
        _write_tsv(outdir / "ccd_recovery_feasibility.tsv", ccd_rows, ccd_fields)
        _write_jsonl(outdir / "ccd_recovery_feasibility.jsonl", ccd_rows)
    identity_fields = ["sample_uid", "status", "atom_count", "bond_edge_count", "target_opened"]
    _write_tsv(outdir / "identity_only_graph.tsv", identity_rows, identity_fields)
    _write_jsonl(outdir / "identity_only_graph.jsonl", identity_rows)

    reason_counts = Counter(r["reason_code"] for r in rows)
    parser_counts = Counter(str(r.get("ligand_parser_status", "NOT_EVALUATED")) for r in rows)
    examples_by_reason: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        reason = str(r["reason_code"])
        if len(examples_by_reason[reason]) < max_examples_per_reason:
            examples_by_reason[reason].append(str(r["raw_sample_id"]))
    source_missing = []
    if not raw_root_p.is_dir():
        source_missing.append({"source": "RAW_ROOT", "path": str(raw_root_p)})
    if legacy_root_p is None or not legacy_root_p.is_dir():
        source_missing.append({"source": "LEGACY_PREPARED_ROOT", "path": str(legacy_root_p or "")})
    if dataset is DatasetKind.APOBIND and not entry_index:
        source_missing.append({"source": "AUTHORITATIVE_ENTRY_MMCIF_INDEX", "path": str(entry_index_tsv or "")})
    if dataset is DatasetKind.APOBIND and (ccd_root is None or not Path(ccd_root).exists()):
        source_missing.append({"source": "AUTHORITATIVE_CCD_MMCIF", "path": str(ccd_root or "")})
    payload_hashes = {
        "candidate_manifest_rows_sha256": sha256_bytes(canonical_json_bytes(rows)),
        "chemistry_comparison_rows_sha256": sha256_bytes(canonical_json_bytes(chemistry_rows)),
        "protein_mapping_rows_sha256": sha256_bytes(canonical_json_bytes(protein_rows)),
        "ccd_feasibility_rows_sha256": sha256_bytes(canonical_json_bytes(ccd_rows)),
        "identity_only_rows_sha256": sha256_bytes(canonical_json_bytes(identity_rows)),
    }
    timeout_count = sum(1 for row in rows if row.get("audit_status") == "TIMEOUT")
    summary = {
        "schema": "coflowdock-data-v2-candidate-p0-summary-v1",
        "truth_status": (
            "NOT_EVALUATED_MISSING_SOURCE"
            if not selected_raw_ids
            else (
                "CANDIDATE_AUDIT_COMPLETED_WITH_TIMEOUTS"
                if timeout_count
                else "CANDIDATE_AUDIT_COMPLETED"
            )
        ),
        "dataset": dataset.value,
        "release": release,
        "total": len(rows),
        "raw_directory_total": len(raw_directory_ids),
        "fixed_sample_manifest_sha256": fixed_manifest_sha256,
        "cpu_workers_requested": requested_workers,
        "cpu_workers_effective": effective_workers,
        "progress_every": int(progress_every),
        "protein_mapping_mode": protein_mapping_mode,
        "worker_stall_timeout_sec": float(worker_stall_timeout_sec),
        "slow_sample_sec": float(slow_sample_sec),
        "audit_timeout_count": int(timeout_count),
        "denominator": {
            "candidate_sample_directories": len(rows),
            "identity_parse_attempts": sum(1 for r in rows if r.get("ligand_identity_candidate")),
            "chemistry_comparison_rows": len(chemistry_rows),
            "protein_comparison_rows": len(protein_rows),
            "ccd_feasibility_rows": len(ccd_rows),
        },
        "mutually_exclusive_reason_taxonomy": dict(sorted(reason_counts.items())),
        "parser_taxonomy": dict(sorted(parser_counts.items())),
        "examples": dict(sorted(examples_by_reason.items())),
        "missing_sources": source_missing,
        "declared_source_roots": {
            "raw_root": str(raw_root_p),
            "legacy_root": str(legacy_root_p or ""),
            "entry_index_tsv": str(entry_index_tsv or ""),
            "ccd_root": str(ccd_root or ""),
        },
        "payload_hashes": payload_hashes,
        "runtime_versions": runtime_versions(),
        "scope_boundary": {
            "candidate_manifest_not_production_manifest": True,
            "sample_uid_component_authority_unresolved": True,
            "candidate_sample_uid_must_not_be_silently_promoted": True,
            "no_keep_exclude_counts_frozen": True,
            "no_torsion_policy": True,
            "no_protein_motion_policy": True,
            "no_full_production_build": True,
        },
    }
    _write_json(outdir / "summary.json", summary)
    _write_json(
        outdir / "run_config.json",
        {
            "dataset": dataset.value,
            "release": release,
            "raw_root": str(raw_root_p),
            "legacy_root": str(legacy_root_p or ""),
            "entry_index_tsv": str(entry_index_tsv or ""),
            "ccd_root": str(ccd_root or ""),
            "fixed_sample_manifest": str(fixed_sample_manifest or ""),
            "fixed_sample_manifest_sha256": fixed_manifest_sha256,
            "cpu_workers_requested": requested_workers,
            "cpu_workers_effective": effective_workers,
            "progress_every": int(progress_every),
            "protein_mapping_mode": protein_mapping_mode,
            "worker_stall_timeout_sec": float(worker_stall_timeout_sec),
            "slow_sample_sec": float(slow_sample_sec),
        },
    )
    _write_json(outdir / "software_versions.json", runtime_versions())
    hashes = {}
    for p in sorted(x for x in outdir.iterdir() if x.is_file() and x.name != "evidence_hashes.json"):
        hashes[p.name] = sha256_file(p)
    _write_json(outdir / "evidence_hashes.json", hashes)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read-only Data V2 candidate P0 auditor")
    p.add_argument("--dataset", required=True, choices=[x.value for x in DatasetKind])
    p.add_argument("--release", required=True)
    p.add_argument("--raw-root", required=True)
    p.add_argument("--legacy-root")
    p.add_argument("--entry-index-tsv")
    p.add_argument("--ccd-root")
    p.add_argument("--fixed-sample-manifest")
    p.add_argument(
        "--cpu-workers",
        type=int,
        default=None,
        help="parallel sample workers; defaults to MFD_CPU_WORKERS or 24",
    )
    p.add_argument("--progress-every", type=int, default=16)
    p.add_argument(
        "--worker-stall-timeout-sec",
        type=float,
        default=60.0,
        help=(
            "if no active sample completes within this interval, record the "
            "active sample IDs as timeouts, recycle the workers and continue"
        ),
    )
    p.add_argument(
        "--slow-sample-sec",
        type=float,
        default=5.0,
        help="emit stage timing for completed samples at or above this duration",
    )
    p.add_argument(
        "--protein-mapping-mode",
        choices=("source_only", "full"),
        default="source_only",
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--allow-test-output-root", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_candidate_audit(
        dataset=DatasetKind(args.dataset),
        release=args.release,
        raw_root=args.raw_root,
        legacy_root=args.legacy_root,
        entry_index_tsv=args.entry_index_tsv,
        ccd_root=args.ccd_root,
        fixed_sample_manifest=args.fixed_sample_manifest,
        output_dir=args.output_dir,
        allow_test_output_root=args.allow_test_output_root,
        cpu_workers=args.cpu_workers,
        progress_every=args.progress_every,
        protein_mapping_mode=args.protein_mapping_mode,
        worker_stall_timeout_sec=args.worker_stall_timeout_sec,
        slow_sample_sec=args.slow_sample_sec,
    )
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
