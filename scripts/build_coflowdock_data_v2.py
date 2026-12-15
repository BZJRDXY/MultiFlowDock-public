#!/usr/bin/env python3
"""One entry point for strict RAW -> AIDocking V2 -> PT V2 builds."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from multiflowdock.data_v2.aidocking import (
    build_aidocking_v2_root,
    verify_aidocking_v2_root,
)
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.production_workspace import (
    SERVER_DATASET_PARENT,
    load_production_workspace_manifest,
)
from multiflowdock.data_v2.publication_paths import (
    SERVER_AUDIT_ROOT,
    SERVER_PT_CACHE_PARENT,
    required_data_v2_publication_parent,
)
from multiflowdock.data_v2.pt_production_selection import (
    verify_pt_v2_production_manifest_root,
)
from multiflowdock.data_v2_candidate.identity import sha256_file
from multiflowdock.data_v2_candidate.selection import load_fixed_sample_manifest


def _require_output_scope(
    path: Path,
    *,
    publication_scope: str,
    allow_nonserver_output: bool,
    required_root: Path | None = None,
) -> None:
    if os.name == "nt" or allow_nonserver_output:
        return
    if required_root is None:
        required_root = (
            SERVER_DATASET_PARENT
            if publication_scope in {"production", "dataset-validation"}
            else SERVER_AUDIT_ROOT
        )
    try:
        relative = path.resolve().relative_to(required_root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"Data V2 {publication_scope} outputs must stay under "
            f"{required_root}; actual={path}"
        ) from exc


def _required_publication_parent(
    command: str,
    publication_scope: str,
    output_root: Path | None = None,
) -> Path:
    return required_data_v2_publication_parent(
        command,
        publication_scope,
        output_root,
    )


def _require_pt_production_contract(
    *,
    output_root: Path,
    pt_root: Path,
    aidocking_root: Path,
    fixed_sample_manifest: str,
    limit: int,
) -> dict[str, object]:
    if int(limit) != 0:
        raise ValueError("PT_V2_PRODUCTION_BUILD_FORBIDS_LIMIT")
    try:
        relative = output_root.relative_to(SERVER_PT_CACHE_PARENT.resolve())
    except ValueError as exc:
        raise ValueError("PT_V2_PRODUCTION_ROOT_OUTSIDE_DATASETS_CACHE") from exc
    if len(relative.parts) != 1:
        raise ValueError("PT_V2_PRODUCTION_ROOT_MUST_BE_DIRECT_CACHE_CHILD")
    try:
        pt_relative = pt_root.relative_to(output_root)
    except ValueError as exc:
        raise ValueError("PT_V2_PRODUCTION_PAYLOAD_OUTSIDE_SELECTION_ROOT") from exc
    if pt_relative.parts != ("pt_v2",):
        raise ValueError(
            "PT_V2_PRODUCTION_PAYLOAD_MUST_BE_<PRODUCTION_ROOT>/pt_v2"
        )
    if not fixed_sample_manifest:
        raise ValueError("PT_V2_PRODUCTION_BUILD_REQUIRES_FIXED_MANIFEST")
    frozen_manifest = output_root / "production_manifest.jsonl"
    if Path(fixed_sample_manifest).expanduser().resolve() != frozen_manifest.resolve():
        raise ValueError(
            "PT_V2_PRODUCTION_BUILD_MUST_USE_FROZEN_PRODUCTION_MANIFEST"
        )
    return verify_pt_v2_production_manifest_root(output_root, aidocking_root)


def _require_production_workspace_contract(
    *,
    output_root: Path,
    raw_root: str,
    dataset: str,
    release: str,
    fixed_sample_manifest: str,
    authority_manifest: str,
) -> dict[str, object]:
    try:
        relative = output_root.relative_to(SERVER_DATASET_PARENT.resolve())
    except ValueError as exc:
        raise ValueError("production output root is outside dataset parent") from exc
    if len(relative.parts) != 1:
        raise ValueError(
            "production output root must be one direct dataset folder under "
            f"{SERVER_DATASET_PARENT}; actual={output_root}"
        )
    workspace = load_production_workspace_manifest(output_root)
    expected = {
        "dataset": str(dataset).strip().lower(),
        "release": str(release),
        "raw_root": str(Path(raw_root).expanduser().resolve()),
    }
    mismatch = {
        key: {"expected": value, "actual": workspace.get(key)}
        for key, value in expected.items()
        if workspace.get(key) != value
    }
    if mismatch:
        raise ValueError(f"PRODUCTION_WORKSPACE_BUILD_CONTRACT_MISMATCH:{mismatch}")
    frozen_selection = output_root / str(workspace["selection_manifest"])
    if Path(fixed_sample_manifest).expanduser().resolve() != frozen_selection.resolve():
        raise ValueError("PRODUCTION_BUILD_MUST_USE_FROZEN_SELECTION_MANIFEST")
    authority = dict(workspace.get("authority", {}))
    authority_n = int(authority.get("n", 0))
    if authority_n:
        frozen_authority = output_root / str(authority["path"])
        if not authority_manifest:
            raise ValueError("PRODUCTION_BUILD_REQUIRES_FROZEN_AUTHORITY_MANIFEST")
        if Path(authority_manifest).expanduser().resolve() != frozen_authority.resolve():
            raise ValueError("PRODUCTION_BUILD_MUST_USE_FROZEN_AUTHORITY_MANIFEST")
    elif authority_manifest:
        raise ValueError("PRODUCTION_WORKSPACE_HAS_NO_AUTHORITY_MANIFEST")
    return workspace


def _fixed_manifest_ids(path: Path) -> set[str]:
    raw_ids, _ = load_fixed_sample_manifest(path)
    return set(raw_ids)


def _require_dataset_validation_contract(
    *,
    workspace_root: Path,
    output_root: Path,
    raw_root: str,
    dataset: str,
    release: str,
    fixed_sample_manifest: str,
    authority_manifest: str,
) -> dict[str, object]:
    workspace = load_production_workspace_manifest(workspace_root)
    expected = {
        "dataset": str(dataset).strip().lower(),
        "release": str(release),
        "raw_root": str(Path(raw_root).expanduser().resolve()),
    }
    mismatch = {
        key: {"expected": value, "actual": workspace.get(key)}
        for key, value in expected.items()
        if workspace.get(key) != value
    }
    if mismatch:
        raise ValueError(f"DATASET_VALIDATION_WORKSPACE_MISMATCH:{mismatch}")
    try:
        relative = output_root.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError("dataset validation output is outside workspace") from exc
    if not relative.parts or relative.parts[0] != "validation":
        raise ValueError(
            "dataset validation output must be below <workspace>/validation"
        )
    if not fixed_sample_manifest:
        raise ValueError("dataset validation requires a fixed sample manifest")
    fixed = Path(fixed_sample_manifest).expanduser().resolve()
    try:
        fixed.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(
            "dataset validation fixed manifest must be inside the workspace"
        ) from exc
    production_selection = workspace_root / str(workspace["selection_manifest"])
    production_ids = _fixed_manifest_ids(production_selection)
    validation_ids = _fixed_manifest_ids(fixed)
    missing = sorted(validation_ids - production_ids)
    if missing:
        raise ValueError(
            "DATASET_VALIDATION_IDS_OUTSIDE_PRODUCTION_SELECTION:"
            + ",".join(missing[:20])
        )
    authority = dict(workspace.get("authority", {}))
    if int(authority.get("n", 0)):
        frozen = workspace_root / str(authority["path"])
        if Path(authority_manifest).expanduser().resolve() != frozen.resolve():
            raise ValueError("DATASET_VALIDATION_MUST_USE_FROZEN_AUTHORITY")
    elif authority_manifest:
        raise ValueError("DATASET_VALIDATION_WORKSPACE_HAS_NO_AUTHORITY")
    return workspace


def _verify_pt_root(
    root: Path,
    profile: BuildProfile,
    *,
    workers: int = 1,
    scientific_output: str = "",
    fixed_sample_manifest: str = "",
) -> dict[str, int]:
    if scientific_output:
        from multiflowdock.data_v2.scientific_audit import audit_pt_v2_scientific_contract
        result = audit_pt_v2_scientific_contract(
            pt_root=root, output_dir=scientific_output,
            fixed_sample_manifest=fixed_sample_manifest or None, workers=workers, limit=0,
        )
        if result["status"] != "PASS":
            raise RuntimeError(f"PT_V2_COMBINED_VERIFY_FAILED:{scientific_output}")
        expected_n = len(json.loads((root / "root_manifest.json").read_text(encoding="utf-8"))["samples"])
        if result["strict_verification"]["n_training_samples_verified"] != expected_n:
            raise RuntimeError("PT_V2_COMBINED_VERIFY_MUST_COVER_FULL_ROOT")
        return result["strict_verification"]
    from concurrent.futures import ThreadPoolExecutor

    from multiflowdock.data_v2.loader import StrictPTV2Loader

    training_loader = StrictPTV2Loader(root, profile=profile)
    input_loader = StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY)
    if len(training_loader) != len(input_loader):
        raise RuntimeError("PT_V2_VERIFY_LOADER_LENGTH_MISMATCH")
    worker_n = min(max(1, int(workers)), max(1, len(training_loader)))

    def verify_index(index: int) -> int:
        training_loader.load_index(index)
        sample = input_loader.load_index(index)
        return sum(
            int(path.startswith("target/")) for path in sample.opened_artifacts
        )

    target_open_count = 0
    indices = range(len(training_loader))
    print(
        f"[PT_V2_VERIFY_START] root={root} samples={len(training_loader)} "
        f"workers={worker_n}",
        flush=True,
    )
    if worker_n == 1:
        counts = map(verify_index, indices)
    else:
        executor = ThreadPoolExecutor(
            max_workers=worker_n,
            thread_name_prefix="pt-v2-verify",
        )
        counts = executor.map(verify_index, indices)
    try:
        for completed, opened_target_n in enumerate(counts, start=1):
            target_open_count += int(opened_target_n)
            if completed == 1 or completed % 200 == 0 or completed == len(training_loader):
                print(
                    f"[PT_V2_VERIFY_PROGRESS] completed={completed}/"
                    f"{len(training_loader)} workers={worker_n}",
                    flush=True,
                )
    finally:
        if worker_n != 1:
            executor.shutdown(wait=True, cancel_futures=True)
    if target_open_count:
        raise RuntimeError(
            f"INPUT_ONLY_LOADER_OPENED_TARGET_ARTIFACTS:{target_open_count}"
        )
    return {
        "n_training_samples_verified": len(training_loader),
        "n_input_only_samples_verified": len(input_loader),
        "input_only_target_open_count": target_open_count,
        "verify_workers": worker_n,
    }


def _require_current_pt_profile_supported(
    aidocking_root: Path,
    *,
    fixed_sample_manifest: str = "",
    limit: int = 0,
) -> None:
    """Keep holo-only AIDocking support honest at the current PT boundary."""

    manifest = json.loads(
        (aidocking_root / "root_manifest.json").read_text(encoding="utf-8")
    )
    source_rows = list(manifest.get("samples", []))
    if fixed_sample_manifest:
        fixed_path = Path(fixed_sample_manifest).expanduser().resolve()
        selected_ids: set[str] = set()
        root_uid = str(manifest.get("root_build_uid", ""))
        for line_number, line in enumerate(
            fixed_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise TypeError(
                    f"PT_V2_FIXED_MANIFEST_ROW_MAPPING_REQUIRED:line={line_number}"
                )
            bound_uid = str(row.get("root_build_uid", ""))
            if bound_uid and bound_uid != root_uid:
                continue
            raw_id = str(row.get("raw_sample_id", ""))
            if not raw_id or raw_id in selected_ids:
                raise ValueError(
                    f"PT_V2_FIXED_MANIFEST_DUPLICATE_OR_EMPTY_SAMPLE:{raw_id}"
                )
            selected_ids.add(raw_id)
        source_rows = [
            row
            for row in source_rows
            if str(row.get("raw_sample_id", "")) in selected_ids
        ]
        if len(source_rows) != len(selected_ids):
            raise ValueError(
                "PT_V2_FIXED_MANIFEST_SELECTION_NOT_IN_AIDOCKING_ROOT:"
                f"selected={len(selected_ids)}:resolved={len(source_rows)}"
            )
    elif int(limit) > 0:
        source_rows = source_rows[: int(limit)]
    rigid_ids = [
        str(row.get("raw_sample_id", ""))
        for row in source_rows
        if str(row.get("docking_capability", "")) == "RIGID_HOLO_RECEPTOR"
    ]
    if rigid_ids:
        raise ValueError(
            "PT_V2_CURRENT_PROFILE_REQUIRES_APO_TO_HOLO_SAMPLES; "
            "holo-only samples are correctly supported through AIDocking V2 but "
            "must use a future explicit rigid PT profile. Examples="
            + ",".join(rigid_ids[:20])
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strict, manifest-last RAW -> AIDocking V2 -> PT V2 builder. "
            "No legacy source fallback and no partial-success root publication."
        )
    )
    parser.add_argument(
        "command",
        choices=("build-aidocking", "build-pt", "all", "verify"),
    )
    parser.add_argument("--raw-root", default="")
    parser.add_argument(
        "--publication-scope",
        choices=("audit", "dataset-validation", "production"),
        default="audit",
        help=(
            "audit keeps bounded disposable runs under outputs; production "
            "keeps AIDocking workspaces under datasets/aigen_doocking and "
            "PT-only production roots under datasets/cache."
        ),
    )
    parser.add_argument(
        "--production-workspace-root",
        default="",
        help=(
            "Required for dataset-validation; the validation output and its "
            "fixed manifest must stay inside this frozen workspace."
        ),
    )
    parser.add_argument(
        "--dataset",
        default="apo2mol",
        help=(
            "Registered dataset adapter ID. Built-ins: apo2mol, apobind. "
            "Future layouts register an adapter through --dataset-adapter-module."
        ),
    )
    parser.add_argument("--release", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--aidocking-root", default="")
    parser.add_argument("--pt-root", default="")
    parser.add_argument(
        "--esm-model-path",
        default="",
        help="Required for PT V2: local frozen ESM-2 checkpoint.",
    )
    parser.add_argument("--esm-device", default="cuda")
    parser.add_argument("--pt-scientific-output", default="",
                        help="Combine strict loading, collate and scientific acceptance in one pass; evidence under output-root.")
    parser.add_argument(
        "--pt-worker-device",
        action="append",
        default=[],
        help=(
            "Repeatable logical device for persistent PT sample workers. "
            "When omitted, PT keeps the historical serial --esm-device path. "
            "Use one occurrence per visible GPU; replicas are controlled by "
            "--pt-workers-per-device."
        ),
    )
    parser.add_argument(
        "--pt-workers-per-device",
        type=int,
        default=int(os.environ.get("MFD_PT_WORKERS_PER_DEVICE", "1")),
        help=(
            "Persistent PT sample workers per listed device. Two can overlap "
            "CPU chemistry/reachability with ESM on an 80GB A100."
        ),
    )
    parser.add_argument(
        "--pt-sample-timeout-sec",
        type=float,
        default=float(os.environ.get("MFD_PT_SAMPLE_TIMEOUT_SEC", "3600")),
    )
    parser.add_argument(
        "--pt-max-tasks-per-worker",
        type=int,
        default=int(os.environ.get("MFD_PT_MAX_TASKS_PER_WORKER", "1000")),
        help="Recycle a persistent PT/ESM worker after this many samples; 0 disables recycle.",
    )
    parser.add_argument(
        "--pt-supervisor-poll-sec",
        type=float,
        default=float(os.environ.get("MFD_PT_SUPERVISOR_POLL_SEC", "2")),
    )
    parser.add_argument(
        "--pt-terminate-grace-sec",
        type=float,
        default=float(os.environ.get("MFD_PT_TERMINATE_GRACE_SEC", "10")),
    )
    parser.add_argument(
        "--pt-verify-workers",
        type=int,
        default=int(os.environ.get("MFD_PT_VERIFY_WORKERS", "1")),
        help="Read-only strict-loader verification threads; default 1 preserves legacy behavior.",
    )
    parser.add_argument("--esm-layer", type=int, default=-1)
    parser.add_argument(
        "--esm-model-dtype", choices=("fp16", "fp32"), default="fp16"
    )
    parser.add_argument(
        "--esm-output-dtype", choices=("fp16", "fp32"), default="fp16"
    )
    parser.add_argument("--esm-chunk-len", type=int, default=1022)
    parser.add_argument("--esm-overlap", type=int, default=128)
    parser.add_argument(
        "--profile",
        choices=[x.value for x in BuildProfile],
        default=BuildProfile.GENERATOR_TRAINING.value,
    )
    parser.add_argument(
        "--ligand-authority-manifest",
        "--apobind-authority-manifest",
        dest="ligand_authority_manifest",
        default="",
        help=(
            "Optional strict-invalid ligand recovery authority JSONL. "
            "RAW strict-valid rows do not need an authority row. Rows must contain "
            "raw_sample_id, component_identity, identity_sdf, raw_ligand_sdf, "
            "ligand_target_sdf, authority, decision/evidence UID, "
            "entry/entity/asym/comp identity, entry mmCIF, CCD CIF and the "
            "raw-to-CCD mapping UID. It must also contain an injective "
            "artifact_to_raw_atom_json list and its mapping UID; the builder "
            "verifies element identity and recovered target XYZ against the "
            "selected RAW SDF. The evidence UID must match the exact "
            "source hashes; optional apo_pdb/holo_pdb fields, when present, "
            "must match the dataset adapter's selected proteins."
        ),
    )
    parser.add_argument(
        "--dataset-adapter-module",
        action="append",
        default=[],
        help=(
            "Repeatable Python module imported before dataset discovery. The module "
            "must register exactly the requested adapter with register_dataset_adapter()."
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("MFD_CPU_WORKERS", "24")),
        help=(
            "Sample-level RAW->AIDocking CPU workers. Defaults to "
            "MFD_CPU_WORKERS or 24; each RDKit task remains single-process."
        ),
    )
    parser.add_argument(
        "--sample-timeout-sec",
        type=float,
        default=float(os.environ.get("MFD_AIDOCKING_SAMPLE_TIMEOUT_SEC", "900")),
    )
    parser.add_argument(
        "--supervisor-poll-sec",
        type=float,
        default=float(os.environ.get("MFD_AIDOCKING_SUPERVISOR_POLL_SEC", "2")),
    )
    parser.add_argument(
        "--terminate-grace-sec",
        type=float,
        default=float(os.environ.get("MFD_AIDOCKING_TERMINATE_GRACE_SEC", "10")),
    )
    parser.add_argument(
        "--max-tasks-per-worker",
        type=int,
        default=int(os.environ.get("MFD_AIDOCKING_MAX_TASKS_PER_WORKER", "250")),
    )
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument(
        "--fixed-sample-manifest",
        default="",
        help=(
            "Optional deterministic raw-sample selection. JSON/JSONL/CSV/TSV "
            "rows must contain raw_sample_id; plain one-ID-per-line text is "
            "also accepted. Mutually exclusive with --limit."
        ),
    )
    parser.add_argument(
        "--audit-expected-profile-failures",
        action="store_true",
        help=(
            "Audit-only negative-control mode. It bypasses only the root-level "
            "profile prescan so the strict PT builder can record one fail-closed "
            "reason per fixed-manifest sample. Requires command=build-pt, "
            "publication-scope=audit and --fixed-sample-manifest."
        ),
    )
    parser.add_argument("--recover-incomplete", action="store_true")
    parser.add_argument("--allow-nonserver-output", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if int(args.pt_workers_per_device) <= 0:
        raise ValueError("--pt-workers-per-device must be positive")
    if float(args.pt_sample_timeout_sec) <= 0:
        raise ValueError("--pt-sample-timeout-sec must be positive")
    if int(args.pt_max_tasks_per_worker) < 0:
        raise ValueError("--pt-max-tasks-per-worker must be >= 0")
    if int(args.pt_verify_workers) <= 0:
        raise ValueError("--pt-verify-workers must be positive")
    if args.audit_expected_profile_failures and (
        args.command != "build-pt"
        or args.publication_scope != "audit"
        or not args.fixed_sample_manifest
        or int(args.limit) != 0
    ):
        raise ValueError(
            "AUDIT_EXPECTED_PROFILE_FAILURES_REQUIRES_"
            "BUILD_PT_AUDIT_FIXED_MANIFEST"
        )
    output_root = Path(args.output_root).expanduser().resolve()
    required_publication_parent = _required_publication_parent(
        args.command, args.publication_scope, output_root
    )
    _require_output_scope(
        output_root,
        publication_scope=args.publication_scope,
        allow_nonserver_output=args.allow_nonserver_output,
        required_root=required_publication_parent,
    )
    aidocking_root = (
        Path(args.aidocking_root).expanduser().resolve()
        if args.aidocking_root
        else output_root / "aidocking_v2"
    )
    pt_root = (
        Path(args.pt_root).expanduser().resolve()
        if args.pt_root
        else output_root / "pt_v2"
    )
    if args.pt_scientific_output:
        if args.pt_verify_workers > 24:
            raise ValueError("combined scientific acceptance supports at most 24 workers")
        scientific_output = Path(args.pt_scientific_output).expanduser().resolve()
        if (args.command not in {"build-pt", "all", "verify"}
                or not scientific_output.is_relative_to(output_root)
                or scientific_output == output_root
                or scientific_output.is_relative_to(pt_root)
                or scientific_output.is_relative_to(aidocking_root)):
            raise ValueError("PT_SCIENTIFIC_OUTPUT_MUST_BE_SEPARATE_EVIDENCE_UNDER_OUTPUT_ROOT")
        if scientific_output.exists() and any(scientific_output.iterdir()):
            raise FileExistsError(f"SCIENTIFIC_AUDIT_OUTPUT_NOT_EMPTY:{scientific_output}")
        args.pt_scientific_output = str(scientific_output)
    publication_paths: list[Path] = []
    if args.command in {"build-aidocking", "all"}:
        publication_paths.append(aidocking_root)
    if args.command in {"build-pt", "all"}:
        publication_paths.append(pt_root)
    for path in publication_paths:
        _require_output_scope(
            path,
            publication_scope=args.publication_scope,
            allow_nonserver_output=args.allow_nonserver_output,
            required_root=required_publication_parent,
        )
        if args.publication_scope in {"production", "dataset-validation"}:
            try:
                path.relative_to(output_root)
            except ValueError as exc:
                raise ValueError(
                    f"production artifact root must stay inside {output_root}: {path}"
                ) from exc
    profile = BuildProfile(args.profile)
    fixed_manifest_sha256 = (
        sha256_file(Path(args.fixed_sample_manifest).expanduser().resolve())
        if args.fixed_sample_manifest
        else ""
    )
    authority_manifest_sha256 = (
        sha256_file(Path(args.ligand_authority_manifest).expanduser().resolve())
        if args.ligand_authority_manifest
        else ""
    )
    report: dict[str, object] = {
        "command": args.command,
        "time": datetime.now().astimezone().isoformat(),
        "publication_scope": args.publication_scope,
        "aidocking_root": str(aidocking_root),
        "pt_root": str(pt_root),
        "profile": profile.value,
    }
    if args.command in {"build-aidocking", "all"}:
        if not args.raw_root or not args.release:
            raise ValueError("--raw-root and --release are required")
        if args.publication_scope == "production":
            if args.limit:
                raise ValueError("production builds forbid --limit")
            if not args.fixed_sample_manifest:
                raise ValueError("production builds require --fixed-sample-manifest")
            report["production_workspace"] = _require_production_workspace_contract(
                output_root=output_root,
                raw_root=args.raw_root,
                dataset=args.dataset,
                release=args.release,
                fixed_sample_manifest=args.fixed_sample_manifest,
                authority_manifest=args.ligand_authority_manifest,
            )
        elif args.publication_scope == "dataset-validation":
            if args.limit:
                raise ValueError("dataset validation forbids --limit")
            if not args.production_workspace_root:
                raise ValueError(
                    "dataset validation requires --production-workspace-root"
                )
            workspace_root = Path(
                args.production_workspace_root
            ).expanduser().resolve()
            report["production_workspace"] = _require_dataset_validation_contract(
                workspace_root=workspace_root,
                output_root=output_root,
                raw_root=args.raw_root,
                dataset=args.dataset,
                release=args.release,
                fixed_sample_manifest=args.fixed_sample_manifest,
                authority_manifest=args.ligand_authority_manifest,
            )
        if (
            args.command == "all"
            and args.recover_incomplete
            and (aidocking_root / "root_manifest.json").is_file()
        ):
            published_aidocking = json.loads(
                (aidocking_root / "root_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            expected_recovery = {
                "dataset": str(args.dataset),
                "release": str(args.release),
                "raw_root": str(Path(args.raw_root).expanduser().resolve()),
                "selection_limit": int(args.limit),
                "fixed_sample_manifest_sha256": fixed_manifest_sha256,
                "authority_manifest_sha256": authority_manifest_sha256,
            }
            actual_recovery = {
                key: published_aidocking.get(key) for key in expected_recovery
            }
            if actual_recovery != expected_recovery:
                raise ValueError(
                    "AIDOCKING_V2_RECOVERY_REQUEST_MISMATCH "
                    f"expected={expected_recovery} actual={actual_recovery}"
                )
            report["aidocking_recovery"] = (
                "REUSED_VERIFIED_IMMUTABLE_PUBLISHED_ROOT"
            )
            report["aidocking_verify"] = verify_aidocking_v2_root(
                aidocking_root
            )
        else:
            built_aidocking = build_aidocking_v2_root(
                raw_root=args.raw_root,
                output_root=aidocking_root,
                dataset=args.dataset,
                release=args.release,
                authority_manifest=args.ligand_authority_manifest or None,
                fixed_sample_manifest=args.fixed_sample_manifest or None,
                dataset_adapter_modules=tuple(args.dataset_adapter_module),
                workers=args.workers,
                progress_every=args.progress_every,
                limit=args.limit,
                recover_incomplete=args.recover_incomplete,
                sample_timeout_sec=args.sample_timeout_sec,
                supervisor_poll_sec=args.supervisor_poll_sec,
                terminate_grace_sec=args.terminate_grace_sec,
                max_tasks_per_worker=args.max_tasks_per_worker,
            )
            report["aidocking"] = built_aidocking
            report["aidocking_verify"] = dict(
                built_aidocking.get("publication_verify", {})
            )
    if args.command in {"build-pt", "all"}:
        if args.publication_scope == "production" and args.command == "build-pt":
            report["pt_production_selection"] = _require_pt_production_contract(
                output_root=output_root,
                pt_root=pt_root,
                aidocking_root=aidocking_root,
                fixed_sample_manifest=args.fixed_sample_manifest,
                limit=args.limit,
            )
        if not args.audit_expected_profile_failures:
            _require_current_pt_profile_supported(
                aidocking_root,
                fixed_sample_manifest=args.fixed_sample_manifest,
                limit=args.limit,
            )
        if not args.esm_model_path:
            raise ValueError(
                "PT V2 requires --esm-model-path; silently omitting apo ESM "
                "would change the Static/Dynamic checkpoint input contract"
            )
        if (
            args.command == "all"
            and args.recover_incomplete
            and (pt_root / "root_manifest.json").is_file()
        ):
            published_pt = json.loads(
                (pt_root / "root_manifest.json").read_text(encoding="utf-8")
            )
            aidocking_manifest = json.loads(
                (aidocking_root / "root_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            requested_esm_protocol = {
                "backend": "esm2",
                "layer": int(args.esm_layer),
                "model_dtype": str(args.esm_model_dtype),
                "output_dtype": str(args.esm_output_dtype),
                "chunk_len": int(args.esm_chunk_len),
                "overlap": int(args.esm_overlap),
            }
            expected_pt_recovery = {
                "profile": profile.value,
                "selection_limit": int(args.limit),
                "fixed_sample_manifest_sha256": (
                    sha256_file(Path(args.fixed_sample_manifest).expanduser().resolve())
                    if args.fixed_sample_manifest
                    else ""
                ),
                "esm_model_sha256": sha256_file(
                    Path(args.esm_model_path).expanduser().resolve()
                ),
                "esm_protocol": requested_esm_protocol,
                "aidocking_root_build_uid": str(
                    aidocking_manifest.get("root_build_uid", "")
                ),
            }
            actual_pt_recovery = {
                key: published_pt.get(key) for key in expected_pt_recovery
            }
            if actual_pt_recovery != expected_pt_recovery:
                raise ValueError(
                    "PT_V2_RECOVERY_REQUEST_MISMATCH "
                    f"expected={expected_pt_recovery} actual={actual_pt_recovery}"
                )
            report["pt_recovery"] = "REUSED_VERIFIED_IMMUTABLE_PUBLISHED_ROOT"
            report["verify"] = _verify_pt_root(
                pt_root,
                profile,
                workers=args.pt_verify_workers,
                scientific_output=args.pt_scientific_output,
                fixed_sample_manifest=args.fixed_sample_manifest,
            )
        else:
            from multiflowdock.data_v2.pt_builder import build_pt_v2_root

            report["pt"] = build_pt_v2_root(
                aidocking_root=aidocking_root,
                output_root=pt_root,
                profile=profile,
                esm_model_path=args.esm_model_path,
                esm_device=args.esm_device,
                esm_layer=args.esm_layer,
                esm_model_dtype=args.esm_model_dtype,
                esm_output_dtype=args.esm_output_dtype,
                esm_chunk_len=args.esm_chunk_len,
                esm_overlap=args.esm_overlap,
                limit=args.limit,
                fixed_sample_manifest=(
                    args.fixed_sample_manifest or None
                ),
                progress_every=args.progress_every,
                recover_incomplete=args.recover_incomplete,
                pt_worker_devices=tuple(args.pt_worker_device),
                pt_workers_per_device=args.pt_workers_per_device,
                pt_sample_timeout_sec=args.pt_sample_timeout_sec,
                pt_supervisor_poll_sec=args.pt_supervisor_poll_sec,
                pt_terminate_grace_sec=args.pt_terminate_grace_sec,
                pt_max_tasks_per_worker=args.pt_max_tasks_per_worker,
            )
            report["verify"] = _verify_pt_root(
                pt_root,
                profile,
                workers=args.pt_verify_workers,
                scientific_output=args.pt_scientific_output,
                fixed_sample_manifest=args.fixed_sample_manifest,
            )
    elif args.command == "verify":
        verified_any = False
        if (
            args.publication_scope == "production"
            and required_publication_parent == SERVER_PT_CACHE_PARENT
        ):
            report["pt_production_selection"] = _require_pt_production_contract(
                output_root=output_root,
                pt_root=pt_root,
                aidocking_root=aidocking_root,
                fixed_sample_manifest=args.fixed_sample_manifest,
                limit=args.limit,
            )
        if (aidocking_root / "root_manifest.json").is_file():
            report["aidocking_verify"] = verify_aidocking_v2_root(aidocking_root)
            verified_any = True
        if (pt_root / "root_manifest.json").is_file():
            report["pt_verify"] = _verify_pt_root(
                pt_root,
                profile,
                workers=args.pt_verify_workers,
                scientific_output=args.pt_scientific_output,
                fixed_sample_manifest=args.fixed_sample_manifest,
            )
            verified_any = True
        if not verified_any:
            raise FileNotFoundError(
                "No published AIDocking V2 or PT V2 root manifest was found "
                f"under output_root={output_root}"
            )
    terminal_report = dict(report)
    aidocking_terminal = terminal_report.get("aidocking")
    if isinstance(aidocking_terminal, dict):
        aidocking_terminal = dict(aidocking_terminal)
        sample_rows = aidocking_terminal.pop("samples", None)
        if isinstance(sample_rows, list):
            aidocking_terminal["sample_rows_stored_in_root_manifest"] = len(
                sample_rows
            )
        terminal_report["aidocking"] = aidocking_terminal
    pt_terminal = terminal_report.get("pt")
    if isinstance(pt_terminal, dict):
        pt_terminal = dict(pt_terminal)
        sample_rows = pt_terminal.pop("samples", None)
        if isinstance(sample_rows, list):
            pt_terminal["sample_rows_stored_in_root_manifest"] = len(sample_rows)
        terminal_report["pt"] = pt_terminal
    print(json.dumps(terminal_report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
