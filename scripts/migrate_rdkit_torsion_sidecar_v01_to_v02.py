#!/usr/bin/env python
"""Migrate RDKit torsion sidecars to the explicit v0.2 dihedral contract.

The migration is intentionally cache-root-to-cache-root. Unchanged files are
hard-linked when possible and copied otherwise; the input cache is never
modified. Normal RDKit pool rows already use the target convention and remain
unchanged. Legacy crystal-fallback pool rows are converted together with the
crystal angle because those rows were produced by copying the legacy crystal
angle rather than by RDKit ``GetDihedralDeg``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from multiflowdock.geometry.torsion_geometry import (
    LEGACY_CRYSTAL_CONVENTION,
    RDKIT_SIGNED_DIHEDRAL_CONVENTION,
    RDKIT_TORSION_SIDECAR_V01,
    RDKIT_TORSION_SIDECAR_V02,
    convert_theta_convention,
    fallback_pool_row_uses_crystal_convention,
    signed_dihedral_from_coords_numpy,
    wrap_to_pi,
)


def _as_numpy(value: Any, dtype: np.dtype | None = None) -> np.ndarray:
    if torch.is_tensor(value):
        out = value.detach().cpu().numpy()
    else:
        out = np.asarray(value)
    return out.astype(dtype, copy=False) if dtype is not None else out


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_json_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _link_or_copy_file(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return "existing"
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        try:
            target.symlink_to(source.resolve())
            return "symlink"
        except OSError:
            shutil.copy2(source, target)
            return "copy"


def _link_or_copy_tree(source: Path, target: Path, excluded_names: set[str]) -> Dict[str, int]:
    counts = {"hardlink": 0, "symlink": 0, "copy": 0, "existing": 0}
    for path in source.rglob("*"):
        rel = path.relative_to(source)
        if len(rel.parts) == 1 and rel.name in excluded_names:
            continue
        dst = target / rel
        if path.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            continue
        mode = _link_or_copy_file(path, dst)
        counts[mode] += 1
    return counts


def _sidecar_version(payload: Dict[str, Any]) -> str:
    return str(payload.get("sidecar_version") or payload.get("rdkit_torsion_version") or "").strip()


def _fallback_pool_rows(payload: Dict[str, Any], n_rows: int) -> list[bool]:
    sources = payload.get("conf_source", [])
    if isinstance(sources, tuple):
        sources = list(sources)
    rows = [False] * int(n_rows)
    if isinstance(sources, list):
        for i in range(min(len(sources), n_rows)):
            rows[i] = fallback_pool_row_uses_crystal_convention(str(sources[i]))
    fallback_source = str(payload.get("fallback_source", "") or "")
    if bool(payload.get("used_fallback", False)) and fallback_pool_row_uses_crystal_convention(fallback_source):
        rows = [True] * int(n_rows)
    return rows


def _convert_like(value: Any, converted: Any) -> Any:
    if torch.is_tensor(value):
        return torch.as_tensor(converted, dtype=value.dtype, device="cpu")
    original = np.asarray(value)
    return np.asarray(converted, dtype=original.dtype)


def _validate_against_graph(complex_dir: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    graph_path = complex_dir / "graph.pt"
    if not graph_path.exists():
        return {"graph_validation_available": 0, "graph_match_rate": 0.0, "graph_wrapped_mae": None}
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    if not isinstance(graph, dict):
        raise TypeError(f"graph.pt is not a dict: {graph_path}")
    coords = _as_numpy(graph.get("lig_atom_pos_crystal"), np.float64)
    quads = _as_numpy(payload.get("torsion_dihedral_quads"), np.int64).reshape(-1, 4)
    theta = _as_numpy(payload.get("theta_crystal_rad"), np.float64).reshape(-1)
    valid_saved = _as_numpy(payload.get("theta_crystal_valid", np.ones_like(theta)), np.bool_).reshape(-1)
    if coords.ndim != 2 or coords.shape[-1] != 3 or theta.shape[0] != quads.shape[0]:
        raise ValueError(f"Malformed graph/sidecar geometry for {complex_dir.name}")
    measured, valid_geom = signed_dihedral_from_coords_numpy(coords, quads)
    valid = valid_saved & valid_geom & np.isfinite(theta) & np.isfinite(measured)
    if not bool(valid.any()):
        return {"graph_validation_available": 1, "graph_match_rate": 1.0, "graph_wrapped_mae": 0.0}
    err = np.abs(np.asarray(wrap_to_pi(measured[valid] - theta[valid]), dtype=np.float64))
    return {
        "graph_validation_available": 1,
        "graph_match_rate": float(np.mean(err <= 1e-4)),
        "graph_wrapped_mae": float(np.mean(err)),
    }


def _migrate_payload(payload: Dict[str, Any], allow_unversioned_legacy: bool) -> tuple[Dict[str, Any], Dict[str, Any]]:
    version = _sidecar_version(payload)
    if version == RDKIT_TORSION_SIDECAR_V02:
        crystal_conv = str(payload.get("crystal_theta_convention", ""))
        pool_conv = str(payload.get("pool_theta_convention", ""))
        if crystal_conv != RDKIT_SIGNED_DIHEDRAL_CONVENTION or pool_conv != RDKIT_SIGNED_DIHEDRAL_CONVENTION:
            raise ValueError(f"v0.2 sidecar has invalid conventions: crystal={crystal_conv}, pool={pool_conv}")
        return dict(payload), {"already_v02": 1, "fallback_pool_rows_converted": 0}
    if version not in ("", RDKIT_TORSION_SIDECAR_V01):
        raise ValueError(f"Unsupported RDKit torsion sidecar version: {version!r}")
    if version == "" and not allow_unversioned_legacy:
        raise ValueError("Unversioned sidecar rejected; pass --allow_unversioned_legacy 1 only for audited v0.1 caches")
    declared_crystal = str(payload.get("crystal_theta_convention", "") or "").strip()
    declared_pool = str(payload.get("pool_theta_convention", "") or "").strip()
    if declared_crystal and declared_crystal != LEGACY_CRYSTAL_CONVENTION:
        raise ValueError(f"Legacy sidecar declares unexpected crystal convention: {declared_crystal}")
    if declared_pool and declared_pool != RDKIT_SIGNED_DIHEDRAL_CONVENTION:
        raise ValueError(f"Legacy sidecar declares unexpected pool convention: {declared_pool}")

    migrated = dict(payload)
    theta_crystal = payload.get("theta_crystal_rad", None)
    if theta_crystal is None:
        raise KeyError("theta_crystal_rad missing")
    crystal_v2 = convert_theta_convention(
        theta_crystal,
        source=LEGACY_CRYSTAL_CONVENTION,
        target=RDKIT_SIGNED_DIHEDRAL_CONVENTION,
    )
    migrated["theta_crystal_rad"] = _convert_like(theta_crystal, crystal_v2)

    pool = payload.get("theta_rdkit_pool_rad", None)
    fallback_rows_converted = 0
    if pool is not None:
        pool_np = _as_numpy(pool).copy()
        if pool_np.ndim == 2:
            fallback_rows = _fallback_pool_rows(payload, int(pool_np.shape[0]))
            for row, needs_conversion in enumerate(fallback_rows):
                if needs_conversion:
                    pool_np[row] = np.asarray(
                        convert_theta_convention(
                            pool_np[row],
                            source=LEGACY_CRYSTAL_CONVENTION,
                            target=RDKIT_SIGNED_DIHEDRAL_CONVENTION,
                        )
                    )
                    fallback_rows_converted += 1
            migrated["theta_rdkit_pool_rad"] = _convert_like(pool, pool_np)

    migrated.update(
        {
            "rdkit_torsion_version": RDKIT_TORSION_SIDECAR_V02,
            "sidecar_version": RDKIT_TORSION_SIDECAR_V02,
            "crystal_theta_convention": RDKIT_SIGNED_DIHEDRAL_CONVENTION,
            "pool_theta_convention": RDKIT_SIGNED_DIHEDRAL_CONVENTION,
            "migrated_from_version": version or "legacy_unversioned_v0.1",
            "migration_rule": "crystal:wrap(pi-theta);rdkit_pool:identity;crystal_fallback_pool:wrap(pi-theta)",
        }
    )
    return migrated, {"already_v02": 0, "fallback_pool_rows_converted": int(fallback_rows_converted)}


def _update_json_metadata(source: Path, target: Path, extra: Dict[str, Any]) -> None:
    payload: Dict[str, Any] = {}
    if source.exists():
        try:
            loaded = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except Exception:
            payload = {}
    payload.update(
        {
            "rdkit_torsion_version": RDKIT_TORSION_SIDECAR_V02,
            "sidecar_version": RDKIT_TORSION_SIDECAR_V02,
            "crystal_theta_convention": RDKIT_SIGNED_DIHEDRAL_CONVENTION,
            "pool_theta_convention": RDKIT_SIGNED_DIHEDRAL_CONVENTION,
            **extra,
        }
    )
    _atomic_json_save(payload, target)


def _migrate_complex(
    source_dir: Path,
    target_dir: Path,
    sidecar_name: str,
    overwrite: bool,
    allow_unversioned_legacy: bool,
) -> Dict[str, Any]:
    source_sidecar = source_dir / sidecar_name
    if not source_sidecar.exists():
        raise FileNotFoundError(str(source_sidecar))
    target_sidecar = target_dir / sidecar_name
    if target_sidecar.exists() and not overwrite:
        raise FileExistsError(f"Target sidecar exists: {target_sidecar}")
    excluded = {sidecar_name, "rdkit_torsion_sidecar_meta.json", "rdkit_torsion_sidecar_qc.json"}
    link_counts = _link_or_copy_tree(source_dir, target_dir, excluded)

    payload = torch.load(source_sidecar, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Sidecar is not a dict: {source_sidecar}")
    migrated, migration_stats = _migrate_payload(payload, allow_unversioned_legacy=allow_unversioned_legacy)
    validation = _validate_against_graph(source_dir, migrated)
    if int(validation["graph_validation_available"]) and float(validation["graph_match_rate"]) < 0.995:
        raise RuntimeError(
            f"Migrated crystal angle failed graph reconstruction for {source_dir.name}: {validation}"
        )
    _atomic_torch_save(migrated, target_sidecar)

    json_extra = {
        "migrated_from_root": str(source_dir.parent),
        "migration_rule": migrated.get("migration_rule", "already_v02"),
        **migration_stats,
        **validation,
    }
    _update_json_metadata(
        source_dir / "rdkit_torsion_sidecar_meta.json",
        target_dir / "rdkit_torsion_sidecar_meta.json",
        json_extra,
    )
    _update_json_metadata(
        source_dir / "rdkit_torsion_sidecar_qc.json",
        target_dir / "rdkit_torsion_sidecar_qc.json",
        json_extra,
    )
    theta_n = int(_as_numpy(migrated.get("theta_crystal_rad", [])).size)
    pool = _as_numpy(migrated.get("theta_rdkit_pool_rad", np.zeros((0, theta_n))))
    return {
        "complex_id": source_dir.name,
        "status": "ok",
        "source_version": _sidecar_version(payload) or "legacy_unversioned_v0.1",
        "target_version": RDKIT_TORSION_SIDECAR_V02,
        "torsion_n": theta_n,
        "pool_row_n": int(pool.shape[0]) if pool.ndim == 2 else 0,
        **migration_stats,
        **validation,
        **{f"file_{k}_n": int(v) for k, v in link_counts.items()},
    }


def _complex_dirs(root: Path, sidecar_name: str) -> Iterable[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / sidecar_name).exists())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_roots", nargs="+", required=True)
    ap.add_argument("--output_roots", nargs="*", default=None)
    ap.add_argument("--output_suffix", default="_torsion_v02")
    ap.add_argument("--sidecar_name", default="rdkit_torsion_sidecar.pt")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--progress_every", type=int, default=200)
    ap.add_argument("--overwrite", type=int, choices=[0, 1], default=0)
    ap.add_argument("--allow_unversioned_legacy", type=int, choices=[0, 1], default=1)
    ap.add_argument("--report_csv", required=True)
    args = ap.parse_args()

    inputs = [Path(x).resolve() for x in args.input_roots]
    if args.output_roots:
        outputs = [Path(x).resolve() for x in args.output_roots]
        if len(outputs) != len(inputs):
            raise ValueError("--output_roots must match --input_roots length")
    else:
        outputs = [p.with_name(p.name + str(args.output_suffix)) for p in inputs]
    for source, target in zip(inputs, outputs):
        if source == target:
            raise ValueError("In-place migration is intentionally unsupported; choose a new output root")
        if not source.is_dir():
            raise FileNotFoundError(str(source))
        target.mkdir(parents=True, exist_ok=True)
        for root_file in source.iterdir():
            if root_file.is_file():
                _link_or_copy_file(root_file, target / root_file.name)

    jobs: list[tuple[Path, Path]] = []
    for source, target in zip(inputs, outputs):
        jobs.extend((d, target / d.name) for d in _complex_dirs(source, args.sidecar_name))
    total = len(jobs)
    print(f"[TORSION_V02_MIGRATION][start] total={total} workers={args.workers}", flush=True)
    started = time.time()
    rows: list[Dict[str, Any]] = []
    ok = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        futures = {
            pool.submit(
                _migrate_complex,
                source_dir,
                target_dir,
                args.sidecar_name,
                bool(args.overwrite),
                bool(args.allow_unversioned_legacy),
            ): source_dir
            for source_dir, target_dir in jobs
        }
        for done, future in enumerate(as_completed(futures), 1):
            source_dir = futures[future]
            try:
                row = future.result()
                ok += 1
            except Exception as exc:
                failed += 1
                row = {
                    "complex_id": source_dir.name,
                    "status": "failed",
                    "error": f"{type(exc).__name__}:{exc}",
                }
            rows.append(row)
            if done % max(1, int(args.progress_every)) == 0 or done == total:
                rate = done / max(1e-6, time.time() - started)
                print(
                    f"[TORSION_V02_MIGRATION][progress] {done}/{total} ({100.0 * done / max(1, total):.1f}%) "
                    f"rate={rate:.1f}/s ok={ok} failed={failed}",
                    flush=True,
                )

    report_path = Path(args.report_csv).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: str(row.get("complex_id", ""))))
    summary = {
        "input_roots": [str(x) for x in inputs],
        "output_roots": [str(x) for x in outputs],
        "total": total,
        "ok": ok,
        "failed": failed,
        "elapsed_sec": time.time() - started,
        "report_csv": str(report_path),
    }
    _atomic_json_save(summary, report_path.with_suffix(".summary.json"))
    print(f"[TORSION_V02_MIGRATION][done] {json.dumps(summary, sort_keys=True)}", flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
