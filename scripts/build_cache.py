#!/usr/bin/env python
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Allow running as: `python scripts/build_cache.py ...` without requiring an editable install.
# When executed this way, Python's import path points at `scripts/` and does not
# include the repo root, so `import multiflowdock` would fail.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import time
import yaml

from multiflowdock.io import find_complex_ids
from multiflowdock.builder import build_one


def _disable_rdkit_logging() -> None:
    """Suppress RDKit's noisy logger output.

    This prevents console spam like SMARTS Parse Error messages (RDKit often
    prints these at "error" level even when processing continues).
    """
    try:
        from rdkit import RDLogger  # type: ignore

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        # RDKit may be unavailable in minimal environments.
        pass


def _build_one_wrapped(*args, **kwargs):
    """Wrapper to ensure logging suppression also applies in worker processes."""
    _disable_rdkit_logging()
    return build_one(*args, **kwargs)

def parse_args():
    ap = argparse.ArgumentParser(description="MultiFlowDock graph cache builder (anchors + projection labels).")
    ap.add_argument("--config", default=None, help="Optional YAML config file (e.g., configs/dataset.yaml). CLI args override config when provided.")
    ap.add_argument("--input_root", default=None, help="Dataset root with <complex_id>/ subfolders.")
    ap.add_argument("--output_root", default=None, help="Where to write cache.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for seed conformer generation and projection search.")
    ap.add_argument(
        "--seed_source",
        type=str,
        default="fallback",
        choices=["etkdg", "input", "fallback"],
        help="Seed conformer source: etkdg, input (use ligand conformer), or fallback.",
    )
    ap.add_argument("--seed_max_attempts", type=int, default=50, help="Max attempts for ETKDG embedding.")
    ap.add_argument("--seed_uff_opt", action="store_true", help="Apply a small UFF minimization to the selected seed conformer.")
    ap.add_argument("--seed_n_confs", type=int, default=0, help="Number of ETKDG seed conformers to generate for seed selection (0=auto).")
    ap.add_argument("--seed_prune_rms_thresh", type=float, default=0.35, help="RDKit conformer pruning RMS threshold for ETKDG seed pool.")
    ap.add_argument("--seed_max_ff_iters", type=int, default=200, help="Max MMFF/UFF optimization iterations per seed conformer.")
    ap.add_argument("--seed_energy_window", type=float, default=15.0, help="Keep ETKDG seed candidates within min_energy + window before projection-based seed selection.")
    ap.add_argument("--seed_topk_project", type=int, default=6, help="Project only top-K prelim ETKDG seed candidates when choosing the best seed.")
    ap.add_argument(
        "--inter_mode",
        type=str,
        default="implicit",
        choices=["implicit", "explicit"],
        help="Inter-graph topology storage: implicit (counts only) or explicit (store full bipartite edges).",
    )
    ap.add_argument("--proj_n_random", type=int, default=64, help="Random torsion samples for projection.")
    ap.add_argument("--proj_refine_steps", type=int, default=15, help="Coordinate descent steps for projection.")
    # Anchor sampling (PocketAnchor-style, no external dependencies)
    ap.add_argument("--anchor_max", type=int, default=None, help="Cap number of anchors per complex (e.g., 256).")
    ap.add_argument("--anchor_min", type=int, default=None, help="Minimum number of anchors for tiny proteins (e.g., 128).")
    ap.add_argument("--anchor_grid_spacing", type=float, default=None, help="Grid spacing d_g in Å (e.g., 2.5).")
    ap.add_argument("--anchor_threshold", type=float, default=None, help="Anchor clustering threshold d_a in Å (e.g., 6-8).")
    ap.add_argument("--anchor_dist_min", type=float, default=None, help="Keep grid points with nearest-atom distance >= this (Å).")
    ap.add_argument("--anchor_dist_max", type=float, default=None, help="Keep grid points with nearest-atom distance <= this (Å).")
    ap.add_argument("--anchor_bbox_margin", type=float, default=None, help="Bounding box margin before grid sampling (Å).")
    ap.add_argument("--anchor_local_atom_radius", type=float, default=None, help="Local atom density radius for anchor features (Å).")
    ap.add_argument("--n_jobs", type=int, default=1, help="Parallel workers.")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N complexes (0 means all).")
    return ap.parse_args()

def main():
    args = parse_args()
    # Keep console output readable (also applies in worker processes via wrapper)
    _disable_rdkit_logging()
    cfg = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    input_root = args.input_root or cfg.get("input_root")
    output_root = args.output_root or cfg.get("output_root")
    if not input_root or not output_root:
        raise SystemExit("Need --input_root/--output_root or provide them in --config YAML.")


    # Anchor config: start from YAML (if provided) and override with CLI args when set.
    anchor_cfg = dict(cfg.get('anchors', {}) or {})
    # Map CLI overrides to AnchorConfig fields
    if args.anchor_max is not None: anchor_cfg['max_anchors'] = int(args.anchor_max)
    if args.anchor_min is not None: anchor_cfg['min_anchors'] = int(args.anchor_min)
    if args.anchor_grid_spacing is not None: anchor_cfg['grid_spacing'] = float(args.anchor_grid_spacing)
    if args.anchor_threshold is not None: anchor_cfg['anchor_threshold'] = float(args.anchor_threshold)
    if args.anchor_dist_min is not None: anchor_cfg['dist_min'] = float(args.anchor_dist_min)
    if args.anchor_dist_max is not None: anchor_cfg['dist_max'] = float(args.anchor_dist_max)
    if args.anchor_bbox_margin is not None: anchor_cfg['bbox_margin'] = float(args.anchor_bbox_margin)
    if args.anchor_local_atom_radius is not None: anchor_cfg['local_atom_radius'] = float(args.anchor_local_atom_radius)

    ids = find_complex_ids(input_root)
    if args.limit and args.limit > 0:
        ids = ids[:args.limit]

    Path(output_root).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    results = []
    if args.n_jobs <= 1:
        for cid in ids:
            r = _build_one_wrapped(
                input_root=input_root,
                complex_id=cid,
                output_root=output_root,
                anchor_cfg=anchor_cfg,
                
                seed_source=args.seed_source,
                seed_conformer_seed=args.seed,
                seed_max_attempts=args.seed_max_attempts,
                seed_use_uff_opt=args.seed_uff_opt,
                seed_n_confs=args.seed_n_confs,
                seed_prune_rms_thresh=args.seed_prune_rms_thresh,
                seed_max_ff_iters=args.seed_max_ff_iters,
                seed_energy_window=args.seed_energy_window,
                seed_topk_project=args.seed_topk_project,
                proj_n_random=args.proj_n_random,
                proj_refine_steps=args.proj_refine_steps,
                inter_mode=args.inter_mode,
            )
            results.append((cid, r["qc"]["ok"], r["qc"].get("code"), r["qc"].get("message")))
            print(f"[{cid}] ok={r['qc']['ok']} code={r['qc'].get('code')} msg={r['qc'].get('message')}")
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            futs = []
            for cid in ids:
                futs.append(
                    ex.submit(
                        _build_one_wrapped,
                        input_root=input_root,
                        complex_id=cid,
                        output_root=output_root,
                        anchor_cfg=anchor_cfg,
                        
                        seed_source=args.seed_source,
                        seed_conformer_seed=args.seed,
                        seed_max_attempts=args.seed_max_attempts,
                        seed_use_uff_opt=args.seed_uff_opt,
                        seed_n_confs=args.seed_n_confs,
                        seed_prune_rms_thresh=args.seed_prune_rms_thresh,
                        seed_max_ff_iters=args.seed_max_ff_iters,
                        seed_energy_window=args.seed_energy_window,
                        seed_topk_project=args.seed_topk_project,
                        proj_n_random=args.proj_n_random,
                        proj_refine_steps=args.proj_refine_steps,
                        inter_mode=args.inter_mode,
                    )
                )
            for fut in as_completed(futs):
                r = fut.result()
                cid = r["meta"]["complex_id"]
                results.append((cid, r["qc"]["ok"], r["qc"].get("code"), r["qc"].get("message")))
                print(f"[{cid}] ok={r['qc']['ok']} code={r['qc'].get('code')} msg={r['qc'].get('message')}")

    # summary
    ok = sum(1 for _, b, _, _ in results if b)
    fail = len(results) - ok
    summary = {
        "input_root": input_root,
        "output_root": output_root,
        "n_total": len(results),
        "n_ok": ok,
        "n_fail": fail,
        "elapsed_sec": time.time() - t0,
        "fails": [
            {"id": cid, "code": code, "message": msg}
            for cid, okflag, code, msg in results
            if not okflag
        ],
    }
    (Path(args.output_root)/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
