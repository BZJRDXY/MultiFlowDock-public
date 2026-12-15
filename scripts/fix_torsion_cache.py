#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/fix_torsion_cache.py

Post-hoc normalizer for torsion fields in MultiFlowDock cache graphs (graph.pt).

Why you may need it
- Older cache versions stored:
    - rotatable_bonds as an empty 1D array (shape (0,)) when T=0
    - torsion_groups as a list of dicts (metadata objects), not a plain list-of-indices
  This breaks downstream code that expects stable schema for torsion DOF.

What it does
- rotatable_bonds -> torch.long of shape (T,2) (empty -> (0,2))
- torsion_groups  -> list[list[int]] (each entry is rotating-side atom indices)
- (optional) if torsion_groups was dict-like, keep a copy in torsion_groups_meta for auditing
- torsion_dihedral_quads -> torch.long of shape (T,4) if present (empty -> (0,4))

Safety note
- This script loads graph.pt with torch.load(weights_only=False).
  Only run on caches you generated yourself / trust.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


def _as_list_int(x: Any) -> List[int]:
    if x is None:
        return []
    if torch.is_tensor(x):
        return [int(v) for v in x.detach().cpu().flatten().tolist()]
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            try:
                out.append(int(v))
            except Exception:
                pass
        return out
    # numpy arrays or scalars
    try:
        import numpy as np  # local import
        if isinstance(x, np.ndarray):
            return [int(v) for v in x.reshape(-1).tolist()]
    except Exception:
        pass
    try:
        return [int(x)]
    except Exception:
        return []


def normalize_graph(g: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (g_norm, stats)."""
    stats = {
        "had_rotatable_bonds": "rotatable_bonds" in g,
        "had_torsion_groups": "torsion_groups" in g,
        "changed": False,
        "T_before": None,
        "T_after": None,
        "kept_meta": False,
    }

    # rotatable_bonds
    rb = g.get("rotatable_bonds", None)
    if rb is None:
        rb_t = torch.zeros((0, 2), dtype=torch.long)
        stats["T_before"] = 0
        stats["changed"] = True
    else:
        if torch.is_tensor(rb):
            rb_t = rb.detach().cpu().to(torch.long)
        else:
            rb_t = torch.as_tensor(rb, dtype=torch.long)
        if rb_t.ndim == 1 and rb_t.numel() == 0:
            rb_t = rb_t.reshape(0, 2)
        elif rb_t.ndim == 2 and rb_t.shape[1] == 2:
            pass
        else:
            # attempt to coerce
            flat = rb_t.reshape(-1)
            if flat.numel() % 2 == 0:
                rb_t = flat.reshape(-1, 2)
            else:
                rb_t = torch.zeros((0, 2), dtype=torch.long)
        stats["T_before"] = int(rb_t.shape[0])

    # torsion_groups
    tg = g.get("torsion_groups", None)
    meta = None
    tg_out: List[List[int]] = []
    if tg is None:
        tg_out = []
    else:
        # legacy dict schema
        if isinstance(tg, (list, tuple)) and len(tg) > 0 and isinstance(tg[0], dict):
            meta = tg
            for item in tg:
                tg_out.append(_as_list_int(item.get("group", [])))
        else:
            # expected schema: list[list[int]] or list[tensor]
            if isinstance(tg, (list, tuple)):
                for item in tg:
                    tg_out.append(_as_list_int(item))
            else:
                tg_out = []

    # torsion_dihedral_quads
    quads = g.get("torsion_dihedral_quads", None)
    if quads is None:
        quads_t = torch.zeros((len(tg_out), 4), dtype=torch.long)
    else:
        if torch.is_tensor(quads):
            quads_t = quads.detach().cpu().to(torch.long)
        else:
            quads_t = torch.as_tensor(quads, dtype=torch.long)
        if quads_t.ndim == 1 and quads_t.numel() == 0:
            quads_t = quads_t.reshape(0, 4)
        elif quads_t.ndim == 2 and quads_t.shape[1] == 4:
            pass
        else:
            flat = quads_t.reshape(-1)
            if flat.numel() % 4 == 0:
                quads_t = flat.reshape(-1, 4)
            else:
                quads_t = torch.zeros((len(tg_out), 4), dtype=torch.long)

    # align lengths: T should match torsion_groups length (best effort)
    T = int(rb_t.shape[0])
    if len(tg_out) != T:
        # If rb exists but tg missing/short, pad with empty groups.
        if len(tg_out) < T:
            tg_out = tg_out + [[] for _ in range(T - len(tg_out))]
        else:
            tg_out = tg_out[:T]
        stats["changed"] = True

    # If no rb but tg exists, set rb to (len(tg),2) zeros (not ideal but keeps shapes)
    stats["T_after"] = int(T)

    # decide if anything changed
    g_norm = dict(g)
    g_norm["rotatable_bonds"] = rb_t
    g_norm["torsion_groups"] = tg_out
    g_norm["torsion_dihedral_quads"] = quads_t
    if meta is not None:
        g_norm["torsion_groups_meta"] = meta
        stats["kept_meta"] = True

    stats["changed"] = True  # we are normalizing in-place by design
    return g_norm, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", type=str, required=True, help="Cache root folder containing <cid>/graph.pt")
    ap.add_argument("--inplace", action="store_true", help="Modify graph.pt in-place. If not set, write *_fixed.pt next to it.")
    ap.add_argument("--pattern", type=str, default="*/graph.pt", help="Glob pattern under cache_root to find graph.pt files.")
    args = ap.parse_args()

    cache_root = Path(args.cache_root).resolve()
    gps = sorted(cache_root.glob(args.pattern))

    n = 0
    n_changed = 0
    kept_meta = 0
    errs: List[Dict[str, str]] = []

    for gp in gps:
        cid = gp.parent.name
        try:
            g = torch.load(gp, map_location="cpu", weights_only=False)
            if not isinstance(g, dict):
                raise TypeError(f"graph.pt is not a dict, got {type(g)}")
            g2, st = normalize_graph(g)
            n += 1
            n_changed += 1
            kept_meta += int(st.get("kept_meta", False))

            out = gp if args.inplace else gp.with_name(gp.stem + "_fixed.pt")
            torch.save(g2, out)
        except Exception as e:
            errs.append({"complex_id": cid, "file": str(gp), "error": repr(e)})

    report = {
        "cache_root": str(cache_root),
        "n_graph": n,
        "n_fixed": n_changed,
        "n_fixed_with_meta": kept_meta,
        "n_error": len(errs),
        "errors": errs[:50],
        "note": "Only the first 50 errors are included in this JSON for readability.",
    }
    out_report = cache_root / "fix_torsion_report.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Cache: {cache_root}")
    print(f"Graphs scanned: {len(gps)}  fixed: {n_changed}  errors: {len(errs)}")
    print(f"Wrote report: {out_report}")
    if errs:
        print("First errors:")
        for r in errs[:10]:
            print("  ", r["complex_id"], r["error"])


if __name__ == "__main__":
    main()
