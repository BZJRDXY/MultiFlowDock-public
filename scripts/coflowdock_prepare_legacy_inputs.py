#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Geometry import Point3D


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _save_json(obj, p: Path):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_ligand_sdf(original_sdf: Path, coords: np.ndarray, out_sdf: Path):
    suppl = Chem.SDMolSupplier(str(original_sdf), removeHs=False, sanitize=False)
    mol = suppl[0] if suppl and len(suppl) else None
    if mol is None:
        raise RuntimeError(f"failed to read ligand sdf: {original_sdf}")

    n = mol.GetNumAtoms()
    if coords.shape[0] != n:
        raise RuntimeError(f"ligand atom count mismatch: sdf={n}, coords={coords.shape[0]}")

    if mol.GetNumConformers() == 0:
        conf = Chem.Conformer(n)
        mol.AddConformer(conf, assignId=True)
    conf = mol.GetConformer()
    for i in range(n):
        x, y, z = [float(v) for v in coords[i]]
        conf.SetAtomPosition(i, Point3D(x, y, z))

    w = Chem.SDWriter(str(out_sdf))
    w.write(mol)
    w.close()


def _transform_pdb(in_pdb: Path, R: np.ndarray, t: np.ndarray, out_pdb: Path):
    lines_out = []
    for line in in_pdb.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                xyz = R @ np.asarray([x, y, z], dtype=np.float32) + t
                newline = (
                    line[:30]
                    + f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                    + line[54:]
                )
                lines_out.append(newline)
            except Exception:
                lines_out.append(line)
        else:
            lines_out.append(line)
    out_pdb.write_text("\n".join(lines_out) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--id_list", default="", help="Optional newline-separated complex ids to process.")
    ap.add_argument("--limit", type=int, default=0, help="Limit sorted graph cache entries when --id_list is not set.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="Print one line for every successful complex.")
    ap.add_argument("--log_every", type=int, default=100, help="Print compact progress every N complexes. 0 disables periodic progress.")
    args = ap.parse_args()

    root = Path(args.cache_root)
    if args.id_list:
        ids = [ln.strip() for ln in Path(args.id_list).read_text(encoding="utf-8").splitlines() if ln.strip()]
        dirs = [root / cid for cid in ids if (root / cid / "graph.pt").exists()]
    else:
        dirs = sorted([p for p in root.iterdir() if p.is_dir() and (p / "graph.pt").exists()])
        if int(args.limit) > 0:
            dirs = dirs[: int(args.limit)]

    ok = 0
    fail = 0

    total = len(dirs)
    for i, d in enumerate(dirs, 1):
        try:
            meta_path = d / "meta.json"
            meta = _load_json(meta_path)

            align = torch.load(d / "coflow_alignment_sidecar.pt", map_location="cpu", weights_only=False)
            bridge = torch.load(d / "coflow_bridge_sidecar.pt", map_location="cpu", weights_only=False)

            ligand_in = Path(meta.get("input_ligand_sdf_original_holo_frame", ""))
            holo_prot = Path(meta.get("target_holo_protein_pdb", ""))

            if not ligand_in.exists():
                raise FileNotFoundError(f"original ligand sdf not found: {ligand_in}")
            if not holo_prot.exists():
                raise FileNotFoundError(f"holo protein pdb not found: {holo_prot}")

            lig_out = d / "coflow_ligand_holo_apo.sdf"
            holo_aligned_out = d / "coflow_holo_prot_aligned_apo_frame.pdb"

            if args.overwrite or not lig_out.exists():
                coords = bridge["ligand_holo_pos_apo"]
                if torch.is_tensor(coords):
                    coords = coords.detach().cpu().numpy()
                coords = np.asarray(coords, dtype=np.float32)
                _write_ligand_sdf(ligand_in, coords, lig_out)

            if args.overwrite or not holo_aligned_out.exists():
                R = align["holo_to_apo_R"]
                t = align["holo_to_apo_t"]
                if torch.is_tensor(R):
                    R = R.detach().cpu().numpy()
                if torch.is_tensor(t):
                    t = t.detach().cpu().numpy()
                R = np.asarray(R, dtype=np.float32)
                t = np.asarray(t, dtype=np.float32)
                _transform_pdb(holo_prot, R, t, holo_aligned_out)

            # legacy builders need input_ligand_sdf
            meta["input_ligand_sdf"] = str(lig_out)

            # keep graph/protein atom branch based on apo protein
            # but interaction label can use aligned holo protein as target complex
            meta["interaction_protein_pdb"] = str(holo_aligned_out)
            meta["coflow_legacy_inputs_prepared"] = True

            _save_json(meta, meta_path)
            ok += 1
            if args.verbose:
                print(f"[OK] {d.name}", flush=True)

        except Exception as e:
            fail += 1
            print(f"[FAIL] {d.name}: {type(e).__name__}: {e}", flush=True)

        if int(args.log_every) > 0 and (i % int(args.log_every) == 0 or i == total):
            print(f"[PROGRESS] {i}/{total} ok={ok} fail={fail}", flush=True)

    print(json.dumps({"total": total, "ok": ok, "fail": fail}, indent=2, ensure_ascii=False))
    if fail > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
