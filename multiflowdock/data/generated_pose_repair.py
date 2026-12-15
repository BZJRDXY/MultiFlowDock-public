from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from multiflowdock.io import read_ligand_sdf

try:
    from rdkit import Chem
except Exception:  # pragma: no cover
    Chem = None


def _safe_float(x: Any, default: float = math.nan) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def _candidate_keys(complex_id: str) -> List[str]:
    s = str(complex_id)
    keys = [s]
    p = Path(s).name
    if p not in keys:
        keys.append(p)
    for sep in ["/", "\\"]:
        if sep in s:
            x = s.split(sep)[-1]
            if x and x not in keys:
                keys.append(x)
    return keys


def _read_sdf_mol(path: str | Path):
    if Chem is None:
        raise RuntimeError("RDKit is required to load generated SDF repair poses, but rdkit import failed.")
    return read_ligand_sdf(str(path))


def _mol_to_pose_and_feat(mol) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return coordinates plus a lightweight atom-order signature.

    IMPORTANT: do not call multiflowdock.chemistry.ligand.atom_features() here.
    That helper builds RDKit donor/acceptor SMARTS every call, and some RDKit
    builds print SMARTS parse errors repeatedly for those patterns. During DDP
    training this can flood stderr and make workers appear hung. For generated
    repair we only need a stable atom-order sanity signature, not the full model
    feature vector.
    """
    conf = mol.GetConformer()
    arr = []
    sig = []
    for i in range(mol.GetNumAtoms()):
        pt = conf.GetAtomPosition(i)
        arr.append([float(pt.x), float(pt.y), float(pt.z)])
        a = mol.GetAtomWithIdx(i)
        hyb = int(a.GetHybridization())
        sig.append([
            int(a.GetAtomicNum()),
            int(a.GetFormalCharge()),
            int(a.GetIsAromatic()),
            int(a.IsInRing()),
            int(a.GetTotalDegree()),
            int(a.GetTotalValence()),
            hyb,
        ])
    coords = torch.tensor(arr, dtype=torch.float32)
    feat = torch.tensor(sig, dtype=torch.int64)
    return coords, feat


def _read_sdf_pose(path: str | Path) -> Tuple[torch.Tensor, torch.Tensor]:
    mol = _read_sdf_mol(path)
    return _mol_to_pose_and_feat(mol)


def _feature_match(candidate_feat: torch.Tensor, batch_feat: torch.Tensor, *, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    if candidate_feat.shape != batch_feat.shape:
        return False
    return bool(torch.equal(candidate_feat.to(torch.int64), batch_feat.to(torch.int64)))


def _path_cache_key(candidate_path: str, ref_ligand_input: str) -> str:
    cp = str(candidate_path or "").strip()
    rp = str(ref_ligand_input or "").strip()
    return f"{cp}||{rp}"


def _enumerate_full_atom_mappings(candidate_mol, ref_mol, *, max_matches: int = 128) -> List[Tuple[int, ...]]:
    if candidate_mol is None or ref_mol is None:
        return []
    if int(candidate_mol.GetNumAtoms()) != int(ref_mol.GetNumAtoms()):
        return []
    found: List[Tuple[int, ...]] = []
    seen = set()
    for use_chirality in (True, False):
        try:
            matches = ref_mol.GetSubstructMatches(
                candidate_mol,
                uniquify=False,
                useChirality=use_chirality,
                maxMatches=max_matches,
            )
        except TypeError:
            matches = ref_mol.GetSubstructMatches(
                candidate_mol,
                uniquify=False,
                useChirality=use_chirality,
            )
        except Exception:
            matches = ()
        for m in matches:
            if len(m) != int(ref_mol.GetNumAtoms()):
                continue
            key = tuple(int(x) for x in m)
            if key in seen:
                continue
            seen.add(key)
            found.append(key)
            if len(found) >= max_matches:
                return found
    return found


def _inverse_ref_order(match: Tuple[int, ...], n_atoms: int) -> Optional[torch.Tensor]:
    inv = [-1] * int(n_atoms)
    for cand_idx, ref_idx in enumerate(match):
        ref_idx_i = int(ref_idx)
        if ref_idx_i < 0 or ref_idx_i >= int(n_atoms) or inv[ref_idx_i] != -1:
            return None
        inv[ref_idx_i] = int(cand_idx)
    if any(x < 0 for x in inv):
        return None
    return torch.tensor(inv, dtype=torch.long)


def _read_sdf_pose_aligned_to_reference(candidate_path: str | Path, ref_ligand_input: str | Path) -> Tuple[torch.Tensor, torch.Tensor, str]:
    candidate_mol = _read_sdf_mol(candidate_path)
    coords, feat = _mol_to_pose_and_feat(candidate_mol)

    ref_path = Path(str(ref_ligand_input or "")).expanduser()
    if not str(ref_path).strip() or not ref_path.exists():
        return coords, feat, "no_ref_ligand"

    try:
        ref_mol = _read_sdf_mol(ref_path)
    except Exception:
        return coords, feat, "ref_load_error"
    if int(candidate_mol.GetNumAtoms()) != int(ref_mol.GetNumAtoms()):
        return coords, feat, "ref_atom_count_mismatch"

    _ref_coords, ref_feat = _mol_to_pose_and_feat(ref_mol)
    if _feature_match(feat, ref_feat):
        return coords, feat, "already_ref_order"

    matches = _enumerate_full_atom_mappings(candidate_mol, ref_mol)
    for match in matches:
        inv = _inverse_ref_order(match, int(ref_mol.GetNumAtoms()))
        if inv is None:
            continue
        feat_reordered = feat.index_select(0, inv)
        if not _feature_match(feat_reordered, ref_feat):
            continue
        coords_reordered = coords.index_select(0, inv)
        return coords_reordered, feat_reordered, "reordered_to_ref"
    return coords, feat, "ref_reorder_failed"


class GeneratedPoseRepairBank:
    """Runtime loader for offline generated-pose repair SDFs.

    The bank is keyed by ``complex_id`` and returns generated ligand coordinates
    matching the ligand atom order stored in the original cache graph. It is
    deliberately read-only and never writes to cache roots.
    """

    def __init__(
        self,
        index_csv: str = "",
        *,
        max_per_complex: int = 16,
        cache_coords: bool = True,
        seed: int = 0,
    ) -> None:
        self.index_csv = str(index_csv or "")
        self.max_per_complex = int(max_per_complex)
        self.cache_coords = bool(cache_coords)
        self.rng = random.Random(int(seed))
        self.by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._pose_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, str]] = {}
        self._primary_complex_ids: set[str] = set()
        if not self.index_csv:
            return
        path = Path(self.index_csv).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"generated pose repair index does not exist: {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sdf = row.get("candidate_sdf_path", "")
                if not sdf or not Path(sdf).exists():
                    continue
                cid = str(row.get("complex_id", "") or "")
                if not cid:
                    continue
                self._primary_complex_ids.add(cid)
                row = dict(row)
                row["rank_int"] = _safe_int(row.get("rank", row.get("upperbound_index", 999999)), 999999)
                row["repair_priority_float"] = _safe_float(row.get("repair_priority", ""), math.nan)
                row["candidate_n_atoms_int"] = _safe_int(row.get("candidate_n_atoms", 0), 0)
                for k in [
                    "true_rmsd",
                    "pocket_center_dist",
                    "internal_conf_rmsd",
                    "rotation_angle_deg",
                    "torsion_mae_deg",
                    "bond_len_mae",
                    "severe_clash_pairs",
                ]:
                    row[k + "_float"] = _safe_float(row.get(k, ""))
                self.by_id[cid].append(row)
                for alias in _candidate_keys(cid):
                    if alias != cid:
                        self.by_id[alias].append(row)
        for cid, rows in list(self.by_id.items()):
            # Prefer train-ready repair_priority when available.  This is more
            # reliable than rank for indexes built from all candidates, because
            # all-candidate rows may not have an oracle top-k rank.
            rows = sorted(
                rows,
                key=lambda r: (
                    float(r.get("repair_priority_float", math.nan)) if math.isfinite(float(r.get("repair_priority_float", math.nan))) else 1e9,
                    int(r.get("rank_int", 999999)),
                    str(r.get("candidate_sdf_path", "")),
                ),
            )
            if self.max_per_complex > 0:
                rows = rows[: self.max_per_complex]
            self.by_id[cid] = rows

    @property
    def n_complex(self) -> int:
        return len(self._primary_complex_ids)

    @property
    def n_pose(self) -> int:
        seen = set()
        for rows in self.by_id.values():
            for r in rows:
                seen.add(str(r.get("candidate_sdf_path", "")))
        return len(seen)

    def _load_pose(self, path: str, ref_ligand_input: str = "") -> Tuple[torch.Tensor, torch.Tensor, str]:
        cache_key = _path_cache_key(path, ref_ligand_input)
        if self.cache_coords and cache_key in self._pose_cache:
            return self._pose_cache[cache_key]
        payload = _read_sdf_pose_aligned_to_reference(path, ref_ligand_input)
        if self.cache_coords:
            self._pose_cache[cache_key] = payload
        return payload

    def sample_for_batch(
        self,
        batch: Any,
        lig_pos_gt: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Dict[str, Any]]:
        complex_ids = list(getattr(batch, "complex_id", []) or [])
        n_atom = getattr(batch, "n_atom", None)
        atom_batch = getattr(batch, "atom_batch", None)
        # We only need atom counts and reference-based reordering at runtime.
        # Avoid comparing full ligand atom features here, because computing them
        # from SDFs repeatedly triggers noisy RDKit SMARTS parsing in some builds.
        if not complex_ids or n_atom is None or atom_batch is None:
            return None
        B = int(len(complex_ids))
        lig_pos_t = lig_pos_gt.detach().clone().to(device=device, dtype=dtype)
        mask = torch.zeros((B,), device=device, dtype=torch.bool)
        rows_used: List[Dict[str, Any]] = []
        rows_by_batch: List[Optional[Dict[str, Any]]] = [None for _ in range(B)]
        metrics = {
            "true_rmsd": [],
            "pocket_center_dist": [],
            "torsion_mae_deg": [],
            "rotation_angle_deg": [],
            "internal_conf_rmsd": [],
            "bond_len_mae": [],
            "severe_clash_pairs": [],
            "rank": [],
        }
        debug = {
            "complex_hit": 0,
            "complex_miss": 0,
            "atom_count_mismatch": 0,
            "atom_order_unsafe": 0,
            "feature_mismatch": 0,  # backward-compatible alias for older trainer logs
            "load_error": 0,
            "candidates_tried": 0,
            "reordered_to_ref": 0,
            "already_ref_order": 0,
            "ref_reorder_failed": 0,
            "no_ref_ligand": 0,
            "ref_load_error": 0,
            "ref_atom_count_mismatch": 0,
        }
        atom_batch_dev = atom_batch.to(device=device)
        for b, cid in enumerate(complex_ids):
            candidates: List[Dict[str, Any]] = []
            for k in _candidate_keys(str(cid)):
                candidates = self.by_id.get(k, [])
                if candidates:
                    break
            if not candidates:
                debug["complex_miss"] += 1
                continue
            order = list(range(len(candidates)))
            self.rng.shuffle(order)
            n_b = int(n_atom[b].item()) if torch.is_tensor(n_atom) else int(n_atom[b])
            atom_mask = atom_batch_dev == int(b)
            # Candidate coordinates will be reordered to the reference ligand order
            # inside _load_pose(). The cache was validated against that same order,
            # so atom count + successful ref reorder is enough for runtime loading.
            for idx in order[: min(8, len(candidates))]:
                row = candidates[idx]
                debug["candidates_tried"] += 1
                candidate_n_atoms = int(row.get("candidate_n_atoms_int", 0) or 0)
                if candidate_n_atoms > 0 and candidate_n_atoms != n_b:
                    debug["atom_count_mismatch"] += 1
                    continue
                path = str(row.get("candidate_sdf_path", ""))
                ref_ligand_input = str(row.get("ref_ligand_input", "") or "")
                try:
                    coords_cpu, feat_cpu, order_status = self._load_pose(path, ref_ligand_input)
                except Exception:
                    debug["load_error"] += 1
                    continue
                if order_status in debug:
                    debug[order_status] += 1
                if int(coords_cpu.shape[0]) != n_b or int(feat_cpu.shape[0]) != n_b:
                    debug["atom_count_mismatch"] += 1
                    continue
                if order_status not in ("already_ref_order", "reordered_to_ref"):
                    # Do not train on poses whose atom order could not be safely
                    # aligned to the reference/cache ligand order.
                    debug["atom_order_unsafe"] += 1
                    debug["feature_mismatch"] += 1
                    continue
                lig_pos_t[atom_mask] = coords_cpu.to(device=device, dtype=dtype)
                mask[b] = True
                debug["complex_hit"] += 1
                rows_used.append(row)
                rows_by_batch[b] = row
                metrics["true_rmsd"].append(float(row.get("true_rmsd_float", math.nan)))
                metrics["pocket_center_dist"].append(float(row.get("pocket_center_dist_float", math.nan)))
                metrics["torsion_mae_deg"].append(float(row.get("torsion_mae_deg_float", math.nan)))
                metrics["rotation_angle_deg"].append(float(row.get("rotation_angle_deg_float", math.nan)))
                metrics["internal_conf_rmsd"].append(float(row.get("internal_conf_rmsd_float", math.nan)))
                metrics["bond_len_mae"].append(float(row.get("bond_len_mae_float", math.nan)))
                metrics["severe_clash_pairs"].append(float(row.get("severe_clash_pairs_float", math.nan)))
                metrics["rank"].append(float(row.get("rank_int", math.nan)))
                break
        if not bool(mask.any()):
            return None
        return {
            "lig_pos_t": lig_pos_t,
            "complex_mask": mask,
            "rows": rows_used,
            "rows_by_batch": rows_by_batch,
            "metrics": metrics,
            "debug": debug,
        }
