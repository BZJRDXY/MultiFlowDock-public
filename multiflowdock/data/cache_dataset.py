from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import json
import re
import torch


_PDB_ID_RE = re.compile(r"(?<![a-z0-9])([0-9][a-z0-9]{3})(?![a-z0-9])", re.IGNORECASE)
_AFFINITY_TYPE_ID = {"": 0, "kd": 1, "ki": 2, "ic50": 3}
_AFFINITY_CLASS_ID = {"kd": 0, "ki": 1, "ic50": 2}
_AFFINITY_PRIORITY = {"kd": 2, "ki": 2, "ic50": 1, "": 0}


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _infer_pdb_id_from_complex_id(complex_id: str) -> str:
    """Infer a 4-character PDB ID from cache complex IDs without ligand lookup."""
    s = str(complex_id or "").strip().lower()
    if not s:
        return ""
    candidates = [s]
    for sep in ("__", "_", "-", "."):
        if sep in s:
            candidates.append(s.split(sep, 1)[0])
    for cand in candidates:
        cand = cand.strip().lower()
        if _PDB_ID_RE.fullmatch(cand):
            return cand
        m = _PDB_ID_RE.search(cand)
        if m:
            return m.group(1).lower()
    return ""


def _parse_affinity_type(text: str) -> str:
    raw = str(text or "")
    m = re.search(r"\b(Kd|Ki|IC50)\b", raw, flags=re.IGNORECASE)
    return m.group(1).lower() if m else ""


def _parse_pdbbind_affinity_index(index_path: str | Path | None) -> Dict[str, Dict[str, Any]]:
    """Read a PDBbind index or match-row CSV/TSV and keep one label per PDB ID.

    The online matching policy is deliberately PDB-ID-only.  If both Kd/Ki and
    IC50 labels exist for a PDB ID, Kd/Ki wins; no APObind/Apo2Mol or ligand
    identity quality weighting is applied here.
    """
    if index_path is None:
        return {}
    path = Path(index_path)
    if not str(path).strip() or (not path.exists()):
        return {}
    labels: Dict[str, Dict[str, Any]] = {}
    try:
        lines = path.read_text(errors="ignore").splitlines()
    except Exception:
        return {}
    if lines and "," in lines[0] and "pAffinity" in lines[0]:
        reader = csv.DictReader(lines)
        for row in reader:
            pdb_id = str(
                row.get("inferred_pdb_id")
                or row.get("pdb_id")
                or row.get("pdb")
                or row.get("PDB")
                or ""
            ).strip().lower()
            if not _PDB_ID_RE.fullmatch(pdb_id):
                continue
            pdb_in = str(row.get("pdb_in_pdbbind", "1")).strip().lower()
            if pdb_in in {"0", "false", "no", "nan"}:
                continue
            try:
                p_affinity = float(str(row.get("pAffinity", row.get("p_affinity", ""))).strip())
            except Exception:
                continue
            raw_affinity = str(row.get("raw_affinity", "") or "")
            affinity_type = (
                _parse_affinity_type(str(row.get("affinity_type", "") or ""))
                or _parse_affinity_type(raw_affinity)
                or _parse_affinity_type(str(row))
            )
            if affinity_type not in _AFFINITY_CLASS_ID:
                continue
            rec = {
                "pdb_id": pdb_id,
                "p_affinity": float(p_affinity),
                "affinity_type": affinity_type,
                "affinity_type_id": int(_AFFINITY_TYPE_ID.get(affinity_type, 0)),
                "affinity_type_class_id": int(_AFFINITY_CLASS_ID[affinity_type]),
                "raw_affinity": raw_affinity,
                "raw_line": json.dumps(row, ensure_ascii=False),
                "priority": int(_AFFINITY_PRIORITY.get(affinity_type, 0)),
            }
            old = labels.get(pdb_id)
            if old is None or int(rec["priority"]) > int(old.get("priority", 0)):
                labels[pdb_id] = rec
        return labels

    if lines and "\t" in lines[0] and "pAffinity" in lines[0]:
        reader = csv.DictReader(lines, delimiter="\t")
        for row in reader:
            pdb_id = str(row.get("inferred_pdb_id") or row.get("pdb_id") or row.get("pdb") or "").strip().lower()
            if not _PDB_ID_RE.fullmatch(pdb_id):
                continue
            try:
                p_affinity = float(str(row.get("pAffinity", row.get("p_affinity", ""))).strip())
            except Exception:
                continue
            raw_affinity = str(row.get("raw_affinity", "") or "")
            affinity_type = _parse_affinity_type(str(row.get("affinity_type", "") or "")) or _parse_affinity_type(raw_affinity) or _parse_affinity_type(str(row))
            if affinity_type not in _AFFINITY_CLASS_ID:
                continue
            rec = {
                "pdb_id": pdb_id,
                "p_affinity": float(p_affinity),
                "affinity_type": affinity_type,
                "affinity_type_id": int(_AFFINITY_TYPE_ID.get(affinity_type, 0)),
                "affinity_type_class_id": int(_AFFINITY_CLASS_ID[affinity_type]),
                "raw_affinity": raw_affinity,
                "raw_line": json.dumps(row, ensure_ascii=False),
                "priority": int(_AFFINITY_PRIORITY.get(affinity_type, 0)),
            }
            old = labels.get(pdb_id)
            if old is None or int(rec["priority"]) > int(old.get("priority", 0)):
                labels[pdb_id] = rec
        return labels

    for line in lines:
        raw_line = str(line or "").strip()
        if not raw_line or raw_line.startswith("#"):
            continue
        left = raw_line.split("//", 1)[0].strip()
        parts = left.split()
        if len(parts) < 4:
            continue
        pdb_id = parts[0].strip().lower()
        if not _PDB_ID_RE.fullmatch(pdb_id):
            continue
        try:
            p_affinity = float(parts[3])
        except Exception:
            continue
        raw_affinity = parts[4] if len(parts) > 4 else ""
        affinity_type = _parse_affinity_type(raw_affinity) or _parse_affinity_type(raw_line)
        if affinity_type not in _AFFINITY_CLASS_ID:
            continue
        rec = {
            "pdb_id": pdb_id,
            "p_affinity": float(p_affinity),
            "affinity_type": affinity_type,
            "affinity_type_id": int(_AFFINITY_TYPE_ID.get(affinity_type, 0)),
            "affinity_type_class_id": int(_AFFINITY_CLASS_ID[affinity_type]),
            "raw_affinity": raw_affinity,
            "raw_line": raw_line,
            "priority": int(_AFFINITY_PRIORITY.get(affinity_type, 0)),
        }
        old = labels.get(pdb_id)
        if old is None or int(rec["priority"]) > int(old.get("priority", 0)):
            labels[pdb_id] = rec
    return labels


def list_complex_ids(cache_root: Path) -> List[str]:
    v2_root_manifest = cache_root / "root_manifest.json"
    if v2_root_manifest.is_file():
        try:
            manifest = _read_json(v2_root_manifest)
            if str(manifest.get("contract_version", "")) == "coflowdock-pt-v2-manifest-5":
                return sorted(str(row["raw_sample_id"]) for row in manifest.get("samples", []))
        except Exception:
            # The strict V2 loader will emit the authoritative error.  Do not
            # silently reinterpret a malformed V2 root as a legacy cache.
            raise
    ids: List[str] = []
    for p in cache_root.iterdir():
        if not p.is_dir():
            continue
        if (p / "graph.pt").exists():
            ids.append(p.name)
    ids.sort()
    return ids


def _to_tensor(x: Any, dtype: Optional[torch.dtype] = None) -> Any:
    if torch.is_tensor(x):
        return x if dtype is None else x.to(dtype)
    if isinstance(x, (str, bytes)):
        return x
    if isinstance(x, dict):
        return x
    try:
        t = torch.as_tensor(x)
        if dtype is not None:
            t = t.to(dtype)
        return t
    except Exception:
        return x


def _canonicalize_torsion(g: Dict[str, Any]) -> Dict[str, Any]:
    # rotatable_bonds: [T,2] long
    rot = g.get("rotatable_bonds", None)
    if rot is None:
        rot_t = torch.zeros((0, 2), dtype=torch.long)
    else:
        rot_t = _to_tensor(rot, dtype=torch.long)
        if torch.is_tensor(rot_t):
            if rot_t.ndim == 1 and rot_t.numel() == 0:
                rot_t = torch.zeros((0, 2), dtype=torch.long)
            elif rot_t.ndim == 2 and rot_t.shape[1] == 2:
                pass
            elif rot_t.numel() == 0:
                rot_t = torch.zeros((0, 2), dtype=torch.long)
            else:
                rot_t = rot_t.reshape(-1, 2) if rot_t.numel() % 2 == 0 else torch.zeros((0, 2), dtype=torch.long)
        else:
            rot_t = torch.zeros((0, 2), dtype=torch.long)
    T = int(rot_t.shape[0])

    # torsion_groups: list[dict] or dict -> ragged mapping
    torsion_group_index: List[int] = []
    torsion_group_tid: List[int] = []
    groups = g.get("torsion_groups", None)
    if T > 0 and groups is not None:
        if isinstance(groups, list) and len(groups) == T:
            for k, item in enumerate(groups):
                grp = item.get("group", []) if isinstance(item, dict) else item
                if grp is None:
                    grp = []
                for a in grp:
                    try:
                        torsion_group_index.append(int(a))
                        torsion_group_tid.append(int(k))
                    except Exception:
                        continue
        elif isinstance(groups, dict):
            for k in range(T):
                item = groups.get(str(k), groups.get(k, None))
                if not isinstance(item, dict):
                    continue
                grp = item.get("group", [])
                for a in grp:
                    try:
                        torsion_group_index.append(int(a))
                        torsion_group_tid.append(int(k))
                    except Exception:
                        continue

    g["rotatable_bonds"] = rot_t
    g["torsion_group_index"] = torch.tensor(torsion_group_index, dtype=torch.long)
    g["torsion_group_tid"] = torch.tensor(torsion_group_tid, dtype=torch.long)
    g["T"] = T

    # optional fields canonical dtypes
    if "lig_atom_feat" in g:
        g["lig_atom_feat"] = g["lig_atom_feat"].to(torch.float32)
    if "prot_res_feat" in g:
        g["prot_res_feat"] = g["prot_res_feat"].to(torch.float32)
    if "anchor_feat" in g:
        g["anchor_feat"] = g["anchor_feat"].to(torch.float32)

    for k in ["lig_atom_pos_seed", "lig_atom_pos_proj", "lig_atom_pos_crystal", "prot_res_pos", "anchor_pos", "sidecar_lig_atom_pos_seed", "sidecar_canonical_theta_rad"]:
        if k in g and torch.is_tensor(g[k]):
            g[k] = g[k].to(torch.float32)

    # Optional sidecar canonicalization for downstream collate/training.
    for k in [
        "sidecar_theta_crystal_rad",
        "sidecar_theta_rdkit_pool_rad",
        "sidecar_conf_weight",
        "sidecar_conf_energy",
    ]:
        if k in g and torch.is_tensor(g[k]):
            g[k] = g[k].to(torch.float32)

    for k in [
        "sidecar_theta_crystal_valid",
        "sidecar_theta_valid_mask",
        "sidecar_canonical_theta_valid",
    ]:
        if k in g and torch.is_tensor(g[k]):
            g[k] = g[k].to(torch.uint8)

    for k in [
        "sidecar_rotatable_bonds",
        "sidecar_torsion_dihedral_quads",
    ]:
        if k in g and torch.is_tensor(g[k]):
            g[k] = g[k].to(torch.long)

    return g


@dataclass
class CacheGraph:
    complex_id: str
    graph: Dict[str, Any]
    meta: Dict[str, Any]
    qc: Dict[str, Any]


class CacheGraphDataset(torch.utils.data.Dataset):
    """Loads cached graphs produced by scripts/build_cache.py.

    Each item returns:
      - complex_id
      - graph: dict with tensors
      - meta/qc: json dicts

    Sidecar:
      If sidecar_name or sidecar_names are provided, each existing sidecar file
      in the complex folder will be loaded (torch.load) and merged into graph
      with prefix 'sidecar_'.

      - sidecar_name: legacy single or comma-separated sidecar filename(s)
      - sidecar_names: preferred explicit required sidecar filename list, e.g. ['protein_esm_sidecar.pt', 'energy_sidecar.pt']
      - optional_sidecar_names: sidecars to load when present without triggering strict failures.

    Notes:
      - Missing sidecar files are ignored silently by default.
      - If strict_sidecars=True, missing/unreadable/malformed requested sidecars raise immediately.
      - If multiple sidecars contain the same key, the first occurrence wins.
    """

    def __init__(
        self,
        cache_root: str | Path,
        ids: Optional[List[str]] = None,
        require_ok: bool = True,
        sidecar_name: Optional[str] = None,
        sidecar_names: Optional[Sequence[str]] = None,
        optional_sidecar_names: Optional[Sequence[str]] = None,
        strict_sidecars: bool = False,
        enable_affinity_labels: bool = False,
        affinity_index_path: str | Path | None = None,
        v2_profile: str | None = None,
    ) -> None:
        self.cache_root = Path(cache_root)
        self._v2_loader = None
        self._v2_indices: list[int] = []
        v2_root_manifest = self.cache_root / "root_manifest.json"
        if v2_root_manifest.is_file():
            root_meta = _read_json(v2_root_manifest)
            if str(root_meta.get("contract_version", "")) == "coflowdock-pt-v2-manifest-5":
                if sidecar_name or sidecar_names or optional_sidecar_names:
                    raise ValueError(
                        "PT V2 artifacts are manifest-owned; legacy sidecar_name(s) "
                        "must not be supplied"
                    )
                if enable_affinity_labels:
                    raise ValueError(
                        "PT V2 affinity labels require a registered TARGET artifact; "
                        "legacy external affinity injection is forbidden"
                    )
                from multiflowdock.data_v2.contracts import BuildProfile
                from multiflowdock.data_v2.loader import StrictPTV2Loader

                if v2_profile is None or not str(v2_profile).strip():
                    raise ValueError(
                        "PT V2 loading requires an explicit v2_profile. Use "
                        "input_only for blind/inference reads or the manifest's "
                        "training profile for supervised training."
                    )
                profile = BuildProfile(str(v2_profile))
                loader = StrictPTV2Loader(self.cache_root, profile=profile)
                all_ids = [
                    str(loader._manifest(index)[1]["raw_sample_id"])
                    for index in range(len(loader))
                ]
                if len(set(all_ids)) != len(all_ids):
                    raise ValueError("PT V2 root contains duplicate raw_sample_id values")
                wanted = set(str(x) for x in ids) if ids is not None else None
                if wanted is not None:
                    missing_ids = sorted(wanted - set(all_ids))
                    if missing_ids:
                        raise ValueError(
                            "PT V2 requested IDs are absent from the immutable root: "
                            f"count={len(missing_ids)} examples={missing_ids[:20]}"
                        )
                self._v2_indices = [
                    index for index, cid in enumerate(all_ids)
                    if wanted is None or cid in wanted
                ]
                self.ids = [all_ids[index] for index in self._v2_indices]
                self._v2_loader = loader
                self.require_ok = require_ok
                self.sidecar_name = None
                self.sidecar_names = None
                self.optional_sidecar_names = None
                self.strict_sidecars = True
                self.enable_affinity_labels = False
                self.affinity_index_path = ""
                self.v2_profile = profile.value
                if not self.ids:
                    raise RuntimeError(f"No PT V2 samples found under: {self.cache_root}")
                return
        self.ids = ids if ids is not None else list_complex_ids(self.cache_root)
        self.require_ok = require_ok
        self.sidecar_name = sidecar_name
        self.sidecar_names = list(sidecar_names) if sidecar_names is not None else None
        self.optional_sidecar_names = list(optional_sidecar_names) if optional_sidecar_names is not None else None
        self.strict_sidecars = bool(strict_sidecars)
        self.enable_affinity_labels = bool(enable_affinity_labels)
        self.affinity_index_path = str(affinity_index_path or "")
        self.affinity_labels = (
            _parse_pdbbind_affinity_index(affinity_index_path)
            if self.enable_affinity_labels and str(affinity_index_path or "").strip()
            else {}
        )

        if self.require_ok:
            kept: List[str] = []
            for cid in self.ids:
                qc = _read_json(self.cache_root / cid / "qc.json")
                if qc.get("ok", False):
                    kept.append(cid)
            self.ids = kept

        if len(self.ids) == 0:
            raise RuntimeError(f"No cached graphs found under: {self.cache_root}")

    def __len__(self) -> int:
        return len(self.ids)

    def subset_first(self, n: int) -> "CacheGraphDataset":
        """Return a new dataset containing the first `n` complexes (useful for debugging/overfit)."""
        n = max(0, int(n))
        ids = self.ids[:n]
        if self._v2_loader is not None:
            return CacheGraphDataset(
                cache_root=self.cache_root,
                ids=ids,
                require_ok=self.require_ok,
                v2_profile=self.v2_profile,
            )
        return CacheGraphDataset(
            cache_root=self.cache_root,
            ids=ids,
            require_ok=self.require_ok,
            sidecar_name=self.sidecar_name,
            sidecar_names=self.sidecar_names,
            optional_sidecar_names=self.optional_sidecar_names,
            strict_sidecars=self.strict_sidecars,
            enable_affinity_labels=self.enable_affinity_labels,
            affinity_index_path=self.affinity_index_path,
        )

    @staticmethod
    def _dedup_names(names: Sequence[str]) -> List[str]:
        out: List[str] = []
        seen = set()
        for s in names:
            if s not in seen:
                out.append(s)
                seen.add(s)
        return out

    def _iter_required_sidecar_names(self) -> List[str]:
        names: List[str] = []

        if self.sidecar_names is not None:
            for x in self.sidecar_names:
                if x is None:
                    continue
                s = str(x).strip()
                if s:
                    names.append(s)

        # Legacy / convenience: sidecar_name can be
        #  - a single filename
        #  - a list/tuple of filenames
        #  - a comma/semicolon-separated string: "a.pt,b.pt"
        sn = self.sidecar_name
        if sn is not None:
            if isinstance(sn, (list, tuple)):
                for x in sn:
                    if x is None:
                        continue
                    s = str(x).strip()
                    if s:
                        names.append(s)
            else:
                s = str(sn).strip()
                if s:
                    parts = [p.strip() for p in re.split(r"[,;]", s) if p.strip()]
                    names.extend(parts if len(parts) > 0 else [s])

        return self._dedup_names(names)

    def _iter_optional_sidecar_names(self) -> List[str]:
        names: List[str] = []
        required = set(self._iter_required_sidecar_names())
        if self.optional_sidecar_names is not None:
            for x in self.optional_sidecar_names:
                if x is None:
                    continue
                s = str(x).strip()
                if s and s not in required:
                    names.append(s)
        return self._dedup_names(names)

    def _load_sidecar_into_graph(self, *, cid: str, d: Path, sidecar: str, graph: Dict[str, Any], strict: bool) -> None:
        sp = d / sidecar
        if not sp.exists():
            if strict:
                raise FileNotFoundError(f"Required sidecar missing for {cid}: {sp}")
            return
        try:
            s = torch.load(sp, map_location="cpu", weights_only=False)
        except Exception as e:
            if strict:
                raise RuntimeError(f"Failed to load required sidecar for {cid}: {sp}: {type(e).__name__}: {e}") from e
            return
        if not isinstance(s, dict):
            if strict:
                raise TypeError(f"Required sidecar is not a dict for {cid}: {sp} type={type(s).__name__}")
            return
        for kk, vv in s.items():
            out_k = f"sidecar_{kk}"
            if out_k in graph:
                # first wins to keep behavior deterministic
                continue
            graph[out_k] = _to_tensor(vv)

    def __getitem__(self, idx: int) -> CacheGraph:
        if self._v2_loader is not None:
            sample = self._v2_loader.load_index(self._v2_indices[int(idx)])
            return CacheGraph(
                complex_id=sample.complex_id,
                graph=sample.graph,
                meta=sample.meta,
                qc=sample.qc,
            )
        cid = self.ids[idx]
        d = self.cache_root / cid
        meta = _read_json(d / "meta.json")
        qc = _read_json(d / "qc.json")

        g_raw = torch.load(d / "graph.pt", map_location="cpu", weights_only=False)

        g: Dict[str, Any] = {}
        for k, v in g_raw.items():
            if isinstance(v, (str, bytes, dict, list)) and not torch.is_tensor(v):
                # keep as-is for lists/dicts; torsion canonicalizer handles them
                g[k] = v
            else:
                g[k] = _to_tensor(v)

        # Load required sidecars first, then truly optional sidecars.
        for sidecar in self._iter_required_sidecar_names():
            self._load_sidecar_into_graph(cid=cid, d=d, sidecar=sidecar, graph=g, strict=self.strict_sidecars)
        for sidecar in self._iter_optional_sidecar_names():
            self._load_sidecar_into_graph(cid=cid, d=d, sidecar=sidecar, graph=g, strict=False)

        g = _canonicalize_torsion(g)
        pdb_id = _infer_pdb_id_from_complex_id(cid)
        aff = self.affinity_labels.get(pdb_id) if self.enable_affinity_labels and pdb_id else None
        if aff is not None:
            g["affinity_label"] = torch.tensor(float(aff["p_affinity"]), dtype=torch.float32)
            g["affinity_mask"] = torch.tensor(1, dtype=torch.uint8)
            g["affinity_type_id"] = torch.tensor(int(aff["affinity_type_id"]), dtype=torch.long)
            g["affinity_type_class_id"] = torch.tensor(int(aff["affinity_type_class_id"]), dtype=torch.long)
            meta.setdefault("affinity_pdb_id", str(aff.get("pdb_id", pdb_id)))
            meta.setdefault("affinity_raw_type", str(aff.get("affinity_type", "")))
            meta.setdefault("affinity_raw_value", str(aff.get("raw_affinity", "")))
        else:
            g["affinity_label"] = torch.tensor(0.0, dtype=torch.float32)
            g["affinity_mask"] = torch.tensor(0, dtype=torch.uint8)
            g["affinity_type_id"] = torch.tensor(0, dtype=torch.long)
            g["affinity_type_class_id"] = torch.tensor(0, dtype=torch.long)
            meta.setdefault("affinity_pdb_id", pdb_id)
            meta.setdefault("affinity_raw_type", "")
            meta.setdefault("affinity_raw_value", "")
        return CacheGraph(complex_id=cid, graph=g, meta=meta, qc=qc)


class MultiCacheGraphDataset(torch.utils.data.Dataset):
    """Concatenate multiple cache roots while preserving CacheGraphDataset behavior.

    This is a light-weight wrapper around several ``CacheGraphDataset`` instances.
    It does not merge cache folders on disk and therefore fits the user's
    experiment organization where train data lives in multiple cache roots.
    """

    def __init__(
        self,
        cache_roots: Sequence[str | Path],
        require_ok: bool = True,
        sidecar_name: Optional[str] = None,
        sidecar_names: Optional[Sequence[str]] = None,
        optional_sidecar_names: Optional[Sequence[str]] = None,
        ids_by_root: Optional[Dict[str, Sequence[str]]] = None,
        strict_sidecars: bool = False,
        enable_affinity_labels: bool = False,
        affinity_index_path: str | Path | None = None,
        v2_profile: str | None = None,
    ) -> None:
        roots: List[Path] = []
        seen = set()
        for r in cache_roots:
            s = str(r).strip()
            if not s:
                continue
            rr = Path(s)
            if rr in seen:
                continue
            seen.add(rr)
            roots.append(rr)
        if len(roots) == 0:
            raise RuntimeError('MultiCacheGraphDataset requires at least one cache root.')
        self.cache_roots = roots
        _ids_by_root: Dict[str, List[str]] = {}
        if ids_by_root:
            for k, v in ids_by_root.items():
                try:
                    kk = str(Path(k))
                except Exception:
                    kk = str(k)
                _ids_by_root[kk] = [str(x) for x in (v or []) if str(x).strip()]
        self.datasets: List[CacheGraphDataset] = [
            CacheGraphDataset(
                cache_root=r,
                require_ok=require_ok,
                sidecar_name=sidecar_name,
                sidecar_names=sidecar_names,
                optional_sidecar_names=optional_sidecar_names,
                ids=_ids_by_root.get(str(r), None),
                strict_sidecars=bool(strict_sidecars),
                enable_affinity_labels=bool(enable_affinity_labels),
                affinity_index_path=affinity_index_path,
                v2_profile=v2_profile,
            )
            for r in roots
        ]
        self.index_map: List[tuple[int, int]] = []
        self.root_names: List[str] = [r.name for r in roots]
        for ds_idx, ds in enumerate(self.datasets):
            for local_idx in range(len(ds)):
                self.index_map.append((ds_idx, local_idx))
        if len(self.index_map) == 0:
            joined = ', '.join(str(r) for r in roots)
            raise RuntimeError(f'No cached graphs found under any cache roots: {joined}')

    def __len__(self) -> int:
        return len(self.index_map)

    def subset_first(self, n: int) -> "MultiCacheGraphDataset":
        n = max(0, int(n))
        obj = object.__new__(MultiCacheGraphDataset)
        obj.cache_roots = self.cache_roots
        obj.datasets = self.datasets
        obj.root_names = self.root_names
        obj.index_map = self.index_map[:n]
        return obj

    def __getitem__(self, idx: int) -> CacheGraph:
        ds_idx, local_idx = self.index_map[idx]
        item = self.datasets[ds_idx][local_idx]
        meta = dict(item.meta)
        qc = dict(item.qc)
        meta.setdefault('source_root_idx', int(ds_idx))
        meta.setdefault('source_root_name', self.root_names[ds_idx])
        meta.setdefault('source_cache_root', str(self.cache_roots[ds_idx]))
        return CacheGraph(complex_id=item.complex_id, graph=item.graph, meta=meta, qc=qc)
