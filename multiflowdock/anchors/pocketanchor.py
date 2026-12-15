"""PocketAnchor-style anchor sampling (no external pocket tools).

This module implements the *anchor sampling* described in the PocketAnchor paper
(Cell Systems 2023):

1) Sample evenly distributed 3D **grid points** with interval ``d_g`` around a
   protein.
2) Keep only grid points whose distance to the nearest protein atom lies within
   a band (default 2–4 Å). These points form a thin shell near the protein
   surface.
3) Cluster remaining grid points and use cluster centers as **anchors**.

The paper uses agglomerative clustering with *complete linkage* and distance
threshold ``d_a``. A full hierarchical clustering is O(N^2) and becomes
infeasible for proteins where N (kept grid points) can be 1e5+. To keep this
cache builder fast and memory-stable, we use a scalable approximation:

*Greedy ball clustering* with radius ``d_a/2`` (guarantees each cluster diameter
<= d_a for the ball model). In practice it yields similar anchor density and is
deterministic given a fixed seed.

Anchors are part of the **main cache** (graph.pt) and are intended to support
pocket localization and coarse guidance. We keep their features minimal and
pose-independent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception as e:  # pragma: no cover
    cKDTree = None

from ..utils.fps import farthest_point_sample


_BONDI_VDW = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
}


def _guess_element(atom_name: str, element_field: str) -> str:
    e = (element_field or "").strip().upper()
    if e:
        return e
    a = atom_name.strip().upper()
    if len(a) >= 2 and a[:2] in _BONDI_VDW:
        return a[:2]
    if len(a) >= 1:
        return a[0]
    return "C"


def _safe_float_field(line: str, start: int, end: int, default: float = 0.0) -> float:
    try:
        return float(line[start:end].strip() or default)
    except Exception:
        return float(default)


def _safe_int_field(line: str, start: int, end: int, default: int = 10**9) -> int:
    try:
        return int(line[start:end].strip() or default)
    except Exception:
        return int(default)


def _altloc_priority(altloc: str) -> int:
    alt = (altloc or "").strip()
    if alt in {"", "A"}:
        return 2
    return 1


def _read_clean_protein_atom_lines(pdb_path: Path) -> List[str]:
    """Resolve altlocs for ATOM records, keeping only the best line per atom key."""
    selected: Dict[Tuple[str, str, str, str], Tuple[Tuple[int, float, int], int, str]] = {}
    in_model = False
    saw_model = False

    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_no, raw_line in enumerate(f):
            line = raw_line if raw_line.endswith("\n") else (raw_line + "\n")
            rec = line[:6].strip().upper()
            if rec == "MODEL":
                if saw_model:
                    break
                saw_model = True
                in_model = True
                continue
            if rec == "ENDMDL":
                if in_model:
                    break
                continue
            if rec != "ATOM":
                continue

            altloc = line[16] if len(line) > 16 else " "
            atom_name = line[12:16]
            chain = line[21] if len(line) > 21 else " "
            resseq = line[22:26] if len(line) > 25 else "    "
            icode = line[26] if len(line) > 26 else " "
            occ = _safe_float_field(line, 54, 60, default=0.0)
            serial = _safe_int_field(line, 6, 11)
            key = (chain, resseq, icode, atom_name)
            rank = (_altloc_priority(altloc), occ, -serial)
            prev = selected.get(key)
            if prev is None or rank > prev[0]:
                selected[key] = (rank, line_no, line)

    if not selected:
        raise ValueError(f"No ATOM records found in: {pdb_path}")
    return [x[2] for x in sorted(selected.values(), key=lambda v: v[1])]


def read_protein_atom_coords(pdb_path: Path) -> np.ndarray:
    """Read ATOM coordinates from a protein PDB with local altloc resolution."""
    coords = []
    for line in _read_clean_protein_atom_lines(pdb_path):
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except Exception:
            continue
        coords.append((x, y, z))
    return np.asarray(coords, dtype=np.float32)


@dataclass
class AnchorConfig:
    # Grid sampling (PocketAnchor: d_g)
    grid_spacing: float = 2.0
    # Anchor spacing / clustering threshold (PocketAnchor: d_a)
    anchor_threshold: float = 6.0

    # Keep grid points whose nearest-atom distance lies in [dist_min, dist_max]
    dist_min: float = 2.0
    dist_max: float = 4.0

    # Expand bounding box by this margin before sampling grid points
    bbox_margin: float = 6.0

    # Cap anchors to keep cache size stable; downsample via FPS if needed
    max_anchors: int = 256
    min_anchors: int = 128

    # Downsample strategy: build a candidate pool biased toward pocket-like dense regions
    # (larger greedy-cluster size), then apply FPS within the pool to keep spatial coverage.
    # Larger pool => stronger recall for pockets/concavities while keeping anchors bounded.
    pool_factor: int = 8

    # Anchor feature params
    local_atom_radius: float = 6.0

    # Determinism
    seed: int = 0


def _make_grid(mn: np.ndarray, mx: np.ndarray, spacing: float) -> np.ndarray:
    """Create a dense 3D grid in [mn, mx] with given spacing."""
    spacing = float(max(0.5, spacing))
    xs = np.arange(mn[0], mx[0] + 1e-6, spacing, dtype=np.float32)
    ys = np.arange(mn[1], mx[1] + 1e-6, spacing, dtype=np.float32)
    zs = np.arange(mn[2], mx[2] + 1e-6, spacing, dtype=np.float32)
    # meshgrid -> (X,Y,Z,3) -> (N,3)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    return grid.astype(np.float32)


def _ensure_tree(coords: np.ndarray):
    if cKDTree is None:
        raise ImportError(
            "scipy is required for anchor sampling (cKDTree). Install scipy or use an environment that provides it."
        )
    return cKDTree(coords)


def _filter_near_surface(grid: np.ndarray, atom_pos: np.ndarray, cfg: AnchorConfig) -> Tuple[np.ndarray, np.ndarray]:
    tree = _ensure_tree(atom_pos)
    d1, _ = tree.query(grid, k=1, workers=-1)
    d1 = d1.astype(np.float32)
    keep = (d1 >= cfg.dist_min) & (d1 <= cfg.dist_max)
    return grid[keep], d1[keep]


def _greedy_ball_clustering(points: np.ndarray, radius: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate complete-linkage clustering with a greedy ball cover.

    We iteratively pick an unassigned point, collect all points within ``radius``
    of it (a ball), take the mean as one cluster center, and remove them.

    Returns:
        centers: (K,3)
        sizes: (K,)
    """
    if points.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx = np.arange(points.shape[0], dtype=np.int64)
    rng.shuffle(idx)
    pts = points[idx]

    tree = _ensure_tree(pts)
    alive = np.ones((pts.shape[0],), dtype=bool)
    centers = []
    sizes = []

    for i in range(pts.shape[0]):
        if not alive[i]:
            continue
        # query neighbors within radius
        neigh = tree.query_ball_point(pts[i], r=radius)
        neigh = np.asarray(neigh, dtype=np.int64)
        neigh = neigh[alive[neigh]]
        if neigh.size == 0:
            alive[i] = False
            continue
        c = pts[neigh].mean(axis=0)
        centers.append(c)
        sizes.append(int(neigh.size))
        alive[neigh] = False

    return np.asarray(centers, dtype=np.float32), np.asarray(sizes, dtype=np.int64)


def build_anchors_from_pdb(
    protein_pdb: Path,
    cfg: Optional[AnchorConfig] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Generate PocketAnchor-style anchors from a cleaned protein PDB."""
    cfg = cfg or AnchorConfig()
    atom_pos = read_protein_atom_coords(protein_pdb)

    mn = atom_pos.min(axis=0) - cfg.bbox_margin
    mx = atom_pos.max(axis=0) + cfg.bbox_margin

    grid = _make_grid(mn, mx, cfg.grid_spacing)
    shell_pts, shell_d1 = _filter_near_surface(grid, atom_pos, cfg)

    # Greedy clustering: ball radius = d_a/2
    radius = float(max(0.5, cfg.anchor_threshold / 2.0))
    centers, sizes = _greedy_ball_clustering(shell_pts, radius=radius, seed=cfg.seed)

    # Keep cache size stable: bias toward pocket-like dense regions before FPS.
    # sizes ~= local shell point density; pockets/concavities tend to have larger sizes.
    if centers.shape[0] > cfg.max_anchors:
        scores = sizes.astype(np.float32)
        pool = int(max(cfg.max_anchors, cfg.max_anchors * max(1, int(cfg.pool_factor))))
        pool = min(pool, centers.shape[0])

        # top by density score
        top = np.argsort(-scores)[:pool]
        pool_centers = centers[top]

        # FPS within the pool to keep spatial coverage
        if pool_centers.shape[0] > cfg.max_anchors:
            sel_local = farthest_point_sample(pool_centers, cfg.max_anchors, seed=cfg.seed)
            sel = top[sel_local]
        else:
            sel = top

        centers = centers[sel]
        sizes = sizes[sel]

    # Ensure a minimal number of anchors for tiny proteins / edge cases
    if centers.shape[0] < cfg.min_anchors and shell_pts.shape[0] > 0:
        n = min(cfg.min_anchors, shell_pts.shape[0])
        sel = farthest_point_sample(shell_pts, n, seed=cfg.seed)
        centers = shell_pts[sel]
        sizes = np.ones((centers.shape[0],), dtype=np.int64)

    # Anchor features (pose-independent, lightweight)
    tree = _ensure_tree(atom_pos)
    nn_dist, _ = tree.query(centers, k=1, workers=-1)
    nn_dist = nn_dist.astype(np.float32)
    # local atom density: count atoms within radius
    rad = float(max(1.0, cfg.local_atom_radius))
    counts = np.asarray([len(tree.query_ball_point(p, r=rad)) for p in centers], dtype=np.float32)
    # normalize sizes for stability
    size_f = (sizes.astype(np.float32) / (sizes.astype(np.float32).max() + 1e-6)).astype(np.float32)

    # [nearest_atom_dist, local_atom_count_norm, cluster_size_norm, bias]
    counts_norm = (counts / (counts.max() + 1e-6)).astype(np.float32)
    bias = np.ones_like(nn_dist, dtype=np.float32)
    anchor_feat = np.stack([nn_dist, counts_norm, size_f, bias], axis=1).astype(np.float32)

    stats = {
        "grid_spacing": float(cfg.grid_spacing),
        "anchor_threshold": float(cfg.anchor_threshold),
        "dist_min": float(cfg.dist_min),
        "dist_max": float(cfg.dist_max),
        "n_atoms": int(atom_pos.shape[0]),
        "n_grid": int(grid.shape[0]),
        "n_shell": int(shell_pts.shape[0]),
        "n_anchor": int(centers.shape[0]),
    }
    return centers.astype(np.float32), anchor_feat.astype(np.float32), stats
