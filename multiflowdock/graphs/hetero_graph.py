from __future__ import annotations

import numpy as np


def cartesian_edge_index(n_left: int, n_right: int) -> np.ndarray:
    """Return explicit full bipartite edges as an index tensor [2, n_left*n_right]."""
    left = np.repeat(np.arange(n_left, dtype=np.int64), n_right)
    right = np.tile(np.arange(n_right, dtype=np.int64), n_left)
    return np.stack([left, right], axis=0)


def build_inter_topology(
    n_atom: int,
    n_res: int,
    n_anchor: int,
    mode: str = "implicit",
) -> dict:
    """Build pose-independent inter-graph topology.

    Your design choice is "full connection + runtime mask". Storing the *explicit* cartesian product
    edges can be very large (O(N_atom*N_res)). For cache maintainability, we support two modes:

    - mode="implicit" (default): store only counts + mode flag; runtime code reconstructs cartesian
      indices if/when needed.
    - mode="explicit": store `edge_atom_anchor_index` and `edge_atom_res_index` explicitly.
    """
    mode = (mode or "").lower().strip()
    if mode not in {"implicit", "explicit"}:
        raise ValueError(f"Unknown inter topology mode: {mode}")

    out = {
        "inter_mode": mode,
        "n_atom": int(n_atom),
        "n_res": int(n_res),
        "n_anchor": int(n_anchor),
    }
    if mode == "explicit":
        out["edge_atom_anchor_index"] = cartesian_edge_index(n_atom, n_anchor)
        out["edge_atom_res_index"] = cartesian_edge_index(n_atom, n_res)
    return out


def build_anchor_res_mapping(
    anchor_pos: np.ndarray,
    res_pos: np.ndarray,
    radius: float = 8.0,
    temp: float = 2.0,
) -> dict:
    """Build sparse anchor-residue mapping edges.

    Returns:
      - edge_anchor_res_index: int64 [2,E] with (anchor_id, residue_id)
      - edge_anchor_res_weight: float32 [E] soft weights normalized per anchor
    """
    A = int(anchor_pos.shape[0])
    R = int(res_pos.shape[0])
    if A == 0 or R == 0:
        return {
            "edge_anchor_res_index": np.zeros((2, 0), dtype=np.int64),
            "edge_anchor_res_weight": np.zeros((0,), dtype=np.float32),
        }

    radius = float(radius)
    temp = float(temp)
    temp = max(temp, 1e-6)

    edges = []
    weights = []
    for a in range(A):
        d = np.linalg.norm(res_pos - anchor_pos[a], axis=1)
        idx = np.where(d <= radius)[0]
        if idx.size == 0:
            continue
        w = np.exp(-d[idx] / temp)
        w = w / (w.sum() + 1e-12)
        for j, ww in zip(idx.tolist(), w.tolist()):
            edges.append((a, int(j)))
            weights.append(float(ww))

    edge_index = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
    edge_weight = np.asarray(weights, dtype=np.float32) if weights else np.zeros((0,), dtype=np.float32)
    return {
        "edge_anchor_res_index": edge_index,
        "edge_anchor_res_weight": edge_weight,
    }
