"""Farthest point sampling (FPS) in Euclidean space.

Deterministic given the same input points and seed.
"""

from __future__ import annotations

import numpy as np


def farthest_point_sample(points: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    """Return indices of sampled points using FPS.

    Args:
        points: (N, 3) float array.
        n_samples: number of points to sample.
        seed: initial index seed (used to pick the first point deterministically).

    Returns:
        idx: (n_samples,) int array of indices into points.
    """
    if n_samples <= 0:
        return np.zeros((0,), dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N,3), got {points.shape}")
    n = points.shape[0]
    if n == 0:
        raise ValueError("cannot sample from empty points")
    n_samples = int(min(n_samples, n))

    # pick a deterministic starting point
    start = int(seed) % n
    idx = np.empty((n_samples,), dtype=np.int64)
    idx[0] = start

    # squared distances to the closest selected point
    d2 = np.sum((points - points[start]) ** 2, axis=1)

    for i in range(1, n_samples):
        far = int(np.argmax(d2))
        idx[i] = far
        d2 = np.minimum(d2, np.sum((points - points[far]) ** 2, axis=1))
    return idx
