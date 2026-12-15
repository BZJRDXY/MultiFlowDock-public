from __future__ import annotations
import numpy as np

def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Find rotation R and translation t that minimize ||(P R + t) - Q|| (least squares),
    where P,Q are [N,3].
    Returns (R, t) such that aligned = P @ R + t.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    Pc = P.mean(axis=0)
    Qc = Q.mean(axis=0)
    X = P - Pc
    Y = Q - Qc
    C = X.T @ Y
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    R = V @ D @ Wt
    t = Qc - Pc @ R
    return R.astype(np.float64), t.astype(np.float64)

def rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    diff = P - Q
    return float(np.sqrt((diff * diff).sum(axis=1).mean()))

def align_and_rmsd(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    R, t = kabsch(P, Q)
    P_aligned = P @ R + t
    return R, t, rmsd(P_aligned, Q)
