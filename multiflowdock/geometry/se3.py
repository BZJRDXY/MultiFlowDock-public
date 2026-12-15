from __future__ import annotations
import numpy as np

def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """
    Uniform random rotation via quaternion.
    """
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    q1 = np.sqrt(1-u1) * np.sin(2*np.pi*u2)
    q2 = np.sqrt(1-u1) * np.cos(2*np.pi*u2)
    q3 = np.sqrt(u1) * np.sin(2*np.pi*u3)
    q4 = np.sqrt(u1) * np.cos(2*np.pi*u3)
    R = np.array([
        [1-2*(q3*q3+q4*q4), 2*(q2*q3-q1*q4), 2*(q2*q4+q1*q3)],
        [2*(q2*q3+q1*q4), 1-2*(q2*q2+q4*q4), 2*(q3*q4-q1*q2)],
        [2*(q2*q4-q1*q3), 2*(q3*q4+q1*q2), 1-2*(q2*q2+q3*q3)]
    ], dtype=np.float64)
    return R

def apply_se3(coords: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return (coords @ R + t).astype(np.float64)

def center(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=np.float64)
    c = coords.mean(axis=0)
    return coords - c, c
