from __future__ import annotations
import pickle
from pathlib import Path

def save_graph(obj: dict, path: Path) -> str:
    """
    Save graph dict. Prefer torch.save when torch is available.
    Returns the actual filename used.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch  # type: ignore
        torch.save(obj, path)
        return path.name
    except Exception:
        pkl_path = path.with_suffix(".pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        return pkl_path.name
