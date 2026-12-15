from __future__ import annotations

"""Versioned disk cache helpers for frozen Static Trunk outputs.

The training path deliberately recomputes a trainable Trunk.  This cache is
only for frozen/evaluation use and records the provenance needed to reject a
stale apo, seed, model, or candidate/recycling configuration.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import torch


@dataclass(frozen=True)
class StaticTrunkCacheKey:
    protein_key: str
    ligand_key: str
    trunk_checkpoint_hash: str
    candidate_strategy: str
    recycle_steps: int
    schema: str = "static_prior_v1"

    def digest(self) -> str:
        data = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(data).hexdigest()


class StaticTrunkDiskCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path_for(self, key: StaticTrunkCacheKey) -> Path:
        return self.root / key.digest()[:2] / f"{key.digest()}.pt"

    def load(self, key: StaticTrunkCacheKey, *, map_location: str | torch.device = "cpu") -> Optional[dict[str, Any]]:
        path = self.path_for(key)
        if not path.is_file():
            return None
        payload = torch.load(path, map_location=map_location)
        if not isinstance(payload, dict) or payload.get("key") != asdict(key):
            return None
        return payload

    def save(self, key: StaticTrunkCacheKey, payload: dict[str, Any]) -> Path:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        safe_payload = dict(payload)
        safe_payload["key"] = asdict(key)
        torch.save(safe_payload, path)
        return path

