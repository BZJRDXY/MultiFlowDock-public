from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ProteinStructureConfig:
    """Placeholder interface for sequence->structure predictors.

    The project does NOT bundle any predictor binaries/models. You can wire in
    AlphaFold2/ESMFold/ColabFold/OpenFold/etc later by implementing `predict`.
    """

    method: str = "none"  # none | ... (your future methods)
    cache_dir: Optional[str] = None


class ProteinStructureProvider:
    def __init__(self, cfg: ProteinStructureConfig):
        self.cfg = cfg

    def predict(self, sequence: str, out_pdb: Path) -> Path:
        """Predict a 3D structure from sequence, writing a PDB to `out_pdb`.

        This is intentionally left as a stub. Implement according to your
        environment and preferred open-source predictor.
        """
        raise NotImplementedError(
            "ProteinStructureProvider.predict is a stub. "
            "Wire in AlphaFold/ESMFold/ColabFold/etc and implement this method."
        )
