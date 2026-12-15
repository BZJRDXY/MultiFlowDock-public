"""CoFlowDock apo-to-holo utilities.

This package is intentionally additive: it does not rename or remove any legacy
MultiFlowDock modules, so old checkpoints can still be loaded with
``strict=False`` / shape-safe loading.
"""

from .apo2mol import (
    Apo2MolFiles,
    locate_apo2mol_files,
    iter_apo2mol_sample_dirs,
    build_apo_holo_sidecars,
    transform_rdkit_mol,
)

__all__ = [
    "Apo2MolFiles",
    "locate_apo2mol_files",
    "iter_apo2mol_sample_dirs",
    "build_apo_holo_sidecars",
    "transform_rdkit_mol",
]
