from __future__ import annotations

import importlib

__version__ = "0.1.0"


def __getattr__(name: str):
    """Lazily expose heavy subpackages.

    Data-audit and RAW-normalization tools must be usable without importing
    PyTorch/e3nn.  Existing ``multiflowdock.data/models/train`` attribute access
    remains compatible and imports the requested subpackage on first use.
    """
    if name in {"data", "models", "train"}:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(name)

USFM_DOCK_MODEL_NAME = "USFM-Dock"
USFM_DOCK_VERSION = "v1"
