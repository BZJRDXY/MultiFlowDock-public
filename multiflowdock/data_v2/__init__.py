"""Strict CoFlowDock Data V2 production contracts.

The package owns the executable RAW -> AIDocking V2 -> PT V2 boundary.  It is
opt-in: legacy cache discovery and training remain unchanged unless a caller
explicitly selects the V2 entry point/loader.
"""

from .contracts import (
    AIDOCKING_V2_CONTRACT,
    PT_V2_CONTRACT,
    BuildProfile,
)

__all__ = ["AIDOCKING_V2_CONTRACT", "PT_V2_CONTRACT", "BuildProfile"]
