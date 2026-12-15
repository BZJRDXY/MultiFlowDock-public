from __future__ import annotations

from pathlib import Path


SERVER_DATASET_PARENT = Path(
    "/srv/multiflowdock/datasets/aigen_doocking"
)
SERVER_PT_CACHE_PARENT = Path(
    "/srv/multiflowdock/datasets/cache"
)
SERVER_AUDIT_ROOT = Path(
    "/srv/multiflowdock/outputs"
)


def required_data_v2_publication_parent(
    command: str,
    publication_scope: str,
    output_root: Path | None = None,
) -> Path:
    if publication_scope == "audit":
        return SERVER_AUDIT_ROOT
    if publication_scope == "production" and command == "build-pt":
        return SERVER_PT_CACHE_PARENT
    if (
        publication_scope == "production"
        and command == "verify"
        and output_root is not None
    ):
        try:
            relative = output_root.resolve().relative_to(
                SERVER_PT_CACHE_PARENT.resolve()
            )
        except ValueError:
            pass
        else:
            if len(relative.parts) == 1:
                return SERVER_PT_CACHE_PARENT
    return SERVER_DATASET_PARENT
