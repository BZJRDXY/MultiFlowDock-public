from __future__ import annotations

from pathlib import Path

from .contracts import resolved_within


SERVER_AUDIT_OUTPUT_ROOT = Path(
    "/srv/multiflowdock/outputs"
)


def require_audit_output_path(
    path: str | Path,
    *,
    allowed_root: str | Path = SERVER_AUDIT_OUTPUT_ROOT,
    require_empty: bool = True,
    create: bool = True,
) -> Path:
    """Validate a write target for read-only audit outputs.

    Formal audit tools may only create a *strict child* of the configured
    outputs root.  ``Path.resolve()`` is used before and after creation so an
    existing symlink cannot escape the allowed tree.  Existing non-empty
    directories are rejected by default to prevent accidental overwrite or
    mixture of evidence from separate runs.
    """

    allowed = Path(allowed_root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise ValueError("AUDIT_OUTPUT_PATH_MUST_BE_ABSOLUTE")
    # Check the user-supplied path before resolving it.  ``resolve()`` follows
    # the final symlink, so checking only the resolved path cannot distinguish
    # an in-tree symlink from a real directory.
    if candidate.is_symlink():
        raise ValueError("AUDIT_OUTPUT_PATH_MUST_NOT_BE_SYMLINK")
    resolved = candidate.resolve(strict=False)
    if resolved == allowed or not resolved_within(allowed, resolved):
        raise ValueError(
            "AUDIT_OUTPUT_PATH_OUTSIDE_ALLOWED_ROOT:"
            f"path={resolved}:allowed_root={allowed}"
        )

    if resolved.exists():
        if resolved.is_symlink():
            raise ValueError("AUDIT_OUTPUT_PATH_MUST_NOT_BE_SYMLINK")
        if not resolved.is_dir():
            raise ValueError("AUDIT_OUTPUT_PATH_MUST_BE_DIRECTORY")
        if require_empty and any(resolved.iterdir()):
            raise FileExistsError(f"AUDIT_OUTPUT_PATH_NOT_EMPTY:{resolved}")
    elif create:
        resolved.mkdir(parents=True, exist_ok=False)

    # Re-resolve after creation in case an ancestor is a symlink.
    final = resolved.resolve(strict=True) if resolved.exists() else resolved
    if final == allowed or not resolved_within(allowed, final):
        raise ValueError("AUDIT_OUTPUT_PATH_SYMLINK_ESCAPE")
    return final
