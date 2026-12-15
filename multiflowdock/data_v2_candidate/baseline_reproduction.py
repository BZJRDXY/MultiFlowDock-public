from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .identity import canonical_json_bytes, sha256_file


@dataclass(frozen=True)
class Check:
    check_id: str
    description: str
    path: str
    required_substrings: tuple[str, ...]


CHECKS = (
    Check(
        "DATA_BASE_001",
        "OpenBabel XYZ path re-perceives ligand bonds",
        "tools/prepare_apo2mol_clean_obabel.py",
        ("-ixyz", "-osdf", "reperceive_bonds"),
    ),
    Check(
        "DATA_BASE_002",
        "APObind prepare selects apo_added",
        "tools/prepare_apobind_v3_clean_obabel.py",
        ("_apo_added.pdb",),
    ),
    Check(
        "DATA_BASE_003",
        "generic locator can prefer _protein.pdb",
        "multiflowdock/io.py",
        ('f"{complex_id}_protein.pdb"',),
    ),
    Check(
        "DATA_BASE_004",
        "ligand reader requires a conformer",
        "multiflowdock/io.py",
        ("GetNumConformers() <= 0", "Ligand SDF has no conformer"),
    ),
    Check(
        "DATA_BASE_005",
        "ligand graph stores crystal coordinates",
        "multiflowdock/graphs/ligand_graph.py",
        ("lig_atom_pos_crystal", "get_conformer_coords"),
    ),
    Check(
        "DATA_BASE_006",
        "legacy seed selection can rank against crystal target",
        "multiflowdock/supervision/project_gt.py",
        ("projected_rmsd", "rigid_only_rmsd", "input_conformer_after_etkdg_failure"),
    ),
    Check(
        "DATA_BASE_007",
        "optional sidecars may be silently absent",
        "multiflowdock/data/cache_dataset.py",
        ("strict=False", "optional_sidecar_names"),
    ),
    Check(
        "DATA_BASE_008",
        "sidecar merge is first-wins",
        "multiflowdock/data/cache_dataset.py",
        ("first wins", "if out_k in graph"),
    ),
    Check(
        "DATA_BASE_009",
        "legacy collate reads projection and crystal targets",
        "multiflowdock/data/collate.py",
        ("lig_atom_pos_proj", "lig_atom_pos_crystal"),
    ),
    Check(
        "DATA_BASE_010",
        "legacy base graph/meta/qc publication is not a staged sample transaction",
        "multiflowdock/builder.py",
        ("save_graph(graph, graph_file)", "meta.json", "qc.json"),
    ),
    Check(
        "DATA_BASE_011",
        "generic sidecar verification is presence-only",
        "scripts/build_coflowdock_all_pt.py",
        ("def _verify_sidecars", ".exists()"),
    ),
)


def reproduce(repo_root: str | Path) -> list[dict[str, object]]:
    root = Path(repo_root)
    rows = []
    for check in CHECKS:
        path = root / check.path
        if not path.is_file():
            status = "BASELINE_CHANGED"
            missing = list(check.required_substrings)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            missing = [s for s in check.required_substrings if s not in text]
            status = "REPRODUCED_ON_BASELINE" if not missing else "NOT_REPRODUCED_ON_BASELINE"
        rows.append(
            {
                "check_id": check.check_id,
                "description": check.description,
                "status": status,
                "path": check.path,
                "file_sha256": sha256_file(path) if path.is_file() else "",
                "missing_patterns": missing,
            }
        )
    # Missing capability checks are tree-level and must stay explicit.
    tree_names = {p.name for p in root.rglob("*") if p.is_file()}
    rows.append(
        {
            "check_id": "DATA_BASE_012",
            "description": "complete V2 registry/input-only production path is absent",
            "status": (
                "REPRODUCED_ON_BASELINE"
                if not {"build_aidocking_v2.py", "build_coflowdock_pt_v2.py", "collate_v2.py"}.intersection(tree_names)
                else "BASELINE_CHANGED"
            ),
            "path": "repository tree",
            "file_sha256": "",
            "missing_patterns": [],
        }
    )
    return rows


def write_report(repo_root: str | Path, output_json: str | Path) -> list[dict[str, object]]:
    rows = reproduce(repo_root)
    Path(output_json).write_bytes(canonical_json_bytes({"checks": rows}) + b"\n")
    return rows

