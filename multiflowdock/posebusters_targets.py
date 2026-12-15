"""Read confirmed PB308 membership and official files; never modify structures."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from rdkit import Chem

CASE = re.compile(r"([0-9][a-zA-Z0-9]{3})_([a-zA-Z0-9]+)")


def _sdf_heavy_atoms(path: Path) -> tuple[list[str], list[tuple[float, float, float]]]:
    """Read the official singular ligand as the target-instance authority."""
    # RDKit's Windows SDMolSupplier cannot reliably open non-ASCII paths.
    # Read the text first so the resolver works with the project's material
    # directories (which may be localized), while preserving SDF semantics.
    try:
        block = path.read_text(encoding="utf-8", errors="replace")
        records = [part for part in block.split("$$$$") if part.strip()]
        if len(records) != 1:
            raise ValueError(f"SINGULAR_LIGAND_RECORD_COUNT:{path}:{len(records)}")
        mol = Chem.MolFromMolBlock(block, sanitize=True, removeHs=False)
    except Exception as exc:
        raise ValueError(f"SINGULAR_LIGAND_READ_ERROR:{path}:{exc}") from exc
    if mol is None:
        raise ValueError(f"SINGULAR_LIGAND_RECORD_COUNT:{path}:0")
    if mol.GetNumConformers() != 1 or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"SINGULAR_LIGAND_NOT_SINGLE_3D_MOLECULE:{path}")
    conformer = mol.GetConformer()
    elements: list[str] = []
    coordinates: list[tuple[float, float, float]] = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol().upper() in {"H", "D"}:
            continue
        point = conformer.GetAtomPosition(atom.GetIdx())
        xyz = (float(point.x), float(point.y), float(point.z))
        if not all(math.isfinite(value) for value in xyz):
            raise ValueError(f"SINGULAR_LIGAND_NONFINITE_COORDINATE:{path}")
        elements.append(atom.GetSymbol().upper())
        coordinates.append(xyz)
    if not coordinates:
        raise ValueError(f"SINGULAR_LIGAND_NO_HEAVY_ATOMS:{path}")
    return elements, coordinates


def _raw_ligand_instances(raw_path: Path, ccd_id: str) -> list[dict[str, Any]]:
    """Collect heavy-atom instances from all models/chains in a raw PDB/mmCIF."""
    import gemmi

    structure = gemmi.read_structure(str(raw_path))
    instances: list[dict[str, Any]] = []
    for model_index, model in enumerate(structure, start=1):
        for chain in model:
            for residue in chain:
                if residue.name.upper() != ccd_id.upper():
                    continue
                atoms: list[dict[str, Any]] = []
                seen_names: set[str] = set()
                for atom in residue:
                    element = atom.element.name.upper()
                    if element in {"H", "D", ""} or atom.name in seen_names:
                        continue
                    seen_names.add(atom.name)
                    atoms.append({
                        "name": atom.name.strip(), "element": element,
                        "xyz": (float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)),
                        "occupancy": float(atom.occ),
                    })
                if atoms:
                    instances.append({
                        "model": model_index,
                        "chain": chain.name,
                        "residue": str(residue.seqid),
                        "atoms": atoms,
                    })
    return instances


def _match_atom_coordinates(
    official_elements: list[str],
    official_xyz: list[tuple[float, float, float]],
    raw_atoms: list[dict[str, Any]],
) -> tuple[float, float]:
    """Return direct-coordinate RMSD/max error after element-aware assignment."""
    import numpy as np

    if len(raw_atoms) != len(official_xyz):
        return float("inf"), float("inf")
    assignments: list[tuple[int, int]] = []
    for element in sorted(set(official_elements)):
        source = [i for i, value in enumerate(official_elements) if value == element]
        target = [i for i, atom in enumerate(raw_atoms) if atom["element"] == element]
        if len(source) != len(target):
            return float("inf"), float("inf")
        cost = np.asarray([
            [sum((official_xyz[i][axis] - raw_atoms[j]["xyz"][axis]) ** 2 for axis in range(3))
             for j in target]
            for i in source
        ], dtype=np.float64)
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(cost)
        except ImportError as exc:
            raise RuntimeError("SCIPY_REQUIRED_FOR_ELEMENT_AWARE_INSTANCE_MATCH") from exc
        assignments.extend((source[row], target[col]) for row, col in zip(rows, cols))
    distances = np.asarray([
        np.linalg.norm(np.asarray(official_xyz[i]) - np.asarray(raw_atoms[j]["xyz"]))
        for i, j in assignments
    ], dtype=np.float64)
    if not len(distances):
        return float("inf"), float("inf")
    return float(np.sqrt(np.mean(distances ** 2))), float(np.max(distances))


def _contact_protein_residues(raw_path: Path, ligand_xyz: list[tuple[float, float, float]], threshold_a: float = 6.0, model_index: int = 1) -> tuple[list[str], list[str]]:
    """Derive the protein contact-chain/residue set from the resolved instance."""
    import gemmi
    import numpy as np
    from scipy.spatial import cKDTree

    structure = gemmi.read_structure(str(raw_path))
    tree = cKDTree(np.asarray(ligand_xyz, dtype=np.float64))
    chains: set[str] = set()
    residues: list[str] = []
    model = structure[model_index - 1]
    for chain in model:
        for residue in chain:
            if not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                continue
            xyz = np.asarray([
                [float(atom.pos.x), float(atom.pos.y), float(atom.pos.z)]
                for atom in residue if atom.element.name.upper() not in {"H", "D"}
            ], dtype=np.float64)
            if len(xyz) and float(np.min(tree.query(xyz)[0])) <= threshold_a:
                chains.add(chain.name)
                residues.append(f"{chain.name}:{residue.seqid}:{residue.name}")
    return sorted(chains), sorted(residues)


def resolve_posebusters_ligand_instance(
    raw_path: Path,
    official_ligand_path: Path,
    ccd_id: str,
    *,
    # Raw PDB coordinates are normally printed to 0.001 A; a 0.002 A bound
    # accepts that serialization precision without treating a real alternate
    # instance as exact.
    exact_rmsd_tolerance_a: float = 2e-3,
    contact_threshold_a: float = 6.0,
) -> dict[str, Any]:
    """Resolve the official singular ligand to one raw crystallographic instance.

    The resolver is deliberately read-only.  It does not choose the instance
    nearest to a preselected protein chain; the official singular SDF
    coordinates are the authority.  Non-exact or tied matches remain explicit
    and must not be silently promoted to a target instance.
    """
    if not raw_path.is_file() or not official_ligand_path.is_file():
        raise FileNotFoundError(f"INSTANCE_SOURCE_MISSING:{raw_path}:{official_ligand_path}")
    official_elements, official_xyz = _sdf_heavy_atoms(official_ligand_path)
    instances = _raw_ligand_instances(raw_path, ccd_id)
    if not instances:
        return {
            "status": "UNRESOLVED", "reason": "RAW_LIGAND_INSTANCE_MISSING",
            "raw_path": str(raw_path), "official_ligand_path": str(official_ligand_path),
            "ccd_id": ccd_id.upper(), "candidate_instances": [],
        }
    scored: list[dict[str, Any]] = []
    for index, instance in enumerate(instances):
        rmsd, max_error = _match_atom_coordinates(
            official_elements, official_xyz, instance["atoms"])
        scored.append({
            "instance_index": index, "model": instance["model"],
            "auth_chain_id": instance["chain"], "auth_residue_id": instance["residue"],
            "coordinate_match_rmsd_a": rmsd, "coordinate_match_max_error_a": max_error,
        })
    scored.sort(key=lambda row: (row["coordinate_match_rmsd_a"], row["coordinate_match_max_error_a"],
                                 row["model"], row["auth_chain_id"], row["auth_residue_id"]))
    best = scored[0]
    exact = [row for row in scored if row["coordinate_match_rmsd_a"] <= exact_rmsd_tolerance_a
             and row["coordinate_match_max_error_a"] <= exact_rmsd_tolerance_a]
    if len(exact) != 1:
        return {
            "status": "AMBIGUOUS" if len(exact) > 1 else "UNRESOLVED",
            "reason": "MULTIPLE_EXACT_INSTANCE_MATCHES" if len(exact) > 1 else "NO_EXACT_INSTANCE_MATCH",
            "raw_path": str(raw_path), "official_ligand_path": str(official_ligand_path),
            "ccd_id": ccd_id.upper(), "candidate_instances": scored,
        }
    best = exact[0]
    contact_chains, contact_residues = _contact_protein_residues(
        raw_path, official_xyz, contact_threshold_a, best["model"])
    return {
        "status": "EXACT", "reason": "UNIQUE_COORDINATE_INSTANCE_MATCH",
        "raw_path": str(raw_path), "official_ligand_path": str(official_ligand_path),
        "ccd_id": ccd_id.upper(), "model": best["model"],
        "auth_chain_id": best["auth_chain_id"], "auth_residue_id": best["auth_residue_id"],
        "coordinate_match_rmsd_a": best["coordinate_match_rmsd_a"],
        "coordinate_match_max_error_a": best["coordinate_match_max_error_a"],
        "contact_polymer_chains": contact_chains, "contact_residues": contact_residues,
        "candidate_instances": scored,
    }


def sdf_inventory(path: Path) -> dict:
    if not path.is_file():
        return {"status": "MISSING", "path": str(path)}
    try:
        records = []
        for mol in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True):
            if mol is None:
                records.append({"readable": False})
                continue
            finite = mol.GetNumConformers() > 0 and all(
                math.isfinite(float(v)) for xyz in mol.GetConformer().GetPositions() for v in xyz
            )
            records.append({"readable": True, "atom_n": mol.GetNumAtoms(),
                            "heavy_atom_n": mol.GetNumHeavyAtoms(),
                            "fragment_n": len(Chem.GetMolFrags(mol)), "finite_coordinates": finite})
        return {"status": "INSPECTED", "path": str(path), "record_n": len(records), "records": records}
    except Exception as exc:
        return {"status": "READ_ERROR", "path": str(path), "error": f"{type(exc).__name__}:{exc}"}


def prepare_posebusters_targets(membership_dir: Path, benchmark_dir: Path, *, expected_n: int = 308):
    """Membership was already confirmed by the user; do not redownload/reconcile it.

    Singular SDF supplies provisional site evidence only when one finite connected
    molecule is readable. Plural/start SDFs are recorded, never substituted for it.
    Exact crystallographic instance and final apo admission remain unverified.
    """
    if not membership_dir.is_dir() or not benchmark_dir.is_dir():
        raise FileNotFoundError("POSEBUSTERS_SOURCE_DIRECTORY_MISSING")
    members = []
    for path in sorted(membership_dir.iterdir()):
        if path.is_file() and path.suffix.lower() == ".pdb":
            match = CASE.fullmatch(path.stem)
            if match is None:
                raise ValueError(f"INVALID_CASE_FILENAME:{path.name}")
            members.append((match[1].lower(), match[2].upper(), path))
    if len(members) != expected_n:
        raise ValueError(f"CASE_COUNT_MISMATCH:expected={expected_n}:actual={len(members)}")
    if len({pdb for pdb, _, _ in members}) != len(members):
        raise ValueError("DUPLICATE_PDB_TARGET_REQUIRES_INSTANCE_AWARE_DISCOVERY")
    directories = {}
    for path in benchmark_dir.iterdir():
        if path.is_dir():
            key = path.name.upper()
            if key in directories:
                raise ValueError(f"AMBIGUOUS_CASE_DIRECTORY:{key}")
            directories[key] = path
    rows, sources = [], {}
    for pdb, ccd, member in members:
        case = f"{pdb.upper()}_{ccd}"
        folder = directories.get(case, benchmark_dir / case)
        files = {}
        if folder.is_dir():
            for path in folder.iterdir():
                if path.is_file():
                    key = path.name.lower()
                    if key in files:
                        raise ValueError(f"AMBIGUOUS_CASE_FILE:{path}")
                    files[key] = path
        def file(suffix):
            name = f"{case}{suffix}"
            return files.get(name.lower(), folder / name)
        protein = file("_protein.pdb")
        ligand = file("_ligand.sdf")
        sdf = {name: sdf_inventory(file(f"_{name}.sdf"))
               for name in ("ligand", "ligands", "ligand_start_conf")}
        records = sdf["ligand"].get("records", [])
        usable = (len(records) == 1 and records[0].get("readable", False)
                  and records[0].get("finite_coordinates", False)
                  and records[0].get("fragment_n") == 1
                  and records[0].get("heavy_atom_n", 0) > 0)
        issues = []
        if not protein.is_file():
            issues.append("OFFICIAL_RECEPTOR_MISSING")
        if not usable:
            issues.append("SINGULAR_LIGAND_UNUSABLE_OR_AMBIGUOUS")
        rows.append({"case_id": case, "target_pdb_id": pdb, "ccd_id": ccd,
                     "membership_file": str(member.resolve()), "protein_path": str(protein.resolve()),
                     "ligand_path": str(ligand.resolve()), "sdf_inventory": sdf,
                     "issues": issues, "exact_target_instance_confirmed": False,
                     "reference_role": "official_singular_ligand_provisional_site_not_plural_docking_metric"})
        sources[pdb] = {"sample_dir": str(folder.resolve()),
                        "protein": [str(protein.resolve())] if protein.is_file() else [],
                        "ligand": [str(ligand.resolve())] if usable else []}
    return rows, sources
