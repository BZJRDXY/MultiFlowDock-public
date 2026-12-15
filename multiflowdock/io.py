from __future__ import annotations
from pathlib import Path
from rdkit import Chem

def find_complex_ids(input_root: str) -> list[str]:
    root = Path(input_root)
    ids = [p.name for p in root.iterdir() if p.is_dir()]
    ids.sort()
    return ids

def locate_files(input_root: str, complex_id: str) -> tuple[Path, Path]:
    d = Path(input_root) / complex_id
    if not d.exists():
        raise FileNotFoundError(d)

    # CoFlowDock/Apo2Mol raw layout.  When both apo and holo full-protein PDBs
    # exist, the *apo full protein* must be used as the model input receptor.
    # The holo PDB is target-only and is handled by the CoFlowDock sidecar builder.
    apo2mol_apo = d / "receptor_apo_prot.pdb"
    if apo2mol_apo.exists():
        pdb = apo2mol_apo
    else:
        # prefer <id>_protein.pdb / <id>_ligand.sdf
        pdb = d / f"{complex_id}_protein.pdb"
        if not pdb.exists():
            cand = sorted(list(d.glob("*protein*.pdb")) + list(d.glob("*.pdb")))
            if not cand:
                raise FileNotFoundError(f"protein pdb not found in {d}")
            # Avoid accidentally selecting holo receptor when an apo receptor is present
            # under a non-standard name.
            apo_cand = [x for x in cand if "apo" in x.name.lower() and "prot" in x.name.lower()]
            pdb = apo_cand[0] if apo_cand else cand[0]

    sdf = d / f"{complex_id}_ligand.sdf"
    if not sdf.exists():
        cand = sorted(list(d.glob("*ligand*.sdf")) + list(d.glob("*.sdf")))
        if not cand:
            raise FileNotFoundError(f"ligand sdf not found in {d}")
        sdf = cand[0]
    return pdb, sdf

def _prepare_unsanitized_ligand_mol(mol: Chem.Mol) -> Chem.Mol:
    """Best-effort RDKit preparation for SDFs that fail full sanitization.

    Some public docking corpora contain ligand SDFs with aromatic/valence
    annotations that make ``SDMolSupplier(..., sanitize=True)`` drop the
    molecule, even though atom/bond graph and 3D coordinates are usable.  The
    training cache needs ring/aromatic/hybridization metadata for features, so a
    raw unsanitized mol is not enough.  This helper performs a conservative
    partial initialization and lets downstream feature builders decide whether
    the molecule is still usable.
    """
    m = Chem.Mol(mol)
    try:
        m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.SanitizeMol(m, catchErrors=True)
    except Exception:
        pass
    for fn in (
        getattr(Chem, "GetSymmSSSR", None),
        getattr(Chem, "SetAromaticity", None),
        getattr(Chem, "SetConjugation", None),
        getattr(Chem, "SetHybridization", None),
    ):
        if fn is None:
            continue
        try:
            fn(m)
        except Exception:
            pass
    try:
        m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    return m


def _validate_ligand_mol(mol: Chem.Mol, sdf_path: str) -> Chem.Mol:
    if mol is None or mol.GetNumAtoms() <= 0:
        raise ValueError(f"Failed to read SDF: {sdf_path}")
    if mol.GetNumConformers() <= 0:
        raise ValueError(f"Ligand SDF has no conformer: {sdf_path}")
    # Force ring-info initialization now; otherwise failures appear later as
    # noisy RDKit C++ stack traces from rotatable-bond SMARTS.
    try:
        Chem.GetSymmSSSR(mol)
    except Exception as e:
        raise ValueError(f"Ligand ring info initialization failed: {sdf_path}: {e}") from e
    return mol


def read_ligand_sdf(sdf_path: str) -> Chem.Mol:
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
        mols = [m for m in suppl if m is not None]
    except Exception:
        mols = []
    if mols:
        return _validate_ligand_mol(mols[0], sdf_path)

    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        raw_mols = [m for m in suppl if m is not None]
    except Exception:
        raw_mols = []
    if not raw_mols:
        raise ValueError(f"Failed to read SDF: {sdf_path}")
    mol = _prepare_unsanitized_ligand_mol(raw_mols[0])
    return _validate_ligand_mol(mol, sdf_path)
