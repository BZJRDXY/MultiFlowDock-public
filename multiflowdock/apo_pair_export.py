"""Independent read-back checks for the three observed-structure exports."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from multiflowdock.experimental_apo_validation import read_coordinate_structure


def validate_mapping(selected, holo):
    evidence = selected.get('contact_chain_mapping') or {}
    mapping = evidence.get('chain_mapping') or {}
    tree = cKDTree(holo['ligand_xyz'])
    contacts = {c for c, rs in holo['chains'].items() if any(r['atoms'] and
                min(tree.query(list(r['atoms'].values()))[0]) <= 6 for r in rs)}
    if (evidence.get('status') != 'COMPLETE' or not mapping or set(mapping) != contacts
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError('EXPORT_INCOMPLETE_OR_NONINJECTIVE_CONTACT_MAPPING')
    if mapping.get(selected['selected_holo_author_chain_id']) != selected['apo_label_chain_id']:
        raise ValueError('EXPORT_CHANGED_SELECTED_ANCHOR')
    return mapping


def _atoms(path, keep, label_mode, model_index=0, exported=False):
    import gemmi
    structure = read_coordinate_structure(path)
    if len(structure) <= model_index or (exported and len(structure) != 1):
        raise ValueError(f'EXPORT_MODEL_COUNT:{path}')
    atoms, found = {}, set()
    for chain in structure[model_index]:
        for residue in chain:
            chain_id = residue.subchain if label_mode else chain.name
            allowed = chain_id in keep and gemmi.find_tabulated_residue(residue.name).is_amino_acid()
            if not allowed:
                if exported and len(residue):
                    raise ValueError(f'EXPORT_UNEXPECTED_RESIDUE:{path}:{chain.name}:{residue.seqid}')
                continue
            for atom in residue:
                if atom.element.name in {'H', 'D'}:
                    if exported:
                        raise ValueError(f'EXPORT_UNEXPECTED_HYDROGEN:{path}')
                    continue
                key = (chain.name, residue.seqid.num, residue.seqid.icode, residue.name,
                       atom.name, atom.altloc, atom.element.name)
                if key in atoms:
                    raise ValueError(f'EXPORT_DUPLICATE_ATOM:{path}:{key}')
                atoms[key] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                found.add(chain_id)
    if found != set(keep) or not atoms or not np.isfinite(list(atoms.values())).all():
        raise ValueError(f'EXPORT_MISSING_CHAINS_OR_INVALID_COORDINATES:{path}')
    return atoms


def verify_pair(directory, selected, holo):
    """Compare atom identity/native xyz with sources; do not align the exports."""
    from rdkit import Chem
    directory = Path(directory)
    mapping = validate_mapping(selected, holo)
    pair = json.loads((directory/'pair.json').read_text(encoding='utf-8'))
    if selected.get('assembly_source'):
        from multiflowdock.apo_assembly_export import verify_assembly_source
        if pair.get('assembly_source') != selected['assembly_source']:
            raise ValueError('EXPORT_ASSEMBLY_PROVENANCE_MISMATCH')
        verify_assembly_source(selected['apo_path'], selected['assembly_source'])
    if pair.get('candidate_id') != selected['candidate_id'] or pair.get('chain_mapping') != mapping:
        raise ValueError('EXPORT_PAIR_IDENTITY_MISMATCH')
    counts = {}
    for name, source, keep, label, model_index in [
        ('apo_protein.cif', selected['apo_path'], set(mapping.values()), True, 0),
        ('holo_protein.cif', holo['protein_path'], set(mapping), False, holo.get('model_index', 1)-1),
    ]:
        expected = _atoms(source, keep, label, model_index)
        actual = _atoms(directory/name, keep, label, exported=True)
        if set(expected) != set(actual):
            raise ValueError(f'EXPORT_ATOM_IDENTITY_MISMATCH:{name}')
        error = max(np.linalg.norm(expected[k]-actual[k]) for k in expected)
        if error > 1e-4:
            raise ValueError(f'EXPORT_COORDINATE_CHANGED:{name}:{error}')
        counts[name] = len(actual)
    ligand = directory/'holo_ligand.sdf'
    if ligand.read_bytes() != Path(holo['ligand_path']).read_bytes():
        raise ValueError('EXPORT_REFERENCE_LIGAND_CHANGED')
    with ligand.open('rb') as handle:
        mols = list(Chem.ForwardSDMolSupplier(handle, sanitize=False, removeHs=False))
    if len(mols) != 1 or mols[0] is None or not mols[0].GetNumConformers():
        raise ValueError('EXPORT_REFERENCE_LIGAND_UNREADABLE')
    if not np.isfinite(mols[0].GetConformer().GetPositions()).all():
        raise ValueError('EXPORT_REFERENCE_LIGAND_NONFINITE')
    return counts
