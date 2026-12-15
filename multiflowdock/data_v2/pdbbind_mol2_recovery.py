"""Recover a strict-invalid SDF from its coordinate-matched PDBbind MOL2.

The MOL2 is an alternative dataset source, NOT an independently verified CCD.
No geometry fitting, bond guessing or partial sanitization is used for output.
"""
from pathlib import Path
import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment


def recover_from_mol2(sdf, mol2):
    supplier=Chem.SDMolSupplier()
    supplier.SetData(Path(sdf).read_text(encoding='utf-8'),sanitize=False,removeHs=False,strictParsing=True)
    if len(supplier)!=1 or supplier[0] is None:raise ValueError('SDF_RECORD_UNREADABLE')
    raw=supplier[0]
    if not int(Chem.SanitizeMol(Chem.Mol(raw),catchErrors=True)):
        raise ValueError('SDF_ALREADY_STRICT_VALID')
    reference=Chem.MolFromMol2Block(Path(mol2).read_text(encoding='utf-8'),sanitize=True,removeHs=False,cleanupSubstructures=True)
    if reference is None:raise ValueError('MOL2_STRICT_PARSE_FAILED')
    # H coordinates are not model outputs; preserve chemically necessary H counts.
    reference=Chem.RemoveHs(reference)
    ids=[a.GetIdx() for a in raw.GetAtoms() if a.GetAtomicNum()>1]
    if len(ids)!=reference.GetNumAtoms() or not ids:raise ValueError('HEAVY_ATOM_COUNT_MISMATCH')
    xyz=np.asarray(raw.GetConformer().GetPositions())[ids]
    ref_xyz=np.asarray(reference.GetConformer().GetPositions())
    if not np.isfinite(xyz).all() or not np.isfinite(ref_xyz).all():raise ValueError('NONFINITE_COORDINATES')
    elements=np.array([raw.GetAtomWithIdx(i).GetAtomicNum() for i in ids])
    ref_elements=np.array([a.GetAtomicNum() for a in reference.GetAtoms()])
    distances=np.linalg.norm(xyz[:,None]-ref_xyz[None,:],axis=-1)
    compatible=(elements[:,None]==ref_elements[None,:]) & (distances<=0.002)
    # Require a unique coordinate-level instance/atom correspondence, not a fit.
    if not (np.all(compatible.sum(0)==1) and np.all(compatible.sum(1)==1)):
        raise ValueError('NO_UNIQUE_FIXED_FRAME_ATOM_CORRESPONDENCE')
    _,order=linear_sum_assignment(np.where(compatible,distances,1e10))
    fixed=Chem.RenumberAtoms(reference,order.tolist())
    raw_to_heavy={atom:i for i,atom in enumerate(ids)}
    edges={tuple(sorted((raw_to_heavy[b.GetBeginAtomIdx()],raw_to_heavy[b.GetEndAtomIdx()])))
           for b in raw.GetBonds() if b.GetBeginAtomIdx() in raw_to_heavy and b.GetEndAtomIdx() in raw_to_heavy}
    new_edges={tuple(sorted((b.GetBeginAtomIdx(),b.GetEndAtomIdx()))) for b in fixed.GetBonds()}
    if edges!=new_edges:raise ValueError('HEAVY_CONNECTIVITY_MISMATCH')
    if any(a.GetNumRadicalElectrons() for a in fixed.GetAtoms()):raise ValueError('MOL2_RADICAL_REQUIRES_REVIEW')
    for i,pos in enumerate(xyz):fixed.GetConformer().SetAtomPosition(i,pos)
    Chem.SanitizeMol(fixed)
    block=Chem.MolToMolBlock(fixed)
    back=Chem.MolFromMolBlock(block,sanitize=True,removeHs=False)
    if back is None or Chem.MolToSmiles(back)!=Chem.MolToSmiles(fixed):
        raise ValueError('RECOVERED_SDF_CHEMISTRY_ROUNDTRIP_FAILED:' + Chem.MolToSmiles(fixed) + ' -> ' + (Chem.MolToSmiles(back) if back else 'None'))
    if not np.allclose(back.GetConformer().GetPositions(),xyz,rtol=0,atol=0.000051):
        raise ValueError('RECOVERED_SDF_COORDINATES_CHANGED')
    return block+'\n$$$$\n', dict(
        method='pdbbind_alternate_mol2_fixed_frame_v1',sdf_source=str(Path(sdf)),mol2_source=str(Path(mol2)),
        heavy_atom_n=len(ids),max_source_coordinate_difference_a=float(distances[np.arange(len(ids)),order].max()),
        heavy_connectivity_preserved=True,source_sdf_heavy_atom_order=ids,
        mol2_heavy_atom_order=order.tolist(),strict_sanitization=True,
        chemistry_authority='PDBbind paired MOL2; not a CCD authority assertion',
        smiles=Chem.MolToSmiles(fixed))
