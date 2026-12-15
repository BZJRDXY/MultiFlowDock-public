"""Resolve missing CCD atom charges only by matching independent CCD descriptors.

Coordinates and observed geometry are never used. Unknown is never defaulted to
neutral: two distinct descriptor programs must give one identical assignment,
with every already-known atom charge and the full heavy bond graph preserved.
"""
from rdkit import Chem
import gemmi


def recover_charges(component, heavy, orders):
    indices={row[0]:i for i,row in enumerate(heavy)}
    unknown=[];known={};rw=Chem.RWMol()
    for i,(name,symbol,charge,_) in enumerate(heavy):
        atom=Chem.Atom(symbol.title())
        try:known[i]=int(charge);atom.SetFormalCharge(known[i])
        except ValueError:unknown.append(i)
        rw.AddAtom(atom)
    for row in component.find(['_chem_comp_bond.atom_id_1','_chem_comp_bond.atom_id_2','_chem_comp_bond.value_order']):
        a,b,order=map(gemmi.cif.as_string,row)
        if a in indices and b in indices:rw.AddBond(indices[a],indices[b],orders[order])
    # The temporary graph is a query only, never published as neutral chemistry.
    temporary=rw.GetMol()
    # Unknown charges can make a neutral placeholder fail valence sanitization.
    # Build an element/bond query without asserting that placeholder chemistry.
    for bond in temporary.GetBonds():
        if bond.GetBondType()==Chem.BondType.AROMATIC:
            bond.GetBeginAtom().SetIsAromatic(True)
            bond.GetEndAtom().SetIsAromatic(True)
    query=Chem.RWMol(temporary)
    for i,atom in enumerate(temporary.GetAtoms()):
        query.ReplaceAtom(i,Chem.AtomFromSmarts('[#%d]' % atom.GetAtomicNum()))
    query=query.GetMol()
    assignments=set();programs=set();evidence=[]
    for row in component.find(['_pdbx_chem_comp_descriptor.type','_pdbx_chem_comp_descriptor.program','_pdbx_chem_comp_descriptor.descriptor']):
        kind,program,descriptor=map(gemmi.cif.as_string,row)
        if not kind.startswith('SMILES'):continue
        reference=Chem.MolFromSmiles(descriptor)
        if reference is None:continue
        reference=Chem.RemoveHs(reference)
        if reference.GetNumAtoms()!=len(heavy) or reference.GetNumBonds()!=query.GetNumBonds():continue
        matches=reference.GetSubstructMatches(query,uniquify=False,maxMatches=512)
        if len(matches)>=512:raise ValueError('CCD_CHARGE_MAPPING_ENUMERATION_LIMIT')
        vectors=set()
        for match in matches:
            if all(reference.GetAtomWithIdx(match[i]).GetFormalCharge()==q for i,q in known.items()):
                vectors.add(tuple(reference.GetAtomWithIdx(match[i]).GetFormalCharge() for i in unknown))
        if vectors:
            assignments.update(vectors);programs.add(program)
            evidence.append(dict(program=program,type=kind,assignments=sorted(vectors)))
    if len(programs)<2 or len(assignments)!=1:
        raise ValueError('CCD_CHARGE_AUTHORITY_NOT_UNIQUE_OR_INSUFFICIENT')
    inferred=dict(zip(unknown,next(iter(assignments))))
    result={heavy[i][0]:q for i,q in (known|inferred).items()}
    return result,dict(method='two_CCD_descriptor_programs_full_graph_charge_agreement_v1',
        recovered_atoms={heavy[i][0]:q for i,q in inferred.items()},evidence=evidence)
