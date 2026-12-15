"""ProLIF reference settings with verified Reduce-NOFLIP H-only preparation.

This is a named preparation branch, not a claim of identical PDB2PQR results.
Unsupported residues or incomplete heavy chemistry remain NA.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import traceback

from shortcheck_joint_community import C, heavy_pdb
from joint_postprocess_guard import run_bounded


def participant_mapping(ligand,protein,folder):
    """Map prepared parent atoms to observed input IDs without guessing bonds.

    Heavy ligand chemistry must match the original SDF. Only unique exact
    element/coordinate matches are assigned. Added H without a source identity
    remains unmapped; this cannot change the count-PLIF reward.
    """
    from rdkit import Chem
    import hashlib
    original=Chem.SDMolSupplier(str(folder/'ligand.sdf'),removeHs=False)[0]
    if original is None:return None
    if Chem.MolToSmiles(Chem.RemoveHs(original),isomericSmiles=True)!=Chem.MolToSmiles(Chem.RemoveHs(ligand),isomericSmiles=True):return None
    mapping=dict(status='VERIFIED_FOR_THIS_PREPARATION',ligand={},protein={})
    key=lambda z,xyz:(int(z),)+tuple(round(float(v),6) for v in xyz)
    lookup={};ambiguous=set()
    for atom in original.GetAtoms():
        k=key(atom.GetAtomicNum(),original.GetConformer().GetAtomPosition(atom.GetIdx()))
        if k in lookup:ambiguous.add(k)
        lookup[k]=json.dumps(['ligand_input_atom',atom.GetIdx()],separators=(',',':'))
    for atom in ligand.GetAtoms():
        k=key(atom.GetAtomicNum(),ligand.GetConformer().GetAtomPosition(atom.GetIdx()))
        if k in lookup and k not in ambiguous:mapping['ligand'][str(atom.GetIdx())]=lookup[k]
    source={};duplicate=set()
    from joint_methods_elements import atomic_number
    for line in (folder/'Peval_PLIF_reduce_H.pdb').read_text().splitlines():
        if not line.startswith(('ATOM  ','HETATM')):continue
        ident=(line[21].strip(),line[22:26].strip(),line[26].strip(),line[16].strip(),line[12:16].strip())
        if ident in source:duplicate.add(ident)
        source[ident]=(atomic_number(line[76:78].strip()),[float(line[i:i+8]) for i in (30,38,46)])
    for atom in protein.GetAtoms():
        info=atom.GetPDBResidueInfo()
        if info is None:continue
        ident=(info.GetChainId().strip(),str(info.GetResidueNumber()),info.GetInsertionCode().strip(),info.GetAltLoc().strip(),info.GetName().strip())
        if ident not in source or ident in duplicate:continue
        z,xyz=source[ident];actual=protein.GetConformer().GetAtomPosition(atom.GetIdx())
        if z==atom.GetAtomicNum() and all(abs(float(a)-b)<1e-6 for a,b in zip(actual,xyz)):
            mapping['protein'][str(atom.GetIdx())]=json.dumps(list(ident),separators=(',',':'))
    for part,mol in [('ligand',ligand),('protein',protein)]:
        mapping[part+'_prepared_molblock_SHA256']=hashlib.sha256(Chem.MolToMolBlock(mol).encode()).hexdigest()
    mapping['scope']='Observed stable protein IDs and canonical input ligand atom indices; unidentifiable added H is NA, not inferred.'
    return mapping


def prepare(folder):
    import numpy as np
    import prolif as plf
    sys.path.insert(0,str(C/'plif_validity'))
    from plif_utils.system_prep import SystemPrep
    from plif_utils.settings import settings
    cache=folder/'PLIF_reduce_counts.json'
    h=folder/'Peval_PLIF_reduce_H.pdb'
    reduce_receipt=h.with_name(h.name+'.receipt.json')
    if h.exists():
        if not reduce_receipt.exists():raise ValueError('REDUCE_H_ONLY_NO_COMPLETION_RECEIPT')
        previous=json.loads(reduce_receipt.read_text())
        if previous['returncode'] or previous['stop_reason']:raise ValueError('REDUCE_H_ONLY_REFUSAL:'+str(previous['returncode'])+':'+str(previous['stop_reason']))
    if cache.exists():
        if not h.exists():raise ValueError('CACHED_PLIF_WITHOUT_VALIDATED_H_SYSTEM')
        assert heavy_pdb(folder/'protein.pdb')==heavy_pdb(h),'CACHED_REDUCE_CHANGED_HEAVY'
        q=json.loads(cache.read_text())
        if q['status']!='MEASURED':raise ValueError(q.get('error','PREPARATION_NA'))
        return {(r['interaction'],r['chain'],r['residue']):r['count'] for r in q['rows']}
    if not h.exists():
        binary=Path(os.environ.get('COFLOWDOCK_REDUCE_BINARY',str(C/'molprobity/bin/reduce')))
        receipt=run_bounded([binary,'-NOFLIP',folder/'protein.pdb'],folder,h,timeout=120)
        if receipt['returncode'] or receipt['stop_reason']:raise ValueError('REDUCE_H_ONLY_REFUSAL:'+str(receipt['returncode'])+':'+str(receipt['stop_reason']))
    before=heavy_pdb(folder/'protein.pdb');after=heavy_pdb(h)
    assert before==after,'REDUCE_ADDED_LOST_OR_MOVED_ORIGINAL_HEAVY_ATOMS'
    prep=SystemPrep(strip_invalid=False)
    ligand=SystemPrep.ligand_from_file(str(folder/'ligand.sdf'),add_hydrogens=True)
    protein=prep.pocket_from_pdb(str(h),ligand)
    assert not prep._skipped,'REFERENCE_PREP_STRIPPED_RESIDUES'
    bl=ligand.GetConformer().GetPositions().copy();bp=protein.GetConformer().GetPositions().copy()
    # The bounded compatibility check found no MMFF parameters for the
    # Reduce-prepared combined pocket. Use one explicit preparation branch
    # for every state: Reduce hydrogens, without an additional MMFF step.
    # Do not silently substitute a different force field or change charges.
    li=[a.GetIdx() for a in ligand.GetAtoms() if a.GetAtomicNum()>1];pi=[a.GetIdx() for a in protein.GetAtoms() if a.GetAtomicNum()>1]
    assert np.array_equal(bl[li],ligand.GetConformer().GetPositions()[li]) and np.array_equal(bp[pi],protein.GetConformer().GetPositions()[pi]),'MMFF_CHANGED_HEAVY'
    fp=plf.Fingerprint(settings.interactions,parameters=settings.interaction_parameters,count=True)
    fp.run_from_iterable([plf.Molecule(ligand)],protein,progress=False,n_jobs=1)
    rows=[]
    for (_,pr),interactions in fp.ifp[0].items():
        for kind,entries in interactions.items():rows.append(dict(interaction=kind,chain=pr.chain,residue=int(pr.number),resname=pr.name,count=len(entries)))
    from rl_metric_records_v2 import plif_participants,PLIF_VERSION
    mapping_path=folder/'PLIF_prepared_atom_mapping.json'
    mapping=json.loads(mapping_path.read_text()) if mapping_path.exists() else participant_mapping(ligand,protein,folder)
    if mapping is not None and not mapping_path.exists():
        with mapping_path.open('x') as stream:json.dump(mapping,stream,indent=2);stream.write('\n')
    if mapping is not None:
        import hashlib
        from rdkit import Chem
        expected={part+'_prepared_molblock_SHA256':hashlib.sha256(Chem.MolToMolBlock(mol).encode()).hexdigest()
                  for part,mol in [('ligand',ligand),('protein',protein)]}
        if any(mapping.get(k)!=v for k,v in expected.items()):mapping=None
    participants=plif_participants(fp.ifp[0],mapping)
    def serial(value):
        if hasattr(value,'tolist'):return value.tolist()
        if hasattr(value,'item'):return value.item()
        raise TypeError(type(value).__name__)
    with (folder/'PLIF_participants.json').open('x') as stream:stream.write(json.dumps(participants,indent=2,default=serial)+'\n')
    cache.write_text(json.dumps(dict(status='MEASURED',metric_version=PLIF_VERSION,atom_metadata='PLIF_participants.json',preparation='Reduce4.15 -NOFLIP, reference SystemPrep typing, no subsequent MMFF optimization, strip_invalid=False',heavy_identity_and_coordinates_unchanged=True,rows=rows),indent=2)+'\n')
    return {(r['interaction'],r['chain'],r['residue']):r['count'] for r in rows}


def evaluate(case,ref):
    native=prepare(ref);pred=native if case==ref else prepare(case)
    n=sum(native.values());p=sum(pred.values());tp=sum(min(v,pred.get(k,0)) for k,v in native.items())
    types={}
    for kind in sorted({k[0] for k in native}|{k[0] for k in pred}):
        nk=sum(v for k,v in native.items() if k[0]==kind);pk=sum(v for k,v in pred.items() if k[0]==kind);tk=sum(min(v,pred.get(k,0)) for k,v in native.items() if k[0]==kind)
        types[kind]=dict(native=nk,predicted=pk,true_positive=tk,recall=tk/nk if nk else None,precision=tk/pk if pk else None,f1=2*tk/(nk+pk) if nk+pk else None)
    return dict(status='MEASURED',metric_version='PLIF_residue_type_count_v1',atom_metadata_status='AVAILABLE' if (case/'PLIF_participants.json').exists() else 'NA_LEGACY_COUNTS_CANNOT_RECOVER_ATOMS',version='ProLIF2.0.3',reference_commit='250e06e70e041339a622339c4addfe33f2b9c2e9',preparation_branch='Reduce_NOFLIP_no_MMFF_H_only',native_count=n,predicted_count=p,true_positive=tp,count_recall=tp/n if n else None,precision=tp/p if p else None,f1=2*tp/(n+p) if n+p else None,types=types,zero_native=n==0,scope='type x chain x residue count-PLIF, not atom-pair recovery; explicit alternate protein H preparation without MMFF, no PDB2PQR heavy repair; undefined microstate remains an assumption')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',type=Path);p.add_argument('reference',type=Path);a=p.parse_args();t=time.monotonic()
    try:r=evaluate(a.case,a.reference)
    except Exception as ex:
        r=dict(status='NA',error=type(ex).__name__+':'+str(ex),preparation_branch='Reduce_NOFLIP_no_MMFF_H_only')
        (a.case/'PLIF_reduce_traceback.log').write_text(traceback.format_exc())
    r['wall_seconds']=time.monotonic()-t;(a.case/'PLIF_reduce.json').write_text(json.dumps(r,indent=2)+'\n');print(r['status'],r.get('error',''),flush=True)
