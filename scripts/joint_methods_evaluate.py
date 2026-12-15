"""Reuse the locked coordinate/community evaluators on one saved candidate."""
from pathlib import Path
import argparse
import json
import sys
import time
import traceback


def coordinates(root,name,raw_only=False):
    import shortcheck_joint_coordinates as c
    c.R=root;c.S=root
    from joint_methods_elements import load_meta
    meta=load_meta(root/'inputs'/name)
    methods=[] if raw_only else ['OpenMM','RosettaLigand','HADDOCK3']
    if meta['extra_repeat'] and not raw_only:methods+=['RosettaLigand_repeat1','HADDOCK3_repeat1']
    c.evaluate(name,methods=methods)
    import numpy as np
    for method in methods:
        result=root/'results'/name/method
        if not result.exists():continue
        heavy=np.array(meta.get('protein_heavy_mask',[True]*len(meta['atom_keys'])),dtype=bool)
        coverage=dict(original_protein_array_atoms=len(meta['atom_keys']),original_protein_heavy_atoms=int(heavy.sum()),original_isotopic_H_not_mapped=int((~heavy).sum()),missing_original_heavy_atoms={})
        for stage in ['prepared','optimized']:
            file=result/(stage+'_arrays.npz')
            if not file.exists():continue
            arrays=np.load(file);valid=np.isfinite(arrays['protein']).all(-1)
            coverage[stage+'_original_protein_heavy_observed']=int((valid&heavy).sum())
            coverage['missing_original_heavy_atoms'][stage]=[key for key,yes,required in zip(meta['atom_keys'],valid,heavy) if required and not yes]
        (result/'output_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    # Supply the official Entity adapter with the unchanged full heavy graph.
    from rdkit import Chem
    for folder in (root/'evaluation'/name).iterdir():
        if not folder.is_dir() or not (folder/'ligand.sdf').exists():continue
        mol=Chem.SDMolSupplier(str(folder/'ligand.sdf'),removeHs=False)[0]
        if mol is None:continue
        xyz=mol.GetConformer().GetPositions()
        q=dict(atoms=[dict(name='L'+str(i+1),element=a.GetSymbol(),xyz=xyz[i].tolist(),formal_charge=a.GetFormalCharge(),chiral_tag=str(a.GetChiralTag())) for i,a in enumerate(mol.GetAtoms())],bonds=[[b.GetBeginAtomIdx(),b.GetEndAtomIdx()] for b in mol.GetBonds()],bond_orders=[b.GetBondTypeAsDouble() for b in mol.GetBonds()],authoritative_sdf_unchanged=True)
        (folder/'ligand_ost_connectivity.json').write_text(json.dumps(q,indent=2)+'\n')
    # One bounded pass over the already completed new800 raw bank, inside
    # this existing CPU slot. It does not enqueue any new refinement.
    if meta['bank']=='new50800' and meta['system_index']==0 and meta['candidate_index']==0 and not (root/'raw800/summary.json').exists():
        from joint_methods_raw800 import main
        main(root)


def community(mode,case,reference):
    import shortcheck_joint_community as c
    from joint_postprocess_guard import run_bounded
    def external(argv,log,timeout=120,stdout_path=None):
        destination=stdout_path or log
        receipt=run_bounded(argv,case,destination,timeout=timeout)
        if stdout_path:log.write_text('stderr: '+str(destination)+'.stderr\n')
        if receipt['stop_reason'] or receipt['returncode']:raise RuntimeError('NATIVE_CHECK_FAILED:'+str(receipt['stop_reason'])+':'+str(receipt['returncode']))
        return ('' if stdout_path else destination.read_text()),receipt['wall_seconds']
    c.external=external
    start=time.monotonic()
    try:
        if mode=='PLIF':
            from joint_methods_plif import evaluate
            result=evaluate(case,reference)
        elif mode=='OST':
            try:result=c.ost(case,reference)
            except Exception as ex:
                if 'Bad bond line' not in str(ex):raise
                (case/'OST_original_reader_failure.json').write_text(json.dumps(dict(status='NA',error=str(ex)),indent=2))
                result=c.ost(case,reference,connectivity_adapter=True)
        else:result={'PB':c.pb,'CCTBX':c.cctbx}[mode](case,reference)
    except Exception as ex:
        result=dict(status='NA',error=type(ex).__name__+':'+str(ex))
        (case/(mode+'_traceback.log')).write_text(traceback.format_exc())
    result['wall_seconds']=time.monotonic()-start
    (case/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False,default=str)+'\n')
    print(mode,case.name,result['status'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['COORD','PB','OST','CCTBX','PLIF']);p.add_argument('root_or_case',type=Path);p.add_argument('name_or_reference');p.add_argument('--raw-only',action='store_true');a=p.parse_args()
    if a.mode=='COORD':coordinates(a.root_or_case,a.name_or_reference,a.raw_only)
    else:community(a.mode,a.root_or_case,Path(a.name_or_reference))
