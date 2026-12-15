"""Freeze exact new40 references and882 existing terminal identity pointers."""
from pathlib import Path
import collections
import csv
import json
import os
import sys
import time


def read(p):return json.loads(Path(p).read_text())
def write(p,v):assert not p.exists(),p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def main(root):
    import resource
    c=read(root/'contract.json');source=Path(c['component_directory'])/'source_snapshot';os.sched_setaffinity(0,c['CPU_affinity']);os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');sys.path[:0]=[str(source),str(source/'scripts')]
    started=time.monotonic();u=resource.getrusage(resource.RUSAGE_SELF)
    import torch
    import numpy as np
    from rdkit import Chem
    from analyze_existing_terminals_for_rl import context
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.contracts import BuildProfile,TARGET_ARTIFACT_TYPES
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from joint_rl_reward import graph_exclusions
    torch.set_num_threads(1);panel=read(root/'selected40_existing_feedback.json');assert panel['selected_count']==40 and panel['candidate_checks']==882
    community=Path(panel['source_root']);tasks={}
    ids={v for e in panel['entries'] for v in e['evidence']['candidate_task_indices']}
    with (community/'candidate_results.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['task_index']) in ids:tasks[int(row['task_index'])]=row
    assert len(tasks)==882;aid={};loaders={};reports=[];catalog=[]
    for index,entry in enumerate(panel['entries']):
        pt=entry['input_row'];r=dict(pt,raw_sample_id=entry['id'],sample_uid=entry['UID']);ctx=context(r,root/'absent_replay.pt',aid);x=ctx['x'];mapping=read(Path(entry['reference_path'])/'mapping.json')
        assert mapping['UID']==entry['UID'];assert mapping['heavy']==ctx['heavy'].tolist()
        keys=[(str(x['prot_atom_chain'][i]).strip(),int(x['prot_atom_resseq'][i]),str(x['prot_atom_icode'][i]).strip().replace('_',''),str(n).strip()) for i,n in enumerate(x['prot_atom_name'])]
        assert [list(k) for k in keys]==mapping['atom_keys'];assert bool(ctx['valid'][ctx['heavy']].all()) and ctx['bb_complete'] and bool(ctx['target_present'][ctx['req']].all())
        ref=Path(entry['reference_path']);hplif=read(ref/'holo/PLIF.json');hpb=read(ref/'holo/PB.json');assert hplif['status']=='MEASURED' and hplif['native_count']>0 and hpb['all_measured_physical_checks_pass'] is True
        if pt['root'] not in loaders:loaders[pt['root']]=StrictPTV2Loader(pt['root'],profile=BuildProfile.INPUT_ONLY)
        sample=loaders[pt['root']].load_index(pt['index']);assert sample.meta['sample_uid']==entry['UID'] and sample.targets is None and not set(sample.opened_artifacts)&set(TARGET_ARTIFACT_TYPES)
        batch=collate_strict_pt_v2([sample]).inputs;assert torch.equal(batch['prot_atom_pos_apo'],x['prot_atom_pos_apo']) and torch.equal(batch['lig_atom_pos_seed'],x['lig_atom_pos_seed'])
        mol=Chem.SDMolSupplier(mapping['canonical_ligand'],removeHs=False)[0];assert mol is not None and len(ctx['l'])==mol.GetNumAtoms()
        n=len(ctx['p']);pe=x['prot_atom_bond_index'].long().numpy();le=np.array([[b.GetBeginAtomIdx(),b.GetEndAtomIdx()] for b in mol.GetBonds()],dtype=np.int64).T
        if le.size==0:le=np.zeros((2,0),dtype=np.int64)
        bonds=np.concatenate((pe,le+n),axis=1);ctx['bonds']=bonds;ctx['excluded']=graph_exclusions(n+len(ctx['l']),bonds);ctx['radii']=np.concatenate((x['prot_atom_vdw_r'].numpy(),np.array([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])));ctx['joint_heavy']=np.concatenate((ctx['heavy'].numpy(),np.ones(len(ctx['l']),dtype=bool)))
        initial=np.concatenate((x['prot_atom_pos_apo'].numpy(),x['lig_atom_pos_seed'].numpy()));ctx['bondlength']=np.linalg.norm(initial[bonds[0]]-initial[bonds[1]],axis=-1)
        ctx['chirals']=[[a.GetIdx()]+[b.GetIdx() for b in a.GetNeighbors()][:3] for a in mol.GetAtoms() if a.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED and len(list(a.GetNeighbors()))>=3]
        ctx['mapping']=mapping;ctx['panel_index']=index;ctx['UID']=entry['UID'];ctx['reference_path']=str(ref);ctx['PLIF_feedback_eligible']=True
        # Only geometric input fields, never replicate ESM/learned features.
        keep=lambda k,v:k.startswith(('prot_','lig_','torsion_v2_')) and not any(w in k for w in ['feat','esm','embedding'])
        ctx['x']={k:v for k,v in x.items() if keep(k,v)};ctx['geometry_batch']={k:v for k,v in batch.items() if keep(k,v) or k in ['lig_ptr','res_ptr']}
        file=root/f'contexts/s{index:02d}.pt';file.parent.mkdir(exist_ok=True);assert not file.exists();torch.save(ctx,file)
        kinds={k:int(batch[key].sum()) for k,key in [('frame','prot_res_frame_action_valid'),('chi','prot_chi_action_valid'),('torsion','lig_torsion_action_valid')]}
        for task_index in entry['evidence']['candidate_task_indices']:
            row=tasks[task_index];assert row['uid']==entry['UID'];folder=community/f'candidates/{task_index:05d}';assert Path(row['path']).is_file()
            catalog.append(dict(panel_index=index,UID=entry['UID'],id=entry['id'],task_index=task_index,path=row['path'],official=str(folder),CSV=row))
        reports.append(dict(index=index,UID=entry['UID'],id=entry['id'],stratum=entry['stratum'],reference_path=str(ref),fixed_PLIF=True,native_PLIF_count=hplif['native_count'],holo_PB_pass=True,full_reference_heavy=True,bb_reference_complete=True,chi_reference_complete=True,
            action_counts=kinds,protein_residues=entry['protein_residues'],protein_atoms=n,ligand_atoms=len(ctx['l']),historical_count=entry['candidate_count'],INPUT_ONLY_no_targets_proved=True,mapping_order_and_input_coordinates_exact=True))
        print(json.dumps(dict(event='NEW40_REFERENCE_PREPARED',index=index,id=entry['id'],actions=kinds,candidates=entry['candidate_count'])),flush=True)
    write(root/'new40_reference_qualification.json',dict(rows=reports,UIDs=40,PLIF_feedback_UIDs=40,all_new_AXES_not_yet_claimed=True,source='existing fixed selection, original PT and canonical references; no native rerun/model'))
    write(root/'historical882_catalog.json',dict(rows=catalog,n=len(catalog),UIDs=40,no_path_zero_fill=True,not_onpolicy_replay=True))
    v=resource.getrusage(resource.RUSAGE_SELF);cost=v.ru_utime+v.ru_stime-u.ru_utime-u.ru_stime;elapsed=time.monotonic()-started;ledger=read(root/'resource_state.json');ledger['CPU_seconds']+=cost;ledger['active_wall_seconds']+=elapsed;(root/'resource_state.json').write_text(json.dumps(ledger,indent=2)+'\n');print(json.dumps(dict(event='NEW40_AND882_INPUT_QUALIFIED',CPU_seconds=cost,wall_seconds=elapsed)),flush=True)


def prepare_evaluator_context_v2(source,output):
    """JSON-only producer; never rebuild PT or infer missing chemical links."""
    from evaluation_nonbond_v2 import context
    spec=read(source)
    value=context(spec['atoms'],spec['covalent_bonds'],spec['coordination_pairs'],spec['chemistry'],radius_source=spec['radius_source'])
    for key in ('UID','source_context_SHA256','source_atom_ids','verified_ligand_atom_ids'):
        if key in spec:value[key]=spec[key]
    write(output,value)
    return value


if __name__=='__main__':
    if sys.argv[1]=='--evaluator-context-v2':
        if len(sys.argv)!=4:raise ValueError('USAGE: --evaluator-context-v2 source.json NEW_context.json')
        prepare_evaluator_context_v2(Path(sys.argv[2]),Path(sys.argv[3]))
    else:main(Path(sys.argv[1]))
