"""Bounded legal-raw interpolation and six-DOF movement diagnostics only.

Uses the unchanged project SO(3), original constrained decoder/O and cached
physical nodes. Neither Pm nor interpolation alarms enter A/B rewards.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import json
import math
import sys
import time


def read(p):return json.loads(Path(p).read_text())
def write(p,v):assert not p.exists(),p;p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def new_ligand_contact_damage(previous,current,holo,Np):
    grouped={k:[] for k in ['PL','LL']}
    for pair,value in current.items():
        left,right=pair
        if right<Np:continue
        excess=max(0.,value-max(previous.get(pair,0.),holo.get(pair,0.))-.002)
        if excess>0:grouped['LL' if left>=Np else 'PL'].append(dict(i=left,j=right,new_excess_A=excess,severity=excess/(excess+.4)))
    return {k:dict(count=len(v),sum_new_excess_A=sum(x['new_excess_A'] for x in v),max_new_excess_A=max((x['new_excess_A'] for x in v),default=0.),max_severity=max((x['severity'] for x in v),default=0.),all_new_pairs=v) for k,v in grouped.items()}


def freeze_interpolation_rule(root):
    import numpy as np
    file=root/'sparse_interpolation_rule.json'
    if file.exists():return read(file)
    rows=[read(root/f'evaluation/q0_0/s{i:02d}_g{g}/measurement.json') for i in [28,3,1,2] for g in range(4)]
    motion=[max(t['ligand_max_A'],*[t['regions'][r]['max_atom_A'] for r in ['R5','boundary','outside']]) for v in rows for t in v['path_measurements']['transitions']]
    cfg=dict(version='first16_predetermined_sparse_rule_v1',source='Exactly first16, all320 physical transitions, no reward/PLIF/S2 selection',
        movement_q75_A=float(np.quantile(motion,.75)),movement_q95_A=float(np.quantile(motion,.95)),contact_excess_alert_A=.4,
        trigger='physical max motion >= q95 OR (absolute contact excess >= .4A AND motion >= q75); rank by motion/q95 + contact_excess/.4, tie lower step',
        max_intervals_per_path=2,alphas=[.25,.5,.75],max_O_calls_per_path=10,endpoint_replay_tolerance_A=.002,
        interpolation='Raw translations and unwrapped geometric torsions linear; rotations shortest SO3 geodesic. Original O then original decode. No XYZ interpolation as legal path.',
        scope='Sparse alarms and timing only; neither continuous validity proof nor reward term. Fixed before inspecting remaining developmental paths.')
    write(file,cfg);return cfg


def one(root,file,cfg):
    import torch
    import numpy as np
    from multiflowdock.dynamic_v2 import state as sm
    from reward_qualification_measurements import Measurements
    from reward_qualification_path import PathMeasurements
    torch.set_num_threads(1);saved=torch.load(file,map_location='cpu',weights_only=False);i=saved['panel_index'];j=saved['q0_index'];g=saved['group'];folder=root/f'evaluation/q0_{j}/s{i:02d}_g{g}';receipt=folder/'supplementary_diagnostics.json'
    if receipt.exists():return read(receipt)
    measured=read(folder/'measurement.json');tick=time.monotonic();cpu_tick=time.process_time()
    if measured['status']=='DEFINED_GENERATED_INVALID':
        result=dict(status='GENERATED_INVALID_PATH_RETAINED',path=str(file),Pm=None,interpolation=None,not_zero_filled=True);write(receipt,result);return result
    states=[r['state'] for r in saved['trace']]+[saved['final_state']];ctx=torch.load(root/f'contexts/s{i:02d}.pt',map_location='cpu',weights_only=False);m=Measurements(ctx);batch=ctx['geometry_batch'];ptr=batch['res_ptr'];batch['res_batch']=torch.repeat_interleave(torch.arange(len(ptr)-1),ptr[1:]-ptr[:-1]);pm=PathMeasurements(root,ctx,read(root/'R1_candidate_scales.json')['rows'][i])
    def angular(a,b):return torch.remainder(b-a+math.pi,2*math.pi)-math.pi
    def distance(a,b,h):
        field=h+'_raw' if h in ['prot_frame_translation','prot_frame_rotation'] else h
        x,y=getattr(a,field),getattr(b,field);mask=saved['trace'][0]['masks'][h]
        if not bool(mask.any()):return None
        if h.endswith('rotation'):
            if h=='prot_frame_rotation':x,y=sm.so3_exp(x),sm.so3_exp(y)
            value=sm.so3_log(y@x.transpose(-1,-2)).norm(dim=-1);keep=mask.any(-1)
        elif h.endswith('translation'):value=(y-x).norm(dim=-1);keep=mask.any(-1)
        else:value=angular(x,y).abs();keep=mask
        return float(value[keep].mean())
    motion={}
    for h in saved['trace'][0]['masks']:
        assert all(torch.equal(v['masks'][h],saved['trace'][0]['masks'][h]) for v in saved['trace']),'ACTION_MASK_CHANGED_WITHIN_PATH'
        per=[distance(a,b,h) for a,b in zip(states,states[1:])];direct=distance(states[0],states[-1],h);length=sum(per) if direct is not None else None
        motion[h]=dict(per_step=per,direct=direct,length=length,excess=max(0.,length-direct) if direct is not None else None,unit='A' if h.endswith('translation') else 'rad',inactive=direct is None)
    arrays=np.load(folder/'raw_path_measurements.npz');contact_rows=arrays['contacts_t_i_j_excess_A'];contacts_by_time=[{} for _ in range(21)]
    for t,a,b,excess in contact_rows:contacts_by_time[int(t)][(int(a),int(b))]=float(excess)
    arrays.close();physical_peak_atoms=[];ligand_transitions=[];ri=m.ri.numpy();heavy=ctx['heavy'].numpy()
    for t,(a,b) in enumerate(zip(states,states[1:]),1):
        d=(b.prot_atom_pos-a.prot_atom_pos).norm(dim=-1).numpy();regions={}
        for region in ['R5','boundary','outside']:
            ids=np.flatnonzero(heavy & np.array([m.region[int(r)]==region for r in ri]));atom=int(ids[np.argmax(d[ids])]);regions[region]=dict(atom_index=atom,atom_key=ctx['mapping']['atom_keys'][atom],displacement_A=float(d[atom]))
        dl=(b.lig_atom_pos-a.lig_atom_pos).norm(dim=-1);li=int(dl.argmax());physical_peak_atoms.append(dict(before=t-1,after=t,regions=regions,ligand=dict(atom_index=li,displacement_A=float(dl[li]))))
        new_contacts=new_ligand_contact_damage(contacts_by_time[t-1],contacts_by_time[t],pm.holo_contacts,m.Np)
        recovery=measured['recovery_curve'];worsening=max(0.,recovery[t]['pose_rmsd_A']-recovery[t-1]['pose_rmsd_A'])
        ligand_transitions.append(dict(before=t-1,after=t,physical_RMS_A=measured['path_measurements']['transitions'][t-1]['ligand_RMS_A'],physical_max_A=float(dl.max()),most_displaced_atom_index=li,new_PL_LL_identity_damage=new_contacts,pose_error_worsening_A=worsening,pose_error_after_A=recovery[t]['pose_rmsd_A'],pose_scope='Existing proper stable-core registration and legal ligand symmetry for error only. Fixed atom identity and apo gauge for physical motion; no per-frame reordering or fitting of movement.'))
    def rebuild(a,b,alpha):
        ltr=torch.lerp(a.lig_translation,b.lig_translation,alpha);ltraw=torch.lerp(a.prot_frame_translation_raw,b.prot_frame_translation_raw,alpha)
        lr=sm.so3_exp(alpha*sm.so3_log(b.lig_rotation@a.lig_rotation.transpose(-1,-2)))@a.lig_rotation
        ar,br=sm.so3_exp(a.prot_frame_rotation_raw),sm.so3_exp(b.prot_frame_rotation_raw);rawr=sm.so3_log(sm.so3_exp(alpha*sm.so3_log(br@ar.transpose(-1,-2)))@ar)
        tor=torch.lerp(a.lig_torsion,b.lig_torsion,alpha);chi=torch.lerp(a.prot_chi,b.prot_chi,alpha);tr,rot=sm._constrain_independent_frames(batch,ltraw,rawr)
        l,p=sm.decode_state_coordinates(batch,lig_translation=ltr,lig_rotation=lr,lig_torsion=tor,prot_frame_translation=tr,prot_frame_rotation=rot,prot_chi=chi)
        return replace(a,t=torch.lerp(a.t,b.t,alpha),lig_translation=ltr,lig_rotation=lr,lig_torsion=tor,prot_chi=chi,prot_frame_translation_raw=ltraw,prot_frame_rotation_raw=rawr,prot_frame_translation=tr,prot_frame_rotation=rot,lig_atom_pos=l,prot_atom_pos=p)
    candidates=[];states_info=measured['path_measurements']['states']
    for t in measured['path_measurements']['transitions']:
        before,after=t['before'],t['after'];delta=max(t['ligand_max_A'],*[t['regions'][r]['max_atom_A'] for r in ['R5','boundary','outside']]);excess=max(states_info[s]['absolute_contact_max_A'] for s in [before,after])
        if delta>=cfg['movement_q95_A'] or (delta>=cfg['movement_q75_A'] and excess>=cfg['contact_excess_alert_A']):candidates.append((delta/max(cfg['movement_q95_A'],1e-8)+excess/cfg['contact_excess_alert_A'],before,after))
    selected=sorted(candidates,key=lambda v:(-v[0],v[1]))[:cfg['max_intervals_per_path']];calls=0;intervals=[];endpoints={}
    with torch.no_grad():
        for score,before,after in selected:
            for t in [before,after]:
                if t in endpoints:continue
                q=rebuild(states[t],states[t],0.);calls+=1;error=max(float((q.prot_atom_pos-states[t].prot_atom_pos).norm(dim=-1).max()),float((q.lig_atom_pos-states[t].lig_atom_pos).norm(dim=-1).max()));assert error<cfg['endpoint_replay_tolerance_A'],('CPU_O_ENDPOINT_REPLAY_CONTRACT_FAILURE',i,g,t,error);endpoints[t]=error
            samples=[]
            for alpha in cfg['alphas']:
                try:q=rebuild(states[before],states[after],alpha);calls+=1
                except RuntimeError as e:
                    calls+=1
                    if 'DYNAMIC_V2_COVALENT_PROJECTION_NOT_CONVERGED' not in str(e):raise
                    samples.append(dict(alpha=alpha,status='LEGAL_RAW_INTERPOLATION_O_FAILED',error=str(e)));continue
                p,l=q.prot_atom_pos.numpy(),q.lig_atom_pos.numpy();z,_=pm.geometry(p);contacts=pm.contacts(p,l);samples.append(dict(alpha=alpha,status='RECONSTRUCTED',hard_invalid=m.invalid(p,l),absolute_contact_count=len(contacts),absolute_contact_max_A=max(contacts.values(),default=0.),absolute_geometry={k:dict(count=int((v>0).sum()),max=float(v.max()),sum=float(v.sum())) for k,v in z.items()}))
            intervals.append(dict(before=before,after=after,trigger_score=score,samples=samples))
    assert calls<=cfg['max_O_calls_per_path']
    result=dict(status='SUPPLEMENTARY_DIAGNOSTICS_COMPLETE',path=str(file),raw_Pm=motion,raw_Pm_period='Physical geometric torsions use2pi; target chi label periods and ARG untouched. No combined cross-head/UID motion score.',
        Pm_not_in_reward=True,raw_increments_and_physical_motion_not_equivalent=True,physical_peak_atoms_by_transition=physical_peak_atoms,ligand_transition_quality=ligand_transitions,interpolation=intervals,eligible_intervals=len(candidates),selected_intervals=len(selected),O_calls=calls,endpoint_replay_errors_A=endpoints,
        sparse_not_continuous_validity=True,no_new_NN_or_native_tools=True,wall_seconds=time.monotonic()-tick,CPU_seconds=time.process_time()-cpu_tick)
    write(receipt,result);print(json.dumps(dict(event='SUPPLEMENTARY_PATH_DIAGNOSTICS',index=i,q0=j,group=g,O_calls=calls,seconds=result['wall_seconds'])),flush=True);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--q0',type=int,required=True);parser.add_argument('--indices',required=True);a=parser.parse_args();sys.path[:0]=[str(a.root/'source'),str(a.root/'source/scripts'),str(a.root)];cfg=freeze_interpolation_rule(a.root)
    for i in map(int,a.indices.split(',')):
        for g in range(4):one(a.root,a.root/f'trajectories/q0_{a.q0}/s{i:02d}_g{g}.pt',cfg)
