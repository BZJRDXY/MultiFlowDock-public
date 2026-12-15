"""One development-only calibration, then unchanged seeded-review scoring.

All scores use shared existing measurements, no model calls or updates.
The saved version is frozen for review, not approved as a training objective.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import itertools
import json
import math
import sys


RISK_KEYS=['Pg','PcPP','PcPL','PcLL','Pj']
REGIONS=['R5','boundary','outside']
JUMP_PARTITIONS=[*REGIONS,'ligand']
def read(p):return json.loads(Path(p).read_text())
def write(p,v):assert not p.exists(),p;p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def source_hashes(root):
    names=['joint_trajectory_reward.py','reward_qualification_measurements.py','reward_qualification_path.py','evaluate_reward_qualification_paths.py','sample_reward_qualification_paths.py','score_reward_qualification_R3.py','supplement_reward_path_diagnostics.py','sampling_config.json','R1_candidate_scales.json','sparse_interpolation_rule.json','contract.json']
    return {n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}


def load_population(root,q0):
    rows=[]
    for i in range(40):
        for g in range(4):
            p=root/f'evaluation/q0_{q0}/s{i:02d}_g{g}/measurement.json';v=read(p)
            assert v['index']==i and v['group']==g and v['q0_index']==q0
            assert (p.parent/'supplementary_diagnostics.json').exists(),'SPARSE_INTERPOLATION_AND_RAW_PM_MISSING'
            v['supplement']=read(p.parent/'supplementary_diagnostics.json');rows.append(v)
            v['evaluation_folder']=str(p.parent)
    return rows


def independent_native(root,v,reference_cache):
    import torch
    from reward_qualification_measurements import native_events
    if v['status']=='DEFINED_GENERATED_INVALID':return None
    folder=Path(v['evaluation_folder']);output=folder/'native_whole_comparison.json'
    if output.exists():return read(output)
    i=v['index']
    if i not in reference_cache:
        ctx=torch.load(root/f'contexts/s{i:02d}.pt',map_location='cpu',weights_only=False);reference_cache[i]=native_events(Path(ctx['reference_path'])/'holo')
    H=reference_cache[i];current=native_events(v.get('selected_native_outputs',{}).get('CCTBX',str(folder)));result={}
    for k in ['ramalyze','rotalyze','cbetadev','omegalyze','bond_angle/mp_bonds','bond_angle/mp_angles','clashscore2','chiral_validation']:
        if k not in H or k not in current:result[k]=dict(status='NA',reason='Native/reference category unavailable; never zero-filled');continue
        h,p=H[k],current[k];new=set(p)-set(h);persistent=set(p)&set(h)
        result[k]=dict(status='MEASURED',count=len(p),reference_count=len(h),new=len(new),persistent=len(persistent),resolved=len(set(h)-set(p)),new_IDs=sorted(new),persistent_IDs=sorted(persistent),resolved_IDs=sorted(set(h)-set(p)),sum_severity=sum(e['severity'] for e in p.values()),new_sum_severity=sum(p[key]['severity'] for key in new),worsened_persistent_IDs=sorted(key for key in persistent if p[key]['severity']>h[key]['severity']))
    out=dict(scope='Whole original native criteria, includes intra-residue geometry excluded from connecting reward; unknown preserved. Counts across criteria are descriptive, not calibrated physical severity.',categories=result,source=v.get('selected_native_outputs',{}).get('CCTBX',str(folder)))
    write(output,out);return out


def process(v,calibration):
    from joint_trajectory_reward import collision_process,gated_jump
    if v['status']=='DEFINED_GENERATED_INVALID':return None
    curve=v['path_measurements'];mid=[r for r in curve['states'] if 1<=r['step']<=19];assert [r['step'] for r in mid]==list(range(1,20));assert len(curve['transitions'])==20
    w=[r['t']**2 for r in mid];mean=lambda vals:math.fsum(a*b for a,b in zip(w,vals))/math.fsum(w)
    G=[r['G_path_proxy'] for r in mid];C={k:[r['C_path_proxy'][k] for r in mid] for k in ['PP','PL','LL']};constants=['LL'] if 'CLL' in v['proved_constant_risk_axes'] else []
    out=dict(Pg=.65*mean(G)+.35*max(G),**collision_process(C,w,constant_classes=constants));jumps=[]
    for t in curve['transitions']:
        for r in REGIONS:
            c=calibration[r];movement=t['regions'][r]['p95_residue_A'];value=gated_jump(movement,c['q95_A'],c['s_jump_A'],t['local_new_geometry_fraction'][r],t['holo_worsening_A'][r])
            jumps.append(dict(before=t['before'],after=t['after'],region=r,**value,physical_p95_residue_A=movement,local_new_geometry_fraction=t['local_new_geometry_fraction'][r],holo_worsening_A=t['holo_worsening_A'][r],most_displaced_atom=v['supplement']['physical_peak_atoms_by_transition'][t['before']]['regions'][r]))
        lig=v['supplement']['ligand_transition_quality'][t['before']];c=calibration['ligand'];movement=lig['physical_RMS_A'];value=gated_jump(movement,c['q95_A'],c['s_jump_A'],max(lig['new_PL_LL_identity_damage'][k]['max_severity'] for k in ['PL','LL']),lig['pose_error_worsening_A'])
        jumps.append(dict(before=t['before'],after=t['after'],region='ligand',**value,physical_RMS_A=movement,physical_max_A=lig['physical_max_A'],pose_error_worsening_A=lig['pose_error_worsening_A'],new_PL_LL_identity_damage=lig['new_PL_LL_identity_damage'],most_displaced_atom_index=lig['most_displaced_atom_index']))
    out['Pj']=max(z['risk'] for z in jumps);separate={r:max(z['risk'] for z in jumps if z['region']==r) for r in JUMP_PARTITIONS};protein_only=max(separate[r] for r in REGIONS)
    return dict(costs=out,peak_jumps=sorted(jumps,key=lambda z:(-z['risk'],z['after'],z['region']))[:3],midpoint_indices=list(range(1,20)),terminal20_excluded_from_Pg_Pc=True,all20_in_Pj=True,proved_constant_classes=constants,
        Pj_partitions=separate,Pj_protein_only_diagnostic=protein_only,Pj_added_ligand_max_increase=out['Pj']-protein_only,
        Pj_scope='Independent q95/scale for protein regional P95-residue motion and ligand whole-instance heavy RMS. Protein connecting-geometry/holo-error gate; ligand newPL/LL pair-identity damage or symmetry-correct pose-error worsening/1A gate. Four-partition max increases monitoring opportunities; not dynamics or per-step monotonicity.')


def main(root,q0):
    import numpy as np
    from joint_trajectory_reward import DEFAULT,budget_step,rewards,rloo
    rows=load_population(root,q0);frozen=root/'R3_development_freeze.json';hashes=source_hashes(root)
    if q0==0:
        assert not frozen.exists(),'DEVELOPMENT_ALREADY_FROZEN_DO_NOT_RETUNE'
        assert all(v['status']=='MEASURED_PATH_BUDGET_CALIBRATION_PENDING' for v in rows),'GENERATED_INVALID_BASELINE_COST_UNDEFINED_REPORT_NO_CULL_OR_ZERO_FILL'
        jump={}
        for r in JUMP_PARTITIONS:
            values=[t['ligand_RMS_A'] if r=='ligand' else t['regions'][r]['p95_residue_A'] for v in rows for t in v['path_measurements']['transitions']];positive=[x for x in values if x>0];q95,q99=map(float,np.quantile(values,[.95,.99]));median=float(np.median(positive)) if positive else 0.
            jump[r]=dict(q95_A=q95,q99_A=q99,median_positive_A=median,s_jump_A=max(q99-q95,.1*median,1e-6),n=len(values))
        paths=[process(v,jump) for v in rows];b={k:float(np.quantile([v['costs'][k] for v in paths],.75)) for k in RISK_KEYS};d={k:float(np.mean([max(0.,v['costs'][k]-b[k]) for v in paths])) for k in RISK_KEYS}
        cfg=dict(status='FIXED_FOR_SEEDED_REVIEW_NOT_TRAINING_APPROVAL',development_q0=0,review_q0=1,UIDs=40,paths=160,G=4,formula=DEFAULT,source_SHA256=hashes,jump_calibration=jump,budgets=b,budget_excess_baseline=d,lambdas=dict.fromkeys(RISK_KEYS,.5),eta=.1,lambda_max=4.,
            budget_scope='UID-equal75th percentile across equalG4 baseline, d=meanUID(meanG4[max(P-b,0)]); baseline-relative engineering thresholds, not chemical safety/CPO/CVaR.',
            process_scope='Pg=.65 t^2 weightedmean+.35 max overX1..19; A Pc_joint=.6 weightedmean_t(.4CPP+.4CPL+.2CLL)+.4 max_t,k. B eachPc_k=.6 weightedmean+.4 max, total budget weights.4/.4/.2. Pj all20transitions, three protein partitions plus independent ligand RMS partition. Pm/interpolation diagnoses only.',
            limitations='40 training-exposed developmentUID and a second seeded draw of the sameUID; not independent generalization or proof of learnability. Coefficients remain provisional scientific choices; no training winner.')
        write(frozen,cfg)
    else:
        cfg=read(frozen);assert cfg['source_SHA256']==hashes,'FORMULA_CHANGED_AFTER_DEVELOPMENT_FREEZE';jump=cfg['jump_calibration'];paths=[process(v,jump) for v in rows]
    scored=[];native_cache={}
    for v,path in zip(rows,paths):
        attribution=None
        if path is None:score=rewards({},False,hard_invalid=True)
        else:
            score=rewards(v['axes'],v['recovery_curve'][-1]['S2'],path=path['costs'],budgets=cfg['budgets'],lambdas=cfg['lambdas'],constant_risk_axes=v['proved_constant_risk_axes'])
            prior_path={**path['costs'],'Pj':path['Pj_protein_only_diagnostic']};prior_score=rewards(v['axes'],v['recovery_curve'][-1]['S2'],path=prior_path,budgets=cfg['budgets'],lambdas=cfg['lambdas'],constant_risk_axes=v['proved_constant_risk_axes'])
            attribution=dict(Pj_partitions=path['Pj_partitions'],Pj_protein_only=prior_path['Pj'],Pj_four_partition=path['costs']['Pj'],RA_protein_only=prior_score['RA'],RB_protein_only=prior_score['RB'],RA_added_ligand_delta=score['RA']-prior_score['RA'],RB_added_ligand_delta=score['RB']-prior_score['RB'],scope='Descriptive scope attribution at identical frozen four-partition budgets and lambda; not another reward/training arm, not selecting scope by favorable results. Four-way max increases monitoring opportunities.')
        native=independent_native(root,v,native_cache)
        scored.append(dict(index=v['index'],UID=v['UID'],group=v['group'],q0_index=q0,path=v['path'],status=v['status'],process=path,reward=score,terminal_recovery=v.get('recovery_curve',[None])[-1],PLIF=v.get('PLIF'),axes=v.get('axes'),PB=v.get('PB'),native_new_connecting_reward_IDs=sum(z['count'] for z in v.get('geometry_raw',{}).values()) if path else None,
            native_whole_summary={k:{name:x.get(name) for name in ['status','count','reference_count','new','persistent','resolved','sum_severity','new_sum_severity']} for k,x in native['categories'].items()} if native else None,native_whole_identity_file=str(Path(v['evaluation_folder'])/'native_whole_comparison.json') if native else None,
            Pm_diagnostic=v['supplement'].get('raw_Pm'),sparse_interpolation=v['supplement'].get('interpolation'),Pm_not_in_reward=True,ligand_jump_scope_attribution=attribution))
    groups=[];pair_counts=collections.Counter();comparisons=[]
    for i in range(40):
        rr=[v for v in scored if v['index']==i];assert len(rr)==4 and [v['group'] for v in rr]==[0,1,2,3]
        group=dict(index=i,UID=rr[0]['UID'],q0_index=q0,advantages={},returns={},spread={})
        for scheme in ['A','B']:
            values=[v['reward']['R'+scheme] for v in rr];advantages=rloo(values);group['returns'][scheme]=values;group['advantages'][scheme]=advantages;group['spread'][scheme]=max(values)-min(values)
            for v,a in zip(rr,advantages):v.setdefault('LOO',{})[scheme]=a
        groups.append(group)
        if all(v['ligand_jump_scope_attribution'] is not None for v in rr):
            group['ligand_jump_scope_LOO_delta']={}
            for scheme in ['A','B']:
                previous=rloo([v['ligand_jump_scope_attribution']['R'+scheme+'_protein_only'] for v in rr]);group['ligand_jump_scope_LOO_delta'][scheme]=[v['LOO'][scheme]-a for v,a in zip(rr,previous)]
        for a,b in itertools.combinations(rr,2):
            if a['process'] is None or b['process'] is None:pair_counts['contains_generated_invalid']+=1;continue
            cls='both_S2' if a['terminal_recovery']['S2'] and b['terminal_recovery']['S2'] else 'both_failed' if not a['terminal_recovery']['S2'] and not b['terminal_recovery']['S2'] else 'cross_S2';pair_counts[cls]+=1
            comparisons.append(dict(index=i,a=a['group'],b=b['group'],stratum=cls,dA=a['reward']['RA']-b['reward']['RA'],dB=a['reward']['RB']-b['reward']['RB'],dpose_A=a['terminal_recovery']['pose_rmsd_A']-b['terminal_recovery']['pose_rmsd_A'],dBB_A=a['terminal_recovery']['BB_R5_A']-b['terminal_recovery']['BB_R5_A'],dchi_deg=a['terminal_recovery']['chi_R5_resmacro_deg']-b['terminal_recovery']['chi_R5_resmacro_deg'],dF1=a['PLIF']['F1']-b['PLIF']['F1'],dnative_connecting=a['native_new_connecting_reward_IDs']-b['native_new_connecting_reward_IDs'],dnative_whole_new_by_category={k:a['native_whole_summary'][k]['new']-b['native_whole_summary'][k]['new'] if a['native_whole_summary'][k]['status']==b['native_whole_summary'][k]['status']=='MEASURED' else None for k in a['native_whole_summary']},dprocess={k:a['process']['costs'][k]-b['process']['costs'][k] for k in [*RISK_KEYS,'Pc_joint']}))
    H=None
    if all(v is not None for v in paths):H=budget_step({k:[[p['costs'][k] for p,v in zip(paths,rows) if v['index']==i] for i in range(40)] for k in RISK_KEYS},cfg['budgets'],cfg['budget_excess_baseline'],cfg['lambdas'])
    stress={}
    for value in [0.,4.]:
        samples=[rewards(v['axes'],v['recovery_curve'][-1]['S2'],path=p['costs'],budgets=cfg['budgets'],lambdas=dict.fromkeys(RISK_KEYS,value),constant_risk_axes=v['proved_constant_risk_axes']) for v,p in zip(rows,paths) if p is not None]
        stress[str(value)]=dict(scope='Predeclared multiplier boundary arithmetic, not selection or extra training arm',n=len(samples),EB_min=min((v['EB'] for v in samples),default=None),EB_max=max((v['EB'] for v in samples),default=None),uncompressed_u_max=max((v['EB_uncompressed'] for v in samples),default=None),near_cap_90pct=sum(v['EB']>=.9*.75 for v in samples))
    output=dict(status='FIXED_CANDIDATE_SHARED_RETURN_ANALYSIS_COMPLETE',q0=q0,n=160,groups=groups,rows=scored,within_group_pairs=comparisons,pair_strata=dict(pair_counts),budget_H=H,budget_H_undefined_if_any_generated_invalid=H is None,lambda_boundary_diagnostics=stress,
        formula_version=cfg['formula']['version'],source_SHA256=hashes,NN_calls=0,backwards=0,optimizer_steps=0,no_training_winner=True,not_independent_UID_validation=True,
        actual_supplementary_O_calls=sum(v['supplement'].get('O_calls',0) for v in rows),interpolation_failures=sum(s['status']!='RECONSTRUCTED' for v in rows for interval in v['supplement'].get('interpolation') or [] for s in interval['samples']))
    write(root/f'R3_returns_q0_{q0}.json',output);print(json.dumps(dict(event='SHARED_RETURNS_ANALYZED',q0=q0,n=160,groups=40,strata=dict(pair_counts),budget_H=H)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--q0',type=int,required=True,choices=[0,1]);a=p.parse_args();sys.path[:0]=[str(a.root/'source'),str(a.root/'source/scripts'),str(a.root)];main(a.root,a.q0)
