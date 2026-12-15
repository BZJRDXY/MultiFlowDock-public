"""One final aggregation of the frozen 4800 existing method/evaluation receipts."""
from pathlib import Path
import collections
import fcntl
import json
import math
import os
import re
import gzip
import statistics
import time


def dump(p,v):
    q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2,allow_nan=False,default=str));q.replace(p)


def mean(values):
    v=[float(x) for x in values if isinstance(x,(int,float)) and math.isfinite(x)];return statistics.mean(v) if v else None


def main(root,output_suffix='',use_current=False):
    import numpy as np
    import torch
    jobs=json.loads((root/'jobs.json').read_text());population=json.loads((root/'population.json').read_text());candidates={x['name']:x for x in population['candidates']}
    panels={};rawlookup={}
    from full_fourtools_evaluation import MODEL_DIRS
    for model,folder in MODEL_DIRS.items():
        rows=json.loads((folder/'goal_panel.json').read_text())['rows'];panels[model]=rows
        for r in rows:rawlookup[(model,r['index'],r['q0'],r['group'],r['noise'])]=r
    records=[];context_cache={};raw_SC_cache={}
    def raw_SC(candidate):
        name=candidate['name']
        if name in raw_SC_cache:return raw_SC_cache[name]
        from full_fourtools_evaluation import MODEL_DIRS
        folder=MODEL_DIRS[candidate['model']]
        import sys
        sys.path[:0]=[str(folder),str(folder/'source'),str(folder/'source/scripts')]
        from reward_qualification_measurements import Measurements
        from multiflowdock.dynamic_v2.evaluation import _proper_kabsch
        path=candidate['context_evaluation_only']
        if path not in context_cache:
            ctx=torch.load(path,map_location='cpu',weights_only=False);context_cache[path]=(ctx,Measurements(ctx))
        ctx,m=context_cache[path];raw=np.load(root/'inputs'/name/'raw_arrays.npz');p=torch.as_tensor(raw['protein']).float();core=ctx['core'];rot,_=_proper_kabsch(p[core],ctx['p'][core]);pf=(p-p[core].mean(0))@rot.T+ctx['p'][core].mean(0);values=[]
        for rid,ids in m.sidechain.items():
            choices=[ids]
            for group in m.swaps:
                perm={i:i for i in ids}
                for a,b in group:
                    if a in perm and b in perm:perm[a]=b;perm[b]=a
                choices.append([perm[i] for i in ids])
            values.append(min(float((pf[ids]-ctx['p'][other]).square().sum(-1).mean().sqrt()) for other in choices))
        raw_SC_cache[name]=mean(values);return raw_SC_cache[name]
    for job in jobs:
        task=root/'tasks'/str(job['id']);current=json.loads((task/'current.json').read_text()) if use_current and (task/'current.json').exists() else {};done_path=Path(current.get('done_receipt',str(task/'done.json')));evaluation_path=Path(current.get('evaluation_receipt',str(task/'evaluation_done.json')))
        if not done_path.resolve().is_relative_to(task.resolve()) or not evaluation_path.resolve().is_relative_to(task.resolve()):raise ValueError('CURRENT_RECEIPT_OUTSIDE_TASK')
        done=json.loads(done_path.read_text());evaluation=json.loads(evaluation_path.read_text());candidate=candidates[job['candidate']];key=(job['model'],job['index'],candidate['q0'],candidate['group'],candidate['noise']);raw=rawlookup[key]
        result=json.loads(Path(done['result']).read_text()) if done.get('result') else {}
        if job['method']=='HADDOCK3' and not result.get('native_selector') and result.get('export_source'):
            native=Path(result['export_source'])
            if native.exists():
                text=gzip.open(native,'rt').read(12000) if native.suffix=='.gz' else native.read_text()[:12000]
                match=re.search(r'REMARK HADDOCK score:\s*([-+0-9.eE]+)',text)
                if match:result['native_selector']=dict(value=float(match.group(1)),higher_is_better=False,name='actual HADDOCK score from native emref header',source=str(native))
        stage=next((s for s in evaluation.get('stages',[]) if s['stage']=='optimized'),{})
        valid=done['status']=='OPTIMIZED' and stage.get('status')=='MEASURED_COORDINATES' and stage.get('eligible_complete_complex_success') is True
        recovery=stage.get('recovery',{}) if valid else {}
        pb=stage.get('PB',{});plif=stage.get('PLIF',{})
        record=dict(job_id=job['id'],model=job['model'],method=job['method'],index=job['index'],UID=candidate['UID'],candidate=job['candidate'],q0=candidate['q0'],group=candidate['group'],noise=candidate['noise'],population='random320' if candidate['noise'] else 'zero80',method_status=done['status'],evaluation_status=evaluation['status'],scientific_complete=valid,pose_A=recovery.get('pose_rmsd_A'),S2=recovery.get('S2') if valid else None,PB=pb.get('all_measured_physical_checks_pass') if valid else None,PLIF_F1=plif.get('f1') if valid else None,PLIF_status=plif.get('status'),BB_R5_A=recovery.get('BB_R5_A'),chi_R5_deg=recovery.get('chi_R5_resmacro_deg'),SC_R5_A=stage.get('SC_R5_A') if valid else None,BB_improvement_vs_apo_A=stage.get('bb_improvement_vs_apo_a') if valid else None,chi_improvement_vs_apo_deg=stage.get('chi_improvement_vs_apo_deg') if valid else None,whole_BB_motion_A=stage.get('registered_whole_BB_motion_A'),outside_max_A=stage.get('registered_outside_predicted_region_max_A'),native_changes=stage.get('native_changes',{}),native_selector=result.get('native_selector'),Raw=dict(pose_A=raw['metrics']['pose_A'],S2=bool(raw['metrics']['S2']),PB=raw['PB'].get('all_measured_physical_checks_pass'),BB_R5_A=raw['metrics'].get('BB_R5_A'),chi_R5_deg=raw['metrics'].get('chi_R5_deg'),PLIF_F1=raw.get('PLIF',{}).get('F1')),done_receipt=str(task/'done.json'),evaluation_receipt=str(task/'evaluation_done.json'),result_receipt=done.get('result'),source_Raw=candidate['Raw_measurement'])
        record['done_receipt']=str(done_path);record['evaluation_receipt']=str(evaluation_path)
        record['attempt_chain']=current.get('attempt_chain',[dict(done_receipt=str(task/'done.json'),evaluation_receipt=str(task/'evaluation_done.json'))])
        record['Raw']['SC_R5_A']=raw_SC(candidate)
        records.append(record)
    assert len(records)==4800
    # UID is the unit: first average q0/G observations within each UID, then
    # average UIDs. No failure-driven population renormalization is concealed.
    def metrics(rs):
        valid=[r for r in rs if r['scientific_complete']];uids=sorted({r['index'] for r in rs});by={i:[r for r in valid if r['index']==i] for i in uids}
        out=dict(requested=len(rs),UIDs=len(uids),full_output_evaluable=len(valid),status_counts=dict(collections.Counter(r['method_status'] for r in rs)),evaluation_status_counts=dict(collections.Counter(r['evaluation_status'] for r in rs)),S2_confirmed_fixed_denominator=sum(r['S2'] is True for r in valid),S2_PB_confirmed_fixed_denominator=sum(r['S2'] is True and r['PB'] is True for r in valid),Raw_S2=sum(r['Raw']['S2'] for r in rs),keep=sum(r['S2'] is True and r['Raw']['S2'] for r in valid),lost=sum(r['S2'] is False and r['Raw']['S2'] for r in valid),rescue=sum(r['S2'] is True and not r['Raw']['S2'] for r in valid),Raw_success_without_full_delivery=sum(r['Raw']['S2'] and not r['scientific_complete'] for r in rs),UID_full_K={str(i):len(by[i])==sum(r['index']==i for r in rs) for i in uids},UID_observed_counts={str(i):len(by[i]) for i in uids},no_NA_or_partial_as_zero_validity=True)
        for key in ['pose_A','BB_R5_A','chi_R5_deg','SC_R5_A','BB_improvement_vs_apo_A','chi_improvement_vs_apo_deg','PLIF_F1','whole_BB_motion_A','outside_max_A']:
            values={i:mean([r.get(key) for r in rr]) for i,rr in by.items()};out[key]=dict(UID_equal_mean=mean(list(values.values())),UIDs_observed=sum(v is not None for v in values.values()),candidate_observed=sum(r.get(key) is not None for r in valid))
        for key in ['pose_A','BB_R5_A','chi_R5_deg','SC_R5_A','PLIF_F1']:
            uid_diffs=[]
            for i,rr in by.items():
                diffs=[r[key]-r['Raw'][key] for r in rr if isinstance(r.get(key),(int,float)) and isinstance(r['Raw'].get(key),(int,float))]
                if diffs:uid_diffs.append(mean(diffs))
            ci=None
            if len(uid_diffs)>1:
                rng=np.random.default_rng(20261024);v=np.asarray(uid_diffs);boot=v[rng.integers(0,len(v),size=(2000,len(v)))].mean(1);ci=np.quantile(boot,[.025,.975]).tolist()
            out['paired_'+key+'_minus_Raw']=dict(UID_equal_mean=mean(uid_diffs),UID_median=statistics.median(uid_diffs) if uid_diffs else None,UIDs=len(uid_diffs),UID_bootstrap95=ci,bootstrap='2000 fixed-seed UID resamples after nested q0/G averaging on observed paired support; not proof of generalization',sign='lower favorable for errors; higher favorable for PLIF')
        # Native8 remain independent count panels, not a synthetic validity gate.
        for comparison in ['Raw','apo']:
            native={}
            kinds={k for r in valid for k in r['native_changes'].get(comparison,{}) if k not in ['status','reason']}
            for k in sorted(kinds):
                entries=[r['native_changes'].get(comparison,{}).get(k,{}) for r in valid];entries=[v for v in entries if isinstance(v,dict) and 'new' in v]
                native[k]=dict(observed_candidates=len(entries),new_total=sum(v['new'] for v in entries),persistent_total=sum(v['persistent'] for v in entries),repaired_total=sum(v['repaired'] for v in entries),not_independent_protein_count=True)
            out['native_vs_'+comparison]=native
        return out
    aggregate={};selectors={}
    for model in ['M0','A20','B20']:
        aggregate[model]={};selectors[model]={}
        for method in ['Vina','GNINA','RosettaLigand','HADDOCK3']:
            rs=[r for r in records if r['model']==model and r['method']==method];assert len(rs)==400
            aggregate[model][method]={pop:metrics([r for r in rs if r['population']==pop]) for pop in ['random320','zero80']}
            views={}
            for pop,n in [('random320',8),('zero80',2)]:
                allrows=[r for r in rs if r['population']==pop];selections=[]
                for i in range(40):
                    group=[r for r in allrows if r['index']==i];assert len(group)==n
                    valid=[r for r in group if r['scientific_complete']];complete=len(valid)==n
                    raworacle=min(group,key=lambda r:(r['Raw']['pose_A'],r['q0'],r['group']));fixed=raworacle
                    refined=min(valid,key=lambda r:(r['pose_A'],r['q0'],r['group'])) if valid else None
                    scored=[r for r in valid if r['native_selector'] and math.isfinite(float(r['native_selector']['value']))]
                    top=None
                    if scored:
                        top=min(scored,key=lambda r:((-1 if r['native_selector']['higher_is_better'] else 1)*r['native_selector']['value'],r['q0'],r['group']))
                    candidate0=next(r for r in group if r['q0']==0 and r['group']==0) if pop=='random320' else next(r for r in group if r['q0']==0)
                    compact=lambda r:None if r is None else {k:r.get(k) for k in ['candidate','q0','group','scientific_complete','pose_A','S2','PB','BB_R5_A','chi_R5_deg','SC_R5_A','PLIF_F1','native_changes','native_selector','Raw','done_receipt','evaluation_receipt']}
                    selections.append(dict(index=i,requested_K=n,evaluable_K=len(valid),complete_K=complete,refined_oracle=compact(refined),refined_oracle_claim='fullK' if complete else 'observed_full_output_lower_bound_only; no unrefinedRaw mixed',fixed_Raw_oracle_identity_after=compact(fixed),scoreTop1=compact(top),scoreTop1_available_K=len(scored),candidate0=compact(candidate0)))
                view=dict(UIDs=40,K=n,complete_refined_K_UIDs=sum(z['complete_K'] for z in selections),confirmed_observed_oracle_S2=sum(z['refined_oracle'] is not None and z['refined_oracle']['S2'] is True for z in selections),fullK_oracle_S2=sum(z['complete_K'] and z['refined_oracle']['S2'] is True for z in selections),scoreTop1_observed_S2=sum(z['scoreTop1'] is not None and z['scoreTop1']['S2'] is True for z in selections),candidate0_observed_S2=sum(z['candidate0']['S2'] is True for z in selections),fixed_Raw_oracle_after_S2=sum(z['fixed_Raw_oracle_identity_after']['S2'] is True for z in selections),rows=selections,whole_candidate_metrics_never_spliced=True,software_energy_not_compared_across_methods=True)
                views[pop]=view
            selectors[model][method]=views
    summary=dict(status='ALL4800_FINAL_RECEIPTS_AGGREGATED_NO_NEW_NATIVE_RUN',n_candidates=1200,n_combinations=4800,models=['M0','A20','B20'],method_status_counts=dict(collections.Counter(r['method_status'] for r in records)),scientific_complete=sum(r['scientific_complete'] for r in records),aggregate=aggregate,selectors=selectors,UID_statistical_unit=True,Raw_path_metrics_unchanged=True,RL_HOLD_preserved=True,no_next_experiment_or_training=True,limits='Deliberately selected development40, not unseen generalization; partial/failures retain fixed denominators; valid-only continuous paired coverage is explicit; no full physical or energy guarantee',unix=time.time())
    summary['current_attempt_selection']='latest completed authorized engineering attempt; original receipts retained' if use_current else 'original attempt only'
    summary['additional_completed_attempts']=sum(max(0,len(r['attempt_chain'])-1) for r in records)
    summary['additional_attempts']=sum(1 for _ in (root/'tasks').glob('*/attempt_*/worker_launch.json'))-4800
    if use_current and (root/'recovery_efbig'/'completion.json').exists():summary['recovery_receipt']=str(root/'recovery_efbig/completion.json')
    dump(root/('final_candidate_receipts_index'+output_suffix+'.json'),records);dump(root/('final_quality_summary'+output_suffix+'.json'),summary)
    print('[FINAL_QUALITY_AGGREGATED]',summary['scientific_complete'],summary['method_status_counts'],flush=True)


def try_finalize(root):
    if (root/'final_quality_summary.json').exists():return
    if sum(1 for _ in (root/'tasks').glob('*/evaluation_done.json'))!=4800:return
    handle=(root/'final_summary.lock').open('a')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:handle.close();return
    try:
        if not (root/'final_quality_summary.json').exists():main(root)
    finally:fcntl.flock(handle,fcntl.LOCK_UN);handle.close()


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
