"""Matched-gauge ligand/protein diagnostics on an existing Dynamic terminal bank.

References are used only after scoring. Primary selection/oracle use the same
common-core gauge as training; fixed-apo measurements are separate diagnostics.
"""
import argparse,json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
import torch
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.complex_quality import complex_scorer_kwargs,complex_quality_labels,candidate_geometry_diagnostics
from multiflowdock.data_v2.pose_quality import quality_labels
from multiflowdock.dynamic_v2.evaluation import ligand_automorphism_permutations
from evaluate_dynamic_v2_fixed_subset import _load_bound_canonical_ligand
from score_terminal_complex_quality import load_scorer,read_prior,report
from train_terminal_pose_quality import write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','manifest','real-bank','output'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--samples',type=int,default=20);ap.add_argument('--device',default='cuda:0')
    a=ap.parse_args()
    if not 1<=a.samples<=20:raise ValueError('BANK_SAMPLE_BUDGET')
    device=torch.device(a.device);model,c=load_scorer(a.checkpoint,device)
    data=json.loads(a.manifest.read_text());root=data['real_bank_root']
    inputs=StrictPTV2Loader(root,profile=BuildProfile.INPUT_ONLY)
    targets=StrictPTV2Loader(root,profile=BuildProfile.GENERATOR_TRAINING)
    aid=json.loads((a.real_bank/'eval_F070_live_part0/run_config.json').read_text())['aidocking_root']
    records=[]
    unavailable={'POSE_CORE_MAPPING_INCOMPLETE','POSE_COMMON_CORE_TOO_SMALL','POSE_CANDIDATE_CORE_INCOMPLETE',
                 'POSE_CORE_TOO_SMALL','POSE_CORE_DEGENERATE'}
    with torch.no_grad():
        for index in range(a.samples):
            sample=inputs.load_index(index)
            if sample.targets is not None:raise ValueError('SCORER_TARGET_VISIBILITY')
            static,roi=read_prior(sample,c['config'],device)
            paths=sorted(a.real_bank.glob(f'eval_F070_live_part*/sample_{index:03d}/candidate_*/prediction.pt'))
            if len(paths)!=10:raise ValueError(f'BANK_COUNT:{index}:{len(paths)}')
            scored=[]
            for path in paths:
                pred=torch.load(path,map_location='cpu',weights_only=True)
                if pred['sample_uid']!=sample.meta['sample_uid']:raise ValueError('BANK_UID_MISMATCH')
                lig,protein=pred['final_lig_atom_pos'],pred['final_prot_atom_pos']
                valid=pred.get('final_prot_atom_valid',torch.isfinite(protein).all(-1))
                out=model(static,**complex_scorer_kwargs(sample.inputs,lig,protein,valid,roi,device))
                prediction=report(out)
                prediction['geometry']=candidate_geometry_diagnostics(sample.inputs,lig,protein,valid)
                # Keep label-free per-DOF predictions for subsequent reference
                # scoring, not just means over residues with little motion.
                protein_predictions=dict(bb_logits=out['backbone_logits'].cpu(),chi=out['chi_error_fraction'].cpu())
                scored.append((path,lig,protein,valid,prediction,protein_predictions))
            # Label construction cannot alter forward, crop, fixed ROI or scores.
            reference=targets.load_index(index)
            perms,truncated=ligand_automorphism_permutations(_load_bound_canonical_ligand(reference,aid))
            if truncated:raise ValueError('BANK_SYMMETRY_TRUNCATED')
            for path,lig,protein,valid,prediction,protein_predictions in scored:
                try:
                    label=complex_quality_labels(sample.inputs,reference.targets,lig,protein,valid,perms,roi.cpu())
                    core_rmsd=label['rmsd'];status='available';protein_label=label['protein_summary']
                    accuracy={}
                    chi_res=torch.as_tensor(sample.inputs['prot_chi_res_index']).long()
                    for name,region in (('binding',roi.cpu().bool()),('global',torch.ones_like(roi.cpu(),dtype=torch.bool)),
                                        ('moving',label['backbone_initial_apo_error_a']>=1.)):
                        bm=label['backbone_mask']&region
                        cm=label['chi_mask']&((label['chi_initial_apo_error_fraction']>=.25)&label['chi_initial_apo_valid']
                            if name=='moving' else region[chi_res])
                        prob=protein_predictions['bb_logits'].softmax(-1)[:,:3].sum(-1)
                        accuracy[name]=dict(backbone_n=int(bm.sum()),chi_n=int(cm.sum()),
                            backbone_bin_accuracy=float((protein_predictions['bb_logits'][bm].argmax(-1)==label['backbone_bin'][bm]).float().mean()) if bm.any() else None,
                            backbone_under2_brier=float((prob[bm]-(label['backbone_error_a'][bm]<2).float()).square().mean()) if bm.any() else None,
                            chi_fraction_mae=float((protein_predictions['chi'][cm]-label['chi_error_fraction'][cm]).abs().mean()) if cm.any() else None)
                        accuracy[name]['predicted_bb_error_a']=float((protein_predictions['bb_logits'][bm].softmax(-1)
                            @torch.tensor([.25,.75,1.5,3.,6.,10.])).mean()) if bm.any() else None
                        accuracy[name]['measured_bb_error_a']=float(label['backbone_error_a'][bm].mean()) if bm.any() else None
                        accuracy[name]['predicted_chi_error_fraction']=float(protein_predictions['chi'][cm].mean()) if cm.any() else None
                        accuracy[name]['measured_chi_error_fraction']=float(label['chi_error_fraction'][cm].mean()) if cm.any() else None
                except ValueError as error:
                    if str(error) not in unavailable:raise
                    core_rmsd=None;status=str(error);protein_label=None;accuracy=None
                fixed=quality_labels(sample.inputs,reference.targets,lig,protein,valid,perms,fit_mode='fixed_apo_gauge')
                records.append(dict(sample=index,path=str(path),prediction=prediction,core_fit_rmsd=core_rmsd,
                    core_fit_status=status,measured_protein=protein_label,protein_prediction_metrics=accuracy,
                    fixed_apo_rmsd=fixed['rmsd']))
            print('[EVALUATED]',index,flush=True)
    def selection(key):
        selected=[max((r for r in records if r['sample']==i),key=lambda r:r['prediction'][key]) for i in range(a.samples)]
        evaluable=[r for r in selected if r['core_fit_rmsd'] is not None]
        return dict(requested=a.samples,evaluable=len(evaluable),under2=sum(r['core_fit_rmsd']<2 for r in evaluable),
            selected=[dict(sample=r['sample'],path=r['path'],core_fit_rmsd=r['core_fit_rmsd'],
                           measured_protein=r['measured_protein']) for r in selected])
    oracle=[]
    for i in range(a.samples):
        pool=[r for r in records if r['sample']==i and r['core_fit_rmsd'] is not None]
        oracle.append(min((r['core_fit_rmsd'] for r in pool),default=None))
    from scipy.stats import spearmanr
    correlations={}
    for region in ('binding','global','moving'):
        correlations[region]={}
        for quantity in ('bb_error_a','chi_error_fraction'):
            within=[]
            for index in range(a.samples):
                items=[r['protein_prediction_metrics'][region] for r in records if r['sample']==index
                       and r['protein_prediction_metrics'] is not None]
                pairs=[(v['predicted_'+quantity],v['measured_'+quantity]) for v in items
                       if v['predicted_'+quantity] is not None and v['measured_'+quantity] is not None]
                predicted=[p for p,t in pairs];measured=[t for p,t in pairs]
                coefficient=float(spearmanr(predicted,measured).statistic) if len(pairs)>=3 and len(set(predicted))>1 and len(set(measured))>1 else None
                within.append(dict(sample=index,n=len(pairs),spearman=coefficient))
            valid=[v['spearman'] for v in within if v['spearman'] is not None]
            correlations[region][quantity]=dict(within_sample=within,evaluable=len(valid),
                mean_spearman=sum(valid)/len(valid) if valid else None)
    value=dict(step=c['step'],epoch=c['epoch'],primary_gauge='apo_dense_common_core',candidates=len(records),
        scope='training_exposed_PT20_mechanism_diagnostic_not_independent_benchmark',
        ligand_only_readout=selection('pose_score'),joint_readout=selection('joint_score'),
        oracle_evaluable=sum(v is not None for v in oracle),oracle_under2=sum(v<2 for v in oracle if v is not None),
        protein_error_correlations=correlations,records=records)
    a.output.parent.mkdir(parents=True,exist_ok=True);write_json(a.output,value)
    print('[EVAL_COMPLETE]',a.output,flush=True)


if __name__=='__main__':main()
