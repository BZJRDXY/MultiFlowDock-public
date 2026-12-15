"""Score a completed complex using INPUT_ONLY; no reference or oracle choice."""
import argparse, json, sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
import torch
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.complex_quality import complex_scorer_kwargs,candidate_geometry_diagnostics
from multiflowdock.models.terminal_complex_quality import TerminalComplexQualityScorer,ComplexQualityConfig,SCHEMA
from multiflowdock.models.terminal_pose_quality import PoseQualityConfig
from evaluate_static_trunk_dynamic_init import load_model,frozen_item
from evaluate_static_gate12_u8_decision import prepare_batch,static_kwargs
from score_terminal_pose_quality import sha


def load_scorer(checkpoint,device):
    c=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if c['schema']!=SCHEMA:raise ValueError('COMPLEX_SCORER_SCHEMA')
    config=c['config']
    model=TerminalComplexQualityScorer(ComplexQualityConfig(**config['cfg']),PoseQualityConfig(**config['pose_cfg']))
    model.load_state_dict(c['model'],strict=True)
    return model.to(device).eval(),c


def read_prior(sample,config,device):
    """The fixed region is always the same frozen Trunk INPUT-only Broad."""
    path=Path(config['prior_cache'])/(sample.meta['sample_uid'].split(':')[-1]+'.pt')
    if path.is_file():
        from types import SimpleNamespace
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['sample_uid']!=sample.meta['sample_uid'] or saved['trunk_sha256']!=config['trunk_sha256']:
            raise ValueError('COMPLEX_PRIOR_PROVENANCE_CHANGED')
        return SimpleNamespace(s_lig=saved['s_lig'].to(device),s_res=saved['s_res'].to(device)),saved['broad_res_mask']
    if sha(config['trunk_checkpoint'])!=config['trunk_sha256']:raise ValueError('COMPLEX_STATIC_CHANGED')
    item=frozen_item(sample);trunk,cfg=load_model(config['trunk_checkpoint'],device,item)
    trunk.eval();trunk.requires_grad_(False)
    with torch.no_grad():
        out=trunk(**static_kwargs(prepare_batch(item,device),device,cfg))
    return out,out.broad_res_mask


def report(out):
    return dict(pose_score=float(out['pose_score']),joint_score=float(out['joint_score']),
        rmsd_bin_probability=out['rmsd_bin_logits'].softmax(-1).tolist()[0],
        interface_quality=float(out['interface_quality']),
        rank_raw=float(out['rank_raw']),rank_correction=float(out['rank_correction']),
        protein_summary={k:{name:float(value) if torch.is_tensor(value) else value
                            for name,value in values.items()} for k,values in out['protein_summary'].items()},
        semantics='uncalibrated_quality; joint_score_bounded_logit_correction_not_probability_or_affinity')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','pt-root','prediction'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--sample-index',type=int,required=True);ap.add_argument('--device',default='cpu')
    a=ap.parse_args();device=torch.device(a.device)
    model,c=load_scorer(a.checkpoint,device)
    sample=StrictPTV2Loader(a.pt_root,profile=BuildProfile.INPUT_ONLY).load_index(a.sample_index)
    if sample.targets is not None:raise ValueError('SCORER_TARGET_VISIBILITY')
    pred=torch.load(a.prediction,map_location='cpu',weights_only=True)
    if pred.get('sample_uid')!=sample.meta['sample_uid']:raise ValueError('CANDIDATE_UID_MISMATCH')
    static,region=read_prior(sample,c['config'],device)
    protein=pred['final_prot_atom_pos'];valid=pred.get('final_prot_atom_valid',torch.isfinite(protein).all(-1))
    with torch.no_grad():
        out=model(static,**complex_scorer_kwargs(sample.inputs,pred['final_lig_atom_pos'],protein,valid,region,device))
    print(json.dumps(dict(checkpoint_step=c['step'],**report(out),
        geometry=candidate_geometry_diagnostics(sample.inputs,pred['final_lig_atom_pos'],protein,valid)),
        indent=2,allow_nan=False))


if __name__=='__main__':main()
