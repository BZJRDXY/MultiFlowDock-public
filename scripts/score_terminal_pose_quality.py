"""Score one completed candidate immediately; INPUT_ONLY, no reference labels."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
import torch
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.pose_quality import scorer_kwargs
from multiflowdock.models.terminal_pose_quality import TerminalPoseQualityScorer,PoseQualityConfig,SCHEMA
from evaluate_static_trunk_dynamic_init import load_model,frozen_item
from evaluate_static_gate12_u8_decision import prepare_batch,static_kwargs


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--pt-root',type=Path,required=True)
    ap.add_argument('--sample-index',type=int,required=True)
    ap.add_argument('--prediction',type=Path,required=True)
    ap.add_argument('--device',default='cpu')
    a=ap.parse_args();device=torch.device(a.device)
    c=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if c['schema']!=SCHEMA:raise ValueError('POSE_SCORER_COMPONENT_SCHEMA')
    config=c['config']
    if sha(config['trunk_checkpoint'])!=config['trunk_sha256']:raise ValueError('POSE_STATIC_COMPONENT_CHANGED')
    sample=StrictPTV2Loader(a.pt_root,profile=BuildProfile.INPUT_ONLY).load_index(a.sample_index)
    pred=torch.load(a.prediction,map_location='cpu',weights_only=True)
    if pred.get('sample_uid')!=sample.meta['sample_uid']:raise ValueError('POSE_CANDIDATE_MAPPING_UID_MISMATCH')
    item=frozen_item(sample);trunk,cfg=load_model(config['trunk_checkpoint'],device,item)
    scorer=TerminalPoseQualityScorer(PoseQualityConfig(**config['cfg'])).to(device).eval()
    scorer.load_state_dict(c['model'],strict=True)
    with torch.no_grad():
        static=trunk(**static_kwargs(prepare_batch(item,device),device,cfg))
        protein=pred['final_prot_atom_pos']
        valid=pred.get('final_prot_atom_valid',torch.ones(len(protein),dtype=torch.bool))
        out=scorer(static,**scorer_kwargs(sample.inputs,pred['final_lig_atom_pos'],protein,valid,device))
    print(json.dumps(dict(pose_score=float(out['pose_score']),
        rmsd_bin_probability=out['rmsd_bin_logits'].softmax(-1).tolist()[0],
        interface_quality=float(out['interface_quality']),checkpoint_step=c['step'],
        semantics='uncalibrated_predicted_pose_quality_not_affinity_or_oracle'),indent=2))


if __name__=='__main__':main()
