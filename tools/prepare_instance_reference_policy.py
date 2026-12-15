"""Build loss-only policies from explicit reviewed maps, never auto-promote risk.

Ordinary/unresolved cases keep original targets. INPUT validation does not
rebuild PT, open TARGET or change the blind forward. This command is CPU-only.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]


def build_policy(row,inputs,review):
    from multiflowdock.train.static_instance_policy import PROTOCOL,original_entry,validate_input_policy,ORIGINAL_ONLY
    policy={k:v for k,v in review.items() if k!='chain_maps'}
    if review.get('sample_uid') != row['UID'] or review.get('build_uid') != row['build_uid']:
        raise ValueError('AUDITED_UID_OR_BUILD_MISSING_OR_STALE')
    policy.update(protocol=PROTOCOL)
    n=len(inputs['prot_res_pos'])
    if review.get('status') in ORIGINAL_ONLY and review.get('chain_maps'):
        raise ValueError('UNRESOLVED_POLICY_MUST_NOT_SUPPLY_ACTIVE_CHAIN_MAPS')
    if review.get('status') not in ORIGINAL_ONLY:
        if 'references' in review and 'chain_maps' in review:
            raise ValueError('CHOOSE_EXPLICIT_RESIDUE_MAPS_OR_CHAIN_MAPS_NOT_BOTH')
        if 'chain_maps' in review:
            chains=list(map(str,inputs['prot_res_chain']));names=set(chains)
            keys=[(c,int(s),str(ic)) for c,s,ic in zip(chains,inputs['prot_res_resseq'],inputs['prot_res_icode'])]
            lookup={key:i for i,key in enumerate(keys)}
            if len(lookup)!=n:raise ValueError('DUPLICATE_RESIDUE_IDENTITIES')
            entries=[original_entry(n)]
            for index,mapping in enumerate(review['chain_maps'],1):
                if set(mapping)!=names or set(mapping.values())!=names:
                    raise ValueError('MAP_MUST_COVER_WHOLE_RECEPTOR_CHAINS_INCLUDING_FIXED_CHAINS')
                try:p=[lookup[(mapping[c],s,ic)] for c,s,ic in keys]
                except KeyError as exc:raise ValueError('CHAIN_NUMBERING_CORRESPONDENCE_NOT_AVAILABLE') from exc
                site_ids=review.get('site_ids')
                if site_ids is None or len(site_ids)!=len(review['chain_maps'])+1:
                    raise ValueError('REVIEWED_SITE_IDS_REQUIRED')
                entries[0]['site_id']=site_ids[0]
                entries.append(dict(id='instance_'+str(index),site_id=site_ids[index],source_to_instance=p))
            policy['references']=entries
    checked=validate_input_policy(policy,inputs,row)
    return policy,dict(status=checked['status'],input_target_reads=0,diagnostics=checked['diagnostics'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--reviews',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    torch.set_num_threads(1)
    rows={r['UID']:r for r in json.loads(args.panel.read_text())['training']}
    reviews=json.loads(args.reviews.read_text())
    if not set(reviews).issubset(rows):raise ValueError('REVIEW_UID_OUTSIDE_PANEL')
    policies,checks={},{}
    for uid,review in reviews.items():
        row=rows[uid]
        sample=StrictPTV2Loader(row['root'],profile='input_only').load_index(row['input_index'])
        if sample.inputs['sample_uid']!=uid or sample.inputs['build_uid']!=row['build_uid']:
            raise ValueError('PANEL_INPUT_IDENTITY_CHANGED')
        policies[uid],checks[uid]=build_policy(row,sample.inputs,review)
    if args.output.exists():raise ValueError('OUTPUT_EXISTS_DO_NOT_OVERWRITE_REVIEW')
    args.output.mkdir(parents=True)
    (args.output/'policies.json').write_text(json.dumps(policies,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='INPUT_VALIDATED',policies=len(policies),TARGET_reads=0,NN_calls=0,updates=0)))


if __name__=='__main__':main()
