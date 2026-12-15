"""Capture frozen predictions for eight existing evaluation cases; no new routing."""
import argparse
import json
from pathlib import Path
import shutil
import traceback
import torch
from evaluate_static_trunk_dynamic_init import (
    StrictPTV2Loader, BuildProfile, frozen_item, load_model, prepare_batch,
    static_kwargs, autocast_context, write_json, scalar_stats,
)

CASES = {'6qxa','6dql','6uim','6uii','6d5w','8b8h','6g9f','6k2n'}


def prediction_payload(output, sample):
    names = ('broad_res_mask','global_route_logits_res','global_distance_bin_centers',
             'route_logits_res','local_pocket_logits_res','final_pocket_logits_res','pocket_logits_res',
             'workspace8_stage','pairformer_stats','global_distogram_stats','recycle_stats')
    payload = {}
    for name, value in vars(output).items():
        if name in names or 'distance_logits' in name or 'edge_' in name or 'workspace8' in name:
            payload[name] = value.detach().cpu() if torch.is_tensor(value) else scalar_stats(value)
    graph = sample.artifacts['input_graph']
    payload['prot_res_pos'] = graph['prot_res_pos'].detach().cpu()
    payload['prot_res_ids'] = graph['prot_res_ids']
    for name in ('prot_res_chain','prot_res_resseq','prot_res_icode'):
        if name in graph:
            value=graph[name]
            payload[name]=value.detach().cpu() if torch.is_tensor(value) else value
    payload['packed_res_index']=torch.arange(len(graph['prot_res_ids']))
    payload['c_broad']=payload['prot_res_pos'][payload['broad_res_mask'].bool()].mean(0)
    return payload


def collect_structures(source_root, sample_id, destination):
    """Follow the producer's source list, never guess an unrelated raw structure."""
    summary_path = Path(source_root).parent/'full_build_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    listing = Path(summary['source_samples'])
    rows = [json.loads(line) for line in listing.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows = [r for r in rows if r['target_pdb_id'].lower() == sample_id.lower()]
    if len(rows) != 1: raise ValueError('SOURCE_STRUCTURE_NOT_UNIQUE')
    src = Path(rows[0]['sample_dir'])
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('apo_protein.cif','holo_protein.cif','holo_ligand.sdf','pair.json'):
        shutil.copy2(src/name, destination/name)
    write_json(destination/'source.json', {'sample_dir':str(src),'source_samples':str(listing)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous-run',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world-size',type=int,default=1)
    a=p.parse_args()
    if not 0 <= a.rank < a.world_size: p.error('invalid shard')
    config=json.loads((a.previous_run/'rank_0_config.json').read_text(encoding='utf-8'))
    checkpoint=Path(config['checkpoint'])
    if (checkpoint.stat().st_size != config['checkpoint_size'] or
            checkpoint.stat().st_mtime_ns != config['checkpoint_mtime_ns']):
        raise ValueError('CHECKPOINT_CHANGED_SINCE_EVALUATION')
    rows=[json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.previous_run/'results').glob('*.json'))]
    rows=[r for r in rows if r['sample_id'].lower() in CASES]
    if len(rows)!=8 or {r['sample_id'].lower() for r in rows}!=CASES: raise ValueError('EXPECTED_EIGHT_CASES')
    sources={s['source']:s for s in config['sources']['sources']}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    write_json(a.output_dir/f'rank_{a.rank}_config.json',config)
    torch.manual_seed(config['seed'])
    device=torch.device('cuda:0'); model=cfg=None; failures=0
    for index,row in enumerate(rows):
        if index%a.world_size!=a.rank: continue
        dest=a.output_dir/f"{row['source']}_{row['sample_id']}"
        dest.mkdir(exist_ok=True)
        status=dict(row)
        try:
            source=sources[row['source']]
            loader=StrictPTV2Loader(source['root'],profile=BuildProfile.INPUT_ONLY)
            sample=loader.load_index(row['index'])
            if loader._manifest(row['index'])[1]['sample_uid']!=row['sample_uid']: raise ValueError('SAMPLE_CHANGED')
            item=frozen_item(sample)
            if model is None: model,cfg=load_model(Path(config['checkpoint']),device,item)
            with torch.no_grad(),autocast_context(device):
                output=model(**static_kwargs(prepare_batch(item,device),device,cfg))
            torch.save(prediction_payload(output,sample),dest/'prediction.pt')
            status['capture_status']='SUCCESS'
            try:
                collect_structures(source['source_root'],row['sample_id'],dest/'structures')
                status['structure_status']='COLLECTED_EXPORTED_SOURCE'
            except Exception as exc:
                status['structure_status']='MISSING'
                status['structure_error']=f'{type(exc).__name__}:{exc}'
                failures+=1
        except Exception as exc:
            traceback.print_exc(); failures+=1
            status['capture_status']='FAILED'; status['capture_error']=f'{type(exc).__name__}:{exc}'
        write_json(dest/'result.json',status)
        print('[INIT_CASE]',row['sample_id'],status['capture_status'],status.get('structure_status','NOT_RUN'),flush=True)
    return 2 if failures else 0


if __name__=='__main__': raise SystemExit(main())
