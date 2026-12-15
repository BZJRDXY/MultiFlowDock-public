"""Merge every expected evaluation row, retaining failures in the denominator."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from static_center_comparison import paired_summary


def flatten(obj,prefix=''):
    out={}
    for k,v in obj.items():
        name=f'{prefix}.{k}' if prefix else k
        if isinstance(v,dict): out.update(flatten(v,name))
        elif isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v): out[name]=v
    return out


def summarize(rows):
    success=[r for r in rows if r['status']=='SUCCESS']
    values={}
    for r in success:
        for key,value in flatten(r['metrics']).items(): values.setdefault(key,[]).append(value)
    metrics={}
    for key,v in values.items():
        v=sorted(v)
        metrics[key]={'n':len(v),'mean':statistics.fmean(v),'median':statistics.median(v),
                      'p90':v[min(len(v)-1,math.ceil(.9*len(v))-1)]}
    hits=sum(bool(r['metrics']['dcc_le4a']) for r in success)
    learned = [r['metrics'] for r in success if 'learned_center' in r['metrics']]
    learned_summary = {'n': len(learned),
        'improved_n': sum(m['learned_center']['centroid_a'] < m['center_to_centroid_a']-1e-4 for m in learned),
        'worsened_n': sum(m['learned_center']['centroid_a'] > m['center_to_centroid_a']+1e-4 for m in learned),
        'thresholds': {str(t): {
            'old_success_n': sum(m['center_to_centroid_a'] <= t for m in learned),
            'new_success_n': sum(m['learned_center']['centroid_a'] <= t for m in learned),
            'lost_n': sum(m['center_to_centroid_a'] <= t < m['learned_center']['centroid_a'] for m in learned),
            'rescued_n': sum(m['learned_center']['centroid_a'] <= t < m['center_to_centroid_a'] for m in learned)
        } for t in (4, 6, 8)}}
    return {'center_comparison':paired_summary(rows), 'learned_center_comparison': learned_summary,
        'expected_n':len(rows),'evaluated_n':len(success),'failed_n':len(rows)-len(success),
        'failure_stages':dict(Counter(r.get('failure_stage','UNKNOWN') for r in rows if r['status']!='SUCCESS')),
        'dcc_le4a_all_expected':hits/len(rows) if rows else None,
        'dcc_le4a_evaluable':hits/len(success) if success else None,'metrics':metrics,
        'worst_centers':[{'source':r['source'],'sample_id':r['sample_id'],
            'center_error_a':r['metrics']['center_to_centroid_a']} for r in sorted(success,
                key=lambda r:r['metrics']['center_to_centroid_a'],reverse=True)[:20]]}


def merge(directory,sources):
    rows=[]; missing=[]; index=0
    for source in sources['sources']:
        manifest=json.loads((Path(source['root'])/'root_manifest.json').read_text(encoding='utf-8'))
        if len(manifest['samples'])!=source['count']: raise ValueError('SOURCE_COUNT_CHANGED')
        for local,sample in enumerate(manifest['samples']):
            path=directory/'results'/f'{index:06d}.json'
            expected={'source':source['source'],'index':local,'sample_uid':sample['sample_uid'],'sample_id':sample['raw_sample_id']}
            index+=1
            if not path.exists():
                missing.append(expected)
                rows.append(dict(expected,status='FAILED',failure_stage='MISSING_RESULT'))
                continue
            row=json.loads(path.read_text(encoding='utf-8'))
            if any(row.get(k)!=v for k,v in expected.items()): raise ValueError(f'RESULT_IDENTITY_MISMATCH:{path}')
            if row.get('status') not in ('SUCCESS','FAILED'): raise ValueError(f'BAD_STATUS:{path}')
            rows.append(row)
    if index!=sources['total']: raise ValueError('TOTAL_COUNT_MISMATCH')
    summary=summarize(rows)
    summary['complete']=not missing
    summary['by_source']={s['source']:summarize([r for r in rows if r['source']==s['source']]) for s in sources['sources']}
    summary['limitations']=['Receptor chains were selected using holo contacts; not full-receptor blind docking.',
        'Center comparison is development diagnostics on already inspected targets; fixed 8A smoothing is not a denoiser capture radius. q0 metrics remain the original Broad initialization.',
        'Training overlap is unverified; this is a capability evaluation.',
        'q0 geometry uses standalone Dynamic defaults; no denoising or hidden-context coupling was run.',
        'DCC-style distance is computed here; the P2Rank model was not run.',
        'Distance branch aggregates use different supports; compare *_on_sparse_pairs for matched changes.']
    (directory/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (directory/'failures.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows if r['status']!='SUCCESS'),encoding='utf-8')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True); p.add_argument('--sources',type=Path,required=True)
    a=p.parse_args(); s=merge(a.output_dir,json.loads(a.sources.read_text(encoding='utf-8')))
    print(json.dumps({k:s[k] for k in ('expected_n','evaluated_n','failed_n','complete')},indent=2))
    raise SystemExit(0 if s['complete'] and not s['failed_n'] else 2)
