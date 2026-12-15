#!/usr/bin/env python3
"""Prepare only the samples in a verified export list for AIDocking V2."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from multiflowdock.data_v2.experimental_pairs import prepare_pair


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--target-id',action='append',default=[])
    p.add_argument('--limit',type=int,default=0,help='Bounded smoke: evenly spaced targets after sorting; zero means all')
    args=p.parse_args()
    rows=[json.loads(s) for s in args.samples.read_text(encoding='utf-8').splitlines() if s.strip()]
    ids=[r['target_pdb_id'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('DUPLICATE_TARGET')
    if set(args.target_id)-set(ids):raise ValueError('REQUESTED_TARGET_MISSING')
    rows=[r for r in rows if not args.target_id or r['target_pdb_id'] in args.target_id]
    if args.limit<0:raise ValueError('NEGATIVE_LIMIT')
    rows=sorted(rows,key=lambda r:r['target_pdb_id'])
    if args.limit and len(rows)>args.limit:
        rows=[rows[i*(len(rows)-1)//max(1,args.limit-1)] for i in range(args.limit)]
    args.output_dir.mkdir(parents=True,exist_ok=False)
    good=0
    with (args.output_dir/'results.jsonl').open('w',encoding='utf-8') as stream:
        for row in rows:
            target=row['target_pdb_id']
            if Path(target).name!=target or target in {'.','..'}:raise ValueError('UNSAFE_TARGET_ID')
            dest=args.output_dir/'samples'/target
            try:
                result=prepare_pair(row['sample_dir'],dest)
                result.update(target_pdb_id=target,sample_dir=str(dest.resolve()));good+=1
            except Exception as exc:
                if dest.exists():
                    failed=args.output_dir/'failed'/target;failed.parent.mkdir(exist_ok=True)
                    dest.rename(failed)
                result=dict(target_pdb_id=target,status='FAILED',error=f'{type(exc).__name__}:{exc}')
            stream.write(json.dumps(result)+'\n');stream.flush()
            print(f'[PREPARE] {target} {result["status"]}',flush=True)
    print(f'[SUMMARY] selected={len(rows)} prepared={good} failed={len(rows)-good}',flush=True)
    if good!=len(rows) or not rows:
        raise SystemExit(2)


if __name__=='__main__':main()
