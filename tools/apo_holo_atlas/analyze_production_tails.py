"""Bounded read-only analysis of durable Atlas microbatch completion timelines."""
import argparse
import collections
import datetime
import json
import math
from pathlib import Path

from acquire_sources import publish_json, stamp


def epoch(value):
    return datetime.datetime.fromisoformat(value).timestamp()


def tail(path, limit=16384):
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-limit))
        return stream.read(limit).decode('utf-8',errors='replace')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    checked=stamp();now=epoch(checked);runs=[]
    for run in sorted((args.root/'production').iterdir()):
        if not (run/'execution_config.json').is_file() or not (run/'status.json').is_file():
            continue
        config=json.loads((run/'execution_config.json').read_text())
        if config['workers']!=32:
            continue
        status=json.loads((run/'status.json').read_text())
        queue=json.loads((run/'queue_inventory.json').read_text())
        complete=[json.loads(path.read_text()) for path in (run/'receipts').glob('*.json')]
        complete=[r for r in complete if r['state'] in ('COMPLETE','STAGE_FAILED')]
        complete.sort(key=lambda r:r['completed_at'])
        if not complete:
            continue
        total=len(queue['batches']);finished=len(complete);done=finished==total
        start=min(epoch(r['started_at']) for r in complete)
        end=epoch(complete[-1]['completed_at']) if done else now
        def remaining_span(fraction):
            index=math.ceil(total*fraction)-1
            return end-epoch(complete[index]['completed_at']) if len(complete)>index else None
        single=(end-epoch(complete[-2]['completed_at']) if done and total>=2 else
                end-epoch(complete[-1]['completed_at']) if total-finished==1 and len(status['active'])==1 else None)
        row=dict(run=run.name,controller_pid=status['controller_pid'],total_requests=queue['request_count'],
            total_microbatches=total,completed_microbatches=finished,complete=done,
            execution_span_seconds=end-start,last_5pct_remaining_seconds=remaining_span(.95),
            last_1pct_remaining_seconds=remaining_span(.99),single_microbatch_tail_seconds=single,
            single_microbatch_tail_fraction=single/(end-start) if single is not None else None,
            failed_microbatches=sum(r['state']=='STAGE_FAILED' for r in complete),
            last_finished_batch=complete[-1]['name'],last_finished_at=complete[-1]['completed_at'],
            active=[dict(name=r['name'],child_pid=r['child_pid'],stage=r['stage'],started_at=r['started_at'],
                         last_log=r['logs'][-1]) for r in status['active']])
        runs.append(row)
    finished=[r for r in runs if r['complete']]
    aggregate=dict(completed_32worker_runs=len(finished),summed_execution_span_seconds=sum(r['execution_span_seconds'] for r in finished),
        summed_single_microbatch_tail_seconds=sum(r['single_microbatch_tail_seconds'] or 0 for r in finished),
        scope='Microbatch starts/completions only; final one task leaves31 of32 configured task slots unused. This is not measured idle CPU-core time or a throughput speedup estimate.')
    selected=sorted(runs,key=lambda r:r['single_microbatch_tail_seconds'] or 0,reverse=True)[:5]
    logs=[]
    for row in selected:
        run=args.root/'production'/row['run']
        names=[r['name'] for r in row['active']] if row['active'] else [row['last_finished_batch']]
        for name in names:
            matches=sorted((run/'logs').glob(name+'_extract_*.log'),key=lambda p:p.stat().st_mtime)
            if matches:
                path=matches[-1];text=tail(path)
                lines=[line for line in text.splitlines() if any(s in line for s in ('[DOWNLOAD]','[RETRY]','[PROGRESS]','[COMPLETE]'))]
                logs.append(dict(run=row['run'],batch=name,path=str(path.relative_to(args.root)),mtime=path.stat().st_mtime,
                    excerpt=lines[-16:],scope='Last16KiB of one selected extract log, capped16 acquisition lines; earlier history not fully scanned'))
    publish_json(args.output/'tail_timeline.json',dict(checked_at=checked,aggregate=aggregate,runs=runs))
    publish_json(args.output/'tail_log_samples.json',dict(checked_at=checked,selected_microbatches=logs))
    print(json.dumps(dict(aggregate=aggregate,worst=[{k:r[k] for k in ('run','complete','execution_span_seconds','single_microbatch_tail_seconds','single_microbatch_tail_fraction')} for r in selected]),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
