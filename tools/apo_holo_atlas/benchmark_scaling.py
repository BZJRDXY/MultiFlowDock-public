"""Interleaved 8/16/32 cached full-microbatch comparison after verified drain."""
import argparse
import collections
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from acquire_sources import publish_json, stamp
from benchmark_production_workers import tree_rss
from continue_production import parent_ready


def read(p):
    return json.loads(p.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--parent-run', type=Path, required=True)
    p.add_argument('--eligible', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    control = args.root/'production/first4000_20261013_0230/continuation_control'
    while True:
        ready, proof = parent_ready(args.parent_run)
        chain = read(control/'status.json')
        pid = chain.get('pid', chain.get('continuation_pid'))
        if ready and chain['state']=='STOP_AFTER_CURRENT_BATCH' and not Path('/proc',str(pid),'cmdline').exists():
            break
        publish_json(args.output/'status.json',dict(state='WAITING_SAFE_PRODUCTION_DRAIN',updated_at=stamp(),parent_gate=proof))
        time.sleep(5)
    publish_json(args.output/'pause_verified.json', dict(verified_at=stamp(),parent_gate=proof,continuation=chain,
        scope='Original bounded production completed all receipts; controller exited and lock released. Continuation exited. Production remains paused throughout benchmark.'))
    eligible = read(args.eligible)
    buckets = collections.defaultdict(list)
    for row in eligible:
        scale = 'large' if row['max_holo_bytes']>=2**20 else 'small'
        buckets[(row['source'],tuple(row['holo_entries']),row['accepted']>0,scale)].append(row)
    selected = []
    for source in ('PLINDER','AHoJ-DB'):
        source_buckets = [sorted(v,key=lambda x:x['max_holo_bytes'],reverse=True) for k,v in sorted(buckets.items()) if k[0]==source]
        for i in range(32):
            nonempty = [b for b in source_buckets if b]
            if not nonempty: raise ValueError('Insufficient cached ten-record batches')
            selected.append(nonempty[i%len(nonempty)].pop(0))
    # Alternate sources for identical frozen order in all six trials.
    selected = [x for pair in zip(selected[:32],selected[32:]) for x in pair]
    publish_json(args.output/'selection.json',dict(batches=selected,total_batches=64,total_requests=640,
        scope='Two sources; round robin by existing holo entry, acceptance and view size; ten original candidates per microbatch; all observed-coordinate and complete/partial graph inputs cached'))
    results=[]
    counts=collections.Counter()
    keys=('candidate_id','coordinate_status','observed_coordinate_set','graph_status','relation_support','site_occupancy_status','collection_status','definite_problems','chemical_review_signals','site_mapping_evidence')
    for workers in (8,32,16,16,32,8):
        counts[workers]+=1
        run=args.output/f'workers_{workers}_repeat_{counts[workers]}'
        (run/'queue').mkdir(parents=True)
        batches=[]
        baseline={}
        for i,entry in enumerate(selected):
            manifest=read(args.root/entry['manifest'])
            name=f'cached-{i:03d}'
            dest=run/'queue'/(name+'.json');publish_json(dest,manifest)
            batches.append(dict(name=name,source=entry['source'],count=10,manifest=str(dest)))
            baseline[name]=read(args.root/entry['assessment'])['records']
        publish_json(run/'queue_inventory.json',dict(request_count=640,batches=batches,engineering_only=True))
        command=[sys.executable,'-u',str(Path(__file__).with_name('run_production_queue.py')),'--root',str(args.root),
                 '--run',str(run),'--workers',str(workers),'--prefetch-workers','1','--network-slots','4']
        before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.monotonic();peak=0;maxload=0
        with (run/'controller.log').open('xb') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            publish_json(args.output/'status.json',dict(state='BENCHMARK_RUNNING',updated_at=stamp(),workers=workers,repeat=counts[workers],controller_pid=child.pid,run=str(run)))
            while child.poll() is None:
                peak=max(peak,tree_rss(child.pid));maxload=max(maxload,os.getloadavg()[0]);time.sleep(1)
        wall=time.monotonic()-start;after=resource.getrusage(resource.RUSAGE_CHILDREN)
        if child.returncode:raise RuntimeError('Benchmark controller exit '+str(child.returncode))
        state=read(run/'status.json')
        if state['failed_batches'] or state['accounted_requests']!=640:raise RuntimeError('Incomplete benchmark')
        equal=0
        for item in batches:
            result=read(run/'batches'/item['name']/'collection_assessment/assessment.json')['records']
            for old,new in zip(baseline[item['name']],result):
                if any(old.get(k)!=new.get(k) for k in keys):raise RuntimeError('Assessment mismatch '+new['candidate_id'])
                a=args.root/old['original_directory'];b=args.root/new['original_directory']
                for file in ('holo_protein.cif','apo_protein.cif','ligand_observed.cif','environment.cif','residue_mapping.tsv','ligand_bound.sdf'):
                    pa,pb=a/file,b/file
                    if pa.exists()!=pb.exists():raise RuntimeError('Presence mismatch '+file)
                    if pa.exists() and pa.stat().st_ino!=pb.stat().st_ino and pa.read_bytes()!=pb.read_bytes():raise RuntimeError('Bytes mismatch '+file)
                equal+=1
        downloads=errors=0
        for path in (run/'logs').glob('*'):
            text=path.read_text(errors='replace');downloads+=text.count('[DOWNLOAD]');errors+=text.count('[RETRY]')
        if downloads:raise RuntimeError('Cached benchmark unexpectedly downloaded an asset')
        cpu=(after.ru_utime-before.ru_utime)+(after.ru_stime-before.ru_stime)
        row=dict(workers=workers,repeat=counts[workers],wall_seconds=wall,requests=640,requests_per_minute=38400/wall,
            process_tree_cpu_seconds=cpu,actual_average_cpu_cores=cpu/wall,sampled_peak_tree_rss_bytes=peak,max_host_load1=maxload,
            physical_input_blocks=after.ru_inblock-before.ru_inblock,physical_output_blocks=after.ru_oublock-before.ru_oublock,
            new_downloads=downloads,network_retries=errors,failed_batches=state['failed_batches'],semantic_and_asset_equal_records=equal,
            collection_counts=state['collection_counts'],observed_coordinate_sets=state['observed_coordinate_sets'],sdf_complete=state['sdf_complete'],completed_at=stamp())
        results.append(row);publish_json(args.output/'benchmark.json',dict(engineering_only=True,results=results,trial_order=[8,32,16,16,32,8],network_slots=4,blas_threads=1))
        print(json.dumps(row,ensure_ascii=False),flush=True)
    means={w:sum(x['requests_per_minute'] for x in results if x['workers']==w)/2 for w in (8,16,32)}
    best=max(means,key=means.get)
    # Prefer the smaller concurrency within five percent of measured best throughput.
    selected_worker=min(w for w in (8,16,32) if means[w]>=0.95*means[best])
    publish_json(args.output/'recommendation.json',dict(completed_at=stamp(),means_requests_per_minute=means,selected_workers=selected_worker,
        rule='Smallest tested concurrency within 5% of best mean measured throughput, all trials zero failures and exact asset/decision equivalence',
        scope='Cached representative workloads; four network slots unchanged, uncached download throughput may differ'))
    publish_json(args.output/'status.json',dict(state='BENCHMARK_COMPLETE_PRODUCTION_STILL_PAUSED',updated_at=stamp(),selected_workers=selected_worker))


if __name__=='__main__':
    main()
