"""Reserve one natural handoff, verify cached semantics, then resume32/prefetch2."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from acquire_sources import publish_json, source_lock, stamp
from continue_production import parent_ready


def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--old-continuation-pid',type=int,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--new-recipe',type=Path,required=True)
    p.add_argument('--post-semantic-probe',type=Path,
                   help='Optional bounded read-only probe executable; shares the same reserved engineering CPU slot')
    p.add_argument('--probe-selection',type=Path)
    p.add_argument('--probe-output',type=Path)
    args=p.parse_args()
    with source_lock(args.control/'prefetch2_handoff.lock'):
        fixture=read(args.work/'fixture/fixture_validation.json')
        if not fixture['proceed_to_semantic_validation']:raise RuntimeError('Fixture gate not passed')
        failures=(args.work/'failure_tests/result.log').read_text()
        if not failures.rstrip().endswith('OK'):raise RuntimeError('Failure-budget gate not passed')
        stop=args.control/'stop_after_current_batch.requested'
        if not stop.exists():raise RuntimeError('Natural handoff reservation missing')
        while True:
            state=read(args.parent/'status.json')
            # Only when no more than31 formal microbatches remain can one
            # engineering CPU worker fit inside the total32-worker budget.
            if state['remaining_batches']<=31 and len(state['active'])<=31:break
            publish_json(args.work/'handoff_status.json',dict(state='WAITING_CAPACITY_WITHIN32',updated_at=stamp(),
                pid=os.getpid(),parent=str(args.parent),remaining_batches=state['remaining_batches']))
            time.sleep(30)
        semantic_error=None
        try:
            chosen=[]
            selection=read(args.root/'work/scaling_recovery_20261013_1550/benchmark/selection.json')['batches']
            candidates=[]
            for item in selection:
                manifest=read(args.root/item['manifest'])['candidates']; old=read(args.root/item['assessment'])['records']
                for c,r in zip(manifest,old):candidates.append((c,r))
            for source in ('PLINDER','AHoJ-DB'):
                for status in ('可收录','候选待确认','明确不符合'):
                    found=next(((c,r) for c,r in candidates if c['source']==source and r['collection_status']==status and c['candidate_id'] not in {c['candidate_id'] for c,_ in chosen}),None)
                    if found:chosen.append(found)
            for item in candidates:
                if len(chosen)==8:break
                if item[0]['candidate_id'] not in {c['candidate_id'] for c,_ in chosen}:chosen.append(item)
            if len(chosen)!=8:raise ValueError('Expected eight fixed cached semantic representatives')
            publish_json(args.work/'semantic_selection.json',dict(candidates=[c for c,_ in chosen],baseline=[r for _,r in chosen],
                scope='Existing cached source/collection categories; no new formal requests'))
            semantic=[]
            keys=('candidate_id','coordinate_status','observed_coordinate_set','graph_status','relation_support','site_occupancy_status',
                  'collection_status','definite_problems','chemical_review_signals','site_mapping_evidence')
            for prefetch in (1,2):
                out=args.work/f'semantic_prefetch{prefetch}';manifest=args.work/f'semantic_manifest{prefetch}.json'
                publish_json(manifest,dict(candidates=[c for c,_ in chosen]))
                commands=[['extract_pilot.py','--root',str(args.root),'--manifest',str(manifest),'--output-dir',str(out),
                    '--prefetch-workers',str(prefetch),'--snapshot-plan',str(args.root/'work/pilot_new_snapshot_plan_merged_20261012.json'),
                    '--view-pool',str(args.root/'structures/shared_views_collection_v2')],
                    ['audit_pilot.py','--root',str(args.root),'--pilot',str(out),'--output',str(out/'coordinate_audit.json')],
                    ['review_pilot_relations.py','--root',str(args.root),'--pilot',str(out),'--baseline',str(out),'--output',str(out/'assessment')]]
                for i,command in enumerate(commands):
                    publish_json(args.work/'handoff_status.json',dict(state='SEMANTIC_TEST_ONE_CPU_WORKER',updated_at=stamp(),pid=os.getpid(),prefetch=prefetch,stage=command[0]))
                    log=args.work/f'semantic_prefetch{prefetch}_{i}.log'
                    with log.open('xb') as stream:subprocess.run([sys.executable,str(args.new_recipe/command[0])]+command[1:],stdout=stream,stderr=subprocess.STDOUT,check=True)
                    if '[DOWNLOAD]' in log.read_text(errors='replace'):raise RuntimeError('Cached semantics unexpectedly requested an asset download')
                current=read(out/'assessment/assessment.json')['records']
                for (_,old),new in zip(chosen,current):
                    if any(old.get(k)!=new.get(k) for k in keys):raise RuntimeError('Scientific decision changed: '+new['candidate_id'])
                    a=args.root/old['original_directory'];b=args.root/new['original_directory']
                    for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','environment.cif','residue_mapping.tsv','ligand_bound.sdf'):
                        pa,pb=a/name,b/name
                        if pa.exists()!=pb.exists() or pa.exists() and pa.read_bytes()!=pb.read_bytes():raise RuntimeError('Native asset changed: '+name)
                semantic.append(dict(prefetch_workers=prefetch,requests=8,native_assets_and_decisions_equal=8,new_downloads=0))
            publish_json(args.work/'semantic_validation.json',dict(completed_at=stamp(),results=semantic,passed=True,formal_population_increase=0))

        except Exception as exc:
            semantic_error=type(exc).__name__+':'+str(exc)
            publish_json(args.work/'semantic_failure.json',dict(failed_at=stamp(),error=semantic_error,decision='Preserve evidence and keep original prefetch1 at the natural handoff'))
        if args.post_semantic_probe and not semantic_error:
            if not args.probe_selection or not args.probe_output:
                raise ValueError('A bounded probe requires its frozen selection and new output directory')
            publish_json(args.work/'handoff_status.json',dict(state='BOUNDED_GRAPH_PROBE_ONE_CPU_WORKER',
                updated_at=stamp(),pid=os.getpid(),requests=20))
            try:
                with (args.work/'post_semantic_probe.log').open('xb') as log:
                    subprocess.run([sys.executable,str(args.post_semantic_probe),'--root',str(args.root),
                        '--selection',str(args.probe_selection),'--output',str(args.probe_output)],
                        stdout=log,stderr=subprocess.STDOUT,check=True)
            except Exception as exc:
                publish_json(args.work/'post_semantic_probe_failure.json',dict(failed_at=stamp(),
                    error=type(exc).__name__+':'+str(exc),decision='Keep failed probe evidence and original scientific labels; production handoff may continue after the passed prefetch semantics'))
        while True:
            ready,proof=parent_ready(args.parent)
            proc=Path('/proc')/str(args.old_continuation_pid)/'cmdline'
            old_running=proc.exists() and 'continue_production.py' in proc.read_bytes().decode(errors='replace')
            with (args.control/'continuation.lock').open('rb') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_UN);released=True
                except BlockingIOError:released=False
            if ready and not old_running and released:break
            publish_json(args.work/'handoff_status.json',dict(state='WAITING_NATURAL_COMPLETION_AND_OLD_EXIT',updated_at=stamp(),pid=os.getpid(),parent_gate=proof,old_running=old_running,continuation_lock_released=released))
            time.sleep(30)
        stop.rename(args.control/'stop_after_current_batch.handled_prefetch2_20261013_2020')
        selected_recipe=Path(read(args.parent/'execution_config.json')['code']) if semantic_error else args.new_recipe
        selected_prefetch='1' if semantic_error else '2'
        next_run=args.root/('production/batch4000_keep_prefetch1_20261013_2020' if semantic_error else 'production/batch4000_prefetch2_20261013_2020')
        command=[sys.executable,'-u',str(selected_recipe/'continue_production.py'),'--root',str(args.root),'--parent-run',str(args.parent),
            '--next-run',str(next_run),'--control-dir',str(args.control),'--workers','32','--prefetch-workers',selected_prefetch,'--network-slots','4']
        log=args.work/'new_continuation.log'
        with log.open('xb') as stream:child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,cwd=selected_recipe,start_new_session=True,stdin=subprocess.DEVNULL)
        publish_json(args.work/'handoff_complete.json',dict(completed_at=stamp(),parent_gate=proof,old_continuation_exited=True,
            continuation_lock_released=True,new_continuation_pid=child.pid,command=command,recipe=str(selected_recipe),prefetch_workers=int(selected_prefetch),semantic_error=semantic_error,
            semantic_validation=str(args.work/'semantic_validation.json'),fixture_validation=str(args.work/'fixture/fixture_validation.json')))
        publish_json(args.work/'handoff_status.json',dict(state='NEW_CONTINUATION_LAUNCHED',updated_at=stamp(),pid=os.getpid(),new_continuation_pid=child.pid))


if __name__=='__main__':main()

