"""Wait for the user-requested natural stop, then publish existing assets only."""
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    root,work=args.root,args.work
    stop_request=json.loads((work/'stop_request_receipt.json').read_text())
    parent=Path(stop_request['active'][0]['run'])
    control=root/'production/first4000_20261013_0230/continuation_control'
    marker=control/'stop_after_current_batch.requested'
    old_cont=stop_request['control_before']['continuation_pid']
    with source_lock(work/'delivery_entry.lock'):
        while True:
            if not marker.exists():raise RuntimeError('User stop marker removed; do not assume permission to continue')
            ready,proof=parent_ready(parent)
            proc=Path('/proc')/str(old_cont)/'cmdline'
            old_running=proc.exists() and 'continue_production.py' in proc.read_bytes().decode(errors='replace')
            live=[]
            for path in (root/'production').glob('*/status.json'):
                state=json.loads(path.read_text());q=Path('/proc')/str(state['controller_pid'])/'cmdline'
                if q.exists() and 'run_production_queue.py' in q.read_bytes().decode(errors='replace'):
                    live.append(dict(run=str(path.parent),pid=state['controller_pid']))
            if any(r['run']!=str(parent) for r in live):raise RuntimeError('A different production controller exists after stop request; preserve marker and audit')
            with (control/'continuation.lock').open('rb') as stream:
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(stream,fcntl.LOCK_UN);released=True
                except BlockingIOError:released=False
            accepted=json.loads((control/'status.json').read_text()).get('state')=='STOP_AFTER_CURRENT_BATCH'
            if ready and not old_running and not live and released and accepted:break
            publish_json(work/'delivery_entry_status.json',dict(state='WAITING_USER_REQUESTED_NATURAL_STOP',updated_at=stamp(),pid=os.getpid(),parent_gate=proof,continuation_running=old_running,continuation_lock_released=released,stop_accepted_in_control_status=accepted,live_controllers=live))
            time.sleep(30)
        runs=[]
        for path in sorted((root/'production').glob('*/execution_config.json')):
            config=json.loads(path.read_text())
            if config['started_at']>json.loads((parent/'execution_config.json').read_text())['started_at']:
                raise RuntimeError('A production run was started after the designated final batch')
            runs.append(str(path.parent.relative_to(root)))
        publish_json(work/'natural_stop_verified.json',dict(verified_at=stamp(),designated_last_run=str(parent),parent_gate=proof,old_continuation_pid=old_cont,continuation_exited=True,all_production_controllers_exited=True,continuation_lock_released=True,stop_accepted_in_control_status=True,stop_marker_preserved=str(marker),no_later_production_run=True,frozen_production_runs=runs,scope='Existing production stopped; this entry only studies and publishes existing assets. Never removes marker or resumes production.'))
        code=Path(__file__).resolve().parent
        command=[sys.executable,str(code/'publish_verified_collection_view.py'),'--root',str(root),
            '--recovery',str(root/'recovery/source_query_local_20261013_1620'),
            '--verified-recovery',str(root/'recovery/ahoj_percent100_3som_20261013_1745/verified_reference_recovery.json'),
            '--verified-recovery',str(root/'recovery/graph_algorithm_probe20_20261013_2135/verified_graph_probe.json'),
            '--completed-runs-only','--delivery-output',str(args.output),'--output',str(args.output/'verified_collection_view.json')]
        publish_json(work/'delivery_entry_status.json',dict(state='PUBLISHING_FROZEN_EXISTING_ASSET_REFERENCES',updated_at=stamp(),pid=os.getpid()))
        with (work/'reference_export.log').open('xb') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        publish_json(work/'delivery_entry_status.json',dict(state='STUDYING_DECLARED_RELATIONS_AND_REPRESENTATIVES',updated_at=stamp(),pid=os.getpid()))
        with (work/'relation_study.log').open('xb') as log:
            subprocess.run([sys.executable,str(code/'study_stopped_relations.py'),'--root',str(root),'--release',str(args.output),'--work',str(work)],stdout=log,stderr=subprocess.STDOUT,check=True)
        publish_json(work/'delivery_entry_status.json',dict(state='EXISTING_ASSET_DELIVERY_COMPLETE_PRODUCTION_REMAINS_STOPPED',updated_at=stamp(),pid=os.getpid(),release=str(args.output),stop_marker_preserved=marker.exists()))


if __name__=='__main__':main()
