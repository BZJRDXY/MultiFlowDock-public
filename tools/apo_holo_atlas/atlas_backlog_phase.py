"""One task-local Atlas phase with its established writer lock and cost receipt."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--name',required=True);p.add_argument('--cores',required=True);p.add_argument('--native-count',type=int,default=0);p.add_argument('--cpu-cap',type=int,required=True);p.add_argument('--wall-cap',type=int,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    cores={int(x) for x in a.cores.split(',')};assert cores and len(cores)<=7 and cores<=set(range(240,247));os.sched_setaffinity(0,cores)
    a.work.mkdir(exist_ok=True);ledger=a.work/'phase_costs';ledger.mkdir(exist_ok=True);receipt=ledger/(a.name+'.json');assert not receipt.exists()
    locks=[a.root/'work/backlog_recovery_20261020_2225/task.lock',a.work/'task.lock'];handles=[]
    for path in locks:
        f=path.open('a+b');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
    costs=[json.loads(f.read_text()) for f in ledger.glob('*.json')];reserve=1800
    used_cpu=reserve+sum(c['cpu_seconds'] for c in costs);used_wall=reserve+sum(c['wall_seconds'] for c in costs);used_native=sum(c['native_replays_reserved'] for c in costs)
    assert used_cpu+a.cpu_cap<=115200 and used_wall+a.wall_cap<=28800 and used_native+a.native_count<=5000
    marker=a.root/'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested';assert marker.is_file();before=hashlib.sha256(marker.read_bytes()).hexdigest()
    command=a.command[1:] if a.command and a.command[0]=='--' else a.command;assert command and command[0]==sys.executable
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='')
    def limit():resource.setrlimit(resource.RLIMIT_CPU,(a.cpu_cap,a.cpu_cap+1))
    start=time.monotonic();self0=time.process_time();child0=resource.getrusage(resource.RUSAGE_CHILDREN);exitcode=None;error=None
    try:
        with (a.work/(a.name+'.stdout.log')).open('xb') as out,(a.work/(a.name+'.stderr.log')).open('xb') as err:
            exitcode=subprocess.run(command,stdout=out,stderr=err,env=environment,preexec_fn=limit,timeout=a.wall_cap).returncode
    except Exception as exc:error=type(exc).__name__+':'+str(exc)
    child=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=time.process_time()-self0+child.ru_utime+child.ru_stime-child0.ru_utime-child0.ru_stime
    assert hashlib.sha256(marker.read_bytes()).hexdigest()==before
    report=dict(phase=a.name,command=command,parent_pid=os.getpid(),cores=sorted(cores),native_replays_reserved=a.native_count,cpu_seconds=cpu,wall_seconds=time.monotonic()-start,peak_child_rss_bytes=child.ru_maxrss*1024,exit_code=exitcode,error=error,production_stop_sha256=before,prior_budget_cpu_seconds=used_cpu,prior_budget_active_wall_seconds=used_wall,scope='October23 Atlas CPU240–246 only, apart from current RL247/248/250–255; established task.lock held throughout.1800seconds overhead reserve counted once; prior phases not reset.')
    with receipt.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report),flush=True)
    for f in handles:f.close()
    if exitcode!=0 or error:raise SystemExit(exitcode if exitcode else 1)


if __name__=='__main__':main()
