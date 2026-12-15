"""Independent bounded GPU012 supervisor; no dependence on a chat heartbeat."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


def put(path,value):
    temp=path.with_suffix(path.suffix+'.pending')
    temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--soft-stop',required=True);p.add_argument('--hard-stop',required=True)
    p.add_argument('--corrections',action='store_true')
    a=p.parse_args();soft=datetime.fromisoformat(a.soft_stop);hard=datetime.fromisoformat(a.hard_stop)
    if soft.tzinfo is None or hard.tzinfo is None or not datetime.now(hard.tzinfo)<soft<hard:
        raise ValueError('INVALID_DIAGNOSTIC_DEADLINE')
    lock=(a.root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    tasks=[dict(name='epoch1',gpu=0,epoch=1),dict(name='epoch5',gpu=1,epoch=5),dict(name='parent',gpu=2,epoch=0,gradients=True)]
    if a.corrections:tasks=[dict(name=arm,gpu=gpu,arm=arm) for gpu,arm in enumerate(('control','protected','joint'))]
    children=[]
    for task in tasks:
        script='test_trunk_global_corrections.py' if a.corrections else 'diagnose_trunk_global_information_flow.py'
        cmd=[sys.executable,'-u',str(a.source/'tools'/script),
            '--root',str(a.root),'--source',str(a.source),'--gpu',str(task['gpu'])]
        cmd+=['--arm',task['arm']] if a.corrections else ['--epoch',str(task['epoch'])]
        if task.get('gradients'):cmd.append('--gradients')
        with (a.root/(task['name']+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=a.source,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1'))
        children.append((child,dict(task,pid=child.pid,command=cmd)))
    jobs=dict(controller=os.getpid(),children=[v for _,v in children],soft_stop=soft.isoformat(),
        hard_stop=hard.isoformat(),scope='only_owned_diagnostic_groups_GPU012',formal_updates=0)
    put(a.root/'jobs.json',jobs)
    soft_sent=hard_sent=False
    while True:
        now=datetime.now(hard.tzinfo);statuses={v['name']:child.poll() for child,v in children}
        if all(rc is not None for rc in statuses.values()):break
        if (now>=soft or stopped) and not soft_sent:
            for child,_ in children:
                if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
            soft_sent=True
        if now>=hard and not hard_sent:
            for child,_ in children:
                if child.poll() is None:os.killpg(child.pid,signal.SIGKILL)
            hard_sent=True
        put(a.root/'controller_state.json',dict(jobs,status='RUNNING',returncodes=statuses,
            time=now.isoformat(),soft_sent=soft_sent,hard_sent=hard_sent))
        time.sleep(2)
    put(a.root/'controller_completion.json',dict(jobs,status='COMPLETE' if all(x==0 for x in statuses.values()) else 'FAILED_OR_DEADLINE_STOP',
        returncodes=statuses,finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        soft_sent=soft_sent,hard_sent=hard_sent,formal_updates=0))


if __name__=='__main__':main()
