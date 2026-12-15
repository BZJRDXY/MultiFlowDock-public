"""Two disjoint inference workers under one GPU3 lease; no model changes.

Engineering continuation of run_trunk_multichain4246.py. The original source,
prefix results, call ledger and elapsed lease remain immutable evidence.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
from run_trunk_multichain4246 import classify_failure, put, trim_fit


def split_pending(rows, completed, rank, workers=2):
    return [r for r in rows if r['UID'] not in completed and r['index'] % workers == rank]


def compare_capture(current, old, torch):
    if current['UID'] != old['UID']:
        raise ValueError('QUALIFICATION_UID_MISMATCH')
    logits = float((current['center_logits'].float() - old['center_logits'].float()).abs().max())
    center = float((current['learned_center'] - old['learned_center']).norm())
    broad = bool(torch.equal(current['broad'], old['broad']))
    if logits > 1e-5 or center > 1e-4 or not broad:
        raise RuntimeError(f'PARALLEL_FORWARD_MISMATCH:{logits}:{center}:{broad}')
    return dict(UID=current['UID'], logits_max_delta=logits, center_delta_A=center, Broad_exact=broad)


def read_records(run, rows, records=None):
    records = {} if records is None else records
    for row in rows:
        if row['UID'] in records:
            continue
        p = run/'results'/f'{row["index"]:04d}.json'
        if p.exists():
            r = json.loads(p.read_text())
            if r['UID'] != row['UID']:
                raise ValueError('RESULT_UID_MISMATCH')
            records[row['UID']] = r
    return records


def worker(args):
    run = args.run; work = args.revision/f'worker{args.worker}'
    os.fstat(args.lease_fd)  # Parent-held GPU EX lease must survive child exec.
    signature = args.checkpoint.stat()
    sys.path[:0] = [str(args.source/'tools'), str(args.source), str(args.source/'scripts')]
    from pro_trunk_gpu3_runtime import GPU_UUID
    os.environ.update(CUDA_VISIBLE_DEVICES=GPU_UUID, TRUNK_AUDIT_GPU='3', TRUNK_AUDIT_SOURCE=str(args.source))
    import torch
    import run_trunk_utility_audit as engine
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA_INITIALIZED_BEFORE_UUID_RESTORE')
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    from trunk_fit_metrics import add_fit_metrics
    rows = json.loads((run/'panel.json').read_text())['rows']
    before = json.loads((args.revision/'before.json').read_text())
    assigned = split_pending(rows, set(before['completed_UIDs']), args.worker)
    stopped = False
    def stop(*unused):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    class Audit(engine.Audit):
        qualification = True
        def tick(self, kind):
            if stopped or (run/'stop.request').exists() or (args.revision/'stop.request').exists():
                raise InterruptedError('ENGINEERING_STOP_REQUESTED')
            budget = json.loads((args.revision/'budget.json').read_text())
            if before['GPU_seconds'] + time.time() - budget['started_unix'] >= 14400:
                raise TimeoutError('CUMULATIVE4H_GPU_BUDGET')
            import psutil
            if psutil.virtual_memory().available < 96*2**30:
                raise RuntimeError('MEMORY_HEADROOM')
            key = 'qualification' if kind == 'base' and self.qualification else kind
            limits = dict(base=len(assigned), qualification=1, loading=1)
            if key not in limits or self.ledger[key] >= limits[key]:
                raise RuntimeError('CALL_LIMIT_'+key)
            self.ledger[key] += 1; put(work/'calls.json', self.ledger)
    a = Audit(work, 'parallel'); a.ckpt = args.checkpoint
    a.ckpt_sha = json.loads((run/'recipe.json').read_text())['checkpoint_SHA256']
    a.ledger = dict(base=0, loading=0, qualification=0, invariance=0, gradient=0, readout=0)
    original_scores = engine.scores
    def scores(output, sample, device, center):
        result = original_scores(output, sample, device, center)
        try:
            result['fit'] = trim_fit(add_fit_metrics(output, sample, device, a.cfg, result))
            result['fit_status'] = 'MEASURED'
        except Exception as error:
            if 'NONFINITE' in str(error).upper():
                raise
            result['fit_status'] = 'REFERENCE_OR_FIT_SCORING_GAP'
            result['fit_error'] = type(error).__name__+':'+str(error)
        return result
    engine.scores = scores
    try:
        # Qualification writes only to this worker's private output folder.
        row = rows[args.worker]
        engine.predict(a, row)
        cap = torch.load(work/'predictions'/f'{row["index"]:04d}.pt', map_location='cpu', weights_only=False)
        old = torch.load(run/'predictions'/f'{row["index"]:04d}.pt', map_location='cpu', weights_only=False)
        gate = compare_capture(cap, old, torch)
        put(work/'qualification.json', dict(status='PASS', **gate))
        while not (args.revision/'start_main.json').exists():
            if stopped or (args.revision/'stop.request').exists():
                raise InterruptedError('QUALIFICATION_PEER_OR_PARENT_STOP')
            time.sleep(.1)
        # Only destinations change. Model/input/metrics remain identical.
        a.out = run; a.qualification = False; consecutive = 0
        for row in assigned:
            path = run/'results'/f'{row["index"]:04d}.json'
            pred = run/'predictions'/f'{row["index"]:04d}.pt'
            if path.exists() or pred.exists():
                raise RuntimeError('DISJOINT_ASSIGNMENT_ALREADY_EXISTS')
            calls_before = a.ledger['base']
            try:
                result = engine.predict(a, row); consecutive = 0
            except (InterruptedError, TimeoutError):
                raise
            except Exception as error:
                if str(error).startswith(('MEMORY_HEADROOM', 'CALL_LIMIT_')):
                    raise
                result = dict(index=row['index'], UID=row['UID'], id=row['id'],
                    status=classify_failure(error, pred.exists()),
                    error=type(error).__name__+':'+str(error),
                    scientific_Trunk_attempts=a.ledger['base']-calls_before,
                    has_saved_prediction=pred.exists(), Dynamic_forwards=0, optimizer_updates=0)
                (run/'errors'/f'{row["index"]:04d}.txt').write_text(traceback.format_exc())
                a.center_kwargs = None; gc.collect(); torch.cuda.empty_cache()
                if not pred.exists():
                    consecutive += 1
                if consecutive >= 5:
                    raise RuntimeError('FIVE_CONSECUTIVE_FORWARD_GAPS') from error
            put(path, result)
            put(work/'state.json', dict(status='RUNNING', last_index=row['index'], last_id=row['id'],
                calls=a.ledger, unix=time.time(), pid=os.getpid()))
        put(work/'completion.json', dict(status='SHARD_COMPLETE', assigned=len(assigned),
            calls=a.ledger, CPU_seconds=time.process_time(), pid=os.getpid()))
    except BaseException:
        put(work/'failure.json', dict(error=traceback.format_exc(), calls=a.ledger, pid=os.getpid()))
        raise
    finally:
        if a.hook_handle:
            a.hook_handle.remove()
        a.model = None; a.center_kwargs = None; a.il.clear(); a.tl.clear()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache(); torch.cuda.synchronize()
        after = args.checkpoint.stat()
        if (signature.st_ino, signature.st_size, signature.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError('PINNED_CHECKPOINT_CHANGED')


def coordinate(args):
    import resource
    from pro_trunk_gpu3_runtime import GPU_UUID, lease
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    run = args.run; revision = args.revision
    recipe=json.loads((run/'recipe.json').read_text())
    if str(args.source.resolve())!=recipe['source'] or str(args.checkpoint.resolve())!=recipe['checkpoint']:
        raise ValueError('UNCHANGED_MODEL_SOURCE_AND_CHECKPOINT_REQUIRED')
    revision.mkdir(exist_ok=False)
    rows = json.loads((run/'panel.json').read_text())['rows']; records = read_records(run, rows)
    calls = json.loads((run/'calls.json').read_text())
    used = json.loads((run/'control/usage.json').read_text())['GPU_seconds']
    if used >= 14400 or calls['base'] != len(records) or len(records) == 4246:
        raise ValueError('PREFIX_BUDGET_OR_FORWARD_RECORD_COUNT_NOT_SAFE')
    if any(not (run/'predictions'/f'{r["index"]:04d}.pt').exists() for r in records.values()):
        raise ValueError('PREFIX_CAPTURE_GAP')
    put(revision/'before.json', dict(completed_UIDs=list(records), counts=dict(Counter(r['status'] for r in records.values())),
        calls=calls, GPU_seconds=used, unix=time.time()))
    put(revision/'recipe.json', dict(change='two disjoint workers under single inherited GPU3 EX lease',
        workers=2, scientific_total_unchanged=4246, engineering_replay_additional=2,
        materialization_total_limit=calls['loading']+2, cumulative_GPU_seconds_limit=14400,
        unchanged=['weights','INPUT_ONLY','BF16','routing','targets','metrics','UID population'],
        parent_recipe=str(run/'recipe.json'), original_source_preserved=True))
    children=[]; logs=[]; started=None; stopped=False
    def stop(*unused):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    def reap_children():
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:
            try:p.wait(timeout=120)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    try:
        with lease(run, cpu_count=4, gpus=(3,)) as allocation, ExitStack() as cleanup:
            cleanup.callback(reap_children)  # Children exit BEFORE lease unlocks.
            started=time.time();put(revision/'budget.json',dict(started_unix=started))
            put(revision/'resources.json',allocation)
            for rank in range(2):
                work=revision/f'worker{rank}'; work.mkdir()
                for name in ('recipe.json','panel.json'):
                    (work/name).symlink_to(run/name)
                for name in ('predictions','deep_cache'):
                    (work/name).mkdir()
                log=(work/'worker.log').open('x');logs.append(log)
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--run',str(run),
                    '--revision',str(revision),'--source',str(args.source),'--checkpoint',str(args.checkpoint),
                    '--worker',str(rank),'--lease-fd',str(allocation['GPU_fds'][0])]
                cpu=allocation['CPUs'][rank*2:rank*2+2]
                p=subprocess.Popen(['/usr/bin/taskset','-c',','.join(map(str,cpu)),*cmd],
                    stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(allocation['GPU_fds']))
                children.append(p)
            put(revision/'launch.json',dict(parent_pid=os.getpid(),workers=[p.pid for p in children],unix=time.time()))
            while True:
                elapsed=used+time.time()-started
                if stopped or (run/'stop.request').exists() or elapsed>=14400:
                    raise InterruptedError('STOP_OR_CUMULATIVE_GPU_BUDGET')
                if any(p.poll() not in (None,0) for p in children):
                    raise RuntimeError('PARALLEL_WORKER_FAILED')
                if not (revision/'start_main.json').exists() and all((revision/f'worker{i}/qualification.json').exists() for i in range(2)):
                    put(revision/'start_main.json',dict(status='BOTH_WORKERS_FORWARD_EQUIVALENCE_PASS',unix=time.time()))
                records=read_records(run,rows,records);counts=Counter(r['status'] for r in records.values())
                total=dict(calls)
                for rank in range(2):
                    p=revision/f'worker{rank}/calls.json'
                    if p.exists():
                        for k,v in json.loads(p.read_text()).items():total[k]=total.get(k,0)+v
                put(run/'control/state.json',dict(status='RUNNING_PARALLEL2',completed=len(records),total=4246,
                    counts=dict(counts),calls=total,GPU_seconds=elapsed,pid=os.getpid(),workers=[p.pid for p in children],unix=time.time()))
                put(run/'control/usage.json',dict(GPU_seconds=elapsed,source=str(revision/'resources.json')))
                if all(p.poll()==0 for p in children):
                    if len(records)!=4246 or total['base']!=4246:
                        raise RuntimeError('FINAL_POPULATION_OR_CALLS_NOT4246')
                    put(run/'control/completion.json',dict(status='ALL4246_INFERENCE_RECORDS_COMPLETE_ANALYSIS_PENDING',n=4246,
                        counts=dict(counts),calls=total,GPU_seconds=elapsed,Dynamic_forwards=0,optimizer_updates=0,
                        engineering_revision=str(revision),child_exit_codes=[p.returncode for p in children],unix=time.time()))
                    break
                time.sleep(3)
            put(revision/'completion.json',dict(status='CHILDREN_EXITED',child_exit_codes=[p.returncode for p in children],
                CPU_seconds_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime))
    except BaseException:
        put(revision/'failure.json',dict(error=traceback.format_exc(),unix=time.time()))
        raise
    finally:
        reap_children()
        for log in logs:log.close()
        if started is not None:put(run/'control/usage.json',dict(GPU_seconds=used+time.time()-started,source=str(revision/'resources.json')))
    put(run/'control/state.json',dict(status='INFERENCE_STOPPED_GPU_RELEASED_ANALYSIS_PENDING',n=4246,
        counts=dict(counts),unix=time.time()))


def main():
    p=argparse.ArgumentParser()
    for name in ('run','revision','source','checkpoint'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--worker',type=int,choices=(0,1));p.add_argument('--lease-fd',type=int)
    args=p.parse_args()
    if args.worker is None:coordinate(args)
    else:worker(args)


if __name__=='__main__':main()
