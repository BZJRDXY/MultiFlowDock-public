"""Bounded CPU subprocesses for the authorized joint postprocessing experiment.

This module changes execution protection only, not molecular coordinates.
"""
import collections
import ctypes
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import subprocess
import time

LOG_LIMIT = 32 * 1024 * 1024


def proc_stat(pid):
    try:
        data=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,state=data[0],start=int(data[19]),
                    cpu=sum(float(data[i]) for i in [11,12,13,14])/os.sysconf('SC_CLK_TCK'),
                    rss=int(data[21])*os.sysconf('SC_PAGE_SIZE'))
    except (FileNotFoundError,ProcessLookupError):
        return None


def tree_stats(pid):
    pending=[pid];seen=set();rows=[]
    while pending:
        current=pending.pop()
        if current in seen:continue
        seen.add(current);s=proc_stat(current)
        if not s:continue
        rows.append(s)
        try:
            for p in (Path('/proc')/str(current)/'task').glob('*/children'):
                try:pending.extend(int(v) for v in p.read_text().split())
                except (FileNotFoundError,ProcessLookupError):pass
        except (FileNotFoundError,ProcessLookupError):
            # A normal child exit can remove task/ between proc_stat and glob.
            # Keep its sampled row; absence here is not an input/tool failure.
            pass
    return rows


def terminate_tree(pid):
    """Include descendants which created their own process group."""
    processes=tree_stats(pid)[::-1]
    def alive(row):
        current=proc_stat(row['pid'])
        return current and current['start']==row['start'] and current['state']!='Z'
    for sig in [signal.SIGTERM,signal.SIGKILL]:
        for row in processes:
            if alive(row):
                try:os.kill(row['pid'],sig)
                except ProcessLookupError:pass
        deadline=time.monotonic()+2
        while any(alive(p) for p in processes) and time.monotonic()<deadline:time.sleep(.05)
    return [p['pid'] for p in processes if alive(p)]


def directory_bytes(folder):
    total = 0
    for base, _, files in os.walk(folder):
        for name in files:
            p = Path(base) / name
            try:
                if not p.is_symlink():
                    total += p.stat().st_size
            except FileNotFoundError:
                pass
    return total


def run_bounded(argv, cwd, log, timeout=600, env=None, limit=LOG_LIMIT,
                monitor=None, repeat_limit=500, native_file_limit=None):
    """Capture bounded streams, account wait4 CPU and kill failures as a tree.

    The caller is a fresh single-threaded worker. RLIMIT_FSIZE is inherited
    by subprocess trees. Streams keep their separate cap when a caller permits
    a larger bounded native data file for one operation. Per-task peak RSS is
    a maximum, not a sum of peaks.
    """
    cwd, log = Path(cwd), Path(log)
    cwd.mkdir(parents=True, exist_ok=True)
    # Adopt orphaned grandchildren, including programs which called setsid().
    # This guard runs in a dedicated, single-job supervisor process.
    if ctypes.CDLL(None, use_errno=True).prctl(36,1,0,0,0)!=0:
        raise OSError(ctypes.get_errno(),'PR_SET_CHILD_SUBREAPER failed')
    start = time.monotonic()
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    file_limit = limit if native_file_limit is None else int(native_file_limit)
    if not limit <= file_limit <= 64 * 2**20:
        raise ValueError('NATIVE_FILE_LIMIT_OUTSIDE_BOUNDED_64MIB_CONTRACT')
    prior = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, prior[1]))
    try:
        proc = subprocess.Popen([str(a) for a in argv], cwd=cwd, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, prior)
    selector = selectors.DefaultSelector()
    streams = {}
    for label, pipe, path in [('stdout', proc.stdout, log),
                              ('stderr', proc.stderr, log.with_name(log.name + '.stderr'))]:
        streams[pipe.fileno()] = dict(label=label, handle=path.open('xb'),
                                     bytes=0, pending=b'', tail=b'')
        selector.register(pipe, selectors.EVENT_READ)
    warnings = collections.Counter()
    reason = None
    peak_rss = 0
    sampled_cpu = 0.
    last_check = 0.
    orphan_pids = []
    def cleanup():
        remaining=terminate_tree(proc.pid)
        for row in tree_stats(os.getpid()):
            if row['pid']!=os.getpid() and row['state']!='Z':
                remaining+=terminate_tree(row['pid'])
        return remaining
    try:
        while selector.get_map() or proc.poll() is None:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                reason = 'WALL_TIMEOUT'
            if elapsed - last_check >= .25:
                last_check = elapsed
                processes=tree_stats(proc.pid)
                peak_rss=max(peak_rss,sum(p['rss'] for p in processes))
                sampled_cpu=max(sampled_cpu,sum(p['cpu'] for p in processes))
                if monitor:
                    reason = reason or monitor(proc.pid, elapsed, sampled_cpu, peak_rss)
            if reason:
                orphan_pids = cleanup()
                break
            for key, _ in selector.select(timeout=.1):
                state = streams[key.fd]
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                state['bytes'] += len(chunk)
                state['tail'] = (state['tail'] + chunk)[-4096:]
                remaining = max(0, limit - state['handle'].tell())
                state['handle'].write(chunk[:remaining])
                if state['bytes'] > limit:
                    reason = 'LOG_LIMIT_' + state['label']
                lines = (state['pending'] + chunk).split(b'\n')
                state['pending'] = lines.pop()[-8192:]
                for line in lines:
                    if b'warn' in line.lower() or b'error' in line.lower():
                        token = line[:1024]
                        warnings[token] += 1
                        if warnings[token] >= repeat_limit:
                            reason = 'REPEATED_WARNING_LIMIT'
            if reason:
                orphan_pids = cleanup()
                break
            if proc.poll() is not None:
                remaining=[p for p in tree_stats(os.getpid()) if p['pid']!=os.getpid() and p['state']!='Z']
                if remaining:
                    reason='ORPHAN_DESCENDANTS_AFTER_COMMAND_EXIT'
                    orphan_pids=cleanup()
                    break
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            orphan_pids = cleanup()
            proc.wait(timeout=5)
        for state in streams.values():
            state['handle'].close()
        selector.close()
        proc.stdout.close()
        proc.stderr.close()
        while True:
            try:
                child,_=os.waitpid(-1,os.WNOHANG)
                if child==0:break
            except ChildProcessError:break
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - usage_before.ru_utime - usage_before.ru_stime
    receipt = dict(argv=[str(a) for a in argv], pid=proc.pid,
                   returncode=proc.returncode, stop_reason=reason,
                   wall_seconds=time.monotonic()-start,
                   cpu_seconds_self_and_reaped_descendants=cpu,
                   live_tree_sampled_cpu_seconds=sampled_cpu,
                   peak_tree_rss_bytes_sampled=peak_rss,
                   wait4_max_rss_kib=after.ru_maxrss,
                   streams={v['label']: v['bytes'] for v in streams.values()},
                   log_limit_per_stream_and_native_file_bytes=limit if file_limit==limit else None,
                   log_limit_per_stream_bytes=limit,
                   native_file_limit_bytes=file_limit,
                   caller_file_limit_restored=resource.getrlimit(resource.RLIMIT_FSIZE)==prior,
                   remaining_live_descendant_pids=orphan_pids,
                   cpu_scope='RUSAGE_CHILDREN delta includes child self and its waited descendants; live samples supplement killed subtrees')
    for state in streams.values():
        if reason:
            path = log if state['label']=='stdout' else log.with_name(log.name+'.stderr')
            path.with_name(path.name+'.tail').write_bytes(state['tail'])
    log.with_name(log.name+'.receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt
