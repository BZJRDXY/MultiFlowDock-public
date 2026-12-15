"""Measure one isolated Atlas stage, including failures; never relabel data."""
import collections
import gzip
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time
import gemmi


def main():
    receipt, script, *args = sys.argv[1:]
    counts = collections.Counter()
    def io_state():
        return {k:int(v) for k,v in (x.split(':') for x in Path('/proc/self/io').read_text().splitlines())}
    start, cpu, io = time.monotonic(), time.process_time(), io_state()
    align, parse, op = gemmi.align_string_sequences, gemmi.cif.read_string, gzip.open
    def alignment(*a, **kw):
        counts['actual_alignment_calls'] += 1
        return align(*a, **kw)
    def parsing(*a, **kw):
        counts['actual_read_string_calls'] += 1
        return parse(*a, **kw)
    def opening(path, *a, **kw):
        if 'structures/raw_mmcif' in str(path): counts['actual_raw_gzip_opens'] += 1
        return op(path, *a, **kw)
    gemmi.align_string_sequences, gemmi.cif.read_string, gzip.open = alignment, parsing, opening
    sys.argv = [script] + args
    rc = 0
    try:
        runpy.run_path(script, run_name='__main__')
    except BaseException:
        rc = 1
        raise
    finally:
        end = io_state()
        with Path(receipt).open('x') as f:
            json.dump(dict(rc=rc,cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,
                counts=dict(counts),io={k:end[k]-io[k] for k in io},peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                affinity=sorted(os.sched_getaffinity(0)),command=sys.argv),f,indent=2)


if __name__=='__main__':main()
