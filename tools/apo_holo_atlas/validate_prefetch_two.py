"""Isolated cold/mixed-cache acquisition tests; no biological asset downloads."""
import argparse
import collections
import concurrent.futures
import contextlib
import hashlib
import http.server
import json
import os
import threading
import time
from pathlib import Path

import requests

import acquire_sources
from acquire_sources import download, publish_json, stamp


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    payload=b'Engineering HTTP fixture, no biological source data.\n'*2521
    expected=hashlib.sha256(payload).hexdigest()
    events=collections.Counter()
    guard=threading.Lock()
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            with guard:events['GET:'+self.path]+=1
            self.send_response(200)
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('ETag','"atlas-fixture-v1"')
            self.end_headers()
            time.sleep(.12)
            for begin in range(0,len(payload),16384):
                self.wfile.write(payload[begin:begin+16384]);self.wfile.flush();time.sleep(.005)
        def log_message(self,*unused):pass
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    original_slot=acquire_sources.network_slot
    active=peak=0
    @contextlib.contextmanager
    def measured_slot():
        nonlocal active,peak
        with original_slot():
            with guard:active+=1;peak=max(peak,active)
            try:yield
            finally:
                with guard:active-=1
    acquire_sources.network_slot=measured_slot
    results=[]
    try:
        for workload in ('cold32','mixed31warm_one_cold_tail'):
            repeats=collections.Counter()
            for prefetch in (1,2,2,1):
                repeats[prefetch]+=1
                trial=args.output/f'{workload}_prefetch{prefetch}_repeat{repeats[prefetch]}'
                trial.mkdir()
                os.environ['ATLAS_NETWORK_SLOT_DIR']=str(trial/'slots')
                os.environ['ATLAS_NETWORK_SLOTS']='4'
                groups=[(['shared',f'asset-{i}-a',f'asset-{i}-b'] if workload=='cold32'
                         else [f'asset-{i}-a',f'asset-{i}-b',f'asset-{i}-c']) for i in range(32)]
                warmed={asset for group in groups[:31] for asset in group} if workload!='cold32' else set()
                for asset in warmed:
                    path=trial/(asset+'.bin');path.write_bytes(payload)
                    publish_json(path.with_name(path.name+'.source.json'),dict(url=f'http://127.0.0.1:{server.server_port}/{asset}',
                        bytes=len(payload),sha256=expected,scope='Synthetic warm fixture seed, not an acquisition claim about biological data'))
                with guard:events.clear();active=peak=0
                def acquire(asset):
                    with requests.Session() as session:
                        return download(f'http://127.0.0.1:{server.server_port}/{asset}',trial/(asset+'.bin'),session)
                def group_work(group):
                    if prefetch>1:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=prefetch) as pool:
                            list(pool.map(acquire,group))
                    # Same assets are requested in extraction after optional
                    # eager prefetch. Cache reuse must issue no extra HTTP GET.
                    for asset in group:acquire(asset)
                start=time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:list(pool.map(group_work,groups))
                elapsed=time.monotonic()-start
                cold=set().union(*map(set,groups))-warmed
                gets={k[4:]:v for k,v in events.items() if k.startswith('GET:')}
                assert len(gets)==len(cold) and all(v==1 for v in gets.values()),gets
                assert 0<peak<=4 and active==0,(peak,active)
                for asset in set().union(*map(set,groups)):
                    path=trial/(asset+'.bin');receipt=json.loads(path.with_name(path.name+'.source.json').read_text())
                    assert path.read_bytes()==payload and receipt['sha256']==expected
                row=dict(workload=workload,prefetch_workers=prefetch,repeat=repeats[prefetch],logical_clients=32,
                    maximum_eager_prefetch_threads=32*prefetch if prefetch>1 else 0,shared_http_slots=4,
                    measured_peak_network_slot_holders=peak,unique_cold_assets=len(cold),actual_http_gets=sum(gets.values()),
                    duplicate_http_gets=0,elapsed_seconds=elapsed,all_payload_and_receipt_checks_passed=True)
                results.append(row);print(json.dumps(row),flush=True)
        means={workload:{p:sum(r['elapsed_seconds'] for r in results if r['workload']==workload and r['prefetch_workers']==p)/2 for p in (1,2)}
               for workload in ('cold32','mixed31warm_one_cold_tail')}
        verdict=means['mixed31warm_one_cold_tail'][2]<.95*means['mixed31warm_one_cold_tail'][1] and means['cold32'][2]<1.15*means['cold32'][1]
        publish_json(args.output/'fixture_validation.json',dict(completed_at=stamp(),results=results,means_seconds=means,
            proceed_to_semantic_validation=verdict,
            scope='Loopback latency/stream fixture, isolated slots;32 logical I/O callers, not additional scientific CPU workers or a second production. Cold/mixed network mechanism tested, real internet throughput gain remains unproved.'))
        if not verdict:raise RuntimeError('No demonstrated tail benefit or excessive saturated-cold overhead; keep prefetch1')
    finally:
        acquire_sources.network_slot=original_slot
        server.shutdown();server.server_close()


if __name__=='__main__':main()
