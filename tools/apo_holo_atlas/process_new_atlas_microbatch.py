"""Process a frozen new-source microbatch with mature offline Atlas stages."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import pyarrow as pa
from acquire_sources import publish_json, stamp
import extract_pilot as ex
import audit_pilot as au
import review_pilot_relations as review
from existing_evidence_runtime import OfflineRuntime


def invoke(module, args):
    previous = sys.argv
    try:
        sys.argv = [module.__file__] + args
        module.main()
    finally:
        sys.argv = previous


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--core", type=int, required=True)
    p.add_argument("--cpu-cap", type=int, default=600)
    p.add_argument("--stage", choices=("all", "extract", "audit", "review"), default="all")
    p.add_argument("--rss-limit-gib", type=int, choices=(3,8), default=3)
    a = p.parse_args()
    os.sched_setaffinity(0, {a.core})
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    address_gib = 8 if a.rss_limit_gib == 8 else 6
    resource.setrlimit(resource.RLIMIT_AS, (address_gib * 2**30, address_gib * 2**30))
    resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_cap, a.cpu_cap))
    source = json.loads(a.manifest.read_text())
    if len({r["candidate_id"] for r in source["candidates"]}) != len(source["candidates"]):
        raise ValueError("Repeated candidate in frozen microbatch")
    runtime = OfflineRuntime(a.root, rss_limit_bytes=a.rss_limit_gib * 2**30) if a.stage != "all" else None
    if runtime:
        runtime.entries = {r[role+"_entry"] for r in source["candidates"] for role in ("holo","apo")}
    start, cpu = time.monotonic(), time.process_time()
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    log = a.output.with_name(a.output.name + "." + a.stage + ".stages.log")
    result = dict(started_at=stamp(), command=sys.argv, core=a.core, selected=len(source["candidates"]),
        scope="New frozen IDs only; original declared revisions; offline mature extraction/native audit/review")
    try:
        stages = {
            "extract": (ex, ["--root",str(a.root),"--manifest",str(a.manifest),"--output-dir",str(a.output),"--prefetch-workers","1","--view-pool",str(a.root/"structures/shared_views_collection_v2")]),
            "audit": (au, ["--root",str(a.root),"--pilot",str(a.output),"--output",str(a.output/"coordinate_audit.json")]),
            "review": (review, ["--root",str(a.root),"--pilot",str(a.output),"--baseline",str(a.output),"--output",str(a.output/"assessment")])}
        reused=[]
        if a.stage == "all":
            markers={"extract":a.output/"summary.json","audit":a.output/"coordinate_audit.json","review":a.output/"assessment/assessment.json"}
            for stage in ("extract","audit","review"):
                if markers[stage].exists():
                    reused.append(stage)
                    continue
                child_now=resource.getrusage(resource.RUSAGE_CHILDREN)
                remaining=int(a.cpu_cap-(child_now.ru_utime+child_now.ru_stime-child_before.ru_utime-child_before.ru_stime))
                if remaining<2:raise RuntimeError("Cumulative microbatch CPU reservation exhausted")
                command=[sys.executable,"-B",str(Path(__file__).resolve()),"--root",str(a.root),"--manifest",str(a.manifest),"--output",str(a.output),"--core",str(a.core),"--cpu-cap",str(remaining),"--stage",stage,"--rss-limit-gib",str(a.rss_limit_gib)]
                with a.output.with_name(a.output.name+"."+stage+".launcher.log").open("x") as stream:
                    done=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=remaining*2+30)
                if done.returncode:raise RuntimeError(stage+" stage failed; preserve stage logs")
        else:
            with log.open("x") as stream, redirect_stdout(stream), redirect_stderr(stream):
                invoke(*stages[a.stage])
        records = json.loads((a.output/"assessment/assessment.json").read_text())["records"] if a.stage=="all" else []
        if a.stage=="all" and [r['candidate_id'] for r in records] != [r['candidate_id'] for r in source['candidates']]:raise RuntimeError('Selection changed')
        result.update(state="COMPLETE", processed=len(records),
            collection_counts={label:sum(x["collection_status"]==label for x in records)
                               for label in ("可收录","候选待确认","明确不符合")},
            coordinate_pass=sum(x["coordinate_status"]=="PASS" for x in records),
            assessment=str(a.output/"assessment/assessment.json"))
        result['reused_existing_stages']=reused
    except BaseException as exc:
        result.update(state="FAILED", error=type(exc).__name__+":"+str(exc))
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(completed_at=stamp(),cpu_seconds=time.process_time()-cpu+child.ru_utime+child.ru_stime-child_before.ru_utime-child_before.ru_stime,wall_seconds=time.monotonic()-start,
        peak_rss_bytes=max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,child.ru_maxrss)*1024,runtime_counts=dict(runtime.counts) if runtime else {},stage=a.stage,
        worker_rss_guard_bytes=a.rss_limit_gib*2**30,address_space_limit_bytes=address_gib*2**30)
    receipt=a.output.with_name(a.output.name+(".pipeline_receipt.json" if a.stage=="all" else "."+a.stage+".worker_receipt.json"))
    if receipt.exists():raise FileExistsError(receipt)
    publish_json(receipt,result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if result["state"]!="COMPLETE":
        raise SystemExit(1)


if __name__=="__main__":
    main()

