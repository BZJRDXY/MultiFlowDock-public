#!/usr/bin/env python3
"""Build/audit prepared experimental RNP pairs on authorized physical GPU6/7.

No network training and no changes to existing datasets/checkpoints. A new
published root is usable only after the existing scientific/loader audit.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair-root",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--esm-model",type=Path,required=True)
    p.add_argument("--wait-for-pairs",action="store_true")
    p.add_argument("--release",default="RNP_Zenodo18366081_v6_20261004_pilot")
    p.add_argument('--physical-gpus', default='6,7',
                   help='Explicit authorized physical IDs; visible devices must be a subset (legacy default 6,7)')
    args=p.parse_args()
    physical = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    authorized = args.physical_gpus.split(',')
    if not authorized or any(not g.isdecimal() for g in authorized):
        raise ValueError('INVALID_AUTHORIZED_PHYSICAL_GPUS')
    if not physical or len(set(physical)) != len(physical) or any(g not in authorized for g in physical):
        raise ValueError('RNP_BUILD_VISIBLE_GPU_OUTSIDE_EXPLICIT_AUTHORIZATION')
    if not args.esm_model.is_file(): raise FileNotFoundError(args.esm_model)
    if args.wait_for_pairs:
        deadline=time.monotonic()+12*3600
        while True:
            status=args.pair_root / "status.json"
            if status.is_file() and json.loads(status.read_text())["status"]=="PILOT_PAIR_PREPARATION_COMPLETE": break
            if time.monotonic()>deadline: raise TimeoutError("PAIR_PREPARATION_NOT_COMPLETE_NO_GPU_BUILD_STARTED")
            time.sleep(20)
    prepared=args.pair_root / "prepared/samples"
    if not prepared.is_dir(): raise FileNotFoundError(prepared)
    sample_n=len([d for d in prepared.iterdir() if d.is_dir() and (d / "conversion.json").is_file()])
    if not sample_n: raise ValueError("NO_PREPARED_PAIRS_NO_PT_BUILD_STARTED")
    # Concurrent additive/assembly recovery routes share the same authorized
    # GPUs. Serialize at the durable dataset root, before the busy-card check.
    # The descriptor remains alive through the complete build/audit below.
    import fcntl
    task_roots=[parent for parent in args.pair_root.resolve().parents
                if (parent / 'preparation_v2/targets.jsonl').is_file()]
    if len(task_roots)!=1: raise ValueError('RNP_SHARED_BUILD_TASK_ROOT_NOT_UNIQUE')
    lock_dir=task_roots[0] / 'gpu_build_locks'
    lock_dir.mkdir(exist_ok=True)
    gpu_locks=[]
    for gpu_id in sorted(physical):
        handle=(lock_dir / ('gpu'+gpu_id+'.lock')).open('a+')
        print('[GPU_BUILD_LOCK_WAIT]',gpu_id,flush=True)
        fcntl.flock(handle,fcntl.LOCK_EX)
        gpu_locks.append(handle)
        print('[GPU_BUILD_LOCK_ACQUIRED]',gpu_id,flush=True)
    gpu=subprocess.check_output(["nvidia-smi","-i",','.join(physical),"--query-gpu=index,memory.used","--format=csv,noheader,nounits"],text=True)
    for line in gpu.splitlines():
        index,memory=map(int,line.split(","))
        if memory>1024: raise RuntimeError(f"AUTHORIZED_GPU_BUSY_NO_JOB_STOPPED:GPU{index}:{memory}MiB")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    from multiflowdock.data_v2.production_workspace import prepare_production_workspace,load_production_workspace_manifest
    from multiflowdock.data_v2.aidocking import build_aidocking_v2_root,verify_aidocking_v2_root
    from multiflowdock.data_v2.pt_builder import build_pt_v2_root
    from multiflowdock.data_v2.contracts import BuildProfile
    from scripts.build_coflowdock_data_v2 import _verify_pt_root
    from tools.prepare_runs_n_poses import write_json
    root=args.output_dir
    result=dict(status="RUNNING",prepared_n=sample_n,physical_gpus=list(map(int,physical)),training=False)
    write_json(root / "status.json",result)
    try:
        dataset="runs_n_poses_experimental_apo"; release=args.release
        adapter=["tools.runs_n_poses_adapter"]; workspace=root / "workspace"
        from tools.prepare_runs_n_poses_pilot_pairs import verify_prepared_pocket_mapping
        result["bridge_readback"]=[verify_prepared_pocket_mapping(d) for d in sorted(prepared.iterdir()) if d.is_dir()]
        write_json(root / "bridge_readback.json",result["bridge_readback"])
        prepare_production_workspace(raw_root=prepared,dataset_root=workspace,dataset=dataset,release=release,
            dataset_adapter_modules=adapter,workers=4,progress_every=4,expected_discovered=sample_n)
        meta=load_production_workspace_manifest(workspace)
        result["admission_exclusions"]=[json.loads(s) for s in (workspace / meta["exclusions_manifest"]).read_text().splitlines() if s.strip()]
        aidocking=workspace / "aidocking_v2"
        report=build_aidocking_v2_root(raw_root=prepared,output_root=aidocking,dataset=dataset,release=release,
            fixed_sample_manifest=workspace / meta["selection_manifest"],dataset_adapter_modules=adapter,
            workers=4,progress_every=4)
        verify_aidocking_v2_root(aidocking)
        if not report["n_published"]: raise ValueError("NO_AIDOCKING_PUBLISHED_NO_PT")
        pt=root / "pt_v2"
        build_pt_v2_root(aidocking_root=aidocking,output_root=pt,profile=BuildProfile.GENERATOR_TRAINING,
            esm_model_path=args.esm_model,esm_device="cuda:0",pt_worker_devices=tuple(f'cuda:{i}' for i in range(len(physical))),
            pt_workers_per_device=1,pt_sample_timeout_sec=1200,progress_every=1)
        audit=_verify_pt_root(pt,BuildProfile.GENERATOR_TRAINING,workers=4,scientific_output=str(root / "scientific_audit"))
        result.update(status="PT_BUILT_AND_AUDITED",aidocking_n=report["n_published"],pt_root=str(pt),verification=audit)
    except Exception as exc:
        result.update(status="FAILED_UNACCEPTED",error=f"{type(exc).__name__}:{exc}")
        traceback.print_exc()
    write_json(root / "status.json",result)
    print("[RNP_PT]",json.dumps(result),flush=True)
    for handle in gpu_locks:
        handle.close()
    return 0 if result["status"]=="PT_BUILT_AND_AUDITED" else 1


if __name__=="__main__": raise SystemExit(main())
