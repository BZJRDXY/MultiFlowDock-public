"""Guarded original-path installation of validated unique PT target repairs.

User-authorized only. Exclusive project CPU lock, scoped dataset lock, no live
reader candidates, checksum-verified backups, atomic per-sample dir exchange,
root-index update and post-install strict load. Rollback on any validation error.
No ambiguous item is installed and no training process is stopped.
"""
from __future__ import annotations
import ctypes,errno,json,os,shutil
from contextlib import ExitStack
from pathlib import Path
import fcntl
from .loader import StrictPTV2Loader
from .contracts import BuildProfile
from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,sha256_bytes,sha256_file,build_uid)
from multiflowdock.coflowdock.assembly_mapping import ACCEPTED_REPAIR_STATES

EXPECTED_ROOT=Path("/srv/multiflowdock/datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902/pt_v2")
BACKUP_ROOT=Path("/srv/multiflowdock/datasets/cache/apo_holo_mapping_repair_20261111_2300_backup")
READY_ROOT=Path("/srv/multiflowdock/datasets/cache/apo_holo_mapping_repair_20261111_2300_ready")
GLOBAL_CPU_LOCK=Path("/srv/multiflowdock/outputs/joint_diagnosis_cpu16.lock")

def exchange_dirs(left,right):
    left,right=Path(left),Path(right)
    if not left.is_dir() or not right.is_dir():raise ValueError("EXCHANGE_REQUIRES_TWO_DIRECTORIES")
    libc=ctypes.CDLL(None,use_errno=True)
    try:fn=libc.renameat2
    except AttributeError:raise RuntimeError("ATOMIC_RENAME_EXCHANGE_UNAVAILABLE_NO_FALLBACK")
    fn.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    fn.restype=ctypes.c_int
    if fn(-100,os.fsencode(left),-100,os.fsencode(right),2)!=0:
        e=ctypes.get_errno();raise OSError(e,os.strerror(e))

def verify_sample(directory, expected_manifest_sha=None):
    directory=Path(directory).resolve()
    manifest_path=directory/"artifact_manifest.json"
    if expected_manifest_sha and sha256_file(manifest_path)!=expected_manifest_sha:
        raise ValueError("INSTALL_SAMPLE_MANIFEST_CHANGED:"+str(directory))
    d=json.loads(manifest_path.read_text())
    for a in d["artifacts"]:
        p=directory/a["relative_path"]
        if p.is_symlink() or not p.resolve().is_relative_to(directory) or not p.is_file():
            raise ValueError("INSTALL_ARTIFACT_PATH_UNSAFE")
        if sha256_file(p)!=a["content_sha256"]:raise ValueError("INSTALL_ARTIFACT_HASH")
    return d

def reader_candidates():
    import psutil
    result=[]
    for p in psutil.process_iter(["pid","username","cmdline"]):
        try:
            cmd=" ".join(p.info["cmdline"] or [])
            if p.pid==os.getpid() or "/users/wuzheyu/" not in cmd:continue
            if any(t in cmd.lower() for t in ("train","infer","build-pt","dataloader")):
                result.append({"pid":p.pid,"user":p.info["username"],"cmd":cmd[:900]})
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return result

def atomic_json(path,value):
    path=Path(path);pending=path.with_name(path.name+".mapping_repair_pending")
    if pending.exists():raise FileExistsError(pending)
    with pending.open("xb") as f:
        f.write(canonical_json_bytes(value));f.flush();os.fsync(f.fileno())
    os.replace(pending,path)

def install(staging_summary, *, backup_root=None, ready_root=None,
            population_receipt=None, expected_root_build_uid=None):
    summary=json.loads(Path(staging_summary).read_text())
    if population_receipt is None:
        if backup_root is not None or ready_root is not None or summary["validated_n"]!=17:
            raise ValueError("NEW_BATCH_REQUIRES_EXPLICIT_POPULATION_AND_PATHS")
    else:
        if backup_root is None or ready_root is None or not expected_root_build_uid:
            raise ValueError("NEW_BATCH_REQUIRES_EXPLICIT_PATHS_AND_PARENT_ROOT")
        population={r['UID'] for r in json.loads(Path(population_receipt).read_text())['unresolved']}
        if any(r['UID'] not in population for r in summary['repairs']):
            raise ValueError('INSTALL_OUTSIDE_AUTHORIZED_UNRESOLVED_POPULATION')
    if summary['failure_n'] or not summary['repairs'] or summary['validated_n']!=len(summary['repairs']):
        raise ValueError('INSTALL_REQUIRES_ALL_VALIDATED_REBUILDS')
    backup=Path(backup_root).resolve() if backup_root is not None else BACKUP_ROOT
    ready_root_path=Path(ready_root).resolve() if ready_root is not None else READY_ROOT
    if population_receipt is not None:
        for directory,suffix in ((backup,'_backup'),(ready_root_path,'_ready')):
            if directory.parent!=EXPECTED_ROOT.parent.parent or not directory.name.startswith('apo_holo_mapping_repair227_') or not directory.name.endswith(suffix):
                raise ValueError('NEW_BATCH_PATH_OUTSIDE_EXPLICIT_DATASET_CACHE_SIBLINGS')
        if backup==ready_root_path:raise ValueError('BACKUP_AND_READY_PATHS_MUST_DIFFER')
    reps=summary["repairs"];root=EXPECTED_ROOT.resolve()
    if len({r['UID'] for r in reps})!=len(reps) or len({r['id'] for r in reps})!=len(reps):
        raise ValueError('DUPLICATE_REPAIR_UID_OR_PATH')
    if root!=EXPECTED_ROOT or any(Path(r["old_root"]).resolve()!=root for r in reps):
        raise ValueError("ONLY_EXPLICIT_PRO_APOBIND_ROOT_IN_SCOPE")
    # Backups/ready directories are exact task-specific siblings, never dataset root.
    if backup.exists() or ready_root_path.exists():raise FileExistsError("INSTALL_ATTEMPT_ALREADY_EXISTS_REVIEW_RECEIPT")
    if reader_candidates():raise RuntimeError("ACTIVE_READER_CANDIDATES_DO_NOT_INSTALL")
    estimate=sum(sum(p.stat().st_size for p in (root/'samples'/r['id']).rglob('*') if p.is_file()) for r in reps)
    if shutil.disk_usage(root.parent).free < 2*estimate+2*2**30:
        raise RuntimeError('INSUFFICIENT_DISK_FOR_VERIFIED_BACKUP_AND_READY')
    with ExitStack() as stack:
        for p,mode in [(GLOBAL_CPU_LOCK,fcntl.LOCK_EX),
                       (root.parent/"mapping_repair_20261111.lock",fcntl.LOCK_EX)]:
            fd=stack.enter_context(p.open("a"));fcntl.flock(fd,mode|fcntl.LOCK_NB)
        if reader_candidates():raise RuntimeError("READER_STARTED_DURING_ADMISSION")
        old_manifest_path=root/"root_manifest.json"
        old_bytes=old_manifest_path.read_bytes();old_root_sha=sha256_bytes(old_bytes)
        old_root=json.loads(old_bytes)
        if expected_root_build_uid is not None and old_root['root_build_uid']!=expected_root_build_uid:
            raise ValueError('LIVE_ROOT_CHANGED_SINCE_BATCH_COORDINATION')
        backup.mkdir();ready_root_path.mkdir()
        (backup/"root_manifest_before.json").write_bytes(old_bytes)
        if sha256_file(backup/"root_manifest_before.json")!=old_root_sha:
            raise ValueError("ROOT_BACKUP_VERIFY_FAILED")
        rows={r["sample_uid"]:dict(r) for r in old_root["samples"]}
        details=[]
        for r in reps:
            ident=r["id"]
            if ident in (".","..") or "/" in ident or "\\" in ident:raise ValueError("UNSAFE_RAW_ID")
            if r["mapping_evidence"]["status"] not in ACCEPTED_REPAIR_STATES:
                raise ValueError("UNSAFE_CORRESPONDENCE_CANNOT_INSTALL")
            target=root/"samples"/ident
            if target.resolve()!=target:raise ValueError("LIVE_SAMPLE_SYMLINK_OUTSIDE_SCOPE")
            verify_sample(target,r["old_manifest_SHA256"])
            staged=Path(r["stage_root"])/"samples"/ident
            nd=verify_sample(staged)
            if nd["sample_uid"]!=r["UID"] or nd["build_uid"]!=r["new_build_uid"]:
                raise ValueError("STAGED_IDENTITY_MISMATCH")
            # Revalidate exact staged dataset before any live mutation.
            StrictPTV2Loader(r["stage_root"],profile=BuildProfile.GENERATOR_TRAINING).load_index(0)
            sample_backup=backup/"samples"/ident
            shutil.copytree(target,sample_backup)
            verify_sample(sample_backup,r["old_manifest_SHA256"])
            ready=ready_root_path/ident
            shutil.copytree(staged,ready)
            new_sha=sha256_file(ready/"artifact_manifest.json")
            verify_sample(ready,new_sha)
            uid=r["UID"]
            if rows[uid]["sample_manifest_sha256"]!=r["old_manifest_SHA256"]:
                raise ValueError("ROOT_ROW_DOES_NOT_MATCH_OLD_SAMPLE")
            rows[uid].update(build_uid=r["new_build_uid"],sample_manifest_sha256=new_sha)
            details.append(dict(id=ident,UID=uid,live=str(target),backup=str(sample_backup),
                ready=str(ready),old_manifest_SHA256=r["old_manifest_SHA256"],new_manifest_SHA256=new_sha,
                new_build_uid=r["new_build_uid"]))
        if sha256_file(old_manifest_path)!=old_root_sha or reader_candidates():
            raise RuntimeError("ROOT_OR_READER_CHANGED_BEFORE_COMMIT")
        new_root=dict(old_root)
        new_root["samples"]=[rows[r["sample_uid"]] for r in old_root["samples"]]
        new_root["sample_manifest_sha256"]=sha256_bytes(canonical_json_bytes(new_root["samples"]))
        new_root["root_protocol_bundle"]=dict(old_root["root_protocol_bundle"],
            mapping_repair_overlay={"protocol":reps[0]["mapping_evidence"].get('protocol','coflowdock-sequence-gated-assembly-mapping-v1'),
                "parent_root_build_uid":old_root["root_build_uid"],
                "repaired_UIDs":[r["UID"] for r in details]})
        new_root["root_build_uid"]=build_uid(manifest_sha256=new_root["sample_manifest_sha256"],
            protocol_bundle=new_root["root_protocol_bundle"],
            software_versions=new_root["root_software_versions"],build_parameters=new_root["root_build_parameters"])
        receipt=dict(status="PREPARED_NOT_COMMITTED",old_root_SHA256=old_root_sha,
            old_root_build_uid=old_root["root_build_uid"],new_root_build_uid=new_root["root_build_uid"],
            repairs=details,backup_root=str(backup),original_paths_unchanged=True)
        atomic_json(backup/"installation_receipt.json",receipt)
        swapped=[]
        try:
            for r in details:
                exchange_dirs(r["live"],r["ready"]);swapped.append(r)
                receipt.update(status='COMMITTING_WITH_VERIFIED_BACKUPS',
                               swapped_ids=[x['id'] for x in swapped])
                atomic_json(backup/'installation_receipt.json',receipt)
            atomic_json(old_manifest_path,new_root)
            loader=StrictPTV2Loader(root,profile=BuildProfile.GENERATOR_TRAINING)
            pure=StrictPTV2Loader(root,profile=BuildProfile.INPUT_ONLY)
            index={r["sample_uid"]:i for i,r in enumerate(new_root["samples"])}
            for r in details:
                s=loader.load_index(index[r["UID"]]);x=pure.load_index(index[r["UID"]])
                if s.meta["build_uid"]!=r["new_build_uid"] or x.targets is not None:
                    raise ValueError("LIVE_POST_COMMIT_VALIDATE_FAILED")
                verify_sample(r["ready"],r["old_manifest_SHA256"])
            receipt.update(status="INSTALLED_ORIGINAL_PATHS_VALIDATED",repaired_n=len(details),
                sample_indices_unchanged=True,NN_calls=0,GPU_used=False,backup_content_verified=True)
            atomic_json(backup/"installation_receipt.json",receipt)
        except Exception as error:
            for r in reversed(swapped):exchange_dirs(r["live"],r["ready"])
            # Atomic restore of exact old index; do not regenerate historical metadata.
            p=old_manifest_path.with_name("root_manifest.json.mapping_rollback_pending")
            with p.open("xb") as f:f.write(old_bytes);f.flush();os.fsync(f.fileno())
            os.replace(p,old_manifest_path)
            receipt.update(status="ROLLED_BACK_LIVE_CACHE",error=repr(error))
            atomic_json(backup/"installation_receipt.json",receipt)
            raise
        # Only old live originals now in READY are removed. Verified recovery
        # copies remain in BACKUP. All paths are explicit and checked twice.
        for r in details:
            p=Path(r["ready"]).resolve()
            if p.parent!=ready_root_path or p.name!=r["id"]:raise ValueError("DELETE_TARGET_OUTSIDE_READY_TASK")
            verify_sample(p,r["old_manifest_SHA256"])
            verify_sample(Path(r["backup"]),r["old_manifest_SHA256"])
            shutil.rmtree(p)
        receipt.update(old_active_copies_removed_n=len(details),recoverable_backup_retained=True)
        atomic_json(backup/"installation_receipt.json",receipt)
        return receipt

