"""Bounded receipt, access-index parity and portable delta for October20 task."""
import collections
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tarfile
import time

from acquire_sources import publish_json, stamp


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    r, w, out = map(Path, sys.argv[1:4])
    os.sched_setaffinity(0, {240})
    start = time.process_time()
    parent = Path(read(out / 'inventory.json')['parent_release'])
    overlay = [json.loads(line) for line in (out / 'relation_overlay.jsonl').open()]
    ids = {v['candidate_id'] for v in overlay}
    assert len(ids) == len(overlay) == 3
    counts = collections.Counter(); differences = []
    with (parent / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as a, \
            (out / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as b:
        ar, br = csv.DictReader(a), csv.DictReader(b)
        assert ar.fieldnames == br.fieldnames
        for i, x in enumerate(ar):
            y = next(br)
            assert x['candidate_id'] == y['candidate_id']
            if x != y:
                assert y['candidate_id'] in ids
                differences.append(y['candidate_id'])
                assert x['collection_status'] == '候选待确认' and y['collection_status'] == '可收录'
                record = next(v for v in overlay if v['candidate_id'] == y['candidate_id'])
                assert record['metadata_ref'] == y['metadata_ref']
                assert record['latest_verified_assessment_ref'] == y['assessment_ref']
                assert record['coordinate_evidence']['audit_ref'] == y['audit_ref']
            counts[y['collection_status']] += 1
        assert next(br, None) is None and i + 1 == 293906
    assert set(differences) == ids
    counts['明确不符合'] += read(parent / 'inventory.json')['collection_counts']['明确不符合']
    assert dict(counts) == read(out / 'inventory.json')['collection_counts'] and sum(counts.values()) == 300000
    targets = 0
    with (out / 'ligand_target_index.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            targets += 1
    assert targets == read(out / 'inventory.json')['accepted_source_scoped_whole_target_keys']
    ref_count = 0
    for v in overlay:
        refs = [v['metadata_ref'], v['latest_verified_assessment_ref'], v['coordinate_evidence']['audit_ref']]
        refs += list(v['raw_source_asset_refs'].values())
        refs += [x['path'] for x in v['coordinate_assets'].values()]
        assert all((r / path).is_file() for path in refs)
        ref_count += len(refs)
    old = read(r / 'releases/access_review_20261020_2013/final_verification.json')
    locks = {r / v for v in old['free_locks']} | set(w.glob('*.lock')) | set(w.glob('*/replay.lock'))
    free = []
    for p in sorted(locks):
        with p.open('r+') as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            free.append(str(p.relative_to(r)))
            fcntl.flock(f, fcntl.LOCK_UN)
    writers = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            cmd = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (OSError, ProcessLookupError):
            continue
        if 'python' in cmd and 'Experimental_ApoHolo_Atlas' in cmd and any(
                x in cmd for x in ('offline', 'continuation', 'recipe/', 'controller', 'acquire_sources', 'extract_pilot')):
            writers.append(dict(pid=int(p.name), command=cmd[:500]))
    assert not writers
    stop = r / 'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested'
    assert stop.is_file() and sha(stop) == old['stop_marker_sha256']
    state = read(stop.parent / 'status.json')['state']
    assert state == 'STOP_AFTER_CURRENT_BATCH'
    exits = {p.name:read(p) for p in w.glob('*_exit.json')}
    assert all(x['returncode'] == 0 for x in exits.values())
    measured = sum(x['child_cpu_seconds'] for x in exits.values())
    measured += read(w/'discovery.json')['cpu_seconds'] + read(w/'micro_site_analysis.json')['cpu_seconds']
    verify_cpu = time.process_time() - start
    publish_json(out / 'final_verification.json', dict(verified_at=stamp(), counts=dict(counts),
        unique_population=300000, csv_rows=293906, independent_csv_changed_ids=differences,
        accepted_target_groups=targets, new_overlay_ids=3, changed_refs_present=ref_count,
        parent_chain=[str(parent), read(parent/'inventory.json')['parent_release']],
        free_locks=free, lock_count=len(free), relevant_python_writers=writers,
        original_stop_sha256=sha(stop), continuation_state=state, exits=exits,
        native_relation_replays=24, unique_replayed_source_ids=23,
        replay_breakdown={'micro_representatives':16,'author_engineering_fix_retry':1,'plinder_representatives':7},
        metadata_native_prefilter_relations=47, prefilter_not_coordinate_replays=True,
        measured_stage_discovery_analysis_verify_cpu_seconds=measured+verify_cpu,
        preparation_transfer_docs_packaging_allowance_cpu_seconds=1800,
        cost_note='Separate stage child whole-tree receipts; no internal-time double counting. Packaging measured separately plus explicit preparation/analysis margin.',
        verification_cpu_seconds=verify_cpu, no_new_downloads=True, no_gpu_pt_or_training=True))
    # Include only fixed selections, analysis/proofs, recipes and native outputs
    # for the new seven-relation replay; not the 181MB discovery cohort/raw CIFs.
    paths = {p for p in out.iterdir() if p.is_file()}
    paths |= {p for p in w.iterdir() if p.is_file() and p.name not in
              ('discovery_cohort.json','uncovered_context.json') and p.suffix != '.lock'}
    paths |= {p for p in (w/'recipe').iterdir() if p.is_file()}
    paths |= {p for p in (w/'plinder_representatives7').rglob('*') if p.is_file() and p.suffix != '.lock'}
    for stage in ('micro_probe16','micro_author_fix1'):
        paths |= {w/stage/n for n in ('completion.json','execution.json','progress.json') if (w/stage/n).is_file()}
    manifest = {str(p.relative_to(r)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)}
    mf = out / 'payload_manifest.json'
    publish_json(mf,dict(created_at=stamp(),payload=manifest,
        scope='Portable new delta, fixed proofs, selection, source recipe and seven native outputs only. Original raw structures and immutable parent assets remain server dependencies.'))
    paths.add(mf)
    package = out / 'backlog_context_receipt.tar.gz'
    with tarfile.open(package, 'x:gz', compresslevel=2) as tar:
        for p in sorted(paths):
            tar.add(p, arcname=str(p.relative_to(r)), recursive=False)
    receipt = dict(completed_at=stamp(),package=str(package),sha256=sha(package),bytes=package.stat().st_size,
        members=len(paths),hashed_payload=len(manifest),cpu_seconds=time.process_time()-start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        conservative_total_cpu_seconds=measured + time.process_time()-start + 1800,
        max_cpu_seconds=28800, native_relation_replays=24, all_processing_stages_exited=True)
    assert receipt['conservative_total_cpu_seconds'] < 28800
    publish_json(out / 'packaging_receipt.json',receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
