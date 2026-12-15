"""Resolve the 29 delta IDs and package the existing evidence, excluding raw data."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

from acquire_sources import publish_json, stamp
from audit_existing_access import resolve


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    root, work, release = map(Path, sys.argv[1:4])
    start = time.process_time()
    overlay = [json.loads(line) for line in (release/'relation_overlay.jsonl').open()]
    ids = {x['candidate_id'] for x in overlay}
    resolved = []
    with (release/'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['candidate_id'] not in ids:
                continue
            x = resolve(root, row)
            assert x['collection_status'] == '明确不符合' and x['flags']['occupancy_status'] == 'OCCUPIED'
            resolved.append(dict(candidate_id=x['candidate_id'], evidence=x['evidence'],
                                 actual_coordinate_files=len(x['observed_assets']),
                                 unchanged_pair_key=x['source_scoped_pair_key']))
    assert len(resolved) == len(ids) == 29
    publish_json(release/'access29_receipt.json', dict(completed_at=stamp(), records=resolved,
                 source_http_downloads=0, new_coordinate_replays=0, resolved=29))
    files = {p for p in release.iterdir() if p.is_file()}
    files |= {p for p in work.iterdir() if p.is_file() and p.suffix != '.lock'}
    for name in ('recipe_original','recipe_fixed','phase_costs','trace','representatives6',
                 'current_screen','environment_probe4','glua2_competition','glua2_review29',
                 'native_gap_groups','recovered_download1','recovered_download1_stream'):
        files |= {p for p in (work/name).rglob('*') if p.is_file() and p.suffix != '.lock'}
    # Every portable member is a regular task/result file, never a raw structure link.
    assert all(not p.is_symlink() and 'structures/raw_mmcif' not in str(p) for p in files)
    manifest = {str(p.relative_to(root)):dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)}
    mf = release/'payload_manifest.json'
    publish_json(mf, dict(created_at=stamp(), payload=manifest,
                 scope='New classification delta and task evidence only. Raw structures, original coordinate '
                       'assets and immutable parent releases remain dependencies; no full dataset copy.'))
    files.add(mf)
    package = release/'glua2_competition_receipt.tar.gz'
    with tarfile.open(package, 'x:gz', compresslevel=2) as tar:
        for p in sorted(files):
            tar.add(p, arcname=str(p.relative_to(root)), recursive=False)
    receipt = dict(completed_at=stamp(), package=str(package.relative_to(root)), bytes=package.stat().st_size,
                   sha256=sha(package), members=len(files), payload_files=len(manifest),
                   cpu_seconds=time.process_time()-start)
    publish_json(release/'packaging_receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
