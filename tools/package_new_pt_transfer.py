"""Freeze accepted DockGen/RNP PT roots for a relocatable, checksummed transfer.

This copies data without changing any PT, source registry, or training manifest.
Entire immutable roots are retained; selected indices prevent duplicate training.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def upload(task, cloud):
    names = []
    for line in (task / 'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if Path(name).name != name or digest(task / name) != expected:
            raise ValueError('FROZEN_BUNDLE_CHECKSUM_MISMATCH')
        names.append(name)
    state = read(task / 'transfer_status.json')
    for name in names + ['SHA256SUMS']:
        print('[UPLOAD]', name, flush=True)
        # This remote permits object access, but not CreateBucket. Server rclone
        # supports this flag; the old A100 receiver deliberately does not use it.
        subprocess.run(['rclone', 'copyto', str(task / name), cloud + '/' + name,
                        '--s3-no-check-bucket', '--stats=30s', '--stats-one-line',
                        '--log-level=INFO'], check=True)
        remote = subprocess.Popen(['rclone', 'cat', cloud + '/' + name], stdout=subprocess.PIPE)
        h = hashlib.sha256()
        for block in iter(lambda: remote.stdout.read(8 * 1024 * 1024), b''):
            h.update(block)
        remote.stdout.close()
        if remote.wait() != 0 or h.hexdigest() != digest(task / name):
            raise ValueError('CLOUD_CONTENT_MISMATCH:' + name)
    state.update(stage='CLOUD_CONTENT_VERIFIED', cloud=cloud,
                 finished=datetime.now().astimezone().isoformat())
    (task / 'transfer_status.json').write_text(json.dumps(state, indent=2) + '\n')
    subprocess.run(['rclone', 'copyto', str(task / 'transfer_status.json'),
                    cloud + '/transfer_status.json', '--s3-no-check-bucket'], check=True)
    print('[COMPLETE]', json.dumps(state), flush=True)


def selection(base, expanded, rnp_resume):
    records = []
    for source in read(expanded / 'training_sources.json')['sources']:
        if 'dockgen' in source['root']:
            records.append(dict(family='DockGen', root=source['root'],
                                indices=source.get('indices'), expected=source['count']))
    config = read(rnp_resume / 'run_config.json')
    registries = [Path(x) for x in config['baseline_registries']]
    registries.append(rnp_resume / 'verified_pt_roots.json')
    # Capture a single registry snapshot; an active builder may append later.
    evidence = {str(p.relative_to(base)): read(p) for p in registries}
    for registry in evidence.values():
        for row in registry['roots']:
            records.append(dict(family='RNP', root=row['pt_root'], indices=None,
                                expected=row['sample_n']))
    roots, selected, uids = [], [], set()
    counts = Counter()
    for record in records:
        root = Path(record['root']).resolve()
        if not root.is_relative_to(base):
            raise ValueError('ROOT_OUTSIDE_CACHE:' + str(root))
        manifest = read(root / 'root_manifest.json')
        indices = record['indices']
        if indices is None:
            indices = list(range(len(manifest['samples'])))
        if len(indices) != record['expected'] or len(set(indices)) != len(indices):
            raise ValueError('SELECTION_COUNT_MISMATCH')
        aidocking = Path(manifest['aidocking_root']).resolve()
        if not aidocking.is_relative_to(base):
            raise ValueError('AIDOCKING_OUTSIDE_CACHE')
        if read(aidocking / 'root_manifest.json')['root_build_uid'] != manifest['aidocking_root_build_uid']:
            raise ValueError('AIDOCKING_BINDING_MISMATCH')
        chosen = []
        for i in indices:
            sample = manifest['samples'][i]
            uid = sample['sample_uid']
            if uid in uids:
                raise ValueError('DUPLICATE_SELECTED_UID:' + uid)
            uids.add(uid)
            chosen.append(uid)
            selected.append(dict(family=record['family'], root=str(root.relative_to(base)),
                                 index=i, sample_uid=uid, raw_sample_id=sample['raw_sample_id']))
        counts[record['family']] += len(indices)
        roots.append(dict(family=record['family'], pt_root=str(root.relative_to(base)),
                          aidocking_root=str(aidocking.relative_to(base)), indices=indices,
                          selected_uids=chosen, root_n=manifest['n_published'],
                          root_manifest_sha256=digest(root / 'root_manifest.json')))
    if counts['DockGen'] != 36 or not counts['RNP']:
        raise ValueError('SOURCE_SELECTION_UNEXPECTED:' + str(counts))
    return roots, selected, evidence, dict(counts)


def delta_selection(base, population, baseline_inventory):
    """RNP UID difference only; immutable root indices and manifests are retained."""
    baseline = read(baseline_inventory)
    old = {uid for r in baseline['pt_roots'] if r['family'] == 'RNP'
           for uid in r['selected_uids']}
    current = [json.loads(line) for line in (population/'selected_rows.jsonl').read_text().splitlines()
               if json.loads(line).get('family') == 'RNP']
    now = {r['sample_uid'] for r in current}
    if len(now) != len(current) or not old.issubset(now):
        raise ValueError('DELTA_BASELINE_NOT_UNIQUE_SUBSET')
    added = [r for r in current if r['sample_uid'] not in old]
    if not added:
        raise ValueError('EMPTY_RNP_DELTA')
    groups = {}
    for row in added:
        groups.setdefault(row['root'], []).append(row)
    roots, selected = [], []
    for name, rows in groups.items():
        root = Path(name).resolve()
        if not root.is_relative_to(base):raise ValueError('ROOT_OUTSIDE_CACHE:'+name)
        manifest = read(root/'root_manifest.json')
        aidocking = Path(manifest['aidocking_root']).resolve()
        if not aidocking.is_relative_to(base):raise ValueError('AIDOCKING_OUTSIDE_CACHE')
        if read(aidocking/'root_manifest.json')['root_build_uid'] != manifest['aidocking_root_build_uid']:
            raise ValueError('AIDOCKING_BINDING_MISMATCH')
        indices, uids = [], []
        for row in rows:
            sample = manifest['samples'][row['index']]
            if sample['sample_uid'] != row['sample_uid']:raise ValueError('DELTA_UID_BINDING_CHANGED')
            indices.append(row['index']);uids.append(row['sample_uid'])
            selected.append(dict(family='RNP',root=str(root.relative_to(base)),index=row['index'],
                                 sample_uid=row['sample_uid'],raw_sample_id=sample['raw_sample_id']))
        roots.append(dict(family='RNP',pt_root=str(root.relative_to(base)),
            aidocking_root=str(aidocking.relative_to(base)),indices=indices,selected_uids=uids,
            root_n=manifest['n_published'],root_manifest_sha256=digest(root/'root_manifest.json')))
    total = sum(1 for _ in (population/'selected_rows.jsonl').open())
    metadata = dict(baseline_inventory_sha256=digest(baseline_inventory),
        baseline_rnp_n=len(old),current_rnp_n=len(now),added_n=len(added),
        population=str(population),population_sha256=digest(population/'selected_rows.jsonl'),
        current_full_selected_n=total,previous_new_selected_n=baseline['selected_n']+2758,
        note='Only new accepted RNP UIDs. Current training and all old data remain unchanged.')
    return roots, selected, metadata, dict(RNP=len(added))


def merge_delta_sources(task, root, old_sources, baseline_inventory):
    """Publish a new future-use source list, never modify the active selection."""
    inventory = read(root/'migration_inventory.json')
    delta = inventory['delta']
    if digest(baseline_inventory) != delta['baseline_inventory_sha256']:
        raise ValueError('A100_BASELINE_INVENTORY_MISMATCH')
    original = read(old_sources)
    if original['total'] != delta['previous_new_selected_n']:
        raise ValueError('A100_PRIOR_NEW_SOURCE_COUNT_CHANGED')
    sources = original['sources'] + [dict(family=r['family'],root=str(root/r['pt_root']),
        count=len(r['indices']),indices=r['indices']) for r in inventory['pt_roots']]
    seen = set();counts = Counter()
    for source in sources:
        manifest = read(Path(source['root'])/'root_manifest.json')
        indices = source.get('indices',list(range(len(manifest['samples']))))
        if len(indices) != source['count']:raise ValueError('RUNTIME_SELECTION_COUNT_MISMATCH')
        for i in indices:
            uid = manifest['samples'][i]['sample_uid']
            if uid in seen:raise ValueError('DUPLICATE_SELECTED_PT_ACROSS_TRANSFERS')
            seen.add(uid);counts[source['family']] += 1
    if len(seen) != original['total']+inventory['selected_n']:
        raise ValueError('RNP_DELTA_COMBINED_COUNT_MISMATCH')
    data = dict(total=len(seen),sources=sources,counts=dict(counts),training_started=False,
        note='Data synchronization only; current training manifest unchanged.')
    path = task/'all_new_pt_sources.json'
    if path.exists() and read(path) != data:raise ValueError('EXISTING_RUNTIME_SOURCE_LIST_DIFFERS')
    path.write_text(json.dumps(data,indent=2)+'\n')
    print('[RNP_DELTA_POPULATION_READY]',json.dumps(dict(total=len(seen),counts=counts,
        sources=str(path),training_started=False)),flush=True)
    return data


def verify(root):
    root = Path(root).resolve()
    inventory = read(root / 'migration_inventory.json')
    file_count = 0
    for line in (root / 'FILE_SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError('UNSAFE_OR_MISSING_FILE:' + name)
        if digest(path) != expected:
            raise ValueError('TRANSFER_CONTENT_MISMATCH:' + name)
        file_count += 1
    counts, uids = Counter(), set()
    for item in inventory['pt_roots']:
        pt = root / item['pt_root']
        rm = read(pt / 'root_manifest.json')
        if digest(pt / 'root_manifest.json') != item['root_manifest_sha256']:
            raise ValueError('ROOT_MANIFEST_CHANGED')
        artifacts = list(pt.glob('samples/*/artifact_manifest.json'))
        if len(artifacts) != item['root_n'] or rm['n_published'] != item['root_n']:
            raise ValueError('ROOT_COUNT_MISMATCH')
        aidocking = read(root / item['aidocking_root'] / 'root_manifest.json')
        if aidocking['root_build_uid'] != rm['aidocking_root_build_uid']:
            raise ValueError('RESTORED_AIDOCKING_BINDING_MISMATCH')
        for index, expected_uid in zip(item['indices'], item['selected_uids']):
            row = rm['samples'][index]
            if row['sample_uid'] != expected_uid or expected_uid in uids:
                raise ValueError('RESTORED_SELECTION_MISMATCH')
            manifest = pt / 'samples' / row['sample_directory'] / 'artifact_manifest.json'
            if digest(manifest) != row['sample_manifest_sha256']:
                raise ValueError('SAMPLE_MANIFEST_CHANGED')
            am = read(manifest)
            if am['sample_uid'] != expected_uid:
                raise ValueError('SAMPLE_UID_MISMATCH')
            for artifact in am['artifacts']:
                if digest(manifest.parent / artifact['relative_path']) != artifact['content_sha256']:
                    raise ValueError('ARTIFACT_CONTENT_MISMATCH')
            uids.add(expected_uid)
            counts[item['family']] += 1
    if dict(counts) != inventory['counts'] or len(uids) != inventory['selected_n']:
        raise ValueError('RESTORED_POPULATION_MISMATCH')
    print('[NEW_PT_TRANSFER_VERIFIED]', json.dumps(dict(counts=counts, selected_n=len(uids),
          sha256_files=file_count, root=str(root), training_started=False)), flush=True)
    return inventory


def pack(args):
    base = args.source_cache.resolve()
    task = args.workspace.resolve()
    if task.parent != base or (task.exists() and {p.name for p in task.iterdir()} - {'launcher.log'}):
        raise ValueError('NEW_DURABLE_WORKSPACE_REQUIRED')
    is_delta = args.population is not None
    if is_delta:
        roots, selected, evidence, counts = delta_selection(base,args.population,args.baseline_inventory)
    else:
        roots, selected, evidence, counts = selection(base, args.expanded, args.rnp_resume)
    task.mkdir(exist_ok=True)
    inventory = dict(source_cache=str(base), frozen_at=datetime.now().astimezone().isoformat(),
                     counts=counts, selected_n=len(selected), pt_roots=roots,
                     historical_absolute_paths_preserved=True, training_started=False,
                     note='Full immutable roots retained. Use indices/selected_rows to avoid duplicate PT copies.')
    if is_delta:inventory['delta'] = evidence
    (task / 'migration_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    (task / 'selected_rows.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in selected))
    (task / 'registry_snapshot.json').write_text(json.dumps(evidence, indent=2) + '\n')
    shutil.copy2(__file__, task / 'verify_new_pt_transfer.py')
    receiver = 'restore_rnp_delta_a100_from_zos.sh' if is_delta else 'restore_new_pt_a100_from_zos.sh'
    shutil.copy2(Path(__file__).parents[1] / 'scripts'/receiver, task / 'restore_a100.sh')
    if not is_delta:
        old_receiver = base / 'CryptoBench_transfer_2758_20261002_2000/restore_a100_v2.sh'
        (task / 'CRYPTOBENCH_RECEIVER_SHA256').write_text(digest(old_receiver) + '  restore_a100_v2.sh\n')
    files = {}
    for relative in sorted({r[k] for r in roots for k in ('pt_root', 'aidocking_root')}):
        for current, dirs, names in os.walk(base / relative, followlinks=False):
            for name in dirs + names:
                p = Path(current) / name
                if p.is_symlink():
                    raise ValueError('UNEXPECTED_SYMLINK_DEPENDENCY:' + str(p))
                if p.is_file():
                    files[str(p.relative_to(base))] = p
    print('[FROZEN]', json.dumps(dict(counts=counts, files=len(files),
                                   bytes=sum(p.stat().st_size for p in files.values()))), flush=True)
    hashes = {name: digest(path) for name, path in sorted(files.items())}
    (task / 'FILE_SHA256SUMS').write_text(''.join(h + '  ' + n + '\n' for n, h in hashes.items()))
    archive = task / ('RNP_PT_delta.tar.gz' if is_delta else 'DockGen_RNP_PT.tar.gz')
    with archive.open('xb') as output:
        command = ['pigz', '-1', '-p', '2'] if shutil.which('pigz') else ['gzip', '-1']
        compressor = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output)
        try:
            with tarfile.open(fileobj=compressor.stdin, mode='w|', dereference=False) as tar:
                for name, path in sorted(files.items()):
                    if digest(path) != hashes[name]:
                        raise ValueError('SOURCE_CHANGED_DURING_PACKING:' + name)
                    tar.add(path, arcname=name, recursive=False)
                for name in ('migration_inventory.json', 'FILE_SHA256SUMS', 'selected_rows.jsonl', 'registry_snapshot.json'):
                    tar.add(task / name, arcname=name, recursive=False)
        finally:
            compressor.stdin.close()
        if compressor.wait() != 0:
            raise RuntimeError('COMPRESSION_FAILED')
    names = [archive.name, 'migration_inventory.json', 'verify_new_pt_transfer.py', 'restore_a100.sh']
    if not is_delta:names.append('CRYPTOBENCH_RECEIVER_SHA256')
    (task / 'SHA256SUMS').write_text(''.join(digest(task / n) + '  ' + n + '\n' for n in names))
    # A full relocated extraction probe checks archive paths and payload contents.
    probe = task / 'restore_probe'
    probe.mkdir()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            if (Path(member.name).is_absolute() or '..' in Path(member.name).parts
                    or not member.isfile()):
                raise ValueError('UNSAFE_ARCHIVE_MEMBER')
        tar.extractall(probe)
    verify(probe)
    state = dict(stage='LOCAL_CONTENT_VERIFIED', cloud=args.cloud, counts=counts,
                 archive_bytes=archive.stat().st_size, a100_received=False)
    (task / 'transfer_status.json').write_text(json.dumps(state, indent=2) + '\n')
    if args.cloud:
        upload(task, args.cloud)
    else:
        print('[COMPLETE]', json.dumps(state), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', type=Path)
    p.add_argument('--source-cache', type=Path)
    p.add_argument('--expanded', type=Path)
    p.add_argument('--rnp-resume', type=Path)
    p.add_argument('--workspace', type=Path)
    p.add_argument('--population',type=Path,help='Frozen all-PT population for accepted RNP delta')
    p.add_argument('--baseline-inventory',type=Path)
    p.add_argument('--merge-delta',type=Path,help='Restored delta root; publish future-use A100 source list only')
    p.add_argument('--old-sources',type=Path)
    p.add_argument('--cloud')
    p.add_argument('--resume-upload', action='store_true')
    a = p.parse_args()
    if a.verify:
        verify(a.verify)
    elif a.merge_delta:
        if not all((a.workspace,a.old_sources,a.baseline_inventory)):
            p.error('merge-delta requires workspace, old-sources and baseline-inventory')
        merge_delta_sources(a.workspace,a.merge_delta,a.old_sources,a.baseline_inventory)
    elif a.resume_upload:
        if not a.workspace or not a.cloud:
            p.error('resume-upload requires workspace and cloud')
        upload(a.workspace, a.cloud)
    else:
        if not all((a.source_cache,a.workspace)) or (a.population is not None and a.baseline_inventory is None):
            p.error('pack requires source-cache/workspace and delta population/baseline pair')
        if a.population is None and not all((a.expanded,a.rnp_resume)):
            p.error('full pack requires expanded and rnp-resume')
        pack(a)
