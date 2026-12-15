#!/usr/bin/env python3
"""Verify a relocated CryptoBench transfer without importing torch or changing data."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    root=p.parse_args().root.resolve();inventory=json.loads((root/'migration_inventory.json').read_text())
    count=0
    for line in (root/'FILE_SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);path=root/name
        if not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file():
            raise ValueError('INVALID_TRANSFER_FILE:'+name)
        if digest(path)!=expected:raise ValueError('CONTENT_MISMATCH:'+name)
        count+=1
        if count%10000==0:print('[HASH_VERIFIED]',count,flush=True)
    for link in inventory['symlinks']:
        path=root/link['relative_path']
        if (not path.is_symlink() or os.readlink(path)!=link['target'] or
            not path.exists() or not path.resolve().is_relative_to(root)):
            raise ValueError('BROKEN_OR_CHANGED_SYMLINK:'+str(path))
    folds=Counter();ids=set()
    for item in inventory['pt_roots']:
        pt=root/item['relative_path'];rm=json.loads((pt/'root_manifest.json').read_text())
        manifests=list(pt.glob('samples/*/artifact_manifest.json'))
        if len(manifests)!=item['n'] or rm['n_published']!=item['n']:raise ValueError('ROOT_COUNT_MISMATCH')
        aidocking=pt.parent/'workspace/aidocking_v2'
        if json.loads((aidocking/'root_manifest.json').read_text())['root_build_uid']!=rm['aidocking_root_build_uid']:
            raise ValueError('AIDOCKING_BINDING_MISMATCH')
        for manifest in manifests:
            sid=json.loads(manifest.read_text())['raw_sample_id']
            if sid in ids:raise ValueError('DUPLICATE_SAMPLE:'+sid)
            ids.add(sid);folds[item['fold']]+=1
    if len(ids)!=2758 or folds!=Counter(inventory['fold_counts']):raise ValueError('TOTAL_OR_SPLIT_MISMATCH')
    print('[CRYPTOBENCH_TRANSFER_VERIFIED]',json.dumps(dict(samples=len(ids),train=len(ids)-folds['test'],
        test=folds['test'],folds=dict(folds),sha256_files=count,symlinks=len(inventory['symlinks']),
        root=str(root),training_started=False)),flush=True)


if __name__=='__main__':main()
