"""PDB-ID-only legacy affinity labels; retain all matching PTs for training."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiflowdock.data.cache_dataset import (
    _parse_pdbbind_affinity_index, _infer_pdb_id_from_complex_id)


def holo_pdb_id(raw_id):
    # CryptoBench IDs explicitly encode apo first, holo second.
    if raw_id.startswith('CB_'):
        match = re.match(r'^CB_[0-9][a-zA-Z0-9]{3}_[^_]+_([0-9][a-zA-Z0-9]{3})_',raw_id)
        return match.group(1).lower() if match else ''
    return _infer_pdb_id_from_complex_id(raw_id)


def discover_roots(bases):
    roots=[]
    for base in bases:
        for directory, dirs, files in os.walk(base):
            # AIDocking intermediates and restore-test mirrors aren't new PT data.
            dirs[:]=[d for d in dirs if d not in ('samples','workspace','restore_probe','__pycache__')]
            if 'root_manifest.json' not in files:
                continue
            root=Path(directory)
            m=json.loads((root/'root_manifest.json').read_text())
            if m.get('profile')=='generator_training' and m.get('contract_version')=='coflowdock-pt-v2-manifest-5':
                roots.append(root.resolve())
    return sorted(set(roots))


def build(index, roots):
    if not index.is_file():
        raise FileNotFoundError(index)
    labels = _parse_pdbbind_affinity_index(index)
    if not labels:
        raise ValueError('EMPTY_PDBBIND_INDEX')
    rows, excluded, root_counts = [], Counter(), {}
    endpoint_names = {'kd': 'Kd', 'ki': 'Ki', 'ic50': 'IC50'}
    for root in roots:
        manifest = json.loads((root/'root_manifest.json').read_text(encoding='utf8'))
        counts = Counter()
        for i, sample in enumerate(manifest['samples']):
            # Existing dataset IDs begin with the holo entry, not the apo entry.
            pdb = holo_pdb_id(sample['raw_sample_id'])
            label = labels.get(pdb)
            if label is None:
                excluded['no_pdbbind_label' if pdb else 'holo_pdb_id_unresolved'] += 1
                continue
            value = float(label['p_affinity'])
            if not math.isfinite(value):
                raise ValueError('NONFINITE_PDBBIND_LABEL:' + pdb)
            artifact = json.loads((root/'samples'/sample['sample_directory']/'artifact_manifest.json').read_text())
            endpoint = endpoint_names[label['affinity_type']]
            raw = label['raw_affinity']
            relation = next((s for s in ('=', '<', '>', '~') if s in raw), 'unspecified')
            rows.append(dict(pt_root=str(root), pt_index=i, sample_uid=sample['sample_uid'],
                raw_sample_id=sample['raw_sample_id'], pdb=pdb, endpoint=endpoint,
                p_value=value, type_class_id=label['affinity_type_class_id'],
                raw_affinity=raw, relation=relation, label_source=label['raw_line'],
                ligand_identity_uid=artifact['ligand_identity_uid'],
                identity_status='pdb_id_only', split='train'))
            counts[endpoint] += 1
        root_counts[str(root)] = dict(counts)
    if not rows:
        raise ValueError('NO_MATCHING_PT_LABELS')
    manifest = dict(schema='terminal_affinity_labeled_pt_v1', rows=rows,
        reference=str(index), reference_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        identity_policy='pdb_id_only', split_scope='all_labeled_training_only',
        duplicate_policy='retain_all_matching_pt_rows',
        label_value_policy='published_index_pAffinity_as_legacy_including_qualifiers',
        type_classes=['Kd_Ki_like', 'IC50_like'], independent_validation=False)
    summary = dict(training_pt_count=len(rows), unique_pdb_count=len({r['pdb'] for r in rows}),
        endpoints=dict(Counter(r['endpoint'] for r in rows)),
        relations=dict(Counter(r['relation'] for r in rows)), per_root=root_counts,
        excluded=dict(excluded), validation_samples=0, test_samples=0,
        label_index_entries=len(labels), identity_policy=manifest['identity_policy'])
    return manifest, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--index', type=Path, required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--pt-roots', type=Path, nargs='+')
    group.add_argument('--scan-cache-roots', type=Path, nargs='+')
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    if a.output_dir.exists():
        raise FileExistsError(a.output_dir)
    roots=a.pt_roots if a.pt_roots else discover_roots(a.scan_cache_roots)
    manifest, summary = build(a.index, roots)
    summary['scanned_pt_roots']=[str(p) for p in roots]
    a.output_dir.mkdir(parents=True)
    for name, obj in [('manifest.json', manifest), ('summary.json', summary)]:
        (a.output_dir/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
