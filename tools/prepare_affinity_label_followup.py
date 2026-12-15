"""Prepare RNP incremental queries and publish reviewed labels; no training launch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_experimental_affinity_queries import extract


def incremental_queries(queries, registry, old_manifest, output):
    previous = {json.loads(x)['sample_uid'] for x in queries.open() if x.strip()}
    old = {r['sample_uid']: r for r in json.loads(old_manifest.read_text())['rows']}
    pending = [registry]
    visited, rows = set(), {}
    while pending:
        source = pending.pop()
        if str(source) in visited:
            continue
        visited.add(str(source))
        d = json.loads(source.read_text())
        pending.extend(Path(x) for x in d.get('baseline_registries', []))
        for root in d['roots']:
            p = Path(root['pt_root'])
            m = json.loads((p/'root_manifest.json').read_text())
            if len(m['samples']) != root['sample_n']:
                raise ValueError('REGISTRY_COUNT_CHANGED:' + str(p))
            for i, r in enumerate(m['samples']):
                if r['sample_uid'] not in previous:
                    rows[r['sample_uid']] = dict(root=str(p), index=i, raw_sample_id=r['raw_sample_id'],
                                                sample_uid=r['sample_uid'], family='RunsNPoses')
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (output/'pt_queries.jsonl').open('w') as f:
        for row in rows.values():
            q = extract(row)
            q['old_label_uid_match'] = q['sample_uid'] in old
            counts[q['query_status']] += 1
            f.write(json.dumps(q)+'\n')
    summary = dict(new_pt=len(rows), counts=dict(counts), previous_queries=str(queries),
                   registry=str(registry), old_manifest=str(old_manifest), training_started=False)
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    print('[RNP_INCREMENT_QUERIES]', json.dumps(summary), flush=True)
    return summary


def publish(proposed, old_manifest, output):
    from multiflowdock.data_v2.affinity import labeled_rows
    data = json.loads(proposed.read_text())
    _, old_rows = labeled_rows(old_manifest)
    rows = {r['sample_uid']: dict(r) for r in old_rows}
    if len(rows) != len(old_rows):
        raise ValueError('OLD_MANIFEST_DUPLICATE_UID')
    new_n = 0
    for r in data['rows']:
        uid = r['sample_uid']
        if uid in rows:
            for key in ('endpoint', 'p_value', 'type_class_id', 'raw_affinity'):
                if rows[uid].get(key) != r.get(key):
                    raise ValueError('OLD_LABEL_CHANGED:' + uid + ':' + key)
            continue
        if r.get('identity_status') != 'experimental_ligand_and_holo_receptor_match':
            raise ValueError('UNEXPECTED_NEW_LABEL_IDENTITY:' + uid)
        rows[uid] = dict(r)
        new_n += 1
    root_cache = {}
    for r in rows.values():
        root = r['pt_root']
        if root not in root_cache:
            root_cache[root] = json.loads((Path(root)/'root_manifest.json').read_text())
        sample = root_cache[root]['samples'][r['pt_index']]
        if sample['sample_uid'] != r['sample_uid']:
            raise ValueError('PUBLISHED_LABEL_PT_UID_MISMATCH:' + r['sample_uid'])
    output.mkdir(parents=True, exist_ok=False)
    published = dict(schema='terminal_affinity_multisource_labeled_v1', rows=list(rows.values()),
        identity_policy='existing_labels_plus_experimental_exact_pair', split_scope='all_labeled_training_only',
        unknown_assay_policy='retain_flagged', training_ready=True, training_started=False,
        duplicate_policy='retain_trustworthy_apo_variants_no_new_pdb_deduplication',
        label_value_policy={'old': json.loads(old_manifest.read_text()).get('label_value_policy'),
                            'new': 'exact_reported_values_only_no_assay_averaging'},
        old_manifest=str(old_manifest), reviewed_source=str(proposed),
        limits=['Mixed experimental pAffinity, not unified pKd.',
                'Missing assay context remains flagged, not proven biochemical binding.',
                'Multiple apo PT variants do not imply independent measurements.'])
    draft = output/'.manifest.check.json'
    draft.write_text(json.dumps(published, indent=2))
    _, validated = labeled_rows(draft)
    path = output/'manifest.json'
    draft.rename(path)
    summary = dict(old_labeled_pt=len(old_rows), new_labeled_pt=new_n, labeled_pt=len(validated),
        endpoints=dict(Counter(r['endpoint'] for r in validated)),
        unresolved_new_ic50=sum(r.get('assay_context_status')=='ASSAY_CONTEXT_UNRESOLVED' for r in validated),
        old_numeric_labels_changed=0, uid_root_bindings_checked=len(rows), training_started=False,
        training_ready=True, model_or_pt_changed=False, manifest=str(path))
    (output/'summary.json').write_text(json.dumps(summary, indent=2))
    print('[MULTISOURCE_LABELS_READY]', json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='action', required=True)
    inc = s.add_parser('rnp-increment')
    inc.add_argument('--queries', type=Path, required=True)
    inc.add_argument('--registry', type=Path, required=True)
    inc.add_argument('--old-manifest', type=Path, required=True)
    inc.add_argument('--output-dir', type=Path, required=True)
    pub = s.add_parser('publish-reviewed')
    pub.add_argument('--proposed-manifest', type=Path, required=True)
    pub.add_argument('--old-manifest', type=Path, required=True)
    pub.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.action == 'rnp-increment':
        incremental_queries(a.queries, a.registry, a.old_manifest, a.output_dir)
    else:
        publish(a.proposed_manifest, a.old_manifest, a.output_dir)
