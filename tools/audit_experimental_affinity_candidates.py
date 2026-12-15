"""Audit candidate labels without changing the existing training manifest."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


ENDPOINT_CLASS = {'Kd': 0, 'Ki': 1, 'IC50': 2}


def audit(queries_path, manifest_path, old_path, ledger_path, output_dir):
    queries = {q['sample_uid']: q for q in map(json.loads, queries_path.open())}
    manifest = json.loads(manifest_path.read_text())
    old = {r['sample_uid']: r for r in json.loads(old_path.read_text())['rows']}
    rows = manifest['rows']
    assert manifest['training_ready'] is False, 'Candidate labels must remain separate from training'
    assert len({r['sample_uid'] for r in rows}) == len(rows), 'Duplicate PT UID'
    measurements = defaultdict(list)
    selected_keys = set()
    for record in map(json.loads, ledger_path.open()):
        measurements[record['system_key']].append(record)
        selected_keys.add((record['system_key'], record['source'], record['source_record'],
                           record['endpoint'], record['relation'], record['p_value']))
    sources, endpoints, flags, families = Counter(), Counter(), Counter(), Counter()
    ic50_without_assay_context = 0
    preserved = added = 0
    new_values, tail_review = [], []
    new_systems = set()
    examples, example_groups = [], Counter()
    for row in rows:
        q = queries[row['sample_uid']]
        assert row['pt_root'] == q['root'] and row['pt_index'] == q['index'], 'PT index mismatch'
        assert math.isfinite(row['p_value']), 'Nonfinite pAffinity'
        assert row['type_class_id'] == ENDPOINT_CLASS[row['endpoint']], 'Endpoint class mismatch'
        if row['sample_uid'] in old:
            prior = old[row['sample_uid']]
            for key in ('endpoint', 'p_value', 'type_class_id', 'raw_affinity'):
                assert row.get(key) == prior.get(key), 'Existing label changed: ' + key
            preserved += 1
        else:
            assert row['relation'] == '=', 'Censored value must not become an exact scalar'
            identity = (q['system_key'], row['label_source'], row['source_record'],
                        row['endpoint'], row['relation'], row['p_value'])
            assert identity in selected_keys, 'Selected label absent from measurement ledger'
            new_systems.add(q['system_key'])
            new_values.append(row['p_value'])
            if row['p_value'] < 2 or row['p_value'] > 14:
                tail_review.append(row)
            added += 1
            sources[row['label_source']] += 1
            endpoints[row['endpoint']] += 1
            if row['endpoint'] == 'IC50' and not row.get('label_provenance', {}).get('assay_description'):
                ic50_without_assay_context += 1
            flags.update(row.get('quality_flags', []))
            families[q.get('family', q['root'])] += 1
            group = (row['label_source'], row['endpoint'], bool(row.get('quality_flags')))
            if example_groups[group] < 2:
                examples.append(dict(label=row, query=dict(sample_uid=q['sample_uid'],
                                     holo_pdb=q['holo_pdb'], smiles=q['smiles'], inchikey=q['inchikey'],
                                     chain_lengths={k: len(v) for k, v in q['holo_sequences'].items()},
                                     aidocking_sample=q.get('aidocking_sample'))))
                example_groups[group] += 1
    conflict_rows = []
    for key in sorted(new_systems):
        by_endpoint = defaultdict(list)
        for record in measurements[key]:
            if record['relation'] == '=':
                by_endpoint[record['endpoint']].append(record)
        for endpoint, records in by_endpoint.items():
            values = [r['p_value'] for r in records]
            spread = max(values) - min(values)
            if spread > 1:
                conflict_rows.append(dict(system_key=key, endpoint=endpoint,
                                          p_value_range=[min(values), max(values)], spread=spread,
                                          records=records))
    summary = dict(pt_population=len(queries), labeled_pt=len(rows),
                   preserved_old_uid_labels=preserved, new_labeled_pt=added,
                   new_query_systems=len(new_systems), unmatched_pt=len(queries) - len(rows),
                   new_p_value_range=[min(new_values), max(new_values)] if new_values else None,
                   new_pt_tail_values_for_source_review=len(tail_review),
                   new_sources=dict(sources), new_endpoints=dict(endpoints),
                   new_quality_flags=dict(flags), new_families=dict(families),
                   new_ic50_pt_without_assay_description=ic50_without_assay_context,
                   new_system_endpoint_ranges_over_one_p_unit=len(conflict_rows),
                   old_uids_outside_population=sorted(set(old) - set(queries)),
                   training_ready=False,
                   limits=['Query systems are not independent experimental measurements.',
                           'Cross-source duplicates and assay-specific differences are retained.',
                           'BioLiP IC50 may lack assay context; cellular endpoints are not globally ruled out.',
                           'A >1 p-unit range is a review flag, not a new admission threshold.',
                           'Tail-value review does not change or reject source values.',
                           'No existing training manifest or label was changed.'])
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'audit_summary.json').write_text(json.dumps(summary, indent=2))
    (output_dir / 'selected_measurement_examples.json').write_text(json.dumps(examples, indent=2))
    (output_dir / 'tail_value_source_review.json').write_text(json.dumps(tail_review, indent=2))
    with (output_dir / 'measurement_spread_review.jsonl').open('w') as f:
        for row in conflict_rows:
            f.write(json.dumps(row) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--old-manifest', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    audit(args.queries, args.manifest, args.old_manifest, args.ledger, args.output_dir)


if __name__ == '__main__':
    main()
