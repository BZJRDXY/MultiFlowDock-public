"""Publish a candidate-ID deduplicated view referencing immutable assessments."""
import argparse
import collections
import json
from pathlib import Path

from acquire_sources import publish_json, stamp


def delivery_index(root, output, baseline, overlays, frozen_runs, view_path):
    """Reference existing audited assets; never infer canonical identity or labels."""
    output.mkdir(parents=True, exist_ok=False)
    filenames = {'可收录': 'collectable.jsonl', '候选待确认': 'candidates.jsonl',
                 '明确不符合': 'rejected_relations.jsonl'}
    streams = {key: (output / (name + '.partial')).open('x', encoding='utf-8')
               for key, name in filenames.items()}
    counts, source_counts, graph_counts = (collections.Counter() for _ in range(3))
    kinds, delivery, raw_assets = collections.Counter(), collections.Counter(), set()
    last_audit, audit_records = None, {}
    try:
        for cid, (original, original_path) in baseline.items():
            rec, assessment = overlays.get(cid, (original, original_path))
            metadata_path = root / rec['metadata']
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            if metadata['candidate_id'] != cid or metadata['source'] != rec['source']:
                raise ValueError('Metadata identity disagrees with assessment: ' + cid)
            folder = root / rec['original_directory']
            if metadata_path.parent != folder:
                raise ValueError('Assessment refers to inconsistent coordinate attempt: ' + cid)
            audit_path = folder.parent / 'coordinate_audit.json'
            if audit_path != last_audit:
                audit_records = {r['candidate_id']: r for r in json.loads(audit_path.read_text(encoding='utf-8'))['records']}
                last_audit = audit_path
            audit = audit_records[cid]
            assets = {}
            for name in ('apo_protein.cif', 'holo_protein.cif', 'ligand_observed.cif',
                         'environment.cif', 'residue_mapping.tsv', 'ligand_atom_mapping.tsv',
                         'ligand_bound.sdf', 'apo_to_holo_transform.json'):
                path = folder / name
                assets[name] = dict(path=str(path.relative_to(root)),
                                    bytes=path.stat().st_size if path.is_file() else 0)
            triple_present = all(assets[name]['bytes'] > 0 for name in
                                 ('apo_protein.cif', 'holo_protein.cif', 'ligand_observed.cif'))
            native_pass = (triple_present and rec['coordinate_status'] == 'PASS'
                           and audit['coordinate_status'] == 'PASS'
                           and all(audit.get(role, {}).get('atoms', 0) > 0
                                   for role in ('apo', 'holo', 'ligand')))
            raw = {role: metadata.get(role + '_asset') for role in ('apo', 'holo')}
            if native_pass:
                for path in raw.values():
                    if not path or not (root / path).is_file() or not (root / path).stat().st_size:
                        raise ValueError('Native audit has a missing raw asset: ' + cid)
                    raw_assets.add(path)
            status = rec['collection_status']
            if status == '可收录' and not native_pass:
                raise ValueError('Collectable relation lacks existing audited assets: ' + cid)
            source = metadata['source_record']
            annotation = source.get('annotation', {})
            kind = ('boundary_or_ion' if annotation.get('ligand_is_ion') or metadata.get('receptor_scope') == 'boundary'
                    else source.get('scope', 'unclassified'))
            flags = sorted({s for s in (metadata.get('reasons') or []) + (rec.get('annotations') or []) if s})
            row = dict(candidate_id=cid, source=rec['source'], source_release=source['source_release'],
                target_kind=kind, holo_entry=source['holo_entry'], apo_entry=source['apo_entry'],
                ligand_ccd=annotation.get('ligand_ccd_code', source.get('query_ccd')),
                source_reference=source.get('production_source_reference'), metadata_ref=rec['metadata'],
                raw_source_asset_refs=raw, coordinate_assets=assets,
                coordinate_evidence=dict(audit_ref=str(audit_path.relative_to(root)),
                    cached_native_audit_status=audit['coordinate_status'], current_triple_files_present=triple_present,
                    existing_audit_and_file_presence_supported=native_pass,
                    scope='Existing audit reused; current paths/lengths checked; raw coordinates and checksums not reprocessed'),
                baseline_assessment_ref=original_path, latest_verified_assessment_ref=assessment,
                collection_status=status, relation_support=rec['relation_support'],
                relation_type=rec.get('relation_type'), site_occupancy_status=rec['site_occupancy_status'],
                graph_status=rec['graph_status'], chemical_review_signals=rec.get('chemical_review_signals', []),
                definite_problems=rec.get('definite_problems', []), annotations=flags,
                coordinate_contract=metadata.get('coordinate_contract'),
                correspondence_ref=rec['metadata'], site_evidence_ref=assessment,
                validation_snapshot_changes=rec.get('validation_snapshot_changes'),
                independent_experimental_pair=rec.get('independent_experimental_pair'),
                error=rec.get('error'))
            streams[status].write(json.dumps(row, ensure_ascii=False) + '\n')
            counts[status] += 1; source_counts[rec['source']] += 1; graph_counts[rec['graph_status']] += 1
            kinds[kind] += 1; delivery['existing_native_audit_and_assets_supported' if native_pass else 'coordinate_assets_or_audit_pending'] += 1
    finally:
        for stream in streams.values():
            stream.close()
    for name in filenames.values():
        (output / (name + '.partial')).rename(output / name)
    report = dict(completed_at=stamp(), source_requests=len(baseline), unique_candidate_ids=len(baseline),
        collection_counts=dict(counts), source_counts=dict(source_counts), graph_counts=dict(graph_counts),
        target_kind_counts=dict(kinds), coordinate_delivery_counts=dict(delivery),
        referenced_distinct_raw_assets=len(raw_assets), frozen_completed_runs=frozen_runs,
        verified_view_ref=str(view_path.relative_to(root)), files=filenames,
        scope='Frozen completed production requests plus verified candidate-ID overlays. Relative references only; source files, labels and coordinates unchanged. No cross-source canonical deduplication, raw re-audit, coordinate completion, new source requests, PT or training.')
    publish_json(output / 'inventory.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--recovery', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verified-recovery', type=Path, action='append', default=[],
                   help='Additional bounded recovery verification receipts; original assessments remain immutable')
    p.add_argument('--completed-runs-only', action='store_true',
                   help='Freeze only complete, exited and unlocked production runs')
    p.add_argument('--delivery-output', type=Path,
                   help='New derived delivery index directory; requires --completed-runs-only')
    args = p.parse_args()
    if args.delivery_output and not args.completed_runs_only:
        raise ValueError('Delivery snapshot requires fully completed production runs')
    if args.delivery_output and (args.delivery_output.exists() or args.output.exists()):
        raise FileExistsError('Preserve existing delivery/view outputs')
    # Snapshot completed receipt paths first. Active microbatches are excluded.
    paths = sorted((args.root / 'production').glob('*/receipts/*.json'))
    frozen_runs = []
    if args.completed_runs_only:
        from continue_production import parent_ready
        completed = set()
        for run in sorted({p.parents[1] for p in paths}):
            ready, proof = parent_ready(run)
            if ready:
                if args.delivery_output and proof['failed_batches']:
                    raise ValueError('Failed production requests need an explicit delivery ledger: ' + str(run))
                completed.add(run)
                frozen_runs.append(dict(run=str(run.relative_to(args.root)), completion_gate=proof,
                    queue_ref=str((run / 'queue_inventory.json').relative_to(args.root)),
                    execution_config_ref=str((run / 'execution_config.json').relative_to(args.root))))
        paths = [p for p in paths if p.parents[1] in completed]
    baseline = {}
    for path in paths:
        receipt = json.loads(path.read_text())
        if receipt['state'] != 'COMPLETE':
            continue
        assessment = args.root / receipt['assessment']
        for rec in json.loads(assessment.read_text())['records']:
            cid = rec['candidate_id']
            if cid in baseline:
                raise ValueError('Duplicate formal candidate ID: ' + cid)
            baseline[cid] = (rec, str(assessment.relative_to(args.root)))
    overlays = {}
    graph = args.recovery / 'graph_flags/verified_overlay.json'
    for rec in json.loads(graph.read_text())['records']:
        overlays[rec['candidate_id']] = (rec, str(graph.relative_to(args.root)))
    for name in ('validation20', 'ordinary20', 'context20'):
        run = args.recovery / name
        verification = run / ('context_recovery_validation.json' if name=='context20' else 'scoped_recovery_validation.json')
        proof = json.loads(verification.read_text())
        if proof['requests'] != 20:
            raise ValueError('Expected fixed twenty-record verification: ' + name)
        for receipt_path in sorted((run/'receipts').glob('*.json')):
            receipt = json.loads(receipt_path.read_text())
            if receipt['state'] != 'COMPLETE':
                raise ValueError('Unverified recovery failure')
            assessment = args.root / receipt['assessment']
            for rec in json.loads(assessment.read_text())['records']:
                overlays[rec['candidate_id']] = (rec, str(assessment.relative_to(args.root)))
    for verification in args.verified_recovery:
        proof = json.loads(verification.read_text())
        if len(proof['records']) != proof['requests']:
            raise ValueError('Additional recovery verification count mismatch')
        seen = set()
        for item in proof['records']:
            cid = item['candidate_id']
            if cid in seen:
                raise ValueError('Duplicate additional recovery candidate ID')
            seen.add(cid)
            assessment = args.root / item['assessment']
            records = {r['candidate_id']:r for r in json.loads(assessment.read_text())['records']}
            rec = records[cid]
            if rec['coordinate_status'] != 'PASS' or rec['relation_support'] != item['relation_after']:
                raise ValueError('Additional verification disagrees with authoritative assessment')
            overlays[cid] = (rec, str(assessment.relative_to(args.root)))
    counts = collections.Counter(rec['collection_status'] for rec,_ in baseline.values())
    before = dict(counts)
    transitions = collections.Counter()
    indexed = []
    for cid,(rec,path) in sorted(overlays.items()):
        old, old_path = baseline[cid]
        counts[old['collection_status']] -= 1
        counts[rec['collection_status']] += 1
        transitions[(old['relation_support'],rec['relation_support'])] += 1
        indexed.append(dict(candidate_id=cid,baseline_assessment=old_path,latest_verified_assessment=path,
            collection_before=old['collection_status'],collection_after=rec['collection_status'],
            relation_before=old['relation_support'],relation_after=rec['relation_support']))
    if sum(counts.values()) != len(baseline):
        raise ValueError('Overlay inflated source-request total')
    delivery = None
    if args.delivery_output:
        delivery = delivery_index(args.root, args.delivery_output, baseline, overlays, frozen_runs, args.output)
        if delivery['collection_counts'] != dict(counts):
            raise ValueError('Delivery index and verified view counts disagree')
    publish_json(args.output,dict(checked_at=stamp(),completed_formal_requests=len(baseline),
        original_collection_counts=before,verified_collection_counts=dict(counts),
        verified_overlay_unique_candidate_ids=len(overlays),
        new_collectable=sum(r['collection_before']!='可收录' and r['collection_after']=='可收录' for r in indexed),
        relation_transitions=[dict(before=k[0],after=k[1],count=v) for k,v in transitions.items()],
        scope='Derived view only; original and recovery assessment files remain authoritative; fixed engineering repeats never increase production population. Candidate ID deduplication does not assert cross-source canonical structure equivalence.',
        overlays=indexed, **(dict(frozen_completed_runs=frozen_runs,
            delivery_inventory=str((args.delivery_output/'inventory.json').relative_to(args.root))) if args.delivery_output else {})))
    print(json.dumps(dict(completed_formal_requests=len(baseline),verified_counts=dict(counts),
        overlay_unique_candidate_ids=len(overlays)),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
