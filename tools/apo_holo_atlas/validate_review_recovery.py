"""Validate scoped query-chain recovery and prepare a fixed ordinary-ligand probe."""
import argparse
import collections
import json
from pathlib import Path

from acquire_sources import publish_json, stamp


def validate(root, run, baseline):
    old = {x['candidate']['candidate_id']: x['baseline'] for x in baseline}
    transitions = collections.Counter()
    sites = collections.Counter()
    details = []
    for receipt_path in sorted((run / 'receipts').glob('*.json')):
        receipt = json.loads(receipt_path.read_text())
        if receipt['state'] != 'COMPLETE':
            raise ValueError('Validation stage failed: ' + receipt['name'])
        for rec in json.loads((root / receipt['assessment']).read_text())['records']:
            prev = old[rec['candidate_id']]
            a, b = root / prev['original_directory'], root / rec['original_directory']
            for name in ('holo_protein.cif', 'apo_protein.cif', 'ligand_observed.cif', 'environment.cif', 'ligand_bound.sdf'):
                pa, pb = a / name, b / name
                if pa.exists() != pb.exists() or pa.exists() and pa.read_bytes() != pb.read_bytes():
                    raise ValueError('Native asset changed: ' + rec['candidate_id'] + ':' + name)
            m = json.loads((b / 'metadata.json').read_text())
            scope = m['source_record']['query_chain_recovery_scope']
            pair = scope['recovered_source_declared_query_pair']
            if len(m['chain_mapping']) != 1:
                raise ValueError('Recovery must have exactly one source-declared pair')
            mapping = m['chain_mapping'][0]
            if pair != [mapping['holo_chain'], mapping['apo_chain']]:
                raise ValueError('Recovered chain differs from source-declared query')
            if m['holo_assembly']['operators'][pair[0]]['source_auth_asym_id'] != m['source_record']['query_auth_chain']:
                raise ValueError('Query author chain differs')
            if m['apo_asset'] != json.loads((a / 'metadata.json').read_text())['apo_asset']:
                raise ValueError('Apo source revision changed')
            transitions[(prev['relation_support'], rec['relation_support'])] += 1
            sites[rec['site_occupancy_status']] += 1
            details.append(dict(candidate_id=rec['candidate_id'], before=prev['collection_status'], after=rec['collection_status'],
                relation_before=prev['relation_support'], relation_after=rec['relation_support'],
                contacts_before=prev['site_mapping_evidence']['paired_observed_contact_residues'],
                contacts_after=rec['site_mapping_evidence']['paired_observed_contact_residues'],
                site_evidence=rec['site_mapping_evidence']))
    status = json.loads((run / 'status.json').read_text())
    if status['accounted_requests'] != status['total_requests'] or len(details) != status['total_requests']:
        raise ValueError('Validation incomplete')
    report = dict(checked_at=stamp(), requests=len(details), native_asset_byte_equivalent=len(details),
        source_declared_pair_verified=len(details), relation_transitions=[dict(before=k[0],after=k[1],count=v) for k,v in transitions.items()],
        site_counts=dict(sites), new_collectable=sum(r['after']=='可收录' and r['before']!='可收录' for r in details), records=details)
    publish_json(run / 'scoped_recovery_validation.json', report)
    return {k:v for k,v in report.items() if k!='records'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--recovery', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--prepare-ordinary', type=Path)
    args = p.parse_args()
    baseline = json.loads((args.recovery / 'baseline_index.json').read_text())
    print(json.dumps(validate(args.root,args.run,baseline),ensure_ascii=False),flush=True)
    if args.prepare_ordinary:
        # Freeze by input metadata, never by a newly observed recovery outcome.
        bins = collections.defaultdict(list)
        for row in baseline:
            if row['source_kind'] != 'protein_small_molecule':
                continue
            m = json.loads((args.root / row['baseline']['metadata']).read_text())
            query = row['group_key'][-2]
            contacts = row['baseline']['site_mapping_evidence']['missing_contact_residues']
            scope = 'query_only_contacts' if contacts and all(k[0]==query for k in contacts) else 'other_chain_contacts'
            size = (args.root / row['baseline']['original_directory'] / 'holo_protein.cif').stat().st_size
            scale = 'large' if size >= 2**20 else 'small'
            bins[(scope,scale,row['candidate']['holo_entry'])].append(row)
        selected = []
        while len(selected) < 20:
            available = [v for _,v in sorted(bins.items()) if v]
            if not available:
                break
            for group in available:
                if len(selected)==20:
                    break
                selected.append(group.pop(0))
        (args.prepare_ordinary / 'queue').mkdir(parents=True,exist_ok=False)
        batches = []
        for i in range(0,len(selected),10):
            name = f'ordinary-{i//10:03d}'
            manifest = args.prepare_ordinary / 'queue' / (name+'.json')
            publish_json(manifest,dict(candidates=[x['candidate'] for x in selected[i:i+10]]))
            batches.append(dict(name=name,source='AHoJ-DB',count=len(selected[i:i+10]),manifest=str(manifest)))
        publish_json(args.prepare_ordinary / 'queue_inventory.json',dict(request_count=len(selected),batches=batches,engineering_only=True,
            selection='Existing ordinary-small-molecule queue only; fixed round-robin source holo/scale and query-only versus other-chain contact gaps; no recovery outcome selection'))
        publish_json(args.prepare_ordinary / 'selection.json',selected)


if __name__ == '__main__':
    main()
