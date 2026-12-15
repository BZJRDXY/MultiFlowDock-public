"""Count existing relation assessments and group backlog without rereading CIFs."""
import argparse
import collections
import json
from pathlib import Path
from acquire_sources import publish_json, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    totals, blockers, overlap, axes, groups = (collections.Counter() for _ in range(5))
    seen, candidates, all_records, eligible = set(), [], [], []
    for run in sorted((args.root / 'production').iterdir()):
        if not run.is_dir() or not (run/'queue_inventory.json').exists():
            continue
        for path in sorted((run/'receipts').glob('*.json')):
            receipt = json.loads(path.read_text())
            if receipt['state'] != 'COMPLETE':
                continue
            assessment_path = args.root / receipt['assessment']
            result = json.loads(assessment_path.read_text())
            batch_candidates = []
            for rec in result['records']:
                cid = rec['candidate_id']
                if cid in seen:
                    raise ValueError('Duplicate formal request identity: ' + cid)
                seen.add(cid)
                totals[rec['collection_status']] += 1
                metadata_path = args.root / rec['metadata']
                m = json.loads(metadata_path.read_text())
                source = m['source_record']
                annotation = source.get('annotation', {})
                kind = 'boundary_or_ion' if annotation.get('ligand_is_ion') or m.get('receptor_scope') == 'boundary' else source.get('scope', 'unclassified')
                folder = metadata_path.parent
                size = (folder/'holo_protein.cif').stat().st_size if (folder/'holo_protein.cif').exists() else 0
                scale = 'large_ge_5MiB' if size >= 5*2**20 else 'medium_ge_1MiB' if size >= 2**20 else 'small_lt_1MiB'
                row = dict(record=rec, metadata=str(metadata_path.relative_to(args.root)), source_record=source,
                           source=rec['source'], source_kind=kind, structure_scale=scale, holo_view_bytes=size,
                           assessment=str(assessment_path.relative_to(args.root)))
                all_records.append(row)
                batch_candidates.append(row)
                if rec['collection_status'] != '候选待确认':
                    continue
                reasons = set(x for x in (rec.get('annotations') or []) if x)
                reasons.update(rec.get('occupancy_review_reasons') or [])
                if rec.get('error'): reasons.add(rec['error'])
                if not rec['observed_coordinate_set']:
                    error = rec.get('error') or 'audit_pending'
                    if 'SOURCE_SNAPSHOT_PENDING:' in error: error='SOURCE_SNAPSHOT_PENDING'
                    main_reason = 'observed_coordinates_unavailable:' + error
                elif rec['relation_support'] != 'SUPPORTED':
                    if any('CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED' in x or 'AMBIGUOUS' in x for x in reasons):
                        main_reason = 'chain_group_correspondence_unresolved'
                    elif rec.get('site_mapping_evidence',{}).get('paired_observed_contact_residues',0)==0:
                        main_reason = 'mapped_target_contacts_unavailable'
                    elif rec.get('identity_review_reason'):
                        main_reason = 'weak_chain_identity'
                    elif not rec.get('independent_experimental_pair'):
                        main_reason = 'independent_experimental_pair_unconfirmed'
                    else:
                        main_reason = 'mapped_target_contacts_unavailable'
                elif rec['site_occupancy_status'] == 'UNKNOWN':
                    main_reason = 'foreign_component_role_unknown' if 'FOREIGN_SITE_COMPONENT_ROLE_UNCONFIRMED' in reasons else 'site_visibility_or_mapping_unknown'
                elif rec.get('chemical_review_signals'):
                    main_reason = 'chemical_review_only_with_supported_relation_and_apo'
                else:
                    main_reason = 'unclassified_gate'
                row['primary_blocker'] = main_reason
                candidates.append(row)
                blockers[main_reason] += 1
                overlap.update(reasons)
                axes[(rec['source'], kind, scale, rec['relation_support'], rec['site_occupancy_status'], rec['graph_status'])] += 1
                groups[(main_reason, source['holo_entry'], source['apo_entry'], annotation.get('ligand_ccd_code', source.get('query_ccd')))] += 1
            if len(batch_candidates) == 10 and all(x['record']['observed_coordinate_set'] and x['record']['graph_status'] in ('complete','partial') for x in batch_candidates):
                eligible.append(dict(manifest=str((run/'queue'/(receipt['name']+'.json')).relative_to(args.root)),
                                     assessment=str(assessment_path.relative_to(args.root)), source=receipt['source'],
                                     max_holo_bytes=max(x['holo_view_bytes'] for x in batch_candidates),
                                     accepted=sum(x['record']['collection_status']=='可收录' for x in batch_candidates),
                                     candidate=sum(x['record']['collection_status']=='候选待确认' for x in batch_candidates),
                                     holo_entries=sorted(set(x['source_record']['holo_entry'] for x in batch_candidates))))
    summary = dict(checked_at=stamp(), relation_count=len(seen), collection_counts=dict(totals), candidate_count=len(candidates),
                   primary_blockers=dict(blockers), overlapping_reasons=dict(overlap),
                   axes=[dict(source=k[0],kind=k[1],scale=k[2],relation=k[3],apo=k[4],graph=k[5],count=v) for k,v in axes.items()],
                   largest_groups=[dict(primary=k[0],holo=k[1],apo=k[2],ccd=k[3],count=v) for k,v in groups.most_common(30)],
                   scan_scope='Existing completed production assessments/metadata only; no CIF parse, download or new acceptance decision',
                   eligible_cached_ten_record_batches=len(eligible))
    publish_json(args.output/'summary.json', summary)
    publish_json(args.output/'candidates.json', candidates)
    publish_json(args.output/'benchmark_eligible_batches.json', eligible)
    print(json.dumps({k:summary[k] for k in ('relation_count','collection_counts','primary_blockers','eligible_cached_ten_record_batches')},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
