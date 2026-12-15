"""Publish the fixed October20 PLINDER context recovery, without rerunning it.

Task-specific immutable delta. Uses the approved replay audits and original
parent records; never edits coordinates, scientific review code, or old releases.
"""
import collections
import copy
import csv
import json
from pathlib import Path
import resource
import sys
import time

from acquire_sources import publish_json, source_lock, stamp
from publish_existing_resume import assessments, identity_keys


def read(p):
    return json.loads(p.read_text())


def main():
    root, work, out = map(Path, sys.argv[1:4])
    start, cpu = time.monotonic(), time.process_time()
    parent = root / read(work / 'task_config.json')['parent']
    base = Path(read(parent / 'inventory.json')['parent_release'])
    assert (parent / 'release_complete.json').is_file()
    assert (root / 'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested').is_file()
    completion = read(work / 'plinder_representatives7/completion.json')
    assert completion['processed'] == completion['selected'] == 7
    changes = {d['candidate_id']: d for d in completion['details']
               if d['before'] == '候选待确认' and d['after'] == '可收录'}
    assert len(changes) == 3
    assert all(d['before'] == d['after'] for d in completion['details']
               if d['candidate_id'] not in changes)
    with source_lock(work / 'task.lock'):
        out.mkdir(exist_ok=False)
        # One original candidate partition read, not a new full-population audit.
        records = {}
        with (base / 'candidates.jsonl').open() as f:
            for line in f:
                if not any(cid in line for cid in changes):
                    continue
                x = json.loads(line)
                if x['candidate_id'] in changes:
                    records[x['candidate_id']] = x
                if len(records) == len(changes):
                    break
        with (parent / 'relation_overlay.jsonl').open() as f:
            for line in f:
                x = json.loads(line)
                if x['candidate_id'] in changes:
                    records[x['candidate_id']] = x
        assert set(records) == set(changes)
        updates, validations = {}, []
        for cid, d in changes.items():
            m = read(root / d['current_metadata'])
            rec = assessments(root / d['current_assessment'])[cid]
            audit = assessments(root / d['current_audit'])[cid]
            assert d['native_audit'] == audit['coordinate_status'] == 'PASS'
            assert d['original_observed_atoms_preserved'] is True
            assert rec['collection_status'] == '可收录' and rec['relation_support'] == 'SUPPORTED'
            assert rec['site_occupancy_status'] in ('SITE_APO_SUPPORTED', 'SITE_APO_WITH_ENVIRONMENT')
            assert rec['site_mapping_evidence']['complete_visible_selected_site']
            assert rec['independent_experimental_pair'] and not rec['definite_problems']
            assert all(v.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for v in rec['chemical_review_signals'])
            old_m = read(root / d['original_metadata'])
            for role in ('holo', 'apo'):
                assert m[role + '_asset'] == old_m[role + '_asset']
                assert m[role + '_assembly'] == old_m[role + '_assembly']
            ann, old_ann = (v['source_record']['annotation'] for v in (m, old_m))
            for field in ('ligand_instance_chains', 'ligand_ccd_code'):
                assert ann[field] == old_ann[field]
            assert m['source_record']['native_context_chain_recovery']['original_link'] == old_m['source_record']['link']
            x = copy.deepcopy(records[cid])
            assert x['collection_status'] == '候选待确认'
            previous = copy.deepcopy(x)
            for field in ('collection_status', 'relation_support', 'relation_type', 'site_occupancy_status',
                          'graph_status', 'chemical_review_signals', 'definite_problems', 'annotations',
                          'independent_experimental_pair', 'error', 'ancillary_graph_algorithm_review', 'graph_review_scope'):
                if field in rec:
                    x[field] = rec[field]
            folder = (root / d['current_metadata']).parent
            assets = {p.name: dict(path=str(p.relative_to(root)), bytes=p.stat().st_size)
                      for p in folder.iterdir() if p.is_file() and p.name != 'metadata.json'}
            assert all(assets[n]['bytes'] for n in ('apo_protein.cif', 'holo_protein.cif', 'ligand_observed.cif', 'residue_mapping.tsv'))
            x.update(metadata_ref=d['current_metadata'], coordinate_assets=assets,
                     latest_verified_assessment_ref=d['current_assessment'], correspondence_ref=d['current_metadata'],
                     site_evidence_ref=d['current_assessment'], current_release_ref=str(out.relative_to(root)),
                     prior_release_record=dict(metadata_ref=previous['metadata_ref'],
                         assessment_ref=previous['latest_verified_assessment_ref'], coordinate_evidence=previous['coordinate_evidence']),
                     coordinate_evidence=dict(audit_ref=d['current_audit'], cached_native_audit_status='PASS',
                         current_triple_files_present=True, existing_audit_and_file_presence_supported=True,
                         scope='Original replay per-atom preservation assertions and native audit PASS; added unique native context only.'))
            updates[cid] = dict(record=x, detail=d, metadata=m, review=rec, keys=identity_keys(m))
            validations.append(dict(candidate_id=cid, complete_target_and_holo_atoms_preserved=True,
                original_apo_atoms_preserved=True, audit=d['current_audit'], site_evidence=rec['site_mapping_evidence'],
                recovered_context=m['source_record']['native_context_chain_recovery']))
        with (out / 'relation_overlay.jsonl').open('x') as f:
            for cid in sorted(updates):
                f.write(json.dumps(updates[cid]['record'], ensure_ascii=False) + '\n')
        # Materialize the compatible access view once. No full CIF or asset hash.
        counts, seen, targets = collections.Counter(), set(), {}
        accepted_versions, accepted_pairs = set(), set()
        with (parent / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as source, \
                (out / 'asset_relation_index.csv').open('x', encoding='utf-8-sig', newline='') as dest:
            reader = csv.DictReader(source)
            writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                cid = row['candidate_id']
                assert cid not in seen
                seen.add(cid)
                if cid in updates:
                    u = updates[cid]; rec = u['review']; tk, pk = u['keys']
                    assert row['collection_status'] == '候选待确认'
                    assert row['metadata_ref'] == u['detail']['original_metadata']
                    assert row['whole_target_reference_key'] == tk
                    row.update(baseline_collection_status=row['collection_status'], collection_status='可收录',
                        action='approved_unique_native_context_recovery', declared_relation_reference_key=pk,
                        relation_support=rec['relation_support'], site_occupancy_status=rec['site_occupancy_status'],
                        graph_status=rec['graph_status'], metadata_ref=u['detail']['current_metadata'],
                        assessment_ref=u['detail']['current_assessment'], audit_ref=u['detail']['current_audit'])
                    axes = set(filter(None, row['issue_axes'].split(';')))
                    axes -= {'site_apo_evidence_unknown', 'relation_correspondence_unresolved'}
                    row['issue_axes'] = ';'.join(sorted(axes))
                writer.writerow(row)
                counts[row['collection_status']] += 1
                if row['collection_status'] != '可收录':
                    continue
                accepted_versions.update((row['holo_version_asset'], row['apo_version_asset']))
                accepted_pairs.add(row['declared_relation_reference_key'])
                tk = row['whole_target_reference_key']
                if tk not in targets:
                    targets[tk] = dict(source=row['source'], holo_version_asset=row['holo_version_asset'],
                        model=row['holo_model'], assembly=row['holo_assembly'], target_instances=row['declared_target_instances'],
                        metadata_ref=row['metadata_ref'], ligand_observed_cif=str(Path(row['metadata_ref']).parent/'ligand_observed.cif'),
                        refs=0, pairs=set(), apos=set())
                t = targets[tk]; t['refs'] += 1
                t['pairs'].add(row['declared_relation_reference_key']); t['apos'].add(row['apo_version_asset'])
        assert len(seen) == 293906 and set(changes) <= seen
        parent_counts = read(parent / 'inventory.json')['collection_counts']
        assert counts['可收录'] == parent_counts['可收录'] + 3
        assert counts['候选待确认'] == parent_counts['候选待确认'] - 3
        assert counts['明确不符合'] == 0
        counts['明确不符合'] = parent_counts['明确不符合']
        assert sum(counts.values()) == 300000
        with (out / 'ligand_target_index.csv').open('x', encoding='utf-8-sig', newline='') as f:
            fields = ['source_scoped_target_key', 'source', 'holo_version_asset', 'model', 'assembly', 'target_instances',
                      'ligand_observed_cif', 'metadata_ref', 'accepted_source_references', 'accepted_pair_keys', 'apo_version_assets']
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for tk, t in sorted(targets.items()):
                writer.writerow(dict(source_scoped_target_key=tk,
                    **{k:t[k] for k in fields if k in t}, accepted_source_references=t['refs'],
                    accepted_pair_keys=len(t['pairs']), apo_version_assets=len(t['apos'])))
        publish_json(out / 'validation.json', dict(records=validations, controls=[d for d in completion['details'] if d['candidate_id'] not in changes]))
        report = dict(completed_at=stamp(), parent_release=str(parent), ancestor_release=str(base), source_population=300000,
            collection_counts=dict(counts), new_collectable=3, new_explicitly_rejected=0, overlay_ids=3,
            resolved_working_index_rows=len(seen), accepted_source_scoped_whole_target_keys=len(targets),
            accepted_source_scoped_pair_keys=len(accepted_pairs), accepted_version_assets=len(accepted_versions),
            work=str(work), source_http_downloads=0, production_stop_preserved=True,
            contract='Read parent recursively; replace records by candidate_id using this overlay. Do not concatenate populations. Compatible resolved working CSV and target index supplied. Source references are not independent samples.',
            wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        publish_json(out / 'inventory.json', report)
        publish_json(out / 'release_complete.json', dict(completed_at=stamp(), population_closed=True,
            unique_source_ids=300000, overlay_ids=3, counts=dict(counts), parent_immutable=True))
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
