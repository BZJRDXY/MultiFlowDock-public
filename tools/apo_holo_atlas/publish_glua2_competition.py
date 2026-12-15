"""Publish only the already approved and reviewed 29 GluA2 competitor cases.

This is an immutable classification delta, not a new extraction or role rule.
The resolved CSV and recursive parent records remain the population authority.
"""
import collections
import copy
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import time

from acquire_sources import publish_json, stamp
from publish_existing_resume import assessments


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    root, work, out = map(Path, sys.argv[1:4])
    cpu = time.process_time()
    parent = root / 'releases/backlog_context_20261020_2245'
    assert (parent / 'release_complete.json').is_file()
    frozen = {x['candidate_id']: x for x in read(work / 'glua2_competition/cohort29.json')['records']}
    review = assessments(work / 'glua2_review29/assessment.json')
    proofs = read(work / 'glua2_review29/proofs.json')
    assert len(frozen) == len(review) == 29
    assert proofs['original_file_states_unchanged'] == 173
    assert set(frozen) == set(review) == {x['candidate_id'] for x in proofs['records']}
    assert proofs['native_coordinate_replays'] == 0
    # Resolve the existing parent chain, rather than falling back to old input metadata.
    chain = [parent]
    while 'parent_release' in read(chain[-1] / 'inventory.json'):
        chain.append(Path(read(chain[-1] / 'inventory.json')['parent_release']))
    records = {}
    with (chain[-1] / 'candidates.jsonl').open(encoding='utf-8') as f:
        for line in f:
            if not any(cid in line for cid in frozen):
                continue
            x = json.loads(line)
            if x['candidate_id'] in frozen:
                records[x['candidate_id']] = x
            if len(records) == 29:
                break
    for layer in reversed(chain[:-1]):
        with (layer / 'relation_overlay.jsonl').open(encoding='utf-8') as f:
            for line in f:
                x = json.loads(line)
                if x['candidate_id'] in frozen:
                    records[x['candidate_id']] = x
    assert set(records) == set(frozen)
    assessment_ref = str((work / 'glua2_review29/assessment.json').relative_to(root))
    changed_fields = ('collection_status', 'site_occupancy_status', 'definite_problems',
                      'occupancy_review_reasons', 'assessment_revision', 'curated_competition_evidence')
    for cid, x in records.items():
        row, rec = frozen[cid], review[cid]
        assert x['collection_status'] == row['collection_status'] == '候选待确认'
        assert x['metadata_ref'] == row['metadata_ref']
        assert x['latest_verified_assessment_ref'] == row['assessment_ref']
        assert x['coordinate_evidence']['audit_ref'] == row['audit_ref']
        old = assessments(root / row['assessment_ref'])[cid]
        audit = assessments(root / row['audit_ref'])[cid]
        assert audit['coordinate_status'] == rec['coordinate_status'] == 'PASS'
        assert rec['collection_status'] == '明确不符合' and rec['site_occupancy_status'] == 'OCCUPIED'
        assert rec['relation_support'] == old['relation_support'] == 'SUPPORTED'
        assert rec['site_mapping_evidence']['complete_visible_selected_site']
        assert rec['curated_competition_evidence']['original_assessment_ref'] == row['assessment_ref']
        assert rec['curated_competition_evidence']['preserve_original_structure_and_bound_cross_state']
        for k in ('chemical_review_signals', 'graph_status', 'annotations', 'independent_experimental_pair'):
            assert rec[k] == old[k]
        for k in changed_fields:
            x[k] = copy.deepcopy(rec[k])
        x.update(latest_verified_assessment_ref=assessment_ref, site_evidence_ref=assessment_ref,
                 current_release_ref=str(out.relative_to(root)),
                 prior_release_record=dict(metadata_ref=row['metadata_ref'], assessment_ref=row['assessment_ref'],
                                           audit_ref=row['audit_ref']))
        refs = [x['metadata_ref'], row['audit_ref']] + list(x['raw_source_asset_refs'].values())
        refs += [v['path'] for v in x['coordinate_assets'].values()]
        assert all((root / p).is_file() for p in refs)
    out.mkdir(exist_ok=False)
    with (out / 'relation_overlay.jsonl').open('x', encoding='utf-8') as f:
        for cid in sorted(records):
            f.write(json.dumps(records[cid], ensure_ascii=False) + '\n')
    counts, seen, source_counts = collections.Counter(), set(), collections.Counter()
    with (parent / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as a, \
            (out / 'asset_relation_index.csv').open('x', encoding='utf-8-sig', newline='') as b:
        reader = csv.DictReader(a)
        writer = csv.DictWriter(b, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            cid = row['candidate_id']
            assert cid not in seen
            seen.add(cid)
            if cid in frozen:
                assert all(row[k] == frozen[cid][k] for k in reader.fieldnames)
                row.update(collection_status='明确不符合', baseline_collection_status='候选待确认',
                           site_occupancy_status='OCCUPIED', assessment_ref=assessment_ref,
                           action='approved_curated_glua2_competitor_exclusion',
                           issue_axes='specified_target_site_competitor_occupied')
            writer.writerow(row)
            counts[row['collection_status']] += 1
            source_counts[row['source']] += 1
    assert len(seen) == 293906 and set(frozen) <= seen
    counts['明确不符合'] += read(parent / 'inventory.json')['collection_counts']['明确不符合']
    expected = {'可收录': 179533, '候选待确认': 114344, '明确不符合': 6123}
    assert dict(counts) == expected and sum(counts.values()) == 300000
    # No accepted identity or target changed. Share the immutable parent index.
    os.link(parent / 'ligand_target_index.csv', out / 'ligand_target_index.csv')
    # Independent row comparison: every field outside this explicit delta is identical.
    differences = []
    mutable = {'collection_status', 'baseline_collection_status', 'site_occupancy_status',
               'assessment_ref', 'action', 'issue_axes'}
    with (parent / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as a, \
            (out / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as b:
        ar, br = csv.DictReader(a), csv.DictReader(b)
        for old, new in itertools.zip_longest(ar, br):
            assert old is not None and new is not None
            assert old['candidate_id'] == new['candidate_id']
            if old == new:
                continue
            cid = new['candidate_id']
            assert cid in frozen and all(old[k] == new[k] for k in old if k not in mutable)
            assert old['collection_status'] == '候选待确认' and new['collection_status'] == '明确不符合'
            assert new['assessment_ref'] == assessment_ref
            differences.append(cid)
    assert set(differences) == set(frozen) and len(differences) == 29
    assert os.path.samefile(parent / 'ligand_target_index.csv', out / 'ligand_target_index.csv')
    inventory = dict(completed_at=stamp(), parent_release=str(parent), source_population=300000,
                     collection_counts=expected, new_collectable=0, new_explicitly_rejected=29, overlay_ids=29,
                     resolved_working_index_rows=293906, accepted_source_scoped_whole_target_keys=26820,
                     accepted_source_scoped_pair_keys=179246, accepted_version_assets=19476,
                     work=str(work), source_http_downloads=0, native_coordinate_replays=0,
                     contract='Recursively replace parent records by candidate_id; never concatenate populations. '
                              '29 confirmed competitor-bound comparisons excluded only from apo pairing; '
                              'all original structures retained. Source references are not independent samples.')
    publish_json(out / 'inventory.json', inventory)
    publish_json(out / 'final_verification.json', dict(verified_at=stamp(), counts=expected,
                 unique_population=300000, csv_rows=293906, changed_ids=differences,
                 parent_chain=[str(p) for p in chain], accepted_target_index_same_inode=True,
                 immutable_metadata_and_coordinate_refs=True, classification_only=True,
                 review_ref=assessment_ref, cpu_seconds=time.process_time()-cpu))
    # Completion is published only after independent parity and all reference checks.
    publish_json(out / 'release_complete.json', dict(completed_at=stamp(), population_closed=True,
                 unique_source_ids=300000, overlay_ids=29, counts=expected, parent_immutable=True))
    print(json.dumps(inventory, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
