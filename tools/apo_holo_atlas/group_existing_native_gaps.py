"""Deduplicate the current native failures using existing exception evidence."""
import collections
import csv
import json
from pathlib import Path
import sys
import time

from acquire_sources import publish_json, stamp
from screen_current_pending import assessments, read


def main():
    root, work, release = map(Path, sys.argv[1:4])
    start = time.process_time()
    current = {}
    with (release / 'asset_relation_index.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['collection_status'] == '候选待确认':
                current[row['candidate_id']] = row
    previous = read(root / 'work/access_recovery_reuse_20261020_2000/native_gap_diagnosis.json')
    diagnosed = {x['candidate_id']: x for x in previous['records']}
    groups, records, raw = {}, [], set()
    facts = root / 'work/offline_evidence_20261016_1055/grouping/relations.jsonl'
    with facts.open(encoding='utf-8') as f:
        for line in f:
            x = json.loads(line)
            cid = x['candidate_id']
            # Previously successful native records cannot enter this exception cohort.
            if cid not in current or x['native']:
                continue
            row = current[cid]
            rec = assessments(root / row['assessment_ref'])[cid]
            if rec['coordinate_status'] == 'PASS':
                continue
            assert rec['collection_status'] == '候选待确认'
            error = rec.get('error') or x['error']
            reason = diagnosed[cid]['reason'] if cid in diagnosed else error
            key = (error, reason)
            g = groups.setdefault(key, dict(ids=[], tasks=set(), versions=set(), scopes=collections.Counter(),
                                           current_refs_changed=0, previous_fact_ids=[]))
            g['ids'].append(cid)
            g['tasks'].add(x['task_key'])
            g['versions'].update(v['path'] for v in x['raw'].values())
            g['scopes'][x.get('scope', 'UNANNOTATED')] += 1
            g['current_refs_changed'] += int(any(x[k] != row[k] for k in ('metadata_ref','assessment_ref','audit_ref')))
            if cid in diagnosed:
                g['previous_fact_ids'].append(cid)
            raw.update(g['versions'])
            records.append(dict(candidate_id=cid, error=error, reason=reason, current=row,
                                exact_original_dependency_key=x['task_key'],
                                raw={k:dict(path=v['path'], currently_present=(root/v['path']).is_file(),
                                            bytes=(root/v['path']).stat().st_size if (root/v['path']).is_file() else None)
                                     for k,v in x['raw'].items()},
                                reused_native_diagnosis=diagnosed.get(cid)))
    assert len(records) == len({x['candidate_id'] for x in records}) == 4891
    summary = []
    for (error, reason), g in groups.items():
        summary.append(dict(error=error, reason=reason, source_requests=len(g['ids']),
                            exact_original_dependency_keys=len(g['tasks']), exact_version_assets=len(g['versions']),
                            source_scopes=dict(g['scopes']), current_refs_changed=g['current_refs_changed'],
                            reused_native_fact_count=len(g['previous_fact_ids']), example_ids=g['ids'][:3]))
    out = work / 'native_gap_groups'
    out.mkdir(exist_ok=False)
    publish_json(out / 'records.json', dict(created_at=stamp(), records=records))
    report = dict(completed_at=stamp(), release=str(release), source_requests=4891,
                  exact_version_assets=len(raw), groups=summary,
                  reused_native_fact_count=sum(len(g['previous_fact_ids']) for g in groups.values()),
                  new_native_parses=0, new_coordinate_replays=0, scientific_updates=0,
                  cpu_seconds=time.process_time()-start,
                  scope='Current formal candidate membership and assessment; existing historical exception facts '
                        'only. Dependency keys deduplicate execution inputs, not independent experiments or a proof '
                        'that every member admits the same repair.')
    publish_json(out / 'summary.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
