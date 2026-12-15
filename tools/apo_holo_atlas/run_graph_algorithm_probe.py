"""Re-audit twenty frozen stereo-algorithm candidates without changing assets."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from acquire_sources import publish_json, stamp


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    selection = read(args.selection)
    selected = selection['records']
    if len(selected) != 20 or len({r['candidate_id'] for r in selected}) != 20:
        raise ValueError('Expected twenty fixed unique engineering requests')
    args.output.mkdir(parents=True, exist_ok=False)
    before, summaries, file_state = {}, [], {}
    for item in selected:
        cid = item['candidate_id']
        assessment = read(args.root / item['latest_verified_assessment_ref'])
        rec = next(r for r in assessment['records'] if r['candidate_id'] == cid)
        if (rec['collection_status'] != '候选待确认' or rec['relation_support'] != 'SUPPORTED'
            or rec['site_occupancy_status'] not in ('SITE_APO_SUPPORTED', 'SITE_APO_WITH_ENVIRONMENT')
            or not rec['chemical_review_signals']
            or not all(s.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for s in rec['chemical_review_signals'])):
            raise ValueError('Selected request is outside the approved ancillary-signal scope')
        before[cid] = rec
        folder = args.root / rec['original_directory']
        metadata = read(folder / 'metadata.json')
        summaries.append(dict(candidate_id=cid, source=rec['source'], directory=rec['original_directory'],
                              status=metadata['status']))
        original_paths = ([folder / name for name in ('metadata.json', 'apo_protein.cif', 'holo_protein.cif',
            'ligand_observed.cif', 'environment.cif', 'residue_mapping.tsv', 'ligand_bound.sdf')]
            + [args.root / metadata[role + '_asset'] for role in ('apo', 'holo')])
        for path in original_paths:
            if path.exists():
                s = path.stat(); file_state[str(path)] = (s.st_ino, s.st_size, s.st_mtime_ns)
    publish_json(args.output / 'summary.json', dict(records=summaries, engineering_only=True,
        scope='Existing original coordinate attempts only; no extraction or additional formal population'))
    recipe = Path(__file__).resolve().parent
    for name, command in [('audit', ['audit_pilot.py', '--root', str(args.root), '--pilot', str(args.output),
                          '--output', str(args.output / 'coordinate_audit.json')]),
                          ('review', ['review_pilot_relations.py', '--root', str(args.root), '--pilot', str(args.output),
                           '--baseline', str(args.output), '--output', str(args.output / 'assessment')])]:
        with (args.output / (name + '.log')).open('xb') as log:
            subprocess.run([sys.executable, str(recipe / command[0])] + command[1:],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    audit = read(args.output / 'coordinate_audit.json')
    if len(audit['records']) != 20 or any(r['coordinate_status'] != 'PASS' for r in audit['records']):
        raise ValueError('Independent native coordinate replay failed')
    current = read(args.output / 'assessment/assessment.json')['records']
    if [r['candidate_id'] for r in current] != [r['candidate_id'] for r in selected]:
        raise ValueError('Fixed candidate order/population changed')
    unchanged = ('candidate_id', 'source', 'metadata', 'original_directory', 'coordinate_status',
        'observed_coordinate_set', 'graph_status', 'relation_support', 'site_occupancy_status',
        'chemical_review_signals', 'definite_problems', 'site_mapping_evidence',
        'protein_identity_annotations', 'relation_type', 'independent_experimental_pair',
        'occupancy_connection_evidence', 'occupancy_review_reasons', 'mapped_site_environment',
        'validation_snapshot_changes', 'error')
    details = []
    for rec in current:
        old = before[rec['candidate_id']]
        changed = [k for k in unchanged if old.get(k) != rec.get(k)]
        if changed:
            raise ValueError('Unapproved scientific axis changed: ' + rec['candidate_id'] + ':' + ','.join(changed))
        if rec['collection_status'] != '可收录' or rec.get('ancillary_graph_algorithm_review') is not True:
            raise ValueError('Approved algorithm flag was not retained with the observed relation')
        details.append(dict(candidate_id=rec['candidate_id'], collection_before=old['collection_status'],
            collection_after=rec['collection_status'], relation_after=rec['relation_support'],
            assessment=str((args.output/'assessment/assessment.json').relative_to(args.root)),
            graph_status=rec['graph_status'], independent_native_replay='PASS', other_scientific_axes_unchanged=True))
    for path, prev in file_state.items():
        s = Path(path).stat()
        if (s.st_ino, s.st_size, s.st_mtime_ns) != prev:
            raise ValueError('Original asset or metadata changed: ' + path)
    publish_json(args.output / 'verified_graph_probe.json', dict(completed_at=stamp(), passed=True,
        requests=20, independent_native_replay_passed=20, newly_collectable=20, records=details,
        original_file_identity_size_mtime_unchanged=len(file_state), formal_population_increase=0,
        scope='Bounded replay of the existing approved ancillary stereo-algorithm policy; retained conflict_review flags, no chemical graph correctness claim, no full486 reassessment or source asset changes'))


if __name__ == '__main__':
    main()
