"""Bounded ChEMBL discovery for unlabeled PT systems; never changes training."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time

import requests
from rdkit import Chem, RDLogger

from match_experimental_affinity_sources import chemistry_match, sequence_match
from prepare_experimental_affinity_queries import molecule_keys

BASE = 'https://www.ebi.ac.uk/chembl/api/data/'
CELLULAR = re.compile(r'cell viability|cell proliferation|cytotoxic|cell growth|tumou?r growth|whole[- ]cell|cell[- ]based', re.I)
UNITS = {'M': 1., 'mM': 1e-3, 'uM': 1e-6, 'µM': 1e-6, 'μM': 1e-6, 'nM': 1e-9, 'pM': 1e-12}


def family(q):
    text = (q.get('family', '') + ' ' + q['root']).lower()
    for word, name in [('apobind', 'APObind'), ('apo2mol', 'Apo2Mol'), ('cryptobench', 'CryptoBench'),
                       ('dockgen', 'DockGen'), ('runsnposes', 'RNP'), ('runsn', 'RNP')]:
        if word in text:
            return name
    return 'Other'


def select_systems(queries, labeled_uids, n):
    systems = {}
    for q in queries:
        if q.get('query_status') != 'ready' or q['sample_uid'] in labeled_uids:
            continue
        item = systems.setdefault(q['system_key'], {'query': q, 'sample_uids': [], 'family': family(q)})
        item['sample_uids'].append(q['sample_uid'])
    groups = defaultdict(list)
    for key in sorted(systems):
        groups[systems[key]['family']].append(key)
    # Deterministic round-robin across represented sources, not easiest-first.
    selected = []
    while len(selected) < n:
        added = False
        for name in sorted(groups):
            if groups[name] and len(selected) < n:
                selected.append(systems[groups[name].pop(0)])
                added = True
        if not added:
            break
    return selected, len(systems)


def measurement(activity):
    endpoint = activity.get('standard_type')
    if endpoint not in ('Kd', 'Ki', 'IC50'):
        return None
    try:
        value = float(activity['standard_value']) * UNITS[activity['standard_units']]
    except (KeyError, ValueError, TypeError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return dict(endpoint=endpoint, relation=activity.get('standard_relation') or '',
                p_value=-math.log10(value), raw_value=activity.get('standard_value'),
                raw_units=activity.get('standard_units'))


def assay_disposition(activity, assay):
    comment = (activity.get('data_validity_comment') or '').lower()
    if comment == 'author confirmed error':
        return 'KNOWN_DATA_ERROR'
    description = assay.get('description') or activity.get('assay_description') or ''
    if CELLULAR.search(description):
        return 'KNOWN_CELLULAR'
    kind = assay.get('assay_type') or activity.get('assay_type')
    if kind in ('F', 'A', 'T', 'P'):
        return 'NON_BINDING_ASSAY'
    return 'BINDING' if kind == 'B' else 'ASSAY_CONTEXT_UNRESOLVED'


class API:
    def __init__(self, cache, read_cache=None):
        self.cache = cache
        self.read_cache = read_cache
        cache.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.keylocks = {}

    def get(self, path, **params):
        url = requests.Request('GET', BASE + path, params=params).prepare().url
        key = hashlib.sha256(url.encode()).hexdigest()
        with self.lock:
            lock = self.keylocks.setdefault(key, threading.Lock())
        with lock:
            p = self.cache / (key + '.json')
            if p.exists():
                return json.loads(p.read_text())['response']
            if self.read_cache is not None:
                previous = self.read_cache / p.name
                if previous.exists():
                    return json.loads(previous.read_text())['response']
            error = None
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=(10, 25))
                    r.raise_for_status()
                    data = r.json()
                    p.write_text(json.dumps({'url': url, 'retrieved_at': time.time(), 'response': data}))
                    return data
                except (requests.RequestException, ValueError) as e:
                    error = e
                    if isinstance(e, requests.HTTPError) and e.response.status_code not in (429, 500, 502, 503, 504):
                        break
                    time.sleep(attempt + 1)
            raise RuntimeError('SOURCE_RETRY_REQUIRED:' + url + ':' + str(error))

    def collection(self, resource, list_key, cap, **params):
        rows, offset = [], 0
        while len(rows) < cap:
            data = self.get(resource + '.json', limit=min(100, cap - len(rows)), offset=offset, **params)
            page = data[list_key]
            rows.extend(page)
            offset += len(page)
            if not page or offset >= data['page_meta']['total_count']:
                return rows, False
        return rows, offset < data['page_meta']['total_count']


def probe(system, api, molecule_cap=30, activity_cap=300):
    q = system['query']
    result = {'system_key': q['system_key'], 'family': system['family'], 'sample_uids': system['sample_uids'],
              'counts': Counter(), 'records': [], 'errors': [], 'status': 'COMPLETE'}
    try:
        molecules, truncated = api.collection('molecule', 'molecules', molecule_cap,
            molecule_structures__standard_inchi_key__startswith=q['inchikey'].split('-')[0])
        result['counts']['molecule_records'] = len(molecules)
        if truncated:
            result['counts']['molecule_budget_truncated'] += 1
        for molrow in molecules:
            structure = molrow.get('molecule_structures') or {}
            mol = Chem.MolFromSmiles(structure.get('canonical_smiles') or '')
            if mol is None:
                result['counts']['chemical_record_unreadable'] += 1
                continue
            matched, flags = chemistry_match(q, molecule_keys(mol))
            if matched not in ('exact', 'normalized'):
                result['counts'][matched] += 1
                continue
            activities, limited = api.collection('activity', 'activities', activity_cap,
                molecule_chembl_id=molrow['molecule_chembl_id'], standard_type__in='Kd,Ki,IC50')
            if limited:
                result['counts']['activity_budget_truncated'] += 1
            result['counts']['raw_activity_records'] += len(activities)
            for a in activities:
                m = measurement(a)
                if m is None:
                    result['counts']['unsupported_value_or_unit'] += 1
                    continue
                try:
                    target = api.get('target/' + a['target_chembl_id'] + '.json')
                    components = target.get('target_components') or []
                    sequences = [api.get('target_component/' + str(c['component_id']) + '.json').get('sequence', '')
                                 for c in components if c.get('component_type') == 'PROTEIN']
                    if not any(sequence_match(x, y) for x in q['holo_sequences'].values() for y in sequences):
                        result['counts']['target_not_matched'] += 1
                        continue
                    assay = api.get('assay/' + a['assay_chembl_id'] + '.json')
                    doc = api.get('document/' + a['document_chembl_id'] + '.json') if a.get('document_chembl_id') else {}
                except Exception as e:
                    result['errors'].append(str(e))
                    continue
                disposition = assay_disposition(a, assay)
                result['counts'][disposition] += 1
                extra_flags = list(flags)
                if len(q['holo_sequences']) > 1 or len(sequences) > 1:
                    extra_flags.append('one_receptor_component_sequence_confirmed')
                if assay.get('confidence_score') != 9:
                    extra_flags.append('target_assignment_confidence_' + str(assay.get('confidence_score')))
                if a.get('potential_duplicate'):
                    extra_flags.append('chembl_potential_duplicate')
                if a.get('data_validity_comment'):
                    extra_flags.append('chembl_validity:' + a['data_validity_comment'])
                result['records'].append(dict(m, source='ChEMBL', source_record=str(a['activity_id']),
                    system_key=q['system_key'], sample_uids=system['sample_uids'], quality_flags=extra_flags,
                    disposition=disposition, chemistry_match=matched,
                    provenance={'molecule_chembl_id': a['molecule_chembl_id'], 'target_chembl_id': a['target_chembl_id'],
                        'assay_id': a['assay_chembl_id'], 'assay_type': assay.get('assay_type'),
                        'assay_description': assay.get('description'), 'target_type': target.get('target_type'),
                        'confidence_score': assay.get('confidence_score'), 'pubmed': doc.get('pubmed_id'),
                        'doi': doc.get('doi'), 'document_chembl_id': a.get('document_chembl_id')}))
        if result['errors']:
            result['status'] = 'SOURCE_RETRY_REQUIRED'
    except Exception as e:
        result['status'] = 'SOURCE_RETRY_REQUIRED'
        result['errors'].append(type(e).__name__ + ':' + str(e))
    return result


def recheck_selection(pilot):
    """Retry only failed or truncated systems, preserving the original population."""
    selection = json.loads((pilot / 'selection.json').read_text())
    selected = []
    for system in selection['systems']:
        key = system['query']['system_key']
        result = json.loads((pilot / 'systems' / (key + '.json')).read_text())
        counts = result['counts']
        if (result['status'] != 'COMPLETE' or counts.get('molecule_budget_truncated')
                or counts.get('activity_budget_truncated')):
            selected.append(system)
    return selected, selection['available_unlabeled_systems']


def run(args):
    RDLogger.DisableLog('rdApp.*')
    manifest = json.loads(args.candidate_manifest.read_text())
    labeled_uids = {r['sample_uid'] for r in manifest['rows']}
    if args.recheck_pilot:
        selected, available = recheck_selection(args.recheck_pilot)
    else:
        queries = [json.loads(x) for x in args.queries.open() if x.strip()]
        selected, available = select_systems(queries, labeled_uids, args.systems)
    if args.molecule_cap < 1 or args.activity_cap < 1:
        raise ValueError('QUERY_CAP_MUST_BE_POSITIVE')
    if args.recheck_pilot and args.output_dir.resolve() == args.recheck_pilot.resolve():
        raise ValueError('RECHECK_REQUIRES_SEPARATE_OUTPUT')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = args.output_dir / 'selection.json'
    selection = dict(systems=selected, available_unlabeled_systems=available,
                     source_queries=str(args.queries), source_candidates=str(args.candidate_manifest))
    if args.recheck_pilot:
        selection.update(recheck_pilot=str(args.recheck_pilot),
                         molecule_cap=args.molecule_cap, activity_cap=args.activity_cap)
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError('PILOT_SELECTION_CHANGED')
    selection_path.write_text(json.dumps(selection, indent=2))
    api = API(args.output_dir / 'api_cache',
              args.recheck_pilot / 'api_cache' if args.recheck_pilot else None)
    previous_ids, previous_covered = set(), set()
    if args.recheck_pilot:
        for line in (args.recheck_pilot / 'matched_measurements.jsonl').read_text().splitlines():
            rec = json.loads(line)
            previous_ids.add(rec['source_record'])
            previous_covered.add(rec['system_key'])
    old_records = defaultdict(list)
    for line in args.existing_ledger.open():
        rec = json.loads(line)
        old_records[rec['system_key']].append(rec)
    counts, accepted, covered, complete = Counter(), [], set(), 0
    seen_records = set()
    raw_records = 0
    results_dir = args.output_dir / 'systems'
    results_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for s, result in zip(selected, pool.map(
                lambda x: probe(x, api, args.molecule_cap, args.activity_cap), selected)):
            records = result['records']
            raw_records += result['counts']['raw_activity_records']
            for rec in records:
                possible = [r for r in old_records[rec['system_key']] if r['endpoint'] == rec['endpoint']
                    and r['relation'] == rec['relation'] and abs(r['p_value'] - rec['p_value']) < .05
                    and rec['provenance'].get('pubmed') and str(r.get('provenance', {}).get('pubmed')) == str(rec['provenance']['pubmed'])]
                if possible:
                    rec['quality_flags'].append('possible_cross_source_repeat_same_pmid_value')
                if rec['source_record'] in previous_ids:
                    rec['quality_flags'].append('already_in_previous_chembl_pilot')
                if rec['disposition'] in ('BINDING', 'ASSAY_CONTEXT_UNRESOLVED') and rec['relation'] == '=':
                    identity = (rec['system_key'], rec['source_record'])
                    if identity not in seen_records:
                        accepted.append(rec)
                        seen_records.add(identity)
                    covered.add(rec['system_key'])
            counts.update(result['counts'])
            complete += int(result['status'] == 'COMPLETE')
            (results_dir / (result['system_key'] + '.json')).write_text(json.dumps(result, indent=2))
            print('[CHEMBL_SYSTEM]', len(list(results_dir.glob('*.json'))), len(selected), result['status'], len(covered), flush=True)
    with (args.output_dir / 'matched_measurements.jsonl').open('w') as f:
        for rec in accepted:
            f.write(json.dumps(rec) + '\n')
    new_covered = covered - previous_covered
    uid_n = len({uid for s in selected if s['query']['system_key'] in new_covered
                 for uid in s['sample_uids'] if uid not in labeled_uids})
    summary = dict(selected_systems=len(selected), available_unlabeled_systems=available,
        completed_systems=complete, retry_required_systems=len(selected)-complete,
        counts=dict(counts), raw_activity_records=raw_records, eligible_measurement_records=len(accepted),
        covered_systems=len(covered), new_covered_systems=len(new_covered), potentially_new_labeled_pt=uid_n,
        previous_pilot_covered_systems=len(previous_covered),
        new_activity_ids=len({r['source_record'] for r in accepted} - previous_ids),
        activity_id_deduplicated=len({r['source_record'] for r in accepted}),
        independent_experiment_count='not_claimed_cross_source_and_assay_dedup_pending',
        selected_families=dict(Counter(s['family'] for s in selected)), training_ready=False,
        training_started=False,
        budget=f'{args.molecule_cap} molecules / {args.activity_cap} activities per molecule; truncation explicitly reported',
        recheck_pilot=str(args.recheck_pilot) if args.recheck_pilot else None,
        primary_sources=['https://www.ebi.ac.uk/chembl/api/data/docs',
            'https://chembl.gitbook.io/chembl-interface-documentation/frequently-asked-questions/chembl-data-questions'])
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('[CHEMBL_PILOT_COMPLETE]', json.dumps(summary), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queries', type=Path, required=True)
    p.add_argument('--candidate-manifest', type=Path, required=True)
    p.add_argument('--existing-ledger', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--systems', type=int, default=200)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--recheck-pilot', type=Path)
    p.add_argument('--molecule-cap', type=int, default=30)
    p.add_argument('--activity-cap', type=int, default=300)
    run(p.parse_args())
