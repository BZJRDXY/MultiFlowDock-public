"""Candidate-only ChEMBL unit/complex review and HiQBind metadata matching.

Never modifies PT, published labels or a training manifest.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time

import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from probe_chembl_affinity import API, BASE, UNITS, assay_disposition
from match_experimental_affinity_sources import chemistry_match, sequence_match
from prepare_experimental_affinity_queries import molecule_keys

HIQ_URL = 'https://raw.githubusercontent.com/THGLab/HiQBind/main/figshare/hiqbind_sm_metadata.csv'


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def mass_measurement(activity, molecular_weight):
    if activity.get('standard_units') != 'ug.mL-1':
        return None
    try:
        value, mw = float(activity['standard_value']), float(molecular_weight)
    except (KeyError, ValueError, TypeError):
        return None
    if not all(math.isfinite(x) and x > 0 for x in (value, mw)):
        return None
    if activity.get('standard_type') not in ('Kd', 'Ki', 'IC50'):
        return None
    return dict(endpoint=activity['standard_type'], relation=activity.get('standard_relation') or '',
                p_value=-math.log10(value * 1e-3 / mw), raw_value=value, raw_units='ug.mL-1',
                molecular_weight_g_mol=mw, conversion='M = ug/mL * 1e-3 / MW(g/mol)')


def hiq_measurement(row):
    endpoint = {'kd': 'Kd', 'ki': 'Ki', 'ic50': 'IC50'}.get(
        row.get('Binding Affinity Measurement', '').strip().lower())
    try:
        value = float(row['Binding Affinity Value'])
        scale = dict(UNITS, fM=1e-15)[row['Binding Affinity Unit'].strip()]
    except (KeyError, ValueError, TypeError):
        return None
    if endpoint is None or not math.isfinite(value) or value <= 0:
        return None
    return dict(endpoint=endpoint, relation=row.get('Binding Affinity Sign', '').strip(),
                p_value=-math.log10(value * scale), raw_value=value,
                raw_units=row['Binding Affinity Unit'])


def component_matrix(query, sequences):
    return {chain: [i for i, seq in enumerate(sequences) if sequence_match(observed, seq)]
            for chain, observed in query['holo_sequences'].items()}


class ReviewAPI(API):
    def __init__(self, cache, previous_caches):
        super().__init__(cache)
        self.previous_caches = previous_caches

    def get(self, path, **params):
        url = requests.Request('GET', BASE + path, params=params).prepare().url
        name = hashlib.sha256(url.encode()).hexdigest() + '.json'
        for directory in self.previous_caches:
            old = directory / name
            if old.is_file():
                return json.loads(old.read_text(encoding='utf-8'))['response']
        return super().get(path, **params)


def target_review(api, query, activity):
    target = api.get('target/' + activity['target_chembl_id'] + '.json')
    components = []
    for c in target.get('target_components') or []:
        if c.get('component_type') == 'PROTEIN':
            item = api.get('target_component/' + str(c['component_id']) + '.json')
            components.append(dict(component_id=c['component_id'], accession=c.get('accession'),
                                   description=c.get('component_description'), sequence=item.get('sequence') or ''))
    matrix = component_matrix(query, [c['sequence'] for c in components])
    matched = {i for indices in matrix.values() for i in indices}
    status = ('TARGET_NOT_MATCHED' if not matched else
              'PARTIAL_COMPLEX_TARGET_REVIEW' if len(matched) < len(components) else 'TARGET_COMPONENTS_MATCHED')
    assay = api.get('assay/' + activity['assay_chembl_id'] + '.json')
    disposition = assay_disposition(activity, assay)
    return dict(target_status=status, target_type=target.get('target_type'),
                components=[{k: v for k, v in c.items() if k != 'sequence'} for c in components],
                chain_component_matches=matrix, disposition=disposition,
                assay=assay)


def cached_mass_rows(cache):
    molecules, activities = {}, {}
    for path in sorted(cache.glob('*.json')):
        body = json.loads(path.read_text(encoding='utf-8'))['response']
        for row in body.get('molecules', []):
            molecules[row['molecule_chembl_id']] = row
        for row in body.get('activities', []):
            if row.get('standard_units') == 'ug.mL-1':
                activities[str(row['activity_id'])] = row
    return molecules, activities


def run(args):
    RDLogger.DisableLog('rdApp.*')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'protocol.json', dict(candidate_only=True, training_started=False,
         query_files=list(map(str, args.queries)), published_manifest=str(args.published_manifest),
         pilot=str(args.pilot), recheck=str(args.recheck), hiq_url=HIQ_URL,
         retrieved_at=time.time(), complex_rule='all assay protein components must map; partial held for review'))
    labeled = {r['sample_uid'] for r in json.loads(args.published_manifest.read_text())['rows']}
    queries = {}
    for path in args.queries:
        for line in path.open(encoding='utf-8'):
            if line.strip():
                q = json.loads(line)
                if q.get('query_status') == 'ready':
                    queries[q['sample_uid']] = q
    systems, by_pdb = {}, defaultdict(list)
    for q in queries.values():
        s = systems.setdefault(q['system_key'], dict(query=q, sample_uids=[]))
        if q['sample_uid'] not in labeled:
            s['sample_uids'].append(q['sample_uid'])
    for s in systems.values():
        if s['sample_uids']:
            by_pdb[s['query']['holo_pdb'].lower()].append(s)
    api = ReviewAPI(out / 'api_cache', [args.recheck / 'api_cache', args.pilot / 'api_cache'])
    pilot_systems = json.loads((args.recheck / 'selection.json').read_text())['systems']
    molecules, activities = cached_mass_rows(args.recheck / 'api_cache')
    mass_records, errors = [], []
    for aid, a in activities.items():
        molrow = molecules.get(a['molecule_chembl_id'])
        if molrow is None:
            molrow = api.get('molecule/' + a['molecule_chembl_id'] + '.json')
        mol = Chem.MolFromSmiles((molrow.get('molecule_structures') or {}).get('canonical_smiles') or '')
        if mol is None:
            mass_records.append(dict(activity_id=aid, status='CHEMISTRY_UNREADABLE'))
            continue
        mw = Descriptors.MolWt(mol)
        reported_mw = (molrow.get('molecule_properties') or {}).get('full_mwt')
        for s in pilot_systems:
            match, flags = chemistry_match(s['query'], molecule_keys(mol))
            if match not in ('exact', 'normalized'):
                continue
            rec = dict(activity_id=aid, molecule_chembl_id=a['molecule_chembl_id'],
                       system_key=s['query']['system_key'], sample_uids=s['sample_uids'],
                       chemistry_match=match, molecular_weight_source='RDKit MolWt of ChEMBL canonical_smiles',
                       chembl_full_mwt=reported_mw, measurement=mass_measurement(a, mw),
                       quality_flags=list(flags) + ['mass_concentration_formulation_requires_review'],
                       activity=a)
            try:
                rec.update(target_review(api, s['query'], a))
            except Exception as e:
                rec['target_status'] = 'SOURCE_RETRY_REQUIRED'
                errors.append(str(e))
            mass_records.append(rec)
    dump(out / 'mass_concentration_review.json', dict(unique_source_activities=len(activities), records=mass_records))
    print('[MASS_REVIEW]', len(activities), len(mass_records), flush=True)
    complex_records = []
    for line in (args.pilot / 'matched_measurements.jsonl').open():
        old = json.loads(line)
        s = systems.get(old['system_key'])
        if not s:
            continue
        a = api.get('activity/' + old['source_record'] + '.json')
        try:
            complex_records.append(dict(old, **target_review(api, s['query'], a)))
        except Exception as e:
            errors.append(str(e))
    dump(out / 'complex_target_review.json', complex_records)
    print('[COMPLEX_REVIEW]', len(complex_records), flush=True)
    response = requests.get(HIQ_URL, timeout=(15, 180))
    response.raise_for_status()
    (out / 'hiqbind_sm_metadata.csv').write_bytes(response.content)
    dump(out / 'hiq_source.json', dict(url=HIQ_URL, retrieved_at=time.time(),
         sha256=hashlib.sha256(response.content).hexdigest(), bytes=len(response.content),
         upstream_sources='Binding MOAD / BindingDB / BioLiP; not automatically independent measurements'))
    old_values = defaultdict(list)
    for line in args.existing_ledger.open(encoding='utf-8'):
        r = json.loads(line)
        old_values[(r['system_key'], r.get('endpoint'))].append(r.get('p_value'))
    counts, hiq_records, seen = Counter(), [], set()
    reader = csv.DictReader(io.StringIO(response.content.decode('utf-8-sig')))
    for row_number, row in enumerate(reader, 2):
        counts['metadata_rows'] += 1
        group = by_pdb.get(row['PDBID'].strip().lower(), [])
        if not group:
            continue
        counts['same_pdb_rows'] += 1
        mol = Chem.MolFromSmiles(row.get('Ligand SMILES') or '')
        m = hiq_measurement(row)
        if mol is None or m is None:
            counts['unreadable_chemistry_or_measurement'] += 1
            continue
        keys = molecule_keys(mol)
        for s in group:
            match, flags = chemistry_match(s['query'], keys)
            counts['chemistry_' + match] += 1
            if match not in ('exact', 'normalized'):
                continue
            signature = (s['query']['system_key'], m['endpoint'], m['relation'], m['p_value'],
                         row.get('Binding Affinity Source'), row.get('Binding Affinity Annotation'))
            if signature in seen:
                counts['duplicate_structure_chain_record'] += 1
                continue
            seen.add(signature)
            previous = old_values[(s['query']['system_key'], m['endpoint'])]
            repeat = any(v is not None and abs(float(v) - m['p_value']) < .05 for v in previous)
            disposition = ('KNOWN_CELLULAR_EXCLUDED' if row['PDBID'].lower() == '4z55' else
                           'BOUND_NOT_EXACT' if m['relation'] != '=' else 'CANDIDATE_REQUIRES_SOURCE_REVIEW')
            hiq_records.append(dict(m, system_key=s['query']['system_key'], sample_uids=s['sample_uids'],
                source='HiQBind', source_row=row_number, source_url=HIQ_URL, source_metadata=row,
                chemistry_match=match, possible_prior_measurement=repeat, disposition=disposition,
                quality_flags=list(flags) + ['same_holo_pdb_and_ligand', 'assay_context_not_independently_reviewed']))
    with (out / 'hiq_matched_candidates.jsonl').open('w', encoding='utf-8') as f:
        for rec in hiq_records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    eligible = [r for r in hiq_records if r['disposition'] == 'CANDIDATE_REQUIRES_SOURCE_REVIEW']
    summary = dict(status='COMPLETE_WITH_SOURCE_ERRORS' if errors else 'COMPLETE', errors=errors,
        queried_pt=len(queries), queried_unlabeled_pt=sum(len(s['sample_uids']) for s in systems.values()),
        published_pt=len(labeled), mass_unique_activity_n=len(activities),
        mass_target_status=dict(Counter(r.get('target_status', r.get('status')) for r in mass_records)),
        mass_assay_status=dict(Counter(r.get('disposition', 'not_evaluated') for r in mass_records)),
        complex_target_status=dict(Counter(r['target_status'] for r in complex_records)),
        hiq_counts=dict(counts), hiq_candidate_records=len(hiq_records),
        hiq_exact_candidate_systems=len({r['system_key'] for r in eligible}),
        hiq_potential_pt=len({u for r in eligible for u in r['sample_uids']}),
        hiq_possible_prior_records=sum(r['possible_prior_measurement'] for r in eligible),
        new_published_labels=0, training_started=False,
        limits=['candidate discovery only; HiQBind rows are not new independent experiments',
                'query files freeze the population; later PT additions are outside this scan',
                'mass formulation and partial assay complexes require review before publication'])
    dump(out / 'summary.json', summary)
    print('[NEXT_ROUND_COMPLETE]', json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pilot', 'recheck', 'published-manifest', 'existing-ledger', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--queries', type=Path, nargs='+', required=True)
    run(parser.parse_args())
