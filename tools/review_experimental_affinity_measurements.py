"""Source-aware second pass: assay context, duplicate reports and disagreements.

Read-only on the original labels and PT. Produces enriched candidates, never
an automatically trainable manifest. No averaging, unit guessing or tail cutoff.
"""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from match_experimental_affinity_sources import (
    chemistry_match, parse_measurements, sequence_match, zip_rows)
from prepare_experimental_affinity_queries import molecule_keys
from rdkit import Chem, RDLogger

CELLULAR = re.compile(r'cell viability|cell proliferation|cytotoxic|cell growth|tumou?r growth|whole[- ]cell|cell[- ]based', re.I)


def pmids(value):
    return set(re.findall(r'\b[0-9]{5,9}\b', str(value or '')))


def measurement_id(r):
    return (r['system_key'], r['source'], str(r['source_record']),
            r['endpoint'], r['relation'], r['p_value'])


def matching_context(record, contexts):
    """Transfer context only with same system, endpoint, value AND article.

    Coincident numbers without a shared PMID are not proof of a shared assay.
    Multiple matching assays remain ambiguous; descriptions are not concatenated
    to manufacture a single unambiguous measurement.
    """
    result = []
    for c in contexts:
        if (record['system_key'] == c['system_key'] and record['endpoint'] == c['endpoint']
                and record['relation'] == c['relation']
                and abs(record['p_value']-c['p_value']) < 1e-8
                and pmids(record['provenance'].get('pubmed')) & pmids(c['provenance'].get('pubmed'))):
            result.append(c)
    assays = {r['provenance'].get('assay_id') for r in result
              if r['provenance'].get('assay_id') and r['provenance'].get('assay_description')}
    if len(assays) != 1:
        return dict(status='AMBIGUOUS_ASSAY' if assays else 'NO_CONFIRMED_ASSAY', references=result)
    descriptions = {r['provenance']['assay_description'] for r in result
                    if r['provenance'].get('assay_id') in assays}
    if len(descriptions) != 1:
        return dict(status='AMBIGUOUS_ASSAY', references=result)
    return dict(status='CONTEXT_LINKED_NOT_INDEPENDENT_MEASUREMENT',
                assay_id=next(iter(assays)), assay_description=next(iter(descriptions)), references=result)


def group_spread(records):
    exact = [r for r in records if r['relation'] == '=']
    if not exact:
        return None
    values = [r['p_value'] for r in exact]
    assays = defaultdict(list)
    missing = 0
    for r in exact:
        assay = r['provenance'].get('assay_id') or r.get('context_review', {}).get('assay_id')
        if assay:
            assays[assay].append(r['p_value'])
        else:
            missing += 1
    return dict(p_value_range=[min(values), max(values)], spread=max(values)-min(values),
                assay_ids=sorted(assays), records_without_assay=missing,
                within_assay_spread={k: max(v)-min(v) for k, v in assays.items()},
                interpretation=('INSUFFICIENT_ASSAY_CONTEXT' if missing else
                                'MULTIPLE_ASSAYS_NOT_AVERAGED' if len(assays)>1 else
                                'SAME_ASSAY_REPORTS_REQUIRE_REVIEW'))


def run(args):
    RDLogger.DisableLog('rdApp.*')
    task = args.task_dir
    manifest = json.loads((task/'matches/candidate_manifest.json').read_text())
    if manifest['training_ready'] is not False:
        raise ValueError('EXPECT_SEPARATE_CANDIDATE_MANIFEST')
    old = {r['sample_uid']: r for r in json.loads(Path(manifest['old_manifest']).read_text())['rows']}
    queries = {q['sample_uid']: q for q in map(json.loads, (task/'queries/pt_queries.jsonl').open())}
    new_rows = [r for r in manifest['rows'] if r['sample_uid'] not in old]
    new_keys = {queries[r['sample_uid']]['system_key'] for r in new_rows}
    systems = {q['system_key']: q for q in queries.values() if q['system_key'] in new_keys}
    records = [r for r in map(json.loads, (task/'matches/matched_measurements.jsonl').open())
               if r['system_key'] in new_keys]
    contexts = defaultdict(list)
    for r in records:
        if r['source'] == 'BindingDB':
            contexts[(r['system_key'], r['endpoint'])].append(r)
    # Include potentially cellular IC50 omitted by first-pass selection. Only
    # shared article + exact numeric endpoint goes on to chemical/sequence QA.
    needs = defaultdict(list)
    for r in records:
        if r['endpoint']=='IC50' and r['source'].startswith('BioLiP:'):
            q = systems[r['system_key']]
            for article in pmids(r['provenance'].get('pubmed')):
                needs[(q['inchikey'].split('-')[0], article)].append(r)
    raw = task/'raw/bindingdb_local_transfer'
    descriptions = {r['ENTRYID']+'_'+r['ASSAYID']: r.get('DESCRIPTION', '')
                    for r in zip_rows(raw/'BindingDB_Assays_202610_tsv.zip')}
    assay_ids = {r['REACTANT_SET_ID']: r['ENTRYID_ASSAYID']
                 for r in zip_rows(raw/'BindingDB_rsid_eaids_202610_tsv.zip')}
    seen = {measurement_id(r) for r in records if r['source']=='BindingDB'}
    supplemental = []
    molecules = {}
    for i, row in enumerate(zip_rows(raw/'BindingDB_All_202610_tsv.zip'), 1):
        if i % 500000 == 0:
            print('[SOURCE_CONTEXT_SCAN]', i, 'supplemental', len(supplemental), flush=True)
        if not row.get('IC50 (nM)', '').strip():
            continue
        candidates = {}
        block = row.get('Ligand InChI Key', '').split('-')[0]
        for article in pmids(row.get('PMID')):
            for r in needs.get((block, article), []):
                candidates[measurement_id(r)] = r
        if not candidates:
            continue
        measurements = list(parse_measurements('IC50='+row['IC50 (nM)']+'nM'))
        if not measurements:
            continue
        value = measurements[0]
        matched = [r for r in candidates.values() if r['relation']==value['relation']
                   and abs(r['p_value']-value['p_value'])<1e-8]
        if not matched:
            continue
        smiles = row.get('Ligand SMILES', '')
        if smiles not in molecules:
            mol = Chem.MolFromSmiles(smiles)
            if mol and len(Chem.GetMolFrags(mol))>1:
                from rdkit.Chem.MolStandardize import rdMolStandardize
                mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
            molecules[smiles] = molecule_keys(mol) if mol else None
        identity = molecules[smiles]
        if not identity:
            continue
        seqs = [v for k, v in row.items() if k and 'BindingDB Target Chain Sequence' in k and v]
        sid = row['BindingDB Reactant_set_id']
        aid = assay_ids.get(sid, '')
        for key in {r['system_key'] for r in matched}:
            q = systems[key]
            chemical, flags = chemistry_match(q, identity)
            if chemical not in {'exact', 'normalized'} or not any(
                    sequence_match(a, b) for a in q['holo_sequences'].values() for b in seqs):
                continue
            rec = dict(value, system_key=key, source='BindingDB', source_record=sid,
                quality_flags=flags, provenance=dict(pubmed=row.get('PMID', ''),
                    doi=row.get('Article DOI', ''), assay_id=aid,
                    assay_description=descriptions.get(aid, ''), target_name=row.get('Target Name', ''),
                    curation_source=row.get('Curation/DataSource', ''), ph=row.get('pH', ''),
                    temperature=row.get('Temp (C)', '')))
            if measurement_id(rec) not in seen:
                seen.add(measurement_id(rec)); supplemental.append(rec)
                contexts[(key, 'IC50')].append(rec)
    reviewed = []
    for r in records:
        r = copy.deepcopy(r)
        if r['source'].startswith('BioLiP:'):
            r['context_review'] = matching_context(r, contexts[(r['system_key'], r['endpoint'])])
        reviewed.append(r)
    lookup = {measurement_id(r): r for r in reviewed}
    summary = Counter()
    out = copy.deepcopy(manifest)
    selected_reports = []
    for row in out['rows']:
        if row['sample_uid'] in old:
            for k in ('endpoint', 'p_value', 'type_class_id', 'raw_affinity'):
                if row.get(k) != old[row['sample_uid']].get(k):
                    raise ValueError('OLD_LABEL_CHANGED:'+k)
            summary['preserved_old_pt'] += 1
            continue
        key = queries[row['sample_uid']]['system_key']
        rec = lookup[(key, row['label_source'], str(row['source_record']), row['endpoint'],
                      row['relation'], row['p_value'])]
        review = rec.get('context_review', {})
        row['measurement_review'] = review
        description = row.get('label_provenance', {}).get('assay_description') or review.get('assay_description')
        if row['endpoint']=='IC50':
            category = ('KNOWN_CELLULAR_REQUIRES_REPLACEMENT' if CELLULAR.search(description or '') else
                        'ASSAY_DESCRIPTION_AVAILABLE_NOT_MANUALLY_VERIFIED' if description else
                        'ASSAY_CONTEXT_UNRESOLVED')
            summary['new_ic50_'+category] += 1
            row['assay_context_status'] = category
        if review.get('status') == 'CONTEXT_LINKED_NOT_INDEPENDENT_MEASUREMENT':
            summary['new_pt_cross_source_context_linked'] += 1
        if row['p_value'] < 2:
            row.setdefault('quality_flags', []).append('source_tail_value_retained_units_not_corrected')
        selected_reports.append(dict(sample_uid=row['sample_uid'], system_key=key,
                                     endpoint=row['endpoint'], review=review,
                                     assay_context_status=row.get('assay_context_status')))
        summary['new_pt_preserved_without_numeric_change'] += 1
    by_endpoint = defaultdict(list)
    for r in reviewed:
        by_endpoint[(r['system_key'], r['endpoint'])].append(r)
    disagreements = []
    for (key, endpoint), rows in by_endpoint.items():
        info = group_spread(rows)
        if info and info['spread']>1:
            disagreements.append(dict(system_key=key, endpoint=endpoint, **info, records=rows))
            summary['spread_'+info['interpretation']] += 1
    out['source_task'] = str(args.output_dir)
    out['parent_candidate_manifest'] = str(task/'matches/candidate_manifest.json')
    out['pending_contract'] = 'source_review_and_explicit_multisource_loader_support'
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'reviewed_candidate_manifest.json').write_text(json.dumps(out, indent=2))
    # Retain every source record above, but exclude explicitly cellular new
    # measurements from the proposed binding-label population. Unknown assay
    # context remains flagged, not silently rejected. This still is not a
    # training-ready publication and never replaces the running old manifest.
    excluded = [r for r in out['rows'] if r.get('assay_context_status')=='KNOWN_CELLULAR_REQUIRES_REPLACEMENT']
    proposed = dict(out, rows=[r for r in out['rows']
                              if r.get('assay_context_status')!='KNOWN_CELLULAR_REQUIRES_REPLACEMENT'],
                    excluded_new_cellular_measurements=len(excluded))
    (args.output_dir/'proposed_admission_manifest.json').write_text(json.dumps(proposed, indent=2))
    for name, rows in [('reviewed_measurements.jsonl', reviewed), ('supplemental_assay_records.jsonl', supplemental),
                       ('selected_context_review.jsonl', selected_reports), ('measurement_disagreements.jsonl', disagreements),
                       ('excluded_cellular_labels.jsonl', excluded)]:
        with (args.output_dir/name).open('w') as f:
            for r in rows:
                f.write(json.dumps(r)+'\n')
    report = dict(counts=dict(summary), labeled_pt=len(out['rows']), supplemental_assay_records=len(supplemental),
        proposed_labeled_pt=len(proposed['rows']), excluded_new_cellular_measurements=len(excluded),
        training_ready=False, numerical_labels_changed=0, original_labels_changed=0,
        source_task=str(task), source_manifest=str(task/'matches/candidate_manifest.json'),
        limits=['Shared article/value/target does not prove all experimental conditions identical.',
                'Multiple assays are not averaged; absent context is not declared biochemical.',
                'Duplicate source reports do not establish independent experimental counts.',
                'Tail values retain reported units pending primary source verification.',
                'No model, PT, loader or running training manifest was modified.'])
    (args.output_dir/'summary.json').write_text(json.dumps(report, indent=2))
    print('[MEASUREMENT_REVIEW_COMPLETE]', json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    run(p.parse_args())
