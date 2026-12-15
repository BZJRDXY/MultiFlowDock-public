"""Match public experimental measurements to frozen PT queries; no training writes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import re
import time
import zipfile

import requests
from Bio.Align import PairwiseAligner
from rdkit import Chem, RDLogger

from prepare_experimental_affinity_queries import molecule_keys

ENDPOINT_CLASS = {'Kd': 0, 'Ki': 1, 'IC50': 2}
PATTERN = re.compile(r'(Kd|Ki|IC50)\s*=\s*([<>~≤≥]?)\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)\s*(pM|nM|uM|µM|μM|mM|M)', re.I)


def parse_measurements(text):
    for match in PATTERN.finditer(text):
        endpoint = {'kd': 'Kd', 'ki': 'Ki', 'ic50': 'IC50'}[match[1].lower()]
        scale = {'pm': 1e-12, 'nm': 1e-9, 'um': 1e-6, 'µm': 1e-6, 'μm': 1e-6, 'mm': 1e-3, 'm': 1}[match[4].lower()]
        value = float(match[3]) * scale
        if value > 0 and math.isfinite(value):
            yield dict(endpoint=endpoint, relation=match[2] or '=', p_value=-math.log10(value), raw_value=match[0])


@lru_cache(maxsize=100000)
def sequence_match(a, b):
    a, b = a.strip().upper(), b.strip().upper()
    if not a or not b or min(len(a), len(b)) < 40:
        return False
    if a in b or b in a:
        return True
    aligner = PairwiseAligner(mode='local', match_score=2, mismatch_score=-2,
                            open_gap_score=-5, extend_gap_score=-.5)
    alignment = next(iter(aligner.align(a, b)), None)
    if alignment is None:
        return False
    pairs = [(i, j) for i, j in alignment.indices.T if i >= 0 and j >= 0]
    return bool(pairs and len(pairs) >= .8 * min(len(a), len(b)) and
                sum(a[i] == b[j] and a[i] != 'X' for i, j in pairs) / len(pairs) >= .95)


def chemistry_match(a, b):
    if a['smiles'] == b['smiles'] or (a['inchikey'] and a['inchikey'] == b['inchikey']):
        return 'exact', []
    if a['normalized_smiles'] == b['normalized_smiles']:
        return 'normalized', ['protonation_or_tautomer_normalized']
    if a['normalized_no_stereo'] == b['normalized_no_stereo']:
        return 'stereo_conflict_or_unspecified', []
    return 'different_ligand', []


def load_ccd_codes(codes, cache):
    cache.mkdir(parents=True, exist_ok=True)
    pending = [c for c in sorted(codes) if not (cache / (c + '.json')).exists()]
    for start in range(0, len(pending), 50):
        batch = pending[start:start + 50]
        query = '{chem_comps(comp_ids:' + json.dumps(batch) + '){chem_comp{id} rcsb_chem_comp_descriptor{SMILES_stereo InChIKey}}}'
        error = None
        for attempt in range(3):
            try:
                r = requests.post('https://data.rcsb.org/graphql', json={'query': query}, timeout=45)
                r.raise_for_status()
                data = r.json()
                if data.get('errors'):
                    raise ValueError(str(data['errors']))
                for item in data['data']['chem_comps']:
                    (cache / (item['chem_comp']['id'] + '.json')).write_text(json.dumps(item))
                error = None
                break
            except Exception as e:
                error = e
                time.sleep(2 * (attempt + 1))
        if error:
            raise RuntimeError('CCD_FETCH_FAILED:' + str(error))
        print('[CCD_BATCH]', start + len(batch), len(pending), flush=True)
    result = {}
    for code in codes:
        p = cache / (code + '.json')
        if p.exists():
            d = json.loads(p.read_text()).get('rcsb_chem_comp_descriptor') or {}
            mol = Chem.MolFromSmiles(d.get('SMILES_stereo') or '')
            if mol:
                result[code] = molecule_keys(mol)
    return result


def zip_rows(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.tsv')]
        if len(names) != 1:
            raise ValueError('TSV_MEMBER_AMBIGUOUS:' + str(path))
        with z.open(names[0]) as f:
            yield from csv.DictReader(io.TextIOWrapper(f, encoding='utf8'), delimiter='\t')


def run(args):
    RDLogger.DisableLog('rdApp.*')
    queries = [json.loads(s) for s in args.queries.open() if s.strip()]
    systems, by_pdb = {}, defaultdict(list)
    for row in queries:
        if row['query_status'] == 'ready':
            systems.setdefault(row['system_key'], dict(query=row, uids=[]))['uids'].append(row['sample_uid'])
    for key, system in systems.items():
        by_pdb[system['query']['holo_pdb']].append(key)
    with (args.task_dir / 'raw/BioLiP_PDB_affinity.tsv').open() as f:
        bio = [row for row in csv.DictReader(f, delimiter='\t') if row['pdb_ids'].lower() in by_pdb]
    codes = {row['ligand_ids_or_files'] for row in bio if re.fullmatch('[A-Za-z0-9]{1,5}', row['ligand_ids_or_files'])}
    ccd = load_ccd_codes(codes, args.task_dir / 'ccd_identity')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected, seen, counts = {}, set(), Counter()
    source_columns = ['affinity_manuals', 'affinity_bindingdbs', 'affinity_binding_moads', 'affinity_pdbbind_cns']
    uniprot_pdb = defaultdict(set)
    ledger = (args.output_dir / 'matched_measurements.jsonl').open('w')

    def accept(key, measurement, source, source_record, rank, flags, provenance):
        record = dict(measurement, source=source, source_record=source_record, system_key=key,
                      sample_uids=systems[key]['uids'], match_rank=rank, quality_flags=flags,
                      provenance=provenance)
        identity = (key, source, source_record, measurement['endpoint'], measurement['relation'], measurement['p_value'])
        if identity in seen:
            return
        seen.add(identity)
        ledger.write(json.dumps(record, separators=(',', ':')) + '\n')
        counts[source + '_matched_records'] += 1
        if measurement['relation'] != '=':
            counts['nonexact_relation_preserved'] += 1
            return
        priority = (rank, measurement['endpoint'] == 'IC50', source, str(source_record), measurement['p_value'])
        if key not in selected or priority < selected[key][0]:
            selected[key] = (priority, record)

    for i, row in enumerate(bio):
        pdb, code = row['pdb_ids'].lower(), row['ligand_ids_or_files']
        uniprot_pdb[pdb].update(re.findall(r'[A-Z0-9]{6,10}', row['uniprot_ids']))
        for key in by_pdb[pdb]:
            q = systems[key]['query']
            if code not in ccd:
                counts['biolip_ccd_unresolved'] += 1
                continue
            chemical, flags = chemistry_match(q, ccd[code])
            if chemical not in ('exact', 'normalized'):
                counts['biolip_' + chemical] += 1
                continue
            bseqs = [x.strip() for x in re.split('[,;]', row['receptor_sequences']) if x.strip()]
            if not any(sequence_match(a, b) for a in q['holo_sequences'].values() for b in bseqs):
                counts['biolip_receptor_not_matched'] += 1
                continue
            if len(q['holo_sequences']) > 1:
                flags = flags + ['multichain_receptor_one_binding_chain_confirmed']
            for column in source_columns:
                for measurement in parse_measurements(row[column]):
                    accept(key, measurement, 'BioLiP:' + column,
                           ':'.join([pdb, code, row['receptor_chains'], row['binding_site_codes'], row[column]]),
                           0 if column == 'affinity_manuals' else 1, flags,
                           dict(pubmed=row['pubmed_ids'], uniprot=row['uniprot_ids'], receptor_chain=row['receptor_chains'], ligand_chain=row['ligand_chains']))
    print('[BIOLIP_MATCH_COMPLETE]', len(selected), dict(counts), flush=True)

    binding = args.task_dir / 'raw/bindingdb_local_transfer/BindingDB_All_202610_tsv.zip'
    if not binding.exists():
        raise FileNotFoundError(binding)
    blocks = defaultdict(set)
    for key, system in systems.items():
        blocks[system['query']['inchikey'].split('-')[0]].add(key)
    assay_path = args.task_dir / 'raw/bindingdb_local_transfer/BindingDB_Assays_202610_tsv.zip'
    assays = {r['ENTRYID'] + '_' + r['ASSAYID']: r.get('DESCRIPTION', '') for r in zip_rows(assay_path)}
    rsids = {r['REACTANT_SET_ID']: r['ENTRYID_ASSAYID'] for r in zip_rows(args.task_dir / 'raw/bindingdb_local_transfer/BindingDB_rsid_eaids_202610_tsv.zip')}
    smiles_cache = {}
    bad_assay = re.compile(r'cell viability|cell proliferation|cytotoxic|cell growth|tumou?r growth|whole[- ]cell|cell[- ]based', re.I)
    for i, row in enumerate(zip_rows(binding), 1):
        if i == 1:
            (args.output_dir / 'bindingdb_columns.json').write_text(json.dumps(list(row), indent=2))
        if i % 200000 == 0:
            print('[BINDINGDB_SCAN]', i, 'matched_systems', len(selected), flush=True)
        candidate_keys = blocks.get(row.get('Ligand InChI Key', '').split('-')[0])
        if not candidate_keys:
            continue
        smiles = row.get('Ligand SMILES', '')
        if smiles not in smiles_cache:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol and len(Chem.GetMolFrags(mol)) > 1:
                    from rdkit.Chem.MolStandardize import rdMolStandardize
                    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
                smiles_cache[smiles] = molecule_keys(mol) if mol else None
            except Exception:
                smiles_cache[smiles] = None
        identity = smiles_cache[smiles]
        if not identity:
            counts['bindingdb_chemistry_unreadable'] += 1
            continue
        sid = row.get('BindingDB Reactant_set_id', '')
        assay_id = rsids.get(sid, '')
        description = assays.get(assay_id, '')
        target_sequences = [v for k, v in row.items() if k and 'BindingDB Target Chain Sequence' in k and v]
        pdb_links = set(re.findall(r'\b[0-9][A-Za-z0-9]{3}\b', row.get('PDB ID(s) for Ligand-Target Complex', '')))
        pdb_links = {v.lower() for v in pdb_links}
        for key in candidate_keys:
            q = systems[key]['query']
            chemical, flags = chemistry_match(q, identity)
            if chemical not in ('exact', 'normalized'):
                counts['bindingdb_' + chemical] += 1
                continue
            target_ok = any(sequence_match(a, b) for a in q['holo_sequences'].values() for b in target_sequences)
            direct = q['holo_pdb'] in pdb_links
            if not target_ok:
                counts['bindingdb_target_not_matched'] += 1
                continue
            if len(q['holo_sequences']) > 1:
                flags += ['multichain_receptor_one_target_chain_confirmed']
            for endpoint in ENDPOINT_CLASS:
                value = row.get(endpoint + ' (nM)', '').strip()
                if not value:
                    continue
                if endpoint == 'IC50' and bad_assay.search(description):
                    counts['bindingdb_cellular_ic50_preserved_outside_training'] += 1
                    continue
                if not description:
                    flags_here = flags + ['assay_description_unavailable']
                else:
                    flags_here = flags
                for measurement in parse_measurements(endpoint + '=' + value + 'nM'):
                    accept(key, measurement, 'BindingDB', sid, 1 if direct else 3, flags_here,
                           dict(doi=row.get('Article DOI', ''), pubmed=row.get('PMID', ''),
                                assay_id=assay_id, assay_description=description,
                                pdb_links=sorted(pdb_links), target_name=row.get('Target Name', ''),
                                curation_source=row.get('Curation/DataSource', '')))
    ledger.close()
    old = json.loads(args.old_manifest.read_text())
    old_by_uid = {r['sample_uid']: r for r in old['rows']}
    old_by_case = {(r['pdb'], r['raw_sample_id'], r['ligand_identity_uid']): r for r in old['rows']}
    output_rows, coverage, unresolved = [], Counter(), []
    for q in queries:
        previous = old_by_uid.get(q['sample_uid']) or old_by_case.get((q.get('holo_pdb'), q['raw_sample_id'], q.get('ligand_identity_uid')))
        if previous:
            r = dict(previous, pt_root=q['root'], pt_index=q['index'], sample_uid=q['sample_uid'])
            output_rows.append(r)
            coverage['preserved_old_labeled_pt'] += 1
        elif q.get('system_key') in selected:
            rec = selected[q['system_key']][1]
            output_rows.append(dict(pt_root=q['root'], pt_index=q['index'], sample_uid=q['sample_uid'],
                                    raw_sample_id=q['raw_sample_id'], pdb=q['holo_pdb'],
                                    ligand_identity_uid=q['ligand_identity_uid'], endpoint=rec['endpoint'],
                                    p_value=rec['p_value'], type_class_id=ENDPOINT_CLASS[rec['endpoint']],
                                    relation=rec['relation'], raw_affinity=rec['raw_value'],
                                    identity_status='experimental_ligand_and_holo_receptor_match', split='train',
                                    label_source=rec['source'], source_record=rec['source_record'],
                                    quality_flags=rec['quality_flags'], label_provenance=rec['provenance']))
            coverage['new_labeled_pt'] += 1
            coverage['new_' + rec['endpoint']] += 1
        else:
            unresolved.append(dict(sample_uid=q['sample_uid'], raw_sample_id=q['raw_sample_id'],
                                   holo_pdb=q.get('holo_pdb'), query_status=q['query_status']))
    manifest = dict(schema='terminal_affinity_multisource_candidates_v1', rows=output_rows,
                    identity_policy='existing_labels_plus_experimental_exact_pair',
                    split_scope='all_labeled_training_only', training_ready=False,
                    pending_contract='explicit_multisource_loader_support',
                    source_task=str(args.task_dir), old_manifest=str(args.old_manifest))
    (args.output_dir / 'candidate_manifest.json').write_text(json.dumps(manifest, indent=2))
    with (args.output_dir / 'unmatched_pt.jsonl').open('w') as f:
        for r in unresolved:
            f.write(json.dumps(r) + '\n')
    summary = dict(pt_population=len(queries), query_systems=len(systems), matched_systems=len(selected),
                   labeled_pt=len(output_rows), unmatched_pt=len(unresolved), coverage=dict(coverage),
                   source_counts=dict(counts), independent_measurement_count='not_claimed_cross_source_dedup_pending',
                   training_ready=False)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('[MATCH_COMPLETE]', json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--queries', type=Path, required=True)
    ap.add_argument('--task-dir', type=Path, required=True)
    ap.add_argument('--old-manifest', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    a = ap.parse_args()
    run(a)


if __name__ == '__main__':
    main()
