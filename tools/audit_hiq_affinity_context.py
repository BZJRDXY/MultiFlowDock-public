"""Bounded source/assay audit of existing HiQ candidates; never publishes labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import re
import time

import requests
from rdkit import Chem, RDLogger

from match_experimental_affinity_sources import chemistry_match, sequence_match, zip_rows
from prepare_experimental_affinity_queries import molecule_keys

MOAD_URL = 'https://raw.githubusercontent.com/Mugsie1969/BindingMOAD/main/BindingMOAD_data_for_PDB_1_31_2022.csv'
RCSB = 'https://data.rcsb.org/rest/v1/core/'
SCALES = {'M': 1, 'mM': 1e-3, 'uM': 1e-6, 'nM': 1e-9, 'pM': 1e-12, 'fM': 1e-15}
CELLULAR = re.compile(r'cell[- ]?(?:based|viability|proliferation|growth)|cytotoxic|whole[- ]cell|proliferation of', re.I)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def moad_measurement(row):
    endpoint = row['measurement'].strip().lower()
    value = float(row['magnitude'])
    units = row['units'].strip()
    if not math.isfinite(value) or value <= 0:
        raise ValueError('INVALID_MOAD_MAGNITUDE')
    if endpoint == 'ka':
        if units != 'M^-1':
            raise ValueError('UNSUPPORTED_KA_UNIT:' + units)
        return 'Kd', math.log10(value)
    return {'kd': 'Kd', 'ki': 'Ki', 'ic50': 'IC50'}[endpoint], -math.log10(value * SCALES[units])


def entity_matches(query, entities):
    return {chain: [e['entity_id'] for e in entities
                   if sequence_match(seq, e['sequence'])]
            for chain, seq in query['holo_sequences'].items()}


def assay_context(descriptions):
    # Only matched assay descriptions, never the publication abstract.
    if not descriptions:
        return 'UNKNOWN_ASSAY_CONTEXT'
    cellular = [bool(CELLULAR.search(s)) for s in descriptions]
    if all(cellular):
        return 'CELLULAR_DESCRIPTION_REVIEW'
    if any(cellular):
        return 'MIXED_ASSAY_CONTEXT_REVIEW'
    return 'NO_EXPLICIT_CELLULAR_EVIDENCE_IN_MATCHED_DESCRIPTIONS'


def fetch_entry(pdb, cache):
    def get(kind, suffix):
        file = cache / (kind + '_' + suffix.replace('/', '_') + '.json')
        url = RCSB + kind + '/' + suffix
        response = requests.get(url, timeout=25)
        response.raise_for_status()
        data = response.json()
        dump(file, dict(url=url, retrieved_at=time.time(), response=data))
        return data
    entry = get('entry', pdb)
    entities = []
    for entity_id in entry['rcsb_entry_container_identifiers']['polymer_entity_ids']:
        body = get('polymer_entity', pdb + '/' + entity_id)
        if body['entity_poly']['type'] != 'polypeptide(L)':
            continue
        identifiers = body['rcsb_polymer_entity_container_identifiers']
        entities.append(dict(entity_id=entity_id, auth_chains=identifiers.get('auth_asym_ids'),
            description=body['rcsb_polymer_entity'].get('pdbx_description'),
            uniprot=[s['database_accession'] for s in identifiers.get('reference_sequence_identifiers', [])
                     if s.get('database_name') == 'UniProt'],
            sequence=re.sub(r'\s+', '', body['entity_poly']['pdbx_seq_one_letter_code_can'])))
    return dict(pdb=pdb, title=entry['struct']['title'],
                citation=entry.get('rcsb_primary_citation'), entities=entities)


def bindingdb_context(records, queries, directory, out):
    selected = [r for r in records if r['endpoint'] == 'IC50']
    by_pdb = defaultdict(list)
    for r in selected:
        by_pdb[r['source_metadata']['PDBID'].lower()].append(r)
    matches = defaultdict(list)
    n = 0
    for row in zip_rows(directory / 'BindingDB_All_202610_tsv.zip'):
        n += 1
        pdbs = set(re.findall(r'\b[0-9][A-Za-z0-9]{3}\b', row.get('PDB ID(s) for Ligand-Target Complex', '').lower()))
        relevant = pdbs & by_pdb.keys()
        if not relevant:
            continue
        raw = row.get('IC50 (nM)', '').strip()
        try:
            if not re.fullmatch(r'[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?', raw):
                continue
            value = float(raw)
            if not math.isfinite(value) or value <= 0:
                continue
            p = -math.log10(value * 1e-9)
            mol = Chem.MolFromSmiles(row['Ligand SMILES'])
            if mol is None:
                continue
            keys = molecule_keys(mol)
        except (ValueError, KeyError):
            continue
        sequences = [v for k, v in row.items() if k.startswith('BindingDB Target Chain Sequence') and v]
        for pdb in relevant:
            for rec in by_pdb[pdb]:
                q = queries[rec['system_key']]
                match, flags = chemistry_match(q, keys)
                if match not in ('exact', 'normalized') or abs(p - rec['p_value']) > 1e-5:
                    continue
                target = any(sequence_match(a, b) for a in q['holo_sequences'].values() for b in sequences)
                matches[rec['system_key']].append(dict(reactant_set_id=row['BindingDB Reactant_set_id'],
                    target_sequence_matched=target, target_name=row.get('Target Name'),
                    chemistry_match=match, quality_flags=flags, value_nM=value,
                    doi=row.get('Article DOI'), pubmed=row.get('PMID'),
                    source=row.get('Curation/DataSource'), assay_ids=[], assay_descriptions=[]))
    print('[BINDINGDB_SCAN_COMPLETE]', n, sum(map(len, matches.values())), flush=True)
    rsids = {r['reactant_set_id'] for rows in matches.values() for r in rows}
    links = defaultdict(set)
    for row in zip_rows(directory / 'BindingDB_rsid_eaids_202610_tsv.zip'):
        if row['REACTANT_SET_ID'] in rsids:
            links[row['REACTANT_SET_ID']].update(row['ENTRYID_ASSAYID'].split(','))
    ids = set().union(*links.values()) if links else set()
    descriptions = {}
    for row in zip_rows(directory / 'BindingDB_Assays_202610_tsv.zip'):
        key = row['ENTRYID'] + '_' + row['ASSAYID']
        if key in ids:
            descriptions[key] = row
    for rows in matches.values():
        for row in rows:
            row['assay_ids'] = sorted(links[row['reactant_set_id']])
            row['assay_descriptions'] = [descriptions[i] for i in row['assay_ids'] if i in descriptions]
    dump(out / 'bindingdb_context.json', dict(scanned_rows=n, matches=dict(matches)))
    return matches


def run(args):
    RDLogger.DisableLog('rdApp.*')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    cache = out / 'rcsb_cache'
    cache.mkdir()
    dump(out / 'protocol.json', dict(candidate_only=True, training_started=False,
         input_candidates=str(args.candidates), queries=list(map(str, args.queries)),
         moad_csv=str(args.moad_csv), moad_url=MOAD_URL,
         bindingdb_dir=str(args.bindingdb_dir), hold_pdb=['1ws5', '3aj6'],
         hold_reason='original unit/table review unresolved; no guessed correction',
         unknown_ic50='retain flagged proposal, not claim biochemical or auto-publish'))
    records = [json.loads(s) for s in args.candidates.open() if s.strip()]
    records = [r for r in records if r['disposition'] == 'CANDIDATE_REQUIRES_SOURCE_REVIEW']
    queries = {}
    for file in args.queries:
        for line in file.open():
            q = json.loads(line)
            if q.get('query_status') == 'ready':
                queries[q['system_key']] = q
    moad = defaultdict(list)
    for row in csv.DictReader(args.moad_csv.open(encoding='utf-8-sig')):
        moad[row['pdbFile'].lower()].append(row)
    needed = {r['source_metadata']['PDBID'].lower() for r in records
              if r['endpoint'] == 'IC50' or r['source_review'] != 'SOURCE_VALUE_AND_RECEPTOR_CONFIRMED'}
    structures, errors = {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pdb: pool.submit(fetch_entry, pdb, cache) for pdb in sorted(needed)}
        for pdb, future in futures.items():
            try:
                structures[pdb] = future.result()
            except Exception as e:
                errors.append(dict(pdb=pdb, error=str(e)))
    dump(out / 'structure_context.json', dict(structures=structures, errors=errors))
    contexts = bindingdb_context(records, queries, args.bindingdb_dir, out)
    reviewed, proposal = [], []
    for rec in records:
        pdb = rec['source_metadata']['PDBID'].lower()
        q = queries[rec['system_key']]
        r = dict(rec, moad_original_rows=[], structure_entity_matches={}, bindingdb_matches=contexts[rec['system_key']])
        for source in moad[pdb]:
            if source['ligand_id'].strip().upper() != rec['source_metadata']['Ligand Name'].strip().upper():
                continue
            endpoint, value = moad_measurement(source)
            if endpoint == rec['endpoint'] and abs(value - rec['p_value']) < 1e-5 and source['symbol'].strip() == '=':
                r['moad_original_rows'].append(source)
        confirmed = rec['source_review'] == 'SOURCE_VALUE_AND_RECEPTOR_CONFIRMED'
        if pdb in structures:
            structure = structures[pdb]
            r['structure_entity_matches'] = entity_matches(q, structure['entities'])
            r['structure_citation'] = structure['citation']
            # A single-protein deposition plus exact source value can resolve the missing BioLiP row.
            if len(structure['entities']) == 1 and r['moad_original_rows'] and any(r['structure_entity_matches'].values()):
                confirmed = True
        descriptors = [a['DESCRIPTION'] for b in r['bindingdb_matches'] if b['target_sequence_matched']
                       for a in b['assay_descriptions'] if a.get('DESCRIPTION')]
        r['assay_context'] = assay_context(descriptors) if r['endpoint'] == 'IC50' else 'NOT_IC50'
        r['context_review'] = 'SOURCE_TARGET_CONFIRMED' if confirmed else 'SOURCE_OR_TARGET_REVIEW'
        if pdb in {'1ws5', '3aj6'}:
            r['context_review'] = 'ORIGINAL_UNIT_OR_CONSTRUCT_REVIEW'
        if r['assay_context'] in {'CELLULAR_DESCRIPTION_REVIEW', 'MIXED_ASSAY_CONTEXT_REVIEW'}:
            r['context_review'] = 'MATCHED_ASSAY_REQUIRES_REVIEW'
        if r['context_review'] == 'SOURCE_TARGET_CONFIRMED':
            flags = list(r.get('quality_flags', []))
            if r['assay_context'] == 'UNKNOWN_ASSAY_CONTEXT':
                flags.append('ic50_assay_context_unknown')
            proposal.append(dict(system_key=r['system_key'], sample_uids=r['sample_uids'],
                endpoint=r['endpoint'], p_value=r['p_value'], quality_flags=flags,
                chemistry_match=r['chemistry_match'], source_metadata=r['source_metadata'],
                source_review=r['source_review'], assay_context=r['assay_context']))
        reviewed.append(r)
    with (out / 'context_reviewed_candidates.jsonl').open('w', encoding='utf-8') as f:
        for r in reviewed:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    dump(out / 'increment_proposal.json', dict(schema='affinity_increment_proposal_v1',
         published=False, training_started=False, systems=proposal))
    summary = dict(status='COMPLETE_WITH_FETCH_ERRORS' if errors else 'COMPLETE',
        candidate_systems=len(reviewed), context_review_counts=dict(Counter(r['context_review'] for r in reviewed)),
        candidate_pt=len({u for r in reviewed for u in r['sample_uids']}),
        proposal_systems=len(proposal), proposal_pt=len({u for r in proposal for u in r['sample_uids']}),
        proposal_endpoint_systems=dict(Counter(r['endpoint'] for r in proposal)),
        ic50_context_counts=dict(Counter(r['assay_context'] for r in reviewed if r['endpoint'] == 'IC50')),
        structures_fetched=len(structures), fetch_errors=errors, new_published_labels=0, training_started=False)
    dump(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('candidates', 'moad-csv', 'bindingdb-dir', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--queries', type=Path, nargs='+', required=True)
    run(parser.parse_args())
