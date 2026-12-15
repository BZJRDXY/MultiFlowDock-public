"""Cross-check HiQBind candidates against existing BioLiP/MOAD provenance, without publication."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re

from match_experimental_affinity_sources import parse_measurements, sequence_match

ASSOCIATION = re.compile(r'Ka\s*=\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)\s*M\^-1', re.I)


def source_measurements(text):
    yield from parse_measurements(text)
    # For an association constant in M^-1, Kd(M)=1/Ka; hence pKd=log10(Ka).
    for match in ASSOCIATION.finditer(text):
        value = float(match[1])
        if value > 0 and math.isfinite(value):
            yield dict(endpoint='Kd', relation='=', p_value=math.log10(value), raw_value=match[0])


def review(record, queries, source_rows):
    result = dict(record, source_review='NO_CORRESPONDING_SOURCE_VALUE', source_confirmations=[])
    if record['disposition'] != 'CANDIDATE_REQUIRES_SOURCE_REVIEW':
        result['source_review'] = record['disposition']
        return result
    if record['p_value'] < 0 or record['p_value'] > 15:
        # A diagnostic flag, not a claim that every value outside this range is intrinsically invalid.
        result['source_review'] = 'EXTREME_VALUE_OR_UNIT_REQUIRES_ORIGINAL_SOURCE'
        return result
    metadata = record['source_metadata']
    q = queries[record['system_key']]
    source = metadata['Binding Affinity Source']
    columns = ['affinity_binding_moads'] if source == 'MOAD' else ['affinity_bindingdbs']
    for row in source_rows:
        if row['ligand_ids_or_files'].strip().upper() != metadata['Ligand Name'].strip().upper():
            continue
        sequences = [s.strip() for s in re.split('[,;]', row['receptor_sequences']) if s.strip()]
        target = any(sequence_match(a, b) for a in q['holo_sequences'].values() for b in sequences)
        for column in columns:
            for measurement in source_measurements(row.get(column, '')):
                if (measurement['endpoint'] != record['endpoint'] or measurement['relation'] != '='
                        or abs(measurement['p_value'] - record['p_value']) > 1e-5):
                    continue
                result['source_confirmations'].append(dict(column=column, raw_value=measurement['raw_value'],
                    receptor_sequence_confirmed=target, receptor_chains=row.get('receptor_chains'),
                    uniprot=row.get('uniprot_ids'), pubmed=row.get('pubmed_ids')))
    if any(x['receptor_sequence_confirmed'] for x in result['source_confirmations']):
        result['source_review'] = 'SOURCE_VALUE_AND_RECEPTOR_CONFIRMED'
    elif result['source_confirmations']:
        result['source_review'] = 'SOURCE_VALUE_CONFIRMED_RECEPTOR_REVIEW'
    return result


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = [json.loads(s) for s in args.candidates.open() if s.strip()]
    queries = {}
    for path in args.queries:
        for line in path.open():
            q = json.loads(line)
            if q.get('query_status') == 'ready':
                queries[q['system_key']] = q
    pdbs = {r['source_metadata']['PDBID'].lower() for r in records}
    source_rows = defaultdict(list)
    with args.biolip.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['pdb_ids'].lower() in pdbs:
                source_rows[row['pdb_ids'].lower()].append(row)
    reviewed = [review(r, queries, source_rows[r['source_metadata']['PDBID'].lower()]) for r in records]
    with (args.output_dir / 'reviewed_candidates.jsonl').open('w') as f:
        for r in reviewed:
            f.write(json.dumps(r) + '\n')
    confirmed = [r for r in reviewed if r['source_review'] == 'SOURCE_VALUE_AND_RECEPTOR_CONFIRMED']
    summary = dict(source_review_counts=dict(Counter(r['source_review'] for r in reviewed)),
        source_confirmed_candidate_systems=len({r['system_key'] for r in confirmed}),
        source_confirmed_candidate_pt=len({uid for r in confirmed for uid in r['sample_uids']}),
        source_confirmed_endpoint_counts=dict(Counter(r['endpoint'] for r in confirmed)),
        source_confirmed_ka_records=sum(r['source_metadata']['Binding Affinity Annotation'].startswith('Ka=') for r in confirmed),
        new_published_labels=0, training_started=False,
        limits=['existing-source cross-check, not independent experimental replication',
                'IC50 assay context and dataset aggregation still require release review'],
        inputs=dict(candidates=str(args.candidates), queries=list(map(str, args.queries)), biolip=str(args.biolip)))
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('candidates', 'biolip', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--queries', type=Path, nargs='+', required=True)
    run(parser.parse_args())
