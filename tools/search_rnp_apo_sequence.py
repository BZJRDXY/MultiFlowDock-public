#!/usr/bin/env python3
"""Additional experimental RCSB sequence discovery; hits are NOT accepted apo.

Search the known native holo anchor entity, retain matched candidate entities
and chain namespaces, exclude the same PDB entry. Site occupancy and native
assembly QA remain downstream requirements. No apo/holo RMSD ranking.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import urllib.request
import urllib.error

import gemmi
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from multiflowdock import experimental_apo_validation as val
from multiflowdock.apo_retrieval import paged_entity_search
from tools.expand_experimental_apo_candidates import search_sequence, search_payload
from tools.prepare_dockgen_apo_comparison import download
from tools.prepare_runs_n_poses import write_json, write_jsonl
from tools.prepare_runs_n_poses_pilot_pairs import read_rows


def search_without_nonpolymer(sequence, limit, *, start=0, identity=.9, return_type='polymer_entity'):
    """Additional discovery priority, not a global apo-admission requirement."""
    payload = search_payload(sequence, limit, start=start, identity=identity, return_type=return_type)
    payload['query'] = dict(type='group', logical_operator='and', nodes=[payload['query'],
        dict(type='terminal', service='text', parameters=dict(
            attribute='rcsb_entry_info.nonpolymer_entity_count', operator='equals', value=0))])
    for attempt in range(3):
        try:
            request = urllib.request.Request('https://search.rcsb.org/rcsbsearch/v2/query',
                data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 204:
                    return dict(query=payload, total_count=0, result_set=[])
                return dict(query=payload, **json.load(response))
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
            if attempt == 2:
                raise
        except (TimeoutError, OSError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--case-id', action='append', required=True)
    p.add_argument('--entry-budget', type=int, default=100)
    p.add_argument('--identity', type=float, default=.90)
    p.add_argument('--without-nonpolymer', action='store_true',
                   help='Additional ligand-free-entry priority search; does not replace broad discovery')
    a = p.parse_args()
    if not 1 <= a.entry_budget <= 500 or not .5 <= a.identity <= 1:
        p.error('invalid discovery budget/identity')
    queries = {r['case_id']: r for r in read_rows(a.task / 'full_20261004_223655/native_queries.jsonl')}
    cases = sorted(set(a.case_id))
    if set(cases) - queries.keys():
        p.error('unknown native query target')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    reports, candidates, structure_reviews, source_reviews = [], [], [], []
    write_jsonl(a.output_dir / 'candidates_pending_site_qa.jsonl', [])
    write_json(a.output_dir / 'run_config.json', dict(args=vars(a), training=False,
        sequence_hits_are_apo=False, rmsd_ceiling=None, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    for case in cases:
        q = queries[case]
        entry = val._load_entry(Path(q['raw_mmcif']), q['pdb_id'] if 'pdb_id' in q else q['ahoj_query'].split()[0])
        atoms, _ = val.resolve_chain_rows(entry, q['source_author_chain'], namespace='author')
        entities = {r['entity_id'] for r in atoms if r['is_protein']}
        if len(entities) != 1:
            raise ValueError('NATIVE_ANCHOR_ENTITY_NOT_UNIQUE:' + case)
        entity = next(iter(entities))
        block = gemmi.cif.read(str(q['raw_mmcif'])).sole_block()
        sequences = {gemmi.cif.as_string(r[0]): re.sub(r'\s+', '', gemmi.cif.as_string(r[1]))
                     for r in block.find(['_entity_poly.entity_id', '_entity_poly.pdbx_seq_one_letter_code_can'])}
        sequence = sequences[entity]
        if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWYXBZUO]+', sequence) or len(sequence) < 25:
            raise ValueError('NATIVE_ENTITY_SEQUENCE_UNSUPPORTED:' + case)
        groups[sequence].append(dict(case_id=case, source_query=q['ahoj_query'], raw_holo=q['raw_mmcif'],
                                    source_author_chain=q['source_author_chain'], query_entity_id=entity))
    for sequence, group in groups.items():
        name = hashlib.sha256(sequence.encode()).hexdigest()[:16]
        search_path = a.output_dir / ('sequence_' + name + '.json')
        # All same-entry hits are removed separately for each query below.
        try:
            search = paged_entity_search(sequence, search_without_nonpolymer if a.without_nonpolymer else search_sequence,
                                        budget=a.entry_budget, identity=a.identity)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise
            source_reviews.append(dict(native_queries=group, error=f'HTTP_{exc.code}', status='SEARCH_SOURCE_RETRY_REQUIRED'))
            write_jsonl(a.output_dir / 'search_source_reviews.jsonl', source_reviews)
            continue
        except (TimeoutError, OSError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and not str(exc).startswith('RCSB_SEARCH_FAILED:'):
                raise
            source_reviews.append(dict(native_queries=group, error=str(exc), status='SEARCH_SOURCE_RETRY_REQUIRED'))
            write_jsonl(a.output_dir / 'search_source_reviews.jsonl', source_reviews)
            continue
        write_json(search_path, dict(sequence=sequence, native_queries=group, **search))
        for hit in search['result_set']:
            pdb = hit['identifier']; path = a.output_dir / 'raw_candidates' / (pdb + '.cif')
            try:
                download('https://files.rcsb.org/download/' + pdb.upper() + '.cif', path)
                entry = val._load_entry(path, pdb)
                chains = defaultdict(list)
                for atom in entry['atom_rows']:
                    if atom['is_protein'] and atom['entity_id'] in hit['entity_ids']:
                        chains[atom['label_chain']].append(atom)
                if not chains:
                    raise ValueError('MATCHED_ENTITY_WITHOUT_PROTEIN_ATOMS')
                for label, atoms in chains.items():
                    authors = {x['auth_chain'] for x in atoms}
                    if len(authors) != 1:
                        raise ValueError('MATCHED_LABEL_AUTHOR_CHAIN_NOT_UNIQUE')
                    precheck = val.evaluate_chain_precheck(method_names=entry['methods'], atom_rows=atoms)
                    residues = val._protein_residues(atoms)
                    frames = sum({'N', 'CA', 'C'} <= r['atoms'].keys() for r in residues)
                    review = dict(pdb_id=pdb, label_chain=label, author_chain=next(iter(authors)),
                                  backbone_complete_residues=frames, raw_precheck=precheck)
                    structure_reviews.append(review)
                    if not frames or not precheck['raw_chain_precheck_pass']:
                        continue
                    for q in group:
                        if pdb == q['source_query'].split()[0].lower():
                            continue
                        candidates.append(dict(case_id=q['case_id'], apo_id=pdb+'_'+next(iter(authors)),
                            source='RCSB_entity_sequence', chain_namespace='author', source_query=q['source_query'],
                            metadata=dict(query_entity_id=q['query_entity_id'], candidate_entity_ids=hit['entity_ids'],
                                candidate_label_chain=label, search_record=str(search_path), native_query=q,
                                raw_candidate=str(path), discovery_identity_cutoff=a.identity),
                            status='EXPERIMENTAL_SEQUENCE_CANDIDATE_NOT_SITE_OR_ASSEMBLY_VERIFIED'))
            except Exception as exc:
                structure_reviews.append(dict(pdb_id=pdb, status='STRUCTURE_REVIEW', error=f'{type(exc).__name__}:{exc}'))
            write_jsonl(a.output_dir / 'candidate_structures_reviews.jsonl', structure_reviews)
            write_jsonl(a.output_dir / 'candidates_pending_site_qa.jsonl', candidates)
            write_json(a.output_dir / 'status.json', dict(status='DISCOVERY_RUNNING', reviewed_entries=len({x['pdb_id'] for x in structure_reviews}),
                candidate_records=len(candidates), candidate_targets=len({x['case_id'] for x in candidates}), pt_count=0))
            print('[SEQUENCE_ENTRY]', pdb, 'candidate_records=', len(candidates), flush=True)
        reports.append(dict(sequence_record=str(search_path), target_n=len(group), total_hits=search['total_count'],
                            examined_entries=len(search['result_set'])))
    write_json(a.output_dir / 'status.json', dict(status='DISCOVERY_COMPLETE_NOT_PT', searches=reports,
        candidate_records=len(candidates), candidate_targets=len({x['case_id'] for x in candidates}),
        source_review_sequences=len(source_reviews), source_review_targets=sum(len(x['native_queries']) for x in source_reviews),
        pt_count=0, training=False))


if __name__ == '__main__':
    main()
