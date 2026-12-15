"""Isolated, evidence-only microheterogeneity probe; never publishes labels.

No production function/default changes. Only explicit precommitted cases run.
The full deposited identity sets remain intact. A microheterogeneous chain
requires a unique deposited reference mapping, not a best sequence alignment.
"""
import collections
import copy
import json
import os
from pathlib import Path
import resource
import sys
import time

import extract_pilot as ex
import run_existing_evidence as replay
from acquire_sources import publish_json


class NativeIdentityProof:
    def __init__(self):
        self.original_map = ex.map_sequence
        self.records = []

    def side(self, block, rows):
        entities = {r['label_entity_id'] for r in rows}
        chains = {r['label_asym_id'].split('.', 1)[-1] for r in rows}
        models = {r.get('pdbx_PDB_model_num', '1') for r in rows}
        if any(len(v) != 1 for v in (entities, chains, models)):
            raise ValueError('MICRO_PROBE_ENTITY_CHAIN_AUTHOR_MODEL_AMBIGUOUS')
        entity, chain, model = (next(iter(v)) for v in (entities, chains, models))
        seq = block.get_mmcif_category('_entity_poly_seq.')
        declared = collections.defaultdict(set)
        sequence_rows = []
        for i, eid in enumerate(seq.get('entity_id', [])):
            if eid == entity:
                declared[int(seq['num'][i])].add(seq['mon_id'][i])
                sequence_rows.append({k: v[i] for k, v in seq.items()})
        if not declared:
            raise ValueError('MICRO_PROBE_NO_DEPOSITED_SEQUENCE')
        micro = {str(n): sorted(v) for n, v in declared.items() if len(v) > 1}
        observed = collections.defaultdict(lambda: collections.defaultdict(list))
        other_models = collections.defaultdict(set)
        authors = set()
        for r in ex.atom_rows(block):
            if r['label_asym_id'] != chain or r['label_entity_id'] != entity:
                continue
            label = r['label_seq_id']
            if label in ('.', '?', ''):
                continue
            if r.get('pdbx_PDB_model_num', '1') != model:
                other_models[label].add(r['label_comp_id'])
                continue
            authors.add(r['auth_asym_id'])
            observed[label][r['label_comp_id']].append(dict(
                atom=r['label_atom_id'], altloc=r.get('label_alt_id'),
                occupancy=r.get('occupancy'), author=r['auth_seq_id'],
                insertion=r.get('pdbx_PDB_ins_code')))
        # Assembly views deliberately rewrite author IDs to instance names;
        # deposited DBREF/scheme must use the source atom table's author ID.
        if len(authors) != 1:
            raise ValueError('MICRO_PROBE_NATIVE_AUTHOR_CHAIN_AMBIGUOUS')
        author = next(iter(authors))
        refs = block.get_mmcif_category('_struct_ref.')
        ref_entities = {rid: (refs.get('entity_id', [''] * len(refs['id']))[i],
                             refs.get('db_name', [''] * len(refs['id']))[i])
                        for i, rid in enumerate(refs.get('id', []))}
        rs = block.get_mmcif_category('_struct_ref_seq.')
        references = []
        for i, strand in enumerate(rs.get('pdbx_strand_id', [])):
            if author not in [v.strip() for v in strand.split(',')]:
                continue
            eid, database = ref_entities.get(rs['ref_id'][i], ('', ''))
            if eid != entity or not database:
                continue
            keys = ('seq_align_beg', 'seq_align_end', 'db_align_beg', 'db_align_end')
            try:
                b, e, rb, re = [int(rs[k][i]) for k in keys]
            except (ValueError, KeyError):
                continue
            if e - b != re - rb:
                continue
            ins = ('pdbx_seq_align_beg_ins_code', 'pdbx_seq_align_end_ins_code',
                   'pdbx_db_align_beg_ins_code', 'pdbx_db_align_end_ins_code')
            if any(rs.get(k, [None] * len(rs['ref_id']))[i] not in (None, '', '.', '?', False) for k in ins):
                continue
            accession = rs.get('pdbx_db_accession', [''] * len(rs['ref_id']))[i]
            if accession in ('', '.', '?'):
                continue
            references.append(dict(database=database, accession=accession,
                                   label_begin=b, label_end=e,
                                   reference_begin=rb, reference_end=re))
        scheme = block.get_mmcif_category('_pdbx_poly_seq_scheme.')
        scheme_rows = [{k: v[i] for k, v in scheme.items()}
                       for i, c in enumerate(scheme.get('asym_id', [])) if c == chain]
        return dict(entity=entity, source_label_asym_id=chain, author=author,
                    selected_model=model, declared_sets={str(n): sorted(v) for n, v in declared.items()},
                    deposited_sequence_rows=sequence_rows, microheterogeneous_positions=micro,
                    observed={n: dict(v) for n, v in observed.items()},
                    other_model_identities={n: sorted(v) for n, v in other_models.items() if n in micro},
                    references=references, author_label_scheme=scheme_rows)

    def mapping(self, ab, ar, hb, hr):
        try:
            return self.original_map(ab, ar, hb, hr)
        except ValueError as error:
            if str(error) != 'SEQRES_MISSING_OR_MICROHETEROGENEOUS':
                raise
        proof = dict(apo=self.side(ab, ar), holo=self.side(hb, hr), status='UNRESOLVED')
        self.records.append(proof)
        try:
            for side in ('apo', 'holo'):
                f = proof[side]
                if any(len(identities) != 1 for identities in f['observed'].values()):
                    raise ValueError('MULTIPLE_NATIVE_IDENTITIES_OBSERVED_NO_CONFORMER_SELECTION')
                for n, identities in f['observed'].items():
                    if any(c not in f['declared_sets'].get(n, []) for c in identities):
                        raise ValueError('OBSERVED_COMPONENT_NOT_IN_DEPOSITED_IDENTITY_SET')
                for n, identities in f['other_model_identities'].items():
                    current = set(f['observed'].get(n, {}))
                    if current and set(identities) != current:
                        raise ValueError('ALTERNATE_MODEL_IDENTITY_CONFLICT')
            a, h = proof['apo'], proof['holo']
            shared = [(ha, aa) for ha in h['references'] for aa in a['references']
                      if (ha['database'], ha['accession']) == (aa['database'], aa['accession'])]
            if len(shared) != 1:
                raise ValueError('UNIQUE_INDEPENDENT_DEPOSITED_REFERENCE_PAIR_UNAVAILABLE')
            href, aref = shared[0]
            mapping = {}
            for hn in h['declared_sets']:
                label = int(hn)
                reference = href['reference_begin'] + label - href['label_begin']
                if not href['label_begin'] <= label <= href['label_end']:
                    continue
                if not aref['reference_begin'] <= reference <= aref['reference_end']:
                    continue
                alabel = str(aref['label_begin'] + reference - aref['reference_begin'])
                if alabel in a['declared_sets']:
                    mapping[hn] = alabel
            if not mapping or len(set(mapping.values())) != len(mapping):
                raise ValueError('DEPOSITED_REFERENCE_MAPPING_EMPTY_OR_NONINJECTIVE')
            # Every observed holo residue must be mapped by this independent
            # reference, not by equal local numbers or set intersection.
            if not set(h['observed']) <= set(mapping):
                raise ValueError('OBSERVED_HOLO_RESIDUES_OUTSIDE_UNIQUE_REFERENCE_COVERAGE')
            for side, facts in [('holo', h), ('apo', a)]:
                for n, observed in facts['observed'].items():
                    scheme = [s for s in facts['author_label_scheme'] if str(s.get('seq_id')) == n]
                    if not scheme:
                        raise ValueError('AUTHOR_LABEL_SCHEME_SUPPORT_MISSING')
                    for comp, atoms in observed.items():
                        if not any(s.get('mon_id') == comp for s in scheme):
                            raise ValueError('OBSERVED_IDENTITY_NOT_IN_AUTHOR_LABEL_SCHEME')
            proof.update(status='UNIQUE_DEPOSITED_REFERENCE_MAPPING', mapping=mapping,
                         shared_reference=dict(holo=href, apo=aref),
                         scope='Explicit source chain pairing; unique deposited database/range; no alignment ranking or chemical-identity collapse')
            sets_equal = list(h['declared_sets'].values()) == list(a['declared_sets'].values())
            return mapping, dict(score=len(mapping), cigar='NOT_USED_DEPOSITED_REFERENCE',
                exact_sequence=sets_equal, apo_sequence_length=len(a['declared_sets']),
                holo_sequence_length=len(h['declared_sets']), microheterogeneity_evidence=copy.deepcopy(proof))
        except ValueError as error:
            proof['failure'] = str(error)
            raise ValueError('MICROHETEROGENEITY_REMAINS_UNKNOWN:' + str(error)) from error


def main():
    root, selection, output = map(Path, sys.argv[1:4])
    start, cpu = time.monotonic(), time.process_time()
    selected = json.loads(selection.read_text())['records']
    assert len(selected) <= 32
    proof = NativeIdentityProof()
    original_extract = ex.extract

    def guarded_extract(source, r, folder, session):
        protein = source['annotation'].get('ligand_protein_chains_asym_id') or source['annotation']['system_protein_chains_asym_id']
        if len(protein) > 1 and not source['link'].get('declared_holo_apo_chain_pairs'):
            # Preserve old path if it has no heterogeneity; never select a new
            # microheterogeneous chain from a maximum mapping score.
            old = ex.map_sequence
            ex.map_sequence = proof.original_map
            try:
                return original_extract(source, r, folder, session)
            finally:
                ex.map_sequence = old
        return original_extract(source, r, folder, session)

    ex.map_sequence = proof.mapping
    ex.extract = guarded_extract
    sys.argv = ['run_existing_evidence.py', '--root', str(root), '--selection', str(selection),
                '--output', str(output), '--cpu-seconds', '1800']
    try:
        replay.main()
    finally:
        publish_json(output.parent / (output.name + '_identity_proofs.json'), dict(
            created_at=time.strftime('%FT%T%z'), records=proof.records,
            scientific_release_updated=False, coordinator_gate='representative evidence only',
            process_cpu_seconds=time.process_time() - cpu,
            wall_seconds=time.monotonic() - start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            pid=os.getpid()))


if __name__ == '__main__':
    main()
