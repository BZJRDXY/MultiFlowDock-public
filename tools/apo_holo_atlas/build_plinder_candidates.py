"""Expand upstream PLINDER links into candidate ligand relations, never READY."""
import argparse
import collections
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from acquire_sources import publish_json, stamp, source_lock


def classify_scope(annotation):
    receptor = annotation.get('system_receptor_type') or ''
    contains_protein = 'protein' in receptor.split('+')
    receptor_scope = ('protein_only' if receptor == 'protein' else 'protein_with_nucleic_acid' if contains_protein
                      else 'nucleic_acid_only' if receptor else 'receptor_classification_pending')
    molecule = annotation.get('ligand_molecule_type')
    if not receptor or molecule is None:
        return 'CLASSIFICATION_PENDING', receptor_scope
    if contains_protein and molecule in ('SMALLMOLECULE', 'SACCHARIDE') and not annotation.get('ligand_is_ion'):
        return 'protein_small_molecule', receptor_scope
    return 'boundary_or_ion', receptor_scope


def reservoir(items, item, seen, size, rng):
    if len(items) < size:
        items.append(item)
    else:
        index = rng.randrange(seen)
        if index < size:
            items[index] = item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261012)
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    source = root / 'sources/PLINDER/2026-09/index'
    output = args.output_dir or root / 'tables/plinder_candidates'
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    cols = ['entry_pdb_id', 'system_id', 'system_biounit_id',
            'system_receptor_type', 'system_protein_chains_asym_id',
            'ligand_id', 'ligand_ccd_code', 'ligand_molecule_type',
            'ligand_instance_chain', 'ligand_instance_chains',
            'ligand_member_asym_ids', 'ligand_residue_numbers', 'ligand_auth_id',
            'ligand_protein_chains_asym_id', 'ligand_is_ion', 'ligand_is_covalent',
            'ligand_is_cofactor', 'ligand_is_artifact', 'ligand_is_invalid',
            'ligand_num_unresolved_heavy_atoms']
    links = pq.read_table(source / 'linked_apo_structures.parquet')
    annotations = pq.read_table(source / 'annotation_table.parquet', columns=cols)
    selected = annotations.filter(pc.is_in(annotations['system_id'],
                                          value_set=pc.unique(links['reference_system_id'])))
    by_system = collections.defaultdict(list)
    for row in selected.to_pylist():
        by_system[row['system_id']].append(row)
    sources = {r['entry_pdb_id']: r for r in pq.read_table(source / 'entry_sources.parquet').to_pylist()}
    rng = random.Random(args.seed)
    random_rows, buckets = [], collections.defaultdict(list)
    bucket_n = collections.Counter()
    counts = collections.Counter()
    buffer, part = [], 0
    schema = pa.schema([(key, pa.string()) for key in
        ['candidate_id', 'source', 'holo_entry', 'apo_entry', 'ligand_id',
         'scope', 'relation_evidence_status', 'record_json']])

    def flush():
        nonlocal part
        if buffer:
            pq.write_table(pa.Table.from_pylist(buffer, schema=schema),
                           output / f'part-{part:05d}.parquet', compression='zstd')
            part += 1
            buffer.clear()

    with source_lock(root / 'work/plinder.candidates.lock'):
        for batch in links.to_batches(max_chunksize=20000):
            for link in batch.to_pylist():
                annotation_rows = by_system.get(link['reference_system_id'], [])
                counts['unmatched_link_rows'] += int(not annotation_rows)
                for annotation in annotation_rows:
                    holo, apo = annotation['entry_pdb_id'], link['source_entry_id']
                    identity = 'PLINDER::' + annotation['ligand_id'] + '::' + apo + '::' + str(link['source_biounit_id']) + '::' + link['source_chain_instance']
                    scope, receptor_scope = classify_scope(annotation)
                    record = dict(candidate_id=identity, source='PLINDER', source_release='2026-09',
                                  holo_entry=holo, apo_entry=apo, annotation=annotation, link=link,
                                  holo_revision=sources.get(holo), apo_revision=sources.get(apo),
                                  scope=scope, receptor_scope=receptor_scope,
                                  target_protein_contact_annotation=bool(annotation['ligand_protein_chains_asym_id']),
                                  relation_evidence_status='unresolved')
                    counts['candidate_rows'] += 1
                    counts[scope] += 1
                    buffer.append(dict(candidate_id=identity, source='PLINDER', holo_entry=holo,
                                       apo_entry=apo, ligand_id=annotation['ligand_id'], scope=scope,
                                       relation_evidence_status='unresolved', record_json=json.dumps(record)))
                    if scope == 'protein_small_molecule':
                        reservoir(random_rows, record, counts[scope], 50, rng)
                    flags = {
                        'multichain': len(annotation['ligand_protein_chains_asym_id'] or []) > 1,
                        'missing_atoms': annotation['ligand_num_unresolved_heavy_atoms'] is not None and annotation['ligand_num_unresolved_heavy_atoms'] > 0,
                        'unknown_atom_completeness': annotation['ligand_num_unresolved_heavy_atoms'] is None,
                        'covalent': bool(annotation['ligand_is_covalent']),
                        'cofactor': bool(annotation['ligand_is_cofactor']),
                        'saccharide': annotation['ligand_molecule_type'] == 'SACCHARIDE',
                        'artifact': bool(annotation['ligand_is_artifact']),
                        'apo_environment': bool(link['source_num_contacting_ions'] or link['source_num_contacting_artifacts'] or link['source_num_contacting_other_ligands']),
                        'boundary': scope == 'boundary_or_ion',
                        'multi_component': len(annotation['ligand_member_asym_ids'] or []) > 1,
                    }
                    for flag, active in flags.items():
                        if active:
                            bucket_n[flag] += 1
                            reservoir(buckets[flag], record, bucket_n[flag], 15, rng)
                    if len(buffer) >= 50000:
                        flush()
        flush()
        chosen = []
        used = set()
        for row in random_rows:
            if row['candidate_id'] not in used:
                chosen.append(dict(row, selection_reason='fixed_random_source_stratum'))
                used.add(row['candidate_id'])
        random_n = len(chosen)
        positions = collections.Counter()
        while len(chosen) < 100:
            added = False
            for flag, rows in buckets.items():
                while positions[flag] < len(rows):
                    row = rows[positions[flag]]
                    positions[flag] += 1
                    if row['candidate_id'] not in used:
                        chosen.append(dict(row, selection_reason='directed:' + flag))
                        used.add(row['candidate_id'])
                        added = True
                        break
                if len(chosen) == 100:
                    break
            if not added:
                break
        publish_json(root / 'work/plinder_pilot100_manifest.json',
                     dict(seed=args.seed, sampling='50 random source-stratum + 50 directed; no outcome resampling',
                          random_n=random_n, candidates=chosen))
        publish_json(root / 'tables/plinder_candidate_inventory.json',
                     dict(source='PLINDER', release='2026-09', completed_at=stamp(),
                          annotation_rows_with_links=selected.num_rows, counts=dict(counts),
                          directed_population_counts=dict(bucket_n), parts=part,
                          output_dir=str(output), pilot_candidates=len(chosen), verified_triplets=0))
        print(json.dumps(dict(counts=counts, parts=part, pilot_candidates=len(chosen))), flush=True)


if __name__ == '__main__':
    main()
