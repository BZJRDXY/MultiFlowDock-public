"""Freeze a traceable AHoJ pilot from currently published upstream parts.

The archive import may still run. This is explicitly a prefix population,
never a claim of full-source coverage or a final cross-source deduplication.
"""
import argparse
import collections
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from acquire_sources import publish_json, stamp
from build_plinder_candidates import reservoir


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261012)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    if args.output.exists():
        raise FileExistsError(args.output)
    parts = sorted((root / 'tables/ahoj_v2c_upstream').glob('apo-*.parquet'))
    if not parts:
        raise ValueError('No completely published AHoJ parts')
    taxonomy = collections.defaultdict(set)
    ion_codes = set()
    for batch in pq.ParquetFile(root / 'sources/PLINDER/2026-09/index/annotation_table.parquet').iter_batches(
            columns=['ligand_ccd_code', 'ligand_molecule_type', 'ligand_is_ion']):
        for row in batch.to_pylist():
            taxonomy[row['ligand_ccd_code']].add(row['ligand_molecule_type'])
            if row['ligand_is_ion']:
                ion_codes.add(row['ligand_ccd_code'])
    counts, populations = collections.Counter(), collections.Counter()
    random_rows, directed = [], collections.defaultdict(list)
    rng = random.Random(args.seed)
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(batch_size=20000):
            for row in batch.to_pylist():
                raw = json.loads(row['raw_source_json'])
                counts['source_rows'] += 1
                query = row['query_key'].split('-', 3)
                if len(query) != 4 or not raw.get('structure'):
                    counts['identity_unresolved_rows'] += 1
                    continue
                holo, auth, ccd, residue = query
                types = taxonomy.get(ccd, set())
                main_scope = raw.get('POI_type') == 'lig' and bool(types.intersection({'SMALLMOLECULE', 'SACCHARIDE'})) and ccd not in ion_codes
                record = dict(candidate_id='AHoJ::' + row['archive_member'] + '::' + row['row_number'],
                              source='AHoJ-DB', source_release='v2c', holo_entry=holo,
                              apo_entry=raw['structure'], query_auth_chain=auth, query_ccd=ccd,
                              query_auth_residue=residue, upstream=raw,
                              archive_member=row['archive_member'], archive_row_number=row['row_number'],
                              upstream_part=str(part.relative_to(root)),
                              scope='protein_small_molecule' if main_scope else 'CLASSIFICATION_PENDING' if not types else 'boundary_or_ion',
                              taxonomy_evidence='PLINDER 2026-09 source annotations by CCD; classification only')
                counts[record['scope']] += 1
                if main_scope:
                    reservoir(random_rows, record, counts[record['scope']], 50, rng)
                flags = dict(
                    large_pocket_change=(number(raw.get('pocket_rms')) or 0) > 4,
                    large_global_change=(number(raw.get('rmsd')) or 0) > 4,
                    unobserved=(number(raw.get('unobserved_rsd')) or 0) > 0,
                    multi_chain=any(c in raw.get('chains3', '') for c in ',; -'),
                    other_site_ligand=bool(raw.get('allostery_lig')),
                    mapped_site_environment=bool(raw.get('nonquery_ligs') or raw.get('pocket_ptm') or raw.get('pocket_nuc')),
                    unknown_chemical_class=not bool(types),
                    cofactor=ccd in {'ATP', 'ADP', 'NAD', 'NAP', 'FAD', 'FMN', 'HEM'},
                    boundary=not main_scope)
                for key, active in flags.items():
                    if active:
                        populations[key] += 1
                        reservoir(directed[key], record, populations[key], 15, rng)
    chosen = [dict(r, selection_reason='fixed_random_source_prefix_stratum') for r in random_rows]
    used = {r['candidate_id'] for r in chosen}
    positions = collections.Counter()
    while len(chosen) < 100:
        added = False
        for key, rows in directed.items():
            while positions[key] < len(rows):
                row = rows[positions[key]]
                positions[key] += 1
                if row['candidate_id'] not in used:
                    chosen.append(dict(row, selection_reason='directed:' + key))
                    used.add(row['candidate_id'])
                    added = True
                    break
            if len(chosen) == 100:
                break
        if not added:
            break
    publish_json(args.output, dict(source='AHoJ-DB', source_release='v2c', created_at=stamp(), seed=args.seed,
                 population_scope='immutable published prefix parts at selection; NOT full archive',
                 parts=[str(p.relative_to(root)) for p in parts], counts=dict(counts),
                 directed_population_counts=dict(populations), candidates=chosen,
                 import_status_at_selection=json.loads((root / 'tables/ahoj_source_inventory.json').read_text())))
    print(json.dumps(dict(counts=counts, published_parts=len(parts), selected=len(chosen))), flush=True)


if __name__ == '__main__':
    main()
