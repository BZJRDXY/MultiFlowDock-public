"""Freeze bounded source-order production requests; retain aliases and source refs."""
import argparse
import collections
import json
import sqlite3
from pathlib import Path

import pyarrow.parquet as pq

from acquire_sources import publish_json, stamp, source_lock
from build_plinder_candidates import classify_scope


def request_key(record):
    if record['source'] == 'PLINDER':
        a, link = record['annotation'], record['link']
        values = ['PLINDER_ASSEMBLY', record['holo_entry'], record.get('holo_revision'),
                  a['system_biounit_id'], sorted(a['ligand_instance_chains']),
                  sorted(a['ligand_protein_chains_asym_id'] or a['system_protein_chains_asym_id']),
                  record['apo_entry'], record.get('apo_revision'), link['source_biounit_id'], link['source_chain_instance']]
    else:
        values = ['AHOJ_ASU_AUTHOR', record['holo_entry'], record['query_auth_chain'],
                  record['query_ccd'], record['query_auth_residue'], record['apo_entry'],
                  record['upstream'].get('chains3'), record['upstream'].get('aln_q_chains')]
    return json.dumps([record['source_release']] + values, sort_keys=True, separators=(',', ':'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-source', type=int, default=2000)
    p.add_argument('--microbatch-size', type=int, default=10)
    p.add_argument('--after-run', type=Path, help='Continue after this frozen source cursor and retain prior request aliases')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    if args.per_source < 1 or args.microbatch_size < 1:
        raise ValueError('Positive bounded queue sizes required')
    root = args.root
    prior_queue = json.loads((args.after_run / 'queue_inventory.json').read_text()) if args.after_run else None
    registry_path = root / 'production/request_identity.sqlite'
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry = sqlite3.connect(registry_path, timeout=60)
    registry.execute('CREATE TABLE IF NOT EXISTS requests (request_key TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, manifest TEXT NOT NULL)')
    registry.execute('CREATE TABLE IF NOT EXISTS registered_manifests (manifest TEXT PRIMARY KEY)')

    def register_manifest(path):
        path = str(Path(path).resolve())
        if registry.execute('SELECT 1 FROM registered_manifests WHERE manifest=?', (path,)).fetchone():
            return
        for record in json.loads(Path(path).read_text())['candidates']:
            registry.execute('INSERT OR IGNORE INTO requests VALUES (?,?,?)', (request_key(record), record['candidate_id'], path))
        registry.execute('INSERT INTO registered_manifests VALUES (?)', (path,))

    ancestors, ancestor = [], args.after_run
    while ancestor:
        ancestor = Path(ancestor).resolve()
        if ancestor in ancestors:
            raise ValueError('Production parent lineage contains a cycle')
        ancestors.append(ancestor)
        previous = json.loads((ancestor / 'queue_inventory.json').read_text())
        for item in previous['batches']:
            register_manifest(item['manifest'])
        ancestor = previous.get('parent_run')
    register_manifest(root / 'work/pilot200_manifest_20261012.json')
    registry.commit()
    prior_manifest = json.loads((root / 'work/pilot200_manifest_20261012.json').read_text())
    prior_ids = {r['candidate_id'] for r in prior_manifest['candidates']}
    taxonomy, ions = collections.defaultdict(set), set()
    for batch in pq.ParquetFile(root / 'sources/PLINDER/2026-09/index/annotation_table.parquet').iter_batches(
            columns=['ligand_ccd_code', 'ligand_molecule_type', 'ligand_is_ion']):
        for row in batch.to_pylist():
            taxonomy[row['ligand_ccd_code']].add(row['ligand_molecule_type'])
            if row['ligand_is_ion']:
                ions.add(row['ligand_ccd_code'])
    source_dirs = {'PLINDER': root / 'tables/plinder_candidates_20261012_r2',
                   'AHoJ-DB': root / 'tables/ahoj_v2c_upstream'}
    manifests, inventory = [], {}
    with source_lock(args.output / 'queue_prepare.lock'):
        for source, directory in source_dirs.items():
            records, aliases, seen, reused = [], [], {}, []
            counts, scope_counts = collections.Counter(), collections.Counter()
            paths = sorted(directory.glob('part-*.parquet' if source == 'PLINDER' else 'apo-*.parquet'))
            for path in paths:
                cursor = prior_queue['sources'][source] if prior_queue else None
                relative_path = str(path.relative_to(root))
                if cursor and relative_path < cursor['last_source_file']:
                    continue
                ordinal = 0
                for batch in pq.ParquetFile(path).iter_batches(batch_size=5000):
                    for row in batch.to_pylist():
                        reference = dict(source_file=str(path.relative_to(root)), source_row_zero_based=ordinal)
                        ordinal += 1
                        if cursor and relative_path == cursor['last_source_file'] and ordinal - 1 <= cursor['last_row_zero_based']:
                            continue
                        counts['source_rows_examined'] += 1
                        if source == 'PLINDER':
                            record = json.loads(row['record_json'])
                            record['scope'], record['receptor_scope'] = classify_scope(record['annotation'])
                        else:
                            raw = json.loads(row['raw_source_json'])
                            identity = row['query_key'].split('-', 3)
                            if len(identity) != 4 or not raw.get('structure'):
                                aliases.append(dict(**reference, status='SOURCE_IDENTITY_PENDING', source_row=row))
                                counts['source_identity_pending'] += 1
                                continue
                            holo, author, ccd, residue = identity
                            types = taxonomy.get(ccd, set())
                            scope = ('protein_small_molecule' if raw.get('POI_type') == 'lig' and types.intersection({'SMALLMOLECULE', 'SACCHARIDE'}) and ccd not in ions
                                     else 'CLASSIFICATION_PENDING' if not types else 'boundary_or_ion')
                            record = dict(candidate_id='AHoJ::' + row['archive_member'] + '::' + row['row_number'],
                                source='AHoJ-DB', source_release='v2c', holo_entry=holo, apo_entry=raw['structure'],
                                query_auth_chain=author, query_ccd=ccd, query_auth_residue=residue, upstream=raw,
                                archive_member=row['archive_member'], archive_row_number=row['row_number'],
                                upstream_part=str(path.relative_to(root)), scope=scope,
                                taxonomy_evidence='PLINDER CCD source annotation; classification only, unknowns retained')
                        reference['source_candidate_id'] = record['candidate_id']
                        if record['candidate_id'] in prior_ids:
                            reused.append(reference)
                            counts['already_in_fixed_pilot'] += 1
                            continue
                        key = request_key(record)
                        previous_request = registry.execute('SELECT candidate_id,manifest FROM requests WHERE request_key=?', (key,)).fetchone()
                        if previous_request:
                            same_run = args.output.resolve() in Path(previous_request[1]).parents
                            aliases.append(dict(**reference, representative_candidate_id=previous_request[0],
                                                representative_manifest=previous_request[1], status='EXACT_REQUEST_ALIAS' if same_run else 'EXACT_REQUEST_ALREADY_QUEUED'))
                            counts['exact_duplicate_request_rows' if same_run else 'prior_run_exact_request_rows'] += 1
                            continue
                        if key in seen:
                            aliases.append(dict(**reference, representative_candidate_id=seen[key], status='EXACT_REQUEST_ALIAS'))
                            counts['exact_duplicate_request_rows'] += 1
                            continue
                        seen[key] = record['candidate_id']
                        record['production_source_reference'] = reference
                        records.append(record)
                        manifest_ref = args.output / 'queue' / f'{"plinder" if source == "PLINDER" else "ahoj"}-{(len(records)-1)//args.microbatch_size:05d}.json'
                        registry.execute('INSERT INTO requests VALUES (?,?,?)', (key, record['candidate_id'], str(manifest_ref.resolve())))
                        scope_counts[record['scope']] += 1
                        if len(records) == args.per_source:
                            break
                    if len(records) == args.per_source:
                        break
                if len(records) == args.per_source:
                    break
            prefix = 'plinder' if source == 'PLINDER' else 'ahoj'
            for i in range(0, len(records), args.microbatch_size):
                name = f'{prefix}-{i // args.microbatch_size:05d}'
                manifest_path = args.output / 'queue' / (name + '.json')
                subset = records[i:i + args.microbatch_size]
                publish_json(manifest_path, dict(source=source, selection='Deterministic source-order prefix of unprocessed unique requests; no outcome/RMSD selection',
                                                candidates=subset))
                manifests.append(dict(name=name, source=source, manifest=str(manifest_path), count=len(subset)))
                registry.execute('INSERT OR IGNORE INTO registered_manifests VALUES (?)', (str(manifest_path.resolve()),))
            publish_json(args.output / f'{prefix}_source_aliases.json', dict(aliases=aliases, prior_pilot_references=reused))
            inventory[source] = dict(counts=counts, unique_requests=len(records), scope_counts=scope_counts,
                                     last_source_file=str(path.relative_to(root)), last_row_zero_based=ordinal - 1)
        manifests.sort(key=lambda item: (int(item['name'].rsplit('-', 1)[1]), item['source']))
        publish_json(args.output / 'queue_inventory.json', dict(created_at=stamp(), per_source_target=args.per_source,
            parent_run=str(args.after_run) if args.after_run else None,
            identity_registry=str(registry_path), prior_run_lineage=[str(p) for p in ancestors],
            request_count=sum(x['count'] for x in manifests), microbatch_count=len(manifests), microbatch_size=args.microbatch_size,
            sources=inventory, batches=manifests, source_universe_rows=16347611,
            boundary='Only this fixed prefix scheduled; remaining full-source rows are not yet scheduled, prior pilot is preserved',
            deduplication='Exact source-specific structure/instance/chain request tuple; aliases retain source-file row refs, no PDB-only or cross-source merge'))
    registry.commit()
    registry.close()
    print(json.dumps(dict(request_count=sum(x['count'] for x in manifests), microbatches=len(manifests), sources=inventory)), flush=True)


if __name__ == '__main__':
    main()
