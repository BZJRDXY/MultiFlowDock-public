"""Index both published source populations without asserting relation equivalence.

The original rows remain authoritative. Every index row carries its source part
and zero-based row number; assembly-instance and author-chain namespaces stay
distinct. This is a candidate union, not deduplicated experimental triplets.
"""
import argparse
import collections
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from acquire_sources import publish_json, source_lock, stamp
from build_plinder_candidates import classify_scope


FIELDS = ['source', 'source_release', 'source_candidate_id', 'source_file',
          'source_row_zero_based', 'holo_entry', 'apo_entry', 'ligand_reference',
          'holo_chain_reference', 'apo_chain_reference', 'chain_namespace',
          'scope', 'receptor_scope', 'relation_evidence_status']


def normalize(source, row):
    if source == 'PLINDER':
        record = json.loads(row['record_json'])
        annotation, link = record['annotation'], record['link']
        scope, receptor_scope = classify_scope(annotation)
        return dict(source=source, source_release='2026-09',
                    source_candidate_id=row['candidate_id'], holo_entry=row['holo_entry'],
                    apo_entry=row['apo_entry'], ligand_reference=row['ligand_id'],
                    holo_chain_reference=json.dumps(annotation['ligand_protein_chains_asym_id']),
                    apo_chain_reference=link['source_chain_instance'],
                    chain_namespace='PLINDER_ASSEMBLY_INSTANCE_ASYM', scope=scope,
                    receptor_scope=receptor_scope, relation_evidence_status='CANDIDATE_UNRESOLVED')
    raw = json.loads(row['raw_source_json'])
    identity = row['query_key'].split('-', 3)
    return dict(source=source, source_release='v2c',
                source_candidate_id='AHoJ::' + row['archive_member'] + '::' + row['row_number'],
                holo_entry=identity[0] if len(identity) == 4 else None,
                apo_entry=raw.get('structure') or None, ligand_reference=row['query_key'],
                holo_chain_reference=raw.get('aln_q_chains') or None,
                apo_chain_reference=raw.get('chains3') or None,
                chain_namespace='AHOJ_ASU_AUTHOR_CHAIN_GROUP', scope='CLASSIFICATION_PENDING',
                receptor_scope='RECEPTOR_IDENTITY_PENDING',
                relation_evidence_status='CANDIDATE_UNRESOLVED' if len(identity) == 4 and raw.get('structure')
                else 'SOURCE_IDENTITY_PENDING')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plinder-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--limit-per-source', type=int, default=0,
                        help='Separate bounded smoke only; zero scans all source rows')
    args = parser.parse_args()
    if args.limit_per_source < 0:
        raise ValueError('limit-per-source must be nonnegative')
    root = args.root.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    inventory = json.loads((root / 'tables/ahoj_source_inventory.json').read_text())
    if inventory['status'] != 'UPSTREAM_IMPORT_COMPLETE':
        raise ValueError('AHoJ full upstream import must complete first')
    inputs = {'PLINDER': sorted(args.plinder_dir.glob('part-*.parquet')),
              'AHoJ-DB': sorted((root / 'tables/ahoj_v2c_upstream').glob('apo-*.parquet'))}
    if any(not paths for paths in inputs.values()):
        raise ValueError('Both source populations are required')
    schema = pa.schema([(name, pa.int64() if name == 'source_row_zero_based' else pa.string())
                        for name in FIELDS])
    counts, scope_counts, buffer = collections.Counter(), collections.Counter(), []
    expected = {source: sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
                for source, paths in inputs.items()}
    parts = 0

    def flush():
        nonlocal parts
        if buffer:
            final = output / f'part-{parts:05d}.parquet'
            temporary = final.with_suffix('.parquet.partial')
            pq.write_table(pa.Table.from_pylist(buffer, schema=schema), temporary, compression='zstd')
            temporary.replace(final)
            parts += 1
            buffer.clear()

    with source_lock(root / 'work/source_candidate_index.lock'):
        output.mkdir(parents=True)
        for source, paths in inputs.items():
            for path in paths:
                ordinal = 0
                for batch in pq.ParquetFile(path).iter_batches(batch_size=10000):
                    for row in batch.to_pylist():
                        if args.limit_per_source and counts[source] >= args.limit_per_source:
                            break
                        item = normalize(source, row)
                        item.update(source_file=str(path.relative_to(root)), source_row_zero_based=ordinal)
                        buffer.append(item)
                        counts[source] += 1
                        scope_counts[source + '::' + item['scope'] + '::' + item['receptor_scope']] += 1
                        ordinal += 1
                        if len(buffer) >= 50000:
                            flush()
                    if args.limit_per_source and counts[source] >= args.limit_per_source:
                        break
                if args.limit_per_source and counts[source] >= args.limit_per_source:
                    break
                if counts[source] % 1000000 == 0:
                    print(json.dumps(dict(source=source, indexed_rows=counts[source])), flush=True)
        flush()
        if not args.limit_per_source and dict(counts) != expected:
            raise ValueError('Source row accounting mismatch')
        published = sum(pq.ParquetFile(p).metadata.num_rows for p in output.glob('part-*.parquet'))
        if published != sum(counts.values()):
            raise ValueError('Published row accounting mismatch')
        receipt = dict(completed_at=stamp(), status='PREFIX_SMOKE_COMPLETE' if args.limit_per_source else 'SOURCE_CANDIDATE_UNION_COMPLETE',
                       source_counts=dict(counts), expected_source_counts=expected, rows=published,
                       parts=parts, scope_counts=dict(scope_counts),
                       source_directories={s: str(paths[0].parent) for s, paths in inputs.items()},
                       identity_policy='Source row references; author/assembly namespaces distinct; no cross-source deduplication',
                       verified_triplets=0)
        publish_json(output / 'inventory.json', receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
