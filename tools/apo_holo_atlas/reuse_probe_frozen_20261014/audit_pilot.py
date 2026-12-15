"""Independently replay source atom coordinates for completed Atlas pilot exports."""
import argparse
import collections
import csv
import functools
import gzip
import json
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from acquire_sources import publish_json, stamp


def rows(block):
    table = block.find_mmcif_category('_atom_site.')
    names = [t.split('.', 1)[1] for t in table.tags]
    return [dict(zip(names, [gemmi.cif.as_string(x) for x in r])) for r in table]


def coordinate(row):
    return np.array([float(row['Cartn_' + axis]) for axis in 'xyz'])


def key(row, asym=None):
    return (asym or row['label_asym_id'], row['label_seq_id'], row['auth_seq_id'],
            row.get('pdbx_PDB_ins_code', '?'), row['label_comp_id'], row['label_atom_id'],
            row['label_alt_id'], row['type_symbol'])


@functools.lru_cache(maxsize=2)
def raw(path, model):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        source_rows = rows(gemmi.cif.read_string(f.read()).sole_block())
    selected = [r for r in source_rows if r.get('pdbx_PDB_model_num', '1') == model]
    lookup = {key(r): r for r in selected}
    if len(lookup) != len(selected):
        raise ValueError('RAW_ATOM_IDENTITY_NOT_UNIQUE')
    return lookup, collections.Counter(r['label_asym_id'] for r in selected)


def check_view(root, folder, metadata, filename, role, complete_chains):
    path = folder / filename
    if not path.is_file():
        raise ValueError('MISSING_EXPORT:' + filename)
    assembly = metadata[role + '_assembly']
    lookup, counts = raw(str(root / metadata[role + '_asset']), assembly['model'])
    exported = rows(gemmi.cif.read(str(path)).sole_block())
    checked, max_delta = collections.Counter(), 0.0
    for r in exported:
        instance = r['label_asym_id']
        operator = assembly['operators'][instance]
        original = lookup[key(r, operator['source_asym_id'])]
        rot, trans = np.array(operator['rotation']), np.array(operator['translation'])
        expected = rot @ coordinate(original) + trans
        delta = float(np.max(np.abs(coordinate(r) - expected)))
        if not np.isfinite(delta) or delta > 0.000002:
            raise ValueError('SOURCE_COORDINATE_MISMATCH:' + filename)
        max_delta = max(max_delta, delta)
        checked[instance] += 1
    if complete_chains:
        for instance, count in checked.items():
            if count != counts[assembly['operators'][instance]['source_asym_id']]:
                raise ValueError('SELECTED_PROTEIN_CHAIN_CROPPED:' + filename)
    return dict(atoms=sum(checked.values()), max_source_coordinate_delta=max_delta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = json.loads((args.pilot / 'summary.json').read_text())
    results = []
    for row in summary['records']:
        folder = args.root / row['directory']
        metadata = json.loads((folder / 'metadata.json').read_text())
        item = dict(candidate_id=row['candidate_id'], source=row['source'],
                    extractor_status=row['status'], coordinate_status='NOT_EXPORTED', sdf_status='NOT_EXPORTED', final_status=row['status'])
        if 'apo_assembly' in metadata and 'holo_assembly' in metadata:
            try:
                item['holo'] = check_view(args.root, folder, metadata, 'holo_protein.cif', 'holo', True)
                item['apo'] = check_view(args.root, folder, metadata, 'apo_protein.cif', 'apo', True)
                item['ligand'] = check_view(args.root, folder, metadata, 'ligand_observed.cif', 'holo', False)
                if (folder / 'environment.cif').is_file():
                    item['environment'] = check_view(args.root, folder, metadata, 'environment.cif', 'holo', False)
                if metadata['source'] == 'AHoJ-DB' and metadata['biological_assembly_status'] != 'unconfirmed':
                    raise ValueError('ASU_MISLABELED_AS_BIOLOGICAL_ASSEMBLY')
                item['coordinate_status'] = 'PASS'
            except (ValueError, KeyError, IndexError, OSError) as exc:
                item['coordinate_status'] = 'FAIL'
                item['error'] = str(exc)
                item['final_status'] = 'REVIEW'
            if item['coordinate_status'] == 'PASS' and metadata['chemistry']:
                try:
                    mol = Chem.SDMolSupplier(str(folder / 'ligand_bound.sdf'), removeHs=False)[0]
                    if mol is None:
                        raise ValueError('SDF_UNREADABLE')
                    ligand = {r['label_atom_id']: r for r in rows(gemmi.cif.read(str(folder / 'ligand_observed.cif')).sole_block())
                              if r['type_symbol'].upper() not in ('H', 'D')}
                    mapping = list(csv.DictReader((folder / 'ligand_atom_mapping.tsv').open(), delimiter='\t'))
                    if len(mapping) != mol.GetNumAtoms() or len(ligand) != mol.GetNumAtoms():
                        raise ValueError('SDF_ATOM_COVERAGE_CHANGED')
                    for a in mapping:
                        i = int(a['sdf_index_zero_based'])
                        observed = ligand[a['atom_name']]
                        if mol.GetAtomWithIdx(i).GetSymbol().upper() != observed['type_symbol'].upper():
                            raise ValueError('SDF_ELEMENT_CHANGED')
                        if np.max(np.abs(mol.GetConformer().GetPositions()[i] - coordinate(observed))) > 0.00011:
                            raise ValueError('SDF_AND_HOLO_FRAME_MISMATCH')
                    item['sdf'] = dict(atoms=mol.GetNumAtoms(), matched_to_observed_and_source=True)
                    item['sdf_status'] = 'PASS'
                except (ValueError, KeyError, IndexError, OSError) as exc:
                    item['sdf_status'] = 'FAIL'
                    item['sdf_error'] = str(exc)
                    item['final_status'] = 'REVIEW'
        results.append(item)
    ids = [r['candidate_id'] for r in results]
    if len(ids) != len(set(ids)):
        raise ValueError('DUPLICATE_PILOT_CANDIDATE_ID')
    report = dict(completed_at=stamp(), selected=len(results),
                  coordinate_counts=dict(collections.Counter(r['coordinate_status'] for r in results)),
                  final_counts=dict(collections.Counter(r['final_status'] for r in results)),
                  counts_by_source={source: dict(collections.Counter(r['final_status'] for r in results if r['source']==source))
                                    for source in sorted(set(r['source'] for r in results))},
                  scope='Independent observed-coordinate and SDF checks; collection interpretation is a separate policy',
                  source_summary=str(args.pilot / 'summary.json'), records=results)
    publish_json(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k!='records'}), flush=True)


if __name__ == '__main__':
    main()
