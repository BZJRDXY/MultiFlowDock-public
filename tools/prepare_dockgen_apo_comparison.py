#!/usr/bin/env python3
"""Resolve DockGen target instances and collect PLINDER candidates, without admission.

Original coordinate/atom identity, not a PDB-entry match, anchors the target.
This preparation does not generate chemistry, crop receptors, or publish PTs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
import pyarrow.dataset as ds
from scipy.spatial import cKDTree


def download(url: str, path: Path) -> None:
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.partial')
    request = urllib.request.Request(url, headers={'User-Agent': 'MultiFlowDock-DockGen-study/1'})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    os.replace(partial, path)


def read_ligand(path: Path) -> list[dict]:
    atoms = []
    for line in path.read_text().splitlines():
        if line[:6].strip() not in {'ATOM', 'HETATM'}:
            continue
        element = line[76:78].strip().upper()
        if element in {'H', 'D'}:
            continue
        if not element:
            raise ValueError('MISSING_ELEMENT:' + str(path))
        atoms.append(dict(name=line[12:16].strip(), comp=line[17:20].strip(),
                          chain=line[21:22], seq=line[22:26].strip(),
                          element=element, xyz=[float(line[a:b]) for a, b in
                                               ((30, 38), (38, 46), (46, 54))]))
    if not atoms:
        raise ValueError('EMPTY_LIGAND:' + str(path))
    return atoms


def match_ligand_rows(rows: list[dict], atoms: list[dict], case: str) -> tuple[list[dict], list[float]]:
    index = defaultdict(list)
    by_component_element = defaultdict(list)
    for row in rows:
        if row['pdbx_PDB_model_num'] == '1':
            index[(row['label_atom_id'], row['label_comp_id'], row['type_symbol'].upper())].append(row)
            by_component_element[(row['label_comp_id'], row['type_symbol'].upper())].append(row)
    matched, errors, used = [], [], set()
    for atom in atoms:
        candidates = index[(atom['name'], atom['comp'], atom['element'])]
        matches = [(float(np.linalg.norm(np.array(r['xyz']) - atom['xyz'])), r)
                   for r in candidates]
        matches = sorted(((d, r) for d, r in matches if d <= .01), key=lambda pair: pair[0])
        if not matches:
            # DockGen may rename atoms in its PDB. The deposited identity is
            # still recoverable when CCD, element and native xyz identify one atom.
            matches = [(float(np.linalg.norm(np.array(r['xyz']) - atom['xyz'])), r)
                       for r in by_component_element[(atom['comp'], atom['element'])]]
            matches = sorted(((d, r) for d, r in matches if d <= .01), key=lambda pair: pair[0])
        if len(matches) != 1:
            raise ValueError(f'RAW_INSTANCE_NOT_UNIQUE:{case}:{atom["name"]}:{len(matches)}')
        error, row = matches[0]
        identity = (row['label_asym_id'], row['auth_seq_id'], row['pdbx_PDB_ins_code'], row['label_atom_id'])
        if identity in used:
            raise ValueError('NONINJECTIVE_ATOM_MAPPING:' + str(identity))
        used.add(identity)
        matched.append(row)
        errors.append(error)
    return matched, errors


def assembly_rows(raw: Path, assembly_id: str, source_rows: list[dict]) -> tuple[list[dict], dict]:
    from multiflowdock.apo_assembly_export import build_assembly
    expanded, copies = build_assembly(raw, assembly_id)
    entity_by_label = {r['label_asym_id']: r['label_entity_id'] for r in source_rows}
    rows = []
    for chain in expanded[0]:
        for residue in chain:
            source = copies[residue.subchain]
            for atom in residue:
                rows.append(dict(label_atom_id=atom.name, label_comp_id=residue.name,
                                 type_symbol=atom.element.name.upper(), xyz=list(atom.pos),
                                 label_asym_id=residue.subchain, auth_asym_id=chain.name,
                                 source_auth_asym_id=source['source_author_chain'],
                                 source_label_asym_id=source['source_label_chain'],
                                 auth_seq_id=str(residue.seqid.num),
                                 pdbx_PDB_ins_code=str(residue.seqid.icode).strip(),
                                 pdbx_PDB_model_num='1',
                                 label_entity_id=entity_by_label.get(source['source_label_chain'], '')))
    return rows, copies


def resolve_case(case: str, dockgen: Path, study: Path, project: Path, split: str = 'val') -> dict:
    pdb = case.split('_')[0].lower()
    ligand = dockgen / 'processed_files' / case / (case + '_ligand.pdb')
    protein = ligand.with_name(case + '_protein_processed.pdb')
    raw = study / 'input' / 'raw_mmcif' / (pdb + '.cif')
    download('https://files.rcsb.org/download/' + pdb.upper() + '.cif', raw)
    block = gemmi.cif.read(str(raw)).sole_block()
    if gemmi.cif.as_string(block.find_value('_entry.id')).lower() != pdb:
        raise ValueError('ENTRY_MISMATCH:' + pdb)
    names = ['label_atom_id', 'label_comp_id', 'type_symbol', 'Cartn_x', 'Cartn_y',
             'Cartn_z', 'label_asym_id', 'auth_asym_id', 'auth_seq_id',
             'pdbx_PDB_ins_code', 'pdbx_PDB_model_num', 'label_entity_id']
    rows = [dict(zip(names, (gemmi.cif.as_string(x) for x in r)))
            for r in block.find(['_atom_site.' + x for x in names])]
    for row in rows:
        if row['pdbx_PDB_model_num'] != '1':
            continue
        row['xyz'] = [float(row[k]) for k in ('Cartn_x', 'Cartn_y', 'Cartn_z')]
    atoms = read_ligand(ligand)
    assembly_id = None
    try:
        matched, errors = match_ligand_rows(rows, atoms, case)
    except ValueError as direct_error:
        sys.path.insert(0, str(project))
        structure = gemmi.read_structure(str(raw))
        choices = []
        for assembly in structure.assemblies:
            derived, _ = assembly_rows(raw, assembly.name, rows)
            try:
                candidate, candidate_errors = match_ligand_rows(derived, atoms, case)
            except ValueError:
                continue
            choices.append((assembly.name, derived, candidate, candidate_errors))
        if not choices:
            raise ValueError(f'{direct_error};NO_DEPOSITED_ASSEMBLY_MATCH') from direct_error
        assembly_id, rows, matched, errors = choices[0]
    components = sorted({(r['label_asym_id'], r['auth_asym_id'], r['auth_seq_id'],
                          r['pdbx_PDB_ins_code'], r['label_comp_id']) for r in matched})
    atom_name_remapping = [dict(official=a['name'], deposited=r['label_atom_id'])
                           for a, r in zip(atoms, matched) if a['name'] != r['label_atom_id']]
    protein_entities = {gemmi.cif.as_string(r[0]) for r in
                        block.find(['_entity_poly.entity_id', '_entity_poly.type'])
                        if 'polypeptide' in gemmi.cif.as_string(r[1])}
    tree = cKDTree([a['xyz'] for a in atoms])
    contact = defaultdict(set)
    for row in rows:
        if row['pdbx_PDB_model_num'] != '1' or row['label_entity_id'] not in protein_entities:
            continue
        if row['type_symbol'].upper() in {'H', 'D'}:
            continue
        distance = float(tree.query(row['xyz'])[0])
        for radius in (4.5, 6.0):
            if distance <= radius:
                contact[str(radius)].add((row['label_asym_id'], row['auth_asym_id']))
    # Official AHoJ accepts one explicit residue position. Multi-residue targets
    # need a union-pocket adapter; never substitute separate queries silently.
    query = None
    query_issue = 'MULTI_RESIDUE_LIGAND_NEEDS_UNION_POCKET_ADAPTER'
    if len(components) == 1:
        label, auth, seq, insertion, comp = components[0]
        if insertion in {'', '.', '?'} and seq.lstrip('-').isdigit() and auth.isalnum():
            query_chain = matched[0].get('source_auth_asym_id', auth)
            if assembly_id is None:
                query = f'{pdb} {query_chain} {comp} {seq}'
                query_issue = None
            else:
                query_issue = 'ASSEMBLY_SITE_NOT_EXPRESSIBLE_IN_NATIVE_AHOJ_PDB_QUERY'
        else:
            query_issue = 'NATIVE_AHOJ_QUERY_CANNOT_EXPRESS_INSERTION_OR_CHAIN'
    return dict(case_id=case, pdb_id=pdb, split=split, raw_mmcif=str(raw),
                official_ligand=str(ligand), official_processed_receptor=str(protein),
                heavy_atom_n=len(atoms), max_atom_coordinate_error_a=max(errors),
                atom_name_remapping=atom_name_remapping,
                target_components=[dict(label_asym_id=c[0], auth_asym_id=c[1],
                                        auth_seq_id=c[2], insertion_code=c[3], ccd=c[4],
                                        source_label_asym_id=next(r.get('source_label_asym_id', r['label_asym_id'])
                                                                  for r in matched if r['label_asym_id'] == c[0]))
                                   for c in components],
                contact_chains={k: sorted(v) for k, v in contact.items()},
                ahoj_query=query, ahoj_query_issue=query_issue,
                status='INSTANCE_RESOLVED', chemistry_status='NOT_YET_RECONSTRUCTED',
                receptor_scope='official cropped receptor retained; raw deposited model available',
                deposited_assembly_id=assembly_id,
                provenance_note='Assembly coordinates derived only from deposited operators' if assembly_id else 'Direct deposited coordinates')


def discover(rows: list[dict], plinder: Path, project: Path, study: Path) -> dict:
    sys.path.insert(0, str(project))
    from multiflowdock.plinder_apo_discovery import (
        ANNOTATION_REQUIRED_COLUMNS, ANNOTATION_OPTIONAL_COLUMNS,
        APO_LINK_REQUIRED_COLUMNS, select_link_optional_columns, read_filtered_parquet)
    annotation = plinder / 'index/annotation_table.parquet'
    apo = plinder / 'links/apo_links.parquet'
    fields = ds.dataset(str(annotation)).schema.names
    cols = list(ANNOTATION_REQUIRED_COLUMNS) + [k for k in ANNOTATION_OPTIONAL_COLUMNS if k in fields]
    pdbs = sorted({r['pdb_id'] for r in rows})
    annotations = read_filtered_parquet(annotation, columns=cols, filter_column='entry_pdb_id',
                                         filter_values=pdbs + [p.upper() for p in pdbs])
    systems = sorted({r['system_id'] for r in annotations})
    linkcols = list(APO_LINK_REQUIRED_COLUMNS) + select_link_optional_columns(ds.dataset(str(apo)).schema.names)
    links = read_filtered_parquet(apo, columns=linkcols, filter_column='reference_system_id', filter_values=systems)
    out = study / 'A_optimized' / 'smoke_discovery'
    out.mkdir(parents=True, exist_ok=True)
    for name, values in [('annotation_rows.jsonl', annotations), ('apo_links.jsonl', links)]:
        with (out / name).open('w') as f:
            for value in values:
                f.write(json.dumps(value, default=str) + '\n')
    per_case = []
    exact_candidates = []
    for row in rows:
        entry = [a for a in annotations if a['entry_pdb_id'].lower() == row['pdb_id']]
        ids = {a['system_id'] for a in entry}
        candidates = [a for a in links if a['reference_system_id'] in ids]
        if row['status'] == 'INSTANCE_RESOLVED':
            instance_components = {(f"1.{c['source_label_asym_id']}", c['ccd'])
                                   for c in row['target_components']}
            by_system = defaultdict(set)
            for a in entry:
                ligand_id = str(a.get('ligand_id') or '')
                by_system[a['system_id']].add((ligand_id.rsplit('__', 1)[-1], a.get('ligand_ccd_code')))
            exact_ids = {system for system, components in by_system.items()
                         if instance_components <= components}
        else:
            exact_ids = set()
        exact_links = [a for a in candidates if a['reference_system_id'] in exact_ids]
        dedup = defaultdict(list)
        for link in exact_links:
            dedup[str(link['id'])].append(link['reference_system_id'])
        for apo_id, reference_ids in sorted(dedup.items()):
            exact_candidates.append(dict(case_id=row['case_id'], target_pdb_id=row['pdb_id'],
                                         apo_id=apo_id, reference_system_ids=sorted(set(reference_ids)),
                                         status='CANDIDATE_REQUIRES_STRUCTURE_VALIDATION'))
        per_case.append(dict(case_id=row['case_id'], entry_system_n=len(ids), entry_apo_link_n=len(candidates),
                             exact_ligand_system_n=len(exact_ids), exact_system_apo_link_n=len(exact_links),
                             unique_apo_chain_candidate_n=len(dedup),
                             status='EXACT_INSTANCE_SYSTEM_CANDIDATES_NOT_ADMITTED',
                             note='Matching PLINDER system still requires apo site/assembly validation.'))
    (out / 'summary.json').write_text(json.dumps(per_case, indent=2))
    with (out / 'exact_instance_apo_candidates.jsonl').open('w') as target:
        for candidate in exact_candidates:
            target.write(json.dumps(candidate) + '\n')
    return dict(case_n=len(rows), annotation_row_n=len(annotations), apo_link_n=len(links),
                cases=per_case, status='CANDIDATE_DISCOVERY_ONLY')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dockgen', type=Path, required=True)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--plinder', type=Path, required=True)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--cases', nargs='+')
    a = p.parse_args()
    import pyarrow
    pyarrow.set_cpu_count(4)
    pyarrow.set_io_thread_count(4)
    val = a.dockgen.joinpath('split_val.txt').read_text().split()
    test = a.dockgen.joinpath('split_test.txt').read_text().split()
    if len(set(val)) != len(val) or len(set(test)) != len(test) or set(val) & set(test):
        raise ValueError('INVALID_SPLITS')
    selected_split = val if a.split == 'val' else test
    selected_cases = a.cases if a.cases is not None else selected_split[:a.limit or None]
    if a.limit < 0 or not selected_cases or any(c not in selected_split for c in selected_cases) or len(set(selected_cases)) != len(selected_cases):
        raise ValueError('CASES_MUST_BE_DISTINCT_MEMBERS_OF_SELECTED_SPLIT')
    a.study.mkdir(parents=True, exist_ok=True)
    result = a.study / 'input' / 'smoke_targets.json'
    if result.exists():
        raise FileExistsError(f'RESULT_ALREADY_EXISTS:{result}')
    rows = []
    for case in selected_cases:
        try:
            row = resolve_case(case, a.dockgen, a.study, a.project, a.split)
        except Exception as exc:
            row = dict(case_id=case, pdb_id=case.split('_')[0], status='PREPARATION_FAILED', error=str(exc))
        rows.append(row)
        print(json.dumps(row), flush=True)
    result.write_text(json.dumps(rows, indent=2))
    summary = discover(rows, a.plinder, a.project, a.study)
    summary.update(validation_n=len(val), test_n=len(test), selected_split=a.split,
                   prepared_n=sum(r['status']=='INSTANCE_RESOLVED' for r in rows))
    (a.study / 'input' / 'preparation_summary.json').write_text(json.dumps(summary, indent=2))
    print('[SUMMARY]', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
