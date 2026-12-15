"""Coordinate-faithful Atlas pilot; incomplete or ambiguous relations stay REVIEW.

Raw mmCIFs and CCD definitions are shared assets. No PT, coordinate repair,
energy minimization, training or minimum-RMSD selection is performed.
"""
import argparse
import collections
import csv
import gzip
import json
import re
import itertools
import sys
import os
import hashlib
import time
import functools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from acquire_sources import download, publish_json, stamp, source_lock
from build_plinder_candidates import classify_scope
from collection_policy import site_occupancy
import requests
import pyarrow.parquet as pq


class SourceSnapshotPending(ValueError):
    pass


VIEW_POOL = None


def atom_rows(block):
    table = block.find_mmcif_category('_atom_site.')
    keys = [str(t).split('.', 1)[1] for t in table.tags]
    return [dict(zip(keys, [gemmi.cif.as_string(v) for v in row])) for row in table]


def xyz(rows):
    return np.array([[float(r['Cartn_' + a]) for a in 'xyz'] for r in rows], dtype=float)


def heavy(rows):
    return [r for r in rows if r['type_symbol'].upper() not in ('H', 'D')]


def residues(rows):
    out = collections.defaultdict(list)
    for r in rows:
        key = (r['label_asym_id'], r['label_seq_id'], r['auth_seq_id'], r.get('pdbx_PDB_ins_code', '?'), r['label_comp_id'])
        out[key].append(r)
    return out


def conformer(rows):
    """Choose one whole residue altloc, retaining shared blank atoms."""
    result, decisions = [], []
    for key, values in residues(rows).items():
        scores = collections.defaultdict(float)
        for r in values:
            if r['label_alt_id'] not in ('.', '?', ''):
                scores[r['label_alt_id']] += float(r.get('occupancy', '1'))
        chosen = sorted(scores, key=lambda a: (-scores[a], a))[0] if scores else None
        subset = [r for r in values if r['label_alt_id'] in ('.', '?', '') or r['label_alt_id'] == chosen]
        names = [r['label_atom_id'] for r in subset]
        if len(names) != len(set(names)):
            raise ValueError('DUPLICATE_ATOM_IN_COMPATIBLE_CONFORMER')
        result.extend(subset)
        decisions.append(dict(residue=list(key), chosen_altloc=chosen, occupancy_sums=dict(scores)))
    return result, decisions


def assembly(block, assembly_id, requested=None):
    """Enumerate transformed copies per asym chain, as PLINDER instance.asym."""
    if assembly_id == 'ASU':
        raw = atom_rows(block)
        model = raw[0].get('pdbx_PDB_model_num', '1')
        result, operators = collections.defaultdict(list), {}
        for row in raw:
            if row.get('pdbx_PDB_model_num', '1') != model:
                continue
            name = '1.' + row['label_asym_id']
            result[name].append(dict(row, label_asym_id=name, auth_asym_id=name))
            operators[name] = dict(source_asym_id=row['label_asym_id'], source_auth_asym_id=row['auth_asym_id'],
                                   operator_name='ASU_identity', rotation=np.eye(3).tolist(), translation=[0, 0, 0])
        if requested is not None:
            result = context_view(dict(result), requested)
            operators = {name: value for name, value in operators.items() if name in result}
        return dict(result), dict(assembly_id='ASU', model=model, operators=operators,
                                 atom_view='complete selected chains plus 12A residue context' if requested is not None else 'all ASU atoms')
    generators = block.get_mmcif_category('_pdbx_struct_assembly_gen.')
    operations = block.get_mmcif_category('_pdbx_struct_oper_list.')
    operation_map = {}
    for i, identifier in enumerate(operations.get('id', [])):
        operation_map[identifier] = (
            np.array([[float(operations[f'matrix[{j}][{k}]'][i]) for k in (1, 2, 3)] for j in (1, 2, 3)]),
            np.array([float(operations[f'vector[{j}]'][i]) for j in (1, 2, 3)]))
    selections = [i for i, value in enumerate(generators.get('assembly_id', [])) if value == str(assembly_id)]
    if not selections:
        raise ValueError('SOURCE_ASSEMBLY_MISSING:' + str(assembly_id))
    raw = atom_rows(block)
    first_model = raw[0].get('pdbx_PDB_model_num', '1')
    raw = [r for r in raw if r.get('pdbx_PDB_model_num', '1') == first_model]
    by_asym = collections.defaultdict(list)
    for r in raw:
        by_asym[r['label_asym_id']].append(r)
    # Parse each source chain's coordinate strings once; transforms stay float64.
    source_coordinates = {label: xyz(rows) for label, rows in by_asym.items()}
    counts, out, operators = collections.Counter(), {}, {}
    instances = []
    for gi in selections:
        labels = generators['asym_id_list'][gi].split(',')
        expression = generators['oper_expression'][gi].replace(' ', '')
        groups = re.findall(r'\(([^()]*)\)', expression) if '(' in expression else [expression]
        if '(' in expression and ''.join('(' + g + ')' for g in groups) != expression:
            raise ValueError('UNSUPPORTED_ASSEMBLY_OPERATOR_EXPRESSION')
        expanded = []
        for group in groups:
            values = []
            for token in group.split(','):
                if re.fullmatch(r'\d+-\d+', token):
                    start, stop = map(int, token.split('-'))
                    if stop < start:
                        raise ValueError('DESCENDING_OPERATOR_RANGE')
                    values.extend(str(v) for v in range(start, stop + 1))
                else:
                    values.append(token)
            expanded.append(values)
        for combination in itertools.product(*expanded):
            rot, trans = np.eye(3), np.zeros(3)
            for op_id in combination:
                next_rot, next_trans = operation_map[op_id]
                trans = rot @ next_trans + trans
                rot = rot @ next_rot
            for label in labels:
                if label not in by_asym:
                    continue
                counts[label] += 1
                instance = str(counts[label]) + '.' + label
                instances.append((instance, label, rot.copy(), trans.copy(), '*'.join(combination)))

    def emit(spec, indices=None, coordinates=None):
        instance, label, rot, trans, op_name = spec
        rows = by_asym[label]
        if coordinates is None:
            coordinates = source_coordinates[label] @ rot.T + trans
        indices = range(len(rows)) if indices is None else indices
        values = []
        for i in indices:
            r = dict(rows[i], label_asym_id=instance, auth_asym_id=instance)
            r.update({'Cartn_' + axis: format(float(value), '.6f') for axis, value in zip('xyz', coordinates[i])})
            values.append(r)
        if values:
            out[instance] = values
            operators[instance] = dict(source_asym_id=label, source_auth_asym_id=rows[0]['auth_asym_id'],
                                      operator_name=op_name, rotation=rot.tolist(), translation=trans.tolist())

    requested = set(requested) if requested is not None else {s[0] for s in instances}
    for spec in instances:
        if spec[0] in requested:
            emit(spec)
    if set(out) != requested:
        raise ValueError('REQUESTED_ASSEMBLY_CHAIN_INSTANCE_UNRESOLVED')
    tree = cKDTree(xyz(heavy([r for values in out.values() for r in values])))
    pending, pending_atoms = [], 0

    def flush_context():
        nonlocal pending_atoms
        if not pending:
            return
        combined = np.concatenate([coords for _, coords in pending])
        close = np.empty(len(combined), dtype=bool)
        for start in range(0, len(combined), 100000):
            # Prune far-away nodes, retaining the original inclusive <=12 test.
            close[start:start + 100000] = tree.query(combined[start:start + 100000],
                distance_upper_bound=np.nextafter(12.0, np.inf))[0] <= 12
        offset = 0
        for spec, coordinates in pending:
            rows = by_asym[spec[1]]
            selected = close[offset:offset + len(rows)]
            offset += len(rows)
            keys = [(r['label_seq_id'], r['auth_seq_id'], r.get('pdbx_PDB_ins_code', '?'), r['label_comp_id']) for r in rows]
            keep = {key for key, active in zip(keys, selected) if active}
            if keep:
                emit(spec, [i for i, key in enumerate(keys) if key in keep], coordinates)
        pending.clear()
        pending_atoms = 0

    for spec in instances:
        instance, label, rot, trans, _ = spec
        if instance in requested:
            continue
        rows = by_asym[label]
        if pending and pending_atoms + len(rows) > 100000:
            flush_context()
        coordinates = source_coordinates[label] @ rot.T + trans
        pending.append((spec, coordinates))
        pending_atoms += len(rows)
        if pending_atoms >= 100000:
            flush_context()
    flush_context()
    return out, dict(assembly_id=str(assembly_id), model=first_model, operators=operators,
                     atom_view='complete selected chains plus 12A residue context; complete raw source retained')


def context_view(chains, requested):
    requested = set(requested)
    if not requested.issubset(chains):
        raise ValueError('REQUESTED_ASU_CHAIN_INSTANCE_UNRESOLVED')
    tree = cKDTree(xyz(heavy([r for name in requested for r in chains[name]])))
    result = {name: chains[name] for name in requested}
    for name, rows in chains.items():
        if name in requested:
            continue
        kept = []
        for values in residues(rows).values():
            if np.min(tree.query(xyz(values))[0]) <= 12:
                kept.extend(values)
        if kept:
            result[name] = kept
    return result


def write_cif(rows, block, path):
    if not rows or not np.isfinite(xyz(rows)).all():
        raise ValueError('EMPTY_OR_NONFINITE_EXPORT')
    doc = gemmi.cif.Document()
    target = doc.add_new_block('atlas_export')
    for category in ('_entity.', '_entity_poly.', '_entity_poly_seq.', '_chem_comp.', '_chem_comp_atom.', '_chem_comp_bond.'):
        values = block.get_mmcif_category(category)
        if values:
            target.set_mmcif_category(category, values)
    asym = {}
    for r in rows:
        asym[r['label_asym_id']] = r['label_entity_id']
    target.set_mmcif_category('_struct_asym.', dict(id=list(asym), entity_id=list(asym.values())))
    keys = list(rows[0])
    loop = target.init_loop('_atom_site.', keys)
    for i, row in enumerate(rows, 1):
        r = dict(row, id=str(i))
        loop.add_row([v if v in ('.', '?') else gemmi.cif.quote(str(v)) for v in (r.get(k, '?') for k in keys)])
    if VIEW_POOL is None:
        doc.write_file(str(path))
    else:
        payload = doc.as_string().encode('utf-8')
        digest = hashlib.sha256(payload).hexdigest()
        pooled = VIEW_POOL / digest[:2] / (digest + '.cif')
        pooled.parent.mkdir(parents=True, exist_ok=True)
        with source_lock(pooled.with_suffix('.lock'), blocking=True):
            if not pooled.exists():
                temporary = pooled.with_name(pooled.name + f'.partial_{os.getpid()}_{time.time_ns()}')
                with temporary.open('xb') as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(pooled)
            elif pooled.stat().st_size != len(payload):
                raise ValueError('SHARED_VIEW_CONTENT_CONFLICT')
            os.link(pooled, path)
    reread = atom_rows(gemmi.cif.read(str(path)).sole_block())
    if len(reread) != len(rows) or np.max(np.abs(xyz(rows) - xyz(reread))) > 0.000002:
        raise ValueError('CIF_COORDINATE_ROUNDTRIP_CHANGED')
    if any(tuple(r.get(k) for k in keys if k != 'id') != tuple(s.get(k) for k in keys if k != 'id') for r, s in zip(rows, reread)):
        raise ValueError('CIF_ATOM_IDENTITY_ROUNDTRIP_CHANGED')


def source_asset(root, entry, revision):
    if revision is None:
        raise ValueError('SOURCE_REVISION_NOT_AVAILABLE')
    major, minor = revision['source_mmcif_major_revision'], revision['source_mmcif_minor_revision']
    if major is None or minor is None:
        raise ValueError('SOURCE_REVISION_UNKNOWN')
    extended = entry if entry.startswith('pdb_') else 'pdb_' + entry.zfill(8)
    tag = entry + '_v' + str(major) + '-' + str(minor)
    path = root / 'structures/raw_mmcif' / (tag + '.cif.gz')
    url = 'https://files-versioned.rcsb.org/pdb_versioned/data/entries/' + extended[-3:-1] + '/' + extended + '/' + extended + '_xyz_v' + str(major) + '-' + str(minor) + '.cif.gz'
    return path, url, major, minor


@functools.lru_cache(maxsize=2)
def parsed_source_block(path, major, minor):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        block = gemmi.cif.read_string(f.read()).sole_block()
    actual = coordinate_revision(block)
    if actual != (major, minor):
        raise SourceSnapshotPending('ACTUAL_SOURCE_REVISION_MISMATCH:' + str(actual) + '!=' + str((major, minor)))
    return block


def source_block(root, entry, revision, session):
    path, url, major, minor = source_asset(root, entry, revision)
    try:
        download(url, path, session)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (404, 410):
            raise SourceSnapshotPending('SOURCE_SNAPSHOT_PENDING:' + url) from exc
        raise
    block = parsed_source_block(str(path), major, minor)
    return block, str(path.relative_to(root))


def coordinate_revision(block):
    revisions = block.get_mmcif_category('_pdbx_audit_revision_history.')
    # Cryo-EM histories also include map/image/FSC/EM-metadata revisions.
    # Only Structure model describes the coordinate file revision.
    rows = [i for i, value in enumerate(revisions.get('data_content_type', [])) if value == 'Structure model']
    if not rows:
        raise SourceSnapshotPending('SOURCE_COORDINATE_REVISION_NOT_AVAILABLE')
    i = rows[-1]
    return int(revisions['major_revision'][i]), int(revisions['minor_revision'][i])


def full_sequence(block, rows):
    entity = {r['label_entity_id'] for r in rows}
    if len(entity) != 1:
        raise ValueError('CHAIN_ENTITY_AMBIGUOUS')
    seq = block.get_mmcif_category('_entity_poly_seq.')
    values = collections.defaultdict(list)
    for eid, num, comp in zip(seq.get('entity_id', []), seq.get('num', []), seq.get('mon_id', [])):
        if eid in entity:
            values[int(num)].append(comp)
    if not values or any(len(set(v)) != 1 for v in values.values()):
        raise ValueError('SEQRES_MISSING_OR_MICROHETEROGENEOUS')
    numbers = sorted(values)
    return numbers, [values[n][0] for n in numbers]


def map_sequence(apo_block, apo_rows, holo_block, holo_rows):
    an, aa = full_sequence(apo_block, apo_rows)
    hn, ha = full_sequence(holo_block, holo_rows)
    alignment = gemmi.align_string_sequences(aa, ha, [1] * len(ha))
    ai = hi = 0
    mapping = {}
    for number, op in re.findall(r'(\d+)([MID])', alignment.cigar_str()):
        for _ in range(int(number)):
            if op == 'M':
                mapping[str(hn[hi])] = str(an[ai])
                ai += 1
                hi += 1
            elif op == 'I':
                ai += 1
            else:
                hi += 1
    if ai != len(aa) or hi != len(ha):
        raise ValueError('ALIGNMENT_CIGAR_CONSUMPTION_MISMATCH')
    return mapping, dict(score=alignment.score, cigar=alignment.cigar_str(), exact_sequence=aa == ha,
                         apo_sequence_length=len(aa), holo_sequence_length=len(ha))


def ligand_sdf(rows, ccd, root, output, session):
    atoms = heavy(rows)
    if len(residues(atoms)) != 1:
        raise ValueError('MULTI_COMPONENT_CHEMISTRY_REQUIRES_DEPOSITED_CONNECTIONS')
    cpath = root / 'sources/CCD' / (ccd + '.cif')
    download('https://files.rcsb.org/ligands/view/' + ccd + '.cif', cpath, session)
    comp = gemmi.cif.read(str(cpath)).sole_block()
    definitions = [tuple(gemmi.cif.as_string(x) for x in r) for r in comp.find(
        ['_chem_comp_atom.atom_id', '_chem_comp_atom.type_symbol', '_chem_comp_atom.charge', '_chem_comp_atom.pdbx_stereo_config'])]
    expected = [r for r in definitions if r[1].upper() not in ('H', 'D')]
    observed = {r['label_atom_id']: r for r in atoms}
    if set(observed) != {r[0] for r in expected}:
        raise ValueError('CCD_OBSERVED_ATOM_COVERAGE_MISMATCH')
    rw, indices = Chem.RWMol(), {}
    stereo = {}
    for name, element, charge, configuration in expected:
        if observed[name]['type_symbol'].upper() != element.upper():
            raise ValueError('CCD_ELEMENT_MISMATCH')
        if charge in ('', '?', '.'):
            raise ValueError('CCD_FORMAL_CHARGE_UNKNOWN')
        atom = Chem.Atom(element.title())
        atom.SetFormalCharge(int(charge))
        atom.SetProp('_TriposAtomName', name)
        indices[name] = rw.AddAtom(atom)
        stereo[name] = configuration
    orders = dict(SING=Chem.BondType.SINGLE, DOUB=Chem.BondType.DOUBLE,
                  TRIP=Chem.BondType.TRIPLE, AROM=Chem.BondType.AROMATIC)
    for r in comp.find(['_chem_comp_bond.atom_id_1', '_chem_comp_bond.atom_id_2', '_chem_comp_bond.value_order']):
        a, b, order = [gemmi.cif.as_string(x) for x in r]
        if a in indices and b in indices:
            if order not in orders:
                raise ValueError('CCD_UNSUPPORTED_BOND_TYPE:' + order)
            rw.AddBond(indices[a], indices[b], orders[order])
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for name, index in indices.items():
        conf.SetAtomPosition(index, tuple(xyz([observed[name]])[0]))
    mol.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(mol)
    from rdkit.Chem import rdCIPLabeler
    rdCIPLabeler.AssignCIPLabels(mol)
    unknown = []
    for name, index in indices.items():
        atom = mol.GetAtomWithIdx(index)
        if stereo[name] in ('R', 'S'):
            if not atom.HasProp('_CIPCode') or atom.GetProp('_CIPCode') != stereo[name]:
                raise ValueError('CCD_COORDINATE_STEREO_CONFLICT:' + name)
        elif stereo[name] in ('.', '?', ''):
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            unknown.append(name)
    mol.SetProp('atlas_stereo_authority', 'CCD snapshot; unknowns remain unknown; no atom completion')
    writer = Chem.SDWriter(str(output))
    writer.write(mol)
    writer.close()
    readback = Chem.SDMolSupplier(str(output), removeHs=False)[0]
    if readback is None or readback.GetNumAtoms() != mol.GetNumAtoms():
        raise ValueError('SDF_ROUNDTRIP_FAILED')
    if np.max(np.abs(mol.GetConformer().GetPositions() - readback.GetConformer().GetPositions())) > 0.00011:
        raise ValueError('SDF_COORDINATE_CHANGED')
    with (output.parent / 'ligand_atom_mapping.tsv').open('w', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['sdf_index_zero_based', 'atom_name', 'source_asym_instance', 'author_residue', 'altloc', 'ccd_stereo'])
        for name, index in indices.items():
            r = observed[name]
            w.writerow([index, name, r['label_asym_id'], r['auth_seq_id'], r['label_alt_id'], stereo[name]])
    return dict(ccd_asset=str(cpath.relative_to(root)), heavy_atoms=len(atoms), unknown_stereo_atoms=unknown,
                roundtrip_max_coordinate_delta=float(np.max(np.abs(mol.GetConformer().GetPositions() - readback.GetConformer().GetPositions()))))


def prepare_ahoj(record, root, session, revisions):
    """Resolve archived author IDs against an explicitly recorded PDB snapshot.

    The archive has no pinned coordinate revisions. These are new coordinate
    checks on PLINDER's entry-source revisions, not reproduction of AHoJ v2c.
    """
    result = dict(record)
    result['holo_revision'] = record.get('holo_revision') or revisions.get(record['holo_entry'])
    result['apo_revision'] = record.get('apo_revision') or revisions.get(record['apo_entry'])
    hb, _ = source_block(root, record['holo_entry'], result['holo_revision'], session)
    ab, _ = source_block(root, record['apo_entry'], result['apo_revision'], session)
    hr, ar = atom_rows(hb), atom_rows(ab)
    hmodel, amodel = hr[0].get('pdbx_PDB_model_num', '1'), ar[0].get('pdbx_PDB_model_num', '1')
    hr = [r for r in hr if r.get('pdbx_PDB_model_num', '1') == hmodel]
    ar = [r for r in ar if r.get('pdbx_PDB_model_num', '1') == amodel]
    match = [r for r in hr if r['auth_asym_id'] == record['query_auth_chain']
             and r['label_comp_id'] == record['query_ccd']
             and r['auth_seq_id'] + (r.get('pdbx_PDB_ins_code', '') if r.get('pdbx_PDB_ins_code') not in ('?', '.', None) else '') == record['query_auth_residue']]
    target = set(r['label_asym_id'] for r in match)
    if len(target) != 1:
        raise ValueError('AHOJ_TARGET_AUTHOR_INSTANCE_UNRESOLVED')
    polymer = hb.get_mmcif_category('_entity_poly.')
    proteins = {eid for eid, kind in zip(polymer.get('entity_id', []), polymer.get('type', [])) if kind and kind.startswith('polypeptide')}
    protein_rows = collections.defaultdict(list)
    for r in hr:
        if r['label_entity_id'] in proteins:
            protein_rows[r['label_asym_id']].append(r)
    contact_chains = []
    ligand_coordinates = xyz(heavy(match))
    if not len(ligand_coordinates):
        raise ValueError('AHOJ_LIGAND_NO_HEAVY_COORDINATES')
    tree = cKDTree(ligand_coordinates)
    for label, rows in protein_rows.items():
        if np.min(tree.query(xyz(heavy(rows)))[0]) <= 4.5:
            contact_chains.append('1.' + label)
    apo_author = record['upstream'].get('chains3', '')
    query_author = record['upstream'].get('aln_q_chains', '')
    available_apo = {r['auth_asym_id'] for r in ar}
    available_holo = {r['auth_asym_id'] for r in hr}
    apo_authors = [apo_author] if apo_author in available_apo else apo_author.split('-')
    holo_authors = [query_author] if query_author in available_holo else query_author.split('-')
    if not apo_authors or not holo_authors or any(not c for c in apo_authors + holo_authors):
        raise ValueError('AHOJ_DECLARED_CHAIN_GROUP_UNRESOLVED')
    declared, apo_group, holo_group = [], [], []
    apo_polymer = ab.get_mmcif_category('_entity_poly.')
    apo_proteins = {eid for eid, kind in zip(apo_polymer.get('entity_id', []), apo_polymer.get('type', []))
                    if kind and kind.startswith('polypeptide')}
    for ac in apo_authors:
        labels = {r['label_asym_id'] for r in ar if r['auth_asym_id'] == ac and r['label_entity_id'] in apo_proteins}
        if len(labels) != 1:
            raise ValueError('AHOJ_AUTHOR_CHAIN_ID_UNRESOLVED_OR_NONPROTEIN:' + ac)
        apo_group.append('1.' + next(iter(labels)))
    for hc in holo_authors:
        hl = {r['label_asym_id'] for r in hr if r['auth_asym_id'] == hc and r['label_entity_id'] in proteins}
        if len(hl) != 1:
            raise ValueError('AHOJ_AUTHOR_CHAIN_ID_UNRESOLVED_OR_NONPROTEIN:' + hc)
        holo_group.append('1.' + next(iter(hl)))
    correspondence_pending = len(apo_group) != len(holo_group)
    if not correspondence_pending:
        declared = list(zip(holo_group, apo_group))
    elif record.get('recover_source_query_chain_only'):
        query_instances = [instance for author, instance in zip(holo_authors, holo_group)
                           if author == record['query_auth_chain']]
        if len(apo_group) != 1 or len(query_instances) != 1:
            raise ValueError('SOURCE_QUERY_CHAIN_LOCAL_RECOVERY_NOT_UNIQUE')
        declared = [(query_instances[0], apo_group[0])]
        correspondence_pending = False
        result['query_chain_recovery_scope'] = dict(original_holo_group=list(holo_group), original_apo_group=list(apo_group),
            recovered_source_declared_query_pair=declared[0],
            unmapped_holo_group=[chain for chain in holo_group if chain != query_instances[0]],
            scope='Source query author chain to the sole explicitly linked apo chain only; other holo chains remain unmapped')
        if record.get('recover_unique_context_chains'):
            # Exact full deposited SEQRES and a unique remaining native chain,
            # anchored by the already source-declared query pair. Never guess
            # among interchangeable copies or use coordinate RMSD to choose.
            used = set(apo_group)
            ap_by_chain = collections.defaultdict(list)
            for atom in ar:
                if atom['label_entity_id'] in apo_proteins:
                    ap_by_chain['1.' + atom['label_asym_id']].append(atom)
            options = {}
            for hc in result['query_chain_recovery_scope']['unmapped_holo_group']:
                hseq = full_sequence(hb, protein_rows[hc.split('.', 1)[1]])[1]
                possible = []
                for ac, atoms in ap_by_chain.items():
                    role = record.get('apo_chain_role_annotations', {}).get(ac.split('.', 1)[1], {})
                    if ac in used or role.get('chain_is_ligand_like') is not False or role.get('chain_receptor_type') != 'protein':
                        continue
                    if hseq == full_sequence(ab, atoms)[1]:
                        possible.append(ac)
                options[hc] = sorted(possible)
            singleton_targets = collections.Counter(v[0] for v in options.values() if len(v) == 1)
            extra = [(hc, v[0]) for hc, v in sorted(options.items()) if len(v) == 1 and singleton_targets[v[0]] == 1]
            declared.extend(extra)
            apo_group.extend(ac for _, ac in extra)
            result['native_context_chain_recovery'] = dict(options=options, recovered_pairs=extra,
                basis='Exact full deposited SEQRES, source protein role, unique unassigned native ASU chain after fixing source query pair; no RMSD selection',
                scope='Derived chain correspondence only; original source declaration retained; no confirmed biological assembly claim')
    contact_chains = sorted(set(contact_chains) | set(holo_group))
    ligand_label = next(iter(target))
    connections = hb.get_mmcif_category('_struct_conn.')
    source_polymer_labels = set(protein_rows)
    covalent = False
    for i, kind in enumerate(connections.get('conn_type_id', [])):
        if kind and kind.startswith('covale'):
            a = connections.get('ptnr1_label_asym_id', [None] * len(connections['conn_type_id']))[i]
            b = connections.get('ptnr2_label_asym_id', [None] * len(connections['conn_type_id']))[i]
            covalent |= (a == ligand_label and b in source_polymer_labels) or (b == ligand_label and a in source_polymer_labels)
    result['annotation'] = dict(system_biounit_id='ASU', system_protein_chains_asym_id=contact_chains,
        ligand_protein_chains_asym_id=contact_chains, ligand_instance_chains=['1.' + ligand_label],
        ligand_ccd_code=record['query_ccd'], ligand_is_covalent=covalent, ligand_is_invalid=None)
    result['link'] = dict(source_biounit_id='ASU', source_chain_instance=apo_group[0],
                          source_chain_instances=apo_group, declared_holo_apo_chain_pairs=declared,
                          source_declared_holo_chain_instances=holo_group,
                          chain_correspondence_pending=correspondence_pending)
    result['coordinate_revision_basis'] = ('explicit newer-minor validation snapshot; published revision declarations preserved'
        if record.get('validation_snapshot_changes') else 'PLINDER 2026-09 entry-source snapshot; AHoJ v2c did not pin source revisions')
    result['author_instance_verified_against_selected_revision'] = True
    return result


def extract(record, root, folder, session):
    annotation, link = record['annotation'], record['link']
    holo, hasset = source_block(root, record['holo_entry'], record['holo_revision'], session)
    apo, aasset = source_block(root, record['apo_entry'], record['apo_revision'], session)
    requested_protein = annotation['ligand_protein_chains_asym_id'] or annotation['system_protein_chains_asym_id']
    ligand = annotation['ligand_instance_chains']
    achain = link['source_chain_instance']
    apo_instances = link.get('source_chain_instances', [achain])
    hchains, hassembly = assembly(holo, annotation['system_biounit_id'], requested_protein + ligand)
    achains, aassembly = assembly(apo, link['source_biounit_id'], apo_instances)
    if not requested_protein or not ligand or any(c not in hchains for c in requested_protein + ligand):
        raise ValueError('ANNOTATED_HOLO_CHAIN_INSTANCE_NOT_IN_SOURCE_ASSEMBLY')
    hpoly = holo.get_mmcif_category('_entity_poly.')
    hprotein_entities = {eid for eid, kind in zip(hpoly.get('entity_id', []), hpoly.get('type', []))
                         if kind and kind.startswith('polypeptide')}
    protein = [c for c in requested_protein if hchains[c][0]['label_entity_id'] in hprotein_entities]
    if not protein:
        raise ValueError('TARGET_PROTEIN_CONTACT_UNRESOLVED')
    if any(a not in achains for a in apo_instances):
        raise ValueError('ANNOTATED_APO_CHAIN_INSTANCE_NOT_IN_SOURCE_ASSEMBLY')
    hrows = [r for c in protein for r in hchains[c]]
    arows = [r for a in apo_instances for r in achains[a]]
    lrows, altlocs = conformer([r for c in ligand for r in hchains[c]])
    # Preserve full selected chains and all protein altlocs; computational views
    # use one compatible residue conformer and report their choices separately.
    write_cif(hrows, holo, folder / 'holo_protein.cif')
    write_cif(arows, apo, folder / 'apo_protein.cif')
    write_cif(lrows, holo, folder / 'ligand_observed.cif')
    environment = [r for c, rows in hchains.items() if c not in protein + ligand for r in rows]
    if environment:
        write_cif(environment, holo, folder / 'environment.cif')
    reasons, chemistry = [], None
    if record.get('query_chain_recovery_scope'):
        reasons.append('SOURCE_MULTICHAIN_GROUP_RECOVERED_QUERY_CHAIN_ONLY')
    if record.get('native_context_chain_recovery', {}).get('recovered_pairs'):
        reasons.append('UNIQUE_NATIVE_CONTEXT_CHAIN_EXACT_SEQRES_RECOVERED')
    methods = {}
    for role, block in (('apo', apo), ('holo', holo)):
        values = block.get_mmcif_category('_exptl.').get('method', [])
        methods[role] = values
        if not values or any(any(token in (v or '').upper() for token in ('THEORETICAL', 'PREDICTED', 'MODEL')) for v in values):
            reasons.append(role.upper() + '_EXPERIMENTAL_METHOD_UNCONFIRMED')
    try:
        chemistry = ligand_sdf(lrows, annotation['ligand_ccd_code'], root, folder / 'ligand_bound.sdf', session)
    except (ValueError, RuntimeError, requests.RequestException) as exc:
        reasons.append('CHEMISTRY:' + str(exc))
    ap, ap_alt = conformer(arows)
    mapped = []
    declared = link.get('declared_holo_apo_chain_pairs')
    correspondence_pending = link.get('chain_correspondence_pending', False)
    candidates = [] if correspondence_pending else declared or [(hc, achain) for hc in protein]
    if correspondence_pending:
        reasons.append('CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED')
    hp_alt = []
    for hc, ac in candidates:
        hp, h_alt = conformer(hchains[hc])
        aview, _ = conformer(achains[ac])
        mapping, meta = map_sequence(apo, aview, holo, hp)
        mapped.append((hc, ac, mapping, meta, hp, aview))
        hp_alt.extend(h_alt)
    if not declared:
        mapped.sort(key=lambda item: -item[3]['score'])
        if len(mapped) > 1 and mapped[0][3]['score'] == mapped[1][3]['score']:
            reasons.append('HOMOLOGOUS_HOLO_CHAIN_MAPPING_AMBIGUOUS')
        mapped = mapped[:1]
    if {h for h, _, _, _, _, _ in mapped} != set(protein):
        reasons.append('APO_LINK_INCOMPLETE_FOR_MULTICHAIN_RECEPTOR')
    mapping_meta = [dict(holo_chain=hc, apo_chain=ac, **meta) for hc, ac, _, meta, _, _ in mapped]
    variant = any(not meta['exact_sequence'] for meta in mapping_meta)
    ha, apo_by_residue, mapping_by_residue = {}, {}, {}
    if correspondence_pending:
        hp, h_alt = conformer(hrows)
        ha.update(residues(hp))
        hp_alt.extend(h_alt)
    for hc, ac, mapping, _, hp, aview in mapped:
        ha.update(residues(hp))
        for key, rows in residues(aview).items():
            apo_by_residue[(ac, key[1])] = (key, rows)
        for hseq, aseq in mapping.items():
            mapping_by_residue[(hc, hseq)] = (ac, aseq)
    ligand_xyz = xyz(heavy(lrows))
    if not len(ligand_xyz):
        raise ValueError('NO_OBSERVED_LIGAND_HEAVY_ATOMS')
    lig_tree = cKDTree(ligand_xyz)
    contact_proteins = [c for c in protein if np.min(lig_tree.query(xyz(heavy(hchains[c])))[0]) <= 4.5]
    if not contact_proteins:
        reasons.append('TARGET_PROTEIN_CONTACT_UNRESOLVED')
    pocket, pocket_mapped, transforms = [], [], []
    paired_pocket_residues = 0
    with (folder / 'residue_mapping.tsv').open('w', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        w.writerow(['holo_chain_instance', 'holo_label_seq', 'holo_auth_seq', 'holo_ins_code',
                    'apo_chain_instance', 'apo_label_seq', 'apo_auth_seq', 'apo_ins_code', 'correspondence', 'holo_contact_4_5A'])
        for key, rows in ha.items():
            hc = key[0]
            contact = bool(np.min(lig_tree.query(xyz(heavy(rows)))[0]) <= 4.5)
            if contact:
                pocket.append(key)
            ac, apo_seq = mapping_by_residue.get((hc, key[1]), ('', None))
            other = apo_by_residue.get((ac, apo_seq))
            if other:
                ak, ar = other
                correspondence = 'exact' if key[4] == ak[4] else 'mutation'
                w.writerow([hc, key[1], key[2], key[3], ac, ak[1], ak[2], ak[3], correspondence, contact])
                if contact:
                    pocket_mapped.extend(heavy(ar))
                    paired_pocket_residues += 1
                ca_h = [r for r in rows if r['label_atom_id'] == 'CA']
                ca_a = [r for r in ar if r['label_atom_id'] == 'CA']
                if len(ca_h) == len(ca_a) == 1:
                    transforms.append((xyz(ca_a)[0], xyz(ca_h)[0]))
            else:
                w.writerow([hc, key[1], key[2], key[3], ac, apo_seq or '', '', '', 'missing', contact])
                if contact:
                    reasons.append('POCKET_CORRESPONDENCE_PENDING' if correspondence_pending else 'MAPPED_POCKET_RESIDUE_UNOBSERVED')
    if not pocket:
        reasons.append('NO_TARGET_CONTACT_ON_MAPPED_PROTEIN_CHAIN')
    if len(transforms) >= 3:
        x, y = np.array([p[0] for p in transforms]), np.array([p[1] for p in transforms])
        xc, yc = x - x.mean(0), y - y.mean(0)
        u, _, vh = np.linalg.svd(xc.T @ yc)
        rot = vh.T @ np.diag([1, 1, np.linalg.det(vh.T @ u.T)]) @ u.T
        trans = y.mean(0) - rot @ x.mean(0)
        predicted = x @ rot.T + trans
        if np.max(np.abs((predicted - trans) @ rot - x)) > 1e-8:
            raise ValueError('TRANSFORM_ROUNDTRIP_FAILED')
        publish_json(folder / 'apo_to_holo_transform.json', dict(rotation=rot.tolist(), translation=trans.tolist(),
                     convention='x_holo=R@x_apo+t', fitting='all mapped observed CA; no coordinate writeback',
                     fitted_residues=len(x), ca_rmsd=float(np.sqrt(np.mean(np.sum((predicted-y)**2, axis=1))))))
    occupancy, contacts = 'UNKNOWN', []
    polymer_entities = set(apo.get_mmcif_category('_entity_poly.').get('entity_id', []))
    if pocket_mapped:
        tree = cKDTree(xyz(pocket_mapped))
        for c, rows in achains.items():
            for key, rs in residues(rows).items():
                if c in apo_instances or key[4] in ('HOH', 'DOD'):
                    continue
                observed, _ = conformer(rs)
                values = heavy(observed)
                if not values:
                    continue
                distance = float(np.min(tree.query(xyz(values))[0]))
                if distance <= 4.5:
                    source_asym = aassembly['operators'][c]['source_asym_id']
                    source_role = record.get('apo_chain_role_annotations', {}).get(source_asym, {})
                    structural_polymer = (rs[0]['label_entity_id'] in polymer_entities
                        and source_role.get('chain_is_ligand_like') is False
                        and source_role.get('chain_receptor_type') in ('protein', 'rna', 'dna', 'protein+rna', 'protein+dna'))
                    contacts.append(dict(chain_instance=c, component=key[4], auth_seq=key[2],
                        role='other_polymer_context' if rs[0]['label_entity_id'] in polymer_entities else 'nonpolymer',
                        environment_role='structural_receptor_polymer' if structural_polymer else 'other_polymer_role_unknown' if rs[0]['label_entity_id'] in polymer_entities else 'nonpolymer_role_unknown',
                        minimum_distance_to_mapped_pocket_atoms=distance))
    complete_mapping = bool(pocket) and paired_pocket_residues == len(pocket) and not correspondence_pending and set(contact_proteins).issubset({h for h, _, _, _, _, _ in mapped})
    occupancy, occupancy_reasons = site_occupancy(contacts, annotation['ligand_ccd_code'],
        mapped_site_observed=bool(pocket_mapped), complete_site_mapping=complete_mapping)
    reasons.extend('OCCUPANCY:' + reason for reason in occupancy_reasons)
    if annotation['ligand_is_covalent']:
        reasons.append('COVALENT_CONTEXT_SPECIAL_EXPORT_REQUIRES_REVIEW')
    if annotation['ligand_is_invalid']:
        reasons.append('UPSTREAM_CHEMISTRY_INVALID_FLAG')
    if record['source'] == 'AHoJ-DB' and len(protein) > 1:
        reasons.append('BIOLOGICAL_ASSEMBLY_UNCONFIRMED_FOR_ASU_CHAIN_GROUP')
    if record['scope'] != 'protein_small_molecule':
        reasons.append('BOUNDARY_OBJECT_NOT_ORDINARY_SMALL_MOLECULE')
    status = 'READY' if not reasons and chemistry and occupancy == 'SITE_APO_SUPPORTED' else 'REVIEW'
    identity_unresolved = correspondence_pending or any('AMBIGUOUS' in reason for reason in reasons) or not pocket
    return dict(candidate_id=record['candidate_id'], source=record['source'], status=status,
                relation_evidence_status='unresolved' if identity_unresolved else 'supported',
                relation_type='unresolved_chain_group_correspondence' if correspondence_pending else 'variant_or_partial_sequence' if variant else 'same_deposited_sequence',
                evidence_scope='observed sequence-mapped chain/site correspondence; coverage and assembly uncertainty retained',
                asset_status='available' if chemistry else 'partial', site_occupancy_status=occupancy,
                reasons=sorted(set(reasons)), raw_apo=aasset, raw_holo=hasset,
                apo_asset=aasset, holo_asset=hasset, source_record=record,
                experimental_methods=methods,
                holo_assembly=hassembly, apo_assembly=aassembly, ligand_altloc=altlocs,
                apo_calculation_altloc=ap_alt, holo_calculation_altloc=hp_alt,
                mapped_holo_chains=[h for h, _, _, _, _, _ in mapped], chain_mapping=mapping_meta, mapped_site_nonwater_contacts=contacts,
                chemistry=chemistry, pocket_residue_count=len(pocket), completed_at=stamp(),
                site_mapping_evidence=dict(observed_holo_contact_residues=len(pocket), paired_observed_contact_residues=paired_pocket_residues,
                                           complete_site_mapping=complete_mapping),
                coordinate_contract=('native asymmetric-unit apo/holo views; no biological-assembly claim' if record['source'] == 'AHoJ-DB'
                                     else 'native apo and deposited biological-assembly holo; ligand and holo share operators'),
                biological_assembly_status='unconfirmed' if record['source'] == 'AHoJ-DB' else 'deposited_assembly_reconstructed',
                receptor_scope=record.get('receptor_scope', 'source_declared'),
                environment_export_scope='12A residue context around complete selected chains; authoritative full raw mmCIF retained',
                protein_contact_chains_4_5A=contact_proteins,
                authority='raw source mmCIF and CCD references; computed annotations are derived')


def main():
    global VIEW_POOL
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--prefetch-workers', type=int, default=1)
    p.add_argument('--snapshot-plan', type=Path, help='Explicit newer-minor validation plan; preserve all original declared revisions')
    p.add_argument('--view-pool', type=Path, help='Same-filesystem pool for exact-byte CIF reuse; new outputs only')
    p.add_argument('--resume', action='store_true', help='Reuse completed case receipts; preserve incomplete attempts in separate directories')
    args = p.parse_args()
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    VIEW_POOL = args.view_pool
    if VIEW_POOL is not None:
        VIEW_POOL.mkdir(parents=True, exist_ok=True)
        if VIEW_POOL.stat().st_dev != args.output_dir.stat().st_dev:
            raise ValueError('Shared views must use the same filesystem')
    config_path = args.output_dir / 'execution_config.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if previous['manifest'] != str(args.manifest) or previous['root'] != str(args.root):
            raise ValueError('Resume provenance mismatch')
    else:
        publish_json(config_path, dict(started_at=stamp(),
                 command=sys.argv, python=sys.version, gemmi=gemmi.__version__,
                 root=str(args.root), manifest=str(args.manifest),
                 coordinate_protocol='source_revision_assembly_atoms_v1',
                 validation_snapshot_plan=str(args.snapshot_plan) if args.snapshot_plan else None,
                 shared_view_pool=str(VIEW_POOL) if VIEW_POOL is not None else None,
                 source_extractor=str(Path(__file__).resolve())))
    if not (args.output_dir / 'extractor_source.txt').exists():
        (args.output_dir / 'extractor_source.txt').write_text(Path(__file__).read_text(), encoding='utf-8')
    records = json.loads(args.manifest.read_text())['candidates']
    revisions = {r['entry_pdb_id']: r for r in pq.read_table(
        args.root / 'sources/PLINDER/2026-09/index/entry_sources.parquet').to_pylist()}
    if args.limit:
        records = records[:args.limit]
    entries = {r[role + '_entry'] for r in records for role in ('apo', 'holo')}
    roles = collections.defaultdict(dict)
    for batch in pq.ParquetFile(args.root / 'sources/PLINDER/2026-09/index/entry_chains.parquet').iter_batches(
            columns=['entry_pdb_id', 'chain_asym_id', 'chain_is_ligand_like', 'chain_receptor_type']):
        for row in batch.to_pylist():
            if row['entry_pdb_id'] in entries:
                roles[row['entry_pdb_id']][row['chain_asym_id']] = row
    snapshots = {item['entry']: item for item in json.loads(args.snapshot_plan.read_text())['assets']} if args.snapshot_plan else {}
    revised = []
    for original in records:
        record = dict(original, apo_chain_role_annotations=roles.get(original['apo_entry'], {}))
        changes = {}
        for role in ('apo', 'holo'):
            entry = original[role + '_entry']
            declared = original.get(role + '_revision') or revisions.get(entry)
            if entry in snapshots:
                item = snapshots[entry]
                if declared is None or [declared['source_mmcif_major_revision'], declared['source_mmcif_minor_revision']] != item['declared_revision']:
                    raise ValueError('Snapshot plan does not match published declaration:' + entry)
                major, minor = item['validation_revision']
                if major != item['declared_revision'][0] or minor <= item['declared_revision'][1]:
                    raise ValueError('Require an explicitly listed newer minor of the same major')
                record[role + '_revision'] = dict(declared, source_mmcif_major_revision=major, source_mmcif_minor_revision=minor)
                changes[role] = dict(declared=declared, validation=record[role + '_revision'], plan_asset=item)
        if changes:
            record['validation_snapshot_changes'] = changes
        revised.append(record)
    records = revised
    if not 1 <= args.prefetch_workers <= 4:
        raise ValueError('Use 1 to 4 asset connections')
    if args.prefetch_workers > 1:
        assets = {}
        for r in records:
            for entry, revision in ((r['holo_entry'], r.get('holo_revision', revisions.get(r['holo_entry']))),
                                    (r['apo_entry'], r.get('apo_revision', revisions.get(r['apo_entry'])))):
                if revision is not None:
                    path, url, _, _ = source_asset(args.root, entry, revision)
                    assets[path] = url
            ccd = r['annotation']['ligand_ccd_code'] if r['source'] == 'PLINDER' else r['query_ccd']
            if re.fullmatch('[A-Za-z0-9]+', ccd or ''):
                assets[args.root / 'sources/CCD' / (ccd + '.cif')] = 'https://files.rcsb.org/ligands/view/' + ccd + '.cif'

        def acquire(pair):
            path, url = pair
            with requests.Session() as s:
                s.headers['User-Agent'] = 'Experimental-ApoHolo-Atlas/pilot'
                try:
                    download(url, path, s)
                    return dict(path=str(path), status='acquired')
                except (RuntimeError, OSError, requests.RequestException) as exc:
                    return dict(path=str(path), status='technical_failed', error=str(exc))
        with ThreadPoolExecutor(max_workers=args.prefetch_workers) as pool:
            asset_results = list(pool.map(acquire, assets.items()))
        publish_json(args.output_dir / 'prefetch.json', asset_results)
    results = []
    with requests.Session() as session:
        session.headers['User-Agent'] = 'Experimental-ApoHolo-Atlas/pilot'
        for i, record in enumerate(records, 1):
            folder = args.output_dir / f'relation-{i:04d}'
            existing = sorted(args.output_dir.glob(f'relation-{i:04d}*/metadata.json')) if args.resume else []
            if existing:
                saved = json.loads(existing[-1].read_text())
                if saved['candidate_id'] != record['candidate_id']:
                    raise ValueError('Resume case identity mismatch')
                results.append(dict(candidate_id=saved['candidate_id'], source=saved['source'], status=saved['status'],
                    directory=str(existing[-1].parent.relative_to(args.root)), error=saved.get('error'), reasons=saved.get('reasons')))
                continue
            if folder.exists():
                folder = args.output_dir / (f'relation-{i:04d}_retry_{time.time_ns()}')
            folder.mkdir()
            try:
                if record['source'] == 'AHoJ-DB':
                    record = prepare_ahoj(record, args.root, session, revisions)
                else:
                    scope, receptor_scope = classify_scope(record['annotation'])
                    record = dict(record, scope=scope, receptor_scope=receptor_scope)
                result = extract(record, args.root, folder, session)
            except (ValueError, RuntimeError, KeyError, IndexError, OSError, requests.RequestException) as exc:
                semantic_pending = isinstance(exc, SourceSnapshotPending) or isinstance(exc, ValueError) and any(term in str(exc) for term in
                    ('UNRESOLVED', 'AMBIGUOUS', 'MICROHETEROGENEOUS', 'SEQRES_MISSING', 'REVISION_NOT_AVAILABLE', 'REVISION_UNKNOWN', 'SOURCE_ASSEMBLY_MISSING'))
                files = [p.name for p in folder.iterdir() if p.is_file()]
                result = dict(candidate_id=record['candidate_id'], source=record['source'], status='REVIEW' if semantic_pending else 'TECHNICAL_FAILED',
                              asset_status='partial' if files else 'metadata_only', relation_evidence_status='unresolved',
                              pending_reason='SOURCE_SNAPSHOT_PENDING' if isinstance(exc, SourceSnapshotPending) or 'REVISION' in str(exc) else 'IDENTITY_OR_SEQUENCE_REVIEW' if semantic_pending else None,
                              retained_files=files, error=type(exc).__name__ + ':' + str(exc),
                              source_record=record, completed_at=stamp())
            publish_json(folder / 'metadata.json', result)
            results.append(dict(candidate_id=result['candidate_id'], source=result['source'], status=result['status'],
                                directory=str(folder.relative_to(args.root)), error=result.get('error'), reasons=result.get('reasons')))
            publish_json(args.output_dir / 'status.json', dict(processed=len(results), selected=len(records),
                         counts=dict(collections.Counter(r['status'] for r in results)), updated_at=stamp()))
            print(json.dumps(results[-1]), flush=True)
    publish_json(args.output_dir / 'summary.json', dict(completed_at=stamp(), records=results,
                 counts=dict(collections.Counter(r['status'] for r in results)), manifest=str(args.manifest)))


if __name__ == '__main__':
    main()
