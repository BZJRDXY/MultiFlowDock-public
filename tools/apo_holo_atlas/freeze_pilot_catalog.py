"""Publish a derived pilot catalog with exact instance identities and evidence refs.

Original per-attempt metadata remains authoritative. Grouping requires identical
source coordinate file, model, deposited assembly operators, selected chains and
observed ligand atoms; PDB accession alone never establishes identity.
"""
import argparse
import collections
import json
from pathlib import Path

import gemmi

from acquire_sources import publish_json, stamp
from extract_pilot import atom_rows


def identity(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def instances(metadata, role, rows):
    assembly = metadata[role + '_assembly']
    labels = sorted({row['label_asym_id'] for row in rows})
    return dict(source_asset=metadata[role + '_asset'], model=assembly['model'],
                assembly_id=assembly['assembly_id'],
                chain_operators={label: assembly['operators'][label] for label in labels})


def write_rows(path, records):
    with path.open('x', encoding='utf-8') as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--review', type=Path, action='append', default=[])
    p.add_argument('--collection-assessment', type=Path, help='Independent, explicitly versioned collection policy result')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.root.resolve()
    paths = [args.pilot] + args.review
    chosen, order, audit_refs = {}, [], []
    for index, path in enumerate(paths):
        summary = json.loads((path / 'summary.json').read_text())
        audit_path = path / 'coordinate_audit.json'
        audit = json.loads(audit_path.read_text())
        audits = {r['candidate_id']: r for r in audit['records']}
        ids = [r['candidate_id'] for r in summary['records']]
        if len(ids) != len(set(ids)) or set(ids) != set(audits):
            raise ValueError('Summary/audit identity accounting mismatch')
        for row in summary['records']:
            uid = row['candidate_id']
            if index and uid not in chosen:
                raise ValueError('Review introduced a candidate outside the fixed pilot')
            if not index:
                order.append(uid)
            chosen[uid] = (row, audits[uid], str(audit_path.relative_to(root)))
        audit_refs.append(str(audit_path.relative_to(root)))
    structures, ligands, relations = {}, {}, []
    assessment = json.loads(args.collection_assessment.read_text()) if args.collection_assessment else None
    decisions = {row['candidate_id']: row for row in assessment['records']} if assessment else {}
    if assessment and set(decisions) != set(order):
        raise ValueError('Collection assessment must contain the same fixed pilot')
    for uid in order:
        row, audit, audit_ref = chosen[uid]
        folder = root / row['directory']
        metadata_path = folder / 'metadata.json'
        metadata = json.loads(metadata_path.read_text())
        if metadata['candidate_id'] != uid:
            raise ValueError('Per-case metadata identity mismatch')
        record = metadata['source_record']
        relation = dict(source_candidate_id=uid, source=metadata['source'],
                        source_release=record['source_release'],
                        status=audit['final_status'], coordinate_audit_status=audit['coordinate_status'],
                        metadata=str(metadata_path.relative_to(root)), coordinate_audit=audit_ref,
                        relation_evidence_status=metadata['relation_evidence_status'],
                        site_occupancy_status=metadata.get('site_occupancy_status', 'UNKNOWN'),
                        reasons=metadata.get('reasons') or ([metadata['pending_reason']] if metadata.get('pending_reason') else []),
                        error=metadata.get('error'), apo_structure_id=None,
                        holo_structure_id=None, ligand_instance_id=None)
        if assessment:
            decision = decisions[uid]
            if decision['metadata'] != relation['metadata']:
                raise ValueError('Collection assessment must refer to this exact coordinate attempt')
            relation['legacy_extractor_status'] = relation.pop('status')
            relation.update(collection_policy=assessment['policy'], collection_status=decision['collection_status'],
                            relation_support=decision['relation_support'], site_occupancy_status=decision['site_occupancy_status'],
                            graph_status=decision['graph_status'], assessment=str(args.collection_assessment.relative_to(root)),
                            chemical_review_signals=decision['chemical_review_signals'], definite_problems=decision['definite_problems'])
        if audit['coordinate_status'] == 'PASS':
            for role in ['apo', 'holo']:
                view_path = folder / (role + '_protein.cif')
                rows = atom_rows(gemmi.cif.read(str(view_path)).sole_block())
                key = identity(dict(view_type='complete_observed_protein_chains', **instances(metadata, role, rows)))
                if key not in structures:
                    structures[key] = dict(structure_id='structure-%04d' % (len(structures) + 1),
                                           instance_identity=json.loads(key), coordinate_views=[],
                                           atom_count=len(rows), source_candidate_ids=[])
                value = structures[key]
                if value['atom_count'] != len(rows):
                    raise ValueError('Identical source-chain identity has inconsistent atom coverage')
                value['coordinate_views'].append(str(view_path.relative_to(root)))
                value['source_candidate_ids'].append(uid)
                relation[role + '_structure_id'] = value['structure_id']
            view_path = folder / 'ligand_observed.cif'
            rows = atom_rows(gemmi.cif.read(str(view_path)).sole_block())
            atoms = sorted([[r['label_asym_id'], r['label_seq_id'], r['auth_seq_id'],
                             r.get('pdbx_PDB_ins_code', '?'), r['label_comp_id'],
                             r['label_atom_id'], r['label_alt_id'], r['type_symbol']] for r in rows])
            key = identity(dict(view_type='observed_ligand_atoms', **instances(metadata, 'holo', rows), atoms=atoms))
            if key not in ligands:
                ligands[key] = dict(ligand_instance_id='ligand-%04d' % (len(ligands) + 1),
                                    instance_identity=json.loads(key), coordinate_views=[],
                                    bound_sdf_views=[], source_candidate_ids=[])
            value = ligands[key]
            value['coordinate_views'].append(str(view_path.relative_to(root)))
            value['source_candidate_ids'].append(uid)
            if audit.get('sdf'):
                value['bound_sdf_views'].append(str((folder / 'ligand_bound.sdf').relative_to(root)))
            relation['ligand_instance_id'] = value['ligand_instance_id']
        relations.append(relation)
    args.output.mkdir(parents=True)
    write_rows(args.output / 'structures.jsonl', structures.values())
    write_rows(args.output / 'ligands.jsonl', ligands.values())
    write_rows(args.output / 'relations.jsonl', relations)
    counts = collections.Counter(r['legacy_extractor_status'] if assessment else r['status'] for r in relations)
    report = dict(completed_at=stamp(), source_candidates=len(relations), structure_views=len(structures),
                  ligand_instances=len(ligands), counts=dict(counts),
                  coordinate_counts=dict(collections.Counter(r['coordinate_audit_status'] for r in relations)),
                  observed_cif_sets=sum(r['ligand_instance_id'] is not None for r in relations),
                  bound_sdf_sets=sum(bool(chosen[r['source_candidate_id']][1].get('sdf')) for r in relations),
                  audit_receipts=audit_refs,
                  identity_policy='Exact source/model/assembly operators/chain or ligand atom identity; no PDB-only grouping',
                  scientific_status='Derived pilot catalog; rules and coordinates verified; independent scientific acceptance pending')
    if assessment:
        report['legacy_extractor_counts'] = report.pop('counts')
        report.update(collection_policy=assessment['policy'], collection_counts=assessment['collection_counts'],
                      relation_support_counts=assessment['relation_support_counts'], apo_site_counts=assessment['apo_site_counts'],
                      scientific_status='Rule-based collection within the stated observed scope; unknown candidates retained; no mandatory manual gate')
    publish_json(args.output / 'inventory.json', report)
    (args.output / 'catalog_builder_source.txt').write_text(Path(__file__).read_text(), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
