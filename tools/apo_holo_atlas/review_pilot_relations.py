"""Assess the fixed Atlas pilot on independent collection axes; preserve baseline."""
import argparse
import collections
import csv
import functools
import gzip
import json
from pathlib import Path

import gemmi
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from acquire_sources import publish_json, stamp
from collection_policy import POLICY_ID, chemical_conflicts, relation_decision, site_occupancy
from extract_pilot import atom_rows, conformer, heavy, residues, xyz


@functools.lru_cache(maxsize=2)
def raw_block(path):
    with gzip.open(path, 'rt', encoding='utf-8') as file:
        return gemmi.cif.read_string(file.read()).sole_block()


def residue_key(row):
    return row['label_asym_id'], row['label_seq_id'], row['auth_seq_id'], row.get('pdbx_PDB_ins_code', '?')


def same_operator(a, b):
    return np.allclose(a['rotation'], b['rotation'], atol=1e-8) and np.allclose(a['translation'], b['translation'], atol=1e-8)


def deposited_partners(block, assembly, ligand_instance, ligand_auth_seq, protein_instances):
    """Only unambiguous native-symmetry records in the selected operator copies."""
    category = block.get_mmcif_category('_struct_conn.')
    target_op = assembly['operators'][ligand_instance]
    partners = set()
    retained = []
    for i, kind in enumerate(category.get('conn_type_id', [])):
        if kind not in ('metalc', 'covale'):
            continue
        for target, other in [(1, 2), (2, 1)]:
            if category.get(f'ptnr{target}_label_asym_id', [None] * len(category['conn_type_id']))[i] != target_op['source_asym_id']:
                continue
            seq = category.get(f'ptnr{target}_auth_seq_id', [None] * len(category['conn_type_id']))[i]
            if str(seq) != str(ligand_auth_seq):
                continue
            if any(category.get(f'ptnr{p}_symmetry', ['1_555'] * len(category['conn_type_id']))[i] not in ('1_555', '.', '?', None, False)
                   for p in (1, 2)):
                continue
            source_asym = category[f'ptnr{other}_label_asym_id'][i]
            for instance in protein_instances:
                op = assembly['operators'][instance]
                if op['source_asym_id'] == source_asym and same_operator(op, target_op):
                    partners.add((instance, str(category[f'ptnr{other}_label_seq_id'][i]),
                                  category[f'ptnr{other}_label_atom_id'][i]))
                    retained.append({key: values[i] for key, values in category.items()})
    return partners, retained


def coordinate_site(folder, metadata):
    hp, _ = conformer(atom_rows(gemmi.cif.read(str(folder / 'holo_protein.cif')).sole_block()))
    ap, _ = conformer(atom_rows(gemmi.cif.read(str(folder / 'apo_protein.cif')).sole_block()))
    lig = heavy(atom_rows(gemmi.cif.read(str(folder / 'ligand_observed.cif')).sole_block()))
    if not lig:
        raise ValueError('NO_OBSERVED_TARGET_HEAVY_ATOMS')
    tree = cKDTree(xyz(lig))
    maps = list(csv.DictReader((folder / 'residue_mapping.tsv').open(), delimiter='\t'))
    mapping = {(r['holo_chain_instance'], r['holo_label_seq'], r['holo_auth_seq'], r['holo_ins_code']): r for r in maps}
    ar = {residue_key(values[0]): values for values in residues(ap).values()}
    total, paired, exact = 0, 0, 0
    missing_contact_atoms = []
    missing_contact_residues = []
    for values in residues(hp).values():
        values = heavy(values)
        if not values:
            continue
        contact = [r for r, distance in zip(values, tree.query(xyz(values))[0]) if distance <= 4.5]
        if not contact:
            continue
        total += 1
        key = residue_key(values[0])
        row = mapping.get(key)
        other = ar.get((row['apo_chain_instance'], row['apo_label_seq'], row['apo_auth_seq'], row['apo_ins_code'])) if row else None
        if not other or row['correspondence'] == 'missing':
            missing_contact_residues.append(list(key))
            continue
        paired += 1
        if row['correspondence'] == 'exact':
            exact += 1
            absent = sorted({r['label_atom_id'] for r in contact} - {r['label_atom_id'] for r in other})
            if absent:
                missing_contact_atoms.append(dict(holo_residue=list(key), apo_residue=list(residue_key(other[0])), atoms=absent))
    return dict(observed_target_contact_residues=total, paired_observed_contact_residues=paired,
                exact_observed_contact_residues=exact, missing_contact_residues=missing_contact_residues,
                missing_contact_atoms=missing_contact_atoms,
                complete_visible_selected_site=bool(total) and total == paired and not missing_contact_atoms), maps, lig


def occupancy_proof(root, metadata, maps, ligand, contacts):
    target = metadata['source_record']['annotation']['ligand_ccd_code']
    candidates = [c for c in contacts if c['component'] == target]
    if not candidates:
        return []
    hl = {r['label_asym_id'] for r in ligand}
    if len(hl) != 1:
        return []
    hp = set(metadata['mapped_holo_chains'])
    apo_chains = {m['apo_chain'] for m in metadata['chain_mapping']}
    hparts, hrecords = deposited_partners(raw_block(str(root / metadata['holo_asset'])), metadata['holo_assembly'],
            next(iter(hl)), ligand[0]['auth_seq_id'], hp)
    residue_map = {(m['holo_chain_instance'], m['holo_label_seq']): (m['apo_chain_instance'], m['apo_label_seq'])
                   for m in maps if m['correspondence'] != 'missing'}
    translated = {(residue_map[(c, seq)][0], residue_map[(c, seq)][1], atom)
                  for c, seq, atom in hparts if (c, seq) in residue_map}
    records = []
    for candidate in candidates:
        parts, arecords = deposited_partners(raw_block(str(root / metadata['apo_asset'])), metadata['apo_assembly'],
                candidate['chain_instance'], candidate['auth_seq'], apo_chains)
        supported = bool(translated) and len(translated) == len(hparts) and parts == translated
        candidate['same_site_occupancy_supported'] = supported
        records.append(dict(component=target, candidate=candidate, holo_mapped_binding_partners=sorted(translated),
                            apo_binding_partners=sorted(parts), same_site_occupancy_supported=supported,
                            holo_deposited_connections=hrecords, apo_deposited_connections=arecords))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    current = json.loads((args.pilot / 'summary.json').read_text())['records']
    baseline = json.loads((args.baseline / 'summary.json').read_text())['records']
    assert [r['candidate_id'] for r in current] == [r['candidate_id'] for r in baseline]
    audits = {r['candidate_id']: r for r in json.loads((args.pilot / 'coordinate_audit.json').read_text())['records']}
    old = {r['candidate_id']: r for r in baseline}
    entries, chain_metadata = set(), {}
    for row in current:
        m = json.loads((args.root / row['directory'] / 'metadata.json').read_text())
        entries.update(m['source_record'][role + '_entry'] for role in ('apo', 'holo'))
    for batch in pq.ParquetFile(args.root / 'sources/PLINDER/2026-09/index/entry_chains.parquet').iter_batches(
            columns=['entry_pdb_id', 'chain_asym_id', 'chain_uniprot_ids']):
        for row in batch.to_pylist():
            if row['entry_pdb_id'] in entries:
                chain_metadata[(row['entry_pdb_id'], row['chain_asym_id'])] = row
    results = []
    for row in current:
        folder = args.root / row['directory']
        m = json.loads((folder / 'metadata.json').read_text())
        audit = audits[row['candidate_id']]
        rec = dict(candidate_id=row['candidate_id'], source=row['source'], policy=POLICY_ID,
                   original_status=old[row['candidate_id']]['status'], original_directory=old[row['candidate_id']]['directory'],
                   metadata=str((folder / 'metadata.json').relative_to(args.root)), coordinate_status=audit['coordinate_status'],
                   observed_coordinate_set=audit['coordinate_status'] == 'PASS',
                   graph_status='complete' if audit.get('sdf') else 'graph_pending',
                   relation_support='UNKNOWN', site_occupancy_status='UNKNOWN',
                   collection_status='候选待确认', definite_problems=[], chemical_review_signals=chemical_conflicts(m.get('reasons') or []),
                   annotations=m.get('reasons') or [m.get('pending_reason')], error=m.get('error'),
                   validation_snapshot_changes=m['source_record'].get('validation_snapshot_changes', {}))
        if rec['chemical_review_signals']:
            rec['graph_status'] = 'conflict_review'
        elif any('CCD_OBSERVED_ATOM_COVERAGE_MISMATCH' in r for r in m.get('reasons') or []):
            rec['graph_status'] = 'partial'
        if rec['observed_coordinate_set']:
            evidence, maps, ligand = coordinate_site(folder, m)
            rec['site_mapping_evidence'] = evidence
            identities = []
            for pair in m['chain_mapping']:
                hs = m['holo_assembly']['operators'][pair['holo_chain']]['source_asym_id']
                aps = m['apo_assembly']['operators'][pair['apo_chain']]['source_asym_id']
                hu = chain_metadata.get((m['source_record']['holo_entry'], hs), {}).get('chain_uniprot_ids') or []
                au = chain_metadata.get((m['source_record']['apo_entry'], aps), {}).get('chain_uniprot_ids') or []
                identities.append(dict(holo_chain=pair['holo_chain'], apo_chain=pair['apo_chain'], holo_uniprot=hu,
                                       apo_uniprot=au, shared_uniprot=sorted(set(hu) & set(au)), sequence_annotation=pair))
            rec['protein_identity_annotations'] = identities
            different_identity = bool(identities) and any(i['holo_uniprot'] and i['apo_uniprot'] and not i['shared_uniprot'] for i in identities)
            rec['relation_type'] = 'different_annotated_proteins_local_correspondence' if different_identity else m['relation_type']
            ambiguous = any('AMBIGUOUS' in r or 'CHAIN_GROUP_CORRESPONDENCE_UNRESOLVED' in r for r in m.get('reasons') or [])
            weak_identity = different_identity and evidence['paired_observed_contact_residues'] <= 1 and not all(i['sequence_annotation']['exact_sequence'] for i in identities)
            if weak_identity:
                rec['identity_review_reason'] = 'A single contact plus disjoint source protein identities does not establish this chain correspondence'
            independent = m['source_record']['apo_entry'] != m['source_record']['holo_entry'] and all(
                m['experimental_methods'].get(role) and not any(any(t in method.upper() for t in ['THEORETICAL', 'PREDICTED', 'MODEL'])
                    for method in m['experimental_methods'][role]) for role in ('apo', 'holo'))
            rec['independent_experimental_pair'] = independent
            rec['relation_support'] = relation_decision(coordinate_pass=True, independent_experimental_pair=independent,
                mapped_contact_residues=evidence['paired_observed_contact_residues'],
                correspondence_ambiguous=ambiguous or weak_identity, serious_conflicts=[])
            contacts = [dict(c) for c in m['mapped_site_nonwater_contacts']]
            rec['occupancy_connection_evidence'] = occupancy_proof(args.root, m, maps, ligand, contacts)
            rec['site_occupancy_status'], rec['occupancy_review_reasons'] = site_occupancy(contacts,
                m['source_record']['annotation']['ligand_ccd_code'],
                mapped_site_observed=evidence['paired_observed_contact_residues'] > 0,
                complete_site_mapping=evidence['complete_visible_selected_site'] and not ambiguous and not weak_identity)
            rec['mapped_site_environment'] = contacts
            if rec['site_occupancy_status'] == 'OCCUPIED':
                rec['collection_status'] = '明确不符合'
                rec['definite_problems'] = ['Target component has the same deposited mapped binding partners; save as occupied cross-state']
            graph_algorithm_only = bool(rec['chemical_review_signals']) and all(
                signal.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for signal in rec['chemical_review_signals'])
            rec['ancillary_graph_algorithm_review'] = graph_algorithm_only
            if graph_algorithm_only:
                rec['graph_review_scope'] = 'Keep CCD/coordinate algorithm disagreement flag; native ligand CIF identity/coordinates passed independent audit. Chemical graph correctness is not asserted.'
            if rec['site_occupancy_status'] != 'OCCUPIED' and rec['relation_support'] == 'SUPPORTED' and (not rec['chemical_review_signals'] or graph_algorithm_only) and rec['site_occupancy_status'] in ('SITE_APO_SUPPORTED', 'SITE_APO_WITH_ENVIRONMENT'):
                rec['collection_status'] = '可收录'
        rec['assessment_revision'] = 'native_coordinate_relation_with_graph_algorithm_flags_20261013'
        results.append(rec)
    summary = dict(completed_at=stamp(), policy=POLICY_ID,
        assessment_revision='native_coordinate_relation_with_graph_algorithm_flags_20261013',
        selected=len(results), fixed_manifest_order_unchanged=True,
        baseline_ready=sum(r['original_status'] == 'READY' for r in results),
        observed_coordinate_sets=sum(r['observed_coordinate_set'] for r in results),
        relation_support_counts=dict(collections.Counter(r['relation_support'] for r in results)),
        apo_site_counts=dict(collections.Counter(r['site_occupancy_status'] for r in results)),
        graph_status_counts=dict(collections.Counter(r['graph_status'] for r in results)),
        collection_counts=dict(collections.Counter(r['collection_status'] for r in results)),
        definite_problem_records=sum(bool(r['definite_problems']) for r in results),
        chemical_algorithm_review_records=sum(bool(r['chemical_review_signals']) for r in results),
        new_validation_snapshot_records=sum(bool(r['validation_snapshot_changes']) for r in results),
        scope='Selected receptor/local correspondence; no RMSD/global-identity/completeness cutoff; unknowns retained; CSI algorithm signals are not proven true conflicts',
        records=results)
    publish_json(args.output / 'assessment.json', summary)
    (args.output / 'reviewer_source.txt').write_text(Path(__file__).read_text(), encoding='utf-8')
    (args.output / 'collection_policy_source.txt').write_text((Path(__file__).parent / 'collection_policy.py').read_text(), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
