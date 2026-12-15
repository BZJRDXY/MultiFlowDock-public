#!/usr/bin/env python3
"""Bounded experimental sequence search and raw-site review; never edits structures."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiflowdock import experimental_apo_validation as val
from multiflowdock.experimental_apo_selection import (
    _comparison_quality, _quality_sort_key, _read_jsonl, _write_jsonl,
    apply_site_occupancy_evidence, classify_nearby_components,
    is_site_candidate_selectable,
)
from multiflowdock.plinder_apo_discovery import load_target_ids, locate_pdbbind_sample_dirs
from multiflowdock.data_v2_candidate.apobind_authority_sources import (
    _download_one_entry, RCSB_ENTRY_MMCIF_BASE_URL,
)

THRESHOLDS = dict(min_identity=.95, min_holo_coverage=.8,
                  min_pocket_mapped_fraction=.8, min_pocket_backbone_fraction=.8,
                  min_pocket_heavy_atom_fraction=.8)

REVIEW_METHOD = 'official_site_common_frame_v1'


def resolve_contact_chain_mapping(results, holo_chains, apo_chains, ligand_xyz):
    """Map ASU contact chains under ONE anchor transform, never separate fits.

    This establishes a local receptor correspondence, not a biological assembly.
    Existing sequence/completeness thresholds and 2 A pocket-fit bound remain.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial import cKDTree
    pair_rows = {(r['selected_holo_author_chain_id'], r['apo_label_chain_id']): r
                 for r in results}
    ligand_tree = cKDTree(ligand_xyz)
    contact = sorted(c for c, rs in holo_chains.items() if any(
        r['atoms'] and min(ligand_tree.query(list(r['atoms'].values()))[0]) <= 6.0
        for r in rs))
    apo_ids = sorted(apo_chains)
    holo_lookup = {c: {tuple(r['key']): r for r in rs} for c, rs in holo_chains.items()}
    apo_lookup = {c: {tuple(r['key']): r for r in rs} for c, rs in apo_chains.items()}
    for row in results:
        evidence = {'status': 'UNRESOLVED', 'scope': 'ASU_contact_chains_only',
                    'chain_mapping': {}, 'reason': 'NO_RELIABLE_ANCHOR'}
        row['contact_chain_mapping'] = evidence
        anchor_h, anchor_a = row['selected_holo_author_chain_id'], row['apo_label_chain_id']
        transform = row['comparison'].get('pocket_transform')
        if not transform or row['comparison'].get('pocket_ca_alignment_rmsd_a', 99) > 2:
            continue
        if len(contact) > len(apo_ids):
            evidence['reason'] = 'MISSING_CONTACT_CHAIN'
            continue
        costs = np.full((len(contact), len(apo_ids)), 1e6)
        for i, h in enumerate(contact):
            for j, a in enumerate(apo_ids):
                if (h == anchor_h) != (a == anchor_a):
                    continue
                candidate = pair_rows.get((h, a))
                if not candidate or not candidate['sequence_pocket_eligible']:
                    continue
                comp = candidate['comparison']
                if comp.get('pocket_alignment_ambiguous', True):
                    continue
                src, dst = [], []
                for pair in comp.get('pocket_residue_mapping', []):
                    hr = holo_lookup[h].get(tuple(pair['holo_key']))
                    ar = apo_lookup[a].get(tuple(pair['apo_key'])) if pair.get('apo_key') else None
                    if hr and ar and hr['name'] == ar['name'] and 'CA' in hr['atoms'] and 'CA' in ar['atoms']:
                        src.append(hr['atoms']['CA'])
                        dst.append(ar['atoms']['CA'])
                # A two-residue auxiliary chain cannot define a fit, but can be
                # checked against an independently determined anchor transform.
                if len(src) < 2:
                    continue
                moved = ((np.asarray(src) - transform['source_center'])
                         @ np.asarray(transform['rotation']) + transform['destination_center'])
                rmsd = float(np.sqrt(np.mean(np.sum((moved - np.asarray(dst))**2, axis=1))))
                if np.isfinite(rmsd) and rmsd <= 2.0:
                    costs[i, j] = rmsd
        ii, jj = linear_sum_assignment(costs)
        if len(ii) != len(contact) or any(costs[i, j] >= 1e6 for i, j in zip(ii, jj)):
            evidence['reason'] = 'NO_COMPLETE_COMMON_FRAME_MAPPING'
            continue
        mapping = {contact[i]: apo_ids[j] for i, j in zip(ii, jj)}
        evidence.update(status='COMPLETE', reason=None, chain_mapping=mapping,
                        chain_rmsd_a={contact[i]: float(costs[i,j]) for i,j in zip(ii,jj)},
                        transform=transform)
        remaining = [x for x in row['other_polymer_neighbors'] if x[0] not in mapping.values()]
        row['unmapped_polymer_neighbors'] = remaining
        screen = row['component_screen']
        # Only remove the polymer-neighbor blocker. Never remove occupancy,
        # overlap or failed fit evidence to obtain an acceptance.
        if not remaining and not screen.get('substantial_overlap'):
            reasons = [x for x in screen['review_reasons'] if x != 'OTHER_POLYMER_NEAR_SITE']
            screen['review_reasons'] = reasons
            if not reasons and row['comparison']['occupancy_status'] == 'NONE_NEAR_TRANSFERRED_LIGAND':
                screen.update(component_review_required=False,
                              component_review_state='COMMON_FRAME_SITE_EMPTY',
                              occupancy_decision='COMMON_FRAME_SITE_EMPTY', _occupancy_rank=0)


def search_payload(sequence, limit, *, start=0, identity=.95, return_type='entry'):
    return dict(query=dict(type='terminal', service='sequence', parameters=dict(
        evalue_cutoff=.001, identity_cutoff=identity, sequence_type='protein', value=sequence)),
        return_type=return_type, request_options=dict(
            results_content_type=['experimental'], paginate=dict(start=start, rows=limit),
            **({'results_verbosity': 'verbose'} if return_type == 'polymer_entity' else {})))


def search_sequence(sequence, limit, *, start=0, identity=.95, return_type='entry'):
    payload = search_payload(sequence, limit, start=start, identity=identity, return_type=return_type)
    error = None
    for attempt in range(3):
        try:
            request = urllib.request.Request('https://search.rcsb.org/rcsbsearch/v2/query',
                data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 204:
                    return dict(query=payload, total_count=0, result_set=[])
                result = json.load(response)
            return dict(query=payload, **result)
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode('utf-8', errors='replace')
            error = RuntimeError(f'HTTP_{exc.code}:{detail}:query={json.dumps(payload)}')
            if 400 <= exc.code < 500 and exc.code != 429:
                raise error from exc
            time.sleep(2 ** attempt)
        except Exception as exc:
            error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f'RCSB_SEARCH_FAILED:{error}')


def entry_ids(searches, target, budget):
    """Round-robin contact chains; exclude the target holo entry, not all holo entries."""
    seen, result = {target.lower()}, []
    lists = [s.get('result_set', []) for s in searches]
    for i in range(max((len(x) for x in lists), default=0)):
        for hits in lists:
            if i >= len(hits):
                continue
            identifier = hits[i]['identifier'].lower()
            if identifier not in seen:
                seen.add(identifier)
                result.append(identifier)
                if len(result) == budget:
                    return result
    return result


def component_deposition_evidence(entry, hits):
    """Exact author-residue links only; retain symmetry/altloc for later review."""
    definitions = {r.get('id'): r for r in entry.get('chemical_components', [])}
    results = []
    for hit in hits:
        key = hit.get('residue_key') or []
        if len(key) != 5:
            continue
        label, auth, seq, ins, comp = key
        links = []
        for conn in entry.get('connections', []):
            for partner in (1, 2):
                prefix = f'ptnr{partner}_'
                # Require residue number as well as chain/component: multiple
                # copies of the same cofactor must never share inferred links.
                if (conn.get(prefix+'label_asym_id') == label
                        and conn.get(prefix+'auth_seq_id') == seq
                        and conn.get(prefix+'label_comp_id') == comp
                        and conn.get(f'pdbx_ptnr{partner}_PDB_ins_code', '') == ins):
                    links.append(conn)
                    break
        results.append(dict(residue_key=key, definition=definitions.get(comp),
                            deposited_connections=links,
                            connection_status=('DEPOSITED_RECORDS_FOUND' if links
                                               else 'NO_MATCHING_RECORD_NOT_PROOF_OF_ABSENCE')))
    return results


def review_entry(path, entry_id, target, holo, *, entity_ids=None, final_rescue=False):
    import numpy as np
    from scipy.spatial import cKDTree
    entry = val._load_entry(path, entry_id)
    atoms = val.select_observed_atoms(entry['atom_rows'])
    chains = defaultdict(list)
    for atom in atoms:
        if atom['is_protein']:
            chains[atom['label_chain']].append(atom)
    nonpolymer = [a for a in atoms if not a['is_polymer']]
    apo_residues = {c: val._protein_residues(rows) for c, rows in chains.items()}
    results = []
    for label, chain in sorted(chains.items()):
        if not final_rescue and entity_ids is not None and not set(entity_ids).intersection(
                str(a.get('entity_id', '')) for a in chain):
            continue
        check = val.evaluate_chain_precheck(method_names=entry['methods'], atom_rows=chain)
        if not check['raw_chain_precheck_pass']:
            continue
        for holo_chain, residues in sorted(holo['chains'].items()):
            comparison = val.compare_holo_chain(apo_residues[label], residues,
                holo['ligand_xyz'], nonpolymer, return_transform=True,
                resolve_pocket_ambiguity=True)
            if not comparison['pocket_residue_n']:
                continue
            quality = _comparison_quality(comparison, **THRESHOLDS)
            component = classify_nearby_components(comparison)
            mapped = comparison.get('mapped_pocket_occupancy') or {}
            site_hits = comparison.get('nearby_nonwater_nonpolymer') or mapped.get('hits') or []
            component['deposition_evidence'] = component_deposition_evidence(entry, site_hits)
            # Other polymers were absent from the earlier nonpolymer-only screen.
            # A hit is review evidence, never an automatic rejection.
            hits = set()
            overlap = []
            transform = comparison.get('pocket_transform')
            if transform and comparison.get('pocket_ca_alignment_rmsd_a', 99) <= 2:
                xyz = ((holo['ligand_xyz'] - np.array(transform['source_center']))
                       @ np.array(transform['rotation']) + np.array(transform['destination_center']))
                tree = cKDTree(xyz)
                from multiflowdock.apo_retrieval import component_overlap
                overlap = component_overlap(atoms, xyz, label)
                for atom in atoms:
                    if atom['is_polymer'] and atom['label_chain'] != label and atom['element'] not in {'H','D'}:
                        if tree.query([float(atom[k]) for k in ('x','y','z')])[0] <= 4:
                            hits.add((atom['label_chain'], atom['auth_chain'], atom['comp_id']))
                if hits:
                    component.update(component_review_required=True,
                        component_review_state='POLYMER_NEIGHBOR_REVIEW', _occupancy_rank=2)
            component['review_reasons'] = (
                (['NONPOLYMER_NEAR_SITE'] if comparison.get('nearby_nonwater_nonpolymer') else [])
                + ([mapped['status']] if mapped else [])
                + (['OTHER_POLYMER_NEAR_SITE'] if hits else []))
            component['substantial_overlap'] = any(r['substantial_overlap'] for r in overlap)
            if component['substantial_overlap']:
                component['review_reasons'].append('SUBSTANTIAL_GEOMETRIC_OVERLAP')
                component.update(component_review_required=True, _occupancy_rank=4)
            component = apply_site_occupancy_evidence(
                component, overlap_evidence=overlap,
                other_polymer_neighbors=hits,
            )
            results.append(dict(target_pdb_id=target, source='RCSB_RAW_SITE_REVIEW',
                review_method=REVIEW_METHOD,
                candidate_id=f'{target}:{entry_id}:{label}:{holo_chain}', apo_pdb_id=entry_id,
                apo_author_chain_id=chain[0]['auth_chain'], apo_label_chain_id=label,
                selected_holo_author_chain_id=holo_chain, apo_path=str(path),
                resolution_a=entry['resolution_a'], sequence_pocket_eligible=quality['sequence_pocket_eligible'],
                apo_entity_ids=sorted({a['entity_id'] for a in chain if a.get('entity_id')}),
                apo_deposited_entities=[e for e in entry.get('polymer_entities', [])
                                       if e.get('entity_id') in {a.get('entity_id') for a in chain}],
                quality=quality, component_screen=component, comparison=comparison,
                other_polymer_neighbors=sorted(hits), experimental_methods=entry['methods'],
                component_overlap_evidence=overlap,
                exact_target_instance_confirmed=False, instance_review_required=True,
                scope='asymmetric_unit_site_screen; biological_assembly_not_verified'))
    resolve_contact_chain_mapping(results, holo['chains'], apo_residues, holo['ligand_xyz'])
    if final_rescue:
        from multiflowdock.apo_final_rescue import rescue_native_mapping, refresh_site_screen
        rescue_native_mapping(results, holo['chains'], apo_residues, entry)
        refresh_site_screen(results, atoms, holo)
    for row in results:
        row['comparison'].pop('pocket_transform', None)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target-ids', type=Path, required=True)
    p.add_argument('--pdbbind-root', type=Path, required=True)
    p.add_argument('--selection-dir', type=Path, required=True)
    p.add_argument('--reuse-mmcif-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--max-entries-per-target', type=int, default=20)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.workers <= 8 or not 1 <= args.max_entries_per_target <= 100:
        p.error('workers must be 1..8; max entries 1..100')
    targets = list(load_target_ids(args.target_ids).unique_ids)
    locations, _ = locate_pdbbind_sample_dirs(args.pdbbind_root, targets)
    old = {r['target_pdb_id']: r for r in _read_jsonl(args.selection_dir / 'merged_primary_pairs.jsonl')}
    old_candidates = (_read_jsonl(args.selection_dir / 'plinder_candidate_selection.jsonl')
                      + _read_jsonl(args.selection_dir / 'existing_apo2mol_selection.jsonl'))
    pending = [t for t in targets if t not in old or
               old[t]['component_screen']['component_review_required']]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    locks, mutex = {}, threading.Lock()

    def get_entry(entry_id):
        with mutex:
            lock = locks.setdefault(entry_id, threading.Lock())
        with lock:
            path = args.reuse_mmcif_dir / f'{entry_id}.cif.gz'
            if not path.is_file():
                path = args.output_dir / 'candidate_mmcif' / f'{entry_id}.cif.gz'
            _download_one_entry(entry_id=entry_id, destination=path,
                base_url=RCSB_ENTRY_MMCIF_BASE_URL, timeout_sec=60, retries=3,
                opener=urllib.request.urlopen)
            return path

    def run_target(target):
        target_dir = args.output_dir / 'targets' / target
        target_dir.mkdir(parents=True, exist_ok=True)
        finished = target_dir / 'result.json'
        if finished.exists():
            raise FileExistsError(f'TARGET_ALREADY_COMPLETED:{finished}; use a new output directory')
        holo = val._load_holo(locations.get(target, []), target)
        searches, errors = [], []
        # Query every contact-chain sequence; identical copies share one query.
        from scipy.spatial import cKDTree
        tree = cKDTree(holo['ligand_xyz'])
        sequences = sorted({val._sequence(rs) for rs in holo['chains'].values()
            if any(r['atoms'] and min(tree.query(list(r['atoms'].values()))[0]) <= 6 for r in rs)})
        for sequence in sequences:
            try:
                searches.append(search_sequence(sequence, args.max_entries_per_target + 1))
            except Exception as exc:
                errors.append(str(exc))
        _write_jsonl(target_dir / 'searches.jsonl', searches)
        entries = entry_ids(searches, target, args.max_entries_per_target)
        # Review all known raw candidates too, including alternatives to a weak primary.
        known = sorted({r.get('apo_pdb_id') for r in old_candidates
            if r['target_pdb_id'] == target and r.get('apo_pdb_id') and
            (args.reuse_mmcif_dir / f"{r['apo_pdb_id']}.cif.gz").is_file()})
        rows = []
        for entry in sorted(set(entries + known) - {target}):
            try:
                rows.extend(review_entry(get_entry(entry), entry, target, holo))
            except Exception as exc:
                errors.append(f'{entry}:{type(exc).__name__}:{exc}')
        _write_jsonl(target_dir / 'reviewed_candidates.jsonl', rows)
        eligible = [r for r in rows if is_site_candidate_selectable(r)]
        if target in old:
            eligible.append(old[target])
        chosen = min(eligible, key=_quality_sort_key) if eligible else None
        if chosen is not None:
            chosen = {**chosen, 'primary_apo_selected': True}
        result = dict(target_pdb_id=target, selected=chosen, errors=errors,
            searched_entry_n=len(entries), reviewed_row_n=len(rows),
            search_total_counts=[s.get('total_count') for s in searches],
            state=('CANDIDATE_SELECTED' if chosen else 'SEARCH_OR_REVIEW_INCOMPLETE' if errors
                   else 'NO_ELIGIBLE_CANDIDATE_IN_BOUNDED_SEARCH'))
        finished.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_target, t): t for t in pending}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = dict(target_pdb_id=futures[future], selected=old.get(futures[future]),
                              state='PROCESSING_FAILED', errors=[f'{type(exc).__name__}:{exc}'])
            results.append(result)
            print(f"[APO_EXPAND] done={len(results)}/{len(pending)} target={result['target_pdb_id']} state={result['state']}", flush=True)
    selected = {t: r for t,r in old.items() if t not in pending}
    selected.update({r['target_pdb_id']: r['selected'] for r in results if r.get('selected')})
    _write_jsonl(args.output_dir / 'target_results.jsonl', sorted(results, key=lambda r:r['target_pdb_id']))
    _write_jsonl(args.output_dir / 'merged_primary_pairs.jsonl', [selected[t] for t in sorted(selected)])
    summary = dict(target_n=len(targets), processed_target_n=len(pending), primary_selected_n=len(selected),
        screen_empty_n=sum(not r['component_screen']['component_review_required'] for r in selected.values()),
        targets_with_errors_n=sum(bool(r['errors']) for r in results),
        semantics='Provisional candidates, not finalized apo; unsearched targets preserved; no model/PT changes.',
        searched_pool='95% sequence identity, experimental entries, at most configured entry budget per target',
        max_entries_per_target=args.max_entries_per_target)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if summary['targets_with_errors_n'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
