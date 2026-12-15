#!/usr/bin/env python3
"""Train-only RNP native-assembly bridge with identity-only partial targets.

No independently fitted chain, nearest-holo apo selection, new loss, or old PT
mutation. Uncertain chain assignments remain review records, not guessed pairs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import gemmi
import numpy as np
from Bio.Align import PairwiseAligner
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from multiflowdock import experimental_apo_validation as val
from multiflowdock.apo_assembly_export import write_assembly, verify_assembly_source
from multiflowdock.data_v2.experimental_pairs import prepare_pair
from tools.prepare_runs_n_poses import write_json, write_jsonl
from tools.prepare_runs_n_poses_pilot_pairs import (
    read_rows, protein_only, target_chemistry, can_omit_train_additive,
    connected_residue, verify_prepared_pocket_mapping, require_apo_input_frames,
)
from tools.prepare_dockgen_apo_comparison import download
from tools.continue_runs_n_poses_preparation import ahoj_candidates


def reliable_pairs(apo, holo):
    """Same known residue identity in EVERY optimal global sequence alignment.

    Ambiguity outside the pocket is masked too. No arbitrary first traceback,
    no unknown-X match and no mutation interpreted as conformational motion.
    """
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -3
    aligner.extend_gap_score = -.5
    sa, sh = val._sequence(apo), val._sequence(holo)
    common = None
    count = 0
    for alignment in aligner.align(sa, sh):
        count += 1
        if count > 64:
            raise ValueError('SEQUENCE_ALIGNMENT_OVER_64_OPTIMA_REVIEW')
        pairs = set()
        for (a0, a1), (h0, h1) in zip(*alignment.aligned):
            pairs.update((i, j) for i, j in zip(range(a0, a1), range(h0, h1))
                         if sa[i] == sh[j] and sa[i] not in {'X', '?'})
        common = pairs if common is None else common & pairs
    pairs = sorted(common or [])
    return pairs, dict(reliable_n=len(pairs), apo_n=len(apo), holo_n=len(holo),
                      apo_coverage=len(pairs)/max(1, len(apo)),
                      holo_coverage=len(pairs)/max(1, len(holo)), alignment_optima=count)


def unique_assignment(options, anchor_holo, anchor_apo):
    """Find one injective assignment, pinning the independently discovered site."""
    options = {key: sorted(set(value)) for key, value in options.items()}
    if anchor_apo not in options.get(anchor_holo, []):
        raise ValueError('DISCOVERY_ANCHOR_SEQUENCE_NOT_SUPPORTED')
    keys = sorted(options, key=lambda k: (len(options[k]), k))
    found = []
    def visit(index, current):
        if len(found) > 1:
            return
        if index == len(keys):
            found.append(dict(current)); return
        h = keys[index]
        for a in ([anchor_apo] if h == anchor_holo else options[h]):
            if a not in current.values():
                current[h] = a
                visit(index+1, current)
                del current[h]
    visit(0, {})
    if len(found) != 1:
        raise ValueError('CHAIN_GROUP_ASSIGNMENT_NOT_UNIQUE:' + str(len(found)))
    return found[0]


def contact_connected(chains, distance=5.):
    keys = sorted(chains)
    if not keys:
        return False
    xyz = {k: np.array([p for r in chains[k] for p in r['atoms'].values()]) for k in keys}
    if any(not len(v) for v in xyz.values()):
        return False
    adjacent = {k: set() for k in keys}
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            if float(cKDTree(xyz[a]).query(xyz[b])[0].min()) <= distance:
                adjacent[a].add(b); adjacent[b].add(a)
    visited, todo = set(), [keys[0]]
    while todo:
        k = todo.pop()
        if k not in visited:
            visited.add(k); todo.extend(adjacent[k] - visited)
    return len(visited) == len(keys)


def check_holo_identity(row, native_query, holo):
    """RNP normalized names are hints; prove native holo identity in one gauge.

    This RMSD checks a deposited HOLO against its own processed representation,
    never apo against holo. It is not an apo conformational-change gate.
    """
    source = Path(native_query['raw_mmcif'])
    entry = val._load_entry(source, row['pdb_id'].lower())
    raw = gemmi.read_structure(str(source))
    anchor_rows, _ = val.resolve_chain_rows(entry, native_query['source_author_chain'], namespace='author')
    anchor_labels = {a['label_chain'] for a in anchor_rows if a['is_protein']}
    if len(anchor_labels) != 1:
        raise ValueError('HOLO_DISCOVERY_ANCHOR_POLYMER_NOT_UNIQUE')
    anchor_label = next(iter(anchor_labels))
    anchor = [h for h in holo['chains'] if h.rsplit('.', 1)[-1] == anchor_label]
    if len(anchor) != 1:
        raise ValueError('RNP_HOLO_ANCHOR_COPY_NOT_UNIQUE')
    source_labels = {h: h.rsplit('.', 1)[-1] for h in holo['chains']}
    native_xyz, processed_xyz = [], []
    for h, label in source_labels.items():
        rows, _ = val.resolve_chain_rows(entry, label, namespace='label')
        residues = val._protein_residues(rows)
        pairs, meta = reliable_pairs(residues, holo['chains'][h])
        if meta['holo_coverage'] < .8:
            raise ValueError('RNP_NATIVE_HOLO_CHAIN_IDENTITY_NOT_SUPPORTED')
        for a, j in pairs:
            if 'CA' in residues[a]['atoms'] and 'CA' in holo['chains'][h][j]['atoms']:
                native_xyz.append(residues[a]['atoms']['CA'])
                processed_xyz.append(holo['chains'][h][j]['atoms']['CA'])
    if len(native_xyz) < 20:
        raise ValueError('RNP_NATIVE_HOLO_COORDINATES_TOO_FEW')
    x, y = np.array(native_xyz), np.array(processed_xyz)
    u, _, vt = np.linalg.svd((x-x.mean(0)).T @ (y-y.mean(0)))
    fix = np.eye(3); fix[2, 2] = np.linalg.det(u @ vt)
    rotation = u @ fix @ vt
    errors = np.linalg.norm((x-x.mean(0)) @ rotation + y.mean(0) - y, axis=1)
    if float(errors.max()) > .02:
        raise ValueError('RNP_NATIVE_HOLO_NOT_ONE_COMMON_RIGID_FRAME')
    # This first bridge accepts deposited identity copies only. Other symmetry
    # copies need a separate native holo operator correspondence, not guessing.
    assembly_ids = []
    for assembly in raw.assemblies:
        labels = set()
        for gen in assembly.generators:
            if any(np.allclose(op.transform.mat, np.eye(3)) and
                   np.allclose(list(op.transform.vec), 0) for op in gen.operators):
                labels.update(gen.subchains)
                labels.update(a['label_chain'] for a in entry['atom_rows'] if a['auth_chain'] in gen.chains)
        if set(source_labels.values()) <= labels:
            assembly_ids.append(assembly.name)
    if not assembly_ids:
        raise ValueError('HOLO_NATIVE_IDENTITY_ASSEMBLY_GROUP_NOT_SUPPORTED')
    return anchor[0], dict(source=str(source), native_labels=source_labels,
        assembly_ids=assembly_ids, common_CA_n=len(x), max_native_processed_CA_error_a=float(errors.max()))


def residue_id(key):
    return f'{key[1]}_{key[2]}{key[3] or ""}'


def attempt(row, candidates, native_query, out, *, max_candidates=0, allow_rcsb_entity_candidates=False):
    folder = out / 'targets' / row['case_id']
    folder.mkdir(parents=True, exist_ok=False)
    protein = protein_only(gemmi.read_structure(row['receptor_path']))
    if len(protein[0]) < 1:
        raise ValueError('EMPTY_PROTEIN')
    chemistry = target_chemistry(row, folder, out / 'ccd', relaxed_additives=True)
    protein.make_mmcif_document().write_file(str(folder / 'holo_protein.cif'))
    holo = val.load_holo_files(folder / 'holo_protein.cif', folder / 'holo_ligand.sdf')
    anchor_h, holo_evidence = check_holo_identity(row, native_query, holo)
    if not contact_connected(holo['chains']):
        raise ValueError('HOLO_CHAIN_GROUP_NOT_CONTACT_CONNECTED')
    reviews = []
    def quality(c):
        m = c['metadata']
        return (-float(m.get('%Mapped_bndg_rsds') or m.get('pocket_fident') or 0),
                -float(m.get('%UniProt_overlap') or m.get('protein_fident_qcov_weighted_sum') or 0), c['apo_id'])
    ordered=sorted(candidates, key=quality)
    if max_candidates:
        ordered=ordered[:max_candidates]
    for candidate in ordered:
        sample = None
        try:
            # AHoJ discovery pins the query protein chain. Other discovery routes
            # must supply equivalent explicit site-chain evidence before use.
            rcsb = candidate.get('source') == 'RCSB_entity_sequence' and allow_rcsb_entity_candidates
            if candidate.get('source') != 'AHoJ' and not rcsb:
                raise ValueError('MULTICHAIN_DISCOVERY_SITE_ANCHOR_REQUIRED')
            if candidate.get('source_query') != native_query['ahoj_query']:
                raise ValueError('DISCOVERY_QUERY_SITE_IDENTITY_CHANGED')
            match = re.fullmatch(r'([0-9A-Za-z]{4})_(.+)', candidate['apo_id'])
            if not match:
                raise ValueError('CANDIDATE_ID_NOT_PARSEABLE')
            pdb, chain = match.group(1).lower(), match.group(2)
            if pdb == row['pdb_id'].lower():
                raise ValueError('NOT_INDEPENDENT_EXPERIMENTAL_ENTRY')
            path = out / 'raw_apo' / (pdb + '.cif')
            download('https://files.rcsb.org/download/' + pdb.upper() + '.cif', path)
            entry = val._load_entry(path, pdb)
            atoms, _ = val.resolve_chain_rows(entry, chain, namespace=candidate.get('chain_namespace', 'author'))
            atoms = [a for a in atoms if a['is_protein']]
            labels = {a['label_chain'] for a in atoms}
            if len(labels) != 1 or not val.evaluate_chain_precheck(method_names=entry['methods'], atom_rows=atoms)['raw_chain_precheck_pass']:
                raise ValueError('APO_ANCHOR_EXPERIMENTAL_IDENTITY_REVIEW')
            source_label = next(iter(labels))
            if rcsb:
                evidence = candidate['metadata']
                query = evidence['native_query']
                if (query['source_query'] != native_query['ahoj_query'] or
                    query['source_author_chain'] != native_query['source_author_chain'] or
                    evidence['candidate_label_chain'] != source_label or
                    not {atom['entity_id'] for atom in atoms} <= set(evidence['candidate_entity_ids'])):
                    raise ValueError('RCSB_ENTITY_NATIVE_ANCHOR_EVIDENCE_DISAGREES')
            native = gemmi.read_structure(str(path))
            for assembly in native.assemblies:
                pairdir = folder / f'{pdb}_{chain}_assembly_{assembly.name}'
                pairdir.mkdir(parents=True, exist_ok=False)
                try:
                    expanded_path = pairdir / 'apo_assembly.cif'
                    provenance = write_assembly(path, assembly.name, expanded_path)
                    verify_assembly_source(expanded_path, provenance)
                    expanded = gemmi.read_structure(str(expanded_path))
                    expanded_entry = val._load_entry(expanded_path, pdb)
                    allchains = defaultdict(list)
                    for atom in expanded_entry['atom_rows']:
                        if atom['is_protein']:
                            allchains[atom['label_chain']].append(atom)
                    chains = {k: val._protein_residues(v) for k, v in allchains.items()}
                    anchors = [a for a in chains if provenance['copies'][a]['source_label_chain'] == source_label
                        and np.allclose(provenance['copies'][a]['rotation'], np.eye(3))
                        and np.allclose(provenance['copies'][a]['translation'], 0)]
                    if len(anchors) != 1:
                        raise ValueError('APO_ASSEMBLY_IDENTITY_ANCHOR_NOT_UNIQUE')
                    alignments, options = {}, defaultdict(list)
                    for h in holo['chains']:
                        for a in chains:
                            pairs, meta = reliable_pairs(chains[a], holo['chains'][h])
                            if meta['apo_coverage'] >= .8 and meta['holo_coverage'] >= .8:
                                alignments[h, a] = (pairs, meta); options[h].append(a)
                        options.setdefault(h, [])
                    mapping = unique_assignment(options, anchor_h, anchors[0])
                    if not contact_connected({a: chains[a] for a in mapping.values()}):
                        raise ValueError('APO_CHAIN_GROUP_NOT_CONTACT_CONNECTED')
                    comparisons, authoritative, pocket = {}, [], []
                    for h, a in mapping.items():
                        pairs, meta = alignments[h, a]
                        reliable = {tuple(holo['chains'][h][j]['key']): tuple(chains[a][i]['key']) for i, j in pairs
                                    if 'CA' in chains[a][i]['atoms'] and 'CA' in holo['chains'][h][j]['atoms']}
                        authoritative += [(residue_id(ak), residue_id(hk)) for hk, ak in reliable.items()]
                        comparison = val.compare_holo_chain(chains[a], holo['chains'][h], holo['ligand_xyz'], [],
                            resolve_pocket_ambiguity=True, return_transform=True)
                        for pair in comparison['pocket_residue_mapping']:
                            # Mask uncertain/mutated residues, even if a first
                            # alignment happens to put them into correspondence.
                            pair['apo_key'] = reliable.get(tuple(pair['holo_key']))
                            pocket.append(pair)
                        comparisons[h] = dict(sequence=meta, structural_comparison=comparison)
                    mapped_xyz = [xyz for p in pocket if p['apo_key'] is not None
                        for r in chains[p['apo_key'][0]] if tuple(r['key']) == tuple(p['apo_key']) for xyz in r['atoms'].values()]
                    if not mapped_xyz:
                        raise ValueError('NO_RELIABLE_APO_POCKET')
                    if sum(p['apo_key'] is not None for p in pocket)/max(1,len(pocket)) < .8:
                        raise ValueError('RELIABLE_POCKET_MAPPING_UNDER_EXISTING_80_PERCENT_CONTRACT')
                    site = cKDTree(mapped_xyz)
                    omissions = []
                    for c in expanded[0]:
                        for r in c:
                            if (r.subchain in mapping.values() and gemmi.find_tabulated_residue(r.name).is_amino_acid()) or r.name in {'HOH', 'WAT', 'DOD'}:
                                continue
                            heavy = [list(at.pos) for at in r if at.element.name not in {'H', 'D'}]
                            if not heavy or float(site.query(heavy)[0].min()) > 4.:
                                continue
                            source = provenance['copies'][r.subchain]
                            original = [(nc, nr) for nc in native[0] for nr in nc
                                if nr.subchain == source['source_label_chain'] and nr.seqid == r.seqid]
                            if len(original) == 1 and can_omit_train_additive(r.name, relaxed=True, connected=connected_residue(native, *original[0])):
                                omissions.append(dict(ccd=r.name, source=source, seqid=str(r.seqid))); continue
                            raise ValueError('APO_MAPPED_SITE_COMPONENT_REVIEW:' + r.name)
                    selected = protein_only(expanded)
                    for c in selected[0]:
                        for index in range(len(c)-1, -1, -1):
                            if c[index].subchain not in mapping.values():
                                del c[index]
                    for index in range(len(selected[0])-1, -1, -1):
                        if not len(selected[0][index]):
                            del selected[0][index]
                    selected.make_mmcif_document().write_file(str(pairdir / 'apo_protein.cif'))
                    shutil.copy2(folder / 'holo_protein.cif', pairdir / 'holo_protein.cif')
                    shutil.copy2(folder / 'holo_ligand.sdf', pairdir / 'holo_ligand.sdf')
                    identifier = row['case_id'] + '__' + candidate['apo_id'] + '_assembly_' + assembly.name
                    write_json(pairdir / 'pair.json', dict(candidate_id=identifier, chain_mapping=mapping,
                        authoritative_target_residue_pairs=authoritative,
                        scope='RNP train-only native assembly, reliable identity-only targets',
                        source_apo=str(path), source_holo=row['receptor_path'], apo_link=candidate,
                        assembly_source=provenance, holo_identity=holo_evidence, comparisons=comparisons,
                        omitted_apo_additives=omissions, chemistry=chemistry))
                    sample = out / 'prepared/samples' / identifier
                    conversion = prepare_pair(pairdir, sample)
                    result = dict(case_id=row['case_id'], apo_id=candidate['apo_id'], status='PREPARED_NOT_PT',
                        sample_dir=str(sample), conversion=conversion, comparison=dict(pocket_residue_mapping=pocket),
                        chain_mapping=mapping, comparisons=comparisons, chemistry=chemistry,
                        assembly_source=provenance, holo_identity=holo_evidence, omitted_apo_additives=omissions,
                        training_only=True, automatic_training_weight=None, rmsd_ceiling=None,
                        partial_targets='existing_validity_masks; no mutated/ambiguous residue target',
                        previous_candidate_reviews=reviews)
                    write_json(sample / 'rnp_provenance.json', result)
                    result['bridge_readback'] = verify_prepared_pocket_mapping(sample)
                    result['input_frame_check'] = require_apo_input_frames(sample)
                    write_json(sample / 'rnp_provenance.json', result)
                    return result
                except Exception as exc:
                    reviews.append(dict(apo_id=candidate['apo_id'], assembly=assembly.name, error=f'{type(exc).__name__}:{exc}'))
                    write_json(folder / 'candidate_reviews.json', reviews)
                    if sample is not None and sample.exists():
                        failed = out / 'failed_prepared' / sample.name
                        failed.parent.mkdir(exist_ok=True); sample.rename(failed)
                    sample = None
        except Exception as exc:
            reviews.append(dict(apo_id=candidate['apo_id'], error=f'{type(exc).__name__}:{exc}'))
            write_json(folder / 'candidate_reviews.json', reviews)
    return dict(case_id=row['case_id'], status='CANDIDATES_REVIEW_NOT_PREPARED', candidate_reviews=reviews,
        candidate_count=len(candidates), attempted_candidates=len(ordered),
        unattempted_candidates=len(candidates)-len(ordered))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--case-id', action='append', default=[])
    p.add_argument('--candidate-manifest', type=Path, help='Additional explicit discovery ledger; no source relabeling')
    p.add_argument('--allow-rcsb-entity-candidates', action='store_true',
                   help='Explicit RCSB native-anchor discovery route; site/assembly QA unchanged')
    p.add_argument('--max-targets', type=int, default=4, help='0 means all selected targets; default is bounded pilot')
    p.add_argument('--max-candidates',type=int,default=0,help='Explicit smoke limit only; 0 means no candidate truncation')
    args = p.parse_args()
    if args.max_targets < 0 or args.max_candidates < 0:
        p.error('max-targets/max-candidates must be nonnegative')
    old = args.task / 'full_20261004_223655'
    dispositions = read_rows(old / 'all_targets_disposition.jsonl')
    selected = {r['case_id'] for r in dispositions if 'MULTICHAIN_PILOT_DEFERRED' in (r.get('error') or '')}
    if args.case_id:
        selected = set(args.case_id)
    accepted = {r['case_id'] for r in dispositions if r['status'] == 'VERIFIED_PT'}
    if selected & accepted:
        raise ValueError('EXISTING_VERIFIED_PT_TARGET_SELECTED')
    candidates = defaultdict(dict)
    for ledger in (old / 'reused_query_records.jsonl', args.task / 'continuation_20261004_222329/ahoj_retry/query_status.jsonl', old / 'ahoj_all/query_status.jsonl'):
        for record in read_rows(ledger):
            if set(record['case_ids']) & selected:
                found, _ = ahoj_candidates([record])
                for c in found:
                    if c['case_id'] in selected:
                        candidates[c['case_id']].setdefault(c['apo_id'], c)
    queries = {r['case_id']: r for r in read_rows(old / 'native_queries.jsonl')}
    if args.candidate_manifest:
        for c in read_rows(args.candidate_manifest):
            if c['case_id'] in selected:
                candidates[c['case_id']].setdefault(c['apo_id'], c)
    targets = [r for r in read_rows(args.task / 'preparation_v2/targets.jsonl') if r['case_id'] in selected]
    targets.sort(key=lambda r: r['case_id'])
    if args.max_targets:
        targets = targets[:args.max_targets]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'prepared/samples').mkdir(parents=True)
    write_json(args.output_dir / 'run_config.json', dict(args=vars(args), selected_n=len(targets), training=False,
        stage='native assembly + identity-only partial targets', old_verified_untouched=len(accepted),
        weights_changed=False, model_loss_schema_changed=False, rmsd_ceiling=None,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    results, ready = [], []
    with (args.output_dir / 'attempts.jsonl').open('w') as stream:
        for row in targets:
            try:
                result = attempt(row, list(candidates[row['case_id']].values()), queries[row['case_id']], args.output_dir,
                                 max_candidates=args.max_candidates, allow_rcsb_entity_candidates=args.allow_rcsb_entity_candidates)
            except Exception as exc:
                result = dict(case_id=row['case_id'], status='TARGET_REVIEW', error=f'{type(exc).__name__}:{exc}')
            results.append(result)
            if result['status'] == 'PREPARED_NOT_PT':
                ready.append(result)
            stream.write(json.dumps(result)+'\n'); stream.flush()
            write_json(args.output_dir / 'status.json', dict(status='PAIR_PILOT_RUNNING', attempted=len(results), prepared=len(ready), pt_count=0))
            print('[RNP_ASSEMBLY]', len(results), len(ready), row['case_id'], result['status'], result.get('error', ''), flush=True)
    write_jsonl(args.output_dir / 'selected.jsonl', ready)
    write_json(args.output_dir / 'status.json', dict(status='PILOT_PAIR_PREPARATION_COMPLETE', prepared=len(ready),
        attempted=len(results), target_status=dict(Counter(r['status'] for r in results)), pt_count=0, training=False))


if __name__ == '__main__':
    main()
