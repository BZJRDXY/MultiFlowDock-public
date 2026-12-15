"""Rebuild inputs from physical receptor/SDF files, then compare frozen Trunk to PT.

PT metadata locates the matched structures/protocol; PT tensors are opened only
AFTER raw prediction. This tests normalized receptor inputs, not full-PDB chain
selection, and never runs Dynamic or reconstructs training targets.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import torch
from evaluate_static_trunk_dynamic_init import (frozen_item, load_model, write_json,
    mask_metrics, distance_metrics, build_static_endpoint_labels,
    collate_strict_pt_v2, build_true_pocket_training_mask)
from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs
from static_trunk_v5_audit_utils import autocast_context
from multiflowdock.models.static_center import center_from_logits
from multiflowdock.raw_inference import prepare_raw_input
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.pt_builder import CanonicalConformerProtocol, _load_script_module, sha256_file


def ligand_semantics(a, b):
    """Diagnostics only: edge enumeration and provenance are not chemistry.

    Matching feature graphs does NOT prove stereochemical index correspondence.
    Do not use this diagnostic alone to unlock atom-indexed target scoring.
    """
    def edges(x):
        index, attr = x['lig_bond_edge_index'].cpu(), x['lig_bond_edge_attr'].cpu()
        if index.ndim != 2 or index.shape[0] != 2 or attr.shape[0] != index.shape[1]:
            raise ValueError('INVALID_BOND_FEATURE_SHAPE')
        return sorted((int(index[0,i]), int(index[1,i]), *attr[i].tolist())
                      for i in range(index.shape[1]))
    keys = ('fragment_id', 'root_atom', 'rotatable_bonds', 'group_offsets',
            'group_indices', 'dihedral_quads', 'parent_index', 'depth',
            'apply_order', 'axis_sign', 'action_valid_mask')
    actions = {k: difference(a.get('torsion_v2_'+k), b.get('torsion_v2_'+k))
               for k in keys if 'torsion_v2_'+k in a or 'torsion_v2_'+k in b}
    return dict(chemical_identity_equal=bool(a.get('ligand_identity_uid')) and
                a.get('ligand_identity_uid') == b.get('ligand_identity_uid'),
                per_index_atom_features=difference(a['lig_atom_feat'], b['lig_atom_feat']),
                paired_bond_multiset_equal=edges(a) == edges(b), action_tensors=actions,
                seed_internal_distances=difference(
                    torch.pdist(a['lig_atom_pos_seed'].double().cpu()),
                    torch.pdist(b['lig_atom_pos_seed'].double().cpu())),
                seed_internal_distance_caveat='Fixed index comparison; requires atom correspondence; no symmetry remapping',
                seed_metadata={k: difference(a.get(k), b.get(k)) for k in
                    ('canonical_seed_energy', 'canonical_seed_selected_conf_id',
                     'canonical_seed_force_field', 'canonical_seed_protocol_signature')})


def scoring_eligibility(inputs, reference, residues_match):
    identity = inputs.get('ligand_identity_uid')
    spatial = bool(residues_match and identity and identity == reference.get('ligand_identity_uid'))
    uid = inputs.get('ligand_atom_order_uid')
    return dict(spatial=spatial, atom_indexed=bool(spatial and uid and
                uid == reference.get('ligand_atom_order_uid')),
                atom_index_policy='Matching ordered UID proves correspondence; mismatch remains unproven, not disproven')


@torch.no_grad()
def score_prediction(output, target, device, *, atom_indexed):
    """Permutation-invariant location scoring, separately gated pair scoring.

    No q0 is made from reference PT seed: that would misrepresent raw inference.
    This function is called only after every input-only prediction has finished.
    """
    packed = collate_strict_pt_v2([target])
    batch = {k:v.to(device) if torch.is_tensor(v) else v for k,v in packed.inputs.items()}
    targets = {k:v.to(device) if torch.is_tensor(v) else v for k,v in packed.targets.items()}
    truth = build_true_pocket_training_mask(batch, targets)
    valid = torch.zeros_like(truth)
    valid[batch['prot_atom_res_index'][targets['target_prot_atom_valid'].bool()].long()] = True
    lig = targets['target_lig_atom_pos_holo_apo'][targets['target_lig_atom_valid'].bool()]
    if not lig.numel() or not torch.isfinite(lig).all():
        raise ValueError('INVALID_LIGAND_ENDPOINT')
    res = batch['prot_res_pos']
    broad = output.broad_res_mask.bool()
    if not broad.any():
        raise ValueError('EMPTY_PREDICTED_POCKET')
    sparse = torch.zeros_like(broad)
    sparse[output.edge_res_index.long()] = True
    def measure(center):
        if not torch.isfinite(center).all():
            raise ValueError('NONFINITE_CENTER')
        return dict(centroid_a=float((center-lig.mean(0)).norm()),
                    nearest_atom_a=float((lig-center).norm(dim=-1).min()))
    learned = center_from_logits(output.center_logits_res.float(), res, batch['res_batch'], 1)[0]
    result = dict(learned_center=measure(learned), broad_center=measure(res[broad].mean(0)),
                  allres_center=measure(res.mean(0)),
                  oracle_gt8_center=measure(res[truth].mean(0)) if truth.any() else None,
                  broad=mask_metrics(broad, truth, valid), sparse=mask_metrics(sparse, truth, valid))
    if atom_indexed:
        endpoint = build_static_endpoint_labels(prepare_batch(frozen_item(target), device), device=device)
        if endpoint is None or not endpoint.valid:
            raise ValueError('STATIC_ENDPOINT_UNAVAILABLE')
        result['distance'] = {}
        for name, prefix in [('global','global'), ('pairformer','pairformer'), ('final_broad','final_broad')]:
            result['distance'][name] = distance_metrics(getattr(output,prefix+'_distance_logits'),
                getattr(output,prefix+'_edge_lig_index'), getattr(output,prefix+'_edge_res_index'),
                endpoint, output.global_distance_bin_centers.float())
        result['distance']['sparse'] = distance_metrics(output.selected_global_distance_logits,
            output.edge_lig_index, output.edge_res_index, endpoint, output.global_distance_bin_centers.float())
    else:
        result['distance_unavailable'] = 'Atom-index correspondence not established; UID mismatch alone is not proof of wrong order'
    return result


def sdf_isomeric_smiles(path):
    from rdkit import Chem
    from multiflowdock.data_v2.aidocking import read_admitted_ligand_identity
    molecule, _ = read_admitted_ligand_identity(Path(path))
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def compare_smiles_sdf(raw, sdf, raw_out, sdf_out, raw_kwargs, sdf_kwargs, device):
    def center(out, sample):
        pos = sample.inputs['prot_res_pos'].to(device)
        return center_from_logits(out.center_logits_res.float(), pos,
            torch.zeros(len(pos), device=device, dtype=torch.long), 1)[0]
    rc, sc = center(raw_out, raw.sample), center(sdf_out, sdf.sample)
    if not torch.isfinite(rc).all() or not torch.isfinite(sc).all():
        raise ValueError('NONFINITE_SMILES_SDF_CENTER')
    result = dict(center_delta_a=float((rc-sc).norm()),
        broad_equal=torch.equal(raw_out.broad_res_mask, sdf_out.broad_res_mask),
        broad_disagreement_n=int((raw_out.broad_res_mask != sdf_out.broad_res_mask).sum()),
        identity_differences={k:difference(raw.sample.inputs[k], sdf.sample.inputs[k]) for k in (
            'ligand_identity_uid', 'ligand_atom_order_uid', 'lig_atom_pos_seed',
            'torsion_v2_topology_uid')},
        input_differences={k:difference(raw_kwargs.get(k), sdf_kwargs.get(k))
            for k in sorted(set(raw_kwargs) | set(sdf_kwargs))},
        center_logits=difference(raw_out.center_logits_res, sdf_out.center_logits_res))
    result['distogram_differences'] = {}
    result['ligand_semantics'] = ligand_semantics(raw.sample.inputs, sdf.sample.inputs)
    for prefix in ('global', 'pairformer', 'final_broad'):
        if not scoring_eligibility(raw.sample.inputs, sdf.sample.inputs, True)['atom_indexed']:
            result['distogram_differences'][prefix] = {'equal': False, 'reason': 'atom_correspondence_unproven'}
            continue
        same = all(difference(getattr(raw_out, prefix+s), getattr(sdf_out, prefix+s))['equal']
                   for s in ('_edge_lig_index', '_edge_res_index'))
        result['distogram_differences'][prefix] = difference(
            getattr(raw_out, prefix+'_distance_logits'), getattr(sdf_out, prefix+'_distance_logits')) if same else {
                'equal':False, 'reason':'different_pair_indices'}
    return result


def difference(a, b):
    if torch.is_tensor(a) != torch.is_tensor(b):
        return {'equal': False, 'reason': 'type'}
    if torch.is_tensor(a) and torch.is_tensor(b):
        result = {'raw_shape': list(a.shape), 'pt_shape': list(b.shape),
                  'raw_dtype': str(a.dtype), 'pt_dtype': str(b.dtype)}
        if a.shape != b.shape:
            return dict(result, equal=False, reason='shape')
        result['equal'] = bool(a.dtype == b.dtype and torch.equal(a, b))
        if a.numel():
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                return dict(result, equal=False, reason='nonfinite')
            delta = (a.double() - b.double()).abs()
            result.update(max_abs=float(delta.max()), mean_abs=float(delta.mean()))
        return result
    return {'equal': a == b}


def residue_order_matches(raw, pt, inverse):
    ids = [inverse[x.split(':', 1)[0]] + ':' + x.split(':', 1)[1]
           for x in raw.inputs['prot_res_ids']]
    return (ids == list(pt.inputs['prot_res_ids']) and
            raw.inputs['prot_res_pos'].shape == pt.inputs['prot_res_pos'].shape and
            torch.equal(raw.inputs['prot_res_pos'], pt.inputs['prot_res_pos']))


def source_rows(specs):
    rows = []
    for source in specs['sources']:
        root = Path(source['root'])
        manifest = json.loads((root / 'root_manifest.json').read_text(encoding='utf-8'))
        if len(manifest['samples']) != source['count']:
            raise ValueError('SOURCE_COUNT_CHANGED')
        for i, sample in enumerate(manifest['samples']):
            directory = Path(manifest['aidocking_root']) / 'samples' / sample['sample_directory']
            rows.append(dict(source=source['source'], index=i, sample_id=sample['raw_sample_id'],
                sample_uid=sample['sample_uid'], root=str(root), protein=str(directory / 'input/apo.pdb'),
                ligand=str(directory / 'input/ligand_identity.sdf'),
                protocol=manifest['root_protocol_bundle']))
    if len(rows) != specs['total']:
        raise ValueError('TOTAL_COUNT_CHANGED')
    return rows


def stats(values):
    if not values:
        return {'n': 0}
    x = torch.tensor(values, dtype=torch.float64)
    return dict(n=len(values), mean=float(x.mean()), median=float(x.quantile(.5)),
                p90=float(x.quantile(.9)), max=float(x.max()))


def merge(output, rows, smiles_comparison=False):
    results = []
    for i in range(len(rows)):
        path = output / 'results' / f'{i:06d}.json'
        results.append(json.loads(path.read_text(encoding='utf-8')) if path.exists()
                       else dict(status='MISSING', sample_id=rows[i]['sample_id'], source=rows[i]['source']))
    success = [r for r in results if r['status'] == 'SUCCESS']
    summary = dict(expected_n=len(rows), completed_n=len(results)-sum(r['status']=='MISSING' for r in results),
        compared_n=len(success), failed_n=len(results)-len(success),
        complete=len(success)==len(rows), scope='normalized apo PDB + identity SDF; raw forward before PT load',
        center_delta_a=stats([r['center_delta_a'] for r in success]),
        broad_identical_n=sum(r.get('broad_equal', False) for r in success),
        residue_order_matched_n=sum(r['residue_order_matched'] for r in success),
        forward_inputs_exact_n=sum(all(d['equal'] for d in r['input_differences'].values()) for r in success))
    summary['by_source'] = {}
    for name in sorted({r['source'] for r in rows}):
        selected = [r for r in success if r['source'] == name]
        summary['by_source'][name] = dict(compared_n=len(selected),
            center_delta_a=stats([r['center_delta_a'] for r in selected]))
    summary['scoring'] = {kind: {
        'center_to_centroid_a': stats([r[kind]['learned_center']['centroid_a'] for r in success if kind in r]),
        'broad_recall': stats([r[kind]['broad']['recall'] for r in success if kind in r and r[kind]['broad']['recall'] is not None])
        } for kind in (('raw_metrics', 'sdf_metrics', 'pt_metrics') if smiles_comparison else ('raw_metrics', 'pt_metrics'))}
    for kind, values in summary['scoring'].items():
        values['distance_scored_n'] = sum('distance' in r.get(kind, {}) for r in success)
        values['spatial_scored_n'] = sum(kind in r for r in success)
        values['spatial_unscored_n'] = len(success) - values['spatial_scored_n']
        values['center_to_nearest_atom_a'] = stats([r[kind]['learned_center']['nearest_atom_a']
            for r in success if kind in r])
        values['center_centroid_le_a'] = {str(cut): sum(r[kind]['learned_center']['centroid_a'] <= cut
            for r in success if kind in r) for cut in (4,6,8)}
    if smiles_comparison:
        compared = [r['smiles_vs_sdf'] for r in success if 'smiles_vs_sdf' in r]
        summary['scope'] = 'same normalized apo; isomeric SMILES versus source identity SDF; PT reference'
        summary['raw_metrics_meaning'] = 'SMILES input'
        summary['smiles_vs_sdf'] = dict(compared_n=len(compared),
            center_delta_a=stats([r['center_delta_a'] for r in compared]),
            broad_identical_n=sum(r['broad_equal'] for r in compared),
            identity_and_seed_exact_n=sum(all(d['equal'] for d in r['identity_differences'].values()) for r in compared),
            forward_inputs_exact_n=sum(all(d['equal'] for d in r['input_differences'].values()) for r in compared))
    summary['largest_center_differences'] = [dict(source=r['source'], sample_id=r['sample_id'],
        center_delta_a=r['center_delta_a']) for r in sorted(success, key=lambda r:r['center_delta_a'], reverse=True)[:20]]
    write_json(output / 'summary.json', summary)
    write_json(output / 'failures.json', [r for r in results if r['status'] != 'SUCCESS'])
    print(json.dumps(summary, indent=2), flush=True)
    return summary['complete']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--esm-model', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--merge', action='store_true')
    p.add_argument('--limit', type=int, default=0, help='first N rows in existing source/manifest order; 0=all')
    p.add_argument('--compare-smiles', action='store_true')
    a = p.parse_args()
    if not 0 <= a.rank < a.world_size:
        p.error('invalid shard')
    if a.limit < 0:
        p.error('limit must be nonnegative')
    specs = json.loads(a.sources.read_text(encoding='utf-8'))
    rows = source_rows(specs)
    if a.limit:
        rows = rows[:a.limit]
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return 0 if merge(a.output_dir, rows, a.compare_smiles) else 1
    config = dict(checkpoint=str(a.checkpoint.resolve()), checkpoint_mtime=a.checkpoint.stat().st_mtime_ns,
                  sources=specs, esm_model=str(a.esm_model.resolve()), seed=20260918,
                  limit=a.limit, compare_smiles=a.compare_smiles, world_size=a.world_size,
                  scoring_revision='spatial_separate_from_atom_index_v2')
    cp = a.output_dir / f'rank_{a.rank}_config.json'
    if cp.exists() and json.loads(cp.read_text(encoding='utf-8')) != config:
        raise ValueError('RESUME_CONFIGURATION_CHANGED')
    write_json(cp, config)
    device = torch.device('cuda:0')
    torch.manual_seed(config['seed'])
    module = _load_script_module('raw_parity_esm', 'build_protein_esmembedding_sidecar_v2.py')
    esm_hash = sha256_file(a.esm_model)
    esm_protocol = rows[0]['protocol']['protein_esm_input']
    for row in rows:
        if row['protocol']['protein_esm_input'] != esm_protocol:
            raise ValueError('MIXED_ESM_PROTOCOLS_NOT_SUPPORTED')
    if esm_protocol['model_sha256'] != esm_hash or esm_protocol['output_dtype'] != 'fp16' or esm_protocol['backend'] != 'esm2':
        raise ValueError('ESM_PROTOCOL_MISMATCH')
    embedder = module.ESM2Embedder(model_path=str(a.esm_model), device=str(device),
        **{k:esm_protocol[k] for k in ('layer','model_dtype','chunk_len','overlap')})
    model = cfg = None
    loaders = {}
    (a.output_dir / 'results').mkdir(exist_ok=True)
    for n, row in enumerate(rows):
        if n % a.world_size != a.rank:
            continue
        path = a.output_dir / 'results' / f'{n:06d}.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))['status'] == 'SUCCESS':
            continue
        result = {k:row[k] for k in ('source','index','sample_id','sample_uid','protein','ligand')}
        stage = 'RAW_INPUT'
        started = time.monotonic()
        try:
            print(f'[RAW_START] {n+1}/{len(rows)} {row["source"]}:{row["sample_id"]}', flush=True)
            ligand_args = {'ligand_sdf': Path(row['ligand'])}
            if a.compare_smiles:
                result['isomeric_smiles'] = sdf_isomeric_smiles(row['ligand'])
                ligand_args = {'smiles': result['isomeric_smiles']}
            raw = prepare_raw_input(Path(row['protein']), a.output_dir / 'work' / f'{n:06d}_{time.time_ns()}',
                **ligand_args, esm_embedder=embedder, esm_model_sha256=esm_hash,
                conformer_protocol=CanonicalConformerProtocol(**row['protocol']['canonical_conformer']))
            stage = 'CHECKPOINT'
            item = frozen_item(raw.sample)
            if model is None:
                model, cfg = load_model(a.checkpoint, device, item)
            raw_kwargs = static_kwargs(prepare_batch(item, device), device, cfg)
            stage = 'RAW_FORWARD'
            with torch.no_grad(), autocast_context(device):
                raw_out = model(**raw_kwargs)
            if a.compare_smiles:
                stage = 'SDF_REFERENCE'
                sdf = prepare_raw_input(Path(row['protein']), a.output_dir/'work'/f'{n:06d}_sdf_{time.time_ns()}',
                    ligand_sdf=Path(row['ligand']), esm_embedder=embedder, esm_model_sha256=esm_hash,
                    conformer_protocol=CanonicalConformerProtocol(**row['protocol']['canonical_conformer']))
                sdf_kwargs = static_kwargs(prepare_batch(frozen_item(sdf.sample), device), device, cfg)
                with torch.no_grad(), autocast_context(device):
                    sdf_out = model(**sdf_kwargs)
                result['smiles_vs_sdf'] = compare_smiles_sdf(raw, sdf, raw_out, sdf_out, raw_kwargs, sdf_kwargs, device)
            # Only now open stored PT input tensors; no PT-derived feature or
            # target has been passed to the raw-file prediction above.
            stage = 'PT_REFERENCE'
            if row['root'] not in loaders:
                loaders[row['root']] = (StrictPTV2Loader(row['root'], profile=BuildProfile.INPUT_ONLY),
                    StrictPTV2Loader(row['root'], profile=BuildProfile.GENERATOR_TRAINING))
            il, tl = loaders[row['root']]
            pt = il.load_index(row['index'])
            pt_kwargs = static_kwargs(prepare_batch(frozen_item(pt), device), device, cfg)
            with torch.no_grad(), autocast_context(device):
                pt_out = model(**pt_kwargs)
            stage = 'COMPARISON'
            result['input_differences'] = {k:difference(raw_kwargs.get(k), pt_kwargs.get(k))
                for k in sorted(set(raw_kwargs) | set(pt_kwargs))}
            aligned = residue_order_matches(raw.sample, pt, raw.normalized_to_original_chain)
            result['residue_order_matched'] = aligned
            result['ligand_semantics_vs_pt'] = ligand_semantics(raw.sample.inputs, pt.inputs)
            def center(out, sample):
                pos = sample.inputs['prot_res_pos'].to(device)
                return center_from_logits(out.center_logits_res.float(), pos,
                    torch.zeros(len(pos), device=device, dtype=torch.long), 1)[0]
            rc, pc = center(raw_out, raw.sample), center(pt_out, pt)
            if not torch.isfinite(rc).all() or not torch.isfinite(pc).all():
                raise ValueError('NONFINITE_PREDICTED_CENTER')
            result.update(center_delta_a=float((rc-pc).norm()), raw_center=rc.tolist(), pt_center=pc.tolist())
            if aligned:
                result['broad_equal'] = torch.equal(raw_out.broad_res_mask, pt_out.broad_res_mask)
                result['broad_disagreement_n'] = int((raw_out.broad_res_mask != pt_out.broad_res_mask).sum())
                result['center_logits'] = difference(raw_out.center_logits_res, pt_out.center_logits_res)
                result['distogram_differences'] = {}
                for name, prefix in [('global', 'global'), ('pairformer', 'pairformer'), ('final_broad', 'final_broad')]:
                    if not scoring_eligibility(raw.sample.inputs, pt.inputs, aligned)['atom_indexed']:
                        result['distogram_differences'][name] = {'equal': False, 'reason': 'atom_correspondence_unproven'}
                        continue
                    indices_match = all(difference(getattr(raw_out, prefix+suffix), getattr(pt_out, prefix+suffix))['equal']
                        for suffix in ('_edge_lig_index', '_edge_res_index'))
                    result['distogram_differences'][name] = (difference(
                        getattr(raw_out, prefix+'_distance_logits'), getattr(pt_out, prefix+'_distance_logits'))
                        if indices_match else {'equal': False, 'reason': 'different_pair_indices'})
            stage = 'TARGET_SCORING_AFTER_PREDICTION'
            target = tl.load_index(row['index'])
            result['pt_metrics'] = score_prediction(pt_out, target, device, atom_indexed=True)
            predictions = [('raw_metrics', raw, raw_out, aligned)]
            if a.compare_smiles:
                predictions.append(('sdf_metrics', sdf, sdf_out,
                    residue_order_matches(sdf.sample, pt, sdf.normalized_to_original_chain)))
            result['scoring_eligibility'] = {}
            for name, prepared, output, residues_match in predictions:
                eligibility = scoring_eligibility(prepared.sample.inputs, pt.inputs, residues_match)
                result['scoring_eligibility'][name] = eligibility
                if eligibility['spatial']:
                    result[name] = score_prediction(output, target, device,
                        atom_indexed=eligibility['atom_indexed'])
            result['status'] = 'SUCCESS'
        except Exception as exc:
            traceback.print_exc()
            result.update(status='FAILED', failure_stage=stage, error=f'{type(exc).__name__}: {exc}')
            if stage == 'CHECKPOINT':
                write_json(path, result)
                raise
        result['elapsed_sec'] = time.monotonic() - started
        write_json(path, result)
        print(f'[RAW_COMPARE] {n+1}/{len(rows)} {row["sample_id"]} {result["status"]} center_delta={result.get("center_delta_a")}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
