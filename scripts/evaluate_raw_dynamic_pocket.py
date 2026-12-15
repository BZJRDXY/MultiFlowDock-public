"""Matched SDF/SMILES Dynamic experiment with an explicitly oracle PT pocket.

Raw inputs are rebuilt independently. PT is only a correspondence check, pocket
definition and scoring reference, never a source of ligand seed/model features.
One GPU, no distributed collectives. Candidate JSON is the resume boundary.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import torch
from rdkit import Chem
from evaluate_raw_trunk_parity import source_rows, sdf_isomeric_smiles, residue_order_matches
from evaluate_static_trunk_dynamic_init import write_json
from infer_raw_complex import load_dynamic
from train_dynamic_v2 import _activate_upstream, _move
from multiflowdock.raw_inference import prepare_raw_input, resolve_input_protocol, write_prediction
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.pt_builder import _load_script_module, sha256_file
from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask
from multiflowdock.dynamic_v2.rollout import rollout_dynamic_v2


def atom_maps(query, reference, cap=4096):
    """All stereo-preserving full graph maps: raw index -> SDF reference index."""
    if (query.GetNumAtoms() != reference.GetNumAtoms() or
            query.GetNumBonds() != reference.GetNumBonds() or
            Chem.MolToSmiles(query, isomericSmiles=True) !=
            Chem.MolToSmiles(reference, isomericSmiles=True)):
        raise ValueError('LIGAND_CHEMICAL_IDENTITY_MISMATCH')
    matches = reference.GetSubstructMatches(query, useChirality=True,
                                            uniquify=False, maxMatches=cap + 1)
    if not matches or len(matches) > cap:
        raise ValueError('LIGAND_MAPPING_EMPTY_OR_CAP_EXCEEDED')
    return matches


def symmetry_rmsd(pred, target, valid, maps):
    """Fixed receptor frame, no rigid fit; minimum over chemical automorphisms."""
    values = []
    for mapping in maps:
        index = torch.tensor(mapping, device=pred.device, dtype=torch.long)
        mask = valid[index].bool()
        if not mask.any():
            raise ValueError('NO_VALID_LIGAND_ATOMS')
        values.append(((pred[mask] - target[index][mask]).square().sum(-1).mean()).sqrt())
    result = torch.stack(values).min()
    if not torch.isfinite(result):
        raise ValueError('NONFINITE_LIGAND_SCORE')
    return float(result)


def verify_protein(raw, reference):
    if not residue_order_matches(raw.sample, reference, raw.normalized_to_original_chain):
        raise ValueError('RAW_PT_RESIDUE_ORDER_OR_FRAME_MISMATCH')
    a = raw.sample.artifacts['protein_atom_input']
    b = reference.artifacts['protein_atom_input']
    for key in ('prot_atom_name', 'prot_atom_resseq', 'prot_atom_icode', 'prot_atom_element'):
        if list(a[key]) != list(b[key]):
            raise ValueError('RAW_PT_PROTEIN_ATOM_ORDER_MISMATCH:' + key)
    if [raw.normalized_to_original_chain[str(c)] for c in a['prot_atom_chain']] != list(b['prot_atom_chain']):
        raise ValueError('RAW_PT_ATOM_CHAIN_MISMATCH')
    for key in ('prot_atom_pos_apo', 'prot_atom_res_index'):
        if not torch.equal(raw.sample.inputs[key], reference.inputs[key]):
            raise ValueError('RAW_PT_PROTEIN_MISMATCH:' + key)


def summarize(output, count, candidates):
    result = {'expected_candidates': count * candidates * 2, 'modes': {}}
    total = 0
    for mode in ('sdf', 'smiles'):
        rows = []
        best = []
        for i in range(count):
            current = []
            for k in range(candidates):
                p = output / f'sample_{i:03d}' / mode / f'candidate_{k:03d}' / 'result.json'
                if p.exists():
                    current.append(json.loads(p.read_text(encoding='utf-8')))
            rows.extend(current)
            if len(current) == candidates:
                winner = min(current, key=lambda r: r['ligand_holo_symmetry_rmsd_a'])
                best.append(winner)
        total += len(rows)
        result['modes'][mode] = {'completed_candidates': len(rows),
            'complete_samples': len(best), 'best_of_k_oracle': best,
            'ligand_symmetry_rmsd_mean_a': sum(r['ligand_holo_symmetry_rmsd_a'] for r in rows)/len(rows) if rows else None}
    result.update(completed_candidates=total, complete=total == count*candidates*2,
                  interpretation='Oracle pocket; best-of-K uses target and is not confidence selection')
    write_json(output / 'summary.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'dynamic-checkpoint', 'esm-model', 'equiformer-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--limit', type=int, default=5)
    p.add_argument('--start-index', type=int, default=0,
                   help='zero-based offset in the shared source order; also used for candidate seeds')
    p.add_argument('--candidates', type=int, default=30)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=20260908)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if min(args.limit, args.candidates, args.steps) < 1 or args.start_index < 0:
        p.error('limit/candidates/steps must be positive')
    rows = source_rows(json.loads(args.sources.read_text(encoding='utf-8')))[args.start_index:args.start_index+args.limit]
    if len(rows) != args.limit:
        raise ValueError('INSUFFICIENT_SOURCE_SAMPLES')
    config = {k: str(v.resolve()) if isinstance(v, Path) else v
              for k, v in vars(args).items() if k != 'resume'}
    config['samples'] = rows
    if args.resume:
        if json.loads((args.output/'run_config.json').read_text(encoding='utf-8')) != config:
            raise ValueError('RESUME_CONFIG_CHANGED')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output/'run_config.json', config)
    _activate_upstream(args.equiformer_root)
    device = torch.device(args.device)
    esm_hash = sha256_file(args.esm_model)
    module = _load_script_module('raw_dynamic_esm', 'build_protein_esmembedding_sidecar_v2.py')
    prepared = []
    preparation_root = Path(tempfile.mkdtemp(prefix='raw_inputs_', dir=args.output))
    embedder = None
    esm_options = None
    # Finish ESM first, then release its GPU memory before loading Dynamic.
    for i, row in enumerate(rows):
        resolved = resolve_input_protocol(Path(row['root'])/'root_manifest.json', esm_model_sha256=esm_hash)
        options = {k: resolved.esm_protocol[k] for k in ('layer','model_dtype','chunk_len','overlap')
                   if k in resolved.esm_protocol}
        if embedder is None or options != esm_options:
            del embedder
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            embedder = module.ESM2Embedder(model_path=str(args.esm_model), device=str(device), **options)
            esm_options = options
        pair = {}
        for mode in ('sdf', 'smiles'):
            print(f'[PREPARE] {i+1}/{len(rows)} {row["sample_id"]} {mode}', flush=True)
            kwargs = {'ligand_sdf': Path(row['ligand'])} if mode == 'sdf' else {'smiles': sdf_isomeric_smiles(row['ligand'])}
            pair[mode] = prepare_raw_input(Path(row['protein']), preparation_root/f'sample_{i:03d}'/mode,
                esm_embedder=embedder, esm_model_sha256=esm_hash,
                conformer_protocol=resolved.conformer_protocol, protocol_report=resolved.report, **kwargs)
        prepared.append(pair)
    del embedder
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model = load_dynamic(args.dynamic_checkpoint, device)
    for i, (row, pair) in enumerate(zip(rows, prepared)):
        reference = StrictPTV2Loader(row['root'], profile='generator_training').load_index(row['index'])
        packed = collate_strict_pt_v2([reference])
        # Reference is not fed into the model; only the explicitly requested mask.
        pocket = build_true_pocket_training_mask(packed.inputs, packed.targets).to(device)
        target = _move(packed.targets, device)
        sdf = pair['sdf']
        if sdf.sample.inputs['ligand_atom_order_uid'] != reference.inputs['ligand_atom_order_uid']:
            raise ValueError('SDF_PT_ATOM_CORRESPONDENCE_UNPROVEN')
        for mode in ('sdf', 'smiles'):
            raw = pair[mode]
            verify_protein(raw, reference)
            maps = atom_maps(raw.seed_mol, sdf.seed_mol)
            batch = _move(collate_strict_pt_v2([raw.sample]).inputs, device)
            for k in range(args.candidates):
                directory = args.output/f'sample_{i:03d}'/mode/f'candidate_{k:03d}'
                if (directory/'result.json').exists():
                    continue
                seed = args.seed + 1009*(args.start_index+i) + 1000003*k
                torch.manual_seed(seed)
                if device.type == 'cuda':
                    torch.cuda.manual_seed_all(seed)
                state = rollout_dynamic_v2(model, batch, pocket, steps=args.steps,
                    generator=torch.Generator(device=device).manual_seed(seed), autocast_bf16=device.type == 'cuda')
                ligand = symmetry_rmsd(state.lig_atom_pos, target['target_lig_atom_pos_holo_apo'],
                                       target['target_lig_atom_valid'], maps)
                valid = target['target_prot_atom_valid'].bool()
                if not valid.any():
                    raise ValueError('NO_VALID_PROTEIN_ATOMS')
                protein = ((state.prot_atom_pos[valid]-target['target_prot_atom_pos_holo_aligned'][valid]).square().sum(-1).mean()).sqrt()
                if not torch.isfinite(protein):
                    raise ValueError('NONFINITE_PROTEIN_SCORE')
                directory.mkdir(parents=True, exist_ok=True)
                export_root = Path(tempfile.mkdtemp(prefix='export_', dir=directory))/'prediction'
                write_prediction(raw, state.prot_atom_pos, state.lig_atom_pos, export_root)
                write_json(directory/'result.json', dict(source=row['source'], sample_id=row['sample_id'],
                    sample_index=args.start_index+i, candidate_index=k, seed=seed, mode=mode, steps=args.steps,
                    ligand_holo_symmetry_rmsd_a=ligand, protein_holo_rmsd_a=float(protein),
                    pocket_residue_n=int(pocket.sum()), chemical_mapping_n=len(maps),
                    prediction_dir=str(export_root.relative_to(args.output))))
                print(f'[CANDIDATE] sample={i+1}/{len(rows)} {mode} {k+1}/{args.candidates} ligand={ligand:.4f}', flush=True)
        summarize(args.output, len(rows), args.candidates)
    print(json.dumps(summarize(args.output, len(rows), args.candidates), indent=2), flush=True)


if __name__ == '__main__':
    main()
