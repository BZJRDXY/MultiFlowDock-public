"""Raw PDB/mmCIF + ligand -> joint Dynamic predictions, without training PT."""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import sys

# Dynamic graph shapes vary across rollout steps.  Expandable segments keep
# the CUDA allocator from reserving a new large segment for each shape.  An
# operator-supplied allocator configuration always takes precedence.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from multiflowdock.raw_inference import (
    prepare_raw_input, resolve_input_protocol, supplied_pocket, write_prediction,
)
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.pt_builder import _load_script_module, sha256_file
from multiflowdock.dynamic_v2.contracts import DynamicV2Config
from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT
from multiflowdock.dynamic_v2.rollout import rollout_dynamic_v2
from train_dynamic_v2 import _activate_upstream, _move, PINNED_EQUIFORMER_V3_COMMIT


def load_dynamic(path, device):
    # Only load checkpoints supplied/trusted by the operator (torch pickle).
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('checkpoint_format') == DYNAMIC_V2_RECOVERY_FORMAT:
        contract = checkpoint['training_contract']
        config = contract['dynamic_config']
        commit = contract['equiformer_v3_upstream_commit']
    elif checkpoint.get('component') == 'dynamic_denoiser':
        config = checkpoint['cfg']
        commit = checkpoint['equiformer_v3_upstream_commit']
    else:
        raise ValueError('NOT_A_SUPPORTED_DYNAMIC_CHECKPOINT')
    if commit != PINNED_EQUIFORMER_V3_COMMIT:
        raise ValueError('DYNAMIC_UPSTREAM_MISMATCH')
    cfg = replace(DynamicV2Config(**config), activation_checkpointing=False)
    cfg.validate()
    if cfg.use_static_context:
        raise ValueError('THIS_ENTRY_SUPPORTS_STANDALONE_DYNAMIC_NOT_HIDDEN_STATIC_CONTEXT')
    from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
    model = DynamicV2Denoiser(cfg).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval()


def trunk_pocket(sample, batch, checkpoint, device):
    # Reuse the verified INPUT_ONLY Trunk checkpoint/packing adapter.
    from evaluate_static_trunk_dynamic_init import frozen_item, load_model
    from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs
    from static_trunk_v5_audit_utils import autocast_context
    from multiflowdock.models.static_center import center_from_logits
    item = frozen_item(sample)
    model, cfg = load_model(checkpoint, device, item)
    with torch.no_grad(), autocast_context(device):
        output = model(**static_kwargs(prepare_batch(item, device), device, cfg))
    mask = output.broad_res_mask.detach().bool()
    logits = getattr(output, 'center_logits_res', None)
    if logits is None:
        raise ValueError('TRUNK_CHECKPOINT_HAS_NO_CENTER_HEAD; supply an explicit pocket instead')
    if mask.shape != batch['res_batch'].shape or not mask.any():
        raise ValueError('INVALID_TRUNK_BROAD_MASK')
    center = center_from_logits(logits.float(), batch['prot_res_pos'], batch['res_batch'], 1)
    if not torch.isfinite(center).all():
        raise ValueError('NONFINITE_TRUNK_CENTER')
    return mask, center.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protein', type=Path, required=True)
    parser.add_argument('--model-index', type=int, default=0,
                        help='zero-based coordinate MODEL index; default 0 matches production first-model policy')
    parser.add_argument('--chain', action='append', dest='chains',
                        help='explicit receptor chain selector; repeat for multiple chains; default keeps all selected-model chains')
    parser.add_argument('--chain-namespace', choices=('auth','label'), default='auth',
                        help='auth=PDB/auth_asym_id; label=mmCIF label_asym_id/subchain')
    ligand = parser.add_mutually_exclusive_group(required=True)
    ligand.add_argument('--ligand-sdf', type=Path)
    ligand.add_argument('--smiles')
    pocket = parser.add_mutually_exclusive_group(required=True)
    pocket.add_argument('--pocket-center', type=float, nargs=3, metavar=('X', 'Y', 'Z'))
    pocket.add_argument('--trunk-checkpoint', type=Path)
    parser.add_argument('--pocket-radius', type=float, default=12.)
    parser.add_argument('--dynamic-checkpoint', type=Path, required=True)
    parser.add_argument('--esm-model', type=Path, required=True)
    parser.add_argument('--esm-device', default=None,
                        help='ESM device; default follows --device for serial same-GPU inference; pass cpu to override')
    parser.add_argument('--input-protocol-json', type=Path,
                        help='optional PT root_manifest.json or compact release input protocol')
    parser.add_argument('--strict-input-versions', action='store_true',
                        help='require runtime RDKit version to match supplied production metadata')
    parser.add_argument('--equiformer-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--candidates', type=int, default=40)
    parser.add_argument('--seed', type=int, default=20260919, help='pose RNG, not the production conformer seed')
    parser.add_argument('--output', type=Path, required=True, help='new run directory; never overwrites a run')
    args = parser.parse_args()
    if args.esm_device is None:
        args.esm_device = args.device
    if args.steps <= 0 or args.candidates <= 0:
        parser.error('steps and candidates must be positive')
    for path in (args.protein, args.dynamic_checkpoint, args.esm_model,
                 args.ligand_sdf, args.trunk_checkpoint, args.input_protocol_json):
        if path is not None and not path.is_file():
            parser.error(f'file missing: {path}')
    if not args.equiformer_root.is_dir():
        parser.error(f'directory missing: {args.equiformer_root}')
    _activate_upstream(args.equiformer_root)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    stage = 'INPUT_PREPARATION'
    completed = 0
    try:
        module = _load_script_module('raw_esm_input', 'build_protein_esmembedding_sidecar_v2.py')
        esm_hash = sha256_file(args.esm_model)
        resolved_protocol = resolve_input_protocol(
            args.input_protocol_json, esm_model_sha256=esm_hash,
            strict_versions=args.strict_input_versions)
        esm_kwargs = {k: resolved_protocol.esm_protocol[k] for k in
                      ('layer','model_dtype','chunk_len','overlap')
                      if k in resolved_protocol.esm_protocol}
        embedder = module.ESM2Embedder(
            model_path=str(args.esm_model), device=args.esm_device, **esm_kwargs)
        print(f'[RAW_INPUT] production seed/topology/protein/ESM; no targets; esm_device={args.esm_device}',
              flush=True)
        raw = prepare_raw_input(
            args.protein, args.output / 'input', ligand_sdf=args.ligand_sdf,
            smiles=args.smiles, esm_embedder=embedder, esm_model_sha256=esm_hash,
            conformer_protocol=resolved_protocol.conformer_protocol,
            model_index=args.model_index, chains=args.chains,
            chain_namespace=args.chain_namespace,
            protocol_report=resolved_protocol.report)
        esm_device = torch.device(args.esm_device)
        if esm_device.type == 'cuda':
            torch.cuda.synchronize(esm_device)
        del embedder
        gc.collect()
        if esm_device.type == 'cuda':
            with torch.cuda.device(esm_device):
                torch.cuda.empty_cache()
        device = torch.device(args.device)
        batch = _move(collate_strict_pt_v2([raw.sample]).inputs, device)
        stage = 'POCKET'
        if args.trunk_checkpoint:
            mask, center = trunk_pocket(raw.sample, batch, args.trunk_checkpoint, device)
        else:
            mask, center = supplied_pocket(batch, args.pocket_center, args.pocket_radius)
        (args.output / 'pocket.json').write_text(json.dumps({
            'source': 'trunk_broad_and_learned_center' if args.trunk_checkpoint else 'supplied_center_and_radius',
            'center': center.cpu().tolist(), 'selected_residue_indices': mask.nonzero().flatten().cpu().tolist(),
            'residue_ids': raw.sample.inputs['prot_res_ids'],
        }, indent=2) + '\n', encoding='utf-8')
        stage = 'DYNAMIC_CHECKPOINT'
        model = load_dynamic(args.dynamic_checkpoint, device)
        stage = 'ROLLOUT_AND_EXPORT'
        for index in range(args.candidates):
            generator = torch.Generator(device=device).manual_seed(args.seed + index)
            state = rollout_dynamic_v2(model, batch, mask, steps=args.steps,
                                       generator=generator, initial_center=center,
                                       autocast_bf16=device.type == 'cuda')
            write_prediction(raw, state.prot_atom_pos, state.lig_atom_pos,
                             args.output / f'candidate_{index + 1:03d}')
            completed += 1
            print(f'[CANDIDATE] {completed}/{args.candidates} exported', flush=True)
        result = {'status': 'COMPLETE', 'completed': completed,
                  'ranking': 'none; candidate numbers are not confidence ranks'}
    except Exception as exc:
        result = {'status': 'FAILED', 'stage': stage, 'completed': completed,
                  'error': f'{type(exc).__name__}: {exc}'}
        (args.output / 'status.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        raise
    (args.output / 'status.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
