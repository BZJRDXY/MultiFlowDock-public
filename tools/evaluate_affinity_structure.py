#!/usr/bin/env python3
"""Frozen measured-holo affinity evaluation; exposed training data, not a test split."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf8')
    os.replace(temporary, path)


def summarize(rows):
    import numpy as np
    from scipy.stats import spearmanr
    if not rows:
        return {'n': 0}
    truth = np.asarray([r['target'] for r in rows], dtype=float)
    pred = np.asarray([r['pred'] for r in rows], dtype=float)
    errors = pred - truth
    confusion = [[0, 0], [0, 0]]
    nll = []
    for row in rows:
        actual, chosen = row['type_target'], row['type_pred']
        confusion[actual][chosen] += 1
        nll.append(-math.log(max(row['type_probabilities'][actual], 1e-30)))
    recalls = [confusion[i][i] / sum(confusion[i])
               for i in range(2) if sum(confusion[i])]
    variance = float(np.square(truth - truth.mean()).sum())
    pearson = (float(np.corrcoef(truth, pred)[0, 1])
               if truth.std() > 0 and pred.std() > 0 and len(rows) > 1 else None)
    spearman = (float(spearmanr(truth, pred).statistic)
                if truth.std() > 0 and pred.std() > 0 and len(rows) > 1 else None)
    return dict(n=len(rows), mae=float(np.abs(errors).mean()),
        rmse=float(np.sqrt(np.square(errors).mean())), bias=float(errors.mean()),
        median_absolute_error=float(np.median(np.abs(errors))),
        absolute_error_p90=float(np.quantile(np.abs(errors), .9)),
        pearson=pearson, spearman=spearman,
        r2=1-float(np.square(errors).sum())/variance if variance > 0 else None,
        within_05=float((np.abs(errors) <= .5).mean()),
        within_10=float((np.abs(errors) <= 1).mean()),
        type_accuracy=sum(confusion[i][i] for i in range(2))/len(rows),
        type_balanced_accuracy=sum(recalls)/len(recalls),
        type_cross_entropy=sum(nll)/len(nll), type_confusion_actual_by_pred=confusion,
        type_majority_baseline=max(sum(x) for x in confusion)/len(rows))


def report(rows):
    return dict(scope='all_labeled_training_exposed_measured_holo_not_independent_test',
        units='published_pAffinity_log10_units_mixed_Kd_Ki_IC50',
        classification_classes=['Kd_Ki_like', 'IC50_like'], overall=summarize(rows),
        endpoints={e: summarize([r for r in rows if r['endpoint'] == e])
                   for e in ('Kd', 'Ki', 'IC50')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0, help='0 evaluates every labeled row')
    parser.add_argument('--precision',choices=['bf16','fp32'],default='bf16',
                        help='Read-only numerical protocol; never changes weights or training state')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4':
        raise ValueError('EVALUATION_AUTHORIZED_PHYSICAL_GPU4_ONLY')
    if args.batch_size < 1 or args.limit < 0:
        raise ValueError('INVALID_EVALUATION_BUDGET')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        import subprocess
        gpu = subprocess.check_output(['nvidia-smi', '-i', '4',
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
        if int(gpu.strip()) > 1024:
            raise RuntimeError('GPU4_BUSY_NO_OTHER_PROCESS_STOPPED')
        import torch
        from multiflowdock.data_v2.affinity import labeled_rows, AffinityPTDataset, measured_holo_batch_kwargs
        from multiflowdock.data.collate import collate_packed
        from multiflowdock.models.terminal_affinity_structure import TerminalAffinityStructureScorer, SCHEMA
        from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig
        from evaluate_static_trunk_dynamic_init import load_model, frozen_item
        from evaluate_static_gate12_u8_decision import static_kwargs
        torch.set_num_threads(4)
        config = json.loads((args.training_dir / 'run_config.json').read_text())
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if checkpoint['schema'] != SCHEMA or config['schema'] != SCHEMA:
            raise ValueError('AFFINITY_SCHEMA_MISMATCH')
        if checkpoint['provenance'] != config:
            raise ValueError('CHECKPOINT_RUN_CONFIG_MISMATCH')
        if sha(config['manifest']) != config['manifest_sha256']:
            raise ValueError('MANIFEST_CHANGED_FROM_TRAINING')
        if sha(config['trunk_checkpoint']) != config['trunk_sha256']:
            raise ValueError('FROZEN_TRUNK_CHANGED_FROM_TRAINING')
        # Evaluation imports the actual trained implementation, not a migrated architecture.
        for name, expected in config['source_sha256'].items():
            if name.startswith('multiflowdock/') and sha(ROOT / name) != expected:
                raise ValueError('TRAINED_MODEL_SOURCE_CHANGED:' + name)
        meta, rows = labeled_rows(config['manifest'])
        if meta['split_scope'] != 'all_labeled_training_only' or any(r['split'] != 'train' for r in rows):
            raise ValueError('EXPECTED_EXPLICIT_ALL_TRAIN_MANIFEST')
        if len(rows) != config['train_samples']:
            raise ValueError('TRAINING_POPULATION_CHANGED')
        order = list(range(len(rows)))
        random.Random(config['seed']).shuffle(order)
        if args.limit:
            order = order[:args.limit]
        diagnostic_n = min(config['train_diagnostic_samples'], len(order))
        dataset = AffinityPTDataset(rows)
        device = torch.device('cuda:0')
        scorer = TerminalAffinityStructureScorer(TerminalAffinityScorerConfig(**checkpoint['config']),
                                                structure_hidden=checkpoint['structure_hidden'])
        scorer.load_state_dict(checkpoint['scorer'], strict=True)
        scorer.atom_site_vectorized = bool(config.get('atom_site_vectorized', False))
        scorer.to(device).eval().requires_grad_(False)
        trunk, trunk_config = load_model(config['trunk_checkpoint'], device, frozen_item(dataset[order[0]][1]))
        trunk.eval().requires_grad_(False)
        provenance = dict(training_dir=str(args.training_dir), checkpoint=str(args.checkpoint),
            checkpoint_sha256=sha(args.checkpoint), checkpoint_step=checkpoint['global_step'],
            checkpoint_completed_epochs=checkpoint['epoch'], config=config,
            physical_gpus=[4], evaluation_batch_size=args.batch_size, selected_n=len(order),
            manifest_n=len(rows), model_parameters=sum(p.numel() for p in scorer.parameters()),
            script_sha256=sha(__file__), torch_version=torch.__version__, cuda_version=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(), training=False, eval_mode=True)
        provenance['evaluation_precision']=args.precision
        del checkpoint
        write_json(args.output_dir / 'run_config.json', provenance)
        values = []
        write_json(args.output_dir / 'status.json', dict(status='RUNNING', completed=0, expected=len(order)))
        with (args.output_dir / 'predictions.jsonl').open('w', encoding='utf8') as ledger, torch.no_grad():
            # Keep the fixed diagnostic boundary even if it is not divisible by batch size.
            for group_start, group_end in ((0, diagnostic_n), (diagnostic_n, len(order))):
                for start in range(group_start, group_end, args.batch_size):
                    indices = order[start:min(start + args.batch_size, group_end)]
                    records = [dataset[index] for index in indices]
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision=='bf16'):
                        packed = collate_packed([frozen_item(r[1]) for r in records]).to(device)
                        prior = trunk(**static_kwargs(packed, device, trunk_config))
                    kwargs=measured_holo_batch_kwargs([r[2] for r in records], device)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision=='bf16'):
                        output = scorer(static_prior=prior,
                            **kwargs, return_aux=True)
                    if not (output['aux']['n_edges'] > 0).all():
                        raise ValueError('EMPTY_TERMINAL_GRAPH')
                    pred = output['p_affinity'].float()
                    logits = output['affinity_type_logits'].float()
                    if not torch.isfinite(pred).all() or not torch.isfinite(logits).all():
                        raise ValueError('NONFINITE_OUTPUT_NO_SAMPLE_SKIPPED')
                    probs = logits.softmax(-1).cpu().tolist()
                    for index, record, p, probability in zip(indices, records, pred.cpu().tolist(), probs):
                        row = record[0]
                        value = dict(manifest_index=index, sample_uid=row['sample_uid'],
                            pdb=row.get('pdb'), endpoint=row['endpoint'], target=float(row['p_value']),
                            pred=p, error=p-float(row['p_value']), type_target=int(row['type_class_id'] == 2),
                            type_pred=int(probability[1] > probability[0]), type_probabilities=probability)
                        values.append(value)
                        ledger.write(json.dumps(value, allow_nan=False) + '\n')
                    ledger.flush()
                    elapsed = time.monotonic() - started
                    status = dict(status='RUNNING', completed=len(values), expected=len(order), seconds=elapsed,
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        eta_seconds=(len(order)-len(values))*elapsed/len(values))
                    write_json(args.output_dir / 'status.json', status)
                    print('[EVAL]', json.dumps(status), flush=True)
                    del output, prior, packed, records, kwargs
                if group_start == 0:
                    write_json(args.output_dir / 'fixed256_summary.json', report(values))
                    old = json.loads((args.training_dir / 'train_diagnostic_epoch020.json').read_text())
                    previous = {r['sample_uid']: r for r in old['rows']}
                    if args.limit == 0 or args.limit >= config['train_diagnostic_samples']:
                        if Counter(r['sample_uid'] for r in values) != Counter(r['sample_uid'] for r in old['rows']):
                            raise ValueError('FIXED_DIAGNOSTIC_IDENTITY_MISMATCH')
                        differences = [abs(r['pred'] - previous[r['sample_uid']]['pred']) for r in values]
                        write_json(args.output_dir / 'fixed256_replay.json', dict(
                            same_sample_set=True, max_prediction_difference=max(differences),
                            mean_prediction_difference=sum(differences)/len(differences),
                            old=old['overall'], new=summarize(values), bitwise_required=False))
        if len(values) != len(order):
            raise ValueError('INCOMPLETE_EVALUATION')
        result = report(values)
        result.update(seconds=time.monotonic()-started, checkpoint_step=provenance['checkpoint_step'],
                      expected=len(order), completed=len(values), no_samples_skipped=True,
                      evaluation_precision=args.precision)
        write_json(args.output_dir / 'summary.json', result)
        write_json(args.output_dir / 'status.json', dict(status='COMPLETE', completed=len(values), expected=len(order)))
        print('[COMPLETE]', json.dumps(result), flush=True)
    except Exception as exc:
        write_json(args.output_dir / 'status.json', dict(status='FAILED', error=f'{type(exc).__name__}:{exc}',
            seconds=time.monotonic()-started, no_silent_skipping=True))
        traceback.print_exc()
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
