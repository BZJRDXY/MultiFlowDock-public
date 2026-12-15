"""Bind original and received PT to a new all-train selection; snapshot weights only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_population(original_roots, new_sources):
    from multiflowdock.dynamic_v2.subset import root_rows

    sources = [dict(root=str(root)) for root in original_roots] + new_sources['sources']
    roots = [str(Path(source['root']).resolve()) for source in sources]
    if len(roots) != len(set(roots)):
        raise ValueError('DUPLICATE_PT_ROOT')
    bindings, rows = root_rows(roots)
    selected, duplicates, seen = [], [], set()
    offset = 0
    counts = {}
    new_count = 0
    for source, root in zip(sources, roots):
        samples = json.loads((Path(root)/'root_manifest.json').read_text())['samples']
        indices = source.get('indices', list(range(len(samples))))
        if len(indices) != len(set(indices)) or any(type(i) is not int or not 0 <= i < len(samples) for i in indices):
            raise ValueError(f'INVALID_PT_SELECTION:{root}')
        if 'count' in source and source['count'] != len(indices):
            raise ValueError(f'PT_COUNT_MISMATCH:{root}')
        if 'family' in source:
            new_count += len(indices)
        for i in indices:
            row = rows[offset + i]
            if row['sample_uid'] in seen:
                duplicates.append(row)
                continue
            seen.add(row['sample_uid'])
            selected.append(row)
            family = source.get('family', 'original')
            counts[family] = counts.get(family, 0) + 1
        offset += len(samples)
    if new_count != new_sources['total']:
        raise ValueError('NEW_PT_TOTAL_MISMATCH')
    if not selected:
        raise ValueError('EMPTY_POPULATION')
    return dict(roots=bindings, train=selected, validation=[], excluded_indices=[],
                all_train=True, selected_n=len(selected), counts=counts,
                root_families=[source.get('family', 'original') for source in sources],
                duplicate_uid_rows=duplicates,
                note='All selected PT train; exact UID duplicates retain first source. No independent test claim.')


def population_from_source(contract, new_sources):
    """Support an already-expanded source without treating unselected copies as data."""
    from multiflowdock.dynamic_v2.subset import load_subset, root_rows

    roots = contract['pt_roots']
    _, rows = root_rows(roots)
    subset_file = contract.get('subset_file')
    if subset_file:
        indices = load_subset(subset_file, roots, 'train')
        if indices != contract['training_sample_indices'] or len(indices) != contract['dataset_sample_n']:
            raise ValueError('SOURCE_SELECTION_CHANGED')
        payload = json.loads(Path(subset_file).read_text())
        families = payload['root_families']
        if len(families) != len(roots):
            raise ValueError('SOURCE_ROOT_FAMILY_MISMATCH')
        original = [root for root, family in zip(roots, families) if family == 'original']
        original_indices = {row['index'] for row in rows if families[row['root']] == 'original'}
        if not original or not original_indices.issubset(set(indices)):
            raise ValueError('SOURCE_ORIGINAL_SELECTION_NOT_FULL')
    else:
        if len(rows) != contract['dataset_sample_n']:
            raise ValueError('ORIGINAL_PT_POPULATION_CHANGED')
        original = roots
        indices = list(range(len(rows)))
    population = build_population(original, new_sources)
    previous = {rows[i]['sample_uid'] for i in indices}
    current = {row['sample_uid'] for row in population['train']}
    if not previous.issubset(current):
        raise ValueError('NEW_POPULATION_REMOVES_SOURCE_UIDS')
    population['previous_selected_n'] = len(indices)
    population['added_uid_n'] = len(current - previous)
    population['added_uid_example'] = next(
        (row for row in population['train'] if row['sample_uid'] not in previous), None)
    return population


def main():
    import torch
    from multiflowdock.dynamic_v2.contracts import DYNAMIC_V2_ARCHITECTURE_ID
    from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT
    from scripts.schedule_dynamic_all_pt_gpu_switch import wrappers
    from scripts.run_dynamic_v2_auto_oom import _read_uid_list

    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--new-sources', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    base, source, task = args.base.resolve(), args.source_run.resolve(), args.workspace.resolve()
    if not task.is_relative_to(base/'datasets/cache') or task == base/'datasets/cache':
        raise ValueError('POPULATION_WORKSPACE_MUST_BE_UNDER_DATASETS_CACHE')
    if not source.is_relative_to(base/'outputs') or wrappers(source):
        raise ValueError('SOURCE_RUN_INVALID_OR_STILL_RUNNING')
    checkpoint = source/'recovery/training_state_latest.pt'
    before = checkpoint.stat()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    contract = state['training_contract']
    if (state['checkpoint_format'] != DYNAMIC_V2_RECOVERY_FORMAT
            or contract['architecture_id'] != DYNAMIC_V2_ARCHITECTURE_ID
            or contract['protein_source_policy'] != 'apo_near_v1'
            or contract['ligand_endpoint_target_policy'] != 'best_legal_reachable_v1'
            or contract['time_sampling_policy'] != 'startup_mixture_v1'):
        raise ValueError('SOURCE_DYNAMIC_CONTRACT_MISMATCH')
    new = json.loads(args.new_sources.read_text())
    population = population_from_source(contract, new)
    lists = {name: _read_uid_list(source/name) for name in (
        'oom_quarantine_sample_uids.txt', 'activation_cpu_offload_sample_uids.txt')}
    for name in lists:
        if not (source/name).is_file():
            raise FileNotFoundError(source/name)
    if not set(state.get('quarantined_sample_uids', [])).issubset(lists['oom_quarantine_sample_uids.txt']):
        raise ValueError('SOURCE_QUARANTINE_LIST_INCOMPLETE')
    after = checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or wrappers(source):
        raise ValueError('SOURCE_RECOVERY_CHANGED_DURING_PREFLIGHT')
    # New task and component names only; never overwrite prior evidence/weights.
    component = base/'outputs/ckpt/denoiser'/task.name
    if task.exists() or component.exists():
        raise FileExistsError('EXPANSION_DESTINATION_ALREADY_EXISTS')
    task.mkdir(parents=True)
    component.mkdir(parents=True)
    init = component/'denoiser_expansion_init.pt'
    torch.save(dict(checkpoint_format='coflowdock-training-component-v1',
                    component='dynamic_denoiser', weights_only=True, checkpoint_scope='denoiser-only',
                    model=state['model'], cfg=contract['dynamic_config'],
                    architecture_id=contract['architecture_id'],
                    training_protein_state_protocol=contract['dynamic_config']['protein_state_protocol'],
                    equiformer_v3_upstream_commit=contract['equiformer_v3_upstream_commit'],
                    protein_source_policy=contract['protein_source_policy'],
                    ligand_endpoint_target_policy=contract['ligand_endpoint_target_policy'],
                    source_recovery=str(checkpoint), global_step=state['global_step']), init)
    population['initial_checkpoint'] = str(init)
    population['source_recovery'] = str(checkpoint)
    population['source_global_step'] = state['global_step']
    selected_uids = {row['sample_uid'] for row in population['train']}
    population['quarantined_selected_n'] = len(selected_uids & lists['oom_quarantine_sample_uids.txt'])
    population['active_selected_n'] = len(selected_uids - lists['oom_quarantine_sample_uids.txt'])
    for name, uids in lists.items():
        (task/name).write_text('\n'.join(sorted(uids))+'\n', encoding='utf-8')
    path = task/'population.json'
    path.write_text(json.dumps(population, indent=2)+'\n', encoding='utf-8')
    # One accepted, non-quarantined representative of each source family.
    smoke_rows, smoke_families = [], set()
    added_example = population['added_uid_example']
    smoke_preferred_rnp = (added_example if added_example is not None
        and population['root_families'][added_example['root']] == 'RNP'
        and added_example['sample_uid'] not in lists['oom_quarantine_sample_uids.txt'] else None)
    for row in population['train']:
        family = population['root_families'][row['root']]
        if family == 'RNP' and smoke_preferred_rnp is not None and row != smoke_preferred_rnp:
            continue
        if family not in smoke_families and row['sample_uid'] not in lists['oom_quarantine_sample_uids.txt']:
            smoke_rows.append(row)
            smoke_families.add(family)
    if smoke_families != {'original', 'CryptoBench', 'DockGen', 'RNP'}:
        raise ValueError(f'SMOKE_SOURCE_FAMILY_MISSING:{smoke_families}')
    smoke = dict(population, train=smoke_rows, selected_n=len(smoke_rows),
                 note='Explicit four-source smoke, not formal epoch training.')
    (task/'smoke_population.json').write_text(json.dumps(smoke, indent=2)+'\n', encoding='utf-8')
    print('[EXPANSION_READY]', json.dumps(dict(selection=str(path), initial_checkpoint=str(init),
          source_step=state['global_step'], counts=population['counts'],
          selected_n=population['selected_n'], duplicate_rows=len(population['duplicate_uid_rows']),
          previous_selected_n=population['previous_selected_n'], added_uid_n=population['added_uid_n'],
          active_selected_n=population['active_selected_n'],
          quarantined_selected_n=population['quarantined_selected_n'],
          quarantine=len(lists['oom_quarantine_sample_uids.txt']),
          offload=len(lists['activation_cpu_offload_sample_uids.txt']), training_started=False)), flush=True)


if __name__ == '__main__':
    main()
