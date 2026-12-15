import json
from types import SimpleNamespace

import pytest

from tools import refine_experimental_apo_results as repair


@pytest.mark.parametrize('dataset', ['pdbbind', 'posebusters'])
@pytest.mark.parametrize('protein_only', [False, True])
def test_cli_rechecks_old_alternative_and_fetches_raw_structure(tmp_path, monkeypatch, dataset, protein_only):
    previous = tmp_path/'previous'
    folder = previous/'targets'/'1abc'
    folder.mkdir(parents=True)
    paths = {}
    for entry in ('2abc', '3abc'):
        paths[entry] = tmp_path/(entry + ('.pdb' if protein_only else '.cif'))
        paths[entry].write_text('fixture', encoding='utf-8')
    def row(entry):
        return dict(target_pdb_id='1abc', apo_pdb_id=entry, apo_path=str(paths[entry]),
                    component_screen={'component_review_required': False})
    def jsonl(path, rows):
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    primary = 'merged_primary_pairs.jsonl' if dataset == 'pdbbind' else 'provisional_primary_pairs.jsonl'
    jsonl(previous/primary, [row('2abc')])
    jsonl(folder/'reviewed_candidates.jsonl', [row('2abc'), row('3abc')])
    output = tmp_path/'output'
    args = ['repair', '--previous-dir', str(previous), '--output-dir', str(output), '--workers', '1']
    if dataset == 'pdbbind':
        args += ['--target-ids', 'ids', '--pdbbind-root', 'raw']
        monkeypatch.setattr(repair, 'load_target_ids', lambda _: SimpleNamespace(unique_ids=['1abc']))
        monkeypatch.setattr(repair, 'locate_pdbbind_sample_dirs', lambda *a: ({'1abc': []}, None))
        monkeypatch.setattr(repair.val, '_load_holo', lambda *a: {})
    else:
        targets = tmp_path/'targets.jsonl'
        jsonl(targets, [dict(target_pdb_id='1abc', issues=[], protein_path='protein', ligand_path='ligand')])
        args += ['--posebusters-targets', str(targets), '--posebusters-official-dir', str(tmp_path),
                 '--posebusters-raw-dir', str(tmp_path)]
        monkeypatch.setattr(repair, 'load_official_posebusters_holo', lambda *a: ({}, {}))
    monkeypatch.setattr(repair.sys, 'argv', args)
    def load(path, entry):
        assert not str(path).endswith('.pdb'), 'protein-only file passed to mmCIF parser'
        return {}
    monkeypatch.setattr(repair.val, '_load_entry', load)
    downloads = []
    def download(**kwargs):
        downloads.append(kwargs['entry_id'])
        path = kwargs['destination']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('raw fixture', encoding='utf-8')
    monkeypatch.setattr(repair, '_download_one_entry', download)
    visited = []
    def review(path, entry, target, holo):
        assert path.is_file()
        assert not str(path).endswith('.pdb')
        visited.append(entry)
        result = row(entry)
        result.update(sequence_pocket_eligible=True)
        result['component_screen']['component_review_required'] = entry == '2abc'
        return [result]
    monkeypatch.setattr(repair, 'review_entry', review)
    monkeypatch.setattr(repair, 'export_selected_pair', lambda *a: str(output/'sample'))
    monkeypatch.setattr(repair, '_quality_sort_key', lambda r: r['component_screen']['component_review_required'])
    monkeypatch.setattr(repair, 'entity_queries', lambda *a, **k: pytest.fail('valid old alternative should avoid search'))
    assert repair.main() == 0
    result = json.loads((output/'target_results.jsonl').read_text())
    assert visited == ['2abc', '3abc']
    assert result['state'] == 'SCREEN_EMPTY'
    assert result['selected']['apo_pdb_id'] == '3abc'
    assert result['errors'] == []
    assert downloads == (['2abc', '3abc'] if protein_only else [])
    assert (output/primary).is_file()

    # An interrupted batch can restart in place without reprocessing a target
    # whose durable result.json was already published.
    monkeypatch.setattr(repair.sys, 'argv', args + ['--resume'])
    monkeypatch.setattr(repair, 'review_entry', lambda *a: pytest.fail('completed target reran'))
    assert repair.main() == 0
    assert json.loads((output/'summary.json').read_text())['target_n'] == 1


@pytest.mark.parametrize('state', ['PROCESSING_INCOMPLETE', 'PROVISIONAL_REVIEW'])
def test_resume_retries_failed_results(tmp_path, monkeypatch, state):
    previous = tmp_path / 'previous'
    previous.mkdir()
    (previous / 'merged_primary_pairs.jsonl').write_text('', encoding='utf-8')
    output = tmp_path / 'output'
    (output / 'targets' / '1abc').mkdir(parents=True)
    (output / 'targets' / '1abc' / 'result.json').write_text(
        json.dumps({'target_pdb_id': '1abc', 'state': state, 'errors': ['old failure']}), encoding='utf-8')
    args = ['repair', '--previous-dir', str(previous), '--output-dir', str(output),
            '--target-ids', 'ids', '--pdbbind-root', 'raw', '--workers', '1', '--resume']
    monkeypatch.setattr(repair, 'load_target_ids', lambda _: SimpleNamespace(unique_ids=['1abc']))
    monkeypatch.setattr(repair, 'locate_pdbbind_sample_dirs', lambda *a: ({'1abc': []}, None))
    monkeypatch.setattr(repair.val, '_load_holo', lambda *a: {})
    monkeypatch.setattr(repair, 'review_entry', lambda *a: [])
    monkeypatch.setattr(repair, '_download_one_entry', lambda **kwargs: None)
    def retry_failure(*args, **kwargs):
        raise RuntimeError('retry fixture failure')
    monkeypatch.setattr(repair, 'entity_queries', retry_failure)
    monkeypatch.setattr(repair.sys, 'argv', args)
    assert repair.main() == 0
    # The retry publishes a fresh incomplete result rather than preserving the
    # old one as if it were complete.
    result = json.loads((output / 'target_results.jsonl').read_text())
    assert result['state'] == 'PROCESSING_INCOMPLETE'
    assert any('retry fixture failure' in error for error in result['errors'])


@pytest.mark.parametrize('dataset', ['pdbbind', 'posebusters'])
def test_subset_resume_rejected_before_output_write(tmp_path, monkeypatch, dataset):
    summary = tmp_path / 'summary.json'
    summary.write_text('{"target_n": 363}', encoding='utf-8')
    args = ['repair', '--previous-dir', 'unused', '--output-dir', str(tmp_path),
            '--resume', '--target-id', '1abc']
    if dataset == 'posebusters':
        args += ['--posebusters-targets', 'unused']
    monkeypatch.setattr(repair.sys, 'argv', args)
    with pytest.raises(SystemExit) as exc:
        repair.main()
    assert exc.value.code == 2
    assert summary.read_text(encoding='utf-8') == '{"target_n": 363}'


@pytest.mark.parametrize('decision', ['MANUAL_REVIEW', 'SITE_OCCUPIED_REJECT'])
def test_search_failure_with_existing_candidate_stays_retryable(tmp_path, monkeypatch, decision):
    previous = tmp_path / 'previous'
    previous.mkdir()
    candidate = dict(target_pdb_id='1abc', apo_pdb_id='2abc',
                     sequence_pocket_eligible=True,
                     component_screen={'component_review_required': True,
                                       'occupancy_decision': decision})
    (previous / 'merged_primary_pairs.jsonl').write_text(json.dumps(candidate)+'\n', encoding='utf-8')
    output = tmp_path / 'output'
    monkeypatch.setattr(repair.sys, 'argv', ['repair', '--previous-dir', str(previous),
        '--output-dir', str(output), '--target-ids', 'ids', '--pdbbind-root', 'raw'])
    monkeypatch.setattr(repair, 'load_target_ids', lambda _: SimpleNamespace(unique_ids=['1abc']))
    monkeypatch.setattr(repair, 'locate_pdbbind_sample_dirs', lambda *a: ({'1abc': []}, None))
    monkeypatch.setattr(repair.val, '_load_holo', lambda *a: {})
    monkeypatch.setattr(repair, '_download_one_entry', lambda **kwargs: None)
    monkeypatch.setattr(repair, 'review_entry', lambda *a: [candidate])
    monkeypatch.setattr(repair, '_quality_sort_key', lambda r: 0)
    monkeypatch.setattr(repair, 'entity_queries', lambda *a, **k: [{'sequence': 'A'*30}])
    def failed_search(*args, **kwargs):
        raise OSError('offline search fixture')
    monkeypatch.setattr(repair, 'paged_search', failed_search)
    assert repair.main() == 0
    result = json.loads((output / 'targets/1abc/result.json').read_text())
    assert result['state'] == 'PROCESSING_INCOMPLETE'
    assert any('offline search fixture' in issue for issue in result['issues'])
    assert (result['selected'] is not None) == (decision == 'MANUAL_REVIEW')


def test_review_only_does_not_search_or_claim_search_exhausted(tmp_path, monkeypatch):
    previous = tmp_path / 'previous'
    previous.mkdir()
    (previous / 'merged_primary_pairs.jsonl').write_text('', encoding='utf-8')
    output = tmp_path / 'output'
    monkeypatch.setattr(repair.sys, 'argv', ['repair', '--previous-dir', str(previous),
        '--output-dir', str(output), '--target-ids', 'ids', '--pdbbind-root', 'raw', '--review-only'])
    monkeypatch.setattr(repair, 'load_target_ids', lambda _: SimpleNamespace(unique_ids=['1abc']))
    monkeypatch.setattr(repair, 'locate_pdbbind_sample_dirs', lambda *a: ({'1abc': []}, None))
    monkeypatch.setattr(repair.val, '_load_holo', lambda *a: {})
    monkeypatch.setattr(repair, 'entity_queries', lambda *a, **k: pytest.fail('unexpected search'))
    monkeypatch.setattr(repair, '_download_one_entry', lambda **k: pytest.fail('unexpected download'))
    assert repair.main() == 0
    result = json.loads((output / 'targets/1abc/result.json').read_text())
    assert result['state'] == 'NO_ELIGIBLE_EXISTING_CANDIDATE'
