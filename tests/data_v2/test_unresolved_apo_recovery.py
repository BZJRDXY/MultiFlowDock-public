import json
from pathlib import Path

from tools.run_experimental_apo_unresolved_recovery import (
    TERMINAL_RECOVERY_STATES,
    choose_previous_dir,
    unresolved_targets,
)


def test_unresolved_targets_are_deduplicated_in_release_order(tmp_path: Path):
    release = tmp_path / "release"
    release.mkdir()
    rows = [
        {"target_pdb_id": "1ABC"},
        {"target_pdb_id": "2def"},
        {"target_pdb_id": "1abc"},
    ]
    (release / "unresolved_targets.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    assert unresolved_targets(release) == ["1abc", "2def"]


def test_previous_dir_prefers_first_source_with_target(tmp_path: Path):
    newest = tmp_path / "newest"
    base = tmp_path / "base"
    (newest / "targets" / "1abc").mkdir(parents=True)
    (base / "targets" / "1abc").mkdir(parents=True)
    assert choose_previous_dir("1abc", [newest, base]) == newest
    assert choose_previous_dir("missing", [newest, base]) == base


def test_processing_incomplete_is_not_a_terminal_resume_state():
    assert "PROCESSING_INCOMPLETE" not in TERMINAL_RECOVERY_STATES
    assert "PROVISIONAL_REVIEW" in TERMINAL_RECOVERY_STATES


def test_broader_search_uses_filtered_hits_not_self_or_old_entities():
    from tools.refine_experimental_apo_results import needs_broader_search
    assert needs_broader_search({'result_set': [], 'pages': [
        {'result_set': [{'identifier': '6I9A_1'}, {'identifier': '4RBM_1'}]}]})
    assert needs_broader_search({'result_set': [], 'pages': []})
    assert not needs_broader_search({'result_set': [
        {'identifier': '4rbm', 'entity_ids': ['1']}], 'pages': []})


def test_entity_search_requests_alignment_context_only_for_entity_mode():
    from tools.expand_experimental_apo_candidates import search_payload
    assert search_payload('AAAA', 10, return_type='polymer_entity')[
        'request_options']['results_verbosity'] == 'verbose'
    assert 'results_verbosity' not in search_payload('AAAA', 10)['request_options']


def test_entity_search_keeps_hit_entities_and_excludes_known_entries():
    from multiflowdock.apo_retrieval import paged_entity_search
    calls = []
    def search(sequence, limit, **kwargs):
        calls.append(kwargs)
        return {'total_count': 4, 'result_set': [
            {'identifier': '1ABC_1'}, {'identifier': '2DEF_2'},
            {'identifier': '2DEF_3'}, {'identifier': '3GHI_1'}]}
    result = paged_entity_search('AAAA', search, budget=1, exclude={'1abc'})
    assert result['result_set'] == [{'identifier': '2def', 'entity_ids': ['2', '3']}]
    assert calls[0]['return_type'] == 'polymer_entity'


def test_timeout_preserves_partial_candidate_evidence(tmp_path, monkeypatch):
    import subprocess
    from tools import run_experimental_apo_unresolved_recovery as recovery
    def run(command, **kwargs):
        attempt = Path(command[command.index('--output-dir') + 1])
        folder = attempt / 'targets' / '1abc'
        folder.mkdir(parents=True)
        (folder / 'reviewed_candidates.jsonl').write_text('{"candidate_id":"saved"}\n')
        raise subprocess.TimeoutExpired(command, 1)
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    out = tmp_path / 'out'
    result = recovery.run_target(target='1abc', previous_dir=tmp_path,
        output_dir=out, refine_script=tmp_path/'tools/refine.py',
        python=Path('python'), passthrough=[], entry_budget=100, timeout_sec=1)
    assert result['state'] == 'PROCESSING_INCOMPLETE'
    assert (out/'targets/1abc/reviewed_candidates.jsonl').read_text().strip() == '{"candidate_id":"saved"}'


def test_nonzero_exit_preserves_partial_candidate_evidence(tmp_path, monkeypatch):
    import subprocess
    from tools import run_experimental_apo_unresolved_recovery as recovery
    def run(command, **kwargs):
        attempt = Path(command[command.index('--output-dir') + 1])
        folder = attempt / 'targets' / '1abc'
        folder.mkdir(parents=True)
        (folder / 'reviewed_candidates.jsonl').write_text('{"candidate_id":"saved"}\n')
        return subprocess.CompletedProcess(command, 1)
    monkeypatch.setattr(recovery.subprocess, 'run', run)
    out = tmp_path / 'out'
    result = recovery.run_target(target='1abc', previous_dir=tmp_path,
        output_dir=out, refine_script=tmp_path/'tools/refine.py',
        python=Path('python'), passthrough=[], entry_budget=100, timeout_sec=1)
    assert result['state'] == 'PROCESSING_INCOMPLETE'
    assert (out/'targets/1abc/reviewed_candidates.jsonl').is_file()
