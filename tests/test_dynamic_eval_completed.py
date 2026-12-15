import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('dynamic_eval_resume', Path(__file__).resolve().parents[1] / 'scripts/evaluate_dynamic_v2_fixed_subset.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_completed_import_and_world_size_independence(tmp_path):
    parts = tmp_path / 'parts'
    parts.mkdir()
    row = dict(sample_index=6, candidate_index=27, fixed_seed=module._candidate_seed(42,6,27),
               rollout_ligand_policy='free', peptide_trajectory=[{}]*21, velocity=[{'time':0}])
    (parts/'rank3.jsonl').write_text(json.dumps(row)+'\n')
    (parts/'rank3.failures.jsonl').write_text('{"error":"old failure"}\n')
    result = module._read_completed_candidates(tmp_path, range(50),30,42,20,(0,), 'free')
    assert list(result)==[(6,27)]
    for world in (2,4):
        pending=[(n//30,n%30) for rank in range(world) for n in range(rank,1500,world)
                 if (n//30,n%30) not in result]
        assert len(set(pending))==1499
    with pytest.raises(ValueError, match='CONFIGURATION_MISMATCH'):
        module._read_completed_candidates(tmp_path, range(50),30,43,20,(0,), 'free')
    (parts/'rank0.jsonl').write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='DUPLICATE'):
        module._read_completed_candidates(tmp_path, range(50),30,42,20,(0,), 'free')
