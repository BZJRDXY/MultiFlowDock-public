"""Exercise the diagnostic itself; toy velocity is not a checkpoint validation."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('full_parity_tested', ROOT / 'scripts/evaluate_raw_full_parity.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_comparison_requires_dtype_and_checks_all_model_inputs():
    assert not module._diff_value(torch.tensor([1]), torch.tensor([1.]))['equal']
    result = module._batch_diff({'sample_uid': ['raw'], 'prot_res_feat': torch.ones(2, 3)},
                                {'sample_uid': ['pt'], 'prot_res_feat': torch.zeros(2, 3)})
    assert 'sample_uid' not in result
    assert not module._all_equal(result)
    assert not module._all_equal({'center': {'equal': False}})


def test_resume_preserves_equivalence_and_rejects_different_sample(tmp_path):
    row = dict(source='s', index=0, sample_id='a', sample_uid='u')
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(dict(row, status='SUCCESS', equivalent_exact_core=True)))
    previous = module._resume_result(path, row)
    assert int(previous['equivalent_exact_core']) == 1
    with pytest.raises(ValueError, match='RESUME_SAMPLE_IDENTITY_CHANGED'):
        module._resume_result(path, dict(row, sample_uid='different'))


def test_independent_q0_and_identical_q0_are_separate_experiments(tmp_path):
    from multiflowdock.raw_inference import prepare_raw_input, supplied_pocket
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.dynamic_v2.contracts import DynamicV2Output

    class ESM:
        dim = 1280
        device = 'cpu'
        def embed(self, seq):
            return SimpleNamespace(emb=torch.zeros(len(seq), self.dim), dim=self.dim)

    class StateDependentModel(torch.nn.Module):
        cfg = SimpleNamespace(residue_radius_a=12.)
        def forward(self, batch, state, mask, *, static_context=None):
            # Deliberately sensitive to q0. Independent q0 differences must not
            # be misreported as different denoising functions.
            return DynamicV2Output(
                state.lig_atom_pos.mean(0, keepdim=True),
                torch.zeros_like(state.lig_translation), torch.zeros_like(state.lig_torsion),
                torch.zeros_like(state.prot_frame_translation),
                torch.zeros_like(state.prot_frame_translation), torch.zeros_like(state.prot_chi))

    raw = prepare_raw_input(ROOT/'tests/data_v2/fixtures/minimal_ser_ala.pdb', tmp_path/'input',
                            smiles='CCCO', esm_embedder=ESM(), esm_model_sha256='test')
    batch = collate_strict_pt_v2([raw.sample]).inputs
    other = dict(batch)
    other['lig_atom_pos_seed'] = batch['lig_atom_pos_seed'].clone()
    other['lig_atom_pos_seed'][0, 0] += 1.0
    mask, center = supplied_pocket(batch, [0., 0., 0.], 12.)
    result = module._controlled_dynamic(StateDependentModel().eval(), batch, other, mask, center,
                                        seed=2, steps=2, autocast_bf16=False)
    assert not result['q0']['lig_atom_pos']['equal']
    assert result['same_q0_replay']['status'] == 'COMPARED'
    assert module._all_equal(result['same_q0_replay']['velocity'])
    assert len(result['trajectory']) == 3
    incompatible = module._controlled_dynamic(StateDependentModel().eval(), batch, other, mask, center,
                                        seed=2, steps=1, autocast_bf16=False, replay_compatible=False)
    assert incompatible['same_q0_replay']['status'].startswith('NOT_COMPARABLE')
