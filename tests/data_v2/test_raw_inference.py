from pathlib import Path
from types import SimpleNamespace

import gemmi
import numpy as np
import pytest
import torch
from rdkit import Chem

from multiflowdock.raw_inference import prepare_raw_input, supplied_pocket, write_prediction
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.loader import adapt_strict_pt_v2_for_frozen_trunk
from multiflowdock.dynamic_v2.state import build_inference_state

FIXTURE = Path(__file__).parent / 'fixtures/minimal_ser_ala.pdb'


class FakeESM:
    """Only replace expensive ESM execution; all molecular builders are real."""
    dim = 1280
    device = 'cpu'

    def embed(self, seq):
        return SimpleNamespace(emb=torch.zeros(len(seq), self.dim), dim=self.dim)


@pytest.fixture
def raw(tmp_path):
    return prepare_raw_input(FIXTURE, tmp_path / 'input', smiles='CCCO',
                             esm_embedder=FakeESM(), esm_model_sha256='test-only')


def test_real_builders_input_only_collate_and_output(raw, tmp_path):
    assert raw.sample.targets is None
    batch = collate_strict_pt_v2([raw.sample])
    assert batch.targets is None
    assert not any(k.startswith('target_') for k in batch.inputs)
    graph = adapt_strict_pt_v2_for_frozen_trunk(raw.sample)
    assert torch.equal(graph['sidecar_lig_atom_pos_seed'], batch.inputs['lig_atom_pos_seed'])
    mask, center = supplied_pocket(batch.inputs, [0., 0., 0.], 12.)
    state = build_inference_state(batch.inputs, mask, initial_center=center,
                                 generator=torch.Generator().manual_seed(4))
    write_prediction(raw, state.prot_atom_pos, state.lig_atom_pos, tmp_path / 'pose')
    protein = gemmi.read_structure(str(tmp_path / 'pose/protein.cif'))
    coordinates = np.array([[a.pos.x, a.pos.y, a.pos.z] for c in protein[0] for r in c for a in r])
    np.testing.assert_allclose(coordinates, state.prot_atom_pos, atol=1e-5)
    ligand = Chem.SDMolSupplier(str(tmp_path / 'pose/ligand.sdf'))[0]
    np.testing.assert_allclose(ligand.GetConformer().GetPositions(), state.lig_atom_pos, atol=6e-5)
    assert not list((tmp_path / 'input').rglob('*.pt'))


def test_multichar_chain_and_insertion_roundtrip(tmp_path):
    st = gemmi.read_structure(str(FIXTURE))
    st[0][0].name = 'AA_original'
    st[0][0][0].seqid = gemmi.SeqId(1, 'B')
    path = tmp_path / 'raw.cif'
    st.make_mmcif_document().write_file(str(path))
    raw = prepare_raw_input(path, tmp_path / 'input', smiles='CCO',
                            esm_embedder=FakeESM(), esm_model_sha256='test-only')
    write_prediction(raw, raw.sample.inputs['prot_atom_pos_apo'],
                     raw.sample.inputs['lig_atom_pos_seed'], tmp_path / 'pose')
    output = gemmi.read_structure(str(tmp_path / 'pose/protein.cif'))
    assert output[0][0].name == 'AA_original'
    assert output[0][0][0].seqid.icode == 'B'


def test_seed_does_not_use_sdf_positions(raw, tmp_path):
    mol = Chem.MolFromSmiles('CCCO')
    for name, offset in [('a', 0.), ('b', 100.)]:
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (offset + i, 0., 0.))
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
        with Chem.SDWriter(str(tmp_path / f'{name}.sdf')) as writer:
            writer.write(mol)
    prepared = [prepare_raw_input(FIXTURE, tmp_path / name,
                ligand_sdf=tmp_path / f'{name}.sdf', esm_embedder=FakeESM(),
                esm_model_sha256='test-only') for name in ('a', 'b')]
    assert torch.equal(prepared[0].sample.inputs['lig_atom_pos_seed'],
                       prepared[1].sample.inputs['lig_atom_pos_seed'])


def test_explicit_prepared_seed_rebuild_matches_default(raw, tmp_path):
    from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
    from multiflowdock.chemistry.torsion_v2.conformer import build_canonical_conformer_candidate
    canonical, _ = build_torsion_v2_topology(Chem.MolFromSmiles('CCCO'))
    seed = build_canonical_conformer_candidate(canonical)
    prepared = prepare_raw_input(FIXTURE, tmp_path / 'prepared', smiles='CCCO',
        esm_embedder=FakeESM(), esm_model_sha256='test-only', prepared_seed=seed)
    old = collate_strict_pt_v2([raw.sample]).inputs
    new = collate_strict_pt_v2([prepared.sample]).inputs
    for key, value in old.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(new[key], value, atol=0, rtol=0)


def test_explicit_prepared_seed_rejects_wrong_identity(tmp_path):
    from multiflowdock.chemistry.torsion_v2.conformer import build_canonical_conformer_candidate
    seed = build_canonical_conformer_candidate(Chem.MolFromSmiles('CCN'))
    with pytest.raises(ValueError, match='PREPARED_SEED_IDENTITY_ORDER_OR_COORDINATES_MISMATCH'):
        prepare_raw_input(FIXTURE, tmp_path / 'wrong', smiles='CCCO',
            esm_embedder=FakeESM(), esm_model_sha256='test-only', prepared_seed=seed)


def test_explicit_center_and_empty_pocket(raw):
    batch = collate_strict_pt_v2([raw.sample]).inputs
    with pytest.raises(ValueError, match='CONTAINS_NO_RESIDUES'):
        supplied_pocket(batch, [1000., 0., 0.], 1.)
    mask = torch.ones(len(batch['prot_res_pos']), dtype=torch.bool)
    a = build_inference_state(batch, mask, generator=torch.Generator().manual_seed(1),
                              initial_center=torch.zeros(1, 3))
    b = build_inference_state(batch, mask, generator=torch.Generator().manual_seed(1),
                              initial_center=torch.tensor([[10., 0., 0.]]))
    torch.testing.assert_close(b.lig_atom_pos - a.lig_atom_pos,
                              torch.tensor([10., 0., 0.]).expand_as(a.lig_atom_pos))


def test_actual_static_input_adapter(raw):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    from evaluate_static_trunk_dynamic_init import frozen_item
    from evaluate_static_gate12_u8_decision import prepare_batch, static_kwargs
    cfg = SimpleNamespace(static_ligand_seed_source='rdkit_min_energy_sidecar',
                          static_workspace8_stage='FULL')
    kwargs = static_kwargs(prepare_batch(frozen_item(raw.sample), torch.device('cpu')),
                           torch.device('cpu'), cfg)
    torch.testing.assert_close(kwargs['prot_res_pos'], raw.sample.inputs['prot_res_pos'])
    assert kwargs['workspace8_stage'] == 'FULL'
    assert not any(k.startswith('target_') for k in kwargs)


def test_unreproducible_protein_conect_is_rejected_instead_of_injected(tmp_path):
    path = tmp_path / 'linked.pdb'
    path.write_text(FIXTURE.read_text().replace('END', 'CONECT    4    6\nEND'), encoding='utf-8')
    with pytest.raises(ValueError, match='RAW_EXPLICIT_PROTEIN_CONNECTION_NOT_REPRESENTED'):
        prepare_raw_input(path, tmp_path / 'input', smiles='CCO',
                          esm_embedder=FakeESM(), esm_model_sha256='test-only')


def test_rollout_raw_input_zero_velocity_and_center(raw, tmp_path):
    from multiflowdock.dynamic_v2.contracts import DynamicV2Output
    from multiflowdock.dynamic_v2.rollout import rollout_dynamic_v2

    class ZeroModel(torch.nn.Module):
        def forward(self, batch, state, pocket, *, static_context=None):
            assert static_context is None
            assert not any(k.startswith('target_') for k in batch)
            return DynamicV2Output(*[torch.zeros_like(value) for value in (
                state.lig_translation, state.lig_translation, state.lig_torsion,
                state.prot_frame_translation, state.prot_frame_translation, state.prot_chi)])

    batch = collate_strict_pt_v2([raw.sample]).inputs
    mask, center = supplied_pocket(batch, [1., 2., 3.], 12.)
    initial = build_inference_state(batch, mask, initial_center=center,
                                    generator=torch.Generator().manual_seed(5))
    model = ZeroModel().train()
    final = rollout_dynamic_v2(model, batch, mask, steps=3, initial_center=center,
                               generator=torch.Generator().manual_seed(5))
    assert model.training
    torch.testing.assert_close(initial.lig_atom_pos, final.lig_atom_pos)
    assert torch.isfinite(final.prot_atom_pos).all()
    write_prediction(raw, final.prot_atom_pos, final.lig_atom_pos, tmp_path / 'rollout')
