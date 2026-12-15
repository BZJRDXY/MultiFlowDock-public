"""CPU exercise of production AIDocking -> PT TARGET -> published root."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import json
import math

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from multiflowdock.coflowdock.apo2mol import (
    _build_apo_holo_residue_mapping,
    read_residue_atom_table,
)
from multiflowdock.data_v2 import loader, pt_builder
from multiflowdock.data_v2.aidocking import build_aidocking_v2_root
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2_candidate.discovery import DatasetKind


class FixtureESM:
    dim = 1280
    device = 'cpu'

    def __init__(self, *, model_path, **kwargs):
        self.model_path = model_path

    def embed(self, seq):
        return SimpleNamespace(emb=torch.zeros(len(seq), self.dim), dim=self.dim)


def _write_model(path, chains):
    # Coordinate toy, using real PDB residue/atom identities and noncollinear frames.
    lines = []
    for slot, label, sequence, shift in chains:
        for n, residue in enumerate(sequence, 1):
            x, y, z = 2.8 * n, 2 * math.sin(n * .58), 1.8 * math.cos(n * .58)
            x += slot * 3 + shift[0]
            y += slot * 29 + shift[1]
            z += slot * 6 + shift[2]
            for name, (dx, dy, dz) in {
                'N': (-1., .55, .1), 'CA': (0., 0., 0.), 'C': (1., .6, -.2),
                'O': (1.2, 1.4, -.3), 'CB': (-.1, -.9, 1.),
            }.items():
                if residue is None or (residue == 'GLY' and name == 'CB'):
                    continue
                lines.append(f'ATOM  {len(lines)+1:5d} {name:>4s} {residue:3s} {label}{n:4d}    '
                             f'{x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}  1.00 20.00          {name[0]:>2s}\n')
    path.write_text(''.join(lines) + 'END\n', encoding='ascii')


def _fixture_source(tmp_path, apo_chains, holo_chains):
    raw = tmp_path / 'raw/fixture1'
    raw.mkdir(parents=True)
    _write_model(raw / 'receptor_apo_prot.pdb', apo_chains)
    _write_model(raw / 'receptor_holo_prot.pdb', holo_chains)
    ligand = Chem.AddHs(Chem.MolFromSmiles('CCO'))
    assert AllChem.EmbedMolecule(ligand, randomSeed=17) == 0
    ligand = Chem.RemoveHs(ligand)
    (raw / 'ligand.sdf').write_text(Chem.MolToMolBlock(ligand) + '\n$$$$\n', encoding='ascii')
    source = tmp_path / 'aidocking'
    report = build_aidocking_v2_root(raw_root=raw.parent, output_root=source,
                                    dataset=DatasetKind.APO2MOL, release='mapping-regression-v1')
    assert report['n_published'] == 1, report
    return source


def _publish(monkeypatch, source, tmp_path):
    # Only ESM inference is a fixture. Its actual sidecar writer is exercised.
    load = pt_builder._load_script_module

    def load_module(name, filename):
        if name == 'mfd_data_v2_shared_esm_builder':
            return SimpleNamespace(ESM2Embedder=FixtureESM)
        return load(name, filename)

    monkeypatch.setattr(pt_builder, '_load_script_module', load_module)
    weights = tmp_path / 'fixture-esm.pt'
    weights.write_bytes(b'ESM CPU fixture; no pretrained weights')
    return pt_builder.build_pt_v2_root(aidocking_root=source, output_root=tmp_path / 'pt',
                                       esm_model_path=weights, esm_device='cpu')


@pytest.mark.parametrize('status', [
    'INSUFFICIENT_BASELINE_CHAIN_POINTS',
    'NO_STRONG_GEOMETRIC_REPAIR_WITNESS',
])
@pytest.mark.parametrize('skip_preflight', [False, True], ids=['normal', 'target_gate'])
def test_unresolved_mapping_cannot_publish_training_root(tmp_path, monkeypatch, status, skip_preflight):
    sequence = ['ALA'] * 24
    apo = [(0, 'A', sequence, (0, 0, 0)), (1, 'B', sequence, (0, 0, 0)),
           (2, 'C', sequence, (0, 0, 0))]
    # A and B chain names are swapped. The two cases defeat the old repair for
    # different reasons, while its baseline remains high-coverage and injective.
    holo = [(0, 'B', sequence, (0, 0, 0)), (2, 'C', sequence, (0, 0, 0))]
    if status == 'INSUFFICIENT_BASELINE_CHAIN_POINTS':
        holo.append((1, 'A', ['GLY'] * 3 + sequence[3:], (0, 0, 0)))
    else:
        holo.append((1, 'A', sequence, (0, 0, 20)))
    source = _fixture_source(tmp_path, apo, holo)
    sample = source / 'samples/fixture1'
    a = read_residue_atom_table(sample / 'input/apo.pdb')
    h = read_residue_atom_table(sample / 'target/holo.pdb')
    mapping, meta = _build_apo_holo_residue_mapping(a, h, list(a))
    assert meta['assembly_mapping']['status'] == status, meta
    assert not meta['assembly_mapping']['changed']
    assert len(set(mapping.values())) == len(mapping) >= .8 * len(a)
    assert mapping['A', 12, '_'][0] == 'A'  # Fixture's physical chain A is labeled B in holo.
    if skip_preflight:
        # Exercise the guard in the real TARGET sidecar writer independently.
        monkeypatch.setattr(pt_builder, '_check_protein_mapping_before_seed', lambda *_: None)

    root = tmp_path / 'pt'
    try:
        _publish(monkeypatch, source, tmp_path)
    except RuntimeError as exc:
        assert 'PT_V2_BUILD_FAILED' in str(exc)
    else:
        sample = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING).load_index(0)
        assert sample.targets is not None
        pytest.fail(f'{status}: old fallback published a strict-loadable training TARGET and root')
    report = json.loads((root / 'build_report.json').read_bytes())
    assert report['n_published'] == 0 and report['n_failed'] == 1
    assert report['failures'][0]['reason'].endswith(f'APO_HOLO_ASSEMBLY_MAPPING_UNRESOLVED:{status}')
    assert not (root / 'root_manifest.json').exists()
    assert not list(root.rglob('target_graph.pt'))


def test_unaccounted_input_chain_blocks_supervision(tmp_path, monkeypatch):
    ala, gly = ['ALA'] * 24, ['GLY'] * 24
    apo = [(0, 'A', ala, (0, 0, 0)), (1, 'B', gly, (0, 0, 0)),
           (2, 'C', ['SER'] * 8, (0, 0, 0))]
    # The two observed chains alone cover 48/56 INPUT residues. Without source
    # evidence for C, the builder cannot decide why its entire slot is absent.
    source = _fixture_source(tmp_path, apo, apo[:2])
    with pytest.raises(RuntimeError, match='PT_V2_BUILD_FAILED'):
        _publish(monkeypatch, source, tmp_path)
    root = tmp_path / 'pt'
    report = json.loads((root / 'build_report.json').read_bytes())
    assert report['failures'][0]['reason'].endswith(
        'APO_HOLO_ASSEMBLY_MAPPING_UNRESOLVED:BASELINE_CHAIN_SLOT_INCOMPLETE'
    )
    assert not (root / 'root_manifest.json').exists()


@pytest.mark.parametrize('scenario', ['single', 'multichain', 'large_motion_and_gap'])
def test_confirmed_fixture_mapping_publishes_unchanged_target_contract(tmp_path, monkeypatch, scenario):
    ala = ['ALA'] * 24
    apo = [(0, 'A', ala, (0, 0, 0))]
    holo = [(0, 'A', ala, (11, -4, 3))]
    expected_status = 'SINGLE_CHAIN_UNCHANGED'
    expected_chains = {'A': 'A'}
    if scenario != 'single':
        gly = ['GLY'] * 24
        apo.append((1, 'B', gly, (0, 0, 0)))
        holo.append((1, 'B', gly, (11, -4, 3)))
        expected_status = 'NO_REPEATED_COMPATIBLE_CHAINS'
        expected_chains['B'] = 'B'
    if scenario == 'large_motion_and_gap':
        # Fixture construction fixes the correspondence independent of the fit:
        # chain B receives a relative 18 A displacement and has no residue 9.
        holo[-1] = (1, 'B', gly[:8] + [None] + gly[9:], (11, 14, 3))
    source = _fixture_source(tmp_path, apo, holo)
    report = _publish(monkeypatch, source, tmp_path)
    assert report['n_published'] == 1 and not report['failures']
    root = tmp_path / 'pt'
    train_sample = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING).load_index(0)
    train_batch = collate_strict_pt_v2([train_sample])
    inputs, targets = train_sample.inputs, train_sample.targets
    assert train_batch.targets is not None and targets is not None
    assert targets['target_mapping_assembly_evidence']['status'] == expected_status
    assert not targets['target_mapping_assembly_evidence']['changed']
    assert targets['target_ligand_identity_uid'] == inputs['ligand_identity_uid']
    assert targets['target_ligand_atom_order_uid'] == inputs['ligand_atom_order_uid']
    atom_input = train_sample.artifacts['protein_atom_input']
    endpoint = train_sample.artifacts['protein_endpoint_target']
    for key in ('protein_atom_order_uid', 'protein_residue_order_uid'):
        assert endpoint[key] == atom_input[key]

    source_sample = source / 'samples/fixture1'
    rot = np.asarray(targets['target_alignment_R'])
    shift = np.asarray(targets['target_alignment_t'])
    assert np.linalg.det(rot) == pytest.approx(1., abs=2e-6)
    source_holo = read_residue_atom_table(source_sample / 'target/holo.pdb')
    target_sdf = (source_sample / 'target/ligand_holo_target.sdf').read_bytes()
    source_ligand = next(Chem.ForwardSDMolSupplier(BytesIO(target_sdf)))
    lig_order = np.asarray(inputs['ligand_canonical_heavy_to_artifact_atom'])
    lig_xyz = source_ligand.GetConformer().GetPositions()[lig_order]
    np.testing.assert_allclose(targets['target_lig_atom_pos_holo_apo'], lig_xyz @ rot.T + shift, atol=2e-5)

    gap = scenario == 'large_motion_and_gap'
    for i, res_id in enumerate(inputs['prot_res_ids']):
        chain, number, _, _ = res_id.split(':')
        missing = gap and (chain, int(number)) == ('B', 9)
        mapping = targets['target_mapped_holo_res_keys'][i]
        if missing:
            assert mapping == ''
            assert not targets['target_res_frame_valid'][i]
            assert targets['target_res_frame_loss_weight'][i] == 0
        else:
            assert mapping == f'{expected_chains[chain]}:{number}:_'
    for i, name in enumerate(inputs['prot_atom_name']):
        residue = inputs['prot_atom_res_index'][i]
        mapping = targets['target_mapped_holo_res_keys'][residue]
        assert bool(targets['target_prot_atom_valid'][i]) == bool(mapping)
        if mapping:
            chain, number, icode = mapping.split(':')
            xyz = source_holo[chain, int(number), icode]['atoms'][name.strip()]
            np.testing.assert_allclose(targets['target_prot_atom_pos_holo_aligned'][i], xyz @ rot.T + shift, atol=2e-5)
    if gap:
        # Inter-chain distance is independent of the shared alignment gauge.
        res_ids = inputs['prot_res_ids']
        pair = [res_ids.index('A:10:_:ALA'), res_ids.index('B:10:_:GLY')]
        ca_rows = [i for i, name in enumerate(inputs['prot_atom_name'])
                   if name.strip() == 'CA' and int(inputs['prot_atom_res_index'][i]) in pair]
        apo_pair = np.asarray(inputs['prot_atom_pos_apo'])[ca_rows]
        holo_pair = np.asarray(targets['target_prot_atom_pos_holo_aligned'])[ca_rows]
        apo_distance = np.linalg.norm(apo_pair[0] - apo_pair[1])
        holo_distance = np.linalg.norm(holo_pair[0] - holo_pair[1])
        assert holo_distance - apo_distance > 17.

    hash_file = loader.sha256_file
    load_pt = torch.load

    def input_path_only(path):
        assert 'target' not in Path(path).parts, path

    def hash_input(path):
        input_path_only(path)
        return hash_file(path)

    def load_input(path, **kwargs):
        input_path_only(path)
        return load_pt(path, **kwargs)

    monkeypatch.setattr(loader, 'sha256_file', hash_input)
    monkeypatch.setattr(torch, 'load', load_input)
    input_sample = StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY).load_index(0)
    input_batch = collate_strict_pt_v2([input_sample])
    assert input_sample.targets is None and input_batch.targets is None
    assert all(not path.startswith('target/') for path in input_sample.opened_artifacts)
    for name in ('prot_atom_pos_apo', 'lig_atom_pos_seed'):
        np.testing.assert_array_equal(input_sample.inputs[name], inputs[name])
