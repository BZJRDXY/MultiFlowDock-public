from __future__ import annotations

import math

import torch
import pytest

from multiflowdock.data_v2.scientific_audit import (
    chi_angle_replay_error,
    chi_coordinate_replay_error,
    protein_mapping_frame_checks,
    peptide_cn_distances,
    replay_protein_frame_and_chi,
)


def test_chi_replay_uses_each_declared_period():
    # Equivalent under pi symmetry, but NOT equivalent for ordinary 2*pi chi.
    period = torch.tensor([math.pi, 2 * math.pi, 2 * math.pi], dtype=torch.float64)
    apo = torch.tensor([0., 0., 0.7], dtype=torch.float64)
    target = torch.tensor([math.pi, math.pi, 0.7 - 2 * math.pi], dtype=torch.float64)
    error = chi_angle_replay_error(apo, torch.zeros_like(apo), target, period)
    assert torch.allclose(error, torch.tensor([0., math.pi, 0.], dtype=torch.float64), atol=1e-12)


@pytest.mark.parametrize("period", [0., -1., float("nan"), float("inf")])
def test_invalid_chi_period_is_not_silently_wrapped(period):
    zero = torch.zeros(1, dtype=torch.float64)
    with pytest.raises(ValueError, match="NONPOSITIVE|NONFINITE"):
        chi_angle_replay_error(zero, zero, zero, torch.tensor([period]))


def test_chi_replay_rejects_broadcasted_periods():
    with pytest.raises(ValueError, match="CHI_REPLAY_SHAPE"):
        chi_angle_replay_error(torch.zeros(2), torch.zeros(2), torch.zeros(2), torch.ones(1))


def test_frame_then_chi_oracle_replay_moves_only_declared_atoms() -> None:
    atom_pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    frame, frame_chi = replay_protein_frame_and_chi(
        atom_pos_apo=atom_pos,
        atom_res_index=torch.zeros((4,), dtype=torch.long),
        apo_res_pos=torch.zeros((1, 3), dtype=torch.float64),
        target_res_translation=torch.tensor([[0.0, 0.0, 1.0]]),
        target_res_rotation=torch.zeros((1, 3)),
        frame_valid_mask=torch.ones((1,), dtype=torch.bool),
        chi_delta=torch.tensor([math.pi / 2.0], dtype=torch.float64),
        chi_axis_bonds=torch.tensor([[0, 1]], dtype=torch.long),
        chi_group_index=torch.tensor([2, 3], dtype=torch.long),
        chi_group_cid=torch.tensor([0, 0], dtype=torch.long),
        chi_valid_mask=torch.ones((1,), dtype=torch.bool),
    )
    assert torch.allclose(frame[:, 2], torch.ones((4,), dtype=torch.float64))
    assert torch.allclose(frame_chi[:2], frame[:2], atol=1e-8)
    assert torch.allclose(
        frame_chi[2], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=1e-8
    )


def test_mapping_is_not_frame_availability_and_valid_frame_errors_still_fail():
    kwargs = dict(
        residue_pos=torch.tensor([[1., 2., 3.], [4., 5., 6.]]),
        frame_origin=torch.tensor([[1., 2., 3.], [0., 0., 0.]]),
        input_frame_valid=torch.tensor([True, False]),
        common_res=torch.tensor([True, True]),
        atom_res_index=torch.tensor([0, 1]),
        atom_target_valid=torch.tensor([True, True]),
    )
    # Mapped residue #1 lacks an N/CA/C frame but retains atom target labels.
    assert all(protein_mapping_frame_checks(**kwargs).values())
    kwargs['frame_origin'][0, 0] += 1
    assert not protein_mapping_frame_checks(**kwargs)['input_frame_origins_match']
    kwargs['common_res'][1] = False
    assert not protein_mapping_frame_checks(**kwargs)['atom_target_subset_of_mapped']


@pytest.mark.parametrize('physical_angle', [0., 0.7, -1.2, math.pi - 0.01])
def test_real_pt_producer_frame_chi_targets_close_in_coordinates(physical_angle):
    # Build actual serialized target semantics; do NOT invent angle labels that
    # happen to agree with the legacy rotation helper.
    from scripts.check_pt_v2_schema_v5_contract import _atom_payload, _alignment, PROJECT
    from multiflowdock.data_v2.pt_schema_v2 import (
        build_protein_geometry_input, build_strict_protein_targets,
    )
    from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta
    from multiflowdock.geometry.so3_torch import axis_angle_to_matrix

    atom, flex = build_protein_geometry_input(
        _atom_payload(), apo_pdb=PROJECT / 'tests/data_v2/fixtures/minimal_ser_ala.pdb',
    )
    xyz = torch.tensor(atom['prot_atom_pos_apo'], dtype=torch.float64)
    axis = torch.tensor(flex['prot_chi_axis'])
    group = torch.tensor(flex['prot_chi_group_index'])
    ptr = torch.tensor(flex['prot_chi_group_ptr'])
    physical_target = apply_protein_chi_delta(
        xyz, torch.tensor([physical_angle], dtype=torch.float64), axis, group, ptr,
    )
    rotation = axis_angle_to_matrix(torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64))
    physical_target = physical_target @ rotation.T + torch.tensor([0.3, 0.5, -0.7])
    endpoint, _ = build_strict_protein_targets(
        atom_input=atom, flex_input=flex, alignment=_alignment(physical_target.numpy()),
    )
    kwargs = dict(
        atom_pos_apo=xyz, atom_res_index=torch.tensor(atom['prot_atom_res_index']),
        apo_res_pos=torch.tensor(flex['prot_res_frame_apo_t']),
        target_res_translation=torch.tensor(endpoint['target_res_frame_delta_trans']),
        target_res_rotation=torch.tensor(endpoint['target_res_frame_delta_rotvec']),
        frame_valid_mask=torch.tensor(endpoint['target_res_frame_valid']),
        chi_delta=torch.tensor(endpoint['target_chi_delta_rad']),
        chi_axis_bonds=axis, chi_group_index=group,
        chi_group_cid=torch.zeros(len(group), dtype=torch.long),
        chi_valid_mask=torch.tensor(endpoint['target_chi_valid']),
    )
    _, replay = replay_protein_frame_and_chi(**kwargs)
    assert torch.allclose(replay, physical_target, atol=1e-6, rtol=0)
    quads = torch.tensor(flex['prot_chi_quad'])
    targets = torch.tensor(endpoint['target_chi_rad'], dtype=torch.float64)
    periods = torch.tensor(flex['prot_chi_period_rad'], dtype=torch.float64)
    valid = torch.tensor(endpoint['target_chi_valid']).bool()
    errors = chi_coordinate_replay_error(replay, quads, targets, periods, valid)
    assert float(errors.max()) < 1e-6
    if physical_angle != 0:
        # Simulate the old wrong-sign call. Scalar apo+delta closure still
        # passes, but the NEW coordinate check must catch it.
        _, wrong = replay_protein_frame_and_chi(
            **{**kwargs, 'chi_delta': -kwargs['chi_delta']},
        )
        wrong_errors = chi_coordinate_replay_error(wrong, quads, targets, periods, valid)
        assert float(wrong_errors.max()) > 1e-3


def test_coordinate_check_handles_pi_period_and_rejects_degenerate_active_quad():
    from multiflowdock.data_v2.pt_schema_v2 import _dihedral_rad
    xyz = torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 0., 1.]])
    quad = torch.tensor([[0, 1, 2, 3]])
    theta = _dihedral_rad(xyz.numpy())
    target = torch.tensor([theta + math.pi], dtype=torch.float64)
    valid = torch.tensor([True])
    assert chi_coordinate_replay_error(
        xyz, quad, target, torch.tensor([math.pi], dtype=torch.float64), valid,
    ).item() < 1e-6
    assert chi_coordinate_replay_error(
        xyz, quad, target, torch.tensor([2 * math.pi], dtype=torch.float64), valid,
    ).item() > 3.
    xyz[0] = xyz[1]
    with pytest.raises(ValueError, match='DIHEDRAL_DEGENERATE'):
        chi_coordinate_replay_error(xyz, quad, target, torch.ones(1), valid)
    assert chi_coordinate_replay_error(
        xyz, quad, target, torch.ones(1), ~valid,
    ).numel() == 0


def test_sequential_nested_chi_groups_close_without_double_applying_upstream_rotation():
    from multiflowdock.data_v2.pt_schema_v2 import _dihedral_rad
    from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta
    xyz = torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.],
                        [1., 1., 1.], [2., 1., 1.]], dtype=torch.float64)
    quads = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    axes = quads[:, 1:3]
    groups = torch.tensor([2, 3, 4, 3, 4])
    ptr = torch.tensor([0, 3, 5])
    target = apply_protein_chi_delta(xyz, torch.tensor([0.7, -0.4]), axes, groups, ptr)
    theta = lambda x: torch.tensor([_dihedral_rad(x.numpy()[q]) for q in quads.tolist()])
    delta = (theta(target) - theta(xyz) + math.pi) % (2 * math.pi) - math.pi
    _, replay = replay_protein_frame_and_chi(
        atom_pos_apo=xyz, atom_res_index=torch.zeros(5, dtype=torch.long),
        apo_res_pos=torch.zeros(1, 3), target_res_translation=torch.zeros(1, 3),
        target_res_rotation=torch.zeros(1, 3), frame_valid_mask=torch.ones(1, dtype=torch.bool),
        chi_delta=delta, chi_axis_bonds=axes, chi_group_index=groups,
        chi_group_cid=torch.tensor([0, 0, 0, 1, 1]), chi_valid_mask=torch.ones(2, dtype=torch.bool),
    )
    assert torch.allclose(replay, target, atol=1e-6, rtol=0)


@pytest.mark.parametrize('missing_frame', ['input', 'target'])
def test_sample_audit_real_protein_producer_adapter_and_incomplete_frame(monkeypatch, missing_frame):
    import numpy as np
    from types import SimpleNamespace
    from scripts.check_pt_v2_schema_v5_contract import _atom_payload, _alignment, PROJECT
    from multiflowdock.data_v2 import loader as loader_module
    from multiflowdock.data_v2.pt_schema_v2 import build_protein_geometry_input, build_strict_protein_targets
    from multiflowdock.data_v2.scientific_audit import _audit_one, _audit_loaded
    from multiflowdock.graphs.protein_graph import build_protein_residue_graph

    fixture = PROJECT / 'tests/data_v2/fixtures/minimal_ser_ala.pdb'
    payload = _atom_payload()
    payload['prot_atom_is_sidechain'] = np.array([0, 0, 0, 1, 1, 0, 0, 0])
    if missing_frame == 'input':
        payload['prot_atom_name'][5] = 'O'  # ALA has a CA but no N frame atom.
    atom, flex = build_protein_geometry_input(payload, apo_pdb=fixture)
    alignment = _alignment(atom['prot_atom_pos_apo'])
    if missing_frame == 'target':
        alignment['protein_atom_holo_valid'][5] = 0
    endpoint, provenance = build_strict_protein_targets(
        atom_input=atom, flex_input=flex, alignment=alignment,
    )
    graph = build_protein_residue_graph(str(fixture), preserve_pdb_residue_order=True)
    graph.update(lig_atom_feat=torch.zeros(3, 1), lig_atom_pos_seed=torch.zeros(3, 3),
                 ligand_identity_uid='lig', ligand_atom_order_uid='order')
    # Ligand seed/reachability is orthogonal to this protein regression. Use a
    # minimal valid ligand view; protein producer, adapter and audit are real.
    monkeypatch.setattr(loader_module, '_validated_canonical_seed', lambda _: (torch.zeros(3, 3), 0.))
    reachability = dict.fromkeys([
        'rigid_only_rmsd', 'rigid_only_symmetry_rmsd', 'target_theta_replay_rmsd',
        'target_theta_replay_symmetry_rmsd', 'optimized_reachable_rmsd',
        'optimized_reachable_symmetry_rmsd', 'forward_reverse_error',
        'torsion_order_error', 'bond_length_max_abs_error', 'bond_angle_max_abs_error_rad',
    ], 0.)
    targets = {**endpoint, **provenance, 'target_ligand_identity_uid': 'lig',
               'target_ligand_atom_order_uid': 'order', 'torsion_v2_reachability': reachability}
    targets.pop('protein_residue_order_uid')
    targets.pop('protein_atom_order_uid')
    artifacts = dict(input_graph=graph, ligand_static_chemistry_input={}, protein_esm_input={},
                     protein_atom_input=atom, protein_flex_topology_input=flex,
                     protein_endpoint_target=endpoint, alignment_target_provenance=provenance,
                     target_graph={'target_lig_atom_pos_holo_apo': torch.zeros(3, 3),
                                   'target_lig_atom_pos_reachable_projection': torch.zeros(3, 3)})
    sample = SimpleNamespace(artifacts=artifacts, targets=targets)
    manifest = dict(raw_sample_id='fixture', sample_uid='sample', ligand_identity_uid='lig',
                    ligand_atom_order_uid='order', qc={'ligand_v2_reachable_projection_rmsd': 0.})
    fake_loader = SimpleNamespace(_manifest=lambda _: (fixture.parent, manifest), load_index=lambda _: sample)
    row = _audit_one(fake_loader, 0, peptide_fracture_cutoff=2.)
    assert row['contract_ok'], row['contract_failures']
    # The fused path must produce precisely the old scientific result without
    # loading the same sample again (real protein producer/adapter/replay).
    assert _audit_loaded(fixture.parent, manifest, sample, peptide_fracture_cutoff=2.) == row
    assert row['protein']['mapped_residue_n'] == 2
    assert row['protein']['frame_target_valid_n'] == 1
    assert row['protein']['frame_target_coverage_mapped_res'] == 0.5
    expected_chi = int((endpoint['target_chi_valid'] & flex['prot_chi_action_valid']).sum())
    assert row['protein']['chi_coordinate_oracle_evaluable_n'] == expected_chi
    if expected_chi:
        assert row['protein']['chi_coordinate_oracle_max_abs_error_rad'] < 1e-5
    else:
        assert row['protein']['chi_coordinate_oracle_max_abs_error_rad'] is None

    # Preserve fail-closed behavior for genuine valid-frame corruption.
    flex['prot_res_frame_apo_t'][0, 0] += 1
    row = _audit_one(fake_loader, 0, peptide_fracture_cutoff=2.)
    assert 'INPUT_ALIGNMENT_APO_RES_ORDER_MISMATCH' in row['contract_failures']


def test_peptide_continuity_uses_only_sequence_adjacent_residues() -> None:
    keys = ["A:1::C", "A:2::N", "A:4::N"]
    distances, missing, numbering_gaps = peptide_cn_distances(
        atom_keys=keys,
        atom_res_index=torch.tensor([0, 1, 2]),
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.33, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        atom_valid=torch.ones((3,), dtype=torch.bool),
        residue_chains=["A", "A", "A"],
        residue_resseq=[1, 2, 4],
        residue_icodes=["", "", ""],
    )
    assert torch.allclose(distances, torch.tensor([1.33], dtype=torch.float64))
    assert missing == 0
    assert numbering_gaps == 1


@pytest.mark.parametrize('corruption', ['none', 'root', 'output', 'count', 'status', 'contract'])
def test_scientific_reuse_requires_hash_bound_complete_pass(tmp_path, corruption):
    import json
    from multiflowdock.data_v2.scientific_audit import (
        SCIENTIFIC_AUDIT_CONTRACT, reuse_verified_scientific_evidence,
    )
    from multiflowdock.data_v2_candidate.identity import sha256_file
    source, out = tmp_path / 'prior', tmp_path / 'new'
    source.mkdir()
    root = tmp_path / 'root_manifest.json'
    root.write_text('{}', encoding='utf-8')
    root_sha = sha256_file(root)
    summary = dict(status='PASS', contract_version=SCIENTIFIC_AUDIT_CONTRACT,
                   sample_n=41, contract_ok_n=41, contract_bad_n=0)
    if corruption == 'count':
        summary['sample_n'] = 40
    if corruption == 'status':
        summary['status'] = 'FAIL'
    if corruption == 'contract':
        summary['contract_version'] = 'old-wrong-sign-audit'
    config = dict(pt_root_manifest_sha256=root_sha, selected_sample_n=41, limit=0,
                  fixed_sample_manifest_sha256='')
    (source / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
    (source / 'run_config.json').write_text(json.dumps(config), encoding='utf-8')
    (source / 'sample_audit.jsonl').write_text('{}\n', encoding='utf-8')
    (source / 'sample_audit.tsv').write_text('fixture\n', encoding='utf-8')
    hashes = dict(contract_version=SCIENTIFIC_AUDIT_CONTRACT,
                  input=dict(pt_root_manifest_sha256=root_sha),
                  outputs={p.name: sha256_file(p) for p in source.iterdir()})
    (source / 'evidence_hashes.json').write_text(json.dumps(hashes), encoding='utf-8')
    if corruption == 'root':
        root.write_text('{"different":true}', encoding='utf-8')
    if corruption == 'output':
        (source / 'summary.json').write_text('{}', encoding='utf-8')
    if corruption != 'none':
        with pytest.raises(ValueError, match='SCIENTIFIC_REUSE_'):
            reuse_verified_scientific_evidence(source, out, root_manifest=root, expected_sample_n=41)
        assert not out.exists()
    else:
        result = reuse_verified_scientific_evidence(source, out, root_manifest=root, expected_sample_n=41)
        assert result['status'] == 'VERIFIED_REUSED_NOT_RERUN'
        assert (out / 'summary.json').read_bytes() == (source / 'summary.json').read_bytes()
        with pytest.raises(FileExistsError):
            reuse_verified_scientific_evidence(source, out, root_manifest=root, expected_sample_n=41)
