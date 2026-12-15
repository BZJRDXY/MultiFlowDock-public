"""Exercise the CLI orchestration with real FM/decoder/loss on CPU.

Only the external PT store and V3 network are substituted; these tests do not
claim a real-checkpoint CUDA or NCCL validation.
"""
import importlib.util
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from multiflowdock.dynamic_v2.contracts import DynamicV2Config, DynamicV2Output
from multiflowdock.dynamic_v2.evaluation import (
    assert_finite_output,
    assert_finite_state,
    ligand_automorphism_permutations,
    ligand_rotation_path_consistency,
    ligand_symmetry_pose_rmsd,
    ligand_symmetry_errors,
)
from multiflowdock.dynamic_v2.state import build_fm_training_state, build_inference_state


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[2]
entry = _load_file("dynamic_eval_entry", ROOT / "scripts/evaluate_dynamic_v2_fixed_subset.py")
state_fixture = _load_file("dynamic_state_fixture", Path(__file__).with_name("test_state_contract.py"))


def _packed():
    inputs, targets = state_fixture._fixture()
    inputs.update(
        sample_uid=["fixture-uid"], complex_id=["fixture"],
        prot_atom_name=["CA", "C", "O", "N", "CA", "C"],
        prot_chi_period_rad=torch.full((1,), 2 * torch.pi),
    )
    targets.update(
        target_res_frame_loss_weight=torch.ones(2),
        target_chi_loss_weight=torch.ones(1),
        target_res_frame_t=(
            inputs["prot_res_frame_apo_t"] + targets["target_res_frame_delta_trans"]
        ),
        target_prot_atom_valid=torch.ones(6, dtype=torch.bool),
        target_prot_atom_pos_holo_aligned=inputs["prot_atom_pos_apo"] + .25,
    )
    return SimpleNamespace(inputs=inputs, targets=targets)


def test_improved_fraction_reads_real_nested_rows():
    rows = [
        {"rollout": {"before": 4., "after": 1.}},
        {"rollout": {"before": 2., "after": 3.}},
        {"rollout": {"before": None, "after": None}},
    ]
    assert entry._fraction_better(rows, "after", "before") == .5


def test_ligand_sensitivity_preserves_state_and_measures_response():
    from multiflowdock.dynamic_v2.evaluation import ligand_intervention_sensitivity
    from multiflowdock.dynamic_v2.state import decode_state_coordinates
    packed = _packed()
    packed.inputs["prot_chi_res_index"] = torch.tensor([0])
    pocket = torch.ones(2, dtype=torch.bool)
    state, _ = build_fm_training_state(packed.inputs, packed.targets, pocket,
        time=.5, generator=torch.Generator().manual_seed(31))
    teacher, _ = build_fm_training_state(packed.inputs, packed.targets, pocket,
        time=.5, generator=torch.Generator().manual_seed(32))
    endpoint, _ = build_fm_training_state(packed.inputs, packed.targets, pocket,
        time=1., generator=torch.Generator().manual_seed(31))
    snapshots = {k: v.clone() for k, v in vars(state).items() if torch.is_tensor(v)}

    class Capture(torch.nn.Module):
        def forward(self, *args):
            return None

    class Sensitive(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Capture()
            self.calls = 0
        def forward(self, batch, variant, mask):
            self.calls += 1
            for key in snapshots:
                if key.startswith('prot_') or key == 't':
                    assert getattr(variant, key) is getattr(state, key)
            xyz, _ = decode_state_coordinates(batch,
                lig_translation=variant.lig_translation, lig_rotation=variant.lig_rotation,
                lig_torsion=variant.lig_torsion,
                prot_frame_translation=variant.prot_frame_translation,
                prot_frame_rotation=variant.prot_frame_rotation, prot_chi=variant.prot_chi)
            assert torch.allclose(xyz, variant.lig_atom_pos, atol=1e-5)
            self.backbone(None, torch.tensor([0, 1, 2, 3]), None,
                          torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]]))
            amplitude = variant.lig_atom_pos.mean()
            return DynamicV2Output(
                lig_translation_velocity=torch.zeros(1,3), lig_rotation_velocity=torch.zeros(1,3),
                lig_torsion_velocity=torch.zeros(1),
                prot_frame_translation_velocity=torch.ones(2,3)*amplitude,
                prot_frame_rotation_velocity=torch.ones(2,3)*amplitude,
                prot_chi_velocity=torch.ones(1)*amplitude)
    model = Sensitive()
    report = ligand_intervention_sensitivity(model, packed.inputs, state, teacher,
        endpoint, pocket, torch.ones(2,dtype=torch.bool), torch.ones(1,dtype=torch.bool))
    assert model.calls == 4
    assert not model.backbone._forward_pre_hooks
    variants = report['variants']
    assert variants['free']['prediction']['prot_chi']['all']['delta_rms'] == 0
    assert variants['translate_2a']['prediction']['prot_chi']['all']['delta_rms'] > .6
    assert variants['teacher']['graph']['ligand_to_atom'] == 1
    for key, value in snapshots.items():
        assert torch.equal(getattr(state, key), value)


@pytest.mark.parametrize("times", ["nan", "inf", "-0.1", "1.1", ""])
def test_nonfinite_or_invalid_time_grid_rejected(times):
    with pytest.raises(ValueError, match="TIME_GRID_INVALID"):
        entry._parse_times(times)


def test_q0_and_free_step_use_only_inputs_with_fixed_generator():
    packed = _packed()
    pocket = torch.ones(2, dtype=torch.bool)
    inference = build_inference_state(packed.inputs, pocket, generator=torch.Generator().manual_seed(31))
    training, _ = build_fm_training_state(
        packed.inputs, packed.targets, pocket, time=0., generator=torch.Generator().manual_seed(31))
    assert torch.allclose(inference.lig_atom_pos, training.lig_atom_pos, atol=1e-6)
    assert torch.allclose(inference.prot_atom_pos, training.prot_atom_pos, atol=1e-6)
    assert_finite_state(inference)
    with pytest.raises(RuntimeError, match="NONFINITE_STATE:prot_chi"):
        assert_finite_state(replace(inference, prot_chi=torch.tensor([float("nan")])))


def test_oracle_ligand_replacement_preserves_protein_state():
    packed = _packed()
    pocket = torch.ones(2, dtype=torch.bool)
    source = build_inference_state(
        packed.inputs, pocket, generator=torch.Generator().manual_seed(31)
    )
    teacher, _ = build_fm_training_state(
        packed.inputs, packed.targets, pocket, time=.5,
        generator=torch.Generator().manual_seed(31),
    )
    free = replace(
        source, t=teacher.t,
        prot_chi=source.prot_chi + .2,
        prot_atom_pos=source.prot_atom_pos + .3,
    )
    result = entry._replace_ligand_with_teacher_state(free, teacher)
    assert result.lig_translation is teacher.lig_translation
    assert result.lig_rotation is teacher.lig_rotation
    assert result.lig_torsion is teacher.lig_torsion
    assert result.lig_atom_pos is teacher.lig_atom_pos
    assert result.prot_chi is free.prot_chi
    assert result.prot_atom_pos is free.prot_atom_pos
    assert result.prot_frame_translation_raw is free.prot_frame_translation_raw


def test_rotation_path_consistency_matches_left_geodesic_teacher():
    source_rotvec = torch.tensor([[0.4, -0.2, 0.1]])
    endpoint = state_fixture.so3_exp(torch.tensor([[-0.3, 0.25, 0.15]]))
    source = state_fixture.so3_exp(source_rotvec)
    omega = state_fixture.so3_log(endpoint @ source.transpose(-1, -2))
    time = torch.tensor([0.75])
    current = state_fixture.so3_exp(time[:, None] * omega) @ source
    report = ligand_rotation_path_consistency(
        current, endpoint, omega, time, torch.tensor([True]),
    )
    assert report["velocity_max_abs_error"] == pytest.approx(0.0, abs=2e-6)
    assert report["endpoint_reconstruction_error_rad"] == pytest.approx(0.0, abs=2e-6)


def test_measured_holo_symmetry_pose_relabels_without_alignment():
    target = torch.tensor([[-1., 0., 0.], [1., 0., 0.]])
    predicted = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
    report = ligand_symmetry_pose_rmsd(
        predicted_atom_pos=predicted,
        target_atom_pos=target,
        atom_valid=torch.ones(2, dtype=torch.bool),
        permutations=((0, 1), (1, 0)),
    )
    assert report["canonical_rmsd_a"] == pytest.approx(2.)
    assert report["symmetry_rmsd_a"] == pytest.approx(0.)
    assert report["best_permutation_index"] == 1


def test_candidate_seed_and_sampling_coverage_contract():
    assert entry._candidate_seed(17, 3, 0) == 17 + 3 * 1009
    assert len({entry._candidate_seed(17, 3, candidate) for candidate in range(10)}) == 10
    rows = [
        {"sample_index": 0, "candidate_index": 0, "rollout": {
            "ligand_holo_symmetry_rmsd_initial_a": 1.5,
            "ligand_holo_symmetry_rmsd_final_a": 3.0}},
        {"sample_index": 0, "candidate_index": 1, "rollout": {
            "ligand_holo_symmetry_rmsd_initial_a": 4.0,
            "ligand_holo_symmetry_rmsd_final_a": 1.0}},
        {"sample_index": 1, "candidate_index": 0, "rollout": {
            "ligand_holo_symmetry_rmsd_initial_a": 6.0,
            "ligand_holo_symmetry_rmsd_final_a": 4.0}},
        {"sample_index": 1, "candidate_index": 1, "rollout": {
            "ligand_holo_symmetry_rmsd_initial_a": 7.0,
            "ligand_holo_symmetry_rmsd_final_a": 3.0}},
    ]
    report = entry._sampling_coverage_summary(rows, 2)
    assert report["complex_n_with_all_candidates"] == 2
    assert report["candidate_zero"]["lt2a_n"] == 0
    assert report["all_candidates"]["lt2a_n"] == 1
    assert report["oracle_best_of_k"]["lt2a_n"] == 1
    assert report["initial_oracle_best_of_k"]["lt2a_n"] == 1


def test_symmetry_audit_separates_fixed_order_and_equivalent_rotation():
    Chem = pytest.importorskip("rdkit.Chem")
    mol = Chem.MolFromSmiles("CC")
    permutations, truncated = ligand_automorphism_permutations(mol, max_matches=16)
    assert not truncated
    assert (1, 0) in permutations
    internal = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    endpoint_rotation = torch.eye(3)
    predicted_rotation = state_fixture.so3_exp(torch.tensor([[0.0, 0.0, math.pi]]))[0]
    endpoint = internal.clone()
    predicted = internal @ predicted_rotation.T
    report = ligand_symmetry_errors(
        predicted_atom_pos=predicted,
        endpoint_atom_pos=endpoint,
        endpoint_internal_pos=internal,
        predicted_rotation=predicted_rotation,
        endpoint_rotation=endpoint_rotation,
        atom_valid=torch.ones(2, dtype=torch.bool),
        permutations=permutations,
        search_truncated=truncated,
        rigid_tolerance_a=1e-5,
    )
    assert report["canonical_pose_rmsd_a"] == pytest.approx(2.0)
    assert report["symmetry_pose_rmsd_a"] == pytest.approx(0.0, abs=1e-6)
    assert report["canonical_rotation_error_rad"] == pytest.approx(math.pi, abs=1e-4)
    assert report["rigid_symmetry_rotation_error_rad"] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("rollout_policy", ["free", "teacher_path_oracle_v1"])
@pytest.mark.parametrize("fail_index", [None, 1])
@pytest.mark.parametrize("samples_per_complex", [1, 2])
def test_entry_writes_summary_and_keeps_sample_failures(
    tmp_path, monkeypatch, fail_index, rollout_policy, samples_per_complex,
):
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(entry, "OUTPUTS_ROOT", tmp_path)
    monkeypatch.setattr(entry, "_activate_upstream", lambda _: entry.PINNED_EQUIFORMER_V3_COMMIT)

    class Loader:
        def __init__(self, *_args, **_kwargs):
            pass

        def __len__(self):
            return 2

        def load_index(self, index):
            if index == fail_index:
                raise ValueError("intentional missing sample")
            value = _packed()
            value.inputs["sample_uid"] = [f"fixture-{index}"]
            return value

    class ZeroModel(torch.nn.Module):
        instances = []

        def __init__(self, _cfg):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.seen = []
            self.instances.append(self)

        def forward(self, inputs, state, pocket):
            assert not self.training and not torch.is_grad_enabled()
            assert not any(key.startswith("target_") for key in inputs)
            self.seen.append(float(state.t.item()))
            return DynamicV2Output(*[
                torch.zeros_like(value) + self.weight for value in (
                    state.lig_translation, state.lig_translation, state.lig_torsion,
                    state.prot_frame_translation, state.prot_frame_rotation, state.prot_chi)
            ])

    for name, exports in (
        ("multiflowdock.data_v2.loader", {"StrictPTV2Loader": Loader}),
        ("multiflowdock.data_v2.collate", {"collate_strict_pt_v2": lambda items: items[0]}),
        ("multiflowdock.dynamic_v2.model", {"DynamicV2Denoiser": ZeroModel}),
    ):
        module = ModuleType(name)
        module.__dict__.update(exports)
        monkeypatch.setitem(sys.modules, name, module)

    cfg = DynamicV2Config(lig_atom_feat_dim=1, prot_res_feat_dim=1, prot_atom_feat_dim=1)
    checkpoint = tmp_path / "source.pt"
    torch.save({
        "component": "dynamic_denoiser", "checkpoint_scope": "denoiser-only",
        "equiformer_v3_upstream_commit": entry.PINNED_EQUIFORMER_V3_COMMIT,
        "cfg": asdict(cfg), "model": {"weight": torch.zeros(())}, "global_step": 2048,
    }, checkpoint)
    outdir = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", [
        "eval", "--pt-root", "fixture-pt", "--checkpoint", str(checkpoint),
        "--equiformer-root", "fixture-v3", "--output-dir", str(outdir),
        "--sample-limit", "2", "--rollout-steps", "4", "--time-grid", "0,.5,.99",
        "--samples-per-complex", str(samples_per_complex),
        "--trajectory-diagnostics", "--rollout-ligand-policy", rollout_policy,
    ])
    assert entry.main() == (0 if fail_index is None else 2)
    summary = json.loads((outdir / "summary.json").read_text())
    assert summary["status"] == ("COMPLETED" if fail_index is None else "INCOMPLETE")
    expected_failures = samples_per_complex * int(fail_index is not None)
    expected_complexes = 2 - int(fail_index is not None)
    assert summary["failure_n"] == expected_failures
    assert summary["rollout_ligand_policy"] == rollout_policy
    assert summary["oracle_diagnostic"] == (rollout_policy == "teacher_path_oracle_v1")
    assert "rotation_semantics_audit" not in summary
    assert len(summary["current_to_endpoint_corrective_velocity_by_step"]["lig_rotation"]) == 4
    assert summary["evaluated_n"] == expected_complexes * samples_per_complex
    assert summary["evaluated_candidate_n"] == expected_complexes * samples_per_complex
    assert summary["evaluated_complex_n"] == expected_complexes
    assert summary["sampling_coverage"]["samples_per_complex"] == samples_per_complex
    rows = [json.loads(line) for line in (outdir / "per_sample.jsonl").read_text().splitlines()]
    for row in rows:
        assert 0 <= row["candidate_index"] < samples_per_complex
        assert "rotation_semantics" not in row
        assert len(row["peptide_trajectory"]) == 5
        errors = [point["endpoint_errors"] for point in row["peptide_trajectory"]]
        if rollout_policy == "free":
            assert all(error == errors[0] for error in errors)  # zero velocity: no motion
        else:
            assert errors[-1]["lig_translation_error_a"] == pytest.approx(0., abs=1e-6)
        assert errors[-1]["lig_translation_error_a"] == pytest.approx(row["rollout"]["lig_translation_error_final_a"])
        assert row["q0_max_abs_coordinate_error_a"] < 1e-6
        metrics = row["rollout"]
        if rollout_policy == "free":
            assert metrics["ligand_pose_rmsd_final_a"] == pytest.approx(metrics["ligand_pose_rmsd_initial_a"])
            assert metrics["ligand_holo_rmsd_final_a"] == pytest.approx(metrics["ligand_holo_rmsd_initial_a"])
        else:
            assert metrics["ligand_pose_rmsd_final_a"] == pytest.approx(0., abs=1e-6)
    for terms in summary["velocity_vs_zero"].values():
        assert terms["model_mse_mean"] == pytest.approx(terms["zero_mse_mean"])
        assert terms["model_over_zero"] == pytest.approx(1.)
    assert all(value is not None for value in summary["rollout_improved_fraction"].values())
    assert torch.equal(ZeroModel.instances[-1].weight, torch.zeros(()))


@pytest.mark.parametrize("bad_order", [None, "source", "canonical"])
def test_rotation_audit_binds_source_and_canonical_order_separately(tmp_path, bad_order):
    from rdkit import Chem
    from multiflowdock.data_v2.aidocking import read_admitted_ligand_identity
    from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
    from multiflowdock.data_v2_candidate.identity import sha256_file

    sample_dir = tmp_path / "samples" / "fixture"
    (sample_dir / "input").mkdir(parents=True)
    identity_path = sample_dir / "input" / "ligand_identity.sdf"
    mol = Chem.MolFromSmiles("OCCN")
    with Chem.SDWriter(str(identity_path)) as writer:
        writer.write(mol)
    admitted, metadata = read_admitted_ligand_identity(identity_path)
    canonical, topology = build_torsion_v2_topology(admitted)
    # These UIDs describe different index spaces, even for the same molecule.
    assert metadata.artifact_atom_order_uid != topology.identity.atom_order_uid
    manifest = {
        "sample_uid": "sample", "source_snapshot_uid": "snapshot",
        "ligand_identity_uid": topology.identity.identity_uid,
        "ligand_atom_order_uid": metadata.artifact_atom_order_uid,
        "artifacts": [{"relative_path": "input/ligand_identity.sdf",
                       "content_sha256": sha256_file(identity_path)}],
    }
    (sample_dir / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sample = SimpleNamespace(
        complex_id="fixture", meta={"sample_uid": "sample", "source_snapshot_uid": "snapshot"},
        inputs={"ligand_identity_uid": topology.identity.identity_uid,
                "ligand_atom_order_uid": topology.identity.atom_order_uid,
                "aidocking_ligand_artifact_atom_order_uid": metadata.artifact_atom_order_uid},
    )
    if bad_order is not None:
        key = ("aidocking_ligand_artifact_atom_order_uid" if bad_order == "source"
               else "ligand_atom_order_uid")
        sample.inputs[key] = "wrong-order"
        with pytest.raises(ValueError, match="ORDER_UID_MISMATCH|CANONICAL_IDENTITY_MISMATCH"):
            entry._load_bound_canonical_ligand(sample, str(tmp_path))
    else:
        actual = entry._load_bound_canonical_ligand(sample, str(tmp_path))
        assert [a.GetSymbol() for a in actual.GetAtoms()] == [a.GetSymbol() for a in canonical.GetAtoms()]


def test_bad_velocity_fails_even_when_unused_by_coordinate_mask():
    output = DynamicV2Output(torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1),
                             torch.zeros(2, 3), torch.zeros(2, 3), torch.tensor([float("inf")]))
    with pytest.raises(RuntimeError, match="NONFINITE_VELOCITY:prot_chi"):
        assert_finite_output(output)
