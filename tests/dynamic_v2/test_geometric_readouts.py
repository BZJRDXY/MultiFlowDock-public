import torch
import pytest
from torch import nn
import multiflowdock.dynamic_v2.model as dynamic_model

from multiflowdock.dynamic_v2.model import (
    _ChiExternalInteraction,
    _ConditionedVectorHead,
    _LegacyLigandRotationHead,
    _LegacyProteinChiHead,
    _LigandRotationHead,
    _ProteinChiHead,
    DynamicV2Denoiser,
)
from multiflowdock.dynamic_v2.state import so3_exp
from multiflowdock.dynamic_v2.contracts import (
    DynamicV2Config,
    GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
    LEGACY_DYNAMIC_V2_ARCHITECTURE_ID,
    DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
)
from scripts.train_dynamic_v2 import _load_initial_weights, PINNED_EQUIFORMER_V3_COMMIT


def _rotate_slots(equivariant, rotation):
    result = equivariant.clone()
    result[:, 1:4, :] = torch.einsum(
        "ij,njc->nic", rotation, equivariant[:, 1:4, :]
    )
    return result


def test_geometric_v2_config_remains_valid_for_exact_historical_evaluation():
    cfg = DynamicV2Config(
        architecture_id=GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
        lig_atom_feat_dim=1, prot_res_feat_dim=1, prot_atom_feat_dim=1,
    )
    cfg.validate()


def test_model_constructs_historical_heads_for_geometric_v2(monkeypatch):
    monkeypatch.setattr(
        dynamic_model, "OfficialEquiformerV3Backbone",
        lambda **_kwargs: nn.Identity(),
    )
    cfg = DynamicV2Config(
        architecture_id=GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
        lig_atom_feat_dim=1, prot_res_feat_dim=1, prot_atom_feat_dim=1,
        esm_dim=1, num_channels=8, frame_head_vector_channels=4,
        rotation_head_vector_channels=4, chi_head_hidden_channels=16,
        chi_interaction_channels=4,
    )
    model = DynamicV2Denoiser(cfg)
    assert isinstance(model.lig_rotation_head, _LegacyLigandRotationHead)
    assert isinstance(model.prot_chi_head, _LegacyProteinChiHead)


def test_conditioned_frame_readout_is_rotation_equivariant():
    torch.manual_seed(1)
    head = _ConditionedVectorHead(12, 7).eval()
    scalar = torch.randn(5, 12)
    equivariant = torch.randn(5, 9, 12)
    rotation = so3_exp(torch.tensor([[.31, -.27, .18]]))[0]
    baseline = head(scalar, equivariant)
    transformed = head(scalar, _rotate_slots(equivariant, rotation))
    assert torch.allclose(transformed, baseline @ rotation.T, atol=2e-6)


def test_ligand_rotation_readout_is_se3_equivariant_and_center_invariant():
    torch.manual_seed(2)
    head = _LigandRotationHead(10, 6).eval()
    scalar = torch.randn(7, 10)
    equivariant = torch.randn(7, 9, 10)
    positions = torch.randn(7, 3)
    atom_batch = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    rotation = so3_exp(torch.tensor([[-.23, .16, .37]]))[0]
    shift = torch.tensor([4., -3., 2.])
    baseline = head(scalar, equivariant, positions, atom_batch, 2)
    transformed = head(
        scalar, _rotate_slots(equivariant, rotation),
        positions @ rotation.T + shift, atom_batch, 2,
    )
    assert torch.allclose(transformed, baseline @ rotation.T, atol=3e-6)


def test_ligand_rotation_vector_maps_have_no_spatial_bias_and_unit_gain():
    head = _LigandRotationHead(10, 6)
    assert head.vector_mix.bias is None
    assert head.output_mix.bias is None
    assert torch.count_nonzero(head.log_gain[-1].weight) == 0
    assert torch.count_nonzero(head.log_gain[-1].bias) == 0


def test_chi_external_interaction_is_se3_invariant_and_supports_empty_branch():
    torch.manual_seed(5)
    head = _ChiExternalInteraction(8, 6, 6.0).eval()
    scalar = torch.randn(5, 8)
    vectors = torch.randn(5, 3, 8)
    positions = torch.randn(5, 3)
    source_batch = torch.zeros(5, dtype=torch.long)
    center = torch.tensor([[.2, -.1, .3]])
    axis = torch.nn.functional.normalize(torch.tensor([[.3, .4, .5]]), dim=-1)
    seed_reference = torch.tensor([[.8, -.4, .1]])
    reference = seed_reference - (seed_reference * axis).sum(-1, keepdim=True) * axis
    reference = torch.nn.functional.normalize(reference, dim=-1)
    query_batch = torch.zeros(1, dtype=torch.long)
    baseline = head(
        scalar, vectors, positions, source_batch,
        center, axis, reference, query_batch,
    )
    rotation = so3_exp(torch.tensor([[.21, -.17, .29]]))[0]
    shift = torch.tensor([3., -2., 4.])
    transformed = head(
        scalar, torch.einsum("ij,njc->nic", rotation, vectors),
        positions @ rotation.T + shift, source_batch,
        center @ rotation.T + shift, axis @ rotation.T,
        reference @ rotation.T, query_batch,
    )
    assert torch.allclose(transformed, baseline, atol=3e-6)
    excluded = torch.arange(5)
    empty = head(
        scalar, vectors, positions, source_batch,
        center, axis, reference, query_batch,
        excluded_codes=excluded,
    )
    assert torch.equal(empty, torch.zeros_like(empty))
    for module in (head.axis_mix, head.radial_mix,
                   head.reference_mix, head.torque_mix):
        assert module.bias is None


def test_chi_readout_uses_identity_and_invariant_geometry():
    torch.manual_seed(3)
    head = _ProteinChiHead(8).eval()
    context = torch.randn(4, 32)
    geometry = torch.randn(4, 17)
    order = torch.tensor([1, 2, 3, 4])
    symmetry = torch.tensor([0, 1, 2, 4])
    output = head(context, geometry, order, symmetry)
    assert output.shape == (4,) and torch.isfinite(output).all()
    changed_order = head(context, geometry, order.roll(1), symmetry)
    assert not torch.equal(output, changed_order)


def test_legacy_checkpoint_migration_is_scoped(tmp_path):
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Linear(3, 4, bias=False)
            self.frame_vector_input = nn.Linear(11, 4, bias=False)
            self.lig_rotation_head = nn.Linear(4, 4, bias=False)

    model = Probe()
    rebuilt_before = model.lig_rotation_head.weight.detach().clone()
    source_shared = torch.randn_like(model.shared.weight)
    source_frame = torch.randn(4, 7)
    checkpoint = tmp_path / "legacy.pt"
    torch.save({
        "component": "dynamic_denoiser",
        "architecture_id": LEGACY_DYNAMIC_V2_ARCHITECTURE_ID,
        "training_protein_state_protocol": DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
        "equiformer_v3_upstream_commit": PINNED_EQUIFORMER_V3_COMMIT,
        "model": {
            "shared.weight": source_shared,
            "frame_vector_input.weight": source_frame,
            "lig_rotation_head.channel_mix.weight": torch.randn(1, 4),
        },
    }, checkpoint)
    report = _load_initial_weights(model, checkpoint)
    assert report["mode"] == "legacy-v1-to-v2-scoped-weights-only"
    assert torch.equal(model.shared.weight, source_shared)
    assert torch.equal(model.frame_vector_input.weight[:, :7], source_frame)
    assert torch.count_nonzero(model.frame_vector_input.weight[:, 7:]) == 0
    assert torch.equal(model.lig_rotation_head.weight, rebuilt_before)
    payload = torch.load(checkpoint, weights_only=False)
    payload["training_protein_state_protocol"] = "old-unconstrained"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="INIT_SOURCE_STATE_PROTOCOL"):
        _load_initial_weights(model, checkpoint)


def test_geometric_v2_checkpoint_rebuilds_only_angular_heads(tmp_path):
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Linear(3, 4, bias=False)
            self.frame_vector_input = nn.Linear(11, 4, bias=False)
            self.lig_rotation_head = nn.Linear(4, 5, bias=False)
            self.prot_chi_head = nn.Linear(4, 6, bias=False)

    model = Probe()
    rotation_before = model.lig_rotation_head.weight.detach().clone()
    chi_before = model.prot_chi_head.weight.detach().clone()
    source_shared = torch.randn_like(model.shared.weight)
    source_frame = torch.randn_like(model.frame_vector_input.weight)
    checkpoint = tmp_path / "geometric_v2.pt"
    torch.save({
        "component": "dynamic_denoiser",
        "architecture_id": GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
        "training_protein_state_protocol": DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
        "equiformer_v3_upstream_commit": PINNED_EQUIFORMER_V3_COMMIT,
        "model": {
            "shared.weight": source_shared,
            "frame_vector_input.weight": source_frame,
            "lig_rotation_head.old.weight": torch.randn(1),
            "prot_chi_head.old.weight": torch.randn(1),
        },
    }, checkpoint)
    report = _load_initial_weights(model, checkpoint)
    assert report["mode"] == "geometric-v2-to-angular-v3-two-head-weights-only"
    assert report["rebuilt_prefixes"] == ["lig_rotation_head", "prot_chi_head"]
    assert torch.equal(model.shared.weight, source_shared)
    assert torch.equal(model.frame_vector_input.weight, source_frame)
    assert torch.equal(model.lig_rotation_head.weight, rotation_before)
    assert torch.equal(model.prot_chi_head.weight, chi_before)

    payload = torch.load(checkpoint, weights_only=False)
    payload["model"]["shared.weight"] = torch.randn(5, 3)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="INIT_UNAUTHORIZED_SHAPE:shared.weight"):
        _load_initial_weights(Probe(), checkpoint)
    payload["training_protein_state_protocol"] = DYNAMIC_V2_PROTEIN_STATE_PROTOCOL
    payload["equiformer_v3_upstream_commit"] = "different"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="INIT_SOURCE_UPSTREAM"):
        _load_initial_weights(model, checkpoint)


def test_chi_hidden_width_is_used():
    head = _ProteinChiHead(8, hidden_channels=96)
    assert head.context[1].out_features == 96
    assert head.output[1].out_features == 96
    assert head(torch.randn(2, 32), torch.randn(2, 17),
                torch.tensor([1, 4]), torch.tensor([0, 4])).shape == (2,)
