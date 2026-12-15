from types import SimpleNamespace

import pytest
import torch

from multiflowdock.dynamic_v2.contracts import DynamicV2Output
from multiflowdock.dynamic_v2.evaluation import startup_diagnostics


class ChiProbe(torch.nn.Module):
    def forward(self, context, geometry, order, symmetry):
        return geometry[:, 11]


class Probe(torch.nn.Module):
    def __init__(self, channels=7):
        super().__init__()
        self.cfg = SimpleNamespace(residue_radius_a=12.)
        self.frame_vector_input = torch.nn.Identity()
        self.frame_vector_input.in_features = channels
        self.prot_chi_head = ChiProbe()
        self.fail = False

    def forward(self, inputs, state, pocket):
        vectors = self.frame_vector_input(state.vectors)
        if self.fail:
            raise RuntimeError("probe failure")
        v = vectors[..., 6]
        geometry = torch.zeros(3, 17)
        geometry[:, 11] = torch.tensor([1., 2., 3.])
        chi = self.prot_chi_head(None, geometry, None, None)
        return DynamicV2Output(torch.zeros(1, 3), torch.zeros(1, 3),
                               torch.zeros(0), v, v, chi)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("channels", [7, 11])
def test_feature_intervention_preserves_state_and_cleans_hook(fail, channels):
    model = Probe(channels).eval()
    # Residue 0 is supplied pocket; residue 1 is added by current geometry;
    # residue 2 remains remote. Chi 3 is invalid and must not enter metrics.
    state = SimpleNamespace(t=torch.tensor([.1]), vectors=torch.ones(3, 3, channels),
                            lig_atom_pos=torch.zeros(1, 3),
                            prot_atom_pos=torch.tensor([[30., 0., 0.], [2., 0., 0.], [40., 0., 0.]]))
    inputs = {"prot_atom_res_index": torch.arange(3), "lig_batch": torch.zeros(1, dtype=torch.long),
              "prot_atom_batch": torch.zeros(3, dtype=torch.long),
              "prot_chi_res_index": torch.arange(3), "prot_chi_order": torch.tensor([1, 2, 3])}
    pocket = torch.tensor([True, False, False])
    pred = model(inputs, state, pocket)
    teacher = SimpleNamespace(prot_chi_mask=torch.tensor([True, True, False]),
                              prot_chi_velocity=torch.tensor([1., 1., 1.]),
                              prot_frame_mask=torch.ones(3, dtype=torch.bool),
                              prot_frame_translation_velocity=torch.ones(3, 3),
                              prot_frame_rotation_velocity=torch.ones(3, 3))
    targets = {"target_chi_loss_weight": torch.ones(3), "target_res_frame_loss_weight": torch.ones(3)}
    before = state.vectors.clone()
    model.fail = fail
    if fail:
        with pytest.raises(RuntimeError, match="probe failure"):
            startup_diagnostics(model, inputs, state, pocket, pred, teacher, targets)
    else:
        report = startup_diagnostics(model, inputs, state, pocket, pred, teacher, targets)
        assert report["chi_strata"]["local_all"]["valid_n"] == 2
        assert report["chi_strata"]["local_chi2"]["model_mse"] == 1.
        assert report["chi_strata"]["remote_all"]["model_mse"] is None
        item = report["frame_feature_sensitivity"]["prot_frame_translation"]
        assert item["original"]["model_mse"] == 0.
        assert item["zero_displacement_channel"]["model_mse"] == 1.
        if channels == 11:
            assert report["chi_phase_progress_removed"]["model_mse"] == 1.
            assert "raw_frame_progress_removed" in report
    assert torch.equal(before, state.vectors)
    assert not model.frame_vector_input._forward_pre_hooks
    assert not model.prot_chi_head._forward_pre_hooks
    model.fail = False
    assert torch.equal(model(inputs, state, pocket).prot_frame_translation_velocity,
                       pred.prot_frame_translation_velocity)
