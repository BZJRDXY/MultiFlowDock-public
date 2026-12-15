import importlib.util
import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

try:
    upstream_available = importlib.util.find_spec("experimental.models.equiformer_v3") is not None
except ModuleNotFoundError as exc:
    if exc.name not in {"experimental", "experimental.models"}:
        raise
    upstream_available = False
if not upstream_available:
    pytest.skip("official EquiformerV3 checkout is not on PYTHONPATH", allow_module_level=True)

from multiflowdock.dynamic_v2.contracts import DynamicV2Config, StaticDynamicContext
from multiflowdock.dynamic_v2.loss import dynamic_v2_flow_loss
from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
from multiflowdock.dynamic_v2.state import build_fm_training_state, so3_exp


def test_standalone_ddp_two_updates(tmp_path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    if not dist.is_gloo_available():
        pytest.skip("CPU gloo unavailable")
    batch, targets, state, teacher, cfg = _example()
    model = DynamicV2Denoiser(replace(cfg, use_static_context=False))
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        wrapped = DistributedDataParallel(model, find_unused_parameters=True)
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-3)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if "_head." in n}
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = dynamic_v2_flow_loss(wrapped(batch, state, torch.ones(2, dtype=torch.bool)), teacher, targets, inputs=batch, state=state)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        for prefix in ("lig_translation_head", "lig_rotation_head", "lig_torsion_head",
                       "prot_frame_translation_head", "prot_frame_rotation_head", "prot_chi_head"):
            assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n.startswith(prefix))
        assert model.static_lig.weight.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("group_size", [1, 16])
def test_graph_singleton_anchors_and_topology_edges(group_size):
    batch, _, state, _, cfg = _example()
    if group_size == 16:
        batch["prot_chain_break_after"] = torch.ones(2, dtype=torch.uint8)
    model = DynamicV2Denoiser(replace(cfg, anchor_group_size=group_size))
    values = model._nodes(batch, state, torch.ones(2, dtype=torch.bool), None)
    scalar, types, pos, ids, local, owners, ln, rn, an = values
    edges, cutoff = model._radius_graph(pos, types, ids, lig_n=ln, res_n=rn,
        anchor_n=an, anchor_owner=owners, batch=batch, local_atom_index=local)
    assert ((pos[edges[0]] - pos[edges[1]]).norm(dim=-1) > 1e-7).all()
    assert torch.unique(edges[0] * pos.shape[0] + edges[1]).numel() == edges.shape[1]
    chemical = (edges[0] == 0) & (edges[1] == 1)
    assert chemical.sum() == 1 and torch.isinf(cutoff[chemical]).all()
    for rid in range(rn):
        assert ((edges[0] == 0) & (edges[1] == ln + rid)).any()
        assert ((edges[1] == 0) & (edges[0] == ln + rid)).any()
    assert not ((edges >= ln + rn) & (edges < ln + rn + an)).any()
    output = model(batch, state, torch.ones(2, dtype=torch.bool))
    assert torch.isfinite(output.prot_frame_rotation_velocity).all()


def test_local_atoms_follow_current_ligand_not_only_pocket():
    batch, _, state, _, cfg = _example()
    model = DynamicV2Denoiser(cfg)
    # Residue 1 is outside the supplied pocket, but is near the current ligand.
    state = replace(state, lig_atom_pos=batch["prot_atom_pos_apo"][3:4] + state.lig_atom_pos * .01)
    values = model._nodes(batch, state, torch.tensor([True, False]), None)
    assert set(values[4].tolist()) == set(range(6))


def test_chi_group_receives_contextual_atom_gradient():
    batch, _, state, _, cfg = _example()
    model = DynamicV2Denoiser(cfg)
    saved = {}
    def capture(_module, _inputs, output):
        saved["scalar"] = output[0]
        output[0].retain_grad()
    hook = model.backbone.register_forward_hook(capture)
    try:
        nodes = model._nodes(batch, state, torch.ones(2, dtype=torch.bool), None)
        local, ln, rn, an = nodes[4], nodes[6], nodes[7], nodes[8]
        output = model(batch, state, torch.ones(2, dtype=torch.bool))
        output.prot_chi_velocity.sum().backward()
        group_atom = batch["prot_chi_group_index"][0]
        local_slot = torch.nonzero(local == group_atom).item()
        grad = saved["scalar"].grad[ln + rn + an + local_slot]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    finally:
        hook.remove()


def test_bfloat16_autocast_backward():
    batch, targets, state, teacher, cfg = _example()
    model = DynamicV2Denoiser(replace(cfg, use_static_context=False))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(batch, state, torch.ones(2, dtype=torch.bool))
        loss, _ = dynamic_v2_flow_loss(out, teacher, targets, inputs=batch, state=state)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_disabled_coordinate_aux_is_not_reported_as_trained():
    batch, targets, state, teacher, cfg = _example()
    state = replace(state, t=torch.tensor([.75]))
    model = DynamicV2Denoiser(cfg).eval()
    output = model(batch, state, torch.ones(2, dtype=torch.bool))
    _, terms = dynamic_v2_flow_loss(output, teacher, targets, inputs=batch, state=state)
    assert "coordinate_aux" not in terms
    assert terms["coordinate_aux_weight"].item() == 0
    from multiflowdock.dynamic_v2.loss import DynamicV2LossConfig
    with pytest.raises(ValueError, match="COORDINATE_AUX_REQUIRES_CONSTRAINED_ROLLOUT"):
        dynamic_v2_flow_loss(output, teacher, targets, DynamicV2LossConfig(coordinate_aux=.1),
                             inputs=batch, state=state)


def test_loss_normalizes_complexes_not_total_residue_count():
    from multiflowdock.dynamic_v2.loss import _masked_mse
    pred = torch.tensor([1., 3., 3., 3.], requires_grad=True)
    # One-residue and three-residue complexes each get half the batch weight.
    value = _masked_mse(pred, torch.zeros_like(pred),
                        sample_index=torch.tensor([0, 1, 1, 1]), sample_n=2)
    assert value.item() == 5.


def _example():
    batch = {
        "lig_ptr": torch.tensor([0, 4]), "lig_batch": torch.zeros(4, dtype=torch.long),
        "res_ptr": torch.tensor([0, 2]), "res_batch": torch.zeros(2, dtype=torch.long),
        "prot_atom_ptr": torch.tensor([0, 6]), "prot_atom_batch": torch.zeros(6, dtype=torch.long),
        "chi_ptr": torch.tensor([0, 1]), "chi_batch": torch.zeros(1, dtype=torch.long),
        "lig_torsion_ptr": torch.tensor([0, 1]),
        "lig_atom_feat": torch.randn(4, 5),
        "lig_partial_charge": torch.zeros(4), "lig_is_hbond_donor": torch.zeros(4),
        "lig_is_hbond_acceptor": torch.zeros(4), "lig_is_aromatic": torch.zeros(4),
        "lig_is_hydrophobe": torch.zeros(4),
        "lig_atom_pos_seed": torch.tensor([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]),
        "lig_bond_edge_index": torch.tensor([[0, 1, 2], [1, 2, 3]]),
        "lig_torsion_rotatable_bonds": torch.tensor([[1, 2]]),
        "lig_torsion_group_ptr": torch.tensor([0, 2]), "lig_torsion_group_indices": torch.tensor([2, 3]),
        "lig_torsion_apply_order": torch.tensor([0]), "lig_torsion_action_valid": torch.tensor([1], dtype=torch.uint8),
        "prot_res_feat": torch.randn(2, 6), "esm_res_emb": torch.randn(2, 8),
        "prot_res_pos": torch.tensor([[0., 0., 0.], [4., 0., 0.]]),
        "prot_res_frame_apo_t": torch.tensor([[0., 0., 0.], [4., 0., 0.]]),
        "prot_res_frame_apo_R": torch.eye(3).repeat(2, 1, 1),
        "prot_res_frame_input_valid": torch.tensor([1, 1], dtype=torch.uint8),
        "prot_res_frame_action_valid": torch.tensor([1, 1], dtype=torch.uint8),
        "prot_chain_break_after": torch.tensor([0, 1], dtype=torch.uint8),
        "prot_atom_feat": torch.randn(6, 4),
        "prot_atom_name": ["N", "CA", "C", "N", "CA", "C"],
        "prot_atom_pos_apo": torch.tensor([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [4.,0.,0.], [5.,0.,0.], [4.,1.,0.]]),
        "prot_atom_res_index": torch.tensor([0,0,0,1,1,1]),
        "prot_atom_bond_index": torch.tensor([[0, 0, 3, 3, 2], [1, 2, 4, 5, 3]]),
        "prot_peptide_res_pair_index": torch.tensor([[0], [1]]),
        "prot_peptide_atom_pair_index": torch.tensor([[2], [3]]),
        "prot_chi_res_index": torch.tensor([0]), "prot_chi_axis": torch.tensor([[0, 1]]),
        "prot_chi_quad": torch.tensor([[2, 0, 1, 2]]),
        "prot_chi_group_ptr": torch.tensor([0, 1]), "prot_chi_group_index": torch.tensor([2]),
        "prot_chi_action_valid": torch.tensor([1], dtype=torch.uint8),
        "prot_chi_apo_rad": torch.tensor([0.2]),
        "prot_chi_order": torch.tensor([1]),
        "prot_chi_period_rad": torch.tensor([2 * math.pi]),
        "prot_chi_symmetry_class": torch.tensor([0]),
    }
    lig_delta = torch.tensor([0.4])
    target_lig = (batch["lig_atom_pos_seed"] - batch["lig_atom_pos_seed"].mean(0)) @ so3_exp(torch.tensor([[.2,-.1,.3]]))[0].T + torch.tensor([2.,3.,4.])
    targets = {
        "target_lig_atom_pos_holo_apo": target_lig, "target_lig_atom_valid": torch.ones(4, dtype=torch.uint8),
        "target_lig_torsion_delta_rad": lig_delta, "target_lig_torsion_valid": torch.tensor([1], dtype=torch.uint8),
        "target_res_frame_delta_trans": torch.zeros(2,3),
        "target_res_frame_delta_rotvec": torch.tensor([[.15, -.2, .1], [-.1, .12, .25]]),
        "target_res_frame_valid": torch.ones(2, dtype=torch.uint8), "target_res_frame_loss_weight": torch.ones(2),
        "target_chi_delta_rad": torch.tensor([.3]), "target_chi_valid": torch.ones(1, dtype=torch.uint8),
        "target_chi_loss_weight": torch.ones(1),
        "target_prot_atom_valid": torch.ones(6, dtype=torch.uint8),
    }
    state, teacher = build_fm_training_state(batch, targets, torch.ones(2, dtype=torch.bool),
                                              generator=torch.Generator().manual_seed(1))
    cfg = DynamicV2Config(
        lig_atom_feat_dim=5, prot_res_feat_dim=6, prot_atom_feat_dim=4, esm_dim=8,
        num_layers=1, num_channels=16, attn_hidden_channels=8, num_heads=2,
        attn_alpha_channels=4, attn_value_channels=4, ffn_hidden_channels=24,
        edge_channels=16, num_radial_basis=16, expected_parameter_min=0,
        expected_parameter_max=10**9, use_static_context=True,
    )
    return batch, targets, state, teacher, cfg


def test_official_v3_six_heads_forward_backward():
    batch, targets, state, teacher, cfg = _example()
    model = DynamicV2Denoiser(cfg).eval()
    out = model(batch, state, torch.ones(2, dtype=torch.bool))
    assert out.lig_translation_velocity.shape == (1, 3)
    assert out.lig_rotation_velocity.shape == (1, 3)
    assert out.lig_torsion_velocity.shape == (1,)
    assert out.prot_frame_translation_velocity.shape == (2, 3)
    assert out.prot_frame_rotation_velocity.shape == (2, 3)
    assert out.prot_chi_velocity.shape == (1,)
    static = StaticDynamicContext(
        s_lig=torch.randn(4, 160), s_res=torch.randn(2, 160),
        z_lr=torch.randn(3, 160), z_lr_lig_index=torch.tensor([0, 1, 2]),
        z_lr_res_index=torch.tensor([0, 1, 1]),
        global_distance_logits=torch.randn(8, 24),
        global_distance_lig_index=torch.arange(4).repeat_interleave(2),
        global_distance_res_index=torch.arange(2).repeat(4),
    )
    conditioned = model(batch, state, torch.ones(2, dtype=torch.bool), static_context=static)
    assert conditioned.lig_translation_velocity.shape == (1, 3)
    loss, _ = dynamic_v2_flow_loss(out, teacher, targets, inputs=batch, state=state)
    loss.backward()
    for prefix in ("backbone", "lig_translation_head", "lig_rotation_head", "lig_torsion_head",
                   "prot_frame_translation_head", "prot_frame_rotation_head", "prot_chi_head"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for n, p in model.named_parameters() if n.startswith(prefix + ".")), prefix
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # One common rigid transform must rotate every vector head and leave both
    # angular-parameter heads invariant.
    u = so3_exp(torch.tensor([[0.31, -0.27, 0.18]]))[0]
    shift = torch.tensor([3.0, -2.0, 1.0])
    transformed_batch = dict(batch)
    transformed_batch["prot_res_frame_apo_R"] = u @ batch["prot_res_frame_apo_R"]
    for key in ("prot_res_pos", "prot_res_frame_apo_t", "prot_atom_pos_apo"):
        transformed_batch[key] = batch[key] @ u.T + shift
    transformed_state = replace(
        state,
        lig_translation=state.lig_translation @ u.T + shift,
        lig_rotation=u @ state.lig_rotation,
        prot_frame_translation=state.prot_frame_translation @ u.T,
        prot_frame_rotation=state.prot_frame_rotation @ u.T,
        prot_frame_translation_raw=state.prot_frame_translation_raw @ u.T,
        prot_frame_rotation_raw=state.prot_frame_rotation_raw @ u.T,
        lig_atom_pos=state.lig_atom_pos @ u.T + shift,
        prot_atom_pos=state.prot_atom_pos @ u.T + shift,
    )
    rotated = model(transformed_batch, transformed_state, torch.ones(2, dtype=torch.bool))
    assert torch.allclose(rotated.lig_translation_velocity, out.lig_translation_velocity @ u.T, atol=2e-4)
    assert torch.allclose(rotated.lig_rotation_velocity, out.lig_rotation_velocity @ u.T, atol=2e-4)
    assert torch.allclose(rotated.prot_frame_translation_velocity, out.prot_frame_translation_velocity @ u.T, atol=2e-4)
    assert torch.allclose(rotated.prot_frame_rotation_velocity, out.prot_frame_rotation_velocity @ u.T, atol=2e-4)
    assert torch.allclose(rotated.lig_torsion_velocity, out.lig_torsion_velocity, atol=2e-4)
    assert torch.allclose(rotated.prot_chi_velocity, out.prot_chi_velocity, atol=2e-4)


def test_block_activation_checkpointing_preserves_loss_and_gradients():
    batch, targets, state, teacher, cfg = _example()
    baseline = DynamicV2Denoiser(replace(cfg, activation_checkpointing=False)).train()
    checkpointed = DynamicV2Denoiser(replace(cfg, activation_checkpointing=True)).train()
    checkpointed.load_state_dict(baseline.state_dict())

    def run(model):
        torch.manual_seed(29)
        output = model(batch, state, torch.ones(2, dtype=torch.bool))
        loss, _ = dynamic_v2_flow_loss(
            output, teacher, targets, inputs=batch, state=state
        )
        loss.backward()
        return loss.detach(), {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }

    baseline_loss, baseline_grad = run(baseline)
    checkpointed_loss, checkpointed_grad = run(checkpointed)
    assert torch.equal(baseline_loss, checkpointed_loss)
    assert baseline_grad.keys() == checkpointed_grad.keys()
    for name in baseline_grad:
        assert torch.allclose(
            baseline_grad[name], checkpointed_grad[name], atol=1e-6, rtol=1e-5
        ), name
