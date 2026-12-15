import copy
import inspect
from dataclasses import replace

import pytest
import torch

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.models.static_dp53 import DP53Trunk, PocketMembership, choose_seed, migrate_parent
from multiflowdock.train.static_dp53 import (
    DP53LossWeights, PocketTargets, balanced_bce, build_pocket_targets,
    make_optimizer, pocket_objectives,
)
from multiflowdock.dynamic_v2.local_selection import select_local_residues
from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask, _sample_pocket_initial_pose
from scripts.check_static_v6c_workspace8_contract import _fixture


@pytest.fixture
def parent_data():
    torch.set_num_threads(1)
    torch.manual_seed(91)
    parent = StaticApoLigandPriorTrunk(
        hidden=256, pair_hidden=160, context_hidden=48, protein_layers=1,
        ligand_layers=1, cross_layers=1, recycle_steps=1, global_recycle_steps=2,
        sparse_recycle_steps=2, global_pair_mixer_layers=1, pairformer_layers=1,
        pairformer_broad_min_res=4, pairformer_broad_max_res=8, max_refined_edges=32,
        checkpoint_cross_blocks=False, checkpoint_protein_tail=False,
        global_pair_mixer_checkpointing=False, pairformer_activation_checkpointing=False,
        center_enabled=True, workspace8_enabled=True).eval()
    kwargs = _fixture()
    kwargs["workspace8_stage"] = "B"
    with torch.no_grad():
        parent(**kwargs)
    return parent, kwargs


def test_membership_budget_migration_and_no_candidate_modules(parent_data):
    parent, _ = parent_data
    before = copy.deepcopy(parent.state_dict())
    model, report = migrate_parent(parent)
    assert report["membership_parameters"] == 100609
    assert report["parameters"] == report["parent_parameters"] - 263424 + 100609
    assert report["inherited_exact"]
    assert len(parent.center_head.transitions) == 2 and len(model.center_head.transitions) == 1
    assert all(torch.equal(v, parent.state_dict()[k]) for k, v in before.items())
    assert not any("site_score" in n or "site_membership" in n or "gamma_chain" in n for n in model.state_dict())


def test_one_local_chain_recycles_and_gradients(parent_data):
    parent, kwargs = parent_data
    model = DP53Trunk.from_parent(parent).train()
    counts = dict(global_mixer=0, local=0)
    def global_hook(*_): counts["global_mixer"] += 1
    def local_hook(*_): counts["local"] += 1
    hooks = [model.global_pair_mixer.register_forward_hook(global_hook),
             model.local_pairformer.register_forward_hook(local_hook)]
    result = model(**kwargs, seed_generator=torch.Generator().manual_seed(4))
    for h in hooks: h.remove()
    assert counts == dict(global_mixer=2, local=1)
    assert model.sparse_recycle_steps == 2
    assert torch.equal(result.static.broad_res_mask, result.workspace_res_mask)
    loss = result.initial_pocket_logits.square().mean() + result.pocket_logits.square().mean()
    loss.backward()
    assert model.pocket_membership.net[0].weight.grad.norm() > 0
    assert model.global_pair_mixer is not None
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.local_pairformer.parameters())
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.global_pair_mixer.parameters())


def test_single_seed_rng_and_exact_tie_reporting():
    logits = torch.tensor([2., 2., -4.])
    a = choose_seed(logits, training=False, generator=torch.Generator().manual_seed(30))
    b = choose_seed(logits, training=False, generator=torch.Generator().manual_seed(30))
    assert a[0] == b[0] and a[0] in (0, 1) and a[1].tolist() == [0, 1]
    assert choose_seed(torch.tensor([0., 4., 2.]), training=False)[0] == 1
    with pytest.raises(ValueError): choose_seed(torch.tensor([float("nan")]), training=True)


def test_empty_pocket_is_failure_not_fallback(parent_data):
    parent, kwargs = parent_data
    model = DP53Trunk.from_parent(parent).eval()
    with torch.no_grad():
        model.pocket_membership.net[-1].weight.zero_()
        model.pocket_membership.net[-1].bias.fill_(-10)
        result = model(**kwargs)
    assert not result.valid and result.center is None and not result.pocket_res_mask.any()
    assert result.workspace_res_mask.any()  # Legacy Broad still exists internally.
    with pytest.raises(ValueError, match="EMPTY_POCKET"): result.dynamic_inputs()


def test_export_uses_one_mask_center_and_no_hidden_context(parent_data):
    parent, kwargs = parent_data
    model = DP53Trunk.from_parent(parent).eval()
    with torch.no_grad():
        model.pocket_membership.net[-1].weight.zero_()
        model.pocket_membership.net[-1].bias.fill_(1)
        result = model(**kwargs)
    feed = result.dynamic_inputs()
    assert set(feed) == {"initial_center", "pocket_res_mask"}
    assert feed["pocket_res_mask"] is result.pocket_res_mask
    assert feed["initial_center"].shape == (1, 3)
    # Independent receptor/seed translations do not enter invariant features;
    # receptor translation affects only the external center operation.
    shifted = dict(kwargs, prot_res_pos=kwargs["prot_res_pos"] + torch.tensor([9., -3., 4.]),
                   lig_atom_pos_seed=kwargs["lig_atom_pos_seed"] + torch.tensor([-5., 8., 2.]))
    with torch.no_grad(): other = model(**shifted)
    assert torch.allclose(other.pocket_logits, result.pocket_logits, atol=2e-4, rtol=2e-4)
    assert torch.allclose(other.center, result.center + torch.tensor([9., -3., 4.]), atol=2e-4)


def test_warmup_and_joint_parameter_groups(parent_data):
    parent, kwargs = parent_data
    model = DP53Trunk.from_parent(parent)
    opt = make_optimizer(model, membership_lr=1e-4, center_lr=3e-5, shared_lr=1e-5, weight_decay=.01)
    model.set_phase("warmup"); model.train()
    assert all(p.requires_grad == n.startswith("pocket_membership.") for n, p in model.named_parameters())
    assert not model.local_pairformer.training and model.pocket_membership.training
    assert not model.training and model.dp53_sampling_training
    result = model(**kwargs)
    result.pocket_logits.sum().backward(); opt.step(); opt.zero_grad(set_to_none=True)
    model.set_phase("joint"); model.train()
    assert all(p.requires_grad for p in model.parameters()) and model.local_pairformer.training
    assert opt.state  # The same optimizer may span the two phases.


def target_fixture():
    pos = torch.tensor([[0., 0, 0], [15., 0, 0], [17., 0, 0]])
    x = dict(prot_atom_res_index=torch.arange(3), prot_atom_feat=torch.ones(3, 17),
             prot_atom_pos_apo=pos, prot_res_pos=pos, res_batch=torch.zeros(3, dtype=torch.long),
             lig_batch=torch.zeros(1, dtype=torch.long), prot_atom_batch=torch.zeros(3, dtype=torch.long))
    y = dict(target_lig_atom_pos_holo_apo=torch.zeros(1, 3), target_lig_atom_valid=torch.ones(1, dtype=torch.bool),
             target_prot_atom_pos_holo_aligned=pos, target_prot_atom_valid=torch.tensor([True, False, True]))
    return x, y


def test_labels_exactly_a100_no_halo_and_unknown_excluded():
    x, y = target_fixture()
    target = build_pocket_targets(x, y)
    assert torch.equal(target.pocket, build_true_pocket_training_mask(x, y))
    assert target.known.tolist() == [True, False, True]
    assert torch.equal(target.center, x["prot_res_pos"][target.pocket].mean(0))
    logits = torch.tensor([.1, .1, .1], requires_grad=True)
    balanced_bce(logits, target.pocket, target.known).backward()
    assert logits.grad[1] == 0 and logits.grad[0] != 0 and logits.grad[2] != 0
    state = type("State", (), dict(t=torch.zeros(1), lig_atom_pos=torch.zeros(1, 3),
                                   prot_atom_pos=x["prot_atom_pos_apo"]))()
    assert torch.equal(select_local_residues(x, state, target.pocket, 12.), target.pocket)


def test_same_center_mask_rng_gives_same_original_q0():
    x, y = target_fixture()
    x.update(lig_atom_pos_seed=torch.zeros(1, 3), lig_ptr=torch.tensor([0, 1]))
    target = build_pocket_targets(x, y)
    settings = dict(pose_noise_std_a=2., pose_noise_max_a=6.)
    original = _sample_pocket_initial_pose(x, target.pocket,
        generator=torch.Generator().manual_seed(61), **settings)
    explicit = _sample_pocket_initial_pose(x, target.pocket, initial_center=target.center[None],
        generator=torch.Generator().manual_seed(61), **settings)
    assert all(torch.equal(a, b) for a, b in zip(original, explicit))


def test_forward_rejects_targets_and_batching(parent_data):
    parent, kwargs = parent_data
    model = DP53Trunk.from_parent(parent).eval()
    with pytest.raises(TypeError): model(**kwargs, targets={})
    with pytest.raises(ValueError, match="ONE_UID"): model(**dict(kwargs, n_atom=torch.tensor([3, 3])))
    with pytest.raises(ValueError, match="PRIVATE_CORE"): model(**kwargs, _sc53_broad_mask=torch.ones(12))


def test_center_loss_and_empty_prediction_keep_supervision(parent_data):
    parent, kwargs = parent_data
    model = DP53Trunk.from_parent(parent).eval()
    result = model(**kwargs)
    truth = torch.zeros(12, dtype=torch.bool); truth[:3] = True
    target = PocketTargets(truth, torch.ones(12, dtype=torch.bool), kwargs["prot_res_pos"][:3].mean(0))
    empty = replace(result, pocket_res_mask=torch.zeros_like(truth), center=None, pocket_mean=None)
    terms, stats = pocket_objectives(empty, target)
    assert stats["center_error_A"] is None and not stats["center_loss_available"]
    sum(terms.values()).backward()
    assert model.pocket_membership.net[-1].weight.grad.norm() > 0
    with pytest.raises(ValueError): DP53LossWeights(0, 1, 1, 0)


def test_training_entry_save_and_resume_cpu(parent_data, tmp_path, monkeypatch):
    """Synthetic CPU integration, never a real PT training experiment."""
    import json
    from contextlib import nullcontext
    import scripts.train_static_dp53 as entry
    import static_trunk_v5_audit_utils as utils
    import multiflowdock.train.static_dp53_data as data_module
    import multiflowdock.train.static_dp53 as loss_module
    parent, kwargs = parent_data
    monkeypatch.setattr(utils, 'checkpoint_static_state', lambda _: ({'step':318353,'cfg':{}}, parent.state_dict()))
    monkeypatch.setattr(utils, 'static_trunk_from_checkpoint_cfg', lambda _: copy.deepcopy(parent))
    monkeypatch.setattr(entry, 'resources', lambda *_: nullcontext())
    import train_static_sc53 as persistence
    original_save=persistence.atomic_save
    saved_updates=[]
    def tracked_save(path,value):
        saved_updates.append(value['updates']);return original_save(path,value)
    monkeypatch.setattr(persistence,'atomic_save',tracked_save)
    class Executor:
        def shutdown(self, **_): pass
    calls = [0]
    class Data:
        def __init__(self,*args,**_): self.cfg=None; self._executor=Executor()
        def forward_inputs(self,_):
            calls[0] += 1
            if calls[0] == 3:
                import signal
                signal.raise_signal(signal.SIGTERM)
            return kwargs, {}
        def loss_inputs(self,_): return None, {}, {}
        def prefetch_inputs(self,_): pass
    def synthetic_loss(result,*_,**__):
        loss = result.initial_pocket_logits.square().mean()+result.pocket_logits.square().mean()
        return loss, {'synthetic':loss}, {}, {}
    monkeypatch.setattr(data_module, 'BoundedDP53Data', Data)
    monkeypatch.setattr(loss_module, 'loss_for', synthetic_loss)
    panel = tmp_path/'panel.json'; panel.write_text(json.dumps({'training':[{'UID':'synthetic0'},{'UID':'synthetic1'}]}))
    recipe = dict(parent='synthetic-parent',panel=str(panel),output=str(tmp_path/'run'),epochs=2,
        warmup_epochs=1,seconds=60,seed=1,evaluate_every=1,batch_size=1,grad_accum_steps=1,
        optimizer=dict(membership_lr=1e-4,center_lr=3e-5,shared_lr=1e-5,weight_decay=.01),
        loss=dict(initial_pocket=1.,final_pocket=1.,center=1.,auxiliary=1.))
    path=tmp_path/'recipe.json';path.write_text(json.dumps(recipe))
    monkeypatch.setattr('sys.argv',['train_static_dp53','--recipe',str(path)])
    entry.main()
    recovery=tmp_path/'run/training_state_latest.pt'
    saved=torch.load(recovery,weights_only=False)
    assert saved['updates']==2 and saved['epoch']==1 and saved['slot']==0
    assert saved['pending_evaluation']==1
    assert len((tmp_path/'run/evaluation_epoch0001.jsonl').read_text().splitlines())==1
    assert saved['optimizer']['state'] and saved['rng']
    monkeypatch.setattr('sys.argv',['train_static_dp53','--recipe',str(path),'--resume'])
    entry.main()
    again=torch.load(recovery,weights_only=False)
    assert again['updates']==4 and again['pending_evaluation'] is None
    assert 1 not in saved_updates and 3 not in saved_updates
    for ep in (1,2):
        records=[json.loads(s) for s in (tmp_path/f'run/evaluation_epoch{ep:04d}.jsonl').read_text().splitlines()]
        assert [r['UID'] for r in records]==['synthetic0','synthetic1']
    # Compare against an uninterrupted run from the same parent/seed/recipe.
    recipe['output']=str(tmp_path/'uninterrupted')
    path.write_text(json.dumps(recipe))
    monkeypatch.setattr('sys.argv',['train_static_dp53','--recipe',str(path)])
    entry.main()
    reference=torch.load(tmp_path/'uninterrupted/training_state_latest.pt',weights_only=False)
    assert all(torch.equal(v,reference['model'][k]) for k,v in again['model'].items())
    for key, state in again['optimizer']['state'].items():
        for name, value in state.items():
            assert torch.equal(value,reference['optimizer']['state'][key][name])


def test_radial_center_loss_rotation_invariant_and_finite_at_zero():
    from multiflowdock.train.static_dp53 import center_distance_loss
    a=torch.tensor([6.,0,0],requires_grad=True)
    b=torch.full((3,),6/(3**.5),requires_grad=True)
    x,y=center_distance_loss(a,torch.zeros(3)),center_distance_loss(b,torch.zeros(3))
    assert torch.allclose(x,y)
    x.backward();y.backward()
    assert torch.allclose(a.grad.norm(),b.grad.norm())
    z=torch.zeros(3,requires_grad=True);center_distance_loss(z,z.detach()).backward()
    assert torch.isfinite(z.grad).all() and z.grad.norm()==0


def test_bounded_cache_and_input_only_prefetch():
    from multiflowdock.train.static_dp53_data import BoundedDP53Data
    data=BoundedDP53Data([],torch.device('cpu'),None,workers=1,cache_entries=2)
    calls=[]
    def prepare(i,target=False):
        calls.append((i,target));return torch.ones(2)*i
    data._prepare=prepare
    try:
        data.prefetch_inputs(range(20))
        assert len(data._inputs)<=2 and not data._targets
        for i in range(20):
            assert data._future(i,target=True).result()[0]==i
            assert len(data._targets)<=2
        assert not any(t for _,t in calls[:20])
    finally:data._executor.shutdown(wait=True)


def test_global_course_trains_encoders_and_skips_local(parent_data):
    parent, kwargs=parent_data
    model=DP53Trunk.from_parent(parent);model.set_phase('global');model.train()
    calls=[]
    h=model.local_pairformer.register_forward_hook(lambda *_:calls.append(1))
    result=model(**kwargs,seed_generator=torch.Generator().manual_seed(2))
    h.remove()
    assert result.global_only and not calls
    result.initial_pocket_logits.square().mean().backward()
    assert model.protein_input.weight.grad.norm()>0
    assert model.ligand_input.weight.grad.norm()>0
    assert model.pocket_membership.net[0].weight.grad.norm()>0
    assert all(p.grad is None for p in model.local_pairformer.parameters())
    assert not model.local_pairformer.blocks[0].parameters().__next__().requires_grad
    with pytest.raises(ValueError):result.dynamic_inputs()
    model.set_phase('joint')
    assert all(p.requires_grad for p in model.parameters())


def test_global_gate_uses_complete_population_and_both_requirements():
    from scripts.train_static_dp53 import global_gate
    rule=dict(recall=.8,max_fraction=.75,required_passes=8)
    good=dict(metrics=dict(true_positive=8,target_residues=10,predicted_residues=20,receptor_residues=100))
    bad=dict(metrics=dict(true_positive=10,target_residues=10,predicted_residues=95,receptor_residues=100))
    assert global_gate([good]*8+[bad]*2,10,rule)
    assert not global_gate([good]*7+[bad]*3,10,rule)
    assert not global_gate([good]*9,10,rule)
