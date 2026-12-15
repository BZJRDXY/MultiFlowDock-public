import copy
import json
from types import SimpleNamespace

import pytest
import torch


def test_static_actual_loop_resume_matches_uninterrupted(tmp_path, monkeypatch):
    import scripts.train_static_center as train
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(1, 3)
            self.dropout = torch.nn.Dropout(.3)
            self.center_head = torch.nn.Linear(3, 1)
        def forward(self, **kw):
            x = self.center_head(self.dropout(self.backbone(kw['prot_res_pos'])))
            return SimpleNamespace(center_logits_res=x)
    cfg = {'static_center_enabled': True, 'static_workspace8_stage': 'B'}
    source = tmp_path/'source.pt'
    torch.save({'component': 'static_trunk', 'cfg': cfg, 'static_arch_update_step': 30,
                'model': Net().state_dict()}, source)
    specs = tmp_path/'sources.json'
    specs.write_text(json.dumps({'sources': [{'source':'s','root':'r','count':5}], 'total':5}))
    class Loader:
        def __init__(self, *a, **kw): pass
        def __len__(self): return 5
        def load_index(self, i):
            return SimpleNamespace(inputs={'prot_res_pos':torch.tensor([[float(i+1)]])}, targets={})
    def checkpoint(path):
        d = torch.load(path, weights_only=False)
        return d, {k.removeprefix('static_trunk.'):v for k,v in d['model'].items()}
    def load(d, state, kw, device):
        m=Net();m.load_state_dict(state);return m,d
    monkeypatch.setattr(train, 'StrictPTV2Loader', Loader)
    monkeypatch.setattr(train, 'checkpoint_static_state', checkpoint)
    monkeypatch.setattr(train, 'checkpoint_architecture', lambda c:train.V6C_ARCHITECTURE_ID)
    monkeypatch.setattr(train, 'checkpoint_cfg_ns', lambda c:SimpleNamespace(**c['cfg']))
    monkeypatch.setattr(train, 'resolve_clean_seed_contract', lambda *a:None)
    monkeypatch.setattr(train, 'load_center_model', load)
    monkeypatch.setattr(train, 'frozen_item', lambda x:x)
    monkeypatch.setattr(train, 'prepare_batch', lambda x,d:x)
    monkeypatch.setattr(train, 'static_kwargs', lambda x,*a:x.inputs)
    monkeypatch.setattr(train, 'collate_strict_pt_v2', lambda x:x[0])
    monkeypatch.setattr(train, 'legacy_objective', lambda out,*a:out.center_logits_res.square().mean())
    def invoke(name, interrupt=False, resume=False):
        run=tmp_path/name
        calls=0
        def loss(x, *a):
            nonlocal calls
            calls+=1
            if interrupt and calls==2:
                (run/'graceful_stop.request').write_text('stop')
            return {'loss_center':x.square().mean(), 'loss_support':x.abs().mean(), 'center_error_a':x.detach().abs().mean()}
        monkeypatch.setattr(train, 'static_center_loss', loss)
        argv=['train','--checkpoint',str(source),'--sources',str(specs),'--output-dir',str(run),
              '--epochs','2','--mode','joint','--device','cpu','--grad-accum-steps','2','--save-every-steps','1']
        if resume: argv+=['--resume']
        monkeypatch.setattr('sys.argv',argv)
        train.main()
        component = torch.load(run/'center_latest.pt',weights_only=False)
        assert 'optimizer' not in component and 'center_recovery' not in component
        return torch.load(run/'training_state_latest.pt',weights_only=False)
    full=invoke('full')
    partial=invoke('part',interrupt=True)
    assert partial['global_step']==1 and partial['center_recovery']['slot']==2
    (tmp_path/'part/graceful_stop.request').unlink()
    resumed=invoke('part',resume=True)
    assert resumed['global_step']==full['global_step']==6
    assert resumed['static_arch_update_step']==36
    for k,v in full['model'].items(): assert torch.equal(v,resumed['model'][k]),k
    for k,s in full['optimizer']['state'].items():
        for name,v in s.items(): assert torch.equal(v,resumed['optimizer']['state'][k][name])


def test_dynamic_recovery_is_strict_weights_only(tmp_path):
    from scripts.train_dynamic_v2 import _load_initial_weights, PINNED_EQUIFORMER_V3_COMMIT
    from multiflowdock.dynamic_v2.contracts import DYNAMIC_V2_ARCHITECTURE_ID
    from multiflowdock.dynamic_v2.recovery import DYNAMIC_V2_RECOVERY_FORMAT
    model=torch.nn.Linear(2,3)
    state=copy.deepcopy(model.state_dict())
    path=tmp_path/'source.pt'
    payload={'checkpoint_format':DYNAMIC_V2_RECOVERY_FORMAT,'model':state,'global_step':29466,
             'training_contract':{'architecture_id':DYNAMIC_V2_ARCHITECTURE_ID,
                                  'equiformer_v3_upstream_commit':PINNED_EQUIFORMER_V3_COMMIT}}
    torch.save(payload,path)
    model.weight.data.zero_()
    result=_load_initial_weights(model,path)
    assert result['mode']=='recovery-weights-only-new-dataset'
    assert torch.equal(model.weight,state['weight'])
    payload['training_contract']['architecture_id']='wrong'
    torch.save(payload,path)
    with pytest.raises(ValueError,match='ARCHITECTURE_MISMATCH'):_load_initial_weights(model,path)
