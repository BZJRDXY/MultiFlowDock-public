import json
import math
from pathlib import Path

import pytest

from scripts.train_retained_fit100_ddp import (
    groups, loss_multiplier, lr_scale, summary, validate_rows,
)


def test_natural100_three_ranks_no_duplicate_or_drop():
    batches=groups(list(range(100)),3)
    assert len(batches)==34
    assert [i for batch in batches for i in batch]==list(range(100))
    assert len(batches[-1])==1
    assert sum(len(batch) for batch in batches)*100==10000


@pytest.mark.parametrize('epoch,joint,passes,expected',[(0,False,99,False),(4,False,81,True),
                                                         (5,True,0,True),(10,True,0,True)])
def test_recovery_republishes_before_wait_without_regating_joint(epoch,joint,passes,expected):
    from scripts.train_retained_fit100_ddp import resume_pending
    published={}
    def wait(ep):
        return {'phase':published[ep],'all':{'global_gate_passes':passes}}
    assert resume_pending(epoch,joint,published.__setitem__,wait) is expected


def test_tail_loss_compensates_ddp_average():
    for n in (1,2,3):
        assert sum(loss_multiplier(r<n,n,3) for r in range(3))/3==1
    with pytest.raises(ValueError):loss_multiplier(True,0,3)


def test_foreign_component_same_epoch_same_shape_rejected():
    from scripts.train_retained_fit100_ddp import check_component_identity
    expected=dict(epoch=5,run='/new',objective_id='v2')
    check_component_identity(dict(identity=expected),expected)
    for state in ({'epoch':5},{'identity':dict(expected,run='/old')},{'identity':dict(expected,objective_id='v1')}):
        with pytest.raises(ValueError,match='FOREIGN'):check_component_identity(state,expected)


def test_schedule_uses_exposures_not_world_size():
    assert lr_scale(0,1,100,100)==pytest.approx(1/200)
    assert lr_scale(0,3,100,100)==pytest.approx(3/200)
    assert lr_scale(1000,3,100,100)==1
    assert lr_scale(10000,1,100,100)==pytest.approx(.1)


def test_summary_preserves_unknown_and_unavailable_center():
    row={'metrics':dict(valid=False,precision=.5,recall=1.,IoU=.5,center_error_A=None,
        false_positive=1,false_negative=0,unknown_predicted_residues=2,predicted_residues=4,receptor_residues=20)}
    value=summary([row])
    assert value['center_error_A'] is None and value['center_error_A_n']==0
    assert value['unknown_predicted_residues']==2 and value['known_exact']==0


def test_frozen_population_and_chain_balance():
    rows=[dict(UID=str(i),actual_chain_n=1 if i<50 else 2) for i in range(100)]
    validate_rows(rows)
    with pytest.raises(ValueError):validate_rows(rows[:-1])
    rows[-1]['UID']='0'
    with pytest.raises(ValueError):validate_rows(rows)


def _ddp_toy(rank,world,init_file,output):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    torch.set_num_threads(1)
    torch.manual_seed(19)
    dist.init_process_group('gloo',rank=rank,world_size=world,init_method='file://'+init_file)
    model=torch.nn.Linear(2,1)
    ddp=DistributedDataParallel(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    for n in (3,1):
        optimizer.zero_grad(set_to_none=True)
        index=rank if rank<n else 0
        x=torch.arange((index+2)*2,dtype=torch.float32).reshape(-1,2)/7
        loss=ddp(x).square().mean()*loss_multiplier(rank<n,n,world)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
    if rank==0:torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict()),output)
    dist.destroy_process_group()


def test_real_cpu_ddp_matches_serial_per_uid_mean_with_unequal_lengths(tmp_path):
    import torch
    import torch.multiprocessing as mp
    if not torch.distributed.is_gloo_available():pytest.skip('Gloo unavailable')
    target=tmp_path/'ddp.pt'
    mp.spawn(_ddp_toy,args=(3,str(tmp_path/'store'),str(target)),nprocs=3,join=True)
    torch.manual_seed(19)
    model=torch.nn.Linear(2,1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    for n in (3,1):
        optimizer.zero_grad(set_to_none=True)
        for index in range(n):
            x=torch.arange((index+2)*2,dtype=torch.float32).reshape(-1,2)/7
            (model(x).square().mean()/n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
    saved=torch.load(target,weights_only=False)
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,saved['model'][name],atol=1e-7,rtol=1e-6)
    for key,value in optimizer.state_dict()['state'].items():
        for field,tensor in value.items():
            torch.testing.assert_close(tensor,saved['optimizer']['state'][key][field],atol=1e-7,rtol=1e-6)
