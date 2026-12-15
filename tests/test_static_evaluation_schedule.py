import copy

import pytest

from scripts.train_static_dp53 import evaluation_due, validate_resume_contract


def contract():
    return dict(device='gpu3',precision='fp32',rows=[dict(UID='same')],
        recipe=dict(epochs=20,evaluate_every=5,seed=17,loss=dict(pocket=1),
                    global_curriculum=dict(min_epochs=2,max_epochs=10,recall=.8)))


def test_global_evaluate_at_five_not_two_three_or_four():
    recipe=contract()['recipe'];recipe['global_evaluate_every']=5
    recipe['global_curriculum']['min_epochs']=5
    assert [n for n in range(1,11) if evaluation_due(n,'global',recipe)]==[5,10]
    assert [n for n in range(1,21) if evaluation_due(n,'joint',recipe)]==[5,10,15,20]


def test_old_recipe_evaluates_every_global_epoch():
    assert all(evaluation_due(n,'global',contract()['recipe']) for n in range(1,11))


def test_only_explicit_evaluation_deferral_is_allowed():
    old=contract();new=copy.deepcopy(old)
    new['recipe']['global_evaluate_every']=5
    new['recipe']['global_curriculum']['min_epochs']=5
    with pytest.raises(ValueError,match='CONTRACT_CHANGED'):
        validate_resume_contract(old,new)
    change=validate_resume_contract(old,new,allow_eval_reschedule=True)
    assert change['previous']==dict(min_epochs=2,every=1)
    assert change['current']==dict(min_epochs=5,every=5)
    assert validate_resume_contract(new,new) is None


@pytest.mark.parametrize('field,value',[('seed',99),('loss',dict(pocket=2)),('epochs',25)])
def test_rescheduling_does_not_allow_training_changes(field,value):
    old=contract();new=copy.deepcopy(old)
    new['recipe']['global_evaluate_every']=5;new['recipe'][field]=value
    with pytest.raises(ValueError,match='NON_EVALUATION_CONTRACT'):
        validate_resume_contract(old,new,allow_eval_reschedule=True)


def test_rescheduling_does_not_allow_data_change_or_earlier_evaluation():
    old=contract();new=copy.deepcopy(old);new['rows'][0]['UID']='changed'
    with pytest.raises(ValueError,match='NON_EVALUATION_CONTRACT'):
        validate_resume_contract(old,new,allow_eval_reschedule=True)
    new=copy.deepcopy(old);new['recipe']['global_curriculum']['min_epochs']=1
    with pytest.raises(ValueError,match='MUST_DEFER'):
        validate_resume_contract(old,new,allow_eval_reschedule=True)


def test_global_only_keeps_horizon_and_skips_past_pending_and_final_checks():
    old=contract();new=copy.deepcopy(old)
    new['recipe']['global_only_no_evaluation']=True
    with pytest.raises(ValueError,match='CONTRACT_CHANGED'):
        validate_resume_contract(old,new)
    assert validate_resume_contract(old,new,allow_global_only=True)['global_only_no_evaluation']
    assert not any(evaluation_due(ep,'global',new['recipe']) for ep in range(10,21))
    assert validate_resume_contract(new,new) is None


@pytest.mark.parametrize('field,value',[('seed',99),('loss',dict(pocket=2)),('epochs',21),('evaluate_every',1)])
def test_global_only_does_not_accept_other_contract_changes(field,value):
    old=contract();new=copy.deepcopy(old)
    new['recipe'].update(global_only_no_evaluation=True,**{field:value})
    with pytest.raises(ValueError,match='NON_EVALUATION_CONTRACT'):
        validate_resume_contract(old,new,allow_global_only=True)


