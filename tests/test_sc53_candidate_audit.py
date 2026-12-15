from types import SimpleNamespace
import torch
from multiflowdock.train.static_sc53_candidate_audit import audit_candidates


def test_audit_separates_oracle_from_actual_selection_and_sources():
    role=torch.tensor([True,False,False]);known=torch.ones(3,dtype=torch.bool)
    target=SimpleNamespace(role=role,role_known=known,context=role,context_known=known,center=torch.zeros(3))
    def candidate(point,score,source):
        return SimpleNamespace(hypothesis=SimpleNamespace(sources=(source,),scale=8.,initial_support=known,
            center=torch.tensor(point),global_multicomponent=False),
            center=torch.tensor(point),score=torch.tensor(score),role_mask=role,context_mask=role,valid=True)
    candidates=[candidate([10.,0,0],3.,'global'),candidate([0.,0,0],1.,'apo_cover')]
    result=SimpleNamespace(candidates=candidates,top_tie_indices=[0],retained_indices=[0,1])
    summary,records=audit_candidates(result,target)
    assert summary['candidate_n']==2 and summary['pure_cover_n']==1
    assert summary['selected_center_error_A']==10 and summary['best_available_center_error_A']==0
    assert summary['classification']=='HAS_USABLE_BUT_NOT_SELECTED'
    assert summary['field_only_selected_error_A']==10
    assert summary['source_restriction_scope'].startswith('posthoc')
