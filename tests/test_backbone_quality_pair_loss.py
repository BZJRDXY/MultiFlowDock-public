import torch
from multiflowdock.models.terminal_complex_quality import backbone_pair_loss


def inputs(good_first=True):
    good=torch.tensor([[4.,0.,0.,0.,0.,0.]],requires_grad=True)
    bad=torch.tensor([[0.,0.,0.,0.,4.,0.]],requires_grad=True)
    def out(z):return dict(backbone_logits=z,frame_action_mask=torch.tensor([True]),fixed_region_mask=torch.tensor([True]))
    first,second=(good,bad) if good_first else (bad,good)
    def label(bin,error):return dict(backbone_mask=torch.tensor([True]),backbone_bin=torch.tensor([bin]),backbone_error_a=torch.tensor([error]))
    return [out(first),out(first),out(second),out(second)],[label(0,.1),label(0,.1),label(4,6.),label(4,6.)]


def test_pair_loss_rewards_correct_order_and_both_branches_receive_gradient():
    correct,labels=inputs();wrong,_=inputs(False)
    a,parts=backbone_pair_loss(correct,labels);b,_=backbone_pair_loss(wrong,labels)
    assert a<b and parts['bb_pair_bin_n']==2 and parts['bb_pair_under2_n']==2
    a.backward()
    assert correct[0]['backbone_logits'].grad.abs().sum()>0
    assert correct[2]['backbone_logits'].grad.abs().sum()>0


def test_reference_masks_and_equal_classes_make_no_false_order():
    outs,labels=inputs()
    for label in labels:label['backbone_mask'][:]=False
    loss,parts=backbone_pair_loss(outs,labels)
    assert loss==0 and parts['bb_pair_bin_n']==0 and parts['bb_pair_under2_n']==0
    outs,labels=inputs()
    for label in labels:label['backbone_bin'][:]=0;label['backbone_error_a'][:]=.1
    loss,parts=backbone_pair_loss(outs,labels)
    assert loss==0 and torch.isfinite(loss)
