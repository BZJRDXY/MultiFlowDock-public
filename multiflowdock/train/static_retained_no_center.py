"""One-factor control: same retained objective, center term not constructed."""
from .static_retained_instance import loss_for as base_loss

OBJECTIVE_ID='retained-instance-pocket-set-no-center-v1'


def loss_for(result,inputs,targets,weights,*,legacy=None,cfg=None):
    return base_loss(result,inputs,targets,weights,legacy=legacy,cfg=cfg,without_center=True)
