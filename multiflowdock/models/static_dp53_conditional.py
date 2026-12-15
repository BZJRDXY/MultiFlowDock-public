"""One input-only instance condition; no alternate heavy network calls.

Equivalent references are a loss policy, never a forward routing policy.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .static_dp53 import DP53Trunk, migrate_parent as migrate_dp53

ARCHITECTURE_ID = 'coflowdock-dp53-instance-conditioned-v1'


class ConditionalDP53Trunk(DP53Trunk):
    architecture_id = ARCHITECTURE_ID
    instance_conditioned = True

    def set_phase(self, phase):
        super().set_phase(phase)
        for name, parameter in self.named_parameters():
            if name.startswith('instance_projection.'):
                parameter.requires_grad_(phase == 'joint')
            if name.startswith('center_head.readout.'):
                parameter.requires_grad_(False)

    def _local_condition(self, encoded, positions, seed):
        distance = (positions.float()-positions[seed].float()).norm(dim=-1)
        centers = torch.linspace(0, 48, 16, device=positions.device)
        rbf = torch.exp(-.5*((distance[:, None]-centers)/3.2).square())
        condition = self.instance_projection(rbf.to(encoded['protein_global']))
        return dict(encoded, protein_global=encoded['protein_global']+condition)

    def forward(self, *, instance_permutation=None, **kwargs):
        result = super().forward(**kwargs)
        pos = kwargs['prot_res_pos'].float()
        # Stable normalized sigmoid; gradients reach membership even for an
        # empty hard mask. This is not a center of target-selected residues.
        weight = F.logsigmoid(result.pocket_logits.float()).softmax(0)
        result.soft_center = (weight[:, None]*pos).sum(0)
        result.center = result.pocket_mean
        result.instance_permutation = instance_permutation
        return result


def migrate_parent(parent):
    model, report = migrate_dp53(parent)
    model.__class__ = ConditionalDP53Trunk
    model.instance_projection = nn.Linear(16, 256, bias=False).to(next(model.parameters()))
    nn.init.zeros_(model.instance_projection.weight)
    model.set_phase('joint')
    report.update(architecture_id=ARCHITECTURE_ID, instance_parameters=4096,
                  parameters=sum(p.numel() for p in model.parameters()),
                  center_readout='hard_P_mean; differentiable_soft_P_training')
    return model, report
