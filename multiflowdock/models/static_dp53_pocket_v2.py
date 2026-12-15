"""Experimental pocket-first v2. Straight-through gradients are surrogates,
not exact derivatives of seed sampling, binary masks or sparse edge indices.
The default/v1 model and old checkpoint shapes are unchanged.
"""
import torch
from torch import nn
from .static_dp53_conditional import ConditionalDP53Trunk, migrate_parent as migrate_v1

ARCHITECTURE_ID = 'coflowdock-dp53-pocket-first-v2'


def hard_mean_surrogate(logits, positions):
    hard = (logits.detach() >= 0).float()
    soft = logits.float().sigmoid()
    if not bool(hard.any()):
        return None  # No fictitious hard center; classification still trains.
    membership = hard + (soft-soft.detach())
    return (membership[:,None]*positions.float()).sum(0)/membership.sum().clamp_min(1.)


class PocketFirstDP53Trunk(ConditionalDP53Trunk):
    architecture_id = ARCHITECTURE_ID

    def _input_route(self, encoded, route):
        # Ligand-conditioned features, independent parameters from distogram
        # readout. The shared backbone still receives both objectives.
        protein = encoded['protein_global']
        ligand = encoded['ligand_global'].mean(0).expand_as(protein)
        return self.pocket_route(torch.cat((protein, ligand),-1)).squeeze(-1).float()

    def _seed_features(self, encoded, positions, seed, route, forced):
        hard = torch.zeros_like(route).scatter(0,route.new_tensor([seed],dtype=torch.long),1.)
        if self.dp53_sampling_training and not forced:
            soft = route.float().softmax(0)
            choice = hard + (soft-soft.detach())
        else:
            choice = hard
        return (choice[:,None]*encoded['protein_global']).sum(0), (choice[:,None]*positions).sum(0)

    def _condition_workspace(self, encoded, positions, seed, seed_position, initial):
        distance = (positions.float()-seed_position.float()).norm(dim=-1)
        centers = torch.linspace(0,48,16,device=positions.device)
        rbf = torch.exp(-.5*((distance[:,None]-centers)/3.2).square())
        condition = self.instance_projection(rbf.to(encoded['protein_global']))
        # Smooth bounded residual gain, not a claim that excluded edges become
        # differentiable. Initial all-residue supervision covers excluded points.
        gain = 1.+initial.sigmoid()[:,None]
        return dict(encoded,protein_global=encoded['protein_global']*gain+condition)

    def forward(self, **kwargs):
        result = super().forward(**kwargs)
        result.static.global_route_logits_res = result.input_route_logits
        result.hard_center_surrogate = hard_mean_surrogate(result.pocket_logits,kwargs['prot_res_pos'])
        return result


def migrate_parent(parent):
    model,report=migrate_v1(parent)
    model.__class__=PocketFirstDP53Trunk
    model.pocket_route=nn.Linear(512,1).to(next(model.parameters()))
    nn.init.zeros_(model.pocket_route.weight);nn.init.zeros_(model.pocket_route.bias)
    model.set_phase('joint')
    report.update(architecture_id=ARCHITECTURE_ID,parameters=sum(p.numel() for p in model.parameters()),
                  independent_route_parameters=513,gradient_policy='explicit_ST_seed_and_hard_center;soft_workspace_gain',
                  center_readout='hard_P_mean; ST_hard_mean_training; empty_center_unavailable')
    return model,report
