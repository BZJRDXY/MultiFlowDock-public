"""DP53: one seed, one local chain, one A100-compatible pocket.

TARGET is deliberately absent from forward. The inherited private cache split
is reused, not the SC53 candidate generator or its expandable Workspace8 cap.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from .static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from .static_trunk_types import StaticApoLigandPriorOutput

ARCHITECTURE_ID = "coflowdock-static-dp53-single-region-v1"


class PocketMembership(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(784, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, residue, seed_feature, ligand_mean, positions, seed_position):
        if residue.shape != (len(positions), 256):
            raise ValueError("DP53_MEMBERSHIP_REQUIRES_256_FEATURES")
        distance = (positions.float() - seed_position.float()).norm(dim=-1)
        centers = torch.linspace(0, 48, 16, device=distance.device)
        rbf = torch.exp(-0.5 * ((distance[:, None] - centers) / 3.2).square())
        values = torch.cat((residue, seed_feature.expand_as(residue),
                            ligand_mean.expand_as(residue), rbf.to(residue)), -1)
        logits = self.net(values).squeeze(-1).float()
        if not torch.isfinite(logits).all():
            raise ValueError("DP53_NONFINITE_MEMBERSHIP")
        return logits


@torch.no_grad()
def choose_seed(logits, *, training, generator=None):
    if logits.ndim != 1 or not logits.numel() or not torch.isfinite(logits).all():
        raise ValueError("DP53_INVALID_SEED_LOGITS")
    ties = torch.nonzero(logits == logits.max()).flatten()
    if training:
        index = torch.multinomial(logits.float().softmax(0), 1, generator=generator)[0]
    elif len(ties) == 1:
        index = ties[0]
    else:
        index = ties[torch.randint(len(ties), (), device=logits.device, generator=generator)]
    return int(index), ties


@dataclass
class DP53Output:
    static: StaticApoLigandPriorOutput
    initial_pocket_logits: torch.Tensor
    pocket_logits: torch.Tensor
    pocket_res_mask: torch.Tensor
    center: torch.Tensor | None
    pocket_mean: torch.Tensor | None
    seed_index: int
    seed_tie_indices: torch.Tensor
    seed_was_sampled: bool
    workspace_res_mask: torch.Tensor
    global_only: bool = False

    @property
    def valid(self):
        return self.center is not None

    def dynamic_inputs(self):
        """Only inputs consumed by the existing Dynamic initialization/forward."""
        if not self.valid or self.global_only:
            raise ValueError("DP53_EMPTY_POCKET_NO_DYNAMIC_INITIALIZATION")
        return dict(initial_center=self.center[None], pocket_res_mask=self.pocket_res_mask)

    def instance_readout(self, inputs, *, generator, config=None):
        """Opt-in readout only; old checkpoints/default outputs stay unchanged."""
        if self.global_only:
            raise ValueError('DP53_INSTANCE_READOUT_REQUIRES_FINAL_OUTPUT')
        from .pocket_instance_readout import resolve_pocket_instance, InstanceReadoutConfig
        return resolve_pocket_instance(inputs,self.pocket_logits.sigmoid(),generator=generator,
                                       config=config or InstanceReadoutConfig())


class DP53Trunk(StaticApoLigandPriorTrunk):
    architecture_id = ARCHITECTURE_ID

    @classmethod
    def from_parent(cls, parent):
        if type(parent) is not StaticApoLigandPriorTrunk:
            raise ValueError("DP53_EXPECTS_ORIGINAL_STATIC_PARENT_NOT_SC53")
        if parent.hidden != 256 or parent.center_head is None or parent.center_head.width != 256:
            raise ValueError("DP53_PARENT_WIDTH_OR_CENTER_MISMATCH")
        if len(parent.center_head.transitions) != 2:
            raise ValueError("DP53_EXPECTS_TWO_TRANSITION_PARENT")
        model = copy.deepcopy(parent)
        model.__class__ = cls
        model.center_head.transitions = nn.ModuleList([model.center_head.transitions[0]])
        model.pocket_membership = PocketMembership().to(next(parent.parameters()))
        model.set_phase("joint")
        return model

    def set_phase(self, phase):
        if phase not in ("warmup", "global", "joint"):
            raise ValueError("DP53_PHASE_MUST_BE_WARMUP_OR_JOINT")
        self.dp53_phase = phase
        for name, parameter in self.named_parameters():
            active = phase == "joint" or name.startswith("pocket_membership.")
            if phase == "global":
                active = not name.startswith(('local_pairformer.', 'workspace8_', 'cross_',
                    'sparse_', 'center_head.')) or name.startswith('center_head.global_pool.')
            parameter.requires_grad_(active)
        # Frozen backbone stochasticity would obscure readout warmup.
        self.train(getattr(self, "dp53_sampling_training", self.training))

    def train(self, mode=True):
        self.dp53_sampling_training = mode
        super().train(mode)
        if mode and getattr(self, "dp53_phase", "joint") == "warmup":
            self.training = False  # Parent geometry dropout inspects the root.
            for name, module in self.named_children():
                module.train(name == "pocket_membership")
        return self

    def _local_condition(self, encoded, positions, seed):
        return encoded

    def _input_route(self, encoded, route):
        return route

    def _seed_features(self, encoded, positions, seed, route, forced):
        return encoded['protein_global'][seed], positions[seed]

    def _condition_workspace(self, encoded, positions, seed, seed_position, initial):
        return self._local_condition(encoded, positions, seed)

    def forward(self, *, seed_generator=None, instance_seed_index=None, **kwargs):
        # The cached core currently has a one-complex interface. Do not silently
        # combine different receptors into a single pocket or seed distribution.
        if kwargs["n_atom"].numel() != 1 or not bool((kwargs["res_batch"] == 0).all()):
            raise ValueError("DP53_ONE_UID_PER_FORWARD")
        if any(key.startswith("_sc53_") for key in kwargs):
            raise ValueError("DP53_PRIVATE_CORE_ARGUMENT_FORBIDDEN")
        cache = {}
        StaticApoLigandPriorTrunk.forward(self, **kwargs, _sc53_cache=cache, _sc53_cache_only=True)
        encoded = cache["encoded"]
        route = self._input_route(encoded, cache["blocks"][0]["route_block"])
        if instance_seed_index is not None:
            if not getattr(self, 'instance_conditioned', False):
                raise ValueError('DP53_SEED_OVERRIDE_REQUIRES_CONDITIONAL_MODEL')
            seed = int(instance_seed_index)
            if not 0 <= seed < len(route):
                raise ValueError('DP53_INVALID_INSTANCE_SEED')
            ties = torch.nonzero(route.detach() == route.detach().max()).flatten()
        else:
            seed, ties = choose_seed(route.detach(), training=self.dp53_sampling_training, generator=seed_generator)
        pos = kwargs["prot_res_pos"]
        seed_feature, seed_position = self._seed_features(encoded, pos, seed, route,
                                                          instance_seed_index is not None)
        ligand_mean = encoded["ligand_global"].mean(0)
        initial = self.pocket_membership(encoded["protein_global"], seed_feature,
                                         ligand_mean, pos, seed_position)
        # Same legacy Global Broad rule, plus predictions only. No target-forced
        # workspace, radial truncation, candidate retries or cap expansion.
        broad = torch.zeros_like(route, dtype=torch.bool)
        broad[self._select_broad_residues(route.detach())] = True
        workspace = broad | (initial.detach() >= 0)
        if self.dp53_phase == 'global':
            public = cache['public']
            static = SimpleNamespace(global_distance_logits=public['global_logits'],
                global_edge_lig_index=public['global_lig'], global_edge_res_index=public['global_res'],
                global_distance_bin_centers=self.global_distance_bin_centers,
                global_route_logits_res=route)
            pocket = initial.detach() >= 0
            mean = pos[pocket].float().mean(0) if bool(pocket.any()) else None
            result = DP53Output(static, initial, initial, pocket, mean, mean, seed, ties,
                                self.dp53_sampling_training, workspace, global_only=True)
            result.input_route_logits = route
            return result
        cache['encoded'] = self._condition_workspace(encoded, pos, seed, seed_position, initial)
        output = StaticApoLigandPriorTrunk.forward(
            self, **kwargs, _sc53_cache=cache, _sc53_broad_mask=workspace,
            _sc53_return_features=True)
        final = self.pocket_membership(output.center_features_res, seed_feature,
                                      ligand_mean, pos, seed_position)
        pocket = final.detach() >= 0
        center = mean = None
        if bool(pocket.any()):
            weight = output.center_logits_res[pocket].float().softmax(0)
            center = (weight[:, None] * pos[pocket].float()).sum(0)
            mean = pos[pocket].float().mean(0)
            if not torch.isfinite(center).all():
                raise ValueError("DP53_NONFINITE_CENTER")
        result = DP53Output(output, initial, final, pocket, center, mean, seed,
                            ties, self.dp53_sampling_training, workspace)
        result.input_route_logits = route
        return result


def migrate_parent(parent):
    model = DP53Trunk.from_parent(parent)
    old, new = parent.state_dict(), model.state_dict()
    retired = {k for k in old if k.startswith("center_head.transitions.1.")}
    added = set(new) - set(old)
    if len(retired) != 6 or set(old) - set(new) != retired:
        raise ValueError("DP53_UNEXPECTED_PARENT_RETIREMENT")
    if not added or any(not k.startswith("pocket_membership.") for k in added):
        raise ValueError("DP53_UNEXPECTED_NEW_PARAMETERS")
    for name in set(old) - retired:
        if not torch.equal(old[name], new[name]):
            raise ValueError("DP53_PARENT_REUSE_NOT_EXACT:" + name)
    report = dict(architecture_id=ARCHITECTURE_ID,
                  parent_parameters=sum(p.numel() for p in parent.parameters()),
                  parameters=sum(p.numel() for p in model.parameters()),
                  membership_parameters=sum(p.numel() for p in model.pocket_membership.parameters()),
                  retired_keys=sorted(retired), added_keys=sorted(added),
                  inherited_exact=True, optimizer="fresh_not_exact_resume")
    if report["parent_parameters"] == 53367765 and report["parameters"] != 53204950:
        raise ValueError("DP53_PARAMETER_BUDGET_MISMATCH")
    return model, report
