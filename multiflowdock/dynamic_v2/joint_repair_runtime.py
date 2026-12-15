"""Explicit per-process binding for the isolated joint protocol.

No global production monkeypatch. The sampler, FM builder, sparse transition
diagnostic and trainer must carry this protocol ID in their immutable contract.
The solver can run on CPU while neural observations/actions stay on the model
device. Only already sampled current-state actions are transferred, never
predicted future states or label-conditioned constraints.
"""
import torch

from .contracts import DynamicV2Output
from .joint_repair import (PROTOCOL,JointProjector,
                           integrate_joint,physical_proposal)
from .joint_repair_decode import DecodePlan
from .rl_policy import HEADS,detach_state


def cpu_input(batch):
    # Whitelist fields consumed by shared state/coordinate primitives. Never
    # transfer an arbitrary target dict or label-derived feature to a solver.
    required=['prot_atom_pos_apo','prot_atom_res_index','prot_res_frame_apo_t',
        'prot_res_frame_input_valid','prot_res_frame_action_valid',
        'prot_atom_bond_index','prot_peptide_atom_pair_index','prot_atom_batch',
        'prot_chi_axis','prot_chi_group_index','prot_chi_group_ptr','prot_chi_action_valid',
        'lig_atom_pos_seed','lig_ptr','lig_torsion_ptr','lig_torsion_action_valid',
        'lig_torsion_rotatable_bonds','lig_torsion_group_indices',
        'lig_torsion_group_ptr','lig_torsion_apply_order',
        'res_batch','chi_batch']
    optional=['res_ptr','lig_batch']
    result={}
    for key in required:
        if key not in batch:
            raise KeyError('JOINT_INPUT_FIELD:'+key)
        value=batch[key];result[key]=value.detach().cpu() if torch.is_tensor(value) else value
    for key in optional:
        if key in batch:
            value=batch[key];result[key]=value.detach().cpu() if torch.is_tensor(value) else value
    if any('target' in key or 'holo' in key for key in result):
        raise ValueError('JOINT_SOLVER_LABEL_INPUT')
    return result


class JointRuntime:
    def __init__(self,batch,restraints,q0,*,expected_protocol):
        if expected_protocol!=PROTOCOL:raise ValueError('UNDECLARED_GEOMETRY_PROTOCOL')
        self.cpu_batch=cpu_input(batch)
        self.projector=JointProjector(self.cpu_batch,restraints,detach_state(q0,'cpu'),
                                      decoder=DecodePlan(self.cpu_batch))
        self.last=None

    def advance(self,state,actions,dt=.05):
        device=state.t.device;cpu_state=detach_state(state,'cpu')
        velocity=DynamicV2Output(**{h+'_velocity':actions[h].detach().float().cpu()/dt for h in HEADS})
        rng=torch.get_rng_state().clone()
        proposal=physical_proposal(self.cpu_batch,cpu_state,velocity,dt)
        result=integrate_joint(self.cpu_batch,cpu_state,velocity,dt,self.projector)
        if not torch.equal(rng,torch.get_rng_state()):raise RuntimeError('GEOMETRY_CONSUMED_POLICY_RNG')
        self.last=dict(protocol=PROTOCOL,solver=self.projector.last,
             proposal_state=detach_state(proposal,'cpu'),
             proposal_frame_translation=proposal.prot_frame_translation.detach().cpu(),
             proposal_frame_rotation=proposal.prot_frame_rotation.detach().cpu(),
             actual_physical_state_returned=True)
        return detach_state(result,device)

    def interpolate_action_prefix(self,record,alpha,dt=.05):
        if not 0<=alpha<=1:raise ValueError('ACTION_PREFIX_ALPHA')
        state=record['state']
        if alpha==0:return state
        # Prefix of this actual sampled raw-action increment. It does not
        # interpolate two projected XYZ arrays or run the superseded O map.
        return self.advance(state,{h:v*alpha for h,v in record['actions'].items()},dt*alpha)
