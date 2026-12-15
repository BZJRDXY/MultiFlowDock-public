"""Experimental discrete FM target path for the shared joint retraction.

Uses existing source/time/ligand-endpoint choices, changes the protein physical
transition protocol explicitly. Holo targets are consumed only in this teacher
builder. They are never part of JointProjector/INPUT restraints or observations.
"""
from dataclasses import replace,fields
import torch

from . import state as sm
from .contracts import DynamicV2State
from .joint_repair import (JointProjector, integrate_joint, physical_proposal,
                           proposal_step_teacher, _decode)
from .rl_policy import HEADS, detach_state
from .joint_repair_decode import DecodePlan


def _reconstruct_source(batch, state, teacher):
    t=state.t;f=t[batch['res_batch'].long()][:,None]
    chi=t[batch['chi_batch'].long()]
    tr=state.prot_frame_translation_raw-f*teacher.prot_frame_translation_velocity
    rot=sm.so3_log(sm.so3_exp(-f*teacher.prot_frame_rotation_velocity) @
                   sm.so3_exp(state.prot_frame_rotation_raw))
    # The existing endpoint policy uses zero source ligand torsion.
    tor=torch.zeros_like(state.lig_torsion)
    result=replace(state,t=torch.zeros_like(t),
        lig_translation=state.lig_translation-t[:,None]*teacher.lig_translation_velocity,
        lig_rotation=sm.so3_exp(-t[:,None]*teacher.lig_rotation_velocity) @ state.lig_rotation,
        lig_torsion=tor,prot_frame_translation=tr,prot_frame_rotation=rot,
        prot_frame_translation_raw=tr,prot_frame_rotation_raw=rot,
        prot_chi=state.prot_chi-chi*teacher.prot_chi_velocity)
    # A nonzero apo-near source has its own matching physical preparation;
    # exact apo remains exact and is never pre-relaxed.
    frame_tr,frame_rot=sm._constrain_independent_frames(batch,tr,rot)
    return _decode(batch,replace(result,prot_frame_translation=frame_tr,
                                prot_frame_rotation=frame_rot))


def _path_proposal(batch, source, old_teacher, current, end_time):
    """Absolute target interpolant on independent variables only.

    Geometric correction controls the actual state; the next proposal remains
    a raw preimage. Dependent frames come from the current physical node and
    may move deterministically in the shared covalent solver.
    """
    u=torch.full_like(current.t,float(end_time));f=u[batch['res_batch'].long()][:,None]
    ptr=batch['lig_torsion_ptr'].long();tor=torch.repeat_interleave(u,ptr[1:]-ptr[:-1])
    chi=u[batch['chi_batch'].long()];mask=batch['prot_res_frame_action_valid'].bool()[:,None]
    tr=source.prot_frame_translation_raw+f*old_teacher.prot_frame_translation_velocity
    rot=sm.so3_log(sm.so3_exp(f*old_teacher.prot_frame_rotation_velocity) @
                   sm.so3_exp(source.prot_frame_rotation_raw))
    return _decode(batch,replace(current,t=u,
        lig_translation=source.lig_translation+u[:,None]*old_teacher.lig_translation_velocity,
        lig_rotation=sm.so3_exp(u[:,None]*old_teacher.lig_rotation_velocity) @ source.lig_rotation,
        lig_torsion=torch.where(batch['lig_torsion_action_valid'].bool(),
                source.lig_torsion+tor*old_teacher.lig_torsion_velocity,current.lig_torsion),
        prot_frame_translation=torch.where(mask,tr,current.prot_frame_translation),
        prot_frame_rotation=torch.where(mask,rot,current.prot_frame_rotation),
        prot_frame_translation_raw=tr,prot_frame_rotation_raw=rot,
        prot_chi=torch.where(batch['prot_chi_action_valid'].bool(),
                source.prot_chi+chi*old_teacher.prot_chi_velocity,current.prot_chi)))


def build_joint_fm_training_state(batch,targets,pocket,restraints,*,generator=None,
                                  initial_center=None,verify_reachability=True,
                                  projector_device='cpu',**settings):
    """Retain sampled t and existing masks; expose a shared dt=.05 target.

    At positive t the prefix uses the same .05 transitions and a final
    fractional transition. The last step at t>.95 shortens to reach t=1.
    No differentiable solver or coordinate_aux is silently enabled.
    """
    original,old=sm.build_fm_training_state(batch,targets,pocket,generator=generator,
                    initial_center=initial_center,**settings)
    destination=original.t.device
    # Keep the original actual-device source/time/target random draws. Only
    # deterministic already-defined geometry is offloaded; switching to a new
    # CPU Generator would silently change the FM exposure distribution.
    if projector_device=='cpu':
        from .joint_repair_runtime import cpu_input
        batch=cpu_input(batch)
        original=detach_state(original,'cpu')
        old=replace(old,**{f.name:getattr(old,f.name).detach().cpu()
                          for f in fields(old) if torch.is_tensor(getattr(old,f.name))})
    elif projector_device!='input':raise ValueError('JOINT_FM_PROJECTOR_DEVICE')
    t=float(original.t.item())
    if not 0<=t<1:raise ValueError('JOINT_FM_TIME_MUST_HAVE_POSITIVE_REMAINDER')
    source=_reconstruct_source(batch,original,old)
    projector=JointProjector(batch,restraints,source,decoder=DecodePlan(batch))
    current=detach_state(source)
    cursor=0.;events=[]
    while cursor<t-1e-8:
        nxt=min(t,cursor+.05);proposal=_path_proposal(batch,source,old,current,nxt)
        v=proposal_step_teacher(batch,current,proposal,nxt-cursor)
        current=integrate_joint(batch,current,v,nxt-cursor,projector)
        events.append(dict(before=cursor,after=nxt,solver=projector.last));cursor=nxt
    dt=min(.05,1.-t)
    proposal=_path_proposal(batch,source,old,current,t+dt)
    v=proposal_step_teacher(batch,current,proposal,dt)
    legal_next=integrate_joint(batch,current,v,dt,projector)
    errors={}
    if verify_reachability:
        reconstructed=physical_proposal(batch,current,v,dt)
        for field in ['lig_atom_pos','prot_atom_pos']:
            error=float((getattr(reconstructed,field)-getattr(proposal,field)).abs().max())
            errors[field]=error
            if error>.002:raise RuntimeError('JOINT_FM_PREIMAGE_NOT_REACHABLE:'+field)
    teacher=replace(old,**{h+'_velocity':getattr(v,h+'_velocity').detach() for h in HEADS},
                    reachable_lig_target_pos=legal_next.lig_atom_pos.detach(),
                    reachable_prot_target_pos=legal_next.prot_atom_pos.detach())
    teacher=replace(teacher,**{f.name:getattr(teacher,f.name).detach().to(destination)
                              for f in fields(teacher) if torch.is_tensor(getattr(teacher,f.name))})
    return detach_state(current,destination),teacher,dict(protocol='joint-discrete-FM-raw-preimage-v1',
        sampled_time=t,dt=dt,prefix_transitions=len(events),preimage_errors=errors,
        stochastic_draw_device=str(destination),deterministic_projector_device=projector_device,
        target_scope='Next shared physical target at t+dt, not an old O endpoint or velocity.',
        exact_apo_start_preserved=t==0,events=events,teacher_solver=projector.last)
