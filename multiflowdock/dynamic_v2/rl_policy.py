"""Explicit pre-projection Gaussian increments for bounded on-policy studies.

The density is over the sampled raw actions, not the projected coordinates.
This module leaves canonical deterministic inference and model shapes intact.
"""
from dataclasses import fields, replace
import math
import torch
from .contracts import DynamicV2Output, DynamicV2State
from .state import integrate_state

HEADS=("lig_translation", "lig_rotation", "lig_torsion",
       "prot_frame_translation", "prot_frame_rotation", "prot_chi")


def detach_state(state, device=None):
    return DynamicV2State(**{f.name:(getattr(state,f.name).detach().to(device) if device is not None else getattr(state,f.name).detach()) if torch.is_tensor(getattr(state,f.name)) else getattr(state,f.name) for f in fields(state)})


def action_masks(batch, output):
    masks={}
    for name in HEADS:
        v=getattr(output,name+"_velocity")
        key={"lig_torsion":"lig_torsion_action_valid", "prot_frame_translation":"prot_res_frame_action_valid", "prot_frame_rotation":"prot_res_frame_action_valid", "prot_chi":"prot_chi_action_valid"}.get(name)
        m=torch.ones_like(v,dtype=torch.bool) if key is None else batch[key].bool()
        while m.ndim<v.ndim:m=m.unsqueeze(-1)
        masks[name]=m.expand_as(v)
    return masks


def means(output,dt):
    return {h:getattr(output,h+"_velocity").float()*dt for h in HEADS}


def gaussian_log_prob(mean,actions,masks,sigma):
    """True joint sum over every active scalar; never average away DOFs."""
    terms={}
    for h in HEADS:
        m=masks[h];s=float(sigma[h]);assert s>0
        a=actions[h].detach()
        terms[h]=(-.5*((a[m]-mean[h][m])/s).square()-math.log(s)-.5*math.log(2*math.pi)).sum()
    return sum(terms.values()),terms


def reference_penalty(mean,reference,masks,sigma):
    # Per-head, per-active-dimension normalized trust penalty, NOT joint KL.
    out={h:.5*((mean[h][masks[h]]-reference[h].detach()[masks[h]])/float(sigma[h])).square().mean() if bool(masks[h].any()) else mean[h].sum()*0 for h in HEADS}
    return sum(out.values())/len(HEADS),out


def advance(batch,state,actions,dt):
    # Canonical integrator multiplies by dt; convert increments back once.
    # Keeping its dt preserves the time schedule and original frame projection.
    velocity=DynamicV2Output(**{h+"_velocity":actions[h]/dt for h in HEADS})
    return integrate_state(batch,state,velocity,dt)


def sigma_at(config,step,steps):
    factor=config["early_factor"] if step<steps//2 else config["late_factor"]
    return {h:float(config["sigma"][h])*factor for h in HEADS}


@torch.no_grad()
def stochastic_rollout(model,batch,pocket,q0,config,*,noise_seed,noise=True,record=True):
    model.eval();state=detach_state(q0);dt=1./config["steps"]
    generator=torch.Generator(device=state.t.device).manual_seed(noise_seed);trace=[]
    for step in range(config["steps"]):
        network_rng_cpu=torch.get_rng_state()
        network_rng_cuda=torch.cuda.get_rng_state(state.t.device) if state.t.is_cuda else None
        try:
            with torch.autocast(device_type=state.t.device.type,dtype=torch.bfloat16,enabled=state.t.is_cuda):
                pred=model(batch,state,pocket,static_context=None)
        except Exception as error:
            error.rl_trace=trace
            error.rl_state=state
            raise
        mu=means(pred,dt);mask=action_masks(batch,pred);sigma=sigma_at(config,step,config["steps"])
        actions={}
        for h in HEADS:
            value=mu[h].clone()
            if noise and bool(mask[h].any()):value[mask[h]]+=torch.randn(int(mask[h].sum()),device=value.device,generator=generator)*sigma[h]
            actions[h]=torch.where(mask[h],value,torch.zeros_like(value))
            if not bool(torch.isfinite(actions[h]).all()):raise FloatingPointError("NONFINITE_ACTION:"+h)
        logp,by=gaussian_log_prob(mu,actions,mask,sigma)
        if record:
            trace.append(dict(step=step,state=detach_state(state,"cpu"),actions={h:v.cpu() for h,v in actions.items()},masks={h:v.cpu() for h,v in mask.items()},sigma=sigma,behavior_logp=float(logp.double()),behavior_head_logp={h:float(v.double()) for h,v in by.items()},behavior_mean={h:v.cpu() for h,v in mu.items()},network_rng_cpu=network_rng_cpu,network_rng_cuda=network_rng_cuda))
        try:
            # Exact legacy deterministic arithmetic, including output dtypes.
            # Do not divide/multiply increments when there is no exploration.
            state=advance(batch,state,actions,dt) if noise else integrate_state(batch,state,pred,dt)
        except Exception as error:
            error.rl_trace=trace
            error.rl_state=state
            raise
    return state,trace


def rloo_advantages(rewards):
    values=torch.as_tensor(rewards,dtype=torch.float64)
    if values.numel()<2:raise ValueError("RLOO_REQUIRES_GROUP_SIZE_AT_LEAST_TWO")
    return (values-(values.sum()-values)/(values.numel()-1)).detach()
