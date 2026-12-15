"""One optional spatial AR(1) frame-noise candidate; raw density only.

No model, integrator, masks, deterministic inference or reference penalty edit.
The conditional factorization is checked against torch MultivariateNormal.
"""
from dataclasses import dataclass
import math
import torch
from multiflowdock.dynamic_v2.rl_policy import HEADS, gaussian_log_prob

FRAME_HEADS = ('prot_frame_translation', 'prot_frame_rotation')
PROTOCOLS = ('P0', 'P1')


@dataclass
class Segments:
    paths: list
    fallback: list
    active_nodes: list

    def metadata(self):
        return dict(paths=self.paths, fallback=self.fallback,
                    active_nodes=self.active_nodes,
                    ordering='Active authoritative peptide paths, minimum-index endpoint first; inactive cuts. Active branch/cycle/self-loop components iid fallback.')


def build_segments(batch):
    active = batch['prot_res_frame_action_valid'].detach().cpu().bool()
    if active.ndim != 1:
        raise ValueError('FRAME_MASK_MUST_BE_PER_RESIDUE')
    n = active.numel()
    ptr = batch['res_ptr'].detach().cpu().long().tolist()
    if ptr[0] != 0 or ptr[-1] != n or any(a>b for a,b in zip(ptr,ptr[1:])):
        raise ValueError('RESIDUE_BATCH_POINTERS')
    owner = [j for j,(a,b) in enumerate(zip(ptr,ptr[1:])) for _ in range(a,b)]
    edges = batch['prot_peptide_res_pair_index'].detach().cpu().long()
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError('PEPTIDE_PAIR_SHAPE')
    adjacency = [set() for _ in range(n)]; loops=set()
    for a,b in edges.T.tolist():
        if not 0<=a<n or not 0<=b<n:
            raise ValueError('PEPTIDE_RESIDUE_RANGE')
        if owner[a] != owner[b]:
            raise ValueError('CROSS_BATCH_PEPTIDE_EDGE')
        if not (active[a] and active[b]):
            continue
        if a == b:
            loops.add(a)
        else:
            adjacency[a].add(b); adjacency[b].add(a)
    paths=[]; fallback=[]; visited=set(); nodes=active.nonzero().flatten().tolist()
    for seed in nodes:
        if seed in visited:
            continue
        stack=[seed]; component=[]
        while stack:
            a=stack.pop()
            if a in visited:
                continue
            visited.add(a); component.append(a); stack.extend(sorted(adjacency[a]-visited))
        endpoints=sorted(a for a in component if len(adjacency[a])<=1)
        reason=('SELF_LOOP' if loops.intersection(component) else
                'BRANCH' if any(len(adjacency[a])>2 for a in component) else
                'CYCLE' if not endpoints else None)
        if reason:
            fallback.append(dict(nodes=sorted(component),reason=reason))
            paths.extend([[a] for a in sorted(component)])
            continue
        previous=-1; current=endpoints[0]; ordered=[]
        while current>=0:
            ordered.append(current)
            following=sorted(adjacency[current]-{previous})
            previous,current=current,(following[0] if following else -1)
        if len(ordered)!=len(component):
            raise ValueError('PEPTIDE_PATH_ORDER')
        paths.append(ordered)
    assert sorted(a for path in paths for a in path)==nodes
    return Segments(paths,fallback,nodes)


def validate_frame_mask(mask, segments):
    if mask.ndim!=2 or mask.shape[1]!=3 or not torch.equal(mask,mask[:,0:1].expand_as(mask)):
        raise ValueError('FRAME_XYZ_MASK_MUST_MATCH')
    if mask[:,0].nonzero().flatten().cpu().tolist()!=segments.active_nodes:
        raise ValueError('SEGMENT_ACTIVE_MASK_DRIFT')


def ar_transform(z, segments, rho):
    if not 0<=rho<1:
        raise ValueError('RHO_RANGE')
    if rho==0 or not segments.active_nodes:
        return z.clone()
    flat=[a for path in segments.paths for a in path]
    ids=torch.tensor(flat,device=z.device,dtype=torch.long)
    groups=torch.tensor([j for j,p in enumerate(segments.paths) for _ in p],device=z.device)
    starts=torch.tensor([i==0 for p in segments.paths for i in range(len(p))],device=z.device)
    values=z[ids]*math.sqrt(1-rho*rho)
    values=torch.where(starts[:,None],z[ids],values)
    # Parallel prefix recurrence: logarithmic GPU launches, no dense n^2 matrix.
    offset=1
    while offset<len(flat):
        keep=(groups[offset:]==groups[:-offset])[:,None]
        values=torch.cat([values[:offset],values[offset:]+torch.where(keep,values[:-offset]*(rho**offset),0)],dim=0)
        offset*=2
    return z.clone().index_copy(0,ids,values)


def sample_actions(mu, masks, sigma, innovations, segments, protocol, rho=.30):
    if protocol not in PROTOCOLS:
        raise ValueError('NOISE_PROTOCOL')
    actions={}
    for h in HEADS:
        z=innovations[h]
        if z.shape!=mu[h].shape:
            raise ValueError('INNOVATION_SHAPE:'+h)
        if h in FRAME_HEADS:
            validate_frame_mask(masks[h],segments)
        eps=ar_transform(z,segments,rho) if protocol=='P1' and h in FRAME_HEADS else z
        actions[h]=torch.where(masks[h],mu[h]+float(sigma[h])*eps,torch.zeros_like(mu[h]))
    return actions


def log_prob(mu, actions, masks, sigma, segments, protocol, rho=.30):
    if protocol not in PROTOCOLS:
        raise ValueError('NOISE_PROTOCOL')
    if protocol=='P0' or rho==0:
        return gaussian_log_prob(mu,actions,masks,sigma)
    if not 0<rho<1:
        raise ValueError('RHO_RANGE')
    _,terms=gaussian_log_prob(mu,actions,masks,sigma)
    for h in FRAME_HEADS:
        validate_frame_mask(masks[h],segments)
        # Double reduction stabilizes the high-dimensional joint sum. The mean
        # remains attached; gradients include neighboring whitened residuals.
        e=(actions[h].detach().double()-mu[h].double())/float(sigma[h])
        flat=[a for path in segments.paths for a in path]
        v=e[flat]
        if flat:
            continuation=torch.tensor([i>0 for p in segments.paths for i in range(len(p))],device=e.device)
            white=torch.cat([v[:1],torch.where(continuation[1:,None],(v[1:]-rho*v[:-1])/math.sqrt(1-rho*rho),v[1:])])
            q=white.square().sum()
        else:
            q=mu[h].sum()*0.
        dim=3*len(flat);links=len(flat)-len(segments.paths)
        terms[h]=-.5*q-dim*(math.log(float(sigma[h]))+.5*math.log(2*math.pi))-.5*3*links*math.log1p(-rho*rho)
    return sum(terms.values()),terms
