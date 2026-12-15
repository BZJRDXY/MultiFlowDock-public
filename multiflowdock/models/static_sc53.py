"""SC53: INPUT-only site hypotheses with one shared Static Trunk.

No Dynamic architecture change. Proposal indices are discrete and detached;
the selected output is a complete site tuple, never a mean across sites.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass,replace
import math
import itertools
from contextlib import nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from .static_trunk_types import StaticApoLigandPriorOutput


ARCHITECTURE_ID = "coflowdock-static-sc53-siteset-v2"
ROUTING_PROTOCOL = "sc53-workspace8-minimum-anchor-cap-v1"


@dataclass
class SiteHypothesis:
    center: torch.Tensor
    scale: float
    initial_support: torch.Tensor
    sources: tuple[str, ...]
    global_multicomponent: bool = False


@dataclass
class SitePrediction:
    hypothesis: SiteHypothesis
    center: torch.Tensor
    score: torch.Tensor
    membership_logits: torch.Tensor
    role_probability: torch.Tensor
    context_probability: torch.Tensor
    role_mask: torch.Tensor
    context_mask: torch.Tensor
    output: StaticApoLigandPriorOutput

    @property
    def valid(self):
        return bool(self.role_mask.any())


@dataclass
class SiteSetOutput:
    candidates: list[SitePrediction]
    top_tie_indices: list[int]
    bootstrap: StaticApoLigandPriorOutput
    retained_indices: list[int] | None = None

    @property
    def abstain(self):
        return not self.top_tie_indices

    @property
    def ambiguous(self):
        return len(self.top_tie_indices) > 1

    @property
    def selected(self):
        # A unique selection is not invented from chain IDs on exact ties.
        return self.candidates[self.top_tie_indices[0]] if len(self.top_tie_indices) == 1 else None


def _tolerance(values):
    return 1e-6 + 1e-5 * values.abs()


@torch.no_grad()
def geometric_cover(pos, radius=12.):
    radial = (pos-pos.mean(0)).norm(dim=-1)
    anchors = torch.nonzero(radial <= radial.min()+_tolerance(radial.min())).flatten()
    nearest = torch.cdist(pos, pos[anchors]).amin(-1)
    chosen = anchors.tolist()
    while nearest.max() > radius+_tolerance(nearest.max()):
        far = torch.nonzero(nearest >= nearest.max()-_tolerance(nearest.max())).flatten()
        chosen.extend(far.tolist())
        nearest = torch.minimum(nearest, torch.cdist(pos, pos[far]).amin(-1))
    return chosen


@torch.no_grad()
def rank_sites(predictions):
    """Deduplicate complete tuples by score; preserve all score ties."""
    roles=torch.stack([p.role_mask for p in predictions])
    contexts=torch.stack([p.context_mask for p in predictions])
    scores=torch.stack([p.score.detach().float() for p in predictions])
    centers=torch.stack([p.center.detach().float() for p in predictions])
    # One batched transfer, rather than O(K^2) scalar GPU synchronizations.
    with torch.autocast(device_type=centers.device.type,enabled=False):
        role_inter=roles.float()@roles.float().T
        context_inter=contexts.float()@contexts.float().T
        rn,cn=roles.sum(-1).float(),contexts.sum(-1).float()
        role_match=role_inter/(rn[:,None]+rn[None,:]-role_inter).clamp_min(1)>=.9
        context_match=context_inter/(cn[:,None]+cn[None,:]-context_inter).clamp_min(1)>=.9
        distance=(centers[:,None,:]-centers[None,:,:]).norm(dim=-1)
        close=distance<=2
        # At a threshold, retain the original scalar norm operation exactly.
        for i,j in torch.nonzero((distance-2).abs()<=2e-5).cpu().tolist():
            close[i,j]=(centers[i]-centers[j]).norm()<=2
        overlap=(close & role_match & context_match).cpu().tolist()
        margins=(scores[:,None]-scores[None,:]).cpu().tolist()
    score_values=scores.cpu().tolist()
    valid=[i for i,ok in enumerate(roles.any(-1).cpu().tolist()) if ok]
    ordered=sorted(valid,key=lambda i:score_values[i],reverse=True)
    kept=[]
    for i in ordered:
        duplicate=False
        for j in kept:
            margin=margins[j][i]
            if margin<=1e-6+1e-5*abs(score_values[j]):
                continue  # Do not let enumeration choose a winner on ties.
            if overlap[i][j]:
                duplicate=True;break
        if not duplicate:kept.append(i)
    if not kept:return [],[]
    best=score_values[kept[0]]
    ties=[i for i in kept if abs(score_values[i]-best)<=1e-6+1e-5*abs(best)]
    return kept,ties


@torch.no_grad()
def propose_sites(positions, route_logits, center_logits, seed, bootstrap_broad):
    """Separate field modes + geometric cover + H0; no fixed Top-K cap."""
    pos = positions.detach().float()
    if pos.ndim != 2 or pos.shape[1] != 3 or not len(pos) or not torch.isfinite(pos).all():
        raise ValueError("SC53_INVALID_APO_POSITIONS")
    rmax = float((seed.float() - seed.float().mean(0)).norm(dim=-1).max())
    proposals = [SiteHypothesis(pos.mean(0), 24., bootstrap_broad.detach().clone(), ("H0",), True)]
    coordinates=pos.cpu().tolist()
    buckets={}
    def cell(index):return tuple(math.floor(v/4e-6) for v in coordinates[index])

    def add(index, scale, source):
        point = pos[index]
        support = (pos-point).norm(dim=-1) <= 2*scale+rmax
        key=cell(index)
        nearby=[]
        for delta in itertools.product((-1,0,1),repeat=3):
            nearby.extend(buckets.get(tuple(k+d for k,d in zip(key,delta)),()))
        for prior_index in sorted(nearby):
            prior=proposals[prior_index]
            # This is the old exact-merge condition. Equal supports imply
            # Jaccard=1; a <=1e-6 center also satisfies the old <=4 check.
            if (point-prior.center).norm()<=1e-6 and torch.equal(support,prior.initial_support):
                prior.sources=tuple(sorted(set(prior.sources+(source,))))
                return
        proposals.append(SiteHypothesis(point.clone(), float(scale), support, (source,)))
        buckets.setdefault(key,[]).append(len(proposals)-1)

    for name, raw in (("global", route_logits.float().sigmoid()),
                      ("center", center_logits.float().softmax(0))):
        weight = raw/raw.sum().clamp_min(1e-12)
        for scale in (8., 16., 24.):
            mass, uniform = [], []
            for start in range(0, len(pos), 256):
                d = torch.cdist(pos[start:start+256], pos)
                kernel = (-d.square()/(2*scale*scale)).exp()*(d <= 2*scale)
                mass.append(kernel@weight)
                uniform.append(kernel.mean(-1))
            mass, uniform = torch.cat(mass), torch.cat(uniform)
            for start in range(0, len(pos), 256):
                d = torch.cdist(pos[start:start+256], pos)
                neighborhood_max = mass.expand(len(d), -1).masked_fill(d > scale, -torch.inf).amax(-1)
                local = mass[start:start+len(d)]
                peak = local >= neighborhood_max-_tolerance(neighborhood_max)
                significant = local >= 1.5*uniform[start:start+len(d)]+_tolerance(local)
                for idx in torch.nonzero(peak & significant).flatten().tolist():
                    add(start+idx, scale, name)

    # Farthest-point geometric coverage, preserving complete numerical ties.
    for idx in geometric_cover(pos):
        add(idx, 12., "apo_cover")
    return proposals


class SiteMembership(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(520), nn.Linear(520, 128), nn.SiLU())
        self.residual = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 192), nn.SiLU(), nn.Linear(192, 128))
        self.output = nn.Linear(128, 2)

    def forward(self, values):
        hidden = self.input(values)
        return self.output(hidden+self.residual(hidden)).float()


class SC53Trunk(StaticApoLigandPriorTrunk):
    architecture_id = ARCHITECTURE_ID
    routing_protocol = ROUTING_PROTOCOL

    @classmethod
    def from_parent(cls, parent):
        if parent.center_head is None or len(parent.center_head.transitions) != 2:
            raise ValueError("SC53_EXPECTS_COMPLETE_TWO_TRANSITION_PARENT")
        model = copy.deepcopy(parent)
        model.__class__ = cls
        model.center_head.transitions = nn.ModuleList([model.center_head.transitions[0]])
        model.site_membership = SiteMembership()
        model.site_score = nn.Sequential(nn.LayerNorm(784), nn.Linear(784, 128), nn.SiLU(),
                                         nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        model.sc53_gamma_chain = nn.Parameter(torch.zeros(()))
        model.sc53_gamma_peptide = nn.Parameter(torch.zeros(()))
        for module in (model.site_membership, model.site_score):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        nn.init.zeros_(model.site_membership.output.weight)
        nn.init.zeros_(model.site_score[-1].weight)
        model.sc53_phase = "A"
        # Same mathematics, per-message activation recomputation, not a smaller
        # input or another failed small-edge-only memory workaround.
        for module in model.global_pair_mixer.modules():
            if hasattr(module, "recompute_messages"):
                module.recompute_messages = True
        for module in model.local_pairformer.modules():
            if hasattr(module, "pair_chunk_size"):
                module.pair_chunk_size = 8192
            if hasattr(module, "bias_pair_chunk_size"):
                module.bias_pair_chunk_size = 8192
            if hasattr(module, "residue_query_chunk_size"):
                module.residue_query_chunk_size = 128
        return model.to(next(parent.parameters()).device)

    def set_phase(self, phase):
        if phase not in ("A", "B", "C"):
            raise ValueError("SC53_PHASE")
        self.sc53_phase = phase
        self.train(phase == "C")
        for name, parameter in self.named_parameters():
            active = phase == "C" or name.startswith(("site_score.", "site_membership."))
            if phase == "B" and name.startswith("center_head."):
                active = True
            parameter.requires_grad_(active)
        self.site_score.train()
        self.site_membership.train()
        self.center_head.train(phase in ("B", "C"))

    def _read_site(self, output, hypothesis, kwargs, membership=None):
        pos = kwargs["prot_res_pos"].float()
        h = output.center_features_res
        initial = hypothesis.initial_support
        pooled = h[initial].mean(0)
        route = output.global_route_logits_res.float().sigmoid()
        sparse = torch.zeros_like(initial)
        sparse[output.edge_res_index] = True
        workspace = torch.where(output.broad_res_mask, output.workspace8_residue_logits.sigmoid(), 0.)
        seed = kwargs["lig_atom_pos_seed"].float()
        rg = (seed-seed.mean(0)).square().sum(-1).mean().sqrt()
        d = (pos-hypothesis.center).norm(dim=-1)
        sigma = torch.maximum(rg+8, rg.new_tensor(8.))
        geometry = torch.stack((torch.log1p(d/sigma), torch.log1p(d/20),
            (-d.square()/128).exp(), (-d.square()/512).exp(), route, workspace,
            output.broad_res_mask.float(), sparse.float()), -1)
        if membership is None:
            logits = self.site_membership(torch.cat((h, pooled.expand_as(h), geometry.to(h)), -1))
            role = logits[:, 0].sigmoid()
            context = role+(1-role)*logits[:, 1].sigmoid()
            role_mask = role >= .5
            context_mask = (context >= .3) | role_mask
        else:
            logits, role, context, role_mask, context_mask = membership
        allowed = torch.ones_like(initial) if hypothesis.global_multicomponent else initial
        contribution = output.center_logits_res.float()+role.clamp_min(1e-6).log()
        weights = contribution.masked_fill(~allowed, -torch.inf).softmax(0)
        center = (weights[:, None]*pos).sum(0)
        # All pools are means/masses, never a size-dependent feature sum.
        role_center = (role[:, None]*pos).sum(0)/role.sum().clamp_min(1e-6)
        role_spread = (role*(pos-role_center).square().sum(-1)).sum()/role.sum().clamp_min(1e-6)
        context_radius = (pos-center).norm(dim=-1)[context_mask].max() if context_mask.any() else d.new_zeros(())
        base_weight = output.center_logits_res.float().softmax(0)
        route_weight = route/route.sum().clamp_min(1e-12)
        stats = torch.stack((route_weight[initial].sum(), base_weight[initial].sum(),
            route_weight.max(), base_weight.max(), d.new_tensor(math.log1p(len(pos))),
            d.new_tensor(math.log1p(len(seed))), rg/10, (seed-seed.mean(0)).norm(dim=-1).max()/20,
            output.broad_res_mask.float().mean(), initial.float().mean(),
            output.broad_res_mask.float().mean(), sparse.float().mean(),
            role.mean(), context.mean(), role_spread.sqrt()/20, context_radius/40))
        ligand = self.center_head.ligand(output.s_lig.mean(0))
        summary = output.global_summary_res[initial].mean(0)
        score = self.site_score(torch.cat((pooled, ligand, summary, stats.to(pooled)), -1)).reshape(())
        return SitePrediction(hypothesis, center, score.float(), logits, role, context,
                              role_mask, context_mask, output)

    def _candidate(self, cache, kwargs, hypothesis, refine,final_core_cache=None):
        first = StaticApoLigandPriorTrunk.forward(self, **kwargs, _sc53_cache=cache,
            _sc53_broad_mask=hypothesis.initial_support, _sc53_return_features=True,
            _sc53_expand_workspace8=True,_sc53_fast_pool=True)
        prediction = self._read_site(first, hypothesis, kwargs)
        if not refine:
            return prediction
        support = hypothesis.initial_support | prediction.context_mask.detach()
        if final_core_cache is not None:
            # B has an eval/frozen backbone. Identical predicted supports give
            # exactly the same core tensors; only re-evaluate the trainable
            # center readout, preserving all of its gradients. Cache lives for
            # this one UID/parameter point, never across updates or in phase C.
            key=support.detach().cpu().numpy().tobytes()
            if key not in final_core_cache:
                with torch.no_grad():
                    core=StaticApoLigandPriorTrunk.forward(self,**kwargs,
                        _sc53_cache=cache,_sc53_broad_mask=support,_sc53_return_features=True,
                        _sc53_expand_workspace8=True,_sc53_fast_pool=True,_sc53_skip_center=True)
                center_inputs=dict(core.sc53_center_inputs)
                center_inputs['global_summary']=first.global_summary_res
                logits,features=self.center_head(**center_inputs,return_features=True)
                final_core_cache[key]=replace(core,center_logits_res=logits,center_features_res=features,
                    global_summary_res=first.global_summary_res,sc53_center_inputs=None)
                # Bound extra core-cache storage. Returned predictions still
                # retain their own differentiable outputs and are never dropped.
                if len(final_core_cache)>2:del final_core_cache[next(iter(final_core_cache))]
            final=final_core_cache[key]
        else:
            final = StaticApoLigandPriorTrunk.forward(self, **kwargs, _sc53_cache=cache,
                _sc53_broad_mask=support, _sc53_return_features=True,_sc53_expand_workspace8=True,_sc53_fast_pool=True)
        return self._read_site(final, hypothesis, kwargs, membership=(prediction.membership_logits,
            prediction.role_probability, prediction.context_probability,
            prediction.role_mask, prediction.context_mask))

    def forward(self, *, sc53_chain_index, sc53_peptide_edge_index, sc53_progress=None, **kwargs):
        if kwargs["n_atom"].numel() != 1:
            raise ValueError("SC53_FORWARD_ONE_UID_PER_RANK")
        chains = sc53_chain_index
        peptide = sc53_peptide_edge_index
        nres = kwargs["prot_res_pos"].shape[0]
        if chains.shape != (nres,) or chains.dtype != torch.long or peptide.ndim != 2 or peptide.shape[0] != 2:
            raise ValueError("SC53_INPUT_TOPOLOGY_SHAPE")
        if peptide.numel() and ((peptide < 0).any() or (peptide >= nres).any()):
            raise ValueError("SC53_INPUT_PEPTIDE_INDEX")
        cache = {}
        device = kwargs["prot_res_pos"].device
        # In B only the small center/new heads are trainable. Store their saved
        # backward tensors in host RAM rather than keeping hundreds of nearly
        # identical large local features resident on the 48-GB device.
        offload=(torch.autograd.graph.save_on_cpu(pin_memory=True)
                 if self.sc53_phase=='B' and torch.is_grad_enabled() and device.type=='cuda' else nullcontext())
        with offload,self._autocast_without_cache(device):
            StaticApoLigandPriorTrunk.forward(self, **kwargs, _sc53_cache=cache,
                _sc53_cache_only=True, _sc53_topology=(chains, peptide))
            with torch.no_grad():
                bootstrap = StaticApoLigandPriorTrunk.forward(self, **kwargs, _sc53_cache=cache)
                hypotheses = propose_sites(kwargs["prot_res_pos"], bootstrap.global_route_logits_res,
                    bootstrap.center_logits_res, kwargs["lig_atom_pos_seed"], bootstrap.broad_res_mask)
            predictions = []
            final_core_cache=({} if self.sc53_phase=='B' or
                (not self.training and not torch.is_grad_enabled()) else None)
            for candidate_index,hypothesis in enumerate(hypotheses):
                if sc53_progress is not None:
                    sc53_progress(candidate_index,len(hypotheses))
                def run(protein, _hypothesis=hypothesis):
                    local = dict(cache, encoded=dict(cache["encoded"], protein_global=protein))
                    return self._candidate(local, kwargs, _hypothesis, self.sc53_phase != "A",final_core_cache)
                if self.sc53_phase == "C" and torch.is_grad_enabled():
                    prediction = checkpoint(run, cache["encoded"]["protein_global"], use_reentrant=False)
                else:
                    prediction = run(cache["encoded"]["protein_global"])
                predictions.append(prediction)
        retained,ties=rank_sites(predictions)
        return SiteSetOutput(predictions, ties, bootstrap,retained)
