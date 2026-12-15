"""Full original318353 + three explicitly budgeted instance/pocket modules.

TARGET is absent from forward. All original state tensors retain their names,
shapes and values; optional core pair conditioning has a no-op default.
"""
import copy
from types import SimpleNamespace
import torch
from torch import nn
from .static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from .static_dp53 import DP53Output,PocketMembership,choose_seed
from .static_dp53_pocket_v2 import hard_mean_surrogate

ARCHITECTURE_ID='coflowdock-original318353-retained-instance-v1'


class RetainedInstanceTrunk(StaticApoLigandPriorTrunk):
    architecture_id=ARCHITECTURE_ID

    def set_phase(self,phase):
        if phase not in ('global','joint'):raise ValueError('RETAINED_PHASE_INVALID')
        self.dp53_phase=phase
        for name,p in self.named_parameters():
            active=phase=='joint' or not name.startswith(('local_pairformer.','workspace8_','cross_',
                'sparse_','center_head.','instance_adapter.','pocket_membership.'))
            if phase=='global' and name.startswith('center_head.global_pool.'):active=True
            if name.startswith('center_head.readout.'):active=False
            p.requires_grad_(active)

    def forward(self,*,seed_generator=None,instance_seed_index=None,instance_permutation=None,**kwargs):
        if kwargs['n_atom'].numel()!=1 or not bool((kwargs['res_batch']==0).all()):
            raise ValueError('RETAINED_ONE_UID_PER_FORWARD')
        if any(k.startswith('_sc53_') or k.startswith('target') or 'holo' in k for k in kwargs):
            raise ValueError('RETAINED_PRIVATE_OR_REFERENCE_FORWARD_INPUT')
        cache={}
        StaticApoLigandPriorTrunk.forward(self,**kwargs,_sc53_cache=cache,_sc53_cache_only=True)
        return self._from_global_cache(cache,kwargs,seed_generator=seed_generator,
            instance_seed_index=instance_seed_index,instance_permutation=instance_permutation)

    def _from_global_cache(self,cache,kwargs,*,seed_generator=None,instance_seed_index=None,
                           instance_permutation=None):
        """Finish one UID from a same-forward INPUT-only cache (batch helper)."""
        encoded=cache['encoded'];block=cache['blocks'][0];old_route=block['route_block']
        g=block['summary'];protein=encoded['protein_global'];ligand=encoded['ligand_global'].mean(0)
        if g.shape!=(len(protein),256):raise ValueError('RETAINED_GLOBAL_PAIR_FEATURE_SHAPE')
        values=torch.cat((g.to(protein),protein,ligand.expand_as(protein)),-1)
        route=old_route.detach().float()+self.global_pocket(values).squeeze(-1).float()
        if not torch.isfinite(route).all():raise ValueError('RETAINED_NONFINITE_GLOBAL_POCKET')
        if instance_seed_index is None:
            seed,ties=choose_seed(route.detach(),training=self.training,generator=seed_generator)
        else:
            seed=int(instance_seed_index);ties=(route.detach()==route.detach().max()).nonzero().flatten()
        if not 0<=seed<len(protein):raise ValueError('RETAINED_INVALID_SEED')
        pos=kwargs['prot_res_pos'].float()
        broad=torch.zeros_like(route,dtype=torch.bool)
        broad[self._select_broad_residues(old_route.detach())]=True
        old_broad=broad.clone()
        broad[self._select_broad_residues(route.detach())]=True
        if int(broad.sum())>min(len(broad),2*int(old_broad.sum())):
            raise ValueError('RETAINED_BROAD_UNION_UNBOUNDED')
        public=cache['public']
        if self.dp53_phase=='global':
            output=SimpleNamespace(global_distance_logits=public['global_logits'],
                global_edge_lig_index=public['global_lig'],global_edge_res_index=public['global_res'],
                global_distance_bin_centers=self.global_distance_bin_centers,global_route_logits_res=route)
            final=route
        else:
            distance=(pos-pos[seed]).norm(dim=-1)
            rbf=torch.exp(-.5*((distance[:,None]-torch.linspace(0,48,16,device=pos.device))/3.2).square())
            condition_input=torch.cat((g.to(protein),g[seed].to(protein).expand_as(protein),
                                       ligand.expand_as(protein),rbf.to(protein)),-1)
            single,pair=self.instance_adapter(condition_input).split((256,160),-1)
            cache['encoded']=dict(encoded,protein_global=protein+single)
            output=StaticApoLigandPriorTrunk.forward(self,**kwargs,_sc53_cache=cache,
                _sc53_broad_mask=broad,_sc53_return_features=True,_sc53_instance_pair_bias=pair,
                _sc53_preserve_broad_order=True,_sc53_center_legacy_single=True)
            final=self.pocket_membership(output.center_features_res,g[seed].to(protein),ligand,pos,pos[seed])
        mask=final.detach()>=0
        center=pos[mask].mean(0) if bool(mask.any()) else None
        result=DP53Output(output,route,final,mask,center,center,seed,ties,self.training,broad,
                          global_only=self.dp53_phase=='global')
        result.instance_permutation=instance_permutation
        result.hard_center_surrogate=hard_mean_surrogate(final,pos)
        result.original_broad_res_mask=old_broad
        return result


def migrate_parent(parent):
    if type(parent) is not StaticApoLigandPriorTrunk or parent.hidden!=256 or parent.pair_hidden!=160:
        raise ValueError('RETAINED_REQUIRES_ORIGINAL_PARENT256_PAIR160')
    if parent.center_head is None or parent.center_head.width!=256 or len(parent.center_head.transitions)!=2:
        raise ValueError('RETAINED_REQUIRES_FULL_CENTER_FUSION')
    model=copy.deepcopy(parent);model.__class__=RetainedInstanceTrunk
    model.global_pocket=nn.Sequential(nn.Linear(768,128),nn.SiLU(),nn.Linear(128,1)).to(next(parent.parameters()))
    model.instance_adapter=nn.Sequential(nn.Linear(784,64),nn.SiLU(),nn.Linear(64,416)).to(next(parent.parameters()))
    model.pocket_membership=PocketMembership().to(next(parent.parameters()))
    for module in (model.global_pocket,model.instance_adapter):
        nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)
    model.set_phase('joint')
    old,new=parent.state_dict(),model.state_dict()
    if not set(old).issubset(new) or any(not torch.equal(v,new[k]) for k,v in old.items()):
        raise ValueError('RETAINED_PARENT_NOT_EXACT')
    additions={k:new[k].numel() for k in set(new)-set(old)}
    if sum(additions.values())!=276450:raise ValueError('RETAINED_ADDED_PARAMETER_BUDGET')
    return model,dict(architecture_id=ARCHITECTURE_ID,parent_parameters=sum(p.numel() for p in parent.parameters()),
        parameters=sum(p.numel() for p in model.parameters()),added_parameters=sum(additions.values()),
        inherited_all_exact=True,retired_keys=[],added_keys=sorted(additions),optimizer='fresh')
