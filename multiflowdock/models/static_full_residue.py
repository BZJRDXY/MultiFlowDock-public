"""FR50 experimental Trunk: no learned residue/edge pruning.

Retain input geometry encoders; jointly attend all residues and ligand atoms;
choose one instance anchor, then decode a mask over EVERY retained residue.
This model is not a production inference replacement until qualified/trained.
"""
import copy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from .static_dp53 import choose_seed
from .static_dp53_pocket_v2 import hard_mean_surrogate

ARCHITECTURE_ID='coflowdock-full-residue-fr50-v1'
ENCODER_MODULES=('protein_input','esm_input','protein_edge_init','ligand_input',
 'ligand_edge_init','ligand_bond_attr_adapter','ligand_spatial_edge_init',
 'ligand_geometry_single_update','protein_blocks','ligand_blocks','recycle_single')


class InputEncoder(StaticApoLigandPriorTrunk):
    @classmethod
    def extract(cls,parent):
        encoder=copy.deepcopy(parent);encoder.__class__=cls
        for name in list(encoder._modules):
            if name not in ENCODER_MODULES:delattr(encoder,name)
        for name in list(encoder._parameters):
            if name!='ligand_geometry_residual_scale':delattr(encoder,name)
        for name in list(encoder._buffers):delattr(encoder,name)
        return encoder

    def forward(self,x):
        p0=self.protein_input(x['prot_res_feat'].float())
        esm=x.get('sidecar_esm_res_emb')
        if torch.is_tensor(esm) and esm.numel():
            if esm.shape[0]!=len(p0):raise ValueError('FR50_ESM_RESIDUE_MISMATCH')
            p0=p0+self.esm_input(esm.float())
        l0=self.ligand_input(x['lig_atom_feat'].float())
        pe,pp=self._build_res_edges(x['prot_res_pos'].float(),x.get('prot_res_edge_index'),x['res_batch'])
        le,lp=self._build_lig_edges(x['lig_atom_pos_seed'].float(),x.get('lig_bond_edge_index'),
                                   x.get('lig_bond_edge_attr'),x['atom_batch'])
        p,l=p0,l0
        for recycle in range(self.intra_recycle_steps):
            if recycle:
                p=p0+self.recycle_single(p.detach() if self.recycle_detach else p)
                l=l0+self.recycle_single(l.detach() if self.recycle_detach else l)
            p,l,_,_=self._run_single_blocks(p,l,pe,pp,le,lp)
        geometry=self._build_ligand_geometry_residual(x['lig_atom_pos_seed'].float(),
            x.get('lig_bond_edge_index'),x.get('rotatable_bonds'),x['atom_batch'])
        return p,l+self.ligand_geometry_residual_scale.to(l)*geometry.to(l)


class CrossUpdate(nn.Module):
    def __init__(self,width=512,heads=8):
        super().__init__();self.heads=heads;self.width=width
        self.qnorm=nn.LayerNorm(width);self.knorm=nn.LayerNorm(width)
        self.q=nn.Linear(width,width);self.kv=nn.Linear(width,2*width)
        self.out=nn.Linear(width,width)
        self.ffnorm=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,4*width),nn.SiLU(),nn.Linear(4*width,width))

    def forward(self,query,memory):
        q=self.q(self.qnorm(query));k,v=self.kv(self.knorm(memory)).chunk(2,-1)
        split=lambda x:x.reshape(len(x),self.heads,self.width//self.heads).transpose(0,1).unsqueeze(0)
        attended=F.scaled_dot_product_attention(split(q),split(k),split(v),dropout_p=0.)
        attended=attended.squeeze(0).transpose(0,1).reshape(len(query),self.width)
        query=query+self.out(attended)
        return query+self.ff(self.ffnorm(query))


class JointBlock(nn.Module):
    def __init__(self,width):
        super().__init__();self.protein=CrossUpdate(width);self.ligand=CrossUpdate(width)

    def forward(self,p,l):
        # Simultaneous updates; every residue and every atom remains present.
        return self.protein(p,l),self.ligand(l,p)


@dataclass
class FullResidueOutput:
    global_logits: torch.Tensor
    pocket_logits: torch.Tensor
    pocket_res_mask: torch.Tensor
    center: torch.Tensor | None
    center_surrogate: torch.Tensor | None
    seed_index: int
    residue_features: torch.Tensor
    ligand_features: torch.Tensor
    recycle_logits: tuple
    instance_permutation: torch.Tensor | None = None

    def dynamic_inputs(self):
        if self.center is None:raise ValueError('FR50_EMPTY_POCKET')
        return dict(initial_center=self.center[None],pocket_res_mask=self.pocket_res_mask)


class FullResidueTrunk(nn.Module):
    architecture_id=ARCHITECTURE_ID

    def __init__(self,encoder,width=512,joint_blocks=5,instance_recycles=3):
        super().__init__();self.encoder=encoder;self.width=width
        self.instance_recycles=instance_recycles;self.phase='joint'
        self.activation_checkpointing=True
        self.protein_project=nn.Linear(256,width);self.ligand_project=nn.Linear(256,width)
        self.joint=nn.ModuleList([JointBlock(width) for _ in range(joint_blocks)])
        self.global_readout=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),nn.Linear(128,1))
        self.seed_condition=nn.Sequential(nn.Linear(width+32,width),nn.SiLU(),nn.Linear(width,width))
        self.instance_update=CrossUpdate(width)
        self.feedback=nn.Linear(1,width,bias=False)
        self.pocket_readout=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),nn.Linear(128,1))
        # Auxiliary physical distance prediction, never used to prune forward.
        self.distance_protein=nn.Linear(width,24*8)
        self.distance_ligand=nn.Linear(width,24*8)

    @classmethod
    def from_parent(cls,parent,**kwargs):
        if type(parent) is not StaticApoLigandPriorTrunk or parent.hidden!=256:
            raise ValueError('FR50_REQUIRES_ORIGINAL_256_STATIC_PARENT')
        model=cls(InputEncoder.extract(parent),**kwargs)
        model.register_buffer('distance_bin_centers',parent.global_distance_bin_centers.detach().clone())
        return model

    def set_phase(self,phase):
        if phase not in ('global','joint'):raise ValueError('FR50_UNKNOWN_PHASE')
        self.phase=phase
        self.dp53_phase=phase  # Shared training journal field, not a DP53 architecture.
        conditional=('seed_condition.','instance_update.','feedback.','pocket_readout.')
        for name,p in self.named_parameters():p.requires_grad_(phase=='joint' or not name.startswith(conditional))

    def forward(self,*,seed_generator=None,instance_seed_index=None,instance_permutation=None,**x):
        if any(k.startswith('target') or 'holo' in k or k in ('pocket_res_mask','x_t','time') for k in x):
            raise ValueError('FR50_REFERENCE_OR_DYNAMIC_INPUT_FORBIDDEN')
        if x['n_atom'].numel()!=1 or not bool((x['res_batch']==0).all()):
            raise ValueError('FR50_ONE_COMPLEX_PER_FORWARD')
        if len(x['prot_res_pos'])==0 or len(x['lig_atom_feat'])==0:raise ValueError('FR50_EMPTY_INPUT')
        p,l=self.encoder(x);p=self.protein_project(p);l=self.ligand_project(l)
        for block in self.joint:
            if self.training and self.activation_checkpointing:
                p,l=checkpoint(block,p,l,use_reentrant=False)
            else:p,l=block(p,l)
        global_logits=self.global_readout(p).squeeze(-1).float()
        if not torch.isfinite(global_logits).all():raise ValueError('FR50_NONFINITE_GLOBAL')
        if instance_seed_index is None:
            seed,_=choose_seed(global_logits.detach(),training=self.training,generator=seed_generator)
        else:seed=int(instance_seed_index)
        if not 0<=seed<len(p):raise ValueError('FR50_INVALID_SEED')
        if self.phase=='global':
            return FullResidueOutput(global_logits,global_logits,global_logits.detach()>=0,
                                     None,None,seed,p,l,(),instance_permutation)
        selection=torch.zeros_like(global_logits);selection[seed]=1
        if self.training and instance_seed_index is None:
            soft=global_logits.softmax(0);selection=selection+(soft-soft.detach())
        pos=x['prot_res_pos'].float()
        seed_pos=(selection[:,None]*pos).sum(0)
        seed_feature=(selection[:,None]*p).sum(0)
        d=(pos-seed_pos).norm(dim=-1)
        rbf=torch.exp(-.5*((d[:,None]-torch.linspace(0,96,32,device=d.device))/3.2).square())
        condition=self.seed_condition(torch.cat((seed_feature.expand_as(p),rbf.to(p)),-1))
        state=p+condition;logits=[]
        for i in range(self.instance_recycles):
            if i:state=state+condition+self.feedback(logits[-1].sigmoid()[:,None].to(state))
            if self.training and self.activation_checkpointing:
                state=checkpoint(self.instance_update,state,l,use_reentrant=False)
            else:state=self.instance_update(state,l)
            logits.append(self.pocket_readout(state).squeeze(-1).float())
        final=logits[-1]
        if not torch.isfinite(final).all():raise ValueError('FR50_NONFINITE_POCKET')
        mask=final.detach()>=0
        center=pos[mask].mean(0) if bool(mask.any()) else None
        return FullResidueOutput(global_logits,final,mask,center,hard_mean_surrogate(final,pos),
                                 seed,p,l,tuple(logits),instance_permutation)

    def distance_chunks(self,result,chunk_residues=128):
        if chunk_residues<1:raise ValueError('FR50_BAD_DISTANCE_CHUNK')
        ligand=self.distance_ligand(result.ligand_features.to(self.distance_ligand.weight.dtype)).reshape(-1,24,8)
        for start in range(0,len(result.residue_features),chunk_residues):
            protein=self.distance_protein(result.residue_features[start:start+chunk_residues].to(
                self.distance_protein.weight.dtype)).reshape(-1,24,8)
            yield start,torch.einsum('abd,rbd->arb',ligand,protein)/(8**.5)


def migration_report(parent,model):
    original=parent.state_dict();retained=model.encoder.state_dict()
    if any(not torch.equal(v,original[k]) for k,v in retained.items()):
        raise ValueError('FR50_INHERITANCE_NOT_EXACT')
    return dict(architecture_id=ARCHITECTURE_ID,
        parameters=sum(p.numel() for p in model.parameters()),
        inherited_parameters=sum(p.numel() for p in model.encoder.parameters()),
        inherited_exact=True,optimizer='fresh',
        removed_modules=sorted(set(parent._modules)-set(model.encoder._modules)),
        semantic_selection='one_instance_anchor_only; full_residue_mask_decode')


def migrate_parent(parent):
    model=FullResidueTrunk.from_parent(parent)
    return model,migration_report(parent,model)
