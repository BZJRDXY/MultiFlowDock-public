"""Equivalent sparse residue/chi decode for the experimental joint solver.

Only disjoint read/write chi operations commute. The schedule preserves every
dependency in original PT order, including cross-residue groups. No chi, atom,
mask, Rodrigues sign or covalent graph is removed to gain speed.
"""
import torch
from . import state as sm


class DecodePlan:
    def __init__(self,batch):
        self.batch=batch
        axes=batch['prot_chi_axis'].long().detach().cpu()
        members=batch['prot_chi_group_index'].long().detach().cpu()
        ptr=batch['prot_chi_group_ptr'].long().detach().cpu()
        mask=batch['prot_chi_action_valid'].bool().detach().cpu()
        n=batch['prot_atom_pos_apo'].shape[0]
        if ptr.numel()!=len(axes)+1:raise ValueError('CHI_PTR_NOT_AUTHORITATIVE')
        last={};levels=[]
        for cid,(a,b) in enumerate(axes.tolist()):
            if not bool(mask[cid]):continue
            ids=members[int(ptr[cid]):int(ptr[cid+1])].tolist()
            if not ids:continue
            if len(set(ids))!=len(ids) or min([a,b,*ids])<0 or max([a,b,*ids])>=n:
                raise ValueError('CHI_IDENTITY_NOT_PARALLELIZABLE')
            touched=set(ids)|{a,b}
            level=1+max((last.get(i,-1) for i in touched),default=-1)
            while len(levels)<=level:levels.append([])
            levels[level].append((cid,a,b,ids))
            for i in touched:last[i]=level
        self.levels=[];device=batch['prot_atom_pos_apo'].device
        for level in levels:
            cids=[];axes=[];flat=[];owner=[]
            for j,(cid,a,b,ids) in enumerate(level):
                cids.append(cid);axes.append([a,b]);flat.extend(ids);owner.extend([j]*len(ids))
            self.levels.append(tuple(torch.tensor(v,device=device,dtype=torch.long)
                                     for v in [cids,axes,flat,owner]))

    def __call__(self,state):
        b=self.batch
        lig_internal=sm.apply_packed_ligand_torsions(b,b['lig_atom_pos_seed'].to(state.lig_translation),state.lig_torsion)
        lig=lig_internal.clone();ptr=b['lig_ptr'].long()
        for bid,(lo,hi) in enumerate(zip(ptr[:-1].tolist(),ptr[1:].tolist())):
            lig[lo:hi]=(lig_internal[lo:hi]-lig_internal[lo:hi].mean(0)) @ state.lig_rotation[bid].T+state.lig_translation[bid]
        apo=b['prot_atom_pos_apo'].to(state.prot_frame_translation);ri=b['prot_atom_res_index'].long()
        centers=b['prot_res_frame_apo_t'].to(apo);physical=b['prot_res_frame_input_valid'].bool()
        if bool((b['prot_res_frame_action_valid'].bool() & ~physical).any()):
            raise ValueError('FRAME_ACTION_EXCEEDS_INPUT_VALID')
        rotation=sm.so3_exp(state.prot_frame_rotation)
        xyz=torch.einsum('nij,nj->ni',rotation[ri],apo-centers[ri])+centers[ri]+state.prot_frame_translation[ri]
        xyz=torch.where(physical[ri,None],xyz,apo)
        for cids,axis,ids,owner in self.levels:
            origin=xyz[axis[:,0]];vector=xyz[axis[:,1]]-origin
            norm=vector.norm(dim=-1);keep=norm>=1e-8
            if not bool(keep.all()):
                selected=keep[owner];ids=ids[selected];owner=owner[selected]
            if not ids.numel():continue
            unit=vector/norm.clamp_min(1e-8)[:,None]
            angle=-state.prot_chi[cids]
            if not angle.requires_grad:
                selected=angle[owner].abs()>=1e-12;ids=ids[selected];owner=owner[selected]
            if not ids.numel():continue
            p=xyz[ids]-origin[owner];k=unit[owner]
            cos=angle.cos()[owner,None];sin=angle.sin()[owner,None]
            moved=p*cos+torch.linalg.cross(k,p)*sin+k*(p*k).sum(-1,keepdim=True)*(1-cos)+origin[owner]
            xyz=xyz.index_copy(0,ids,moved)
        return lig,xyz
