"""Online legal decoys and measured-reference pose labels, TARGET-only path."""
import math
import torch
from multiflowdock.dynamic_v2.state import so3_exp, apply_packed_ligand_torsions
from multiflowdock.dynamic_v2.evaluation import _proper_kabsch
from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta
from .affinity import terminal_complex_kwargs

LABEL_PROTOCOL = 'measured_holo_apo_dense_core_fit_interface_distance_quality_v1'
COMMON_LABEL_PROTOCOL = 'measured_holo_apo_dense_common_core_fit_interface_distance_quality_v2'
SWAPS = {'ASP': [('OD1','OD2')], 'GLU': [('OE1','OE2')],
         'ARG': [('NH1','NH2')], 'PHE': [('CD1','CD2'),('CE1','CE2')],
         'TYR': [('CD1','CD2'),('CE1','CE2')]}


def scorer_kwargs(inputs, ligand, protein, valid, device):
    kw = terminal_complex_kwargs(inputs,ligand,protein,valid,device)
    for key in ('atom_batch','res_batch','prot_atom_batch','lig_atom_pos_seed'):
        kw.pop(key)
    kw['lig_atom_feat'] = torch.as_tensor(inputs['lig_atom_feat'],device=device)
    kw['prot_atom_bond_index'] = torch.as_tensor(inputs['prot_atom_bond_index'],device=device)
    return kw


def stable_core(inputs, target_valid, *, allow_partial=False):
    """Predeclared apo-only high contact-degree half of observed complete CAs.

    TARGET validity checks mapping coverage only; it does not select a different
    core. Degenerate/unmapped cores fail instead of changing the scoring rule.
    """
    names = inputs['prot_atom_name']
    ri = torch.as_tensor(inputs['prot_atom_res_index']).long()
    ca = torch.tensor([n.strip()=='CA' for n in names])
    complete = torch.as_tensor(inputs['prot_res_bb_complete']).bool()
    atom_ids = ca.nonzero().flatten()
    atom_ids = atom_ids[complete[ri[atom_ids]]]
    apo = torch.as_tensor(inputs['prot_atom_pos_apo']).float()
    minimum=3 if allow_partial else 20
    if len(atom_ids)<minimum:raise ValueError('POSE_CORE_TOO_SMALL')
    d = torch.cdist(apo[atom_ids],apo[atom_ids])
    degree = ((d<8)&(d>1e-3)).sum(-1)
    ids = atom_ids[degree.argsort(descending=True,stable=True)[:max(20,len(atom_ids)//2)]]
    mapped=torch.as_tensor(target_valid).bool()[ids]
    if allow_partial:
        # Fix this common set from INPUT geometry and reference mapping once.
        # No candidate coordinate, fit residual or ligand pose selects points.
        ids=ids[mapped]
        if len(ids)<3:raise ValueError('POSE_COMMON_CORE_TOO_SMALL')
    elif not mapped.all():raise ValueError('POSE_CORE_MAPPING_INCOMPLETE')
    return ids


def _protein_swaps(inputs, valid):
    ri = torch.as_tensor(inputs['prot_atom_res_index']).long()
    names = inputs['prot_atom_name']; residues=inputs['prot_res_resname']
    groups=[]
    for r,resname in enumerate(residues):
        pairs=SWAPS.get(str(resname),[])
        if not pairs:continue
        lookup={str(names[i]).strip():i for i in (ri==r).nonzero().flatten().tolist() if valid[i]}
        if all(a in lookup and b in lookup for a,b in pairs):
            groups.append([(lookup[a],lookup[b]) for a,b in pairs])
    return groups


def quality_labels(inputs, targets, ligand, protein, candidate_valid, permutations, *, fit_mode='apo_dense_core'):
    """One receptor fit applied to whole complex; no ligand-only alignment.

    Reference interface pairs and denominator are fixed before testing candidate.
    Ligand permutations are stereo-valid global automorphisms; protein swaps are
    complete chemically legal residue groups, never independent per-pair picks.
    """
    ref_l=torch.as_tensor(targets['target_lig_atom_pos_holo_apo']).float()
    ref_p=torch.as_tensor(targets['target_prot_atom_pos_holo_aligned']).float()
    valid=torch.as_tensor(targets['target_prot_atom_valid']).bool()
    if not torch.as_tensor(targets['target_lig_atom_valid']).all():raise ValueError('POSE_LIGAND_REFERENCE_INCOMPLETE')
    if fit_mode in ('apo_dense_core','apo_dense_common_core'):
        core=stable_core(inputs,valid,allow_partial=fit_mode=='apo_dense_common_core')
        if not torch.as_tensor(candidate_valid)[core].all():raise ValueError('POSE_CANDIDATE_CORE_INCOMPLETE')
        source=protein.float()[core];target=ref_p[core]
        if any(torch.linalg.svdvals(p-p.mean(0))[1]<1e-3 for p in (source,target)):
            raise ValueError('POSE_CORE_DEGENERATE')
        rotation,_=_proper_kabsch(source,target)
        lig=(ligand.float()-source.mean(0))@rotation.T+target.mean(0)
        prot=(protein.float()-source.mean(0))@rotation.T+target.mean(0)
    elif fit_mode=='fixed_apo_gauge':
        core=[];lig=ligand.float();prot=protein.float()
    else:raise ValueError('UNKNOWN_POSE_SCORE_GAUGE')
    heavy=torch.as_tensor(inputs['prot_atom_is_heavy']).bool()
    pair_p,pair_l=(torch.cdist(ref_p,ref_l).lt(6)&(valid&heavy)[:,None]).nonzero(as_tuple=True)
    if not len(pair_p):raise ValueError('POSE_NO_REFERENCE_INTERFACE')
    ref_d=(ref_p[pair_p]-ref_l[pair_l]).norm(dim=-1)
    rmsds=[];fixed=[];qualities=[]
    groups=_protein_swaps(inputs,valid)
    cv=torch.as_tensor(candidate_valid).bool()
    def pair_scores(pp,ll,vv):
        err=((pp[pair_p]-ll[pair_l]).norm(dim=-1)-ref_d).abs()
        return (err[:,None]<torch.tensor([.5,1.,2.,4.])).float().mean(-1)*vv[pair_p]
    for perm in permutations:
        idx=torch.as_tensor(perm).long()
        ll=lig[idx]
        rmsds.append((ll-ref_l).square().sum(-1).mean().sqrt())
        fixed.append((ligand[idx]-ref_l).square().sum(-1).mean().sqrt())
        pp=prot.clone();vv=cv.clone();scores=pair_scores(pp,ll,vv)
        for swaps in groups:
            alt=pp.clone();av=vv.clone();affected=torch.zeros(len(pair_p),dtype=torch.bool)
            for a,b in swaps:
                alt[a],alt[b]=pp[b].clone(),pp[a].clone()
                av[a],av[b]=vv[b].clone(),vv[a].clone()
                affected|=(pair_p==a)|(pair_p==b)
            new=pair_scores(alt,ll,av)
            if new[affected].sum()>scores[affected].sum():pp,vv,scores=alt,av,new
        qualities.append(scores.mean())
    rmsd=float(torch.stack(rmsds).min())
    return dict(bin=int(torch.bucketize(torch.tensor(rmsd),torch.tensor([1.,2.,4.,8.]),right=True)),
        rmsd=rmsd,fixed_gauge_rmsd=float(torch.stack(fixed).min()),
        interface_quality=float(torch.stack(qualities).max()),interface_pairs=len(pair_p),
        interface_coverage=float(cv[pair_p].float().mean()),core_atoms=len(core),fit_mode=fit_mode)


def online_candidates(sample, seed):
    """K=4, independent protein/ligand legal actions. Source stays loss-side.

    Protein states use measured holo/experimental apo and valid chi rotations.
    Ligand uses rigid motion and non-ring rotors only: no independent atom noise.
    """
    x,y=sample.inputs,sample.targets
    g=torch.Generator().manual_seed(seed)
    lig=torch.as_tensor(y['target_lig_atom_pos_holo_apo']).float()
    holo=torch.as_tensor(y['target_prot_atom_pos_holo_aligned']).float()
    apo=torch.as_tensor(x['prot_atom_pos_apo']).float()
    valid=torch.as_tensor(y['target_prot_atom_valid']).bool()
    topo={key:torch.as_tensor(x[source]) for key,source in {
        'lig_torsion_rotatable_bonds':'torsion_v2_rotatable_bonds',
        'lig_torsion_group_ptr':'torsion_v2_group_offsets',
        'lig_torsion_group_indices':'torsion_v2_group_indices',
        'lig_torsion_apply_order':'torsion_v2_apply_order',
        'lig_torsion_action_valid':'torsion_v2_action_valid_mask'}.items()}
    result=[]
    # Source and magnitude are randomized within each quota across epochs.
    for kind in range(4):
        protein=holo.clone() if torch.rand((),generator=g)<.5 else apo.clone()
        pv=valid.clone() if torch.equal(protein,holo) else torch.ones(len(apo),dtype=torch.bool)
        if kind==2:
            base_kind=int(torch.randint(0,2,(),generator=g))
            protein=holo.clone() if base_kind==0 else apo.clone()
            pv=valid.clone() if base_kind==0 else torch.ones(len(apo),dtype=torch.bool)
            chi_valid=torch.as_tensor(x['prot_chi_action_valid']).bool()
            delta=torch.randn(len(chi_valid),generator=g)*.8
            axis=torch.as_tensor(x['prot_chi_axis']).long()
            ptr=torch.as_tensor(x['prot_chi_group_ptr']).long()
            members=torch.as_tensor(x['prot_chi_group_index']).long()
            action=chi_valid.clone()
            for i in range(len(action)):
                action[i]&=pv[axis[i]].all() & pv[members[ptr[i]:ptr[i+1]]].all()
            protein=apply_protein_chi_delta(protein,delta,axis,members,ptr,chi_mask=action)
        direction=torch.nn.functional.normalize(torch.randn(3,generator=g),dim=0)
        lo,span=[(.1,2.1),(2.,4.),(.1,2.1),(6.,8.)][kind]
        translation=direction*(lo+span*torch.rand((),generator=g))
        rotation=so3_exp(torch.randn(3,generator=g)*[.12,.4,.12,1.2][kind])
        angles=torch.randn(len(topo['lig_torsion_action_valid']),generator=g)*[.12,.8,.12,1.8][kind]
        candidate=apply_packed_ligand_torsions(topo,lig,angles)
        candidate=(candidate-candidate.mean(0))@rotation.T+lig.mean(0)+translation
        # Native measured and legal torsions preserve bonds; verify, don't claim
        # collision-free decoys (wrong poses deliberately contain collisions).
        bonds=torch.as_tensor(x['lig_bond_edge_index']).long()
        before=(lig[bonds[0]]-lig[bonds[1]]).norm(dim=-1)
        after=(candidate[bonds[0]]-candidate[bonds[1]]).norm(dim=-1)
        if not torch.isfinite(candidate).all() or (before-after).abs().max()>1e-3:
            raise ValueError('POSE_DECOY_BOND_INVARIANCE_FAILED')
        result.append((candidate,protein,pv,kind))
    # Counterfactual has exactly the same ligand as candidate 0; only protein
    # differs, making a protein-sensitive interface target a real requirement.
    result[2]=(result[0][0].clone(),result[2][1],result[2][2],2)
    return result
