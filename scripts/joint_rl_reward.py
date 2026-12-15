"""CPU terminal feedback; reference data never enters policy observations."""
from pathlib import Path
import json
import math
import subprocess
import sys
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from rdkit import Chem
from multiflowdock.data_v2.pose_quality import stable_core
from multiflowdock.models.terminal_complex_quality import chi_geometry
from multiflowdock.dynamic_v2.evaluation import _proper_kabsch,ligand_automorphism_permutations


def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def graph_exclusions(n,edges):
    neighbors=[set() for _ in range(n)]
    for i,j in np.asarray(edges).T:
        if i!=j:neighbors[int(i)].add(int(j));neighbors[int(j)].add(int(i))
    excluded=set()
    for i in range(n):
        two=set(neighbors[i])
        for j in neighbors[i]:two.update(neighbors[j])
        excluded.update((min(i,j),max(i,j)) for j in two if i!=j)
    return excluded # 1-2/1-3 only; 1-4 pairs remain explicitly scored.


def overlap(x,r,exclude,heavy):
    ids=np.flatnonzero(heavy);xyz=x[ids];rad=r[ids]
    pairs=cKDTree(xyz).query_pairs(float(2*rad.max()),output_type='ndarray')
    if not len(pairs):return 0.
    keep=np.array([(min(int(ids[i]),int(ids[j])),max(int(ids[i]),int(ids[j]))) not in exclude for i,j in pairs]);pairs=pairs[keep]
    d=np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=-1)
    # Continuous overlap beyond the official Probe serious-overlap margin,
    # using INPUT radii. This is a named proxy, not official Probe output.
    e=np.maximum(rad[pairs[:,0]]+rad[pairs[:,1]]-d-.4,0.)
    return float(np.square(e).sum()/len(ids))


def build_context(source,meta):
    replay=torch.load(meta['replay_input'],map_location='cpu',weights_only=True);x=replay['inputs'];pt=Path(meta['pt_directory']);y=torch.load(pt/'target/target_graph.pt',weights_only=True);y.update(torch.load(pt/'target/protein_endpoint_target.pt',weights_only=True))
    p=y['target_prot_atom_pos_holo_aligned'].float();l=y['target_lig_atom_pos_holo_apo'].float();rv=y['target_prot_atom_valid'].bool()&torch.isfinite(p).all(-1);heavy=np.array(meta.get('protein_heavy_mask',x['prot_atom_is_heavy'].tolist()),bool)
    x=dict(x,prot_atom_is_heavy=torch.tensor(heavy));core=stable_core(x,rv,allow_partial=True)
    ri=x['prot_atom_res_index'].long();near=(torch.cdist(p,l).amin(-1)<=5)&rv&torch.tensor(heavy);pocket=set(ri[near].tolist());lookup={(int(ri[i]),a.strip()):i for i,a in enumerate(x['prot_atom_name'])};bb=[lookup.get((r,n),-1) for r in sorted(pocket) for n in ['N','CA','C','O']]
    if not bb or min(bb)<0 or not bool(rv[bb].all()):raise ValueError('REFERENCE_BB_INCOMPLETE')
    quads=x['prot_chi_quad'].long();inp=x['prot_chi_input_valid'].bool();cr=x['prot_chi_res_index'].long();theta,present=chi_geometry(p,quads,rv,inp);req=inp&torch.tensor([int(r) in pocket for r in cr]);eligible_chi=bool(req.any()) and bool(present[req].all())
    mol=Chem.SDMolSupplier(str(source/'raw_ligand.sdf'),removeHs=False)[0];perms,trunc=ligand_automorphism_permutations(mol)
    if trunc:raise ValueError('SYMMETRY_TRUNCATED')
    n=len(heavy);le=np.array([[b.GetBeginAtomIdx(),b.GetEndAtomIdx()] for b in mol.GetBonds()],int).T;pe=x['prot_atom_bond_index'].numpy();combined=np.concatenate([pe,le+n],axis=1);exclude=graph_exclusions(n+len(l),combined)
    radii=np.concatenate([x['prot_atom_vdw_r'].numpy(),np.array([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])]);h=np.concatenate([heavy,np.ones(len(l),bool)])
    start=np.concatenate([x['prot_atom_pos_apo'].numpy(),x['lig_atom_pos_seed'].numpy()]);bondlength=np.linalg.norm(start[combined[0]]-start[combined[1]],axis=-1)
    chirals=[]
    for a in mol.GetAtoms():
        if a.GetChiralTag()==Chem.ChiralType.CHI_UNSPECIFIED:continue
        nbr=[q.GetIdx() for q in a.GetNeighbors()][:3]
        if len(nbr)==3:chirals.append([a.GetIdx()]+nbr)
    context=dict(source=str(source),meta=meta,x=x,reference_protein=p,reference_ligand=l,reference_valid=rv,core=core,bb=bb,pocket=sorted(pocket),quads=quads,inp=inp,chi_req=req,chi_reference=theta,chi_period=x['prot_chi_period_rad'].float(),chi_res=cr,chi_eligible=eligible_chi,permutations=perms,excluded=exclude,radii=radii,heavy=h,bonds=combined,bondlength=bondlength,chirals=chirals,ligand_seed=x['lig_atom_pos_seed'].numpy(),scope='Training-reference terminal feedback; fixed R5/core, residue-macro periodic chi, same molecular identity; INPUT-only forward separately loaded')
    return context


def export_case(ctx,p,l,folder):
    folder.mkdir(parents=True,exist_ok=False);meta=ctx['meta'];lines=[];source=Path(ctx['source']);mapping={tuple(k):i for i,k in enumerate(meta['atom_keys'])};last=None
    for line in (source/'raw_protein.pdb').read_text().splitlines():
        if not line.startswith(('ATOM  ','HETATM')):continue
        key=(line[21].strip(),int(line[22:26]),line[26].strip(),line[12:16].strip());idx=mapping.get(key)
        if idx is None or not ctx['heavy'][idx]:continue
        if last is not None and last!=key[0]:lines.append('TER')
        lines.append(line[:30]+''.join('%8.3f'%v for v in p[idx])+line[54:]);last=key[0]
    (folder/'protein.pdb').write_text('\n'.join(lines)+'\nTER\nEND\n');mol=Chem.SDMolSupplier(str(source/'raw_ligand.sdf'),removeHs=False)[0]
    for i,xyz in enumerate(l):mol.GetConformer().SetAtomPosition(i,[float(v) for v in xyz])
    with Chem.SDWriter(str(folder/'ligand.sdf')) as writer:writer.write(mol)
    data=dict(atoms=[dict(name='L'+str(i+1),element=a.GetSymbol(),xyz=l[i].tolist(),formal_charge=a.GetFormalCharge(),chiral_tag=str(a.GetChiralTag())) for i,a in enumerate(mol.GetAtoms())],bonds=[[b.GetBeginAtomIdx(),b.GetEndAtomIdx()] for b in mol.GetBonds()],bond_orders=[b.GetBondTypeAsDouble() for b in mol.GetBonds()],authoritative_sdf_unchanged=True)
    dump(folder/'ligand_ost_connectivity.json',data)
    dump(folder/'scope.json',dict(original_protein_heavy_atoms=int(ctx['heavy'][:len(p)].sum()),observed_protein_heavy_atoms=int(ctx['heavy'][:len(p)].sum()),coordinates='Raw terminal; no relaxation; isotope H excluded'))


def coordinate_metrics(ctx,p,l):
    p=torch.as_tensor(p).float();l=torch.as_tensor(l).float();rp=ctx['reference_protein'];rl=ctx['reference_ligand'];core=ctx['core'];rot,_=_proper_kabsch(p[core],rp[core]);pf=(p-p[core].mean(0))@rot.T+rp[core].mean(0);lf=(l-p[core].mean(0))@rot.T+rp[core].mean(0)
    pose=min(float((lf-rl[torch.tensor(perm)]).square().sum(-1).mean().sqrt()) for perm in ctx['permutations']);bb=float((pf[ctx['bb']]-rp[ctx['bb']]).square().sum(-1).mean().sqrt());angles,present=chi_geometry(p,ctx['quads'],torch.isfinite(p).all(-1),ctx['inp']);req=ctx['chi_req'];period=ctx['chi_period'];errors=((angles-ctx['chi_reference']+period/2)%period-period/2).abs();cr=ctx['chi_res']
    chi=[float((errors[req&(cr==r)]*180/math.pi).mean()) for r in ctx['pocket'] if bool((req&(cr==r)).any())]
    # Normalize each legal period, then macro-average residues, including pi
    # symmetric terminal chis. 1 means exact recovery; never fill missing chi.
    xs=[float((1-errors[req&(cr==r)]/(period[req&(cr==r)]/2)).mean()) for r in ctx['pocket'] if bool((req&(cr==r)).any())]
    eligible=ctx['chi_eligible'] and bool(present[req].all())
    return dict(pose_rmsd_A=pose,S2=pose<2,BB_R5_A=bb,chi_R5_resmacro_deg=sum(chi)/len(chi) if chi and eligible else None,X=sum(xs)/len(xs) if xs and eligible else None)


def terminal_reward(ctx,p,l,config,*,plif=None):
    p=np.asarray(p,dtype=float);l=np.asarray(l,dtype=float);invalid=[]
    if not np.isfinite(p).all() or not np.isfinite(l).all():return dict(reward=-2.,invalid=['NONFINITE_GENERATED_COORDINATES'])
    xyz=np.concatenate([p,l]);edge=ctx['bonds'];delta=np.abs(np.linalg.norm(xyz[edge[0]]-xyz[edge[1]],axis=-1)-ctx['bondlength']);max_bond=float(delta.max()) if len(delta) else 0.
    # This tests introduced breakage of the decoder's fixed bond invariant,
    # not a new official physical-validity criterion or experimental bond truth.
    if max_bond>config['generated_bond_invariant_tolerance_A']:invalid.append('GENERATED_COVALENT_INVARIANT_BREAK')
    for ids in ctx['chirals']:
        v=l[ids[1:]]-l[ids[0]];s=ctx['ligand_seed'];v0=s[ids[1:]]-s[ids[0]]
        if np.linalg.det(v)*np.linalg.det(v0)<0:invalid.append('GENERATED_LIGAND_CHIRAL_INVERSION');break
    metrics=coordinate_metrics(ctx,p,l);clash=overlap(xyz,ctx['radii'],ctx['excluded'],ctx['heavy']);C=clash/(1+clash);D=1/(1+metrics['pose_rmsd_A']/2);B=1/(1+(metrics['BB_R5_A']/config['BB_scale_A'])**2)
    X=metrics['X'];I=None;technical=False
    feedback_eligible=ctx.get('PLIF_feedback_eligible',ctx.get('PLIF_reference_eligible',False))
    if feedback_eligible:
        if plif is None or plif.get('status')!='MEASURED' or plif.get('f1') is None:technical=True
        else:I=float(plif['f1'])
    # Success bonus 4 exceeds the full auxiliary spread (D+Q in [0,2]);
    # valid individual successes outrank valid failures. No population guarantee.
    Q=.25*B+.25*(X if X is not None else 0.)+.25*(I if I is not None and metrics['pose_rmsd_A']<4 else 0.)-.25*C
    reward=4*int(metrics['S2'])+D+Q
    if invalid:reward=-2.
    return dict(**metrics,reward=reward,invalid=invalid,maximum_introduced_bond_delta_A=max_bond,D=D,B=B,clash_proxy=C,clash_proxy_unbounded=clash,I=I,PLIF_reference_eligible=ctx.get('PLIF_reference_eligible',False),PLIF_feedback_eligible=feedback_eligible,PLIF_status=(plif or {}).get('status','NOT_REQUESTED'),PLIF_technical_failure=technical,reward_status='TECHNICAL_FAILURE' if technical else 'DEFINED',scope='Training proxy only. Invalid overrides all positive terms. NA components fixed per UID, no candidate-dependent renormalization. 1-4 retained. No energy or official joint-validity claim.')
