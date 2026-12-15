"""INPUT-only features and measured-holo labels for terminal complex quality."""
import torch

from .pose_quality import scorer_kwargs, quality_labels, stable_core, online_candidates
from .collate import collate_strict_pt_v2
from ..models.terminal_complex_quality import BB_BOUNDARIES, backbone_geometry, chi_geometry
from ..dynamic_v2.state import (
    so3_exp, _constrain_independent_frames, _fill_unsupervised_frame_context,
    decode_state_coordinates, protein_covalent_constraint_metrics,
)
from ..dynamic_v2.evaluation import _proper_kabsch

LABEL_PROTOCOL='measured_holo_common_core_backbone_chi_interface_v2'
CANDIDATE_PROTOCOL='dynamic_constrained_frame_chi_crossed_k4_v1'
PREFERENCE_PROTOCOL='joint_structure_overlap_v3'


def build_overlap_preference_scope(inputs, metadata=None):
    """Consume explicit target-specific qualification; absence means abstention.

    Scope is label metadata, never a model input. Unrelated environment metals,
    cofactors or protein crosslinks do not exclude a task. The evidence producer
    must verify the target instance/order and relevant explicit connections.
    """
    metadata=metadata or {}
    scope=metadata.get('terminal_overlap_scope_v1')
    if scope is None:
        return dict(eligible=False,reason='target_connection_scope_unverified')
    if not isinstance(scope,dict):
        raise ValueError('OVERLAP_SCOPE_METADATA_NOT_MAPPING')
    if scope.get('eligible') is not True:
        return dict(eligible=False,reason=str(scope.get('reason','target_scope_abstention')))
    required=(scope.get('target_connection_status')=='verified_no_target_connection'
              and scope.get('atom_order_verified') is True
              and scope.get('heavy_atom_verified') is True
              and isinstance(scope.get('evidence'),str) and bool(scope['evidence']))
    if not required:
        return dict(eligible=False,reason='target_scope_incomplete_evidence')
    feat=torch.as_tensor(inputs['lig_atom_feat'])
    if feat.ndim!=2 or feat.shape[1]<21:
        return dict(eligible=False,reason='ligand_element_encoding_unavailable')
    atomic=torch.round(feat[:,20].float().clamp(0,1)*100)
    if not bool((atomic>1).all()):
        return dict(eligible=False,reason='ligand_not_canonical_heavy_only')
    heavy=inputs.get('prot_atom_is_heavy')
    if heavy is None or torch.as_tensor(heavy).ndim!=1:
        return dict(eligible=False,reason='protein_heavy_mask_unavailable')
    if len(torch.as_tensor(heavy))!=len(torch.as_tensor(inputs['prot_atom_pos_apo'])):
        raise ValueError('OVERLAP_PROTEIN_HEAVY_MASK_SHAPE')
    return dict(eligible=True,reason='verified_target_scope',evidence=scope['evidence'])


@torch.no_grad()
def candidate_geometry_diagnostics(inputs,ligand,protein,valid):
    """Direct INPUT/candidate diagnostics, not a learned calibrated score."""
    heavy=torch.as_tensor(inputs['prot_atom_is_heavy']).bool()&valid.bool()
    p=protein[heavy].float();l=ligand.float()
    count=0;minimum=None
    for chunk in p.split(128):
        distances=torch.cdist(chunk,l)
        count+=int((distances<1.).sum())
        value=float(distances.min())
        minimum=value if minimum is None else min(minimum,value)
    pairs=inputs.get('prot_peptide_atom_pair_index')
    result=dict(protein_ligand_heavy_pairs_below1a=count,protein_ligand_min_distance_a=minimum)
    if pairs is None:
        result.update(peptide_status='input_pair_index_unavailable',peptide_n=0)
    else:
        pairs=torch.as_tensor(pairs).long()
        mask=valid[pairs[0]]&valid[pairs[1]]
        a,b=pairs[:,mask]
        length=(protein[a]-protein[b]).norm(dim=-1)
        apo=torch.as_tensor(inputs['prot_atom_pos_apo'])
        before=(apo[a]-apo[b]).norm(dim=-1)
        result.update(peptide_status='available',peptide_n=len(length),
            peptide_length_max_a=float(length.max()) if len(length) else None,
            peptide_length_delta_apo_max_a=float((length-before).abs().max()) if len(length) else None,
            peptide_pairs_above1_8a=int((length>1.8).sum()))
    return result


def backbone_indices(inputs):
    n=len(inputs['prot_res_pos'])
    ids=torch.full((n,3),-1,dtype=torch.long)
    ri=torch.as_tensor(inputs['prot_atom_res_index']).long()
    for i,name in enumerate(inputs['prot_atom_name']):
        name=str(name).strip()
        if name in ('N','CA','C'):
            r=int(ri[i]);j=('N','CA','C').index(name)
            if ids[r,j]>=0:raise ValueError('COMPLEX_DUPLICATE_BACKBONE_ATOM')
            ids[r,j]=i
    return ids


def complex_scorer_kwargs(inputs,ligand,protein,valid,region,device):
    out=scorer_kwargs(inputs,ligand,protein,valid,device)
    out['protein_bb_index']=backbone_indices(inputs).to(device)
    out['apo_prot_atom_pos']=torch.as_tensor(inputs['prot_atom_pos_apo'],device=device)
    for key in ('prot_chi_quad','prot_chi_res_index','prot_chi_period_rad',
                'prot_chi_input_valid','prot_chi_order','prot_res_edge_index',
                'prot_res_frame_input_valid','prot_res_frame_action_valid'):
        out[key]=torch.as_tensor(inputs[key],device=device)
    out['fixed_region_mask']=torch.as_tensor(region,dtype=torch.bool,device=device)
    if out['fixed_region_mask'].shape != out['candidate_res_valid'].shape or not out['fixed_region_mask'].any():
        raise ValueError('COMPLEX_FIXED_PREDICTED_REGION_INVALID')
    return out


def _summary(errors,valid,region):
    mask=valid&region
    return float(errors[mask].mean()) if mask.any() else None


def complex_quality_labels(inputs,targets,ligand,protein,candidate_valid,permutations,
                           region,*,fit_mode='apo_dense_common_core'):
    label=quality_labels(inputs,targets,ligand,protein,candidate_valid,permutations,fit_mode=fit_mode)
    ref=torch.as_tensor(targets['target_prot_atom_pos_holo_aligned']).float()
    rv=torch.as_tensor(targets['target_prot_atom_valid']).bool()
    candidate=protein.float()
    cv=torch.as_tensor(candidate_valid).bool()
    if fit_mode!='fixed_apo_gauge':
        core=stable_core(inputs,rv,allow_partial=fit_mode=='apo_dense_common_core')
        source=candidate[core];destination=ref[core]
        rotation,_=_proper_kabsch(source,destination)
        candidate=(candidate-source.mean(0))@rotation.T+destination.mean(0)
    idx=backbone_indices(inputs)
    safe=idx.clamp_min(0)
    # Reference-defined denominator. A missing candidate is an error, not a
    # reason to remove a reference residue/chi from the loss or reported set.
    bm=(idx>=0).all(-1)&rv[safe].all(-1)&torch.isfinite(ref[safe]).all((-1,-2))
    present=(idx>=0).all(-1)&cv[safe].all(-1)&torch.isfinite(candidate[safe]).all((-1,-2))
    bb_error=(candidate[safe]-ref[safe]).square().sum(-1).mean(-1).sqrt()
    bb_error=torch.where(present,bb_error,torch.full_like(bb_error,16.))
    bb_error=torch.where(bm,bb_error,torch.zeros_like(bb_error))
    bins=torch.bucketize(bb_error,torch.tensor(BB_BOUNDARIES),right=True)
    quads=torch.as_tensor(inputs['prot_chi_quad']).long()
    input_chi=torch.as_tensor(inputs['prot_chi_input_valid']).bool()
    measured,cm=chi_geometry(ref,quads,rv,input_chi)
    current,candidate_chi=chi_geometry(candidate,quads,cv,input_chi)
    period=torch.as_tensor(inputs['prot_chi_period_rad']).float()
    error=((current-measured+period/2)%period-period/2).abs()
    chi_fraction=torch.where(candidate_chi,error/(period/2),torch.ones_like(error))
    chi_fraction=torch.where(cm,chi_fraction,torch.zeros_like(chi_fraction))
    chi_res=torch.as_tensor(inputs['prot_chi_res_index']).long()
    apo=torch.as_tensor(inputs['prot_atom_pos_apo']).float()
    if fit_mode!='fixed_apo_gauge':
        source=apo[core];destination=ref[core]
        rotation,_=_proper_kabsch(source,destination)
        apo=(apo-source.mean(0))@rotation.T+destination.mean(0)
    apo_error=(apo[safe]-ref[safe]).square().sum(-1).mean(-1).sqrt()
    binding=torch.as_tensor(region).bool()
    frame_context=torch.as_tensor(inputs['prot_res_frame_input_valid']).bool()
    action=torch.as_tensor(inputs['prot_res_frame_action_valid']).bool()
    summaries={}
    for name,mask in (('binding',binding),('frame_context',frame_context),
                      ('action',action),('global',torch.ones_like(binding))):
        final=_summary(bb_error,bm,mask)
        initial=_summary(apo_error,bm,mask)
        summaries[name]=dict(backbone_error_a=final,chi_error_fraction=_summary(chi_fraction,cm,mask[chi_res]),
            backbone_delta_apo_a=initial-final if final is not None and initial is not None else None,
            backbone_n=int((bm&mask).sum()),chi_n=int((cm&mask[chi_res]).sum()))
    apo_theta,apo_chi_valid=chi_geometry(apo,quads,torch.isfinite(apo).all(-1),input_chi)
    apo_chi_error=((apo_theta-measured+period/2)%period-period/2).abs()/(period/2)
    label.update(backbone_initial_apo_error_a=apo_error,
                 chi_initial_apo_error_fraction=apo_chi_error,chi_initial_apo_valid=apo_chi_valid,
                 backbone_mask=bm,backbone_error_a=bb_error,backbone_bin=bins,
                 chi_mask=cm,chi_error_fraction=chi_fraction,protein_summary=summaries)
    return label


def ranking_preferences(labels,*,ligand_tolerance_a=.25,bb_tolerance_a=.1,
                        chi_tolerance=.02,interface_tolerance=.02,protocol='legacy_v2',
                        return_parts=False):
    """Only clear within-task preferences; ambiguous trade-offs stay unlabeled.

    Cross the ligand 2A boundary only when protein/interface do not get worse;
    near-equal ligand errors can use protein improvements. This is a training
    preference contract, not a published composite accuracy metric.
    """
    if protocol not in ('legacy_v2',PREFERENCE_PROTOCOL):
        raise ValueError('UNKNOWN_COMPLEX_PREFERENCE_PROTOCOL')
    pairs=[]
    for i,a in enumerate(labels):
        for j,b in enumerate(labels):
            if i==j:continue
            aa,bb=a['protein_summary']['binding'],b['protein_summary']['binding']
            checks=[];improvement=False
            for key,tol,strong in (('backbone_error_a',bb_tolerance_a,.2),
                                   ('chi_error_fraction',chi_tolerance,.05)):
                x,y=aa[key],bb[key]
                if x is not None and y is not None:
                    checks.append(x<=y+tol);improvement|=x<y-strong
            checks.append(a['interface_quality']>=b['interface_quality']-interface_tolerance)
            improvement|=a['interface_quality']>b['interface_quality']+.05
            if not all(checks):continue
            ligand_better=(a['rmsd']<2<=b['rmsd'] or a['rmsd']<b['rmsd']-.5)
            near=abs(a['rmsd']-b['rmsd'])<=ligand_tolerance_a
            if ligand_better or (near and improvement):pairs.append((i,j))
    original=list(pairs)
    parts=dict(original_pairs=len(original),added_overlap_pairs=0,
               overlap_scope_abstained_pairs=0,overlap_conflict_pairs=0)
    if protocol==PREFERENCE_PROTOCOL:
        occupied={frozenset((i,j)) for i,j in original}
        for i,a in enumerate(labels):
            for j,b in enumerate(labels):
                if i==j or frozenset((i,j)) in occupied:
                    continue
                ag=a.get('candidate_geometry',{});bg=b.get('candidate_geometry',{})
                clean=ag.get('protein_ligand_heavy_pairs_below1a')
                collided=bg.get('protein_ligand_heavy_pairs_below1a')
                if clean!=0 or not isinstance(collided,int) or collided<1:
                    continue
                if abs(a['rmsd']-b['rmsd'])>ligand_tolerance_a:
                    continue
                aa,bb=a['protein_summary']['binding'],b['protein_summary']['binding']
                values=(aa['backbone_error_a'],bb['backbone_error_a'],
                        aa['chi_error_fraction'],bb['chi_error_fraction'])
                # New overlap labels require measured protein denominators;
                # original point/preference supervision is always retained.
                if any(value is None for value in values):
                    continue
                if (aa['backbone_error_a']>bb['backbone_error_a']+bb_tolerance_a
                    or aa['chi_error_fraction']>bb['chi_error_fraction']+chi_tolerance
                    or a['interface_quality']<b['interface_quality']-interface_tolerance):
                    continue
                if (a.get('overlap_preference_scope',{}).get('eligible') is not True
                    or b.get('overlap_preference_scope',{}).get('eligible') is not True):
                    parts['overlap_scope_abstained_pairs']+=1
                    continue
                pairs.append((i,j));occupied.add(frozenset((i,j)))
                parts['added_overlap_pairs']+=1
    return (pairs,parts) if return_parts else pairs


@torch.no_grad()
def online_complex_candidates(sample,seed):
    """Cross two ligand states with two Dynamic-decoded protein states.

    Target-derived state construction is confined to this training path. Frame
    and chi fractions are independent. Source parameters are never forwarded.
    """
    x,y=sample.inputs,sample.targets
    packed=collate_strict_pt_v2([sample]).inputs
    g=torch.Generator().manual_seed(seed)
    old=online_candidates(sample,seed)
    ligands=[old[0][0],old[1 if torch.rand((),generator=g)<.5 else 3][0]]
    # Include exact reference ligand as a positive example, not only translations
    # around it. Its identity is already validated by the source manifest.
    if torch.rand((),generator=g)<.15:
        ligands[0]=torch.as_tensor(y['target_lig_atom_pos_holo_apo']).float().clone()
    action=packed['prot_res_frame_action_valid'].bool()
    supervised=action&torch.as_tensor(y['target_res_frame_valid']).bool()
    tr=torch.where(supervised[:,None],torch.as_tensor(y['target_res_frame_delta_trans']).float(),0.)
    rot=torch.where(supervised[:,None],torch.as_tensor(y['target_res_frame_delta_rotvec']).float(),0.)
    tr,rot=_fill_unsupervised_frame_context(packed,tr,rot,supervised)
    chi_action=packed['prot_chi_action_valid'].bool()
    chi_valid=chi_action&torch.as_tensor(y['target_chi_valid']).bool()
    chi_target=torch.where(chi_valid,torch.as_tensor(y['target_chi_delta_rad']).float(),0.)
    proteins=[];diagnostics=[]
    for k in range(2):
        frame_fraction=float(torch.rand((),generator=g))
        chi_fraction=float(torch.rand((),generator=g))
        # Quotas are randomized independently; no implicit holo=good label.
        if k==0 and torch.rand((),generator=g)<.25:frame_fraction=chi_fraction=0.
        if k==1 and torch.rand((),generator=g)<.25:frame_fraction=chi_fraction=1.
        noise=torch.randn(tr.shape,generator=g)*.15
        angular=torch.randn(rot.shape,generator=g)*.06
        noise=torch.where(action[:,None],noise,0.)
        angular=torch.where(action[:,None],angular,0.)
        raw_tr=tr*frame_fraction+noise
        raw_rot=rot*frame_fraction+angular
        pt,pr=_constrain_independent_frames(packed,raw_tr,raw_rot)
        ch=chi_target*chi_fraction+torch.where(chi_action,torch.randn(chi_target.shape,generator=g)*.15,0.)
        _,protein=decode_state_coordinates(packed,
            lig_translation=torch.zeros((1,3)),lig_rotation=torch.eye(3)[None],
            lig_torsion=torch.zeros_like(packed['lig_torsion_action_valid'],dtype=torch.float32),
            prot_frame_translation=pt,prot_frame_rotation=pr,prot_chi=ch)
        kind='dynamic_constrained_frame_chi'
        if torch.rand((),generator=g)<.1:
            # Measured atoms + INPUT apo context where reference is unavailable.
            # The candidate's visibility is INPUT-defined, constant across K4.
            rv=torch.as_tensor(y['target_prot_atom_valid']).bool()
            protein=torch.where(rv[:,None],torch.as_tensor(y['target_prot_atom_pos_holo_aligned']).float(),
                                torch.as_tensor(x['prot_atom_pos_apo']).float())
            kind='measured_holo_with_unmapped_apo_context'
        if not torch.isfinite(protein).all():raise ValueError('COMPLEX_NONFINITE_DECODE')
        metrics=protein_covalent_constraint_metrics(packed,pt,pr)
        residual=metrics['absolute_error']
        diagnostics.append(dict(source=kind,frame_fraction=frame_fraction,chi_fraction=chi_fraction,
            constraint_max_a=float(residual.max()) if residual.numel() else 0.,
            constraint_metrics_apply_to='dynamic_decode_before_optional_measured_reference'))
        proteins.append(protein)
    valid=torch.isfinite(torch.as_tensor(x['prot_atom_pos_apo'])).all(-1)
    candidates=[(ligands[li].clone(),proteins[pi].clone(),valid.clone(),li+2*pi)
                for pi in range(2) for li in range(2)]
    return candidates,diagnostics
