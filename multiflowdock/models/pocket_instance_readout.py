"""Opt-in frozen readout: strict input C2 check, single instance, apo P mean.

No model calls, TARGET, ligand pose relative to protein, or parameter changes.
This is a geometric/chemical INPUT equivalence check, not certification that
the physical sites have identical affinity. Unsupported symmetries are reported.
"""
from dataclasses import dataclass, field
from typing import Mapping

import torch

PROTOCOL = 'pocket-instance-c2-readout-v2'


@dataclass(frozen=True)
class InstanceReadoutConfig:
    geometry_tolerance_A: float = .001
    component_link_A: float = 8.
    core_probability: float = .9
    min_core_residues: int = 3
    min_component_mass_fraction: float = .3
    max_unassigned_mass_fraction: float = .15
    min_counterpart_jaccard: float = .95
    min_separation_A: float = 12.
    max_core_residues: int = 2048
    min_axis_eigenvalue_ratio: float = 1.5
    boundary_plane_margin_A: float = 1.

    def __post_init__(self):
        import math
        if any(not math.isfinite(float(v)) for v in self.__dict__.values()):
            raise ValueError('INSTANCE_NONFINITE_CONFIG')
        if min(self.geometry_tolerance_A, self.component_link_A, self.min_separation_A) <= 0:
            raise ValueError('INSTANCE_INVALID_LENGTH_CONFIG')
        if not .5 < self.core_probability <= 1 or self.min_core_residues < 1 or self.max_core_residues < 1:
            raise ValueError('INSTANCE_INVALID_CORE_CONFIG')
        if self.min_axis_eigenvalue_ratio<=1 or self.boundary_plane_margin_A<0:
            raise ValueError('INSTANCE_INVALID_AXIS_CONFIG')
        for v in (self.min_component_mass_fraction, self.max_unassigned_mass_fraction,
                  self.min_counterpart_jaccard):
            if not 0 <= v <= 1: raise ValueError('INSTANCE_INVALID_FRACTION_CONFIG')


@dataclass
class SymmetryCheck:
    status: str
    permutation: torch.Tensor | None = None
    diagnostics: dict = field(default_factory=dict)


@dataclass
class PocketInstanceReadout:
    status: str
    raw_mask: torch.Tensor
    pocket_res_mask: torch.Tensor
    center: torch.Tensor | None
    alternatives: tuple[torch.Tensor, ...] = ()
    selected_alternative: int | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def valid(self):
        return self.center is not None

    def dynamic_inputs(self, *, allow_experimental=False):
        if not allow_experimental:
            raise ValueError('INSTANCE_READOUT_NOT_PROMOTED_EXPERIMENTAL_OPT_IN_REQUIRED')
        if not self.valid: raise ValueError('INSTANCE_READOUT_ABSTAIN:' + self.status)
        return dict(pocket_res_mask=self.pocket_res_mask, initial_center=self.center[None])


def _edge_set(edges, labels=None):
    return {(int(a), int(b), *(labels[i] if labels is not None else ()))
            for i, (a, b) in enumerate(edges.T.tolist())}


@torch.no_grad()
def detect_strict_c2(inputs: Mapping, config=InstanceReadoutConfig()):
    """Two retained chains, same residue numbering, no alignment/search fallback.

    INPUT residue/atom identifiers, chemistry, masks and topology are checked.
    No TARGET-derived correspondences are accepted. More general homomers or
    numbering mismatches need separate support; not classified as clean.
    """
    if 'prot_res_chain' not in inputs:
        return SymmetryCheck('UNVERIFIED_MISSING_CHAIN_IDENTITY')
    chain = list(inputs['prot_res_chain'])
    names = list(dict.fromkeys(map(str, chain)))
    if len(names) == 1: return SymmetryCheck('SINGLE_CHAIN_NOT_CHECKED_FOR_INTERNAL_REPEATS')
    if len(names) != 2: return SymmetryCheck('UNSUPPORTED_CHAIN_COUNT')
    required = ('prot_res_pos', 'prot_res_resseq', 'prot_res_icode', 'prot_res_resname',
        'prot_res_feat', 'esm_res_emb', 'prot_res_is_modified', 'prot_res_has_ca',
        'prot_res_bb_complete', 'prot_res_frame_input_valid', 'prot_res_frame_action_valid',
        'prot_atom_res_index', 'prot_atom_name', 'prot_atom_element', 'prot_atom_feat',
        'prot_atom_pos_apo', 'prot_atom_bond_index', 'prot_atom_bond_order',
        'prot_atom_bond_is_aromatic', 'prot_peptide_res_pair_index')
    missing = [k for k in required if k not in inputs]
    if missing: return SymmetryCheck('UNVERIFIED_MISSING_INPUT_FIELDS', diagnostics=dict(missing=missing))
    pos = inputs['prot_res_pos'].detach().cpu().double()
    if pos.shape != (len(chain), 3) or not torch.isfinite(pos).all():
        raise ValueError('INSTANCE_INVALID_RECEPTOR_COORDINATES')
    numbering = inputs['prot_res_resseq'].tolist()
    insertion = inputs['prot_res_icode']
    maps = []
    for name in names:
        pairs = [((int(numbering[i]), str(insertion[i])), i) for i,c in enumerate(chain) if str(c)==name]
        mapping = dict(pairs)
        if len(mapping) != len(pairs): return SymmetryCheck('UNVERIFIED_DUPLICATE_RESIDUE_IDENTITY')
        maps.append(mapping)
    if set(maps[0]) != set(maps[1]) or len(maps[0]) < 3:
        return SymmetryCheck('UNSUPPORTED_RESIDUE_CORRESPONDENCE')
    permutation = torch.arange(len(pos))
    for key, i in maps[0].items():
        j = maps[1][key]; permutation[i]=j; permutation[j]=i
    for i, j in enumerate(permutation.tolist()):
        if inputs['prot_res_resname'][i] != inputs['prot_res_resname'][j]:
            return SymmetryCheck('NOT_IDENTICAL_RESIDUE_CHEMISTRY')
    for key in required:
        if key in ('prot_res_feat','esm_res_emb','prot_res_is_modified','prot_res_has_ca',
                   'prot_res_bb_complete','prot_res_frame_input_valid','prot_res_frame_action_valid'):
            value=inputs[key].detach().cpu()
            if not torch.equal(value,value[permutation]):
                return SymmetryCheck('NOT_IDENTICAL_INPUT_FEATURES', diagnostics=dict(field=key))
    p=pos-pos.mean(0); q=pos[permutation]-pos.mean(0)
    u,s,vh=torch.linalg.svd(p.T@q)
    if s[1] <= 1e-10: return SymmetryCheck('UNVERIFIED_DEGENERATE_GEOMETRY')
    fix=torch.eye(3,dtype=torch.float64);fix[-1,-1]=torch.det(u@vh)
    rotation=u@fix@vh; translation=pos.mean(0)-pos.mean(0)@rotation
    residual=(pos@rotation+translation-pos[permutation]).norm(dim=-1)
    diag=dict(residue_rmsd_A=float(residual.square().mean().sqrt()),residue_max_A=float(residual.max()))
    if residual.max() > config.geometry_tolerance_A:
        return SymmetryCheck('NOT_STRICT_GEOMETRIC_SYMMETRY',diagnostics=diag)
    ri=inputs['prot_atom_res_index'].detach().cpu().long()
    atom_names=list(map(str,inputs['prot_atom_name']))
    lookup={(int(r),name):i for i,(r,name) in enumerate(zip(ri.tolist(),atom_names))}
    if len(lookup)!=len(ri):return SymmetryCheck('UNVERIFIED_DUPLICATE_ATOM_IDENTITY')
    try:
        atom_perm=torch.tensor([lookup[(int(permutation[r]),name)] for r,name in zip(ri.tolist(),atom_names)])
    except KeyError:return SymmetryCheck('NOT_IDENTICAL_ATOM_INVENTORY')
    elements=inputs['prot_atom_element']
    if any(elements[i]!=elements[j] for i,j in enumerate(atom_perm.tolist())):
        return SymmetryCheck('NOT_IDENTICAL_ATOM_CHEMISTRY')
    feat=inputs['prot_atom_feat'].detach().cpu()
    if not torch.equal(feat,feat[atom_perm]):return SymmetryCheck('NOT_IDENTICAL_ATOM_FEATURES')
    atoms=inputs['prot_atom_pos_apo'].detach().cpu().double()
    error=(atoms@rotation+translation-atoms[atom_perm]).norm(dim=-1)
    diag.update(atom_rmsd_A=float(error.square().mean().sqrt()),atom_max_A=float(error.max()))
    if not torch.isfinite(error).all() or error.max()>config.geometry_tolerance_A:
        return SymmetryCheck('NOT_STRICT_ATOMIC_SYMMETRY',diagnostics=diag)
    edges=inputs['prot_atom_bond_index'].detach().cpu().long()
    order=inputs['prot_atom_bond_order'].detach().cpu().tolist()
    aromatic=inputs['prot_atom_bond_is_aromatic'].detach().cpu().tolist()
    labels=[(float(a),bool(b)) for a,b in zip(order,aromatic)]
    if _edge_set(edges,labels)!=_edge_set(atom_perm[edges],labels):
        return SymmetryCheck('NOT_IDENTICAL_COVALENT_TOPOLOGY')
    peptide=inputs['prot_peptide_res_pair_index'].detach().cpu().long()
    if _edge_set(peptide)!=_edge_set(permutation[peptide]):
        return SymmetryCheck('NOT_IDENTICAL_PEPTIDE_TOPOLOGY')
    diag.update(chain_residues=len(maps[0]),atom_count=len(atoms),
                scope='Retained task INPUT only; not biological equivalence certification')
    return SymmetryCheck('STRICT_INPUT_C2',permutation,diag)


@torch.no_grad()
def resolve_pocket_instance(inputs, probabilities, *, generator, config=InstanceReadoutConfig()):
    """No reference data, model callbacks, or implicit repeated forward calls.

    Exact ties choose uniformly between geometric alternatives. In exact
    symmetry, candidate SET and distribution are equivariant; same scalar RNG
    seed cannot guarantee the same physical branch after arbitrary reindexing.
    """
    device=probabilities.device
    if generator.device.type != 'cpu': raise ValueError('INSTANCE_READOUT_REQUIRES_CPU_GENERATOR')
    prob=probabilities.detach().cpu().double()
    pos=inputs['prot_res_pos'].detach().cpu().double()
    if prob.shape!=(len(pos),) or not torch.isfinite(prob).all() or ((prob<0)|(prob>1)).any():
        raise ValueError('INSTANCE_INVALID_PROBABILITIES')
    if not torch.isfinite(pos).all():raise ValueError('INSTANCE_NONFINITE_POSITIONS')
    raw=prob>=.5
    check=detect_strict_c2(inputs,config)
    diag=dict(protocol=PROTOCOL,symmetry_status=check.status,symmetry=check.diagnostics,
              config=config.__dict__,raw_residues=int(raw.sum()),model_calls=0)
    def result(status,mask,alternatives=(),chosen=None,abstain=False):
        # Geometry checks use float64, but q0 center follows the existing
        # FP32 INPUT mean reduction, not a subtly different float64 reduction.
        center=(None if abstain or not mask.any() else
                inputs['prot_res_pos'].detach().to(device=device,dtype=torch.float32)[mask.to(device)].mean(0))
        return PocketInstanceReadout(status,raw.to(device),mask.to(device),center,
            tuple(m.to(device) for m in alternatives),chosen,dict(diag))
    if not raw.any():return result('EMPTY_POCKET',raw)
    if check.status!='STRICT_INPUT_C2':
        return result('UNCHANGED_P_MEAN',raw)
    swap=check.permutation
    core=raw & (prob>=config.core_probability)
    if int(core.sum())>config.max_core_residues:
        return result('ABSTAIN_CORE_RESOURCE_LIMIT',raw,abstain=True)
    mass=float(prob[raw].sum())
    overlap=int((raw & raw[swap]).sum())/max(1,int(raw.sum()))
    if overlap<.25:return result('UNCHANGED_SINGLE_MODE',raw)
    if int(core.sum())<2*config.min_core_residues:
        return result('ABSTAIN_UNRESOLVED_C2_COMPONENTS',raw,abstain=True)
    # Odd displacement under the VERIFIED input involution. Its principal
    # axis is an unoriented, geometry-equivariant partition, not a chain split
    # or a connected-component assumption. A spectral gap rejects unstable axes.
    odd=(pos-pos[swap])/2
    weighted=odd[core]*prob[core,None]
    covariance=odd[core].T@weighted/prob[core].sum()
    values,vectors=torch.linalg.eigh(covariance)
    ratio=float(values[-1]/values[-2].clamp_min(1e-12))
    diag.update(core_residues=int(core.sum()),axis_eigenvalues=values.tolist(),axis_ratio=ratio)
    if ratio<config.min_axis_eigenvalue_ratio or values[-1]<=1e-10:
        return result('ABSTAIN_NO_STABLE_C2_PARTITION',raw,abstain=True)
    projection=odd@vectors[:,-1]
    if (projection[core].abs()<=1e-6).any():
        return result('ABSTAIN_CONFIDENT_AXIS_BRIDGE',raw,abstain=True)
    dominant=[torch.nonzero(core & (projection>0)).flatten(),
              torch.nonzero(core & (projection<0)).flatten()]
    if any(len(c)<config.min_core_residues or float(prob[c].sum())<config.min_component_mass_fraction*mass
           for c in dominant):
        return result('ABSTAIN_UNBALANCED_C2_PARTITION',raw,abstain=True)
    masks=[]
    for c in dominant:
        mask=torch.zeros_like(raw);mask[c]=True;masks.append(mask)
    def jaccard(a,b):return float((a&b).sum())/max(1,int((a|b).sum()))
    if jaccard(masks[0][swap],masks[1])<config.min_counterpart_jaccard:
        return result('ABSTAIN_COMPONENTS_NOT_COUNTERPARTS',raw,abstain=True)
    centers=[pos[c].mean(0) for c in dominant]
    seed=inputs['lig_atom_pos_seed'].detach().cpu().double()
    rmax=float((seed-seed.mean(0)).norm(dim=-1).max())
    separation=float((centers[0]-centers[1]).norm())
    spread=max(float((pos[c]-center).square().sum(-1).mean().sqrt()) for c,center in zip(dominant,centers))
    diag.update(separation_A=separation,ligand_seed_internal_radius_A=rmax,core_RMS_radius_A=spread)
    if separation<max(config.min_separation_A,2*rmax+16.,2*spread):
        return result('ABSTAIN_SEPARATION_OR_EXTENDED_LIGAND',raw,abstain=True)
    # Boundaries must lie on a definite symmetry-domain side and near its core.
    # Weak on-axis predictions are counted as unassigned, not arbitrarily split.
    indices=torch.nonzero(raw).flatten()
    distances=torch.stack([torch.cdist(pos[indices],pos[c]).amin(-1) for c in dominant],-1)
    signed=torch.stack((projection[indices]>config.boundary_plane_margin_A,
                        projection[indices]<-config.boundary_plane_margin_A),-1)
    near=(distances<=config.component_link_A)&signed
    for i,c in enumerate(dominant):
        near[:,i] |= torch.isin(indices,c)
    assigned=near.any(-1)
    unassigned=float(prob[indices[~assigned]].sum())/mass
    diag.update(unassigned_probability_fraction=unassigned,
                unassigned_residues=int((~assigned).sum()))
    if unassigned>config.max_unassigned_mass_fraction:
        return result('ABSTAIN_EXCESS_UNASSIGNED_MASS',raw,abstain=True)
    alternatives=[]
    for i in range(2):
        mask=torch.zeros_like(raw);mask[indices[near[:,i]]]=True;alternatives.append(mask)
    if jaccard(alternatives[0][swap],alternatives[1])<config.min_counterpart_jaccard:
        return result('ABSTAIN_BOUNDARIES_NOT_COUNTERPARTS',raw,abstain=True)
    chosen=int(torch.randint(2,(),generator=generator))
    diag.update(choice='uniform_over_strict_counterparts',
                alternative_sizes=[int(m.sum()) for m in alternatives],
                discarded_raw_residues=int(raw.sum()-alternatives[chosen].sum()))
    return result('CANDIDATE_STRICT_C2_INSTANCE',alternatives[chosen],alternatives,chosen)


@torch.no_grad()
def predict_pocket_for_denoiser(model, forward_kwargs, inputs, *, seed_generator,
                               instance_generator, config=InstanceReadoutConfig()):
    """Explicit inference adapter: one Trunk call, no Dynamic calls.

    Does not replace the historical weighted-center API or alter model weights.
    Candidate use requires dynamic_inputs(allow_experimental=True), not the raw
    model output. This adapter has not been promoted to production inference.
    """
    if model.training or getattr(model,'dp53_sampling_training',False):
        raise ValueError('INSTANCE_ADAPTER_REQUIRES_FROZEN_EVAL_MODE')
    output=model(**forward_kwargs,seed_generator=seed_generator)
    return output.instance_readout(inputs,generator=instance_generator,config=config)
