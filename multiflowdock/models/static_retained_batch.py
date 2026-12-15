"""Opt-in packed true batches, with the existing per-UID loss contract.

The graph encoders process the disconnected packed batch in one invocation.
Dense Global/PF blocks remain per-complex, as in the original Static trunk.
All outputs/graphs live until the caller's one mean-loss backward; this is
not gradient accumulation or a loop over complete model forwards.
"""
import torch
from .static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk

ATOM_FIELDS = ('lig_atom_feat','lig_atom_pos_seed','sidecar_lig_partial_charge',
    'sidecar_lig_is_hbond_donor','sidecar_lig_is_hbond_acceptor',
    'sidecar_lig_is_aromatic','sidecar_lig_is_hydrophobe')
RES_FIELDS = ('prot_res_feat','prot_res_pos','sidecar_esm_res_emb')
FLAGS = ('workspace8_stage','workspace8_threshold_logit','workspace8_selector_protocol',
         'workspace8_tau_low_logit')


def pack_inputs(samples):
    if not samples:
        raise ValueError('EMPTY_RETAINED_BATCH')
    allowed=set(ATOM_FIELDS+RES_FIELDS+FLAGS+('n_atom','atom_batch','res_batch',
        'lig_bond_edge_index','lig_bond_edge_attr','prot_res_edge_index',
        'rotatable_bonds','torsion_group_tid','torsion_group_index'))
    atom_offsets=[0];res_offsets=[0]
    for sample in samples:
        if set(sample)-allowed:
            raise ValueError('UNRECOGNIZED_OR_REFERENCE_BATCH_INPUT:'+str(set(sample)-allowed))
        if sample['n_atom'].numel()!=1 or bool(sample['atom_batch'].any()) or bool(sample['res_batch'].any()):
            raise ValueError('PACK_REQUIRES_LOCAL_ONE_UID_INPUTS')
        if any(sample.get(k) is not None and sample[k].numel() for k in ('torsion_group_tid','torsion_group_index')):
            raise ValueError('NONEMPTY_RETIRED_TORSION_GROUP_BATCH_NOT_IMPLEMENTED')
        atom_offsets.append(atom_offsets[-1]+len(sample['atom_batch']))
        res_offsets.append(res_offsets[-1]+len(sample['res_batch']))
    result={}
    for key in ATOM_FIELDS+RES_FIELDS+('lig_bond_edge_attr',):
        values=[s.get(key) for s in samples]
        if all(v is None for v in values):
            result[key]=None
        elif any(v is None for v in values):
            raise ValueError('INCONSISTENT_OPTIONAL_BATCH_FIELD:'+key)
        else:
            result[key]=torch.cat(values,0)
    for key,offsets in (('lig_bond_edge_index',atom_offsets),('prot_res_edge_index',res_offsets)):
        values=[s.get(key) for s in samples]
        if all(v is None for v in values):result[key]=None
        elif any(v is None for v in values):raise ValueError('INCONSISTENT_BATCH_EDGES:'+key)
        else:result[key]=torch.cat([v+offsets[i] for i,v in enumerate(values)],1)
    values=[s.get('rotatable_bonds') for s in samples]
    if all(v is None for v in values):result['rotatable_bonds']=None
    elif any(v is None for v in values):raise ValueError('INCONSISTENT_ROTATABLE_BONDS')
    else:result['rotatable_bonds']=torch.cat([v+atom_offsets[i] for i,v in enumerate(values)],0)
    result['n_atom']=torch.cat([s['n_atom'] for s in samples])
    for key in ('atom_batch','res_batch'):
        result[key]=torch.cat([torch.full_like(s[key],i) for i,s in enumerate(samples)])
    for key in FLAGS:
        values=[s.get(key) for s in samples]
        if any(v!=values[0] for v in values):raise ValueError('INCONSISTENT_BATCH_OPTION:'+key)
        if key in samples[0]:result[key]=values[0]
    return result,atom_offsets,res_offsets


def local_cache(cache,bid,alo,ahi,rlo,rhi):
    encoded=cache['encoded'];local={}
    atom_fields=('ligand_global','ligand_base','lig_chem','global_lig_context')
    res_fields=('protein_global','res_chem','global_res_context')
    for k in atom_fields:local[k]=encoded[k][alo:ahi]
    for k in res_fields:local[k]=encoded[k][rlo:rhi]
    for edge,pair,lo,hi in (('lig_edge','lig_pair_base',alo,ahi),('res_edge','res_pair_base',rlo,rhi)):
        e=encoded[edge];mask=(e[0]>=lo)&(e[0]<hi)
        if bool(((e[1,mask]<lo)|(e[1,mask]>=hi)).any()):raise ValueError('CROSS_UID_GRAPH_EDGE')
        local[edge]=e[:,mask]-lo;local[pair]=encoded[pair][mask]
    # This is a diagnostic of the shared packed encoder, not per-UID motion.
    local['global_recycle_delta']=encoded['global_recycle_delta']
    public=cache['public'];mask=public['global_batch']==bid
    lp={k:v[mask] for k,v in public.items()}
    lp['global_lig']=lp['global_lig']-alo;lp['global_res']=lp['global_res']-rlo
    lp['global_batch']=torch.zeros_like(lp['global_batch'])
    diagnostics={}
    n=len(cache['blocks'])
    for k,values in cache['diagnostics'].items():
        if k=='debug_logits_by_pass':diagnostics[k]=[[v[bid]] if v else [] for v in values]
        elif k=='debug_route_res_by_pass':diagnostics[k]=[v[rlo:rhi] for v in values]
        elif values:
            if len(values)%n:raise ValueError('UNEXPECTED_GLOBAL_DIAGNOSTIC_LAYOUT:'+k)
            count=len(values)//n;diagnostics[k]=values[bid*count:(bid+1)*count]
        else:diagnostics[k]=[]
    return {'encoded':local,'blocks':{0:cache['blocks'][bid]},'public':lp,'diagnostics':diagnostics}


def forward_batch(model,samples,*,seed_indices=None,seed_generators=None):
    """Return independent per-UID results; caller averages per-UID losses."""
    n=len(samples)
    seed_indices=[None]*n if seed_indices is None else seed_indices
    seed_generators=[None]*n if seed_generators is None else seed_generators
    if len(seed_indices)!=n or len(seed_generators)!=n:raise ValueError('BATCH_SEED_COUNT')
    packed,ao,ro=pack_inputs(samples)
    # The legacy hydrophobe fallback tests "all flags zero". Resolve it per
    # ligand before packing, otherwise a second ligand could suppress it.
    packed['sidecar_lig_is_hydrophobe']=torch.cat([
        model._ligand_chem(s['lig_atom_feat'],donor=s.get('sidecar_lig_is_hbond_donor'),
            acceptor=s.get('sidecar_lig_is_hbond_acceptor'),aromatic=s.get('sidecar_lig_is_aromatic'),
            hydrophobe=s.get('sidecar_lig_is_hydrophobe'),charge=s.get('sidecar_lig_partial_charge'))[:,3]
        for s in samples])
    cache={}
    StaticApoLigandPriorTrunk.forward(model,**packed,_sc53_cache=cache,_sc53_cache_only=True)
    results=[]
    for i,sample in enumerate(samples):
        view=local_cache(cache,i,ao[i],ao[i+1],ro[i],ro[i+1])
        out=model._from_global_cache(view,sample,seed_generator=seed_generators[i],instance_seed_index=seed_indices[i])
        out.packed_batch_size=n
        if not out.global_only:
            out.static.recycle_stats=dict(out.static.recycle_stats,
                global_single_delta_scope='packed_batch_shared_encoder')
        results.append(out)
    return results
