"""Version-bound, explicit reference policy. This is not a symmetry classifier.

Strict INPUT maps must pass existing geometry/chemistry/topology checks.
Near maps require separately reviewed source evidence; no risk-screen result
is automatically accepted as a label. Validation uses INPUT only.
"""
from collections import Counter
import math

import torch

from .static_instance_references import permutation_tensor

PROTOCOL = 'coflowdock-complete-instance-references-v2'
ORIGINAL_ONLY = ('original_only', 'unresolved', 'not_equivalent')


def original_entry(n):
    return dict(id='original', source_to_instance=list(range(n)))


@torch.no_grad()
def validate_input_policy(policy, inputs, row):
    n = len(inputs['prot_res_pos'])
    if policy['sample_uid'] != row['UID'] or policy['build_uid'] != row['build_uid']:
        raise ValueError('INSTANCE_POLICY_UID_OR_BUILD_CHANGED')
    if policy.get('protocol') != PROTOCOL: raise ValueError('INSTANCE_POLICY_PROTOCOL')
    status = policy.get('status')
    if status in ORIGINAL_ONLY:
        if not policy.get('reason') or policy.get('references'):
            raise ValueError('INSTANCE_POLICY_ORIGINAL_ONLY_REQUIRES_REASON_NO_MAPS')
        return dict(entries=[original_entry(n)], status=status, diagnostics=[])
    if status not in ('strict_input', 'source_supported'):
        raise ValueError('INSTANCE_POLICY_NOT_REVIEWED')
    if not isinstance(policy.get('evidence'),list) or not policy['evidence'] or not all(isinstance(s, str) and s.strip() for s in policy['evidence']):
        raise ValueError('INSTANCE_POLICY_REQUIRES_EVIDENCE')
    bounds = policy.get('geometry_limits_A', {})
    if status == 'strict_input':
        res_limit = atom_limit = .001
        if bounds: raise ValueError('STRICT_INPUT_LIMITS_NOT_OVERRIDABLE')
    else:
        if (not isinstance(policy.get('reviewed_by'),str) or not policy['reviewed_by'].strip()
            or not isinstance(policy.get('source_instance_evidence'),list) or not policy['source_instance_evidence']
            or not all(isinstance(s,str) and s.strip() for s in policy['source_instance_evidence'])):
            raise ValueError('NEAR_INSTANCE_REQUIRES_REVIEWED_SOURCE_EVIDENCE')
        res_limit, atom_limit = bounds.get('residue_max'), bounds.get('atom_max')
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
               for v in (res_limit, atom_limit)):
            raise ValueError('NEAR_INSTANCE_REQUIRES_EXPLICIT_GEOMETRY_LIMITS')
    entries = policy.get('references')
    if not isinstance(entries, list) or not entries or entries[0]['id'] != 'original':
        raise ValueError('INSTANCE_POLICY_ORIGINAL_FIRST')
    pos = inputs['prot_res_pos'].detach().cpu().double()
    ri = inputs['prot_atom_res_index'].detach().cpu().long()
    names = list(map(str, inputs['prot_atom_name']))
    lookup = {(int(r), name): i for i, (r, name) in enumerate(zip(ri.tolist(), names))}
    if len(lookup) != len(ri): raise ValueError('INSTANCE_POLICY_DUPLICATE_ATOM_IDENTITY')
    diagnostics, seen_ids, seen_maps = [], set(), set()
    for i, entry in enumerate(entries):
        if len(entries)>1 and (not isinstance(entry.get('site_id'),str) or not entry['site_id'].strip()):
            raise ValueError('REVIEWED_SITE_IDS_REQUIRED')
        if not isinstance(entry.get('id'), str) or not entry['id'] or entry['id'] in seen_ids:
            raise ValueError('INSTANCE_POLICY_DUPLICATE_ID')
        seen_ids.add(entry['id'])
        if status=='source_supported':
            # Explicit reviewed identities within ONE measured assembly. These
            # fields bind the review; they do not independently verify a PDB.
            record=entry.get('measured_source',{})
            keys=('assembly_id','ligand_identity','ligand_instance','site_id')
            if any(not isinstance(record.get(k),str) or not record[k].strip() for k in keys):
                raise ValueError('SOURCE_INSTANCE_RECORD_REQUIRED_PER_MAP')
            first=entries[0]['measured_source']
            if any(record[k]!=first[k] for k in ('assembly_id','ligand_identity')) or record['site_id']!=entry.get('site_id'):
                raise ValueError('SOURCE_INSTANCE_RECORD_MISMATCH')
            for prior in entries[:i]:
                same=record['ligand_instance']==prior['measured_source']['ligand_instance']
                if same!=(entry['site_id']==prior['site_id']): raise ValueError('SOURCE_INSTANCE_SITE_CONFLICT')
        p = permutation_tensor(entry['source_to_instance'], n, torch.device('cpu'))
        key = tuple(p.tolist())
        if key in seen_maps: raise ValueError('INSTANCE_POLICY_DUPLICATE_MAP')
        seen_maps.add(key)
        if i == 0 and not torch.equal(p, torch.arange(n)):
            raise ValueError('INSTANCE_POLICY_ORIGINAL_NOT_IDENTITY')
        for field in ('prot_res_feat', 'esm_res_emb', 'prot_res_is_modified', 'prot_res_has_ca',
                      'prot_res_bb_complete', 'prot_res_frame_input_valid', 'prot_res_frame_action_valid'):
            value = inputs[field].detach().cpu()
            if not torch.equal(value, value[p]): raise ValueError('INSTANCE_POLICY_INPUT_FEATURE_MISMATCH:'+field)
        if any(inputs['prot_res_resname'][j] != inputs['prot_res_resname'][k] for j,k in enumerate(p.tolist())):
            raise ValueError('INSTANCE_POLICY_RESIDUE_CHEMISTRY_MISMATCH')
        try: ap = torch.tensor([lookup[(int(p[r]), name)] for r,name in zip(ri.tolist(), names)])
        except KeyError as exc: raise ValueError('INSTANCE_POLICY_ATOM_INVENTORY_MISMATCH') from exc
        if not torch.equal(inputs['prot_atom_feat'].cpu(), inputs['prot_atom_feat'].cpu()[ap]):
            raise ValueError('INSTANCE_POLICY_ATOM_CHEMISTRY_MISMATCH')
        if any(inputs['prot_atom_element'][j] != inputs['prot_atom_element'][k] for j,k in enumerate(ap.tolist())):
            raise ValueError('INSTANCE_POLICY_ATOM_ELEMENT_MISMATCH')
        edge=inputs['prot_res_edge_index'].detach().cpu().long()
        keys=edge[0]*n+edge[1];mapped=p[edge[0]]*n+p[edge[1]]
        graph_exact=torch.equal(keys.sort().values,mapped.sort().values)
        if status=='strict_input' and not graph_exact:
            raise ValueError('INSTANCE_POLICY_RESIDUE_GRAPH_MISMATCH')
        for field, perm in (('prot_peptide_res_pair_index', p), ('prot_atom_bond_index', ap)):
            edge = inputs[field].detach().cpu().long()
            if field == 'prot_atom_bond_index':
                labels = list(zip(inputs['prot_atom_bond_order'].tolist(),inputs['prot_atom_bond_is_aromatic'].tolist()))
            else: labels = [()] * edge.shape[1]
            before = Counter((int(a),int(b),str(label)) for (a,b),label in zip(edge.T.tolist(),labels))
            after = Counter((int(a),int(b),str(label)) for (a,b),label in zip(perm[edge].T.tolist(),labels))
            if before != after: raise ValueError('INSTANCE_POLICY_TOPOLOGY_MISMATCH:'+field)
        a, b = pos-pos.mean(0), pos[p]-pos.mean(0)
        u, singular, vh = torch.linalg.svd(a.T@b)
        if i and singular[1] <= 1e-10: raise ValueError('INSTANCE_POLICY_DEGENERATE_GEOMETRY')
        fix=torch.eye(3,dtype=torch.double);fix[-1,-1]=torch.det(u@vh)
        rot=u@fix@vh if i else torch.eye(3,dtype=torch.double)
        tr=pos.mean(0)-pos.mean(0)@rot
        er=(pos@rot+tr-pos[p]).norm(dim=-1)
        atoms=inputs['prot_atom_pos_apo'].detach().cpu().double()
        ea=(atoms@rot+tr-atoms[ap]).norm(dim=-1)
        if not torch.isfinite(er).all() or not torch.isfinite(ea).all() or er.max()>res_limit or ea.max()>atom_limit:
            raise ValueError('INSTANCE_POLICY_GEOMETRY_NOT_WITHIN_REVIEWED_LIMITS')
        diagnostics.append(dict(id=entry['id'],residue_max_A=float(er.max()),atom_max_A=float(ea.max()),
                                residue_graph_exact=graph_exact))
    return dict(entries=entries,status=status,diagnostics=diagnostics)
