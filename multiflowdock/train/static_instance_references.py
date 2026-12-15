"""Loss-only complete-instance references; no target-driven forward routing.

Permutation convention: p[source residue] = instance residue. Distances are
scored by mapping predicted instance indices back through inverse(p); dense
residue outputs use p. This distinction matters for non-involutions (e.g. C3).
"""
import copy
from dataclasses import dataclass

import torch

from .static_dp53 import PocketTargets


@dataclass
class InstanceReference:
    id: str
    target: PocketTargets
    source_to_instance: torch.Tensor
    site_id: str


def permutation_tensor(value, n, device):
    raw = torch.as_tensor(value, device=device)
    if raw.dtype not in (torch.int32, torch.int64) or raw.shape != (n,):
        raise ValueError('INSTANCE_REFERENCE_INVALID_PERMUTATION')
    p = raw.long()
    if not torch.equal(p.sort().values, torch.arange(n, device=device)):
        raise ValueError('INSTANCE_REFERENCE_NOT_BIJECTIVE')
    return p


@torch.no_grad()
def build_references(original, positions, entries):
    n = len(positions)
    if not entries or entries[0]['id'] != 'original':
        raise ValueError('INSTANCE_REFERENCE_ORIGINAL_FIRST_REQUIRED')
    references, ids, permutations = [], set(), set()
    for index, entry in enumerate(entries):
        name = entry['id']
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError('INSTANCE_REFERENCE_DUPLICATE_OR_EMPTY_ID')
        ids.add(name)
        p = permutation_tensor(entry['source_to_instance'], n, positions.device)
        if index == 0 and not torch.equal(p, torch.arange(n, device=p.device)):
            raise ValueError('INSTANCE_REFERENCE_ORIGINAL_NOT_IDENTITY')
        key = tuple(p.tolist())
        if key in permutations: raise ValueError('INSTANCE_REFERENCE_DUPLICATE_PERMUTATION')
        permutations.add(key)
        inverse = p.argsort()
        pocket, known = original.pocket[inverse], original.known[inverse]
        if not bool(pocket.any()): raise ValueError('INSTANCE_REFERENCE_EMPTY_POCKET')
        # A symmetry stabilizing one complete pocket is NOT a new instance.
        # Keep the original observed mask; never turn missing reference into
        # new negatives or split an invariant cross-chain pocket artificially.
        target = original if index == 0 else PocketTargets(pocket, known, positions[pocket].float().mean(0))
        references.append(InstanceReference(name, target, p, entry.get('site_id',name)))
    return references


@torch.no_grad()
def select_reference(references, positions, seed, tie_tolerance_A=1e-4):
    if not 0 <= seed < len(positions): raise ValueError('INSTANCE_REFERENCE_INVALID_SEED')
    if len(references) == 1: return 0
    members = [i for i, r in enumerate(references) if bool(r.target.pocket[seed])]
    candidates = members if members else list(range(len(references)))
    if len(candidates) == 1: return candidates[0]
    distances = torch.stack([(positions[seed].float()-references[i].target.center.float()).norm()
                             for i in candidates])
    order = distances.argsort(stable=True)
    if float(distances[order[1]]-distances[order[0]]) <= tie_tolerance_A: return None
    return candidates[int(order[0])]


def output_for_reference(output, reference):
    p = reference.source_to_instance
    if torch.equal(p, torch.arange(len(p), device=p.device)): return output
    inverse = p.argsort()
    view = copy.copy(output)
    for name in ('global_edge_res_index', 'pairformer_edge_res_index', 'edge_res_index',
                 'final_broad_edge_res_index'):
        value = getattr(output, name, None)
        if value is not None: setattr(view, name, inverse[value])
    for name in ('s_res', 'route_logits_res', 'global_route_logits_res', 'local_pocket_logits_res',
                 'final_pocket_logits_res', 'pocket_logits_res', 'broad_res_mask',
                 'workspace8_residue_logits', 'workspace8_residue_shadow_keep',
                 'center_features_res', 'center_logits_res', 'global_summary_res'):
        value = getattr(output, name, None)
        if value is not None: setattr(view, name, value[p])
    return view


def reference_plan(original, positions, seed, output, entries):
    refs = build_references(original, positions, entries)
    sites={}
    for i,r in enumerate(refs): sites.setdefault(r.site_id,[]).append(i)
    # Assign the seed to a reviewed site, not to an arbitrary equivalent map.
    # Minimum distance among eligible maps of each site; ties BETWEEN sites abstain.
    groups=list(sites.values())
    candidates=[[i for i in g if bool(refs[i].target.pocket[seed])] for g in groups]
    if not any(candidates): candidates=groups
    ranked=sorted((min(float((positions[seed]-refs[i].target.center).norm()) for i in g),k)
                  for k,g in enumerate(candidates) if g)
    chosen=None if len(ranked)>1 and ranked[1][0]-ranked[0][0]<=1e-4 else groups[ranked[0][1]][0]
    return refs, [output_for_reference(output, r) for r in refs], chosen
