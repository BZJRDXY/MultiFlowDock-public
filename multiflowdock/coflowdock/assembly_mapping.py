"""Assembly-aware correction of sequence-compatible chain correspondences.

TARGET construction only. One proper rigid transform and fixed point support.
This module never moves each chain independently or uses ligand/pocket labels.
Ambiguous/insufficient searches are explicit; their suggestions are NOT applied.
"""
from __future__ import annotations
from itertools import permutations, product
import math
import numpy as np

PROTOCOL = "coflowdock-direct-sequence-assembly-mapping-v2"
ACCEPTED_REPAIR_STATES = frozenset(("UNIQUE_SEQUENCE_GATED_ASSEMBLY_REPAIR",
    "UNIQUE_DIRECT_SEQUENCE_ASSEMBLY_REPAIR_WITH_DOCUMENTED_REFERENCE_GAPS",
    "EXACT_SYMMETRY_CANONICAL_ASSEMBLY_REPAIR"))
PROVISIONAL_PROTOCOL = "coflowdock-provisional-assembly-candidate-v1"


def validate_provisional_mapping(apo, holo, graph_keys, mapping, meta):
    """Basic explicit-candidate checks; never called by the default mapper.

    This does not certify biological uniqueness or exact symmetry and is kept
    outside ACCEPTED_REPAIR_STATES so the production installer cannot accept it.
    """
    evidence=meta.get('assembly_mapping',{})
    if evidence.get('protocol')!=PROVISIONAL_PROTOCOL or evidence.get('status')!='HEURISTIC_PROVISIONAL_CANDIDATE':
        raise ValueError('EXPLICIT_PROVISIONAL_MAPPING_METADATA_REQUIRED')
    if not mapping or len(set(mapping.values()))!=len(mapping):
        raise ValueError('PROVISIONAL_MAPPING_NOT_INJECTIVE')
    if not set(mapping)<=set(graph_keys):
        raise ValueError('PROVISIONAL_MAPPING_OUTSIDE_INPUT_RESIDUES')
    chains={}
    for a,h in mapping.items():
        if a not in apo or h not in holo or not apo[a].get('has_ca') or not holo[h].get('has_ca'):
            raise ValueError('PROVISIONAL_MAPPING_REFERENCE_NOT_OBSERVED')
        if apo[a]['resname']!=holo[h]['resname'] or apo[a]['resname']=='UNK':
            raise ValueError('PROVISIONAL_MAPPING_COMPONENT_MISMATCH_OR_UNKNOWN')
        chains.setdefault(a[0],set()).add(h[0])
    if any(len(v)!=1 for v in chains.values()) or len({next(iter(v)) for v in chains.values()})!=len(chains):
        raise ValueError('PROVISIONAL_MAPPING_CHAIN_SPLIT_OR_DUPLICATE')
    chain_map={a:next(iter(v)) for a,v in chains.items()}
    if chain_map!=meta['chain_map']:
        raise ValueError('PROVISIONAL_MAPPING_CHAIN_METADATA_MISMATCH')
    if len(mapping)<20 or len(mapping)/max(1,len(graph_keys))<.8:
        raise ValueError('PROVISIONAL_MAPPING_BASIC_COVERAGE_NOT_MET')
    return dict(mapping),dict(meta)

# Two independently rounded 0.001-A PDB coordinate sets can differ by up to
# sqrt(3)*0.001 A after an exact rotation. This fixed bound includes float32
# parsing error; it is not fitted to a candidate or an apo/holo motion scale.
EXACT_SYMMETRY_MAX_A = .002
EXACT_SYMMETRY_RMS_A = .001


def certify_exact_assembly_equivalence(apo, holo, chain_maps, residue_maps):
    """Prove full selected-heavy self-symmetry of BOTH supplied assemblies.

    The intentionally narrow route requires common author residue numbering,
    exact component/element/atom inventories, full chain coverage and all
    observed residues (including those without CA). A CA tie alone cannot pass.
    No ligand coordinates or model output enter the equivalence decision.
    """
    proof = dict(status="EXACT_EQUIVALENCE_NOT_ESTABLISHED", max_tolerance_A=EXACT_SYMMETRY_MAX_A,
        rms_tolerance_A=EXACT_SYMMETRY_RMS_A,
        tolerance_authority="independent 0.001A PDB rounding plus float32 parsing; fixed before case certification",
        selected_heavy_only=True, independent_apo_and_holo_self_symmetry=True, alternatives=[])
    if not chain_maps or len(chain_maps) != len(residue_maps):
        proof["reason"] = "EMPTY_OR_MISMATCHED_CANDIDATE_SET"
        return proof
    if any(not {"resname_raw","elements","atoms"} <= set(r) for table in (apo,holo) for r in table.values()):
        proof["reason"] = "FULL_SELECTED_HEAVY_EVIDENCE_UNAVAILABLE"
        return proof
    achains, hchains = {k[0] for k in apo}, {k[0] for k in holo}
    full_maps, mask_signatures = [], []
    for cm, rm in zip(chain_maps, residue_maps):
        if set(cm) != achains or set(cm.values()) != hchains or len(set(cm.values())) != len(cm):
            proof["reason"] = "FULL_ASSEMBLY_CHAINS_NOT_BIJECTIVE"
            return proof
        fm = {k: (cm[k[0]], k[1], k[2]) for k in apo}
        if any(fm.get(k) != h for k, h in rm.items()):
            proof["reason"] = "OBSERVED_RESIDUE_INVENTORY_OR_NATIVE_NUMBERING_DIFFERENT"
            return proof
        signature = []
        for k, h in sorted(fm.items()):
            a, b = apo[k], holo.get(h)
            # Apo and holo can have different observed atoms. Their supervision
            # masks must be identical across permutations, not forced complete.
            signature.append((k, None if b is None else (b["resname_raw"],
                tuple(sorted((n, e) for n, e in b["elements"].items() if n in a["elements"])),
                b["has_ca"], a["resname"] == b["resname"])))
        mask_signatures.append(signature)
        full_maps.append(fm)
    if any(s != mask_signatures[0] for s in mask_signatures):
        proof["reason"] = "CANDIDATE_SUPERVISION_IDENTITY_OR_MASK_DIFFERENT"
        return proof
    keys = sorted(apo)
    atom_keys = [(k, n) for k in keys for n in sorted(apo[k]["atoms"])]
    if len(atom_keys) < 3:
        proof["reason"] = "INSUFFICIENT_SELECTED_HEAVY_ATOMS"
        return proof
    reference_chain = chain_maps[0]
    inverse_chain = {h: a for a, h in reference_chain.items()}
    for cm in chain_maps:
        item = dict(chain_map=cm)
        for role, table in (("apo", apo), ("holo", holo)):
            permutation = {k: ((inverse_chain[cm[k[0]]] if role == "apo" else
                                 cm[inverse_chain[k[0]]]), k[1], k[2]) for k in table}
            if set(permutation.values()) != set(table):
                proof["reason"] = role.upper() + "_FULL_OBSERVED_RESIDUES_NOT_PRESERVED"
                return proof
            for k, other in permutation.items():
                if (table[k]["resname_raw"] != table[other]["resname_raw"] or
                        table[k]["elements"] != table[other]["elements"]):
                    proof["reason"] = role.upper() + "_SELF_PERMUTATION_CHEMISTRY_OR_MASK_DIFFERENT"
                    return proof
            role_atom_keys = [(k, n) for k in sorted(table) for n in sorted(table[k]["atoms"])]
            first = np.array([table[k]["atoms"][n] for k, n in role_atom_keys], dtype=float)
            second = np.array([table[permutation[k]]["atoms"][n] for k, n in role_atom_keys], dtype=float)
            rms, rotation, translation = fit_proper(first, second)
            errors = np.linalg.norm(first @ rotation + translation - second, axis=1)
            i = int(np.argmax(errors))
            k, atom = role_atom_keys[i]
            item[role] = dict(rms_A=rms, max_A=float(errors[i]),
                full_residue_n=len(table), full_selected_heavy_n=len(role_atom_keys),
                worst_reference_residue=list(k), worst_atom=atom,
                rotation=rotation.tolist(), translation=translation.tolist(),
                proper_rotation_determinant=float(np.linalg.det(rotation)))
        proof["alternatives"].append(item)
    proof["full_residue_n"] = len(keys)
    proof["full_selected_heavy_n"] = len(atom_keys)
    proof["component_element_mask_and_chain_connectivity_preserved"] = True
    # Same residue numbering and monotone within-chain identity preserve the
    # source's peptide adjacency, including all observed gaps, without creating bonds.
    if any(v[role]["max_A"] > EXACT_SYMMETRY_MAX_A or v[role]["rms_A"] > EXACT_SYMMETRY_RMS_A
           for v in proof["alternatives"] for role in ("apo", "holo")):
        proof["reason"] = "NONEXACT_FULL_HEAVY_SELF_SYMMETRY"
        return proof
    proof.update(status="EXACT_FULL_SELECTED_HEAVY_ASSEMBLY_EQUIVALENCE", reason=None,
        meaning="representation symmetry only; not unique biological correspondence; not a ligand-instance choice")
    return proof

_UNRESOLVED_BASELINE_STATES = frozenset({
    "BASELINE_CHAIN_SLOT_INCOMPLETE",
    "BASELINE_CHAIN_SLOTS_NOT_INJECTIVE",
    "INSUFFICIENT_BASELINE_CHAIN_POINTS",
    "INSUFFICIENT_FIXED_CHAIN_SUPPORT",
    "INSUFFICIENT_FIXED_SUPPORT",
    "NO_STRONG_GEOMETRIC_REPAIR_WITNESS",
    "REPAIR_WOULD_DROP_BASELINE_RESIDUES",
})


def require_resolved_mapping(meta):
    """Keep an unresolved fallback map out of new supervised TARGETs.

    The mapper returns the baseline for diagnostics even when chain slots or
    the evidence needed to distinguish them are unresolved. Coverage and
    injectivity alone cannot make that baseline safe for supervision.
    """
    evidence = meta.get("assembly_mapping", {})
    status = str(evidence.get("status", ""))
    if status.endswith("REVIEW_REQUIRED") or status in _UNRESOLVED_BASELINE_STATES:
        raise ValueError("APO_HOLO_ASSEMBLY_MAPPING_UNRESOLVED:" + status)

def fit_proper(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError("ASSEMBLY_MAPPING_FIXED_POINT_SHAPE")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("ASSEMBLY_MAPPING_NONFINITE")
    xm, ym = x.mean(0), y.mean(0)
    u, _, vh = np.linalg.svd((x-xm).T @ (y-ym))
    flip = np.eye(3); flip[-1,-1] = 1. if np.linalg.det(u@vh) >= 0 else -1.
    rot = u @ flip @ vh
    tr = ym-xm@rot
    return float(np.sqrt(np.square(x@rot+tr-y).sum(1).mean())), rot, tr

def _sequence_map(left, right, aligner):
    if [aa for _,aa in left] == [aa for _,aa in right]:
        # Unknown residues do not establish biological sequence identity.
        known=sum(aa!='X' for _,aa in left)/max(1,len(left))
        return {a[0]: b[0] for a,b in zip(left,right)}, known, 1.
    mapping, stats = aligner(left, right)
    return mapping, float(stats.get("identity",0.)), float(stats.get("coverage",0.))

def refine_assembly_mapping(apo, holo, graph_keys, baseline, baseline_meta,
                            *, chain_entries, aligner, max_enumeration=5040,
                            max_seeds=128, max_iterations=12,
                            min_points=50, min_chain_points=10,
                            ambiguity_abs_a=.05, direct_target_sequence=True):
    """Return accepted correspondence plus evidence, never apply an unsafe guess.

    Conservative automatic-repair region: old RMSD>=5A, best<=3A and at least
    3A / 50% improvement, no point loss, >=95% chain sequence identity and >=80%
    alignment coverage. These bounds gate automatic changes, NOT dataset
    eligibility or real apo/holo motion. Unchanged data is not certified clean.
    """
    from scipy.optimize import linear_sum_assignment
    meta = dict(baseline_meta)
    evidence = dict(protocol=PROTOCOL if direct_target_sequence else "coflowdock-sequence-gated-assembly-mapping-v1", status="NO_REPEATED_COMPATIBLE_CHAINS",
        changed=False, max_enumeration=int(max_enumeration), max_seeds=int(max_seeds),
        no_ligand_or_pocket_selection=True, one_shared_proper_transform=True)
    meta["assembly_mapping"] = evidence
    entries = chain_entries(apo, graph_keys)
    if direct_target_sequence:
        entries={chain:sorted(rows,key=lambda item:(int(item[0][1]),str(item[0][2])))
                 for chain,rows in entries.items()}
    names = sorted(entries)
    if len(names) < 2:
        evidence["status"] = "SINGLE_CHAIN_UNCHANGED"
        return dict(baseline), meta
    # Each existing slot must itself represent exactly one holo chain.
    slots = {}
    for chain in names:
        targets = {str(baseline[k][0]) for k,_ in entries[chain] if k in baseline}
        if len(targets) != 1:
            evidence.update(status="BASELINE_CHAIN_SLOT_INCOMPLETE", chain=chain)
            return dict(baseline), meta
        slots[chain] = next(iter(targets))
    if len(set(slots.values())) != len(slots):
        evidence["status"] = "BASELINE_CHAIN_SLOTS_NOT_INJECTIVE"
        return dict(baseline), meta
    pairmaps = {}; allowed = {}; direct_sequence_stats = {}
    holo_entries = chain_entries(holo, None)
    for a in names:
        for b in names:
            # Length condition cannot exclude an >=80% full alignment.
            if min(len(entries[a]),len(entries[b])) < .8*max(len(entries[a]),len(entries[b])):
                continue
            pm, ident, cov = _sequence_map(entries[a],entries[b],aligner)
            if a==b or (ident>=.95 and cov>=.8):
                # Compose no correspondences through another apo copy. Its
                # observed gaps can otherwise erase labels available in the
                # actual target chain, or shift a terminal repeat incorrectly.
                if direct_target_sequence:
                    candidate, target_ident, target_cov = _sequence_map(
                        entries[a], holo_entries[slots[b]], aligner)
                    if target_ident < .95 or target_cov < .8:
                        continue
                else:
                    candidate={ak:baseline[bk] for ak,bk in pm.items()
                        if bk in baseline and baseline[bk] in holo and holo[baseline[bk]].get("has_ca")}
                    target_ident,target_cov=ident,cov
                direct_sequence_stats[a,b] = dict(identity=target_ident, coverage=target_cov)
                if len(candidate) >= min_chain_points:
                    pairmaps[a,b] = candidate
                    allowed[a,b] = True
    if not all((a,a) in pairmaps for a in names):
        evidence["status"] = "INSUFFICIENT_BASELINE_CHAIN_POINTS"
        return dict(baseline),meta
    # Components only organize search. Nontransitive compatible pairs remain masked.
    groups=[]; remaining=set(names)
    while remaining:
        comp={min(remaining)}
        while True:
            new=comp|{b for a in comp for b in names if (a,b) in allowed and (b,a) in allowed}
            if new==comp:break
            comp=new
        groups.append(sorted(comp));remaining-=comp
    if all(len(g)==1 for g in groups):
        return dict(baseline),meta
    fixed={}
    for a in names:
        choices=[pairmaps[a,b] for b in names if (a,b) in pairmaps]
        common=set.intersection(*(set(x) for x in choices))
        fixed[a]=[k for k,_ in entries[a] if k in common]
    if any(len(fixed[a])<min_chain_points for a in names):
        evidence["status"]="INSUFFICIENT_FIXED_CHAIN_SUPPORT"
        return dict(baseline),meta
    support=[k for a in names for k in fixed[a]]
    baseline_points=sum(k in baseline and baseline[k] in holo and holo[baseline[k]].get("has_ca")
                        for k in graph_keys)
    evidence.update(fixed_points=len(support),baseline_points=baseline_points,
        fixed_support_coverage=len(support)/max(1,baseline_points),
        sequence_groups=groups,chain_slots=slots)
    if len(support)<min_points or len(support)<.8*baseline_points:
        evidence["status"]="INSUFFICIENT_FIXED_SUPPORT"
        return dict(baseline),meta
    X=np.array([apo[k]["ca"] for k in support],dtype=float)
    Ys={(a,b):np.array([holo[pairmaps[a,b][k]]["ca"] for k in fixed[a]],dtype=float)
        for a,b in pairmaps}
    def evaluate(assignment):
        y=np.concatenate([Ys[a,assignment[a]] for a in names])
        return fit_proper(X,y)
    identity={a:a for a in names}
    old,rot0,tr0=evaluate(identity)
    evidence["original_fixed_RMSD_A"]=old
    # No geometry-based change to already coherent correspondences. This is NOT
    # a rejection of large motion; difficult unchanged cases remain reviewable.
    if old<5.:
        evidence["status"]="BASELINE_FIXED_GEOMETRY_WITHIN_AUTO_REPAIR_TRIGGER"
        return dict(baseline),meta
    seen={}
    def visit(assignment):
        key=tuple(assignment[a] for a in names)
        if key not in seen:
            score,rr,tt=evaluate(assignment)
            seen[key]=(score,rr,tt)
        return seen[key]
    visit(identity)
    space=math.prod(math.factorial(len(g)) for g in groups)
    complete=space<=max_enumeration
    evidence.update(permutation_upper_bound=space,search_complete=complete)
    if complete:
        for options in product(*(permutations(g) for g in groups)):
            assignment={a:b for group,option in zip(groups,options) for a,b in zip(group,option)}
            if all((a,assignment[a]) in pairmaps for a in names):
                visit(assignment)
    else:
        starts=[(rot0,tr0)]
        for group in groups:
            for a in group:
                xa=np.array([apo[k]["ca"] for k in fixed[a]])
                for b in group:
                    if (a,b) not in Ys:continue
                    if len(starts)>=max_seeds:break
                    _,rr,tt=fit_proper(xa,Ys[a,b]);starts.append((rr,tt))
        for rr,tt in starts:
            previous=None
            for _ in range(max_iterations):
                assignment={}
                for group in groups:
                    cost=np.full((len(group),len(group)),1e30)
                    for i,a in enumerate(group):
                        xa=np.array([apo[k]["ca"] for k in fixed[a]])@rr+tt
                        for j,b in enumerate(group):
                            if (a,b) in Ys:cost[i,j]=np.square(xa-Ys[a,b]).sum()
                    ii,jj=linear_sum_assignment(cost)
                    if any(cost[i,j]>=1e29 for i,j in zip(ii,jj)):
                        raise ValueError("ASSEMBLY_MAPPING_ASSIGNMENT_NO_COMPATIBLE_BIJECTION")
                    assignment.update({group[i]:group[j] for i,j in zip(ii,jj)})
                key=tuple(assignment[a] for a in names)
                _,rr,tt=visit(assignment)
                if key==previous:break
                previous=key
    ranked=sorted(seen.items(),key=lambda kv:(kv[1][0],kv[0]))
    key,(best,rr,tt)=ranked[0];assignment=dict(zip(names,key))
    alternatives=[dict(chain_map={a:slots[b] for a,b in zip(names,k)},
                       fixed_RMSD_A=v[0])
                  for k,v in ranked if v[0]<=best+ambiguity_abs_a]
    evidence.update(best_found_fixed_RMSD_A=best,reduction_A=old-best,
        evaluated_assignments=len(seen),proposed_chain_map={a:slots[assignment[a]] for a in names},
        near_optimal_assignment_n=len(alternatives),alternatives=alternatives,
        ambiguity_abs_A=ambiguity_abs_a)
    if best>3. or old-best<3. or best>old*.5:
        evidence["status"]="NO_STRONG_GEOMETRIC_REPAIR_WITNESS"
        return dict(baseline),meta
    if len(alternatives)>1:
        if not direct_target_sequence:
            evidence["status"]="AMBIGUOUS_ASSEMBLY_ASSIGNMENT_REVIEW_REQUIRED"
            return dict(baseline),meta
        alternative_maps=[]
        for option in alternatives:
            inverse_slots={v:k for k,v in slots.items()}
            option_map={}
            for a,h in option["chain_map"].items():
                option_map.update(pairmaps[a,inverse_slots[h]])
            alternative_maps.append(option_map)
        certificate=certify_exact_assembly_equivalence(apo,holo,
            [option["chain_map"] for option in alternatives],alternative_maps)
        evidence["exact_equivalence"]=certificate
        if certificate["status"]!="EXACT_FULL_SELECTED_HEAVY_ASSEMBLY_EQUIVALENCE":
            evidence["status"]="AMBIGUOUS_ASSEMBLY_ASSIGNMENT_REVIEW_REQUIRED"
            return dict(baseline),meta
        # The original baseline was not a coherent member of this equivalence
        # class (the strong-repair gate above already tested it). Use a stable
        # chain-label convention only AFTER exact physical equivalence is proven.
        chosen=min(alternatives,key=lambda o:tuple(o["chain_map"][a] for a in names))
        inverse_slots={v:k for k,v in slots.items()}
        assignment={a:inverse_slots[h] for a,h in chosen["chain_map"].items()}
        evidence.update(proposed_chain_map=chosen["chain_map"],
            representative_policy="lexical source chain-label order within certified exact equivalence class",
            biological_correspondence_unique=False)
    if not complete and len(alternatives)==1:
        evidence["status"]="BOUNDED_SEARCH_REPAIR_WITNESS_REVIEW_REQUIRED"
        return dict(baseline),meta
    corrected={}
    for a in names:corrected.update(pairmaps[a,assignment[a]])
    # A better fit cannot win by losing labels.
    lost=sorted(set(baseline)-set(corrected))
    documented=[]
    if lost:
        if not direct_target_sequence:
            evidence["status"]="REPAIR_WOULD_DROP_BASELINE_RESIDUES"
            return dict(baseline),meta
        # A missing experimental reference is not a positive label. This narrow
        # route needs a consistent native numbering authority for EVERY retained
        # pair and evidence for each omitted position; unexplained aligner loss
        # is still blocked rather than called missing data.
        if any(a[1:]!=h[1:] for a,h in corrected.items()):
            evidence["status"]="REPAIR_WOULD_DROP_BASELINE_RESIDUES"
            return dict(baseline),meta
        for a in lost:
            h=(slots[assignment[a[0]]],a[1],a[2]);target=holo.get(h)
            if target is None or not target.get("has_ca"):
                reason="TARGET_REFERENCE_CA_UNOBSERVED"
            elif apo[a]["resname"]!=target["resname"]:
                reason="OBSERVED_COMPONENT_MISMATCH_NO_SAME_CHEMISTRY_TARGET"
            else:
                evidence["status"]="REPAIR_WOULD_DROP_BASELINE_RESIDUES"
                return dict(baseline),meta
            documented.append(dict(apo_key=list(a),old_holo_key=list(baseline[a]),
                assigned_holo_key=list(h),apo_component=apo[a]["resname_raw"],
                target_component=None if target is None else target["resname_raw"],reason=reason))
        evidence["documented_reference_mask_changes"]=documented
    if len(set(corrected.values()))!=len(corrected):
        raise ValueError("ASSEMBLY_MAPPING_REPAIR_NOT_INJECTIVE")
    status=("EXACT_SYMMETRY_CANONICAL_ASSEMBLY_REPAIR" if len(alternatives)>1 else
        "UNIQUE_DIRECT_SEQUENCE_ASSEMBLY_REPAIR_WITH_DOCUMENTED_REFERENCE_GAPS" if lost else
        "UNIQUE_SEQUENCE_GATED_ASSEMBLY_REPAIR")
    evidence.update(status=status,changed=True,
        direct_target_sequence_statistics={a:direct_sequence_stats[a,assignment[a]] for a in names},
        recovered_baseline_unmapped_residue_n=len(set(corrected)-set(baseline)))
    meta.update(mapping_method="direct_sequence_gated_joint_assembly_geometry_v2" if direct_target_sequence else "sequence_gated_joint_assembly_geometry_v1",
        chain_map=evidence["proposed_chain_map"],
        n_mapped_res=len(corrected),n_exact_res=sum(k==v for k,v in corrected.items()),
        common_res_ratio=len(corrected)/max(1,len(graph_keys)),
        mapping_is_injective=True,mapping_duplicate_target_res=0)
    meta["chain_scores"]={a:dict(method="assembly_geometry_sequence_gated",
        mapped_pairs=sum(k in corrected for k,_ in entries[a]),
        coverage=sum(k in corrected for k,_ in entries[a])/max(1,len(entries[a]))) for a in names}
    return corrected,meta

