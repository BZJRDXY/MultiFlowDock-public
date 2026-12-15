from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from .enumeration import classify_bond_chemistry, enumerate_ordered_rotor_candidate, rotor_candidate_rule_signature
from .identity import canonical_heavy_identity
from .schema import (
    TORSION_V2_SCHEMA_VERSION,
    TorsionAction,
    TorsionTopology,
    TorsionV2Protocol,
    build_action_uid,
    build_topology_uid,
)


def _adjacency(mol: Chem.Mol, allowed_atoms: set[int]) -> dict[int, list[int]]:
    adj = {i: [] for i in allowed_atoms}
    for bond in mol.GetBonds():
        a, b = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        if a in allowed_atoms and b in allowed_atoms:
            adj[a].append(b)
            adj[b].append(a)
    for values in adj.values():
        values.sort()
    return adj


def _component_after_cut(adj: dict[int, list[int]], start: int, cut: tuple[int, int]) -> set[int]:
    ca, cb = cut
    seen: set[int] = set()
    stack = [int(start)]
    while stack:
        atom = stack.pop()
        if atom in seen:
            continue
        seen.add(atom)
        for other in adj.get(atom, []):
            if (atom == ca and other == cb) or (atom == cb and other == ca):
                continue
            if other not in seen:
                stack.append(other)
    return seen


def _rigid_components(adj: dict[int, list[int]], rotor_bonds: set[tuple[int, int]]) -> list[tuple[int, ...]]:
    seen: set[int] = set()
    comps: list[tuple[int, ...]] = []
    for start in sorted(adj):
        if start in seen:
            continue
        stack = [start]
        comp: set[int] = set()
        while stack:
            atom = stack.pop()
            if atom in seen:
                continue
            seen.add(atom)
            comp.add(atom)
            for other in adj[atom]:
                if (min(atom, other), max(atom, other)) in rotor_bonds:
                    continue
                if other not in seen:
                    stack.append(other)
        comps.append(tuple(sorted(comp)))
    comps.sort(key=lambda x: (-len(x), x))
    return comps


def _choose_quad(mol: Chem.Mol, a: int, b: int, group: set[int]) -> tuple[int, int, int, int]:
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True, includeChirality=True, includeIsotopes=True))
    fixed = [int(n.GetIdx()) for n in mol.GetAtomWithIdx(a).GetNeighbors() if int(n.GetIdx()) != b and int(n.GetIdx()) not in group and n.GetAtomicNum() != 1]
    rotating = [int(n.GetIdx()) for n in mol.GetAtomWithIdx(b).GetNeighbors() if int(n.GetIdx()) != a and int(n.GetIdx()) in group and n.GetAtomicNum() != 1]
    fixed.sort(key=lambda x: (int(ranks[x]), x))
    rotating.sort(key=lambda x: (int(ranks[x]), x))
    if not fixed or not rotating:
        return (-1, -1, -1, -1)
    return (fixed[0], int(a), int(b), rotating[0])


def _laminar(groups: Sequence[set[int]]) -> bool:
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            inter = groups[i] & groups[j]
            if inter and not (groups[i] <= groups[j] or groups[j] <= groups[i]):
                return False
    return True


def resolve_torsion_v2_protocol(
    protocol: TorsionV2Protocol | None = None,
) -> TorsionV2Protocol:
    """Resolve runtime/rule sentinels into the exact frozen protocol identity."""

    protocol = protocol or TorsionV2Protocol()
    required_policies = {
        "fragment_policy": "single_heavy_fragment_required",
        "rotor_graph_separation_policy": "candidate_bond_must_disconnect_selected_heavy_fragment",
        "root_policy": "largest_rigid_fragment_then_canonical_rank",
        "quad_policy": "topology_heavy_neighbor_canonical_rank",
        "action_order_policy": "depth_then_oriented_bond",
        "hydrogen_policy": "heavy_only_action_topology",
        "application_semantics": "positive_angle_rotates_group_about_oriented_axis",
        "centroid_policy": "preserve_heavy_centroid",
        "canonical_seed_hydrogen_mode": "temporary_add_hs",
    }
    mismatched_policies = {
        key: {"expected": expected, "actual": getattr(protocol, key)}
        for key, expected in required_policies.items()
        if str(getattr(protocol, key)) != expected
    }
    if mismatched_policies:
        raise ValueError(f"TORSION_V2_PROTOCOL_POLICY_MISMATCH:{mismatched_policies}")
    runtime_rdkit = str(rdBase.rdkitVersion)
    rule_signature = rotor_candidate_rule_signature(
        protocol.rotor_candidate,
        protocol.rotor_graph_separation_policy,
    )
    if protocol.rdkit_version == "AUTO_RUNTIME":
        protocol = replace(protocol, rdkit_version=runtime_rdkit)
    elif str(protocol.rdkit_version) != runtime_rdkit:
        raise RuntimeError(
            f"torsion V2 protocol pins RDKit {protocol.rdkit_version}, runtime is {runtime_rdkit}"
        )
    if protocol.rotor_rule_signature == "AUTO_FROM_RULE":
        protocol = replace(protocol, rotor_rule_signature=rule_signature)
    elif str(protocol.rotor_rule_signature) != rule_signature:
        raise RuntimeError(
            "torsion V2 rotor rule signature does not match the selected "
            "ordered-rule implementation"
        )
    return protocol


def build_torsion_v2_topology(
    mol: Chem.Mol,
    *,
    protocol: TorsionV2Protocol | None = None,
) -> tuple[Chem.Mol, TorsionTopology]:
    """Build the frozen V2 action topology; legacy graph fields are untouched."""

    protocol = resolve_torsion_v2_protocol(protocol)
    heavy, identity = canonical_heavy_identity(mol, fragment_policy=protocol.fragment_policy)
    allowed = set(int(x) for x in identity.selected_fragment_canonical_atoms)
    all_fragments = [tuple(sorted(int(x) for x in frag)) for frag in Chem.GetMolFrags(heavy, asMols=False, sanitizeFrags=False)]
    all_fragments.sort(key=lambda x: (-len(x), x))
    fragment_id = {atom: fid for fid, frag in enumerate(all_fragments) for atom in frag}

    adj = _adjacency(heavy, allowed)
    candidate = enumerate_ordered_rotor_candidate(heavy, protocol.rotor_candidate)
    raw_rotor_bonds = tuple(
        b for b in candidate.bonds if b[0] in allowed and b[1] in allowed
    )
    rotor_bonds: list[tuple[int, int]] = []
    nonseparating_rotor_bonds: list[tuple[int, int]] = []
    for u, v in raw_rotor_bonds:
        # An independent torsion action rotates exactly one graph component
        # after cutting its axis bond.  Metal/coordinate complexes can contain
        # bonds matched by RDKit Strict SMARTS and reported as non-ring while
        # an alternate graph path still connects both endpoints.  Such a bond
        # has no well-defined rotating side and must not become an action.
        component_u = _component_after_cut(adj, u, (u, v))
        if v in component_u:
            nonseparating_rotor_bonds.append((u, v))
        else:
            rotor_bonds.append((u, v))
    rotor_bonds = list(sorted(rotor_bonds))
    rotor_set = set(rotor_bonds)
    rigid = _rigid_components(adj, rotor_set)
    if not rigid:
        raise ValueError("selected heavy fragment has no rigid component")
    root_fragment = rigid[0]
    root_atom = min(root_fragment)

    provisional: list[dict] = []
    for u, v in rotor_bonds:
        comp_u = _component_after_cut(adj, u, (u, v))
        comp_v = _component_after_cut(adj, v, (u, v))
        if root_atom in comp_u and root_atom not in comp_v:
            a, b, group = u, v, comp_v
        elif root_atom in comp_v and root_atom not in comp_u:
            a, b, group = v, u, comp_u
        else:
            # Candidate remains explicit and auditable instead of silently guessing.
            a, b = (u, v) if (len(comp_v), v, u) <= (len(comp_u), u, v) else (v, u)
            group = comp_v if (a, b) == (u, v) else comp_u
        reasons: list[str] = []
        if a in group:
            reasons.append("AXIS_FIXED_ATOM_IN_GROUP")
        if b not in group:
            reasons.append("AXIS_ROTATING_ATOM_NOT_IN_GROUP")
        if set(group) != _component_after_cut(adj, b, (a, b)):
            reasons.append("GROUP_NOT_COMPLETE_COMPONENT")
        if not group:
            reasons.append("EMPTY_GROUP")
        non_axis = [x for x in group if x != b]
        if not non_axis:
            reasons.append("NO_NON_AXIS_HEAVY_ATOM")
        quad = _choose_quad(heavy, a, b, set(group))
        if min(quad) < 0:
            reasons.append("NO_TOPOLOGY_STABLE_HEAVY_QUAD")
        provisional.append(
            {
                "fragment_id": int(fragment_id.get(a, -1)),
                "root_atom": int(root_atom),
                "oriented_bond": (int(a), int(b)),
                "group": tuple(sorted(int(x) for x in group)),
                "quad": quad,
                "chemistry_class": "+".join(classify_bond_chemistry(heavy, (u, v))),
                "reasons": tuple(reasons),
            }
        )

    groups = [set(x["group"]) for x in provisional]
    parent_old: list[int] = []
    for i, gi in enumerate(groups):
        supersets = [(len(gj), j) for j, gj in enumerate(groups) if i != j and gi < gj]
        parent_old.append(min(supersets)[1] if supersets else -1)

    def depth_of(i: int, trail: set[int] | None = None) -> int:
        trail = set() if trail is None else set(trail)
        if i in trail:
            return 10**6
        p = parent_old[i]
        return 0 if p < 0 else 1 + depth_of(p, trail | {i})

    depths = [depth_of(i) for i in range(len(provisional))]
    order_old = sorted(
        range(len(provisional)),
        key=lambda i: (depths[i], provisional[i]["oriented_bond"], provisional[i]["group"], provisional[i]["quad"]),
    )
    old_to_new = {old: new for new, old in enumerate(order_old)}
    actions: list[TorsionAction] = []
    for new_idx, old_idx in enumerate(order_old):
        p = parent_old[old_idx]
        item = provisional[old_idx]
        action = TorsionAction(
            action_index=new_idx,
            fragment_id=item["fragment_id"],
            root_atom=item["root_atom"],
            oriented_bond=item["oriented_bond"],
            rotating_group=item["group"],
            quad=item["quad"],
            axis_sign=1,
            parent_index=-1 if p < 0 else old_to_new[p],
            depth=int(depths[old_idx]),
            apply_order=new_idx,
            chemistry_class=item["chemistry_class"],
            topology_valid=not item["reasons"],
            topology_reasons=item["reasons"],
        )
        action = replace(
            action,
            action_uid=build_action_uid(
                action,
                identity_uid=identity.identity_uid,
                mapping_uid=identity.mapping_uid,
                protocol=protocol,
            ),
        )
        actions.append(action)

    public_strict = int(rdMolDescriptors.CalcNumRotatableBonds(heavy, rdMolDescriptors.NumRotatableBondsOptions.Strict))
    public_link = int(rdMolDescriptors.CalcNumRotatableBonds(heavy, rdMolDescriptors.NumRotatableBondsOptions.StrictLinkages))
    counters = {
        "action_count": len(actions),
        "action_valid_count": sum(int(a.topology_valid) for a in actions),
        "action_invalid_count": sum(int(not a.topology_valid) for a in actions),
        "laminar": int(_laminar([set(a.rotating_group) for a in actions])),
        "empty_group_count": sum(int(len(a.rotating_group) == 0) for a in actions),
        "invalid_quad_count": sum(int(min(a.quad) < 0) for a in actions),
        "raw_candidate_bond_count": len(raw_rotor_bonds),
        "graph_separating_candidate_bond_count": len(rotor_bonds),
        "nonseparating_candidate_bond_count": len(nonseparating_rotor_bonds),
    }
    if not counters["laminar"]:
        actions = [replace(a, topology_valid=False, topology_reasons=tuple(sorted(set(a.topology_reasons + ("NON_LAMINAR_ACTION_SET",))))) for a in actions]
        counters["action_valid_count"] = 0
        counters["action_invalid_count"] = len(actions)
    topology_uid = build_topology_uid(identity=identity, protocol=protocol, actions=actions)
    topology = TorsionTopology(
        schema_version=TORSION_V2_SCHEMA_VERSION,
        protocol=protocol,
        identity=identity,
        actions=tuple(actions),
        topology_uid=topology_uid,
        public_rdkit_strict_count=public_strict,
        public_rdkit_strict_linkages_count=public_link,
        candidate_bond_count=len(raw_rotor_bonds),
        candidate_count_matches_public_strict=(len(raw_rotor_bonds) == public_strict),
        action_valid_mask=tuple(bool(a.topology_valid) for a in actions),
        validation_counters=counters,
    )
    return heavy, topology
