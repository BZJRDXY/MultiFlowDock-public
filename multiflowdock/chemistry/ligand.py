from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski, rdMolDescriptors

# Rotatable bond SMARTS used by RDKit's CalcNumRotatableBonds; we expose it so the cache can
# record the exact definition used.
ROTATABLE_BOND_SMARTS = getattr(rdMolDescriptors, "_CalcNumRotatableBonds_smarts", "[!$(*#*)&!D1]-!@[!$(*#*)&!D1]")

# Use RDKit's import-time-compiled Lipinski definitions as the single source of
# truth for atom-level H-bond flags.  The previous hand-written acceptor SMARTS
# was syntactically invalid in current RDKit and silently made every atom a
# non-acceptor.
H_DONOR_SMARTS = Lipinski.HDonorSmarts
H_ACCEPTOR_SMARTS = Lipinski.HAcceptorSmarts

if H_DONOR_SMARTS is None or H_ACCEPTOR_SMARTS is None:  # pragma: no cover
    raise RuntimeError("RDKit Lipinski H-bond SMARTS failed to initialize")

@dataclass
class TorsionGroup:
    bond: tuple[int,int]      # (a,b) oriented axis endpoints
    group: list[int]          # atoms rotated when twisting around a->b axis (contains b-side component)
    root_atom: int = 0        # deterministic orientation reference (stored for audit/debug)
    axis_sign: int = 1        # keep for future conventions

def ensure_3d(mol: Chem.Mol) -> None:
    if mol is None:
        raise ValueError("Ligand is None.")
    if mol.GetNumAtoms() == 0:
        raise ValueError("Ligand has 0 atoms.")
    if mol.GetNumConformers() == 0:
        raise ValueError("Ligand has no conformer (no 3D coordinates).")

    conf = mol.GetConformer()
    if conf.Is3D() is False:
        # RDKit can mark some conformers as non-3D.
        raise ValueError("Ligand conformer is not marked as 3D.")

    # Robust 2D check: if all z are ~0 *and* xy spread looks planar-ish.
    xyz = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float64)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz[i] = (p.x, p.y, p.z)
    if np.max(np.abs(xyz[:, 2])) < 1e-6:
        raise ValueError("Ligand conformer seems 2D (all z ~ 0).")

def atom_features(mol: Chem.Mol) -> np.ndarray:
    """
    Minimal atom features for docking + later energy priors:
    - atomic number (clipped to 1..100) as one-hot bucketed into 20 bins + scalar Z/100
    - aromatic
    - in ring
    - hybridization (sp, sp2, sp3, other) one-hot
    - formal charge (clipped) as scalar /5
    - is H-bond donor/acceptor (RDKit feature)
    - is halogen (F,Cl,Br,I)
    """
    n = mol.GetNumAtoms()
    feats = []
    is_acceptor = np.zeros(n, dtype=np.float32)
    is_donor = np.zeros(n, dtype=np.float32)
    for match in mol.GetSubstructMatches(H_ACCEPTOR_SMARTS, uniquify=True):
        is_acceptor[match[0]] = 1.0
    for match in mol.GetSubstructMatches(H_DONOR_SMARTS, uniquify=True):
        is_donor[match[0]] = 1.0

    for i, a in enumerate(mol.GetAtoms()):
        Z = a.GetAtomicNum()
        z_scalar = min(Z, 100) / 100.0
        # bucketed Z
        z_bins = np.zeros(20, dtype=np.float32)
        z_bins[min(Z, 20)-1 if Z <= 20 else 19] = 1.0

        aromatic = 1.0 if a.GetIsAromatic() else 0.0
        ring = 1.0 if a.IsInRing() else 0.0

        hyb = a.GetHybridization()
        hyb_onehot = np.zeros(4, dtype=np.float32)
        if hyb == Chem.rdchem.HybridizationType.SP:
            hyb_onehot[0] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP2:
            hyb_onehot[1] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP3:
            hyb_onehot[2] = 1.0
        else:
            hyb_onehot[3] = 1.0

        charge = float(a.GetFormalCharge())
        charge_scalar = max(-5.0, min(5.0, charge)) / 5.0

        halogen = 1.0 if Z in (9, 17, 35, 53) else 0.0

        feats.append(np.concatenate([
            z_bins,
            np.array([z_scalar, aromatic, ring, charge_scalar, is_donor[i], is_acceptor[i], halogen], dtype=np.float32),
            hyb_onehot
        ]))
    return np.stack(feats, axis=0).astype(np.float32)

def bond_features(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (edge_index, edge_attr) for ligand covalent bonds.
    edge_index: [2, E] (both directions)
    edge_attr: [E, F] including:
      - bond type one-hot (single, double, triple, aromatic)
      - conjugated
      - in_ring
      - is_rotatable
    """
    edges = []
    attrs = []
    rot_bonds = set(tuple(sorted(b)) for b in rotatable_bonds(mol))
    for b in mol.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        bt = b.GetBondType()
        bt_oh = np.zeros(4, dtype=np.float32)
        if bt == Chem.rdchem.BondType.SINGLE:
            bt_oh[0] = 1.0
        elif bt == Chem.rdchem.BondType.DOUBLE:
            bt_oh[1] = 1.0
        elif bt == Chem.rdchem.BondType.TRIPLE:
            bt_oh[2] = 1.0
        elif bt == Chem.rdchem.BondType.AROMATIC:
            bt_oh[3] = 1.0

        conj = 1.0 if b.GetIsConjugated() else 0.0
        ring = 1.0 if b.IsInRing() else 0.0
        is_rot = 1.0 if tuple(sorted((i,j))) in rot_bonds else 0.0
        a = np.concatenate([bt_oh, np.array([conj, ring, is_rot], dtype=np.float32)])
        # add both directions
        edges.append((i,j)); attrs.append(a)
        edges.append((j,i)); attrs.append(a)
    edge_index = np.array(edges, dtype=np.int64).T if edges else np.zeros((2,0), dtype=np.int64)
    edge_attr = np.stack(attrs, axis=0).astype(np.float32) if attrs else np.zeros((0,7), dtype=np.float32)
    return edge_index, edge_attr

def rotatable_bonds(mol: Chem.Mol) -> list[tuple[int,int]]:
    """
    RDKit rotatable bonds definition (strict-ish).
    """
    patt = Chem.MolFromSmarts(ROTATABLE_BOND_SMARTS)
    matches = mol.GetSubstructMatches(patt) if patt is not None else []
    out = []
    for m in matches:
        a, b = int(m[0]), int(m[1])
        out.append((a,b))
    # unique undirected
    out_u = []
    seen = set()
    for a,b in out:
        key = tuple(sorted((a,b)))
        if key in seen:
            continue
        seen.add(key)
        out_u.append((a,b))
    return out_u

def build_torsion_groups(mol: Chem.Mol, rot_bonds: list[tuple[int,int]]) -> list[TorsionGroup]:
    """
    For each rotatable bond (a,b), define the rotating atom set as the component on b side after removing the bond.
    This is sufficient for pose generation where torsion is implemented as rotation around the bond axis.
    """
    """Build deterministic torsion groups.

    Core decision that must be cached:
      For each undirected rotatable bond {u,v}, we must decide an *orientation* (a->b)
      and the corresponding rotating atom set (the connected component on the b-side
      when removing the bond).

    Deterministic convention used here:
      - Choose a root atom in the largest connected component: smallest atom index in that component.
      - For each bond, orient it so that the *fixed* side contains the root atom, and the rotating
        group is the other side. This gives stable orientation across runs and avoids arbitrary flips.
    """
    n = mol.GetNumAtoms()
    adj = [[] for _ in range(n)]
    for bb in mol.GetBonds():
        i = bb.GetBeginAtomIdx()
        j = bb.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)

    # pick a stable root atom from the largest connected component
    comps = []
    seen = set()
    for s in range(n):
        if s in seen:
            continue
        stack = [s]
        comp = []
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    stack.append(v)
        comps.append(sorted(comp))
    comps.sort(key=lambda c: (-len(c), c[0]))
    root = int(comps[0][0]) if comps else 0

    def component(start: int, blocked: int) -> set[int]:
        """Connected component starting from `start` without visiting `blocked`."""
        vis = set([blocked])
        st = [start]
        out = set()
        while st:
            u = st.pop()
            if u in vis:
                continue
            vis.add(u)
            out.add(u)
            for v in adj[u]:
                if (u == start and v == blocked) or (u == blocked and v == start):
                    continue
                if v not in vis:
                    st.append(v)
        return out

    groups: list[TorsionGroup] = []
    for u, v in rot_bonds:
        # compute two sides
        comp_v = component(v, u)
        comp_u = component(u, v)
        # determine which side should be rotating: the side that does NOT contain root
        if root in comp_v and root not in comp_u:
            a, b = v, u
            rot_side = comp_u
        elif root in comp_u and root not in comp_v:
            a, b = u, v
            rot_side = comp_v
        else:
            # rare corner: disconnected / ambiguous; fall back to smaller side as rotating
            if len(comp_v) < len(comp_u):
                a, b = u, v
                rot_side = comp_v
            elif len(comp_u) < len(comp_v):
                a, b = v, u
                rot_side = comp_u
            else:
                # tie-break by atom index
                a, b = (u, v) if u < v else (v, u)
                rot_side = comp_v if (a, b) == (u, v) else comp_u

        group_atoms = sorted(rot_side)
        if not group_atoms:
            continue
        groups.append(TorsionGroup(bond=(int(a), int(b)), group=[int(x) for x in group_atoms], root_atom=int(root), axis_sign=1))
    return groups

def torsion_dihedral_quads(mol: Chem.Mol, torsion_groups: list[TorsionGroup]) -> np.ndarray:
    """Return a [N_rot,4] int64 array of dihedral-defining atom indices.

    For each oriented bond a->b with rotating group on b side, choose:
      i - a - b - j
    where:
      - i is a neighbor of a (excluding b) on the fixed side
      - j is a neighbor of b (excluding a) on the rotating side

    If a valid i/j cannot be found, the quad is filled with -1 and should be masked downstream.
    """
    n = mol.GetNumAtoms()
    nbrs = [sorted([n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]) for i in range(n)]
    quads = np.full((len(torsion_groups), 4), -1, dtype=np.int64)
    for k, tg in enumerate(torsion_groups):
        a, b = tg.bond
        group = set(tg.group)
        # i: neighbor of a on fixed side
        cand_i = [x for x in nbrs[a] if x != b and x not in group]
        # j: neighbor of b on rotating side
        cand_j = [x for x in nbrs[b] if x != a and x in group]
        if cand_i and cand_j:
            quads[k] = np.array([cand_i[0], a, b, cand_j[0]], dtype=np.int64)
    return quads

def get_conformer_coords(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    xyz = np.zeros((n,3), dtype=np.float32)
    for i in range(n):
        p = conf.GetAtomPosition(i)
        xyz[i] = [p.x, p.y, p.z]
    return xyz

def set_conformer_coords(mol: Chem.Mol, coords: np.ndarray) -> None:
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        x,y,z = map(float, coords[i])
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(x,y,z))
