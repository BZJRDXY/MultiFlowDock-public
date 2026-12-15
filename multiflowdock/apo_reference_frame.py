"""Recover a raw reference frame, never fit the cofactor independently."""
import numpy as np
from Bio.Align import PairwiseAligner
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def _chains(model):
    import gemmi
    chains = []
    for chain in model:
        residues = []
        for res in chain:
            info = gemmi.find_tabulated_residue(res.name)
            ca = [a for a in res if a.name == 'CA' and a.element.name == 'C']
            if info.is_amino_acid() and ca:
                atom = max(ca, key=lambda a: a.occ)
                residues.append((info.one_letter_code.upper(), [atom.pos.x, atom.pos.y, atom.pos.z]))
        if residues:
            chains.append((chain.name, ''.join(r[0] for r in residues), np.array([r[1] for r in residues])))
    return chains


def align_raw_reference(original, raw, ligand_xyz):
    """Sequence-supported one-to-one chains, ONE rigid transform for ALL atoms.

    >=90% of every input chain, >=10 CA total, max CA/ligand error <=0.1 A.
    Multiple distinct valid transforms are unresolved, not selected arbitrarily.
    Returned model is a clone; neither input is mutated.
    """
    import gemmi
    source, destination = _chains(raw), _chains(original)
    if not destination or len(source) < len(destination):
        return None, {'status': 'INSUFFICIENT_PROTEIN_CHAINS'}
    aligner = PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                             open_gap_score=-4, extend_gap_score=-.5)
    pairs = {}
    for i, (_, seq, xyz) in enumerate(destination):
        for j, (_, raw_seq, raw_xyz) in enumerate(source):
            alignment = aligner.align(seq, raw_seq)[0]
            a, b = alignment.indices
            mask = (a >= 0) & (b >= 0)
            a, b = a[mask], b[mask]
            same = np.array([seq[x] == raw_seq[y] for x, y in zip(a, b)])
            a, b = a[same], b[same]
            if len(a) >= .9 * len(seq) and len(a) >= 3:
                pairs[i, j] = raw_xyz[b], xyz[a]
    transforms = [(np.eye(3), np.zeros(3))]  # Renaming-only case.
    for x, y in pairs.values():
        xc, yc = x - x.mean(0), y - y.mean(0)
        if np.linalg.matrix_rank(xc) < 2:
            continue
        u, _, vt = np.linalg.svd(xc.T @ yc)
        fix = np.eye(3); fix[-1, -1] = np.linalg.det(u @ vt)
        rotation = u @ fix @ vt
        transforms.append((rotation, y.mean(0) - x.mean(0) @ rotation))
    ligand_atoms = np.array([[a.pos.x, a.pos.y, a.pos.z] for c in raw for r in c
        if not gemmi.find_tabulated_residue(r.name).is_amino_acid() and not r.is_water()
        for a in r if not a.element.is_hydrogen])
    if not len(ligand_atoms):
        return None, {'status': 'RAW_TARGET_LIGAND_ABSENT'}
    successes = []
    for rotation, shift in transforms:
        costs = np.full((len(destination), len(source)), 1e6)
        for (i, j), (x, y) in pairs.items():
            errors = np.linalg.norm(x @ rotation + shift - y, axis=1)
            if max(errors) <= .1:
                costs[i, j] = float(np.mean(errors))
        ii, jj = linear_sum_assignment(costs)
        if np.any(costs[ii, jj] >= 1e6) or sum(len(pairs[i, j][0]) for i, j in zip(ii, jj)) < 10:
            continue
        if max(cKDTree(ligand_atoms @ rotation + shift).query(ligand_xyz)[0]) > .1:
            continue
        if any(np.allclose(rotation, r, atol=1e-5) and np.allclose(shift, s, atol=1e-4)
               for r, s, _ in successes):
            continue
        successes.append((rotation, shift, {destination[i][0]: source[j][0] for i, j in zip(ii, jj)}))
    if len(successes) != 1:
        return None, {'status': 'AMBIGUOUS_OR_UNCONFIRMED_FRAME', 'valid_transform_n': len(successes)}
    rotation, shift, mapping = successes[0]
    model = raw.clone()
    for c in model:
        for r in c:
            for a in r:
                a.pos = gemmi.Position(*(np.array([a.pos.x, a.pos.y, a.pos.z]) @ rotation + shift))
    return model, dict(status='CONFIRMED', chain_mapping=mapping,
                      rotation=rotation.tolist(), translation=shift.tolist())
