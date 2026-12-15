"""Deposited-sequence retrieval and site evidence shared by PB308 and PDBbind363."""
from __future__ import annotations
import re
import gemmi
from scipy.spatial import cKDTree


def entity_queries(path, target, holo, *, issues=None):
    issues = issues if issues is not None else []
    block = gemmi.cif.read(str(path)).sole_block()
    actual = str(block.find_value('_entry.id') or block.name).strip("'\"").lower()
    if actual != target.lower():
        raise ValueError(f'ENTITY_ENTRY_ID_MISMATCH:{actual}:{target}')
    sequences = {gemmi.cif.as_string(r[0]): re.sub(r'\s+', '', gemmi.cif.as_string(r[1])) for r in
                 block.find(['_entity_poly.entity_id', '_entity_poly.pdbx_seq_one_letter_code_can'])}
    # Prepared PDB files and deposited mmCIF files are allowed to use
    # different chain namespaces.  ``label_asym_id`` is the stable mmCIF
    # instance identifier while ``auth_asym_id`` is the depositor's name;
    # either one may be present in a prepared input.  Build both maps and
    # never silently choose between non-equivalent entities.
    mapping = {}
    atom_rows = block.find([
        '_atom_site.label_asym_id',
        '_atom_site.auth_asym_id',
        '_atom_site.label_entity_id',
    ])
    if not len(atom_rows):
        # A small number of legacy CIFs lack one of the namespace columns.
        # Retain the old author-chain path rather than turning a recoverable
        # metadata omission into a parser failure.
        atom_rows = [(None, r[0], r[1]) for r in block.find([
            '_atom_site.auth_asym_id', '_atom_site.label_entity_id'])]
        if not atom_rows:
            atom_rows = ((r[0], None, r[1]) for r in block.find([
                '_atom_site.label_asym_id', '_atom_site.label_entity_id']))
    for r in atom_rows:
        label = gemmi.cif.as_string(r[0]) if r[0] is not None else ''
        auth = gemmi.cif.as_string(r[1]) if r[1] is not None else ''
        entity = gemmi.cif.as_string(r[2])
        if entity not in sequences:
            continue
        for chain_name in {label, auth} - {'', '?', '.'}:
            mapping.setdefault(chain_name, set()).add(entity)
    tree = cKDTree(holo['ligand_xyz'])
    result = []
    for chain, residues in holo['chains'].items():
        if not any(r['atoms'] and min(tree.query(list(r['atoms'].values()))[0]) <= 6 for r in residues):
            continue
        from Bio.Align import PairwiseAligner
        from .experimental_apo_validation import _sequence
        observed = _sequence(residues)
        aligner = PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                                  open_gap_score=-3, extend_gap_score=-.5)
        direct_entities = set(mapping.get(chain, set()))
        # If direct label/auth lookup is unavailable, use the already existing
        # observed-sequence sanity check to recover the canonical entity.  This
        # is retrieval assistance only; physical chain-instance ambiguity is
        # retained in the emitted metadata.
        candidate_entities = direct_entities or set(sequences)
        plausible = []
        for entity in sorted(candidate_entities):
            seq = sequences[entity]
            if not re.fullmatch('[ACDEFGHIKLMNPQRSTVWYXBZUO]+', seq) or len(seq) < 25:
                if entity in direct_entities:
                    issues.append(f'ENTITY_SEQUENCE_UNSUPPORTED:{target}:{entity}:length={len(seq)}')
                continue
            alignment = aligner.align(observed, seq)[0]
            pairs = [(i,j) for (a,b),(c,d) in zip(*alignment.aligned)
                     for i,j in zip(range(a,b),range(c,d))]
            identical = sum(observed[i] == seq[j] for i,j in pairs)
            if observed and identical / len(observed) >= .95:
                plausible.append((entity, seq))
        if not plausible:
            reason = 'CONTACT_CHAIN_ENTITY_AMBIGUOUS' if direct_entities else 'NO_CONTACT_ENTITY_MATCH'
            issues.append(f'{reason}:{target}:{chain}:{sorted(direct_entities)}')
            continue
        ambiguous = len(plausible) > 1
        if ambiguous:
            issues.append(f'CONTACT_CHAIN_ENTITY_AMBIGUOUS:{target}:{chain}:{[e for e, _ in plausible]}')
        for entity, seq in plausible:
            result.append(dict(chain=chain, entity_id=entity,
                               entity_ids=[e for e, _ in plausible],
                               chain_instance_ambiguous=ambiguous,
                               mapping_source=('label_or_auth_chain' if direct_entities
                                               else 'observed_sequence_fallback'),
                               sequence=seq, observed_length=len(observed),
                               full_length=len(seq)))
    if not result:
        raise ValueError(f'NO_CONTACT_ENTITY_QUERY:{target}')
    return result


def paged_search(sequence, search, *, budget=60, identity=.95, exclude=()):
    pages, hits, start = [], [], 0
    seen = {entry.lower() for entry in exclude}
    while len(hits) < budget:
        size = min(20, budget-len(hits))
        page = search(sequence, size, start=start, identity=identity)
        pages.append(page)
        current = page.get('result_set', [])
        for hit in current:
            identifier = hit['identifier'].lower()
            if identifier not in seen:
                seen.add(identifier)
                hits.append(hit)
        start += len(current)
        if not current or start >= page.get('total_count', start):
            break
    return dict(pages=pages, result_set=hits, total_count=pages[0].get('total_count',0))


def paged_entity_search(sequence, search, *, budget=100, identity=.95, exclude=()):
    """Preserve matched entities; budget counts unique new experimental entries."""
    excluded = {x.lower() for x in exclude}
    entries, pages, start = {}, [], 0
    while len(entries) < budget:
        page = search(sequence, 100, start=start, identity=identity,
                      return_type='polymer_entity')
        pages.append(page)
        hits = page.get('result_set', [])
        for hit in hits:
            entry, entity = hit['identifier'].lower().rsplit('_', 1)
            if entry in excluded:
                continue
            if entry not in entries and len(entries) >= budget:
                continue
            entries.setdefault(entry, set()).add(entity)
        start += len(hits)
        if not hits or start >= page.get('total_count', start):
            break
    return dict(pages=pages, total_count=pages[0].get('total_count', 0),
                result_set=[dict(identifier=e, entity_ids=sorted(ids))
                            for e, ids in entries.items()])


def component_overlap(atoms, ligand_xyz, receptor_label):
    """Geometry evidence, NOT an automatic chemical-role or assembly verdict."""
    import numpy as np
    groups = {}
    for atom in atoms:
        if atom['element'].upper() in {'H','D'} or atom['comp_id'] in {'HOH','WAT','DOD'}:
            continue
        if atom['is_polymer'] and atom['label_chain'] == receptor_label:
            continue
        key = (atom['label_chain'], atom['auth_chain'], atom['auth_seq_id'],
               atom.get('ins_code', ''), atom['comp_id'])
        groups.setdefault(key, []).append(atom)
    tree = cKDTree(ligand_xyz)
    evidence = []
    for key, group in groups.items():
        xyz = np.array([[a[k] for k in ('x','y','z')] for a in group], dtype=float)
        dist = tree.query(xyz)[0]
        if min(dist) > 4:
            continue
        covered = cKDTree(xyz).query(ligand_xyz)[0]
        evidence.append(dict(residue_key=key, is_polymer=group[0]['is_polymer'],
            heavy_atom_n=len(group), min_distance_a=float(min(dist)),
            close_atom_n_1p5a=int((dist < 1.5).sum()),
            target_close_atom_n_1p5a=int((covered < 1.5).sum()),
            substantial_overlap=bool((dist < 1.5).sum() >= 3 and (covered < 1.5).sum() >= 3)))
    return evidence
