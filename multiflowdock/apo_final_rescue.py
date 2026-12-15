"""Focused final rescue: native assembly correspondence, not rigid pose equality.

No chain is independently moved in an exported structure.  Per-chain fits are
used only to establish correspondence and inspect the corresponding native site.
Non-identity assembly operations are deliberately left unresolved here.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product, combinations
import math
import numpy as np
from scipy.spatial import cKDTree

REVIEW_METHOD = 'official_site_native_assembly_v2'


def rescue_priority(row):
    """Spend the final budget on identifiable rule defects before real occupants."""
    component = row.get('component_screen') or {}
    mapping = row.get('contact_chain_mapping') or {}
    categories = {k for k,v in component.get('nearby_component_categories',{}).items() if v}
    if mapping.get('status') != 'COMPLETE':
        return 0
    if not component.get('nearby_component_ids'):
        return 1
    if categories.issubset({'COMMON_CRYSTALLIZATION_ADDITIVE_OR_BUFFER',
                            'METAL_OR_SIMPLE_ION_COFACTOR_REVIEW'}):
        return 2
    return 3


def uniprot_candidates(target, contact_chains, excluded, *, limit=8, get_json=None,
                       tolerate_accession_errors=False):
    """Independent SIFTS/UniProt discovery; hits are NOT apo annotations.

    Reuse AHoJ's protein-identity lookup idea, without claiming to run AHoJ.
    All returned entries still undergo our experimental/site checks.
    """
    import json
    from urllib.request import urlopen
    if get_json is None:
        def get_json(url):
            import time
            for attempt in range(2):
                try:
                    with urlopen(url,timeout=25) as response:
                        return json.load(response)
                except (OSError, ValueError):
                    if attempt:
                        raise
                    time.sleep(.5)
    base = 'https://www.ebi.ac.uk/pdbe/api/mappings/'
    mapping_issues = []
    try:
        mapping = get_json(base+'uniprot/'+target)
    except OSError as exc:
        if not tolerate_accession_errors or getattr(exc, 'code', None) != 404:
            raise
        mapping = {}
        mapping_issues.append('PDBe_TARGET_MAPPING_404')
        # An alternative identity source, NOT a sequence search or apo label.
        rcsb = 'https://data.rcsb.org/rest/v1/core/'
        try:
            entry = get_json(rcsb+'entry/'+target)
            for entity in entry.get('rcsb_entry_container_identifiers',{}).get('polymer_entity_ids',[]):
                data = get_json(rcsb+'polymer_entity/'+target+'/'+str(entity))
                ids = data.get('rcsb_polymer_entity_container_identifiers',{})
                if not set(ids.get('auth_asym_ids',[]) + ids.get('asym_ids',[])).intersection(contact_chains):
                    continue
                for ref in ids.get('reference_sequence_identifiers') or []:
                    if ref.get('database_name') == 'UniProt' and ref.get('database_accession'):
                        mapping.setdefault(target,{}).setdefault('UniProt',{})[ref['database_accession']] = {
                            'mappings':[{'chain_id':c} for c in contact_chains.intersection(
                                set(ids.get('auth_asym_ids',[]) + ids.get('asym_ids',[])))]}
        except (OSError, ValueError) as fallback_error:
            mapping_issues.append(f'RCSB_IDENTITY_LOOKUP:{type(fallback_error).__name__}:{fallback_error}')
    accessions = []
    for accession,record in mapping.get(target,{}).get('UniProt',{}).items():
        if any(m.get('chain_id') in contact_chains or m.get('struct_asym_id') in contact_chains
               for m in record.get('mappings',[])):
            accessions.append(accession)
    lists, records = [], []
    for accession in sorted(accessions):
        try:
            response = get_json(base+'best_structures/'+accession)
        except (OSError, ValueError) as exc:
            if not tolerate_accession_errors:
                raise
            records.append(dict(uniprot=accession, error=f'{type(exc).__name__}:{exc}'))
            continue
        hits = response.get(accession,[])
        records.append(dict(uniprot=accession,hits=hits))
        lists.append(hits)
    seen, result = set(excluded)|{target}, []
    for i in range(max(map(len,lists),default=0)):
        for hits in lists:
            if i >= len(hits):
                continue
            pdb = str(hits[i].get('pdb_id','')).lower()
            if pdb and pdb not in seen:
                seen.add(pdb)
                result.append(pdb)
                if len(result) == limit:
                    return result, dict(source='PDBe_SIFTS_UniProt',mapping=mapping,queries=records,
                                        mapping_issues=mapping_issues)
    if not accessions:
        mapping_issues.append('NO_CONTACT_UNIPROT_MAPPING')
    return result, dict(source='PDBe_SIFTS_UniProt',mapping=mapping,queries=records,
                        mapping_issues=mapping_issues)


def identity_assemblies(entry):
    """Only deposited author/software assemblies already present in the ASU."""
    identity = set()
    for op in entry.get('assembly_operators', []):
        try:
            matrix = np.array([[float(op[f'matrix[{i}][{j}]']) for j in (1,2,3)]
                               for i in (1,2,3)])
            vector = np.array([float(op[f'vector[{i}]']) for i in (1,2,3)])
        except (KeyError, ValueError):
            continue
        if np.allclose(matrix, np.eye(3), atol=1e-7) and np.allclose(vector, 0, atol=1e-7):
            identity.add(op['id'])
    assemblies = {}
    definitions = {x['id']: x for x in entry.get('assemblies', [])}
    groups = defaultdict(list)
    for row in entry.get('assembly_generators', []):
        groups[row['assembly_id']].append(row)
    for aid, generators in groups.items():
        if 'defined' not in definitions.get(aid, {}).get('details', ''):
            continue
        # No partial interpretation of products/ranges or missing operations.
        if not all(g['oper_expression'].strip('()') in identity for g in generators):
            continue
        assemblies[aid] = set().union(*(set(g['asym_id_list'].split(',')) for g in generators))
    return assemblies


def _matched_pocket(row, holo, apo):
    hl = {tuple(r['key']):r for r in holo}
    al = {tuple(r['key']):r for r in apo}
    pairs = []
    for p in row['comparison'].get('pocket_residue_mapping', []):
        h, a = hl.get(tuple(p['holo_key'])), al.get(tuple(p['apo_key'] or []))
        if h and a and h['name'] == a['name'] and 'CA' in h['atoms'] and 'CA' in a['atoms']:
            pairs.append((h,a))
    return pairs


def interface_support(left, right):
    """Corresponding residue contacts, not separately superposed coordinates.

    At least three conserved residue-pair contacts (heavy atoms <=5 A) are a
    conservative positive witness of the same local subunit interface. They
    are not a universal assembly identity test or a threshold for apo motion.
    """
    retained, changes = 0, []
    for h1,a1 in left:
        for h2,a2 in right:
            dh = min(cKDTree(list(h1['atoms'].values())).query(list(h2['atoms'].values()))[0])
            da = min(cKDTree(list(a1['atoms'].values())).query(list(a2['atoms'].values()))[0])
            if dh <= 5 and da <= 5:
                retained += 1
            changes.append((np.linalg.norm(np.subtract(h1['atoms']['CA'],h2['atoms']['CA']))
                            - np.linalg.norm(np.subtract(a1['atoms']['CA'],a2['atoms']['CA'])))**2)
    return retained, float(np.mean(changes)) if changes else math.inf


def rescue_native_mapping(rows, holo_chains, apo_chains, entry):
    assemblies = identity_assemblies(entry)
    pairs = {(r['selected_holo_author_chain_id'],r['apo_label_chain_id']):r for r in rows}
    contacts = sorted({h for h,a in pairs})
    matched_cache, interface_cache = {}, {}
    for row in rows:
        if (row.get('contact_chain_mapping') or {}).get('status') == 'COMPLETE':
            continue
        if (len(contacts) == 1 and row['sequence_pocket_eligible']
                and not row['comparison'].get('pocket_alignment_ambiguous', True)
                and row['comparison'].get('mapped_pocket_occupancy')):
            row['contact_chain_mapping'] = dict(status='COMPLETE',reason=None,
                scope='single_chain_mapped_native_pocket_without_ligand_transfer',
                chain_mapping={row['selected_holo_author_chain_id']:row['apo_label_chain_id']},
                correspondence_basis='unambiguous_sequence_and_complete_mapped_pocket',
                mapped_site_only=True)
            continue
        if not 2 <= len(contacts) <= 4:
            continue
        anchor_h,anchor_a = row['selected_holo_author_chain_id'],row['apo_label_chain_id']
        options = []
        for h in contacts:
            options.append([a for a in apo_chains if (h,a) in pairs
                and ((h == anchor_h) == (a == anchor_a))
                and pairs[h,a]['sequence_pocket_eligible']
                and not pairs[h,a]['comparison'].get('pocket_alignment_ambiguous', True)
                and pairs[h,a]['comparison'].get('pocket_transform')
                and pairs[h,a]['comparison'].get('pocket_ca_alignment_rmsd_a', math.inf) <= 2])
        if math.prod(map(len, options)) > 512:
            row['native_mapping_issue'] = 'MAPPING_COMBINATIONS_OVER_512'
            continue
        valid = []
        for chosen in product(*options):
            if len(set(chosen)) != len(chosen):
                continue
            aids = sorted(k for k,v in assemblies.items() if set(chosen).issubset(v))
            if not aids:
                continue
            mapping = dict(zip(contacts,chosen))
            for h,a in mapping.items():
                if (h,a) not in matched_cache:
                    matched_cache[h,a] = _matched_pocket(pairs[h,a],holo_chains[h],apo_chains[a])
            edges, distances = [], []
            for h1,h2 in combinations(contacts,2):
                key = (h1,mapping[h1],h2,mapping[h2])
                if key not in interface_cache:
                    interface_cache[key] = interface_support(matched_cache[h1,mapping[h1]],matched_cache[h2,mapping[h2]])
                n, distance = interface_cache[key]
                if n >= 3:
                    edges.append((h1,h2,n))
                distances.append(distance)
            reached = {anchor_h}
            for _ in contacts:
                for h1,h2,n in edges:
                    if h1 in reached or h2 in reached:
                        reached.update([h1,h2])
            if len(reached) != len(contacts):
                continue
            valid.append((float(np.mean(distances)), mapping, aids, edges))
        valid.sort(key=lambda x:(x[0], sorted(x[1].items())))
        if not valid:
            continue
        if len(valid)>1 and abs(valid[0][0]-valid[1][0]) < 1e-6:
            row['native_mapping_issue'] = 'AMBIGUOUS_NATIVE_INTERFACE_MAPPING'
            continue
        score,mapping,aids,edges = valid[0]
        row['contact_chain_mapping'] = dict(status='COMPLETE', reason=None,
            scope='deposited_identity_assembly_contact_subcomplex', chain_mapping=mapping,
            assembly_ids=aids, conserved_interface_contacts=edges,
            interface_distance_change_rms_a=math.sqrt(score),
            transform=row['comparison']['pocket_transform'],
            correspondence_basis='sequence_pocket_plus_deposited_assembly_plus_native_interface',
            limitation='Conservative interface witness; not exhaustive symmetry assembly enumeration')


def _reference_components(holo):
    if '_reference_component_cache' in holo:
        return holo['_reference_component_cache']
    import gemmi
    from multiflowdock.experimental_apo_validation import read_coordinate_structure
    structure = read_coordinate_structure(holo['protein_path'])
    model = structure[holo.get('model_index',1)-1]
    if holo.get('raw_reference_path'):
        raw = read_coordinate_structure(holo['raw_reference_path'])[0]
        def ca_positions(m):
            return {(c.name,r.seqid.num,r.seqid.icode,r.name): np.array([a.pos.x,a.pos.y,a.pos.z])
                    for c in m for r in c for a in r if a.name == 'CA' and a.element.name == 'C'}
        original, deposited = ca_positions(model), ca_positions(raw)
        common = set(original).intersection(deposited)
        # Both the receptor frame and the exact target coordinates must agree.
        raw_xyz = [np.array([a.pos.x,a.pos.y,a.pos.z]) for c in raw for r in c
                   if not gemmi.find_tabulated_residue(r.name).is_amino_acid()
                   for a in r if not a.element.is_hydrogen]
        if (len(common) >= 10 and len(common) >= .9*len(original) and raw_xyz
                and max(np.linalg.norm(original[k]-deposited[k]) for k in common) <= .1
                and max(cKDTree(raw_xyz).query(holo['ligand_xyz'])[0]) <= .1):
            model = raw
        else:
            repaired = None
            if holo.get('repair_reference_frame'):
                from multiflowdock.apo_reference_frame import align_raw_reference
                repaired, evidence = align_raw_reference(model, raw, holo['ligand_xyz'])
                holo['reference_frame_resolution'] = evidence
            if repaired is not None:
                model = repaired
            else:
                holo.setdefault('reference_context_issues', []).append('RAW_REFERENCE_FRAME_NOT_CONFIRMED')
    result = []
    target_tree = cKDTree(holo['ligand_xyz'])
    target_ccds = {r.name for c in model for r in c if not gemmi.find_tabulated_residue(r.name).is_amino_acid()
                   and any(target_tree.query([a.pos.x,a.pos.y,a.pos.z])[0] < .1 for a in r if not a.element.is_hydrogen)}
    for chain in model:
        for res in chain:
            info = gemmi.find_tabulated_residue(res.name)
            if info.is_amino_acid() or info.is_nucleic_acid() or res.is_water() or res.name in target_ccds:
                continue
            atoms = {a.name:np.array([a.pos.x,a.pos.y,a.pos.z]) for a in res if not a.element.is_hydrogen}
            # Never treat the actual target (or an overlapping copy) as context.
            if len(atoms)<3 or min(target_tree.query(list(atoms.values()))[0]) < 1.5:
                continue
            result.append((res.name,chain.name,str(res.seqid),atoms,
                           {a.name:a.element.name.upper() for a in res if not a.element.is_hydrogen}))
    holo['_reference_component_cache'] = result
    return result


def reference_context_matches(atoms, reference, transforms):
    """Same CCD + same heavy-element counts + <=1 A atom matching in local frame.

    This demonstrates a coexisting reference component, not biological necessity.
    Unlike a CCD whitelist it cannot excuse a competing ligand absent from holo.
    """
    from scipy.optimize import linear_sum_assignment
    from collections import Counter
    groups, elements = defaultdict(dict), defaultdict(dict)
    for atom in atoms:
        if not atom['is_polymer'] and atom['element'].upper() not in {'H','D'}:
            key = (atom['label_chain'],atom['auth_chain'],atom['auth_seq_id'],atom['ins_code'],atom['comp_id'])
            groups[key][atom['atom_name']] = np.array([float(atom[k]) for k in ('x','y','z')])
            elements[key][atom['atom_name']] = atom['element'].upper()
    matches = {}
    for key, aa in groups.items():
        if len(aa)<3:
            continue
        for ccd,chain,seq,ha,he in reference:
            if ccd != key[-1] or Counter(he.values()) != Counter(elements[key].values()):
                continue
            names, apo_names = sorted(ha), sorted(aa)
            for transform in transforms:
                moved = (np.array([ha[n] for n in names])-transform['source_center']) @ np.array(transform['rotation'])+transform['destination_center']
                distances = np.linalg.norm(moved[:,None,:]-np.array([aa[n] for n in apo_names])[None,:,:],axis=2)
                for i,n in enumerate(names):
                    for j,a in enumerate(apo_names):
                        if he[n] != elements[key][a]:
                            distances[i,j] = 1e6
                ii,jj = linear_sum_assignment(distances)
                rmsd = float(np.sqrt(np.mean(distances[ii,jj]**2)))
                if max(distances[ii,jj]) <= 1:
                    matches[key] = dict(reference_ccd=ccd, reference_chain=chain,
                                        reference_residue=seq, local_frame_rmsd_a=rmsd,
                                        max_atom_distance_a=float(max(distances[ii,jj])),
                                        matching='same_CCD_element_assignment_without_component_fit')
    return matches


def refresh_site_screen(rows, atoms, holo):
    """Remove proven receptor/context hits only; retain raw overlap evidence."""
    from multiflowdock.experimental_apo_selection import classify_nearby_components, apply_site_occupancy_evidence
    from multiflowdock.apo_retrieval import component_overlap
    reference = _reference_components(holo)
    pair_rows = {(r['selected_holo_author_chain_id'],r['apo_label_chain_id']):r for r in rows}
    for row in rows:
        row['review_method'] = REVIEW_METHOD
        mapping = (row.get('contact_chain_mapping') or {}).get('chain_mapping', {})
        if not mapping or row['contact_chain_mapping']['status'] != 'COMPLETE':
            continue
        if row['contact_chain_mapping'].get('mapped_site_only'):
            pocket_keys = {tuple(p['apo_key']) for p in row['comparison']['pocket_residue_mapping'] if p.get('apo_key')}
            points = [[float(a[k]) for k in ('x','y','z')] for a in atoms
                      if (a['label_chain'],a['auth_chain'],a['auth_seq_id'],a['ins_code']) in pocket_keys
                      and a['is_protein'] and a['element'].upper() not in {'H','D'}]
            if not points:
                row['contact_chain_mapping'].update(status='UNRESOLVED',reason='NO_NATIVE_POCKET_ATOMS')
                continue
            tree = cKDTree(points)
            hits,neighbors = {},set()
            for a in atoms:
                if a['element'].upper() in {'H','D'} or a['comp_id'] in {'HOH','DOD','WAT'}:
                    continue
                if a['is_polymer'] and a['label_chain'] in mapping.values():
                    continue
                distance = float(tree.query([float(a[k]) for k in ('x','y','z')])[0])
                if distance > 4:
                    continue
                key=(a['label_chain'],a['auth_chain'],a['auth_seq_id'],a['ins_code'],a['comp_id'])
                if a['is_polymer']:
                    neighbors.add((key[0],key[1],key[-1]))
                else:
                    hits[key]=dict(residue_key=list(key),min_distance_a=distance)
            screen=classify_nearby_components(dict(
                occupancy_status='NEARBY_NONWATER_FOUND' if hits else 'NONE_NEAR_TRANSFERRED_LIGAND',
                nearby_nonwater_nonpolymer=list(hits.values())))
            screen.update(occupancy_screen_status='MAPPED_NATIVE_POCKET_SCREEN',
                          substantial_overlap=False,ligand_overlap_evaluated=False,
                          review_reasons=['MAPPED_POCKET_NEIGHBOR'] if hits or neighbors else [])
            row['component_screen']=apply_site_occupancy_evidence(screen,other_polymer_neighbors=neighbors)
            row['unmapped_polymer_neighbors']=sorted(neighbors)
            continue
        transforms = [pair_rows[h,a]['comparison'].get('pocket_transform') for h,a in mapping.items()]
        if not all(transforms):
            continue
        context = reference_context_matches(atoms,reference,transforms)
        all_hits, neighbors, overlaps = {}, set(), []
        # Union screens from every matched contact chain. A good anchor alone
        # must not conceal a bound ligand on an independently moving subunit.
        for transform in transforms:
            xyz = (np.asarray(holo['ligand_xyz'])-transform['source_center']) @ np.asarray(transform['rotation'])+transform['destination_center']
            for hit in component_overlap(atoms,xyz,None):
                key = tuple(hit['residue_key'])
                if hit['is_polymer'] and key[0] in mapping.values():
                    continue
                if not hit['is_polymer'] and key in context:
                    continue
                overlaps.append(hit)
                if hit['is_polymer']:
                    neighbors.add((key[0],key[1],key[-1]))
                else:
                    all_hits[key] = dict(residue_key=list(key),min_distance_a=hit['min_distance_a'])
        comp = dict(occupancy_status='NEARBY_NONWATER_FOUND' if all_hits else 'NONE_NEAR_TRANSFERRED_LIGAND',
                    nearby_nonwater_nonpolymer=list(all_hits.values()))
        screen = classify_nearby_components(comp)
        screen['substantial_overlap'] = any(h['substantial_overlap'] for h in overlaps)
        screen['reference_coexisting_components'] = [dict(residue_key=list(k),**v) for k,v in context.items()]
        screen['review_reasons'] = ((['NONPOLYMER_NEAR_SITE'] if all_hits else [])
                                   + (['OTHER_POLYMER_NEAR_SITE'] if neighbors else [])
                                   + (['SUBSTANTIAL_GEOMETRIC_OVERLAP'] if screen['substantial_overlap'] else []))
        row['component_screen'] = apply_site_occupancy_evidence(screen,overlap_evidence=overlaps,other_polymer_neighbors=neighbors)
        row['unmapped_polymer_neighbors'] = sorted(neighbors)
        row['effective_component_overlap_evidence'] = overlaps
