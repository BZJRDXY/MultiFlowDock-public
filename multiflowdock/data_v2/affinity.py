"""Task-owned labels and experimental holo geometry; formal PT is read-only."""
import json
import math
from pathlib import Path

import torch

from .contracts import BuildProfile
from .loader import StrictPTV2Loader


def labeled_rows(manifest):
    """Filter absent labels before sampling; never use a placeholder as a target."""
    data = json.loads(Path(manifest).read_text(encoding='utf8'))
    multisource = data.get('schema') == 'terminal_affinity_multisource_labeled_v1'
    if data.get('schema') != 'terminal_affinity_labeled_pt_v1' and not multisource:
        raise ValueError('AFFINITY_MANIFEST_SCHEMA')
    if multisource and (data.get('training_ready') is not True or
            data.get('identity_policy') != 'existing_labels_plus_experimental_exact_pair' or
            data.get('split_scope') != 'all_labeled_training_only' or
            data.get('unknown_assay_policy') != 'retain_flagged'):
        raise ValueError('MULTISOURCE_AFFINITY_CONTRACT_NOT_APPROVED')
    pdb_only = data.get('identity_policy') == 'pdb_id_only'
    if pdb_only and data.get('split_scope') != 'all_labeled_training_only':
        raise ValueError('PDB_ONLY_MANIFEST_REQUIRES_EXPLICIT_ALL_TRAIN_POLICY')
    rows = []
    seen_uids = set()
    for row in data['rows']:
        if row.get('p_value') is None:
            continue
        endpoints = ('Kd', 'Ki', 'IC50') if pdb_only or multisource else ('Kd', 'Ki')
        if row.get('endpoint') not in endpoints or not math.isfinite(float(row['p_value'])):
            raise ValueError('INVALID_AFFINITY_LABEL')
        statuses = (('pdb_id_only', 'experimental_ligand_and_holo_receptor_match') if multisource else
                    ('pdb_id_only',) if pdb_only else
                    ('official_ligand_source_sha256_match', 'official_ligand_isomeric_graph_match'))
        if row.get('identity_status') not in statuses:
            raise ValueError('UNVERIFIED_AFFINITY_IDENTITY')
        if row.get('split') not in ('train', 'validation', 'test'):
            raise ValueError('AFFINITY_SPLIT_MISSING')
        if (pdb_only or multisource) and (row['split'] != 'train' or row.get('type_class_id') != endpoints.index(row['endpoint'])):
            raise ValueError('PDB_ONLY_LABEL_OR_ALL_TRAIN_POLICY_MISMATCH')
        if multisource:
            if row['sample_uid'] in seen_uids:
                raise ValueError('DUPLICATE_MULTISOURCE_AFFINITY_UID')
            seen_uids.add(row['sample_uid'])
            if row.get('identity_status') == 'experimental_ligand_and_holo_receptor_match':
                if row.get('relation') != '=' or not row.get('label_source') or not row.get('source_record') or not row.get('label_provenance'):
                    raise ValueError('NEW_AFFINITY_SOURCE_OR_EXACT_VALUE_MISSING')
                if row.get('assay_context_status') == 'KNOWN_CELLULAR_REQUIRES_REPLACEMENT':
                    raise ValueError('KNOWN_CELLULAR_AFFINITY_LABEL')
        rows.append(row)
    if not rows:
        raise ValueError('NO_VERIFIED_LABELED_SAMPLES')
    if pdb_only or multisource:
        return data, rows
    groups = {}
    for row in rows:
        for key in ('pdb', 'ligand_identity_uid', 'protein_group'):
            group = (key, row[key])
            if group in groups and groups[group] != row['split']:
                raise ValueError('AFFINITY_SPLIT_LEAKAGE:' + str(group))
            groups[group] = row['split']
    return data, rows


def measured_holo_kwargs(sample, device):
    """Use measured endpoints in input atom order, never reachable projections."""
    x, y = sample.inputs, sample.targets
    if y is None:
        raise ValueError('AFFINITY_HOLO_TARGET_REQUIRED')
    def tensor(source, key, dtype=None):
        return torch.as_tensor(source[key], device=device, dtype=dtype)
    ligand = tensor(y, 'target_lig_atom_pos_holo_apo', torch.float32)
    if not tensor(y, 'target_lig_atom_valid', torch.bool).all() or not torch.isfinite(ligand).all():
        raise ValueError('AFFINITY_INCOMPLETE_LIGAND')
    atom = tensor(y, 'target_prot_atom_pos_holo_aligned', torch.float32)
    valid = tensor(y, 'target_prot_atom_valid', torch.bool)
    return terminal_complex_kwargs(x, ligand, atom, valid, device)


def terminal_complex_kwargs(inputs, ligand_pos, protein_atom_pos, protein_atom_valid, device):
    """One interface for measured and docked final complexes in PT input order.

    The supplied protein and ligand must share a coordinate frame and correspond
    to the input atom mapping. No holo labels/coordinates are read here.
    """
    x = inputs
    def tensor(source, key, dtype=None):
        return torch.as_tensor(source[key], device=device, dtype=dtype)
    ligand = torch.as_tensor(ligand_pos, device=device, dtype=torch.float32)
    atom = torch.as_tensor(protein_atom_pos, device=device, dtype=torch.float32)
    valid = torch.as_tensor(protein_atom_valid, device=device, dtype=torch.bool)
    if ligand.shape != (len(x['lig_atom_pos_seed']), 3) or not torch.isfinite(ligand).all():
        raise ValueError('AFFINITY_TERMINAL_LIGAND_SHAPE_OR_COORDINATES')
    res_index = tensor(x, 'prot_atom_res_index', torch.long)
    nres = len(x['prot_res_pos'])
    if atom.shape != (res_index.numel(), 3) or valid.shape != (res_index.numel(),):
        raise ValueError('AFFINITY_PROTEIN_MAPPING_SHAPE')
    if not torch.isfinite(atom[valid]).all() or (res_index < 0).any() or (res_index >= nres).any():
        raise ValueError('AFFINITY_PROTEIN_MAPPING_INVALID')
    ca = torch.tensor([str(n).strip() == 'CA' for n in x['prot_atom_name']], device=device) & valid
    if res_index[ca].unique().numel() != int(ca.sum()):
        raise ValueError('AFFINITY_DUPLICATE_CA')
    res_valid = torch.zeros(nres, dtype=torch.bool, device=device)
    res_valid[res_index[ca]] = True
    if not res_valid.any():
        raise ValueError('AFFINITY_NO_OBSERVED_CA')
    res_pos = torch.zeros((nres, 3), device=device)
    res_pos[res_index[ca]] = atom[ca]
    # Observed sidechain atoms without CA cannot enter residue-indexed geometry.
    valid = valid & res_valid[res_index]
    atom = torch.where(valid[:, None], atom, torch.zeros_like(atom))
    out = dict(candidate_lig_pos=ligand, candidate_res_pos=res_pos, candidate_res_valid=res_valid,
        atom_batch=torch.zeros(len(ligand), dtype=torch.long, device=device),
        res_batch=torch.zeros(nres, dtype=torch.long, device=device),
        candidate_prot_atom_pos=atom, prot_atom_res_index=res_index,
        prot_atom_batch=torch.zeros(len(atom), dtype=torch.long, device=device), prot_atom_valid=valid)
    for key in ('prot_atom_feat', 'prot_atom_is_sidechain', 'prot_atom_is_backbone',
                'lig_atom_pos_seed', 'lig_bond_edge_index', 'lig_bond_edge_attr',
                'lig_partial_charge', 'lig_is_hbond_donor', 'lig_is_hbond_acceptor',
                'lig_is_aromatic', 'lig_is_hydrophobe'):
        out[key] = tensor(x, key)
    out['torsion_dihedral_quads'] = tensor(x, 'torsion_v2_dihedral_quads', torch.long)
    return out


def measured_holo_batch_kwargs(samples, device):
    """Pack measured terminal geometry with disjoint ligand/residue indices.

    Static collation consumes INPUT_ONLY samples separately; these targets must
    never enter that collation. Coordinates are not shifted or padded.
    """
    if not samples:
        raise ValueError('EMPTY_AFFINITY_BATCH')
    parts = []
    ligand_offset = residue_offset = 0
    for batch_id, sample in enumerate(samples):
        part = measured_holo_kwargs(sample, device)
        part['atom_batch'].fill_(batch_id)
        part['res_batch'].fill_(batch_id)
        part['prot_atom_batch'].fill_(batch_id)
        part['prot_atom_res_index'] = part['prot_atom_res_index'] + residue_offset
        for key in ('lig_bond_edge_index', 'torsion_dihedral_quads'):
            part[key] = torch.where(part[key] >= 0, part[key] + ligand_offset, part[key])
        ligand_offset += len(part['candidate_lig_pos'])
        residue_offset += len(part['candidate_res_pos'])
        parts.append(part)
    return {key: torch.cat([p[key] for p in parts], dim=1 if key == 'lig_bond_edge_index' else 0)
            for key in parts[0]}


class AffinityPTDataset:
    def __init__(self, rows):
        self.rows = list(rows)
        self.loaders = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        root = row['pt_root']
        if root not in self.loaders:
            self.loaders[root] = (
                StrictPTV2Loader(root, profile=BuildProfile.INPUT_ONLY),
                StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING))
        input_sample = self.loaders[root][0].load_index(row['pt_index'])
        full_sample = self.loaders[root][1].load_index(row['pt_index'])
        if input_sample.targets is not None:
            raise ValueError('AFFINITY_STATIC_TARGET_LEAK')
        for sample in (input_sample, full_sample):
            if sample.meta['sample_uid'] != row['sample_uid'] or sample.inputs['ligand_identity_uid'] != row['ligand_identity_uid']:
                raise ValueError('AFFINITY_MANIFEST_PT_IDENTITY_CHANGED')
        return row, input_sample, full_sample
