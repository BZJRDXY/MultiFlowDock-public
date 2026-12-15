"""Current-pose local context shared by Dynamic and initialization evaluation."""
import torch


def select_local_residues(batch, state, pocket_res_mask, radius_a):
    atom_res = batch['prot_atom_res_index'].long()
    local = pocket_res_mask.bool().clone()
    for bid in range(state.t.numel()):
        ligand = state.lig_atom_pos[batch['lig_batch'].long() == bid]
        atoms = torch.nonzero(batch['prot_atom_batch'].long() == bid, as_tuple=False).flatten()
        for part in atoms.split(512):
            near = torch.cdist(state.prot_atom_pos[part], ligand).amin(-1) <= radius_a
            local[atom_res[part[near]]] = True
    return local
