"""Post-forward center supervision in the existing Dynamic apo-start frame."""
import torch
import torch.nn.functional as F

from multiflowdock.dynamic_v2.state import build_true_pocket_training_mask
from multiflowdock.models.static_center import center_from_logits


def static_center_loss(logits, inputs, targets):
    # An incomplete ligand is not a reliable definition of the target pocket.
    if not targets['target_lig_atom_valid'].bool().all():
        raise ValueError('CENTER_INCOMPLETE_LIGAND_TARGET')
    truth = build_true_pocket_training_mask(inputs, targets)
    batch_n = int(inputs['lig_ptr'].numel() - 1)
    res_batch = inputs['res_batch'].long()
    positions = inputs['prot_res_pos'].float()
    predicted = center_from_logits(logits, positions, res_batch, batch_n)
    atom_res = inputs['prot_atom_res_index'].long()
    atom_valid = targets['target_prot_atom_valid'].bool()
    atom_count = torch.bincount(atom_res, minlength=positions.shape[0])
    valid_count = torch.bincount(atom_res[atom_valid], minlength=positions.shape[0])
    # An observed contact proves positive. A partial/nonmapped residue cannot
    # safely be labelled negative; omit it from auxiliary weight supervision.
    known = truth | ((atom_count > 0) & (atom_count == valid_count))
    reference, support = [], []
    for bid in range(batch_n):
        positive = (res_batch == bid) & truth
        if not positive.any():
            raise ValueError(f'CENTER_EMPTY_TARGET:{bid}')
        reference.append(positions[positive].mean(0))
        valid = (res_batch == bid) & known
        log_weight = logits[valid].float().log_softmax(0)
        support.append(-log_weight[truth[valid]].mean())
    reference = torch.stack(reference)
    error = (predicted - reference).norm(dim=-1)
    # Radial robust loss: unlike coordinatewise Huber, invariant to rotation.
    coordinate = F.huber_loss(error, torch.zeros_like(error), delta=1., reduction='mean')
    return {'loss_center': coordinate, 'loss_support': torch.stack(support).mean(),
            'center_error_a': error.detach().mean(), 'predicted_center': predicted,
            'reference_center': reference, 'known_residue_n': int(known.sum()),
            'positive_residue_n': int(truth.sum())}
