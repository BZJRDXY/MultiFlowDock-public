"""Strict parent migration and INPUT-only topology packing for SC53."""
from __future__ import annotations

import torch

from multiflowdock.models.static_sc53 import SC53Trunk, ARCHITECTURE_ID


def migrate_parent(parent):
    model = SC53Trunk.from_parent(parent)
    old, new = parent.state_dict(), model.state_dict()
    retired = {k for k in old if k.startswith('center_head.transitions.1.')}
    added = set(new)-set(old)
    if len(retired) != 6 or set(old)-set(new) != retired:
        raise ValueError('SC53_UNEXPECTED_RETIRED_PARENT_KEYS')
    if not all(k.startswith(('site_score.','site_membership.')) or
               k in ('sc53_gamma_chain','sc53_gamma_peptide') for k in added):
        raise ValueError('SC53_UNEXPECTED_NEW_KEYS')
    for key in set(old)-retired:
        if old[key].shape != new[key].shape or not torch.equal(old[key],new[key]):
            raise ValueError('SC53_PARENT_REUSE_NOT_EXACT:'+key)
    report = dict(architecture_id=ARCHITECTURE_ID,
        original_parameters=sum(p.numel() for p in parent.parameters()),
        new_parameters=sum(p.numel() for p in model.parameters()),
        inherited_parameter_elements=sum(p.numel() for name,p in parent.named_parameters() if name not in retired),
        parameter_tensor_n=len(list(model.parameters())),
        retired_keys=sorted(retired),new_keys=sorted(added),
        parent_reused_exact=True,optimizer='fresh_AdamW_not_exact_resume')
    if report['original_parameters'] == 53367765 and report['new_parameters'] != 53332426:
        raise ValueError('SC53_PARAMETER_BUDGET_MISMATCH')
    return model,report


def topology_kwargs(sample_inputs, forward_kwargs):
    pos = forward_kwargs['prot_res_pos']
    raw_pos = sample_inputs['prot_res_pos'].to(pos)
    raw_feat = sample_inputs['prot_res_feat'].to(forward_kwargs['prot_res_feat'])
    if (not torch.equal(pos,raw_pos) or
            not torch.equal(raw_feat,forward_kwargs['prot_res_feat'])):
        raise ValueError('SC53_INPUT_PACKING_IDENTITY_MISMATCH')
    chains = sample_inputs['prot_res_chain']
    chains = chains.tolist() if hasattr(chains,'tolist') else list(chains)
    if len(chains) != len(pos):
        raise ValueError('SC53_CHAIN_PACKING_LENGTH')
    names = {str(c):i for i,c in enumerate(sorted(set(map(str,chains))))}
    chain_index = torch.tensor([names[str(c)] for c in chains],device=pos.device,dtype=torch.long)
    peptide = sample_inputs['prot_peptide_res_pair_index'].to(device=pos.device,dtype=torch.long)
    if peptide.ndim != 2 or peptide.shape[0] != 2:
        raise ValueError('SC53_PEPTIDE_PACKING_SHAPE')
    return dict(sc53_chain_index=chain_index,sc53_peptide_edge_index=peptide)


def make_optimizer(model):
    groups={}
    for name,p in model.named_parameters():
        group='new' if name.startswith(('site_score.','site_membership.')) else 'center' if name.startswith('center_head.') else 'shared'
        decay=p.ndim>1 and not name.endswith('.bias')
        groups.setdefault((group,decay),[]).append(p)
    learning_rates=dict(new=1e-4,center=3e-5,shared=1e-5)
    return torch.optim.AdamW([dict(params=parameters,lr=learning_rates[name],base_lr=learning_rates[name],
        weight_decay=.01 if decay else 0.,group_name=name) for (name,decay),parameters in sorted(groups.items())],
        betas=(.9,.999),eps=1e-8)


def phase_for_epoch(epoch):
    if not 0<=epoch<10:
        raise ValueError('SC53_TEN_NATURAL_EPOCHS_ONLY')
    return 'A' if epoch<2 else 'B' if epoch<4 else 'C'


def set_epoch_learning_rates(optimizer,epoch,update_in_epoch,natural_updates):
    import math
    phase=phase_for_epoch(epoch)
    fraction=((epoch-4)*natural_updates+update_in_epoch)/(6*natural_updates-1) if phase=='C' else 0.
    scale=.1+.9*(1+math.cos(math.pi*fraction))/2 if phase=='C' else 1.
    for group in optimizer.param_groups:
        group['lr']=group['base_lr']*scale
