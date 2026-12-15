"""Opt-in no-center retained objective with general complete-instance labels."""
from .static_retained_instance import loss_for as retained_loss
from .static_instance_policy import ORIGINAL_ONLY

OBJECTIVE_ID='retained-complete-instance-set-no-center-v2'


def loss_for(result,inputs,targets,weights,*,legacy=None,cfg=None):
    policy=inputs.get('_loss_instance_references')
    original_only=policy is None or policy['status'] in ORIGINAL_ONLY
    if original_only and result.instance_permutation is not None:
        raise ValueError('GENERAL_REFERENCE_OBJECTIVE_CANNOT_USE_LEGACY_C2')
    entries=None if original_only else policy['entries']
    total,terms,stats,aux=retained_loss(result,inputs,targets,weights,legacy=legacy,cfg=cfg,
        without_center=True,reference_entries=entries)
    stats['instance_reference_policy_status']=policy['status'] if policy else 'original_only_no_policy'
    if original_only:
        stats.update(reference_ids=['original'],selected_reference_id='original',
                     reference_selection='original_only',duplicate_pocket_references_ignored=0)
    return total,terms,stats,aux
