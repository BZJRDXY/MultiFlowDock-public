#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from multiflowdock.train.trainer_se3torsion_fm import (
    _mask_zero_lr_group_grads,
    _optimizer_active_parameters,
)


def main() -> None:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    torch.manual_seed(17)
    active = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    inactive = torch.nn.Parameter(torch.tensor([3.0, -4.0]))
    optimizer = torch.optim.AdamW(
        [
            {"params": [active], "lr": 1e-2, "weight_decay": 0.0, "group_name": "torsion_stateflow_v3"},
            {"params": [inactive], "lr": 0.0, "weight_decay": 0.1, "group_name": "backbone"},
        ]
    )

    active_before = active.detach().clone()
    inactive_before = inactive.detach().clone()
    loss = active.square().sum() + 5.0 * inactive.square().sum()
    loss.backward()
    stats = _mask_zero_lr_group_grads(optimizer)
    if active.grad is None:
        raise AssertionError("active V3 gradient was cleared")
    if inactive.grad is not None:
        raise AssertionError("zero-lr gradient was not cleared")
    if stats["cleared_grad_params"] != 1 or stats["active_grad_params"] != 1:
        raise AssertionError(f"unexpected mask stats: {stats}")

    active_params = _optimizer_active_parameters(optimizer)
    if active_params != [active]:
        raise AssertionError("active optimizer parameter selection is incorrect")
    torch.nn.utils.clip_grad_norm_(active_params, 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if torch.equal(active.detach(), active_before):
        raise AssertionError("active V3 parameter did not update")
    if not torch.equal(inactive.detach(), inactive_before):
        raise AssertionError("zero-lr parameter changed during V3-only warmup")
    if inactive in optimizer.state:
        raise AssertionError("zero-lr parameter accumulated Adam state during V3-only warmup")

    # Simulate the scheduled joint-unfreeze transition. The formerly inactive
    # group must then become active and start its optimizer state from scratch.
    optimizer.param_groups[1]["lr"] = 1e-3
    active_before_joint = active.detach().clone()
    inactive_before_joint = inactive.detach().clone()
    joint_loss = 0.5 * active.square().sum() + inactive.square().sum()
    joint_loss.backward()
    joint_stats = _mask_zero_lr_group_grads(optimizer)
    joint_active = _optimizer_active_parameters(optimizer)
    if len(joint_active) != 2 or inactive.grad is None:
        raise AssertionError("joint-unfreeze did not activate the backbone group")
    torch.nn.utils.clip_grad_norm_(joint_active, 1.0)
    optimizer.step()

    if torch.equal(active.detach(), active_before_joint) or torch.equal(inactive.detach(), inactive_before_joint):
        raise AssertionError("joint-unfreeze failed to update both active groups")
    if inactive not in optimizer.state:
        raise AssertionError("joint-unfreeze did not initialize Adam state for the newly active group")

    print(
        "[TORSION_V3_OPTIMIZER_CONTRACT_OK] "
        f"warmup_cleared={stats['cleared_grad_params']} warmup_active={stats['active_grad_params']} "
        f"joint_active_groups={joint_stats['active_groups']} inactive_state_created={int(inactive in optimizer.state)}"
    )


if __name__ == "__main__":
    main()

