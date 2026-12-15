from __future__ import annotations

"""Names retired with the compatibility-named domain-like coarse response."""

from typing import Any, Mapping

NO_LOWRANK_RUNTIME_CONTRACT_ID = "coflowdock_no_lowrank_domain_response_v1"

RETIRED_LOW_RANK_WEIGHT_PREFIXES: tuple[str, ...] = (
    "strict_se3_decoder.lowrank_head.",
    "strict_se3_decoder.lowrank_vec_coeff.",
    "lowrank_domain_motion_head.",
)

RETIRED_LOW_RANK_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "enable_lowrank_domain_motion_head",
        "lowrank_domain_hidden",
        "lowrank_domain_num_modes",
        "lowrank_domain_mix",
        "lowrank_domain_zero_init",
        "lowrank_max_tr_step",
        "lowrank_max_rot_deg",
        "w_lowrank_res_tr",
        "w_lowrank_res_rot",
        "lowrank_loss_res_topk",
        "lowrank_loss_interface_weight",
        "lowrank_loss_near_weight",
        "lowrank_loss_outer_weight",
        "lowrank_loss_far_weight",
    }
)


def normalize_state_dict_key(key: object) -> str:
    normalized = str(key)
    while normalized.startswith("module."):
        normalized = normalized[len("module.") :]
    return normalized


def is_retired_lowrank_weight_key(key: object) -> bool:
    normalized = normalize_state_dict_key(key)
    return any(normalized.startswith(prefix) for prefix in RETIRED_LOW_RANK_WEIGHT_PREFIXES)


def find_retired_lowrank_weight_keys(state_dict: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(state_dict, Mapping):
        return []
    return sorted(
        normalize_state_dict_key(key)
        for key in state_dict.keys()
        if is_retired_lowrank_weight_key(key)
    )


def find_retired_lowrank_config_keys(config: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(config, Mapping):
        return []
    return sorted(str(key) for key in config.keys() if str(key) in RETIRED_LOW_RANK_CONFIG_KEYS)

