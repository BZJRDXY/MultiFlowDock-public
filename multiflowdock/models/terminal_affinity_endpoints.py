"""Explicit Kd/Ki terminal scorer; no pose-quality or generator supervision."""
from dataclasses import fields

import torch
from torch import nn
from torch.nn import functional as F

from .terminal_affinity_scorer import TerminalAffinityScorerConfig, TerminalAffinityValueScorer

SCHEMA = "coflowdock_terminal_affinity_kd_ki_v2"
ENDPOINTS = ("Kd", "Ki")


def legacy_config(checkpoint):
    """Recover all architecture fields, refusing guessed legacy defaults."""
    args = checkpoint["args"]
    renamed = {"static_hidden": "static_trunk_hidden", "static_pair_hidden": "static_trunk_pair_hidden",
               "single_dim": "affinity_single_dim", "pair_dim": "affinity_pair_dim",
               "ffn_dim": "affinity_ffn_dim", "n_layers": "affinity_layers",
               "predict_sigma": "affinity_predict_sigma", "dropout": "affinity_dropout"}
    cfg = {}
    for f in fields(TerminalAffinityScorerConfig):
        key = renamed.get(f.name, f.name)
        if f.name == "type_num_classes":
            cfg[f.name] = 2
        elif key in args:
            cfg[f.name] = args[key]
        elif "affinity_" + key in args:
            cfg[f.name] = args["affinity_" + key]
        else:
            raise ValueError("MISSING_LEGACY_CONFIG:" + key)
    return TerminalAffinityScorerConfig(**cfg)


class TerminalAffinityEndpointScorer(TerminalAffinityValueScorer):
    """Shared geometry backbone with task-specific pK and log-standard-deviation."""
    def __init__(self, cfg):
        if not cfg.predict_sigma:
            raise ValueError("ENDPOINT_MODEL_REQUIRES_SIGMA")
        super().__init__(cfg)
        del self.value_head, self.sigma_head, self.type_head
        self.endpoint_value = nn.ModuleDict({k: nn.Linear(cfg.ffn_dim, 1) for k in ENDPOINTS})
        self.endpoint_log_sigma = nn.ModuleDict({k: nn.Linear(cfg.ffn_dim, 1) for k in ENDPOINTS})

    def _readout(self, body):
        value = torch.cat([self.endpoint_value[k](body) for k in ENDPOINTS], dim=-1)
        log_sigma = torch.cat([self.endpoint_log_sigma[k](body) for k in ENDPOINTS], dim=-1).clamp(-5, 3)
        return {"p_endpoint": value, "endpoint_log_sigma": log_sigma,
                "endpoint_sigma": log_sigma.exp()}

    def load_legacy(self, checkpoint):
        if checkpoint.get("schema") != "coflowdock_terminal_affinity_scorer_v1":
            raise ValueError("NOT_LEGACY_AFFINITY_CHECKPOINT")
        # First validate every old key/shape, including the deliberately retired head.
        old = TerminalAffinityValueScorer(self.cfg)
        old.load_state_dict(checkpoint["scorer"], strict=True)
        source = old.state_dict()
        if not all(torch.isfinite(v).all() for v in source.values()):
            raise ValueError("NONFINITE_LEGACY_WEIGHT")
        migrated = {}
        for key in self.state_dict():
            src = key
            if key.startswith("endpoint_value."):
                src = "value_head." + key.rsplit(".", 1)[1]
            elif key.startswith("endpoint_log_sigma."):
                src = "sigma_head." + key.rsplit(".", 1)[1]
            migrated[key] = source[src].clone()
        self.load_state_dict(migrated, strict=True)
        return {"source_schema": checkpoint["schema"], "schema": SCHEMA,
                "source_step": checkpoint.get("global_step"), "loaded_tensors": len(migrated),
                "retired_keys": ["type_head.weight", "type_head.bias"], "optimizer_restored": False}


def endpoint_loss(out, target, mask, *, w_nll=0.01, huber_beta=1.0):
    """Only experimentally observed endpoint entries contribute; missing != zero."""
    pred = out["p_endpoint"].float()
    target = target.to(pred.device, torch.float32)
    mask = mask.to(pred.device, torch.bool)
    if pred.ndim != 2 or pred.shape[-1] != 2 or target.shape != pred.shape or mask.shape != pred.shape:
        raise ValueError("ENDPOINT_LABEL_SHAPE")
    if not mask.any():
        raise ValueError("AFFINITY_BATCH_HAS_NO_LABELS")
    if not torch.isfinite(target[mask]).all() or not torch.isfinite(pred).all():
        raise ValueError("NONFINITE_AFFINITY_TARGET_OR_PREDICTION")
    error = pred[mask] - target[mask]
    value = F.smooth_l1_loss(pred[mask], target[mask], beta=huber_beta)
    log_sigma = out["endpoint_log_sigma"].float()[mask]
    nll = (0.5 * error.square() * torch.exp(-2 * log_sigma) + log_sigma).mean()
    loss = value + w_nll * nll
    return loss, {"loss_value": float(value.detach()), "loss_nll": float(nll.detach()),
                  "label_n": int(mask.sum()), "mae": float(error.abs().mean().detach())}


def parameter_groups(model, *, interface_lr=1e-4, body_lr=2e-5):
    interface, body = [], []
    prefixes = ("lig_adapter.", "res_adapter.", "static_pair_adapter.",
                "geom_pair_adapter.", "endpoint_value.", "endpoint_log_sigma.",
                "value_head.", "sigma_head.", "type_head.")
    for name, param in model.named_parameters():
        if param.requires_grad:
            (interface if name.startswith(prefixes) else body).append(param)
    return [{"params": interface, "lr": interface_lr, "name": "interface"},
            {"params": body, "lr": body_lr, "name": "shared_body"}]
