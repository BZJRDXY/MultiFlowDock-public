from __future__ import annotations

"""Lightweight conditioning bridge from the Static Trunk to Dynamic StateFlow.

The bridge only adapts invariant static representations to dynamic scalar
features. It never converts a distogram into Cartesian force, torque, or a DOF
update. Current ``x_t`` geometry and time remain the responsibility of the
dynamic backbone and strict decoder.
"""

from typing import Optional

import torch
import torch.nn as nn

from .static_trunk_blocks import ZeroLastMLP
from .static_trunk_types import StaticApoLigandPriorOutput, StaticConditioningContext


class _ConditionAdapter(nn.Module):
    """Layer-normalized residual adapter with an exactly zero initial output."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(int(in_dim))
        self.proj = ZeroLastMLP(int(in_dim), int(hidden_dim), int(out_dim), depth=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


class StaticConditioningAdapter(nn.Module):
    """Adapt static token, pair, and route priors for repeated dynamic use.

    Full global distogram rows are gathered and projected lazily for every
    dynamic ligand-residue pair. Sparse ``Z_lr`` is an additional refinement
    condition when the queried pair belongs to the Static Trunk interface.
    """

    def __init__(
        self,
        *,
        dynamic_hidden: int,
        decoder_hidden: int,
        static_hidden: int,
        static_pair_hidden: int,
        global_distance_bins: int = 24,
        fusion_hidden: int = 384,
        adapter_alpha: float = 0.10,
    ) -> None:
        super().__init__()
        self.dynamic_hidden = int(dynamic_hidden)
        self.decoder_hidden = int(decoder_hidden)
        self.static_hidden = int(static_hidden)
        self.static_pair_hidden = int(static_pair_hidden)
        self.global_distance_bins = int(global_distance_bins)
        self.fusion_hidden = int(max(128, fusion_hidden))
        self.adapter_alpha = float(max(0.0, adapter_alpha))

        self.lig_adapter = _ConditionAdapter(
            self.static_hidden, self.fusion_hidden, self.dynamic_hidden
        )
        self.res_adapter = _ConditionAdapter(
            self.static_hidden, self.fusion_hidden, self.dynamic_hidden
        )
        self.anchor_adapter = _ConditionAdapter(
            self.static_hidden, self.fusion_hidden, self.dynamic_hidden
        )
        self.global_pair_adapter = _ConditionAdapter(
            self.global_distance_bins, self.fusion_hidden, self.dynamic_hidden
        )
        self.sparse_pair_adapter = _ConditionAdapter(
            self.static_pair_hidden, self.fusion_hidden, self.dynamic_hidden
        )
        self.decoder_global_pair_adapter = _ConditionAdapter(
            self.global_distance_bins, self.fusion_hidden, self.decoder_hidden
        )
        self.decoder_sparse_pair_adapter = _ConditionAdapter(
            self.static_pair_hidden, self.fusion_hidden, self.decoder_hidden
        )

        route_hidden = min(self.fusion_hidden, 384)
        self.route_res_adapter = _ConditionAdapter(
            self.static_hidden + 1, route_hidden, 1
        )
        self.route_anchor_adapter = _ConditionAdapter(
            self.static_hidden + 1, route_hidden, 1
        )

    @staticmethod
    def _lookup_rows(
        *,
        values: Optional[torch.Tensor],
        source_lig: Optional[torch.Tensor],
        source_res: Optional[torch.Tensor],
        query_lig: torch.Tensor,
        query_res: torch.Tensor,
        n_res_total: int,
        value_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather packed pair rows without assuming source ordering."""

        query_lig = query_lig.to(dtype=torch.long)
        query_res = query_res.to(device=query_lig.device, dtype=torch.long)
        n_query = int(query_lig.numel())
        if (
            n_query == 0
            or not torch.is_tensor(values)
            or not torch.is_tensor(source_lig)
            or not torch.is_tensor(source_res)
            or values.numel() == 0
            or source_lig.numel() == 0
        ):
            if torch.is_tensor(values):
                out = values.new_zeros((n_query, int(value_dim)), device=query_lig.device)
            else:
                out = torch.zeros(
                    (n_query, int(value_dim)),
                    device=query_lig.device,
                    dtype=torch.float32,
                )
            return out, torch.zeros((n_query,), device=query_lig.device, dtype=torch.bool)

        values = values.to(device=query_lig.device)
        source_lig = source_lig.to(device=query_lig.device, dtype=torch.long).view(-1)
        source_res = source_res.to(device=query_lig.device, dtype=torch.long).view(-1)
        if int(values.shape[0]) != int(source_lig.numel()) or int(source_res.numel()) != int(
            source_lig.numel()
        ):
            raise ValueError("Static pair indices and values have inconsistent lengths.")

        stride = max(int(n_res_total), 1)
        source_key = source_lig.to(torch.int64) * stride + source_res.to(torch.int64)
        query_key = query_lig.to(torch.int64) * stride + query_res.to(torch.int64)
        order = torch.argsort(source_key, stable=True)
        source_key = source_key[order]
        pos = torch.searchsorted(source_key, query_key)
        in_bounds = pos < source_key.numel()
        matched = torch.zeros_like(in_bounds, dtype=torch.bool)
        if bool(in_bounds.any()):
            matched[in_bounds] = source_key[pos[in_bounds]] == query_key[in_bounds]

        out = values.new_zeros((n_query, int(value_dim)))
        if bool(matched.any()):
            out[matched] = values[order[pos[matched]]]
        return out, matched

    @staticmethod
    def _route_feature(single: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.to(device=single.device, dtype=single.dtype).view(-1, 1)
        # Route magnitude may drift during Trunk pretraining. Clipping keeps the
        # learned adapter responsible for calibration rather than raw scale.
        return torch.cat([single, logits.clamp(-12.0, 12.0)], dim=-1)

    def prepare(self, static: StaticApoLigandPriorOutput) -> StaticConditioningContext:
        """Project token/route conditions once and keep pair priors lazy."""

        alpha = self.adapter_alpha
        lig = alpha * self.lig_adapter(static.s_lig)
        res = alpha * self.res_adapter(static.s_res)
        anchor = alpha * self.anchor_adapter(static.s_anchor)
        route_res = static.route_logits_res.to(dtype=static.s_res.dtype) + alpha * self.route_res_adapter(
            self._route_feature(static.s_res, static.route_logits_res)
        ).view(-1)
        route_anchor = static.route_logits_anchor.to(dtype=static.s_anchor.dtype) + alpha * self.route_anchor_adapter(
            self._route_feature(static.s_anchor, static.route_logits_anchor)
        ).view(-1)
        return StaticConditioningContext(
            lig_condition=lig,
            res_condition=res,
            anchor_condition=anchor,
            route_res_bias=route_res,
            route_anchor_bias=route_anchor,
            static=static,
            adapter=self,
        )

    def route_bias(
        self, static: StaticApoLigandPriorOutput
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compatibility helper for locator-only callers."""

        context = self.prepare(static)
        return context.route_res_bias, context.route_anchor_bias

    def condition_pairs(
        self,
        context: StaticConditioningContext,
        pair_lig: torch.Tensor,
        pair_res: torch.Tensor,
        *,
        dtype: Optional[torch.dtype] = None,
        target: str = "backbone",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Condition every queried pair with global D, plus sparse Z if present."""

        static = context.static
        pair_lig = pair_lig.to(dtype=torch.long)
        pair_res = pair_res.to(device=pair_lig.device, dtype=torch.long)
        n_res_total = int(static.s_res.shape[0])
        global_logits, global_match = self._lookup_rows(
            values=static.global_distance_logits,
            source_lig=static.global_edge_lig_index,
            source_res=static.global_edge_res_index,
            query_lig=pair_lig,
            query_res=pair_res,
            n_res_total=n_res_total,
            value_dim=self.global_distance_bins,
        )
        sparse_z, sparse_match = self._lookup_rows(
            values=static.z_lr,
            source_lig=static.edge_lig_index,
            source_res=static.edge_res_index,
            query_lig=pair_lig,
            query_res=pair_res,
            n_res_total=n_res_total,
            value_dim=self.static_pair_hidden,
        )

        if int(global_logits.shape[-1]) != self.global_distance_bins:
            raise ValueError(
                "Static global distogram bin count does not match conditioning adapter: "
                f"{int(global_logits.shape[-1])} vs {self.global_distance_bins}."
            )
        global_feature = torch.log_softmax(global_logits.to(torch.float32), dim=-1)
        if target == "backbone":
            global_condition = self.global_pair_adapter(global_feature)
            sparse_condition = self.sparse_pair_adapter(sparse_z.to(torch.float32))
        elif target == "decoder":
            global_condition = self.decoder_global_pair_adapter(global_feature)
            sparse_condition = self.decoder_sparse_pair_adapter(sparse_z.to(torch.float32))
        else:
            raise ValueError(f"Unknown Static pair-conditioning target: {target!r}")
        out = self.adapter_alpha * (global_condition + sparse_condition)
        if dtype is not None:
            out = out.to(dtype=dtype)
        return out, global_match, sparse_match


# Preserve the public import and ``static_fusion.*`` state-dict prefix while
# making the module's responsibility explicit.
StaticTrunkFusion = StaticConditioningAdapter
