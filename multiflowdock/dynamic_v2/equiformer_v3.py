from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from multiflowdock.cuda_oom import is_cuda_oom_message


S2_EDGE_CHUNK = 32_768


def _sample_edge_activation(forward, route_selected):
    """Tile only the edge-local S² activation, before any graph reduction."""
    def forward_routed(inputs, scalars):
        tiled = route_selected()
        try:
            if not tiled:
                return forward(inputs, scalars)
            chunks = [checkpoint(forward, x, s, use_reentrant=False)
                      for x, s in zip(inputs.split(S2_EDGE_CHUNK),
                                      scalars.split(S2_EDGE_CHUNK), strict=True)]
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        except RuntimeError as exc:
            if inputs.is_cuda and (isinstance(exc, torch.cuda.OutOfMemoryError)
                                   or is_cuda_oom_message(exc)):
                # The same wrapper is also entered during block recomputation.
                exc.dynamic_v2_sample_memory_route = 'tile_offload' if tiled else 'standard'
            raise
    return forward_routed


class OfficialEquiformerV3Backbone(nn.Module):
    """Thin molecular adapter around the official Atomic Architects V3 blocks.

    The upstream repository must be installed or placed on ``PYTHONPATH`` so
    ``experimental.models.equiformer_v3`` is importable.  There is deliberately
    no TP-lite or invariant fallback: a missing official backend is a hard
    configuration error, preventing an accidental architecture substitution.
    """

    UPSTREAM_REPOSITORY = "https://github.com/atomicarchitects/equiformer_v3"
    UPSTREAM_COMMIT = "a7300c58df683dc99cb48027d5bfd4c887486c48"

    def __init__(self, *, num_layers: int, num_channels: int,
                 attn_hidden_channels: int, num_heads: int,
                 attn_alpha_channels: int, attn_value_channels: int,
                 ffn_hidden_channels: int, lmax: int, mmax: int,
                 edge_channels: int, num_radial_basis: int,
                 max_radius: float,
                 max_num_elements: int = 3,
                 activation_checkpointing: bool = True) -> None:
        super().__init__()
        try:
            from experimental.models.equiformer_v3.edge_rot_mat import init_edge_rot_mat
            from experimental.models.equiformer_v3.layer_norm import get_normalization_layer
            from experimental.models.equiformer_v3.radial_function import GaussianSmearing
            from experimental.models.equiformer_v3.so3 import SO3Rotation
            from experimental.models.equiformer_v3.transformer_block import TransBlockV3
        except ImportError as exc:
            raise ImportError(
                "DYNAMIC_V2_OFFICIAL_EQUIFORMER_V3_UNAVAILABLE: install the pinned "
                f"upstream repository {self.UPSTREAM_REPOSITORY}@{self.UPSTREAM_COMMIT}; "
                "the historical e3nn TP-lite path is not an allowed fallback"
            ) from exc

        self.num_channels = int(num_channels)
        self.activation_checkpointing = bool(activation_checkpointing)
        # Optional on-policy score-function recomputation keeps eval-mode
        # dropout semantics while checkpointing the differentiable forward.
        self.checkpoint_eval_with_grad = False
        self.lmax, self.mmax = int(lmax), int(mmax)
        self._init_edge_rot_mat = init_edge_rot_mat
        self.distance_expansion = GaussianSmearing(0.0, float(max_radius), num_radial_basis, 2.0)
        self.so3_rotation = SO3Rotation(lmax, mmax, use_rotation_mask=False)
        edge_channels_list = [int(self.distance_expansion.num_output), edge_channels, edge_channels]
        self.blocks = nn.ModuleList([
            TransBlockV3(
                num_in_channels=num_channels,
                attn_hidden_channels=attn_hidden_channels,
                num_heads=num_heads,
                attn_alpha_channels=attn_alpha_channels,
                attn_value_channels=attn_value_channels,
                ffn_hidden_channels=ffn_hidden_channels,
                num_out_channels=num_channels,
                lmax=lmax,
                mmax=mmax,
                so3_rotation=self.so3_rotation,
                attn_grid_resolution_list=[20, 8],
                ffn_grid_resolution_list=[20, 20],
                max_num_elements=max_num_elements,
                edge_channels_list=edge_channels_list,
                use_atom_edge_embedding=True,
                attn_activation="sep-merge_gates2_swiglu",
                use_attn_renorm=True,
                use_add_merge=False,
                use_rad_l_parametrization=True,
                softcap=None,
                attn_eps=1e-16,
                ffn_activation="sep-merge_gates2_swiglu",
                use_grid_mlp=True,
                norm_type="merge_layer_norm",
                alpha_drop=0.0,
                attn_mask_rate=0.0,
                attn_weights_drop=0.1,
                value_drop=0.0,
                drop_path_rate=0.05,
                proj_drop=0.0,
                ffn_drop=0.0,
            ) for _ in range(num_layers)
        ])
        self.norm = get_normalization_layer("merge_layer_norm", lmax=lmax, num_channels=num_channels)

    def install_sample_edge_tiling(self) -> None:
        """Opt-in training route; do not replace modules or state_dict keys."""
        from experimental.models.equiformer_v3.activation import SeparableGateS2Activation_SwiGLU_Merge

        if not self.activation_checkpointing or hasattr(self, 'tile_edge_activation'):
            raise ValueError('DYNAMIC_V2_EDGE_TILING_REQUIRES_UNWRAPPED_CHECKPOINTED_BACKBONE')
        activations = [block.ga.act for block in self.blocks]
        if any(type(a) is not SeparableGateS2Activation_SwiGLU_Merge
               or not isinstance(a.grid_drop, nn.Identity) for a in activations):
            raise ValueError('DYNAMIC_V2_EDGE_TILING_UNSUPPORTED_ACTIVATION')
        self.tile_edge_activation = False
        for activation in activations:
            activation.forward = _sample_edge_activation(
                activation.forward, lambda: self.tile_edge_activation,
            )

    def forward(self, scalar: torch.Tensor, node_type: torch.Tensor,
                pos: torch.Tensor, edge_index: torch.Tensor, edge_cutoff: torch.Tensor,
                batch: torch.Tensor, *, vectors: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.shape[1] == 0:
            raise ValueError("DYNAMIC_V2_EQUIFORMER_GRAPH_EMPTY")
        src, dst = edge_index
        edge_vec = pos[src] - pos[dst]
        edge_dist = torch.linalg.vector_norm(edge_vec, dim=-1)
        self.so3_rotation.set_wigner(self._init_edge_rot_mat(edge_vec))
        scaled = edge_dist / edge_cutoff.to(edge_dist).clamp_min(1e-6)
        envelope = torch.where(
            scaled < 1,
            1 - 21 * scaled.pow(5) + 35 * scaled.pow(6) - 15 * scaled.pow(7),
            torch.zeros_like(scaled),
        ).unsqueeze(-1)
        radial = self.distance_expansion(edge_dist)
        x = scalar.new_zeros((scalar.shape[0], (self.lmax + 1) ** 2, self.num_channels))
        x[:, 0, :] = scalar
        if vectors is not None:
            x[:, 1:4, :] = vectors
        for block in self.blocks:
            block_args = (
                x, node_type[src], node_type[dst], radial, edge_index,
                envelope, batch,
            )
            if self.activation_checkpointing and (self.training or (
                self.checkpoint_eval_with_grad and torch.is_grad_enabled()
            )):
                # This is the pinned upstream EquiformerV3 block-level policy.
                # Non-reentrant checkpointing preserves RNG state by default,
                # which is required by attention dropout and GraphDropPath.
                x = checkpoint(block, *block_args, use_reentrant=False)
            else:
                x = block(*block_args)
        x = self.norm(x)
        return x[:, 0, :], x
