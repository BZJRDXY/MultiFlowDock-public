from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn

from .contracts import (
    DYNAMIC_V2_ARCHITECTURE_ID,
    DynamicV2Config, DynamicV2Output, DynamicV2State, StaticDynamicContext,
)
from .equiformer_v3 import OfficialEquiformerV3Backbone
from .state import so3_exp


def _require(batch: Mapping[str, object], key: str) -> torch.Tensor:
    value = batch.get(key)
    if not torch.is_tensor(value):
        raise KeyError(f"DYNAMIC_V2_BATCH_FIELD_MISSING:{key}")
    return value


def _index_mean(value: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = value.new_zeros((n,) + value.shape[1:])
    out.index_add_(0, index, value)
    count = value.new_zeros((n,))
    count.index_add_(0, index, torch.ones_like(index, dtype=value.dtype))
    return out / count.clamp_min(1).view((n,) + (1,) * (value.ndim - 1))


def _ptr_group_mean(value: torch.Tensor, member_index: torch.Tensor,
                    ptr: torch.Tensor) -> torch.Tensor:
    group = torch.repeat_interleave(
        torch.arange(ptr.numel() - 1, device=ptr.device), ptr[1:] - ptr[:-1]
    )
    return _index_mean(value[member_index], group, int(ptr.numel() - 1))


def _sparse_radius_pairs(source_pos: torch.Tensor, source_batch: torch.Tensor,
                         query_pos: torch.Tensor, query_batch: torch.Tensor,
                         cutoff: float, *, chunk_size: int = 128
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return query/source pairs without materializing an all-batch distance matrix."""
    query_parts, source_parts = [], []
    for batch_id in torch.unique(query_batch).tolist():
        source_index = torch.nonzero(source_batch == batch_id, as_tuple=False).flatten()
        query_index = torch.nonzero(query_batch == batch_id, as_tuple=False).flatten()
        if source_index.numel() == 0 or query_index.numel() == 0:
            continue
        for query_chunk in query_index.split(chunk_size):
            distance = torch.cdist(query_pos[query_chunk], source_pos[source_index])
            local_query, local_source = torch.nonzero(distance <= cutoff, as_tuple=True)
            if local_query.numel():
                query_parts.append(query_chunk[local_query])
                source_parts.append(source_index[local_source])
    if not query_parts:
        empty = torch.empty(0, dtype=torch.long, device=query_pos.device)
        return empty, empty
    return torch.cat(query_parts), torch.cat(source_parts)


class _ScalarHead(nn.Module):
    def __init__(self, width: int, out: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                 nn.SiLU(), nn.Linear(width, out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _VectorHead(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel_mix = nn.Linear(channels, 1, bias=False)

    def forward(self, equivariant: torch.Tensor) -> torch.Tensor:
        # Official V3 force head uses slots 1:4 as its Cartesian l=1 vector.
        return self.channel_mix(equivariant[:, 1:4, :]).squeeze(-1)


class _ConditionedVectorHead(nn.Module):
    """Scalar-gated equivariant readout for one vector-valued DOF."""

    def __init__(self, channels: int, vector_channels: int) -> None:
        super().__init__()
        self.vector_mix = nn.Linear(channels, vector_channels, bias=False)
        self.gate = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, channels), nn.SiLU(),
            nn.Linear(channels, vector_channels), nn.Sigmoid(),
        )
        self.output_mix = nn.Linear(vector_channels, 1, bias=False)

    def forward(self, scalar: torch.Tensor,
                equivariant: torch.Tensor) -> torch.Tensor:
        vectors = self.vector_mix(equivariant[:, 1:4, :])
        gated = vectors * self.gate(scalar)[:, None, :]
        return self.output_mix(gated).squeeze(-1)


class _LegacyLigandRotationHead(nn.Module):
    """Historical V2 readout retained only for exact checkpoint evaluation."""

    def __init__(self, channels: int, vector_channels: int) -> None:
        super().__init__()
        self.vector_mix = nn.Linear(channels, vector_channels, bias=False)
        self.gate = nn.Sequential(
            nn.LayerNorm(channels + 2),
            nn.Linear(channels + 2, channels), nn.SiLU(),
            nn.Linear(channels, vector_channels), nn.Sigmoid(),
        )
        self.direct_mix = nn.Linear(vector_channels, 1, bias=False)
        self.moment_mix = nn.Linear(vector_channels, 1, bias=False)

    def forward(self, scalar: torch.Tensor, equivariant: torch.Tensor,
                positions: torch.Tensor, atom_batch: torch.Tensor,
                batch_n: int) -> torch.Tensor:
        center = _index_mean(positions, atom_batch, batch_n)[atom_batch]
        relative = positions - center
        radius_sq = relative.square().sum(dim=-1)
        rms = _index_mean(radius_sq[:, None], atom_batch, batch_n).sqrt()
        normalized = relative / rms[atom_batch].clamp_min(1e-6)
        radial = torch.stack((
            torch.linalg.vector_norm(normalized, dim=-1),
            torch.log1p(torch.linalg.vector_norm(relative, dim=-1)),
        ), dim=-1).to(scalar)
        gate = self.gate(torch.cat((scalar, radial), dim=-1))
        vectors = self.vector_mix(equivariant[:, 1:4, :])
        direct = _index_mean(vectors * gate[:, None, :], atom_batch, batch_n)
        normalized = normalized.to(vectors)
        moment = torch.cross(
            normalized[:, :, None].expand_as(vectors), vectors, dim=1,
        )
        moment = _index_mean(moment * gate[:, None, :], atom_batch, batch_n)
        return (self.direct_mix(direct) + self.moment_mix(moment)).squeeze(-1)


class _LigandRotationHead(nn.Module):
    """Restricted SO(3) center coupling for spatial angular velocity."""

    def __init__(self, channels: int, vector_channels: int) -> None:
        super().__init__()
        self.vector_mix = nn.Linear(channels, vector_channels, bias=False)
        self.coefficients = nn.Sequential(
            nn.LayerNorm(channels + 2),
            nn.Linear(channels + 2, channels), nn.SiLU(),
            nn.Linear(channels, 4 * vector_channels),
        )
        self.output_mix = nn.Linear(4 * vector_channels, 1, bias=False)
        self.log_gain = nn.Sequential(
            nn.LayerNorm(channels + 2),
            nn.Linear(channels + 2, channels), nn.SiLU(),
            nn.Linear(channels, 1),
        )
        # exp(0)=1: a migrated/fresh head begins with an identity magnitude gain.
        nn.init.zeros_(self.log_gain[-1].weight)
        nn.init.zeros_(self.log_gain[-1].bias)

    def forward(self, scalar: torch.Tensor, equivariant: torch.Tensor,
                positions: torch.Tensor, atom_batch: torch.Tensor,
                batch_n: int) -> torch.Tensor:
        center = _index_mean(positions, atom_batch, batch_n)[atom_batch]
        relative = positions - center
        radius_sq = relative.square().sum(dim=-1)
        rms = _index_mean(radius_sq[:, None], atom_batch, batch_n).sqrt()
        scale = rms[atom_batch].clamp_min(1e-6)
        normalized = relative / scale
        radial = torch.stack((
            torch.linalg.vector_norm(normalized, dim=-1),
            torch.log1p(torch.linalg.vector_norm(relative, dim=-1)),
        ), dim=-1).to(scalar)
        coefficients = self.coefficients(
            torch.cat((scalar, radial), dim=-1)
        ).view(-1, 4, self.vector_mix.out_features)
        vectors = self.vector_mix(equivariant[:, 1:4, :])
        normalized = normalized.to(vectors)
        direction = normalized[:, :, None]
        longitudinal = direction * torch.einsum("ni,nic->nc", normalized, vectors)[:, None, :]
        moment = torch.cross(
            normalized[:, :, None].expand_as(vectors), vectors, dim=1,
        )
        atom_terms = torch.cat((
            direction * coefficients[:, 0, None, :],
            vectors * coefficients[:, 1, None, :],
            longitudinal * coefficients[:, 2, None, :],
            moment * coefficients[:, 3, None, :],
        ), dim=-1)
        pooled = _index_mean(atom_terms, atom_batch, batch_n)
        base = self.output_mix(pooled).squeeze(-1)
        base_norm = torch.linalg.vector_norm(base, dim=-1)
        pooled_scalar = _index_mean(scalar, atom_batch, batch_n)
        graph_rms = rms.flatten().to(pooled_scalar)
        gain_input = torch.cat((
            pooled_scalar, torch.log1p(graph_rms)[:, None],
            torch.log1p(base_norm)[:, None],
        ), dim=-1)
        gain = torch.exp(self.log_gain(gain_input).clamp(min=-4.0, max=4.0))
        return base * gain


class _ChiExternalInteraction(nn.Module):
    """Axis-relative invariant messages from a sparse current-state environment."""

    def __init__(self, channels: int, out_channels: int, cutoff_a: float) -> None:
        super().__init__()
        self.cutoff_a = float(cutoff_a)
        self.scalar_mix = nn.Linear(channels, out_channels)
        self.axis_mix = nn.Linear(channels, out_channels, bias=False)
        self.radial_mix = nn.Linear(channels, out_channels, bias=False)
        self.reference_mix = nn.Linear(channels, out_channels, bias=False)
        self.torque_mix = nn.Linear(channels, out_channels, bias=False)
        self.geometry_gate = nn.Sequential(
            nn.LayerNorm(5), nn.Linear(5, out_channels), nn.SiLU(),
            nn.Linear(out_channels, out_channels), nn.Sigmoid(),
        )

    def forward(self, source_scalar: torch.Tensor, source_vector: torch.Tensor,
                source_pos: torch.Tensor, source_batch: torch.Tensor,
                center: torch.Tensor, axis: torch.Tensor,
                reference: torch.Tensor, query_batch: torch.Tensor, *,
                excluded_codes: torch.Tensor | None = None,
                axis_atom_index: torch.Tensor | None = None) -> torch.Tensor:
        query_n = int(center.shape[0])
        out_n = int(self.scalar_mix.out_features)
        query_index, source_index = _sparse_radius_pairs(
            source_pos, source_batch, center, query_batch, self.cutoff_a,
        )
        if query_index.numel() == 0:
            return source_scalar.new_zeros((query_n, out_n))
        keep = torch.ones_like(query_index, dtype=torch.bool)
        if axis_atom_index is not None:
            keep &= ((source_index != axis_atom_index[query_index, 0])
                     & (source_index != axis_atom_index[query_index, 1]))
        if excluded_codes is not None and excluded_codes.numel():
            codes = query_index * source_pos.shape[0] + source_index
            sorted_codes = torch.sort(excluded_codes).values
            insertion = torch.searchsorted(sorted_codes, codes)
            in_range = insertion < sorted_codes.numel()
            present = torch.zeros_like(in_range)
            present[in_range] = sorted_codes[insertion[in_range]] == codes[in_range]
            keep &= ~present
        query_index, source_index = query_index[keep], source_index[keep]
        if query_index.numel() == 0:
            return source_scalar.new_zeros((query_n, out_n))

        relative = source_pos[source_index] - center[query_index]
        edge_axis = axis[query_index].to(relative)
        axial = (relative * edge_axis).sum(dim=-1)
        perpendicular = relative - axial[:, None] * edge_axis
        radial = torch.linalg.vector_norm(perpendicular, dim=-1)
        valid_direction = radial > 1e-7
        query_index = query_index[valid_direction]
        source_index = source_index[valid_direction]
        relative = relative[valid_direction]
        edge_axis = edge_axis[valid_direction]
        axial = axial[valid_direction]
        perpendicular = perpendicular[valid_direction]
        radial = radial[valid_direction]
        if query_index.numel() == 0:
            return source_scalar.new_zeros((query_n, out_n))
        radial_direction = perpendicular / radial[:, None]
        edge_reference = reference[query_index].to(radial_direction)
        cosine = (edge_reference * radial_direction).sum(dim=-1)
        sine = torch.einsum(
            "ni,ni->n", edge_axis,
            torch.cross(edge_reference, radial_direction, dim=-1),
        )
        distance = torch.linalg.vector_norm(relative, dim=-1)
        geometry = torch.stack((
            distance / self.cutoff_a, axial / self.cutoff_a,
            radial / self.cutoff_a, cosine, sine,
        ), dim=-1).to(source_scalar)
        gate = self.geometry_gate(geometry)
        vectors = source_vector[source_index]
        axis_term = torch.einsum(
            "ni,nic->nc", edge_axis.to(vectors), self.axis_mix(vectors)
        )
        radial_term = torch.einsum(
            "ni,nic->nc", radial_direction.to(vectors), self.radial_mix(vectors)
        )
        reference_term = torch.einsum(
            "ni,nic->nc", edge_reference.to(vectors), self.reference_mix(vectors)
        )
        torque_vectors = self.torque_mix(vectors)
        # Signed geometric contraction in the project's canonical chi convention.
        torque_term = -torch.einsum(
            "ni,nic->nc", edge_axis.to(torque_vectors),
            torch.cross(
                radial_direction.to(torque_vectors)[:, :, None].expand_as(torque_vectors),
                torque_vectors, dim=1,
            ),
        )
        message = gate * (
            self.scalar_mix(source_scalar[source_index]) + axis_term
            + radial_term + reference_term + torque_term
        )
        envelope = 0.5 * (
            torch.cos(math.pi * distance / self.cutoff_a) + 1.0
        )
        weighted = message * envelope[:, None].to(message)
        total = weighted.new_zeros((query_n, out_n))
        total.index_add_(0, query_index, weighted)
        denominator = envelope.new_zeros((query_n,))
        denominator.index_add_(0, query_index, envelope)
        # The +1 keeps a lone edge's contribution fading continuously to zero
        # at the cutoff; normalizing only by sum(envelope) would cancel that.
        return total / (1.0 + denominator)[:, None].to(total)


class _ProteinChiHead(nn.Module):
    """Canonical-identity and directed-geometry aware chi readout."""

    def __init__(self, channels: int, hidden_channels: int = 256,
                 interaction_channels: int = 64,
                 interaction_cutoff_a: float = 6.0) -> None:
        super().__init__()
        self.order_embedding = nn.Embedding(4, 32)
        self.symmetry_embedding = nn.Embedding(5, 16)
        self.context = nn.Sequential(
            nn.LayerNorm(4 * channels), nn.Linear(4 * channels, hidden_channels), nn.SiLU(),
        )
        self.geometry = nn.Sequential(
            nn.LayerNorm(17), nn.Linear(17, 64), nn.SiLU(),
        )
        self.ligand_interaction = _ChiExternalInteraction(
            channels, interaction_channels, interaction_cutoff_a,
        )
        self.protein_interaction = _ChiExternalInteraction(
            channels, interaction_channels, interaction_cutoff_a,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_channels + 112 + 2 * interaction_channels),
            nn.Linear(hidden_channels + 112 + 2 * interaction_channels, hidden_channels),
            nn.SiLU(), nn.Linear(hidden_channels, 1),
        )

    def forward(self, context: torch.Tensor, geometry: torch.Tensor,
                order: torch.Tensor, symmetry: torch.Tensor,
                ligand_interaction: torch.Tensor | None = None,
                protein_interaction: torch.Tensor | None = None) -> torch.Tensor:
        order_index = order.long() - 1
        symmetry_index = symmetry.long()
        if bool(((order_index < 0) | (order_index >= 4)).any()):
            raise ValueError("DYNAMIC_V2_CHI_ORDER_OUT_OF_RANGE")
        if bool(((symmetry_index < 0) | (symmetry_index >= 5)).any()):
            raise ValueError("DYNAMIC_V2_CHI_SYMMETRY_OUT_OF_RANGE")
        interaction_n = self.ligand_interaction.scalar_mix.out_features
        if ligand_interaction is None:
            ligand_interaction = context.new_zeros((context.shape[0], interaction_n))
        if protein_interaction is None:
            protein_interaction = context.new_zeros((context.shape[0], interaction_n))
        fused = torch.cat((
            self.context(context), self.geometry(geometry),
            self.order_embedding(order_index),
            self.symmetry_embedding(symmetry_index),
            ligand_interaction, protein_interaction,
        ), dim=-1)
        return self.output(fused).squeeze(-1)


class _LegacyProteinChiHead(nn.Module):
    """Historical V2 chi readout retained only for exact checkpoint evaluation."""

    def __init__(self, channels: int, hidden_channels: int = 256) -> None:
        super().__init__()
        self.order_embedding = nn.Embedding(4, 32)
        self.symmetry_embedding = nn.Embedding(5, 16)
        self.context = nn.Sequential(
            nn.LayerNorm(4 * channels), nn.Linear(4 * channels, hidden_channels), nn.SiLU(),
        )
        self.geometry = nn.Sequential(
            nn.LayerNorm(17), nn.Linear(17, 64), nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(hidden_channels + 112),
            nn.Linear(hidden_channels + 112, hidden_channels),
            nn.SiLU(), nn.Linear(hidden_channels, 1),
        )

    def forward(self, context: torch.Tensor, geometry: torch.Tensor,
                order: torch.Tensor, symmetry: torch.Tensor) -> torch.Tensor:
        order_index = order.long() - 1
        symmetry_index = symmetry.long()
        if bool(((order_index < 0) | (order_index >= 4)).any()):
            raise ValueError("DYNAMIC_V2_CHI_ORDER_OUT_OF_RANGE")
        if bool(((symmetry_index < 0) | (symmetry_index >= 5)).any()):
            raise ValueError("DYNAMIC_V2_CHI_SYMMETRY_OUT_OF_RANGE")
        fused = torch.cat((
            self.context(context), self.geometry(geometry),
            self.order_embedding(order_index),
            self.symmetry_embedding(symmetry_index),
        ), dim=-1)
        return self.output(fused).squeeze(-1)


class DynamicV2Denoiser(nn.Module):
    """One 70--80M target architecture with six physically separate heads."""

    def __init__(self, cfg: DynamicV2Config) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self._angular_readout_v3 = cfg.architecture_id == DYNAMIC_V2_ARCHITECTURE_ID
        c = cfg.num_channels
        self.lig_input = nn.Linear(cfg.lig_atom_feat_dim + 5, c)
        self.res_input = nn.Linear(cfg.prot_res_feat_dim + cfg.esm_dim, c)
        self.prot_atom_input = nn.Linear(cfg.prot_atom_feat_dim, c)
        self.frame_vector_input = nn.Linear(cfg.frame_vector_input_channels, c, bias=False)
        self.node_type = nn.Embedding(cfg.num_node_types, c)
        self.pocket_role = nn.Embedding(2, c)
        self.time_input = nn.Sequential(nn.Linear(32, c), nn.SiLU(), nn.Linear(c, c))
        token_dim = cfg.static_token_dim or cfg.static_dim
        pair_dim = cfg.static_pair_dim or cfg.static_dim
        self.static_lig = nn.Linear(token_dim, c, bias=False)
        self.static_res = nn.Linear(token_dim, c, bias=False)
        self.static_pair = nn.Linear(pair_dim, c, bias=False)
        self.static_distogram = nn.Linear(cfg.static_global_distance_bins, c, bias=False)
        if not cfg.use_static_context:
            for adapter in (self.static_lig, self.static_res, self.static_pair, self.static_distogram):
                adapter.requires_grad_(False)
        self.backbone = OfficialEquiformerV3Backbone(
            num_layers=cfg.num_layers, num_channels=c,
            attn_hidden_channels=cfg.attn_hidden_channels, num_heads=cfg.num_heads,
            attn_alpha_channels=cfg.attn_alpha_channels,
            attn_value_channels=cfg.attn_value_channels,
            ffn_hidden_channels=cfg.ffn_hidden_channels, lmax=cfg.lmax,
            mmax=cfg.mmax, edge_channels=cfg.edge_channels,
            num_radial_basis=cfg.num_radial_basis,
            max_radius=cfg.global_anchor_radius_a,
            max_num_elements=cfg.num_node_types,
            activation_checkpointing=cfg.activation_checkpointing,
        )
        self.lig_translation_head = _VectorHead(c)
        self.lig_rotation_head = (
            _LigandRotationHead(c, cfg.rotation_head_vector_channels)
            if self._angular_readout_v3 else
            _LegacyLigandRotationHead(c, cfg.rotation_head_vector_channels)
        )
        self.lig_torsion_head = _ScalarHead(4 * c)
        self.prot_frame_translation_head = _ConditionedVectorHead(
            c, cfg.frame_head_vector_channels,
        )
        self.prot_frame_rotation_head = _ConditionedVectorHead(
            c, cfg.frame_head_vector_channels,
        )
        self.prot_chi_head = (
            _ProteinChiHead(
                c, cfg.chi_head_hidden_channels,
                cfg.chi_interaction_channels, cfg.chi_interaction_cutoff_a,
            )
            if self._angular_readout_v3 else
            _LegacyProteinChiHead(c, cfg.chi_head_hidden_channels)
        )

    @staticmethod
    def _time_features(t: torch.Tensor) -> torch.Tensor:
        freq = torch.arange(16, device=t.device, dtype=t.dtype)
        freq = (2.0 ** freq) * math.pi
        phase = t[:, None] * freq[None]
        return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)

    def _nodes(self, batch: Mapping[str, object], state: DynamicV2State,
               pocket_res_mask: torch.Tensor,
               static: StaticDynamicContext | None,
               *, local_context_res_mask: torch.Tensor | None = None,
               role_res_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        lig_feat = _require(batch, "lig_atom_feat").to(state.lig_atom_pos)
        lig_chem = torch.stack([
            _require(batch, "lig_partial_charge"), _require(batch, "lig_is_hbond_donor"),
            _require(batch, "lig_is_hbond_acceptor"), _require(batch, "lig_is_aromatic"),
            _require(batch, "lig_is_hydrophobe"),
        ], -1).to(lig_feat)
        res_feat = torch.cat((_require(batch, "prot_res_feat"), _require(batch, "esm_res_emb")), -1).to(lig_feat)
        atom_res = _require(batch, "prot_atom_res_index").long()
        # Keep the supplied pocket, and include whole residues reached by the
        # CURRENT ligand. Never use holo distances to construct forward edges.
        from .local_selection import select_local_residues
        if local_context_res_mask is None:
            local_context_res_mask = pocket_res_mask
        if role_res_mask is None:
            role_res_mask = pocket_res_mask
        if local_context_res_mask.shape != pocket_res_mask.shape:
            raise ValueError("DYNAMIC_V2_LOCAL_CONTEXT_MASK_SHAPE_MISMATCH")
        if role_res_mask.shape != pocket_res_mask.shape:
            raise ValueError("DYNAMIC_V2_ROLE_MASK_SHAPE_MISMATCH")
        local_res_mask = select_local_residues(
            batch, state, local_context_res_mask, self.cfg.residue_radius_a,
        )
        local_atom_mask = local_res_mask[atom_res]
        local_atom_index = torch.nonzero(local_atom_mask, as_tuple=False).flatten()
        if local_atom_index.numel() == 0:
            raise ValueError("DYNAMIC_V2_NO_LOCAL_PROTEIN_ATOMS")
        scalar_l = self.lig_input(torch.cat((lig_feat, lig_chem), -1))
        scalar_r = self.res_input(res_feat)
        scalar_a = self.prot_atom_input(_require(batch, "prot_atom_feat")[local_atom_index].to(lig_feat))
        lig_n, res_n, atom_n = scalar_l.shape[0], scalar_r.shape[0], scalar_a.shape[0]
        res_ptr = _require(batch, "res_ptr").long()
        chain_break = _require(batch, "prot_chain_break_after").bool()
        anchor_owner = torch.empty(res_n, dtype=torch.long, device=lig_feat.device)
        anchor_n = 0
        for lo, hi in zip(res_ptr[:-1].tolist(), res_ptr[1:].tolist()):
            within = 0
            for rid in range(lo, hi):
                if rid > lo and (bool(chain_break[rid - 1]) or within >= self.cfg.anchor_group_size):
                    anchor_n += 1
                    within = 0
                anchor_owner[rid] = anchor_n
                within += 1
            anchor_n += 1
        scalar_anchor = _index_mean(scalar_r, anchor_owner, anchor_n)
        node_type = torch.cat((
            torch.zeros(lig_n, device=lig_feat.device, dtype=torch.long),
            torch.ones(res_n, device=lig_feat.device, dtype=torch.long),
            torch.full((anchor_n,), 3, device=lig_feat.device, dtype=torch.long),
            torch.full((atom_n,), 2, device=lig_feat.device, dtype=torch.long),
        ))
        scalar = torch.cat((scalar_l, scalar_r, scalar_anchor, scalar_a)) + self.node_type(node_type)
        role = torch.cat((
            torch.ones(lig_n, device=lig_feat.device, dtype=torch.long),
            role_res_mask.to(device=lig_feat.device, dtype=torch.long),
            torch.zeros(anchor_n, device=lig_feat.device, dtype=torch.long),
            torch.ones(atom_n, device=lig_feat.device, dtype=torch.long),
        ))
        scalar = scalar + self.pocket_role(role)
        lig_batch, res_batch = _require(batch, "lig_batch").long(), _require(batch, "res_batch").long()
        atom_batch = _require(batch, "prot_atom_batch").long()[local_atom_index]
        anchor_batch = _index_mean(
            res_batch[:, None].to(lig_feat), anchor_owner, anchor_n
        ).round().long().flatten()
        node_batch = torch.cat((lig_batch, res_batch, anchor_batch, atom_batch))
        scalar = scalar + self.time_input(self._time_features(state.t))[node_batch]
        if static is not None:
            if not self.cfg.use_static_context:
                raise ValueError("DYNAMIC_V2_STATIC_CONTEXT_DISABLED")
            if static.s_lig.shape[0] != lig_n or static.s_res.shape[0] != res_n:
                raise ValueError("DYNAMIC_V2_STATIC_CONTEXT_INDEX_MISMATCH")
            static_delta = torch.zeros_like(scalar)
            static_delta[:lig_n] = self.static_lig(static.s_lig.to(scalar))
            static_delta[lig_n:lig_n+res_n] = self.static_res(static.s_res.to(scalar))
            if static.z_lr is not None:
                if static.z_lr_lig_index is None or static.z_lr_res_index is None:
                    raise ValueError("DYNAMIC_V2_STATIC_SPARSE_INDEX_MISSING")
                pair = self.static_pair(static.z_lr.to(scalar))
                static_delta[:lig_n] += _index_mean(
                    pair, static.z_lr_lig_index.long(), lig_n
                )
                static_delta[lig_n:lig_n+res_n] += _index_mean(
                    pair, static.z_lr_res_index.long(), res_n
                )
            if static.global_distance_logits is not None:
                if static.global_distance_lig_index is None or static.global_distance_res_index is None:
                    raise ValueError("DYNAMIC_V2_STATIC_DISTOGRAM_INDEX_MISSING")
                if static.global_distance_logits.shape[-1] != self.cfg.static_global_distance_bins:
                    raise ValueError("DYNAMIC_V2_STATIC_DISTOGRAM_DIM_MISMATCH")
                pair = self.static_distogram(static.global_distance_logits.to(scalar))
                static_delta[:lig_n] += _index_mean(
                    pair, static.global_distance_lig_index.long(), lig_n
                )
                static_delta[lig_n:lig_n+res_n] += _index_mean(
                    pair, static.global_distance_res_index.long(), res_n
                )
            scalar = scalar + static_delta
        res_pos = _require(batch, "prot_res_frame_apo_t").to(lig_feat) + state.prot_frame_translation
        anchor_pos = _index_mean(res_pos, anchor_owner, anchor_n)
        pos = torch.cat((state.lig_atom_pos, res_pos, anchor_pos, state.prot_atom_pos[local_atom_index]))
        return scalar, node_type, pos, node_batch, local_atom_index, anchor_owner, lig_n, res_n, anchor_n

    def _radius_graph(self, pos: torch.Tensor, node_type: torch.Tensor,
                      node_batch: torch.Tensor, *, lig_n: int, res_n: int,
                      anchor_n: int,
                      anchor_owner: torch.Tensor,
                      batch: Mapping[str, object],
                      local_atom_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_all, dst_all, cutoff_all = [], [], []
        for bid in torch.unique(node_batch).tolist():
            idx = torch.nonzero(node_batch == bid, as_tuple=False).flatten()
            for destinations in idx.split(256):
                dist = torch.cdist(pos[idx], pos[destinations])
                atom_pair = (node_type[idx, None] == 2) | (node_type[destinations][None, :] == 2)
                cutoff = torch.where(atom_pair, self.cfg.local_atom_radius_a, self.cfg.residue_radius_a)
                no_anchor = (node_type[idx, None] != 3) & (node_type[destinations][None, :] != 3)
                keep = (dist > 1e-7) & (dist <= cutoff) & no_anchor
                if self.cfg.max_neighbors > 0:
                    k = min(int(self.cfg.max_neighbors), int(idx.numel()))
                    ranked = dist.masked_fill(~keep, float("inf"))
                    values, source = torch.topk(ranked, k=k, dim=0, largest=False)
                    destination = torch.arange(destinations.numel(), device=idx.device).expand(k, -1)
                    valid = torch.isfinite(values)
                    s, d = source[valid], destination[valid]
                else:
                    s, d = torch.nonzero(keep, as_tuple=True)
                src_all.append(idx[s]); dst_all.append(destinations[d]); cutoff_all.append(cutoff[s, d])
            lig = torch.nonzero(node_batch[:lig_n] == bid, as_tuple=False).flatten()
            anchor_slice = node_batch[lig_n + res_n:lig_n + res_n + anchor_n]
            anchors = torch.nonzero(anchor_slice == bid, as_tuple=False).flatten() + lig_n + res_n
            if lig.numel() and anchors.numel():
                la = torch.cartesian_prod(lig, anchors)
                src_all.extend((la[:, 0], la[:, 1]))
                dst_all.extend((la[:, 1], la[:, 0]))
                cutoff_all.extend((
                    pos.new_full((la.shape[0],), self.cfg.global_anchor_radius_a),
                    pos.new_full((la.shape[0],), self.cfg.global_anchor_radius_a),
                ))
            if anchors.numel() > 1:
                aa = torch.cartesian_prod(anchors, anchors)
                aa = aa[aa[:, 0] != aa[:, 1]]
                src_all.append(aa[:, 0]); dst_all.append(aa[:, 1])
                cutoff_all.append(pos.new_full((aa.shape[0],), self.cfg.global_anchor_radius_a))
        residue_nodes = torch.arange(res_n, device=pos.device) + lig_n
        owner_nodes = anchor_owner + lig_n + res_n
        src_all.extend((residue_nodes, owner_nodes))
        dst_all.extend((owner_nodes, residue_nodes))
        cutoff_all.extend((
            pos.new_full((res_n,), self.cfg.global_anchor_radius_a),
            pos.new_full((res_n,), self.cfg.global_anchor_radius_a),
        ))

        # Fixed chemical/topological edges are never subject to radius or
        # max-neighbor pruning.  This prevents a distorted intermediate state
        # from erasing the very connectivity needed to repair it.
        ligand_bonds = _require(batch, "lig_bond_edge_index").long()
        if ligand_bonds.numel():
            ligand_cutoff = pos.new_full((ligand_bonds.shape[1],), float("inf"))
            src_all.extend((ligand_bonds[0], ligand_bonds[1]))
            dst_all.extend((ligand_bonds[1], ligand_bonds[0]))
            cutoff_all.extend((ligand_cutoff, ligand_cutoff))
        peptide_res = _require(batch, "prot_peptide_res_pair_index").long() + lig_n
        if peptide_res.numel():
            peptide_cutoff = pos.new_full((peptide_res.shape[1],), float("inf"))
            src_all.extend((peptide_res[0], peptide_res[1]))
            dst_all.extend((peptide_res[1], peptide_res[0]))
            cutoff_all.extend((peptide_cutoff, peptide_cutoff))
        atom_node_offset = lig_n + res_n + anchor_n
        global_to_local = torch.full(
            (_require(batch, "prot_atom_pos_apo").shape[0],), -1,
            dtype=torch.long, device=pos.device,
        )
        global_to_local[local_atom_index] = torch.arange(
            local_atom_index.numel(), device=pos.device
        ) + atom_node_offset
        protein_bonds = _require(batch, "prot_atom_bond_index").long()
        if protein_bonds.numel():
            mapped = global_to_local[protein_bonds]
            keep = (mapped >= 0).all(0)
            mapped = mapped[:, keep]
            if mapped.numel():
                protein_cutoff = pos.new_full((mapped.shape[1],), float("inf"))
                src_all.extend((mapped[0], mapped[1]))
                dst_all.extend((mapped[1], mapped[0]))
                cutoff_all.extend((protein_cutoff, protein_cutoff))
        local_res_nodes = _require(batch, "prot_atom_res_index").long()[local_atom_index] + lig_n
        local_atom_nodes = torch.arange(local_atom_index.numel(), device=pos.device) + atom_node_offset
        parent_distance = torch.linalg.vector_norm(
            pos[local_atom_nodes] - pos[local_res_nodes], dim=-1
        )
        # The residue representative and its CA atom can be exactly co-located;
        # a zero displacement has no SO(3) direction and is invalid for V3.
        nonzero_parent = parent_distance > 1e-7
        local_res_nodes = local_res_nodes[nonzero_parent]
        local_atom_nodes = local_atom_nodes[nonzero_parent]
        parent_distance = parent_distance[nonzero_parent]
        parent_cutoff = pos.new_full((local_atom_nodes.numel(),), float("inf"))
        src_all.extend((local_atom_nodes, local_res_nodes))
        dst_all.extend((local_res_nodes, local_atom_nodes))
        cutoff_all.extend((parent_cutoff, parent_cutoff))
        if not src_all:
            raise ValueError("DYNAMIC_V2_GRAPH_EMPTY")
        edges = torch.stack((torch.cat(src_all), torch.cat(dst_all)))
        cutoffs = torch.cat(cutoff_all)
        # A singleton anchor coincides with its owner. Route its global
        # communication through the residue itself, rather than discarding
        # the owner connection and leaving messages on an isolated duplicate.
        counts = torch.bincount(anchor_owner, minlength=anchor_n)
        singleton_res = torch.nonzero(counts[anchor_owner] == 1, as_tuple=False).flatten()
        redirect = torch.arange(pos.shape[0], device=pos.device)
        redirect[anchor_owner[singleton_res] + lig_n + res_n] = singleton_res + lig_n
        edges = redirect[edges]
        nonzero = torch.linalg.vector_norm(pos[edges[0]] - pos[edges[1]], dim=-1) > 1e-7
        edges, cutoffs = edges[:, nonzero], cutoffs[nonzero]
        # Radius and topology paths can describe the same directed edge.
        keys, inverse = torch.unique(edges[0] * pos.shape[0] + edges[1], return_inverse=True)
        merged_cutoffs = cutoffs.new_zeros(keys.numel())
        merged_cutoffs.scatter_reduce_(0, inverse, cutoffs, reduce="amax", include_self=False)
        return torch.stack((keys // pos.shape[0], keys % pos.shape[0])), merged_cutoffs

    def parameter_budget(self) -> dict[str, int | bool]:
        n = sum(p.numel() for p in self.parameters())
        return {"dynamic_parameter_n": n, "within_70_80m": self.cfg.expected_parameter_min <= n <= self.cfg.expected_parameter_max}

    def forward(self, batch: Mapping[str, object], state: DynamicV2State,
                pocket_res_mask: torch.Tensor, *,
                static_context: StaticDynamicContext | None = None,
                local_context_res_mask: torch.Tensor | None = None,
                role_res_mask: torch.Tensor | None = None) -> DynamicV2Output:
        (scalar, node_type, pos, node_batch, local_atom_index, anchor_owner,
         lig_n, res_n, anchor_n) = self._nodes(
            batch, state, pocket_res_mask, static_context,
            local_context_res_mask=local_context_res_mask,
            role_res_mask=role_res_mask,
        )
        edge_index, edge_cutoff = self._radius_graph(
            pos, node_type, node_batch, lig_n=lig_n, res_n=res_n,
            anchor_n=anchor_n, anchor_owner=anchor_owner, batch=batch,
            local_atom_index=local_atom_index,
        )
        apo_frame = _require(batch, "prot_res_frame_apo_R").to(pos)
        current_frame = so3_exp(state.prot_frame_rotation) @ apo_frame
        if (state.prot_frame_translation_raw is None
                or state.prot_frame_rotation_raw is None):
            raise ValueError("DYNAMIC_V2_INDEPENDENT_FRAME_STATE_MISSING")
        raw_frame = so3_exp(state.prot_frame_rotation_raw) @ apo_frame
        frame_vectors = torch.cat((apo_frame, current_frame,
                                   state.prot_frame_translation[..., None],
                                   raw_frame,
                                   state.prot_frame_translation_raw[..., None]), -1)
        frame_vectors = self.frame_vector_input(frame_vectors.to(scalar))
        frame_vectors = frame_vectors * _require(batch, "prot_res_frame_action_valid").to(scalar)[:, None, None]
        node_vectors = scalar.new_zeros((scalar.shape[0], 3, self.cfg.num_channels))
        node_vectors[lig_n:lig_n + res_n] = frame_vectors
        scalar, equiv = self.backbone(
            scalar, node_type, pos, edge_index, edge_cutoff, node_batch,
            vectors=node_vectors,
        )
        lig_scalar, res_scalar = scalar[:lig_n], scalar[lig_n:lig_n+res_n]
        lig_equiv, res_equiv = equiv[:lig_n], equiv[lig_n:lig_n+res_n]
        lig_batch, batch_n = _require(batch, "lig_batch").long(), int(state.t.numel())
        lig_vec = _index_mean(lig_equiv, lig_batch, batch_n)
        translation = self.lig_translation_head(lig_vec)
        rotation = self.lig_rotation_head(
            lig_scalar, lig_equiv, state.lig_atom_pos, lig_batch, batch_n,
        )
        bonds = _require(batch, "lig_torsion_rotatable_bonds").long()
        lig_group = _ptr_group_mean(
            lig_scalar, _require(batch, "lig_torsion_group_indices").long(),
            _require(batch, "lig_torsion_group_ptr").long(),
        )
        torsion_ptr = _require(batch, "lig_torsion_ptr").long()
        torsion_batch = torch.repeat_interleave(
            torch.arange(batch_n, device=lig_scalar.device), torsion_ptr[1:] - torsion_ptr[:-1]
        )
        lig_complex = _index_mean(lig_scalar, lig_batch, batch_n)[torsion_batch]
        torsion = self.lig_torsion_head(torch.cat((
            lig_scalar[bonds[:, 0]], lig_scalar[bonds[:, 1]], lig_group, lig_complex,
        ), -1)).squeeze(-1)
        frame_tr = self.prot_frame_translation_head(res_scalar, res_equiv)
        frame_rot = self.prot_frame_rotation_head(res_scalar, res_equiv)
        chi_res = _require(batch, "prot_chi_res_index").long()
        # Local atoms use their current-state V3 readout; remote atoms retain
        # the input projection and their contextual residue path. index_copy
        # preserves gradients into the local-atom backbone without new weights.
        atom_res_index = _require(batch, "prot_atom_res_index").long()
        chi_atom_scalar = self.prot_atom_input(
            _require(batch, "prot_atom_feat").to(res_scalar)
        )
        if self._angular_readout_v3:
            chi_atom_scalar = chi_atom_scalar + res_scalar[atom_res_index]
            local_scalar = (
                chi_atom_scalar[local_atom_index]
                + scalar[lig_n + res_n + anchor_n:].to(chi_atom_scalar)
            )
        else:
            local_scalar = scalar[lig_n + res_n + anchor_n:].to(chi_atom_scalar)
        chi_atom_scalar = chi_atom_scalar.index_copy(
            0, local_atom_index, local_scalar,
        )
        chi_group = _ptr_group_mean(
            chi_atom_scalar,
            _require(batch, "prot_chi_group_index").long(),
            _require(batch, "prot_chi_group_ptr").long(),
        )
        quad = _require(batch, "prot_chi_quad").long()
        qxyz = state.prot_atom_pos[quad]
        quad_dist = torch.stack((
            torch.linalg.vector_norm(qxyz[:, 0] - qxyz[:, 1], dim=-1),
            torch.linalg.vector_norm(qxyz[:, 1] - qxyz[:, 2], dim=-1),
            torch.linalg.vector_norm(qxyz[:, 2] - qxyz[:, 3], dim=-1),
            torch.linalg.vector_norm(qxyz[:, 0] - qxyz[:, 2], dim=-1),
            torch.linalg.vector_norm(qxyz[:, 1] - qxyz[:, 3], dim=-1),
            torch.linalg.vector_norm(qxyz[:, 0] - qxyz[:, 3], dim=-1),
        ), dim=-1)
        chi_axis_index = _require(batch, "prot_chi_axis").long()
        axis_vector = (state.prot_atom_pos[chi_axis_index[:, 1]]
                       - state.prot_atom_pos[chi_axis_index[:, 0]])
        axis_length = torch.linalg.vector_norm(axis_vector, dim=-1)
        if bool((axis_length <= 1e-7).any()):
            raise ValueError("DYNAMIC_V2_CHI_AXIS_DEGENERATE")
        axis = axis_vector / axis_length[:, None]
        res_vectors = res_equiv[chi_res, 1:4, :]
        axis_projection = torch.einsum(
            "ni,nic->nc", axis.to(res_vectors), res_vectors,
        )

        chi_n = int(chi_res.numel())
        group_ptr = _require(batch, "prot_chi_group_ptr").long()
        group_index = _require(batch, "prot_chi_group_index").long()
        group_owner = torch.repeat_interleave(
            torch.arange(chi_n, device=group_ptr.device),
            group_ptr[1:] - group_ptr[:-1],
        )
        # Local atoms retain atom-level Equiformer vectors. Remote atoms reuse
        # their owner's all-residue vector representation; this keeps global
        # chi coverage without adding every protein atom to the backbone.
        if self._angular_readout_v3:
            atom_vectors = res_equiv[atom_res_index, 1:4, :].clone()
            local_vectors = (
                atom_vectors[local_atom_index]
                + equiv[lig_n + res_n + anchor_n:, 1:4, :]
            )
        else:
            atom_vectors = res_equiv.new_zeros((
                state.prot_atom_pos.shape[0], 3, self.cfg.num_channels,
            ))
            local_vectors = equiv[lig_n + res_n + anchor_n:, 1:4, :]
        atom_vectors = atom_vectors.index_copy(0, local_atom_index, local_vectors)
        member_relative = (
            state.prot_atom_pos[group_index]
            - state.prot_atom_pos[chi_axis_index[group_owner, 0]]
        )
        group_scale = _index_mean(
            torch.linalg.vector_norm(member_relative, dim=-1)[:, None],
            group_owner, chi_n,
        ).clamp_min(1e-6)
        member_scaled = member_relative / group_scale[group_owner]
        group_atom_vectors = atom_vectors[group_index]
        member_moment = torch.cross(
            member_scaled.to(group_atom_vectors)[:, :, None].expand_as(group_atom_vectors),
            group_atom_vectors, dim=1,
        )
        member_moment = torch.einsum(
            "ni,nic->nc", axis[group_owner].to(member_moment), member_moment,
        )
        group_moment = _index_mean(member_moment, group_owner, chi_n)
        axial = (member_relative * axis[group_owner]).sum(dim=-1)
        radial = torch.linalg.vector_norm(
            member_relative - axial[:, None] * axis[group_owner], dim=-1,
        )
        group_geometry = _index_mean(torch.stack((
            torch.log1p(radial), torch.log1p(axial.abs()),
        ), dim=-1), group_owner, chi_n)

        apo_angle = _require(batch, "prot_chi_apo_rad").to(state.prot_chi)
        current_angle = apo_angle + state.prot_chi
        period = _require(batch, "prot_chi_period_rad").to(state.prot_chi)
        if bool((period <= 0).any()):
            raise ValueError("DYNAMIC_V2_CHI_PERIOD_NONPOSITIVE")
        apo_periodic = 2.0 * math.pi * apo_angle / period
        current_periodic = 2.0 * math.pi * current_angle / period
        chi_geometry = torch.cat((
            quad_dist.to(res_scalar), group_geometry.to(res_scalar),
            (period / (2.0 * math.pi))[:, None].to(res_scalar),
            torch.stack((torch.sin(apo_angle), torch.cos(apo_angle),
                         torch.sin(current_angle), torch.cos(current_angle),
                         torch.sin(apo_periodic), torch.cos(apo_periodic),
                         torch.sin(current_periodic), torch.cos(current_periodic)), dim=-1).to(res_scalar),
        ), dim=-1)
        chi_context = torch.cat((
            res_scalar[chi_res], chi_group, axis_projection,
            group_moment.to(res_scalar),
        ), dim=-1)
        if self._angular_readout_v3:
            bond_center = 0.5 * (
                state.prot_atom_pos[chi_axis_index[:, 0]]
                + state.prot_atom_pos[chi_axis_index[:, 1]]
            )
            reference_vector = qxyz[:, 3] - qxyz[:, 2]
            reference_vector = reference_vector - (
                reference_vector * axis
            ).sum(dim=-1)[:, None] * axis
            reference_length = torch.linalg.vector_norm(reference_vector, dim=-1)
            chi_action_valid = _require(batch, "prot_chi_action_valid").bool()
            if bool(((reference_length <= 1e-7) & chi_action_valid).any()):
                raise ValueError("DYNAMIC_V2_CHI_REFERENCE_DEGENERATE")
            reference = reference_vector / reference_length.clamp_min(1e-7)[:, None]
            chi_batch = _require(batch, "res_batch").long()[chi_res]
            ligand_interaction = self.prot_chi_head.ligand_interaction(
                lig_scalar, lig_equiv[:, 1:4, :], state.lig_atom_pos,
                lig_batch, bond_center, axis, reference, chi_batch,
            )
            group_codes = group_owner * state.prot_atom_pos.shape[0] + group_index
            protein_interaction = self.prot_chi_head.protein_interaction(
                chi_atom_scalar, atom_vectors, state.prot_atom_pos,
                _require(batch, "prot_atom_batch").long(),
                bond_center, axis, reference, chi_batch,
                excluded_codes=group_codes,
                axis_atom_index=chi_axis_index,
            )
            chi = self.prot_chi_head(
                chi_context, chi_geometry,
                _require(batch, "prot_chi_order"),
                _require(batch, "prot_chi_symmetry_class"),
                ligand_interaction, protein_interaction,
            )
        else:
            chi = self.prot_chi_head(
                chi_context, chi_geometry,
                _require(batch, "prot_chi_order"),
                _require(batch, "prot_chi_symmetry_class"),
            )
        torsion = torsion * _require(batch, "lig_torsion_action_valid").to(torsion)
        frame_mask = _require(batch, "prot_res_frame_action_valid").to(frame_tr)[:, None]
        chi = chi * _require(batch, "prot_chi_action_valid").to(chi)
        return DynamicV2Output(translation, rotation, torsion,
                               frame_tr * frame_mask, frame_rot * frame_mask, chi,
                               scalar, equiv,
                               {"node_n": int(pos.shape[0]),
                                "edge_n": int(edge_index.shape[1]),
                                "local_atom_n": int(local_atom_index.numel()),
                                "local_res_n": int(torch.unique(_require(batch, "prot_atom_res_index")[local_atom_index]).numel())})
