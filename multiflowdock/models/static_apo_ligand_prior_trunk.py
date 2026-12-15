from __future__ import annotations

"""Route-free global-distogram Static Trunk.

The trunk sees only apo receptor information and a seed ligand conformer.
Its global ligand-residue distance branch is evaluated before any protein-
ligand sparse selection. The predicted distogram defines whole-protein residue
retrieval, the Broad context, and the sparse interface. Shared sparse cross
blocks then refine the selected high-resolution interface representation.
"""

import math
from contextlib import nullcontext
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .static_global_pair_mixer import GlobalFactorizedPairMixer
from .static_local_pairformer import LocalHeteroPairformer, ligand_seed_geometry_reliability
from .static_trunk_blocks import InvariantTokenPairBlock, SparseCrossConstraintBlock, scatter_mean, scatter_sum
from .static_trunk_scoring import (
    gaussian_distance_proximity_kernel,
    pair_proximity_from_distogram,
    selector_score_for_topk,
)
from .static_trunk_types import StaticApoLigandPriorOutput
from .static_center import StaticCenterHead


def _rbf(distance: torch.Tensor, *, n: int = 16, dmax: float = 24.0) -> torch.Tensor:
    d = distance.to(torch.float32).view(-1, 1)
    centers = torch.linspace(0.0, float(dmax), int(n), device=d.device, dtype=d.dtype).view(1, -1)
    width = float(dmax) / max(int(n) - 1, 1)
    return torch.exp(-0.5 * ((d - centers) / max(width, 1e-4)) ** 2)


def _edge_distance(pos: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return pos.new_zeros((0,))
    src, dst = edge_index[0].long(), edge_index[1].long()
    return (pos[src].to(torch.float32) - pos[dst].to(torch.float32)).norm(dim=-1)


class StaticApoLigandPriorTrunk(nn.Module):
    """Global pocket discovery followed by recycled sparse interface refinement."""

    DEFAULT_GLOBAL_DISTANCE_CENTERS = (
        2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
        10.0, 11.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0,
        24.0, 26.0, 28.0, 30.0, 32.0, 36.0, 40.0, 48.0,
    )

    def __init__(
        self,
        *,
        hidden: int = 256,
        pair_hidden: int = 160,
        context_hidden: int = 224,
        protein_layers: int = 8,
        ligand_layers: int = 6,
        cross_layers: int = 8,
        max_refined_edges: int = 768,
        recycle_steps: int = 3,
        recycle_detach: bool = True,
        intra_recycle_steps: Optional[int] = None,
        global_recycle_steps: int = 1,
        sparse_recycle_steps: Optional[int] = None,
        global_recycle_detach: bool = True,
        global_recycle_full_grad: bool = False,
        global_recycle_feedback_hidden: int = 320,
        global_recycle_feedback_dropout: float = 0.10,
        global_recycle_feedback_chunk_size: int = 4096,
        global_recycle_pair_scale: float = 0.01,
        global_recycle_distance_scale: float = 0.01,
        global_recycle_route_scale: float = 0.01,
        checkpoint_cross_blocks: bool = True,
        checkpoint_protein_tail: bool = True,
        rbf_n: int = 16,
        distance_bins: int = 8,
        global_distance_bin_centers: Sequence[float] = DEFAULT_GLOBAL_DISTANCE_CENTERS,
        global_distogram_rank: int = 24,
        global_distogram_chunk_size: int = 128,
        global_route_topm: int = 4,
        global_route_sigma: float = 8.0,
        global_route_residue_quota: float = 0.30,
        residue_proximity_cutoff: float = 8.0,
        residue_proximity_softness: float = 1.0,
        ligand_spatial_k: int = 12,
        ligand_spatial_radius: float = 8.0,
        ligand_geometry_dropout: float = 0.20,
        ligand_torsion_path_decay: float = 0.70,
        global_pair_mixer_layers: int = 4,
        global_pair_mixer_hidden: int = 128,
        global_pair_mixer_transition_mult: int = 4,
        global_pair_mixer_dropout: float = 0.0,
        global_pair_mixer_residual_scale: float = 0.01,
        global_pair_mixer_checkpointing: bool = True,
        global_pair_mixer_token_chunk_size: int = 16,
        global_pair_mixer_edge_chunk_size: int = 2048,
        global_pair_mixer_residue_k: int = 24,
        pairformer_layers: int = 6,
        pairformer_heads: int = 4,
        pairformer_triangle_hidden: int = 32,
        pairformer_attention_chunk_size: int = 16,
        pairformer_broad_min_res: int = 96,
        pairformer_broad_max_res: int = 192,
        pairformer_broad_res_fraction: float = 0.30,
        pairformer_activation_checkpointing: bool = True,
        pocket_pooling: str = "topk_mean",
        pocket_pool_topm: int = 4,
        workspace8_enabled: bool = False,
        workspace8_head_variant: str = "small_v1",
        workspace8_threshold_logit: float = 0.0,
        workspace8_selector_protocol: str = "threshold_v1",
        workspace8_tau_low_logit: float = -0.5,
        nci_types: int = 14,
        center_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.pair_hidden = int(pair_hidden)
        self.context_hidden = int(context_hidden)
        self.max_refined_edges = int(max(32, max_refined_edges))
        self.recycle_steps = int(max(1, recycle_steps))
        self.intra_recycle_steps = int(max(1, self.recycle_steps if intra_recycle_steps is None else intra_recycle_steps))
        self.global_recycle_steps = int(max(1, global_recycle_steps))
        self.sparse_recycle_steps = int(max(1, self.recycle_steps if sparse_recycle_steps is None else sparse_recycle_steps))
        self.recycle_detach = bool(recycle_detach)
        self.global_recycle_full_grad = bool(global_recycle_full_grad)
        self.global_recycle_detach = bool(global_recycle_detach) and not self.global_recycle_full_grad
        if not self.global_recycle_full_grad and not self.global_recycle_detach:
            raise ValueError(
                "Static Global Belief Recycle requires global_recycle_detach=1 when "
                "global_recycle_full_grad=0; otherwise earlier no-grad passes cannot "
                "safely feed the final differentiable pass."
            )
        self.global_recycle_feedback_chunk_size = int(max(1, global_recycle_feedback_chunk_size))
        self.checkpoint_cross_blocks = bool(checkpoint_cross_blocks)
        self.checkpoint_protein_tail = bool(checkpoint_protein_tail)
        self.rbf_n = int(max(4, rbf_n))
        self.chem_compat_dim = 8
        self.global_distogram_rank = int(max(4, global_distogram_rank))
        self.global_distogram_chunk_size = int(max(1, global_distogram_chunk_size))
        self.global_route_topm = int(max(1, global_route_topm))
        self.global_route_sigma = float(max(1e-3, global_route_sigma))
        self.global_route_residue_quota = float(min(0.75, max(0.0, global_route_residue_quota)))
        self.residue_proximity_cutoff = float(max(1e-3, residue_proximity_cutoff))
        self.residue_proximity_softness = float(max(1e-3, residue_proximity_softness))
        self.ligand_spatial_k = int(max(0, ligand_spatial_k))
        self.ligand_spatial_radius = float(max(1.0, ligand_spatial_radius))
        self.ligand_geometry_dropout = float(min(0.95, max(0.0, ligand_geometry_dropout)))
        self.ligand_torsion_path_decay = float(max(0.0, ligand_torsion_path_decay))
        self.global_pair_mixer_residue_k = int(max(1, global_pair_mixer_residue_k))
        self.pairformer_broad_min_res = int(max(1, pairformer_broad_min_res))
        self.pairformer_broad_max_res = int(max(self.pairformer_broad_min_res, pairformer_broad_max_res))
        self.pairformer_broad_res_fraction = float(min(1.0, max(0.01, pairformer_broad_res_fraction)))
        self.pairformer_activation_checkpointing = bool(pairformer_activation_checkpointing)
        self.pocket_pooling = str(pocket_pooling).strip().lower()
        if self.pocket_pooling not in {
            "max", "topk_mean", "normalized_logsumexp", "normalized_noisy_or"
        }:
            raise ValueError(f"Unsupported Static pocket pooling: {self.pocket_pooling!r}")
        self.pocket_pool_topm = int(max(1, pocket_pool_topm))
        self.workspace8_enabled = bool(workspace8_enabled)
        self.workspace8_head_variant = str(workspace8_head_variant).strip().lower()
        if self.workspace8_head_variant not in {"small_v1", "capacity_upper_bound_v1"}:
            raise ValueError(
                "Unsupported Workspace8 head variant: "
                f"{self.workspace8_head_variant!r}"
            )
        self.workspace8_threshold_logit = float(workspace8_threshold_logit)
        self.workspace8_selector_protocol = str(workspace8_selector_protocol).strip().lower()
        if self.workspace8_selector_protocol not in {"threshold_v1", "recall_safety_v1"}:
            raise ValueError(
                "Unsupported Workspace8 selector protocol: "
                f"{self.workspace8_selector_protocol!r}"
            )
        self.workspace8_tau_low_logit = float(workspace8_tau_low_logit)
        self.nci_types = int(max(1, nci_types))

        centers = torch.as_tensor(tuple(float(x) for x in global_distance_bin_centers), dtype=torch.float32)
        if centers.ndim != 1 or int(centers.numel()) < 4:
            raise ValueError("global_distance_bin_centers must contain at least four values.")
        if not bool(torch.isfinite(centers).all()) or not bool((centers[1:] > centers[:-1]).all()):
            raise ValueError("global_distance_bin_centers must be finite and strictly increasing.")
        self.global_distance_bins = int(centers.numel())

        # These module names intentionally preserve reusable tensors from the
        # previous checkpoint. Removed selector/readout modules are not kept.
        self.protein_input = nn.LazyLinear(self.hidden)
        self.ligand_input = nn.LazyLinear(self.hidden)
        # ESM is projected exactly once from its full embedding. The caller must
        # not concatenate ESM into ``prot_res_feat`` as a second path.
        self.esm_input = nn.Sequential(
            nn.LazyLinear(self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
        )
        self.protein_edge_init = nn.Sequential(
            nn.Linear(self.rbf_n, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        self.ligand_edge_init = nn.Sequential(
            nn.Linear(self.rbf_n + 2, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        # Preserve the legacy bond-distance path and add chemistry/internal
        # geometry as cold-start residuals, so run9 tensors remain reusable.
        self.ligand_bond_attr_adapter = nn.Sequential(
            nn.Linear(7, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        nn.init.zeros_(self.ligand_bond_attr_adapter[-1].weight)
        nn.init.zeros_(self.ligand_bond_attr_adapter[-1].bias)
        self.ligand_spatial_edge_init = nn.Sequential(
            nn.Linear(self.rbf_n + 2, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        self.ligand_geometry_single_update = nn.Linear(self.pair_hidden, self.hidden)
        self.ligand_geometry_residual_scale = nn.Parameter(torch.full((1,), 0.01))
        self.protein_blocks = nn.ModuleList(
            [InvariantTokenPairBlock(self.hidden, self.pair_hidden) for _ in range(int(protein_layers))]
        )
        self.ligand_blocks = nn.ModuleList(
            [InvariantTokenPairBlock(self.hidden, self.pair_hidden) for _ in range(int(ligand_layers))]
        )

        # Route-free global distogram.
        self.global_lig_context = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, 768),
            nn.SiLU(),
            nn.Linear(768, self.context_hidden),
        )
        self.global_res_context = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, 768),
            nn.SiLU(),
            nn.Linear(768, self.context_hidden),
        )
        self.global_lig_bin_proj = nn.Linear(
            self.context_hidden, self.global_distance_bins * self.global_distogram_rank
        )
        self.global_res_bin_proj = nn.Linear(
            self.context_hidden, self.global_distance_bins * self.global_distogram_rank
        )
        self.global_chem_bin_bias = nn.Linear(self.chem_compat_dim, self.global_distance_bins)
        self.global_bin_bias = nn.Parameter(torch.zeros((self.global_distance_bins,), dtype=torch.float32))
        nn.init.zeros_(self.global_chem_bin_bias.weight)
        nn.init.zeros_(self.global_chem_bin_bias.bias)
        self.global_distogram_to_pair = nn.Sequential(
            nn.LayerNorm(self.global_distance_bins),
            nn.Linear(self.global_distance_bins, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        self.global_pair_mixer = GlobalFactorizedPairMixer(
            single_hidden=self.hidden,
            pair_hidden=self.pair_hidden,
            distance_bins=self.global_distance_bins,
            chem_dim=self.chem_compat_dim,
            edge_feature_dim=self.rbf_n + 2,
            layers=int(max(1, global_pair_mixer_layers)),
            factor_hidden=int(max(8, global_pair_mixer_hidden)),
            transition_mult=int(max(2, global_pair_mixer_transition_mult)),
            dropout=float(max(0.0, global_pair_mixer_dropout)),
            residual_scale=float(global_pair_mixer_residual_scale),
            activation_checkpointing=bool(global_pair_mixer_checkpointing),
            token_chunk_size=int(max(1, global_pair_mixer_token_chunk_size)),
            edge_chunk_size=int(max(1, global_pair_mixer_edge_chunk_size)),
        )

        feedback_hidden = int(max(self.pair_hidden, global_recycle_feedback_hidden))
        self.global_recycle_pair_adapter = nn.Sequential(
            nn.LayerNorm(self.pair_hidden),
            nn.Linear(self.pair_hidden, feedback_hidden),
            nn.SiLU(),
            nn.Linear(feedback_hidden, self.pair_hidden),
        )
        self.global_recycle_distance_adapter = nn.Sequential(
            nn.LayerNorm(self.global_distance_bins),
            nn.Linear(self.global_distance_bins, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        self.global_recycle_route_adapter = nn.Sequential(
            nn.Linear(2, self.pair_hidden),
            nn.SiLU(),
            nn.Linear(self.pair_hidden, self.pair_hidden),
        )
        self.global_recycle_feedback_dropout = nn.Dropout(
            float(min(0.95, max(0.0, global_recycle_feedback_dropout)))
        )
        self.global_recycle_pair_scale = nn.Parameter(torch.full((1,), float(global_recycle_pair_scale)))
        self.global_recycle_distance_scale = nn.Parameter(torch.full((1,), float(global_recycle_distance_scale)))
        self.global_recycle_route_scale = nn.Parameter(torch.full((1,), float(global_recycle_route_scale)))
        # Heavy triangle/attention operations are bounded to the label-free
        # broad pocket selected from the route-free global distogram.
        self.local_pairformer = LocalHeteroPairformer(
            single_hidden=self.hidden,
            pair_hidden=self.pair_hidden,
            distance_bins=self.global_distance_bins,
            chem_dim=self.chem_compat_dim,
            layers=int(max(1, pairformer_layers)),
            heads=int(max(1, pairformer_heads)),
            triangle_hidden=int(max(4, pairformer_triangle_hidden)),
            rbf_n=self.rbf_n,
            attention_chunk_size=int(max(1, pairformer_attention_chunk_size)),
            ligand_geometry_dropout=self.ligand_geometry_dropout,
            ligand_spatial_radius=self.ligand_spatial_radius,
            ligand_torsion_path_decay=self.ligand_torsion_path_decay,
            activation_checkpointing=self.pairformer_activation_checkpointing,
        )
        self.local_pairformer_bridge_scale = nn.Parameter(torch.full((1,), 0.10))
        # V6C: a deliberately small, independent admission readout.  Distance
        # logits retain their continuous-geometry semantics; this head answers
        # only whether a Pairformer pair should enter the local workspace.
        if not self.workspace8_enabled:
            self.workspace8_pair_head = None
        elif self.workspace8_head_variant == "small_v1":
            self.workspace8_pair_head = nn.Sequential(
                nn.LayerNorm(self.pair_hidden),
                nn.Linear(self.pair_hidden, max(1, self.pair_hidden // 2)),
                nn.SiLU(),
                nn.Linear(max(1, self.pair_hidden // 2), 1),
            )
        else:
            # Introduced as the fixed64 capacity upper-bound probe and promoted
            # to the formal Phase-II readout after the matched C/D result.
            self.workspace8_pair_head = nn.Sequential(
                nn.LayerNorm(self.pair_hidden),
                nn.Linear(self.pair_hidden, 512),
                nn.SiLU(),
                nn.Linear(512, 256),
                nn.SiLU(),
                nn.Linear(256, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )

        # Sparse interface refinement. cross_init keeps its old shape so useful
        # checkpoint tensors remain loadable, but its two scalar inputs are now
        # distance-derived residue route and pair proximity.
        self.cross_init = nn.Sequential(
            nn.Linear(2 * self.hidden + 2 * self.context_hidden + 2 + self.chem_compat_dim, 1024),
            nn.SiLU(),
            nn.Linear(1024, self.pair_hidden),
        )
        self.cross_blocks = nn.ModuleList(
            [SparseCrossConstraintBlock(self.hidden, self.pair_hidden) for _ in range(int(cross_layers))]
        )
        self.recycle_single = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, 1024),
            nn.SiLU(),
            nn.Linear(1024, self.hidden),
        )
        self.sparse_recycle_single = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, 1024),
            nn.SiLU(),
            nn.Linear(1024, self.hidden),
        )
        self.recycle_pair = nn.Sequential(
            nn.LayerNorm(self.pair_hidden),
            nn.Linear(self.pair_hidden, 1024),
            nn.SiLU(),
            nn.Linear(1024, self.pair_hidden),
        )
        self.sparse_distance_residual = nn.Sequential(
            nn.LayerNorm(self.pair_hidden),
            nn.Linear(self.pair_hidden, 512),
            nn.SiLU(),
            nn.Linear(512, self.global_distance_bins),
        )
        # Small, not zero: sparse Cross Blocks must receive distance gradients
        # from the first optimizer step. This branch is new in the migration,
        # so exact legacy-output preservation is neither possible nor useful.
        nn.init.normal_(self.sparse_distance_residual[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.sparse_distance_residual[-1].bias)

        # The 8-bin view remains a deterministic public compatibility view for
        # Static Fusion and separately trained terminal scorers.
        self.register_buffer("distance_bin_centers", torch.linspace(2.0, 10.0, int(distance_bins)), persistent=True)
        self.register_buffer("global_distance_bin_centers", centers, persistent=True)
        self.register_buffer(
            "global_route_kernel",
            gaussian_distance_proximity_kernel(
                centers,
                sigma=self.global_route_sigma,
            ),
            persistent=True,
        )
        self.register_buffer(
            "global_contact_kernel",
            torch.sigmoid(
                (self.residue_proximity_cutoff - centers)
                / self.residue_proximity_softness
            ),
            persistent=True,
        )

        # Construct last: enabling this head must not perturb legacy initializers.
        self.center_head = (StaticCenterHead(self.hidden, self.pair_hidden,
                                             self.global_distance_bins)
                            if center_enabled else None)

    @staticmethod
    def _empty_edges(device: torch.device) -> torch.Tensor:
        return torch.zeros((2, 0), device=device, dtype=torch.long)

    def _build_lig_edges(
        self,
        pos_seed: torch.Tensor,
        bond_edge_index: torch.Tensor,
        bond_edge_attr: Optional[torch.Tensor],
        atom_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = pos_seed.device
        if torch.is_tensor(bond_edge_index) and bond_edge_index.numel() > 0:
            bond_edge = bond_edge_index.to(device=device, dtype=torch.long)
            bond_dist = _edge_distance(pos_seed, bond_edge)
            bond_extra = torch.stack(
                [torch.ones_like(bond_dist), (bond_dist < 2.2).to(bond_dist.dtype)], dim=-1
            )
            bond_pair = self.ligand_edge_init(
                torch.cat([_rbf(bond_dist, n=self.rbf_n), bond_extra], dim=-1)
            )
            if (
                torch.is_tensor(bond_edge_attr)
                and bond_edge_attr.ndim == 2
                and int(bond_edge_attr.shape[0]) == int(bond_edge.shape[1])
            ):
                attr = bond_edge_attr.to(device=device, dtype=torch.float32)
                if int(attr.shape[1]) < 7:
                    attr = torch.nn.functional.pad(attr, (0, 7 - int(attr.shape[1])))
                bond_pair = bond_pair + self.ligand_bond_attr_adapter(attr[:, :7]).to(bond_pair.dtype)
        else:
            bond_edge = self._empty_edges(device)
            bond_pair = pos_seed.new_zeros((0, self.pair_hidden))

        # The reused ligand topology blocks keep exactly the legacy covalent
        # edge set. Seed-conformer spatial edges are encoded separately below
        # and injected through a small cold-start residual gate.
        return bond_edge, bond_pair

    def _build_ligand_geometry_residual(
        self,
        pos_seed: torch.Tensor,
        bond_edge_index: Optional[torch.Tensor],
        rotatable_bonds: Optional[torch.Tensor],
        atom_batch: torch.Tensor,
    ) -> torch.Tensor:
        atom_n = int(pos_seed.shape[0])
        residual_pair = pos_seed.new_zeros((atom_n, self.pair_hidden))
        if self.ligand_spatial_k <= 0 or atom_n <= 1:
            return self.ligand_geometry_single_update(residual_pair)
        atom_batch = atom_batch.to(device=pos_seed.device, dtype=torch.long)
        for batch_id in torch.unique(atom_batch).detach().cpu().tolist():
            ids = torch.nonzero(atom_batch == int(batch_id), as_tuple=False).view(-1)
            local_n = int(ids.numel())
            if local_n <= 1:
                continue
            local_bond, _ = self._local_edge_view(bond_edge_index, ids)
            rot_edge = None
            if torch.is_tensor(rotatable_bonds) and rotatable_bonds.numel() > 0:
                rot_view, _ = self._local_edge_view(rotatable_bonds.to(torch.long).view(-1, 2).T, ids)
                rot_edge = rot_view.T
            local_pos = pos_seed[ids].to(torch.float32)
            distance = torch.cdist(local_pos, local_pos)
            covalent = torch.zeros((local_n, local_n), device=pos_seed.device, dtype=torch.bool)
            if local_bond.numel():
                covalent[local_bond[0], local_bond[1]] = True
                covalent[local_bond[1], local_bond[0]] = True
            reliability = ligand_seed_geometry_reliability(
                local_n,
                local_bond,
                rot_edge,
                device=pos_seed.device,
                torsion_path_decay=self.ligand_torsion_path_decay,
            )
            candidate = (
                (distance <= self.ligand_spatial_radius)
                & (~covalent)
                & (~torch.eye(local_n, device=pos_seed.device, dtype=torch.bool))
                & (reliability > 0.0)
            )
            ranked_distance = distance.masked_fill(~candidate, float("inf"))
            k = min(self.ligand_spatial_k, local_n - 1)
            values, index = torch.topk(ranked_distance, k=k, dim=1, largest=False)
            keep = torch.isfinite(values)
            row = torch.arange(local_n, device=pos_seed.device)[:, None].expand_as(index)
            src_local, dst_local = row[keep], index[keep]
            if src_local.numel() == 0:
                continue
            edge_reliability = reliability[src_local, dst_local]
            if self.training and self.ligand_geometry_dropout > 0.0:
                keep_geometry = torch.rand_like(edge_reliability) >= self.ligand_geometry_dropout
                src_local = src_local[keep_geometry]
                dst_local = dst_local[keep_geometry]
                edge_reliability = edge_reliability[keep_geometry]
            if src_local.numel() == 0:
                continue
            edge_distance = distance[src_local, dst_local]
            spatial_feature = torch.cat(
                [
                    _rbf(edge_distance, n=self.rbf_n),
                    torch.zeros_like(edge_distance[:, None]),
                    edge_reliability[:, None],
                ],
                dim=-1,
            )
            message = self.ligand_spatial_edge_init(spatial_feature)
            pooled = scatter_mean(message, src_local, local_n)
            residual_pair = residual_pair.index_copy(0, ids, pooled.to(residual_pair.dtype))
        return self.ligand_geometry_single_update(residual_pair)

    def _global_mixer_ligand_edges(
        self,
        pos_seed: torch.Tensor,
        bond_edge_index: Optional[torch.Tensor],
        rotatable_bonds: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build invariant covalent + reliability-gated spatial mixer edges."""
        atom_n = int(pos_seed.shape[0])
        device = pos_seed.device
        if atom_n <= 1:
            return self._empty_edges(device), pos_seed.new_zeros((0, self.rbf_n + 2))
        if torch.is_tensor(bond_edge_index) and bond_edge_index.numel() > 0:
            bond = bond_edge_index.to(device=device, dtype=torch.long).view(2, -1)
            valid = (
                (bond[0] >= 0) & (bond[0] < atom_n)
                & (bond[1] >= 0) & (bond[1] < atom_n)
            )
            bond = bond[:, valid]
        else:
            bond = self._empty_edges(device)
        distance = torch.cdist(pos_seed.to(torch.float32), pos_seed.to(torch.float32))
        covalent = torch.zeros((atom_n, atom_n), device=device, dtype=torch.bool)
        if bond.numel():
            covalent[bond[0], bond[1]] = True
            covalent[bond[1], bond[0]] = True
        reliability = ligand_seed_geometry_reliability(
            atom_n,
            bond,
            rotatable_bonds,
            device=device,
            torsion_path_decay=self.ligand_torsion_path_decay,
        )
        spatial = (
            (distance <= self.ligand_spatial_radius)
            & (~covalent)
            & (~torch.eye(atom_n, device=device, dtype=torch.bool))
            & (reliability > 0.0)
        )
        ranked = distance.masked_fill(~spatial, float("inf"))
        k = min(max(self.ligand_spatial_k, 0), atom_n - 1)
        if k > 0:
            value, index = torch.topk(ranked, k=k, dim=1, largest=False)
            keep = torch.isfinite(value)
            row = torch.arange(atom_n, device=device)[:, None].expand_as(index)
            # Message aggregation is destination-based.  Emit nearest-neighbor
            # -> center edges so every ligand atom receives from the spatial
            # neighbors it selected, rather than from atoms that happened to
            # select it as one of their neighbors.
            spatial_src, spatial_dst = index[keep], row[keep]
            if self.training and self.ligand_geometry_dropout > 0.0 and spatial_src.numel():
                geometry_keep = torch.rand((spatial_src.numel(),), device=device) >= self.ligand_geometry_dropout
                spatial_src, spatial_dst = spatial_src[geometry_keep], spatial_dst[geometry_keep]
        else:
            spatial_src = torch.zeros((0,), device=device, dtype=torch.long)
            spatial_dst = torch.zeros((0,), device=device, dtype=torch.long)
        spatial_edge = torch.stack([spatial_src, spatial_dst], dim=0)
        edge = torch.cat([bond, spatial_edge], dim=1)
        if edge.numel() == 0:
            return edge, pos_seed.new_zeros((0, self.rbf_n + 2))
        edge_distance = distance[edge[0], edge[1]]
        covalent_flag = torch.cat(
            [torch.ones((bond.shape[1],), device=device), torch.zeros((spatial_edge.shape[1],), device=device)]
        )
        edge_reliability = torch.cat(
            [
                torch.ones((bond.shape[1],), device=device),
                reliability[spatial_src, spatial_dst] if spatial_src.numel() else torch.zeros((0,), device=device),
            ]
        )
        feature = torch.cat(
            [
                _rbf(edge_distance, n=self.rbf_n),
                covalent_flag[:, None],
                edge_reliability[:, None],
            ],
            dim=-1,
        )
        return edge, feature

    def _global_mixer_residue_edges(
        self, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a bounded apo-coordinate 24-NN graph without an R x R activation.

        Pair reasoning consumes only the returned sparse edges.  Distances are
        computed in residue chunks so large receptors never materialize a
        persistent dense residue-pair representation.
        """
        residue_n = int(pos.shape[0])
        if residue_n <= 1:
            return self._empty_edges(pos.device), pos.new_zeros((0, self.rbf_n + 2))
        k = min(self.global_pair_mixer_residue_k, residue_n - 1)
        src_parts: list[torch.Tensor] = []
        dst_parts: list[torch.Tensor] = []
        dist_parts: list[torch.Tensor] = []
        pos32 = pos.to(torch.float32)
        chunk = max(1, self.global_distogram_chunk_size)
        for start in range(0, residue_n, chunk):
            end = min(residue_n, start + chunk)
            distance = torch.cdist(pos32[start:end], pos32)
            local_row = torch.arange(end - start, device=pos.device)
            global_row = torch.arange(start, end, device=pos.device)
            distance[local_row, global_row] = float("inf")
            value, index = torch.topk(distance, k=k, dim=1, largest=False)
            # _SparseAxisUpdate accumulates into dst.  KNN semantics are
            # therefore neighbor -> center: each center residue receives the
            # messages from its own selected 24-NN set.
            src_parts.append(index.reshape(-1))
            dst_parts.append(global_row[:, None].expand_as(index).reshape(-1))
            dist_parts.append(value.reshape(-1))
        src = torch.cat(src_parts)
        dst = torch.cat(dst_parts)
        edge_distance = torch.cat(dist_parts)
        edge_index = torch.stack([src, dst], dim=0)
        feature = torch.cat(
            [
                _rbf(edge_distance, n=self.rbf_n),
                torch.zeros_like(edge_distance[:, None]),
                torch.ones_like(edge_distance[:, None]),
            ],
            dim=-1,
        )
        return edge_index, feature

    @staticmethod
    def _local_edge_view(
        edge_index: Optional[torch.Tensor],
        token_ids: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not torch.is_tensor(edge_index) or edge_index.numel() == 0 or token_ids.numel() == 0:
            return token_ids.new_zeros((2, 0)), None
        size = max(int(token_ids.max().item()) + 1, 1)
        inverse = token_ids.new_full((size,), -1)
        inverse[token_ids] = torch.arange(int(token_ids.numel()), device=token_ids.device)
        src = edge_index[0].to(device=token_ids.device, dtype=torch.long)
        dst = edge_index[1].to(device=token_ids.device, dtype=torch.long)
        in_range = (src >= 0) & (src < size) & (dst >= 0) & (dst < size)
        keep = torch.zeros_like(in_range)
        valid_index = torch.nonzero(in_range, as_tuple=False).view(-1)
        if valid_index.numel():
            keep[valid_index] = (
                (inverse[src[valid_index]] >= 0) & (inverse[dst[valid_index]] >= 0)
            )
        local = torch.stack([inverse[src[keep]], inverse[dst[keep]]], dim=0)
        local_attr = None
        if torch.is_tensor(edge_attr) and edge_attr.ndim >= 1 and int(edge_attr.shape[0]) == int(src.numel()):
            local_attr = edge_attr.to(device=token_ids.device)[keep]
        return local, local_attr

    def _select_broad_residues(self, route: torch.Tensor) -> torch.Tensor:
        residue_n = int(route.numel())
        if residue_n == 0:
            return route.new_zeros((0,), dtype=torch.long)
        target = int(math.ceil(self.pairformer_broad_res_fraction * residue_n))
        target = min(residue_n, max(self.pairformer_broad_min_res, target))
        target = min(target, self.pairformer_broad_max_res)
        return torch.topk(route, k=target, sorted=True).indices

    def _build_res_edges(
        self, pos: torch.Tensor, edge_index: Optional[torch.Tensor], res_batch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if edge_index is None or edge_index.numel() == 0:
            edges: list[torch.Tensor] = []
            for b in torch.unique(res_batch.to(torch.long), sorted=True).tolist():
                ids = torch.nonzero(res_batch == int(b), as_tuple=False).view(-1)
                if ids.numel() <= 1:
                    continue
                k = min(24, int(ids.numel()) - 1)
                d = torch.cdist(pos[ids].to(torch.float32), pos[ids].to(torch.float32))
                d.fill_diagonal_(float("inf"))
                nn_idx = torch.topk(d, k=k, dim=1, largest=False).indices
                dst = ids[:, None].expand(-1, k).reshape(-1)
                src = ids[nn_idx.reshape(-1)]
                edges.append(torch.stack([src, dst], dim=0))
            edge = torch.cat(edges, dim=1) if edges else self._empty_edges(pos.device)
        else:
            edge = edge_index.to(device=pos.device, dtype=torch.long)
        return edge, self.protein_edge_init(_rbf(_edge_distance(pos, edge), n=self.rbf_n))

    def _run_single_blocks(
        self,
        protein: torch.Tensor,
        ligand: torch.Tensor,
        res_edge: torch.Tensor,
        res_pair: torch.Tensor,
        lig_edge: torch.Tensor,
        lig_pair: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        for idx, block in enumerate(self.protein_blocks):
            use_ckpt = self.training and self.checkpoint_protein_tail and idx >= max(0, len(self.protein_blocks) - 4)
            if use_ckpt:
                protein, res_pair = checkpoint(
                    lambda h, p, _block=block: _block(h, res_edge, p),
                    protein,
                    res_pair,
                    use_reentrant=False,
                )
            else:
                protein, res_pair = block(protein, res_edge, res_pair)
        for idx, block in enumerate(self.ligand_blocks):
            use_ckpt = self.training and self.checkpoint_protein_tail and idx >= max(0, len(self.ligand_blocks) - 3)
            if use_ckpt:
                ligand, lig_pair = checkpoint(
                    lambda h, p, _block=block: _block(h, lig_edge, p),
                    ligand,
                    lig_pair,
                    use_reentrant=False,
                )
            else:
                ligand, lig_pair = block(ligand, lig_edge, lig_pair)
        return protein, ligand, res_pair, lig_pair

    def _ligand_chem(
        self,
        lig_atom_feat: torch.Tensor,
        *,
        donor: Optional[torch.Tensor],
        acceptor: Optional[torch.Tensor],
        aromatic: Optional[torch.Tensor],
        hydrophobe: Optional[torch.Tensor],
        charge: Optional[torch.Tensor],
    ) -> torch.Tensor:
        device, dtype = lig_atom_feat.device, torch.float32
        A = int(lig_atom_feat.shape[0])

        def flag(side: Optional[torch.Tensor], feat_col: Optional[int]) -> torch.Tensor:
            if torch.is_tensor(side) and int(side.numel()) == A:
                return side.to(device=device, dtype=dtype).view(-1).clamp(0.0, 1.0)
            if feat_col is not None and int(lig_atom_feat.shape[-1]) > feat_col:
                return lig_atom_feat[:, feat_col].to(dtype=dtype).clamp(0.0, 1.0)
            return lig_atom_feat.new_zeros((A,), dtype=dtype)

        donor_f = flag(donor, 24)
        acceptor_f = flag(acceptor, 25)
        aromatic_f = flag(aromatic, 21)
        hyd_f = flag(hydrophobe, None)
        if float(hyd_f.abs().sum().item()) <= 0.0 and int(lig_atom_feat.shape[-1]) > 20:
            z_scalar = lig_atom_feat[:, 20].to(dtype=dtype)
            carbon_like = ((z_scalar > 0.055) & (z_scalar < 0.075)).to(dtype)
            hyd_f = torch.maximum(aromatic_f, torch.maximum(carbon_like, flag(None, 26))).clamp(0.0, 1.0)
        if torch.is_tensor(charge) and int(charge.numel()) == A:
            charge_f = charge.to(device=device, dtype=dtype).view(-1).clamp(-2.0, 2.0)
        elif int(lig_atom_feat.shape[-1]) > 23:
            charge_f = (lig_atom_feat[:, 23].to(dtype=dtype) * 5.0).clamp(-2.0, 2.0)
        else:
            charge_f = lig_atom_feat.new_zeros((A,), dtype=dtype)
        return torch.stack(
            [donor_f, acceptor_f, aromatic_f, hyd_f, charge_f, flag(None, 26), torch.zeros_like(donor_f)],
            dim=-1,
        )

    @staticmethod
    def _residue_chem(prot_res_feat: torch.Tensor) -> torch.Tensor:
        device, dtype = prot_res_feat.device, torch.float32
        R = int(prot_res_feat.shape[0])
        if int(prot_res_feat.shape[-1]) < 25:
            return prot_res_feat.new_zeros((R, 6), dtype=dtype)
        aa = prot_res_feat[:, :21].to(dtype=dtype)
        hyd = prot_res_feat[:, 21].to(dtype=dtype).clamp(0.0, 1.0)
        polar = prot_res_feat[:, 22].to(dtype=dtype).clamp(0.0, 1.0)
        pos = prot_res_feat[:, 23].to(dtype=dtype).clamp(0.0, 1.0)
        neg = prot_res_feat[:, 24].to(dtype=dtype).clamp(0.0, 1.0)
        donor_idx = torch.tensor([1, 2, 4, 5, 8, 11, 15, 16, 17, 18], device=device)
        acceptor_idx = torch.tensor([2, 3, 4, 5, 6, 8, 15, 16, 18], device=device)
        aromatic_idx = torch.tensor([8, 13, 17, 18], device=device)
        donor = torch.maximum(polar, aa[:, donor_idx].sum(dim=-1).clamp(0.0, 1.0))
        acceptor = torch.maximum(neg, aa[:, acceptor_idx].sum(dim=-1).clamp(0.0, 1.0))
        aromatic = aa[:, aromatic_idx].sum(dim=-1).clamp(0.0, 1.0)
        return torch.stack([donor, acceptor, aromatic, hyd, pos - neg, torch.zeros_like(donor)], dim=-1)

    @staticmethod
    def _chem_compat_matrix(
        lig_chem: torch.Tensor, res_chem: torch.Tensor, lig_ids: torch.Tensor, res_ids: torch.Tensor
    ) -> torch.Tensor:
        lc, rc = lig_chem[lig_ids], res_chem[res_ids]
        ld, la, lar, lh, lq, lhal, lm = [lc[:, i] for i in range(7)]
        rd, ra, rar, rh, rq, rm = [rc[:, i] for i in range(6)]
        return torch.stack(
            [
                ld[:, None] * ra[None, :],
                la[:, None] * rd[None, :],
                lh[:, None] * rh[None, :],
                lq.clamp_min(0.0)[:, None] * (-rq).clamp_min(0.0)[None, :],
                (-lq).clamp_min(0.0)[:, None] * rq.clamp_min(0.0)[None, :],
                lar[:, None] * rar[None, :],
                lhal[:, None] * ra[None, :],
                torch.maximum(lm[:, None], rm[None, :]),
            ],
            dim=-1,
        )

    @staticmethod
    def _chem_compat_edges(
        lig_chem: torch.Tensor, res_chem: torch.Tensor, lig_ids: torch.Tensor, res_ids: torch.Tensor
    ) -> torch.Tensor:
        if lig_ids.numel() == 0:
            return lig_chem.new_zeros((0, 8))
        lc, rc = lig_chem[lig_ids], res_chem[res_ids]
        ld, la, lar, lh, lq, lhal, lm = [lc[:, i] for i in range(7)]
        rd, ra, rar, rh, rq, rm = [rc[:, i] for i in range(6)]
        return torch.stack(
            [
                ld * ra,
                la * rd,
                lh * rh,
                lq.clamp_min(0.0) * (-rq).clamp_min(0.0),
                (-lq).clamp_min(0.0) * rq.clamp_min(0.0),
                lar * rar,
                lhal * ra,
                torch.maximum(lm, rm),
            ],
            dim=-1,
        )

    def _global_distogram_block(
        self, lig_context: torch.Tensor, res_context: torch.Tensor, chem_compat: torch.Tensor
    ) -> torch.Tensor:
        A, R = int(lig_context.shape[0]), int(res_context.shape[0])
        if A == 0 or R == 0:
            return lig_context.new_zeros((A, R, self.global_distance_bins))
        B, D = self.global_distance_bins, self.global_distogram_rank
        lig_bins = self.global_lig_bin_proj(lig_context).view(A, B, D)
        res_bins = self.global_res_bin_proj(res_context).view(R, B, D)
        chunks: list[torch.Tensor] = []
        for start in range(0, R, self.global_distogram_chunk_size):
            end = min(R, start + self.global_distogram_chunk_size)
            logits = torch.einsum("abd,rbd->arb", lig_bins, res_bins[start:end]) / math.sqrt(max(D, 1))
            logits = logits + self.global_chem_bin_bias(chem_compat[:, start:end].to(logits.dtype))
            logits = logits + self.global_bin_bias.to(device=logits.device, dtype=logits.dtype).view(1, 1, -1)
            chunks.append(logits)
        return torch.cat(chunks, dim=1)

    def _pair_proximity(self, logits: torch.Tensor) -> torch.Tensor:
        return pair_proximity_from_distogram(
            logits,
            kernel=self.global_route_kernel,
        )

    def _contact_probability(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.new_zeros(logits.shape[:-1])
        prob = torch.softmax(logits.to(torch.float32), dim=-1)
        kernel = self.global_contact_kernel.to(device=prob.device, dtype=prob.dtype)
        return (prob * kernel.view(*([1] * (prob.ndim - 1)), -1)).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)

    @staticmethod
    def _distance_uncertainty(logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.new_zeros(logits.shape[:-1])
        prob = torch.softmax(logits.to(torch.float32), dim=-1).clamp_min(1e-8)
        entropy = -(prob * prob.log()).sum(dim=-1)
        entropy = entropy / math.log(max(int(prob.shape[-1]), 2))
        return entropy.clamp(1e-6, 1.0 - 1e-6)

    def _residue_route(self, pair_proximity: torch.Tensor) -> torch.Tensor:
        if pair_proximity.numel() == 0:
            return pair_proximity.new_zeros((int(pair_proximity.shape[-1]),))
        m = min(self.global_route_topm, int(pair_proximity.shape[0]))
        probability = torch.topk(pair_proximity, k=m, dim=0).values.mean(dim=0)
        return torch.logit(probability.clamp(1e-6, 1.0 - 1e-6))

    def _residue_route_uncertainty(
        self, logits: torch.Tensor, pair_proximity: torch.Tensor
    ) -> torch.Tensor:
        """Aggregate uncertainty over the same top-m atoms used by routing."""
        if logits.numel() == 0:
            return pair_proximity.new_zeros((int(pair_proximity.shape[-1]),))
        m = min(self.global_route_topm, int(pair_proximity.shape[0]))
        top = torch.topk(pair_proximity, k=m, dim=0).indices
        uncertainty = self._distance_uncertainty(logits)
        return torch.gather(uncertainty, 0, top).mean(dim=0).clamp(1e-6, 1.0 - 1e-6)

    def _global_belief_feedback(
        self,
        *,
        pair: torch.Tensor,
        logits: torch.Tensor,
        route_logits_res: torch.Tensor,
        route_uncertainty: torch.Tensor,
    ) -> torch.Tensor:
        """Build a bounded, chunked pair bias from the previous global belief."""
        if pair.ndim != 3 or logits.ndim != 3:
            raise ValueError("Global recycle expects dense [A,R,C] pair and distogram tensors.")
        if pair.shape[:2] != logits.shape[:2] or int(route_logits_res.numel()) != int(pair.shape[1]):
            raise ValueError("Global recycle pair/distogram/route shapes are inconsistent.")
        pair_input = pair.detach() if self.global_recycle_detach else pair
        logits_input = logits.detach() if self.global_recycle_detach else logits
        route_input = route_logits_res.detach() if self.global_recycle_detach else route_logits_res
        uncertainty_input = route_uncertainty.detach() if self.global_recycle_detach else route_uncertainty

        route_feature = torch.stack(
            [torch.sigmoid(route_input.to(torch.float32)), uncertainty_input.to(torch.float32)], dim=-1
        )
        route_feedback = self.global_recycle_route_adapter(route_feature)[None, :, :]
        pair_flat = pair_input.reshape(-1, int(pair_input.shape[-1]))
        logits_flat = logits_input.reshape(-1, int(logits_input.shape[-1]))
        residue_n = int(pair.shape[1])
        pair_scale = self.global_recycle_pair_scale.to(device=pair.device, dtype=pair.dtype)
        distance_scale = self.global_recycle_distance_scale.to(device=pair.device, dtype=pair.dtype)
        route_scale = self.global_recycle_route_scale.to(device=pair.device, dtype=pair.dtype)
        feedback_chunks: list[torch.Tensor] = []
        for start in range(0, int(pair_flat.shape[0]), self.global_recycle_feedback_chunk_size):
            end = min(start + self.global_recycle_feedback_chunk_size, int(pair_flat.shape[0]))
            residue_index = torch.arange(start, end, device=pair.device, dtype=torch.long).remainder(residue_n)
            pair_chunk = self.global_recycle_pair_adapter(pair_flat[start:end]).to(dtype=pair.dtype)
            distance_chunk = self.global_recycle_distance_adapter(
                torch.log_softmax(logits_flat[start:end].to(torch.float32), dim=-1)
            ).to(dtype=pair.dtype)
            route_chunk = route_feedback[0, residue_index].to(dtype=pair.dtype)
            feedback_chunks.append(
                self.global_recycle_feedback_dropout(
                    pair_scale * pair_chunk
                    + distance_scale * distance_chunk
                    + route_scale * route_chunk
                )
            )
        return torch.cat(feedback_chunks, dim=0).reshape_as(pair)

    @staticmethod
    def _belief_jsd(previous_route: torch.Tensor, current_route: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(previous_route.to(torch.float32)).clamp(1e-6, 1.0 - 1e-6)
        q = torch.sigmoid(current_route.to(torch.float32)).clamp(1e-6, 1.0 - 1e-6)
        m = 0.5 * (p + q)
        kl_pm = p * (p / m).log() + (1.0 - p) * ((1.0 - p) / (1.0 - m)).log()
        kl_qm = q * (q / m).log() + (1.0 - q) * ((1.0 - q) / (1.0 - m)).log()
        return 0.5 * (kl_pm + kl_qm).mean()

    @staticmethod
    def _autocast_without_cache(device: torch.device):
        """Keep BF16 autocast but avoid no-grad/grad recycle cache aliasing."""
        try:
            enabled = bool(torch.is_autocast_enabled(device.type))
        except TypeError:
            enabled = bool(
                torch.is_autocast_enabled()
                if device.type == "cuda"
                else torch.is_autocast_cpu_enabled()
            )
        if not enabled:
            return nullcontext()
        try:
            dtype = torch.get_autocast_dtype(device.type)
        except (AttributeError, TypeError):
            dtype = (
                torch.get_autocast_gpu_dtype()
                if device.type == "cuda"
                else torch.get_autocast_cpu_dtype()
            )
        return torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=True,
            cache_enabled=False,
        )

    @staticmethod
    def _unique_pairs(lig_index: torch.Tensor, res_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if lig_index.numel() == 0:
            return lig_index, res_index
        stride = int(res_index.max().item()) + 1
        key = lig_index.to(torch.int64) * max(stride, 1) + res_index.to(torch.int64)
        order = torch.argsort(key, stable=True)
        first = torch.ones_like(order, dtype=torch.bool)
        first[1:] = key[order][1:] != key[order][:-1]
        keep = order[first]
        return lig_index[keep], res_index[keep]

    def _select_static_edges(
        self,
        pair_score: torch.Tensor,
        route_res: torch.Tensor,
        lig_ids: torch.Tensor,
        res_ids: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            Dict[str, float],
        ]
    ):
        """Balanced atom-level and residue-route selection from one distogram."""
        A, R = int(pair_score.shape[0]), int(pair_score.shape[1])
        configured_cap = max(0, int(self.max_refined_edges))
        feasible_pair_n = min(A * R, configured_cap)
        if A == 0 or R == 0:
            z = lig_ids.new_zeros((0,), dtype=torch.long)
            diag = {
                "pre_cap_unique_pair_n": 0.0,
                "post_cap_pair_n": 0.0,
                "configured_cap": float(configured_cap),
                "feasible_pair_n": float(feasible_pair_n),
                "cap_evaluable": 0.0,
                "cap_applied": 0.0,
            }
            z_mask = z.to(dtype=torch.bool)
            return (z, z, z_mask, z_mask, diag) if return_diagnostics else (z, z)
        atom_budget = max(A, int(round(self.max_refined_edges * (1.0 - self.global_route_residue_quota))))
        per_lig = min(R, max(1, int(math.ceil(atom_budget / max(A, 1)))))
        top_res_per_lig = torch.topk(pair_score, k=per_lig, dim=1).indices
        atomwise_li_local = torch.arange(A, device=pair_score.device)[:, None].expand(-1, per_lig).reshape(-1)
        atomwise_ri_local = top_res_per_lig.reshape(-1)
        route_li_local = atomwise_li_local.new_zeros((0,))
        route_ri_local = atomwise_ri_local.new_zeros((0,))

        route_budget = max(0, self.max_refined_edges - int(atomwise_li_local.numel()))
        if route_budget > 0:
            n_route_res = min(R, max(1, int(math.ceil(route_budget / max(min(A, 4), 1)))))
            top_route_res = torch.topk(route_res, k=n_route_res).indices
            lig_per_res = min(A, max(1, route_budget // max(n_route_res, 1)))
            route_pair_score = pair_score[:, top_route_res]
            top_lig = torch.topk(route_pair_score, k=lig_per_res, dim=0).indices
            route_li_local = top_lig.reshape(-1)
            route_ri_local = top_route_res[None, :].expand(lig_per_res, -1).reshape(-1)

        li_local = torch.cat([atomwise_li_local, route_li_local])
        ri_local = torch.cat([atomwise_ri_local, route_ri_local])
        # Compute provenance from candidate membership *after* the unchanged
        # merge/dedup/cap selection.  This deliberately does not affect score,
        # selection order, cap, or gradient paths.
        stride = max(int(res_ids.max().item()) + 1, 1)
        atomwise_key = (
            lig_ids[atomwise_li_local].to(torch.int64) * stride
            + res_ids[atomwise_ri_local].to(torch.int64)
        )
        route_key = (
            lig_ids[route_li_local].to(torch.int64) * stride
            + res_ids[route_ri_local].to(torch.int64)
        )

        li, ri = self._unique_pairs(lig_ids[li_local], res_ids[ri_local])
        pre_cap_unique_pair_n = int(li.numel())
        cap_applied = pre_cap_unique_pair_n > configured_cap
        if cap_applied:
            inv_l = torch.full((int(lig_ids.max().item()) + 1,), -1, device=li.device, dtype=torch.long)
            inv_r = torch.full((int(res_ids.max().item()) + 1,), -1, device=ri.device, dtype=torch.long)
            inv_l[lig_ids] = torch.arange(A, device=li.device)
            inv_r[res_ids] = torch.arange(R, device=ri.device)
            score = pair_score[inv_l[li], inv_r[ri]]
            keep = torch.topk(score, k=configured_cap).indices
            li, ri = li[keep], ri[keep]

        final_key = li.to(torch.int64) * stride + ri.to(torch.int64)

        def _candidate_membership(candidate_key: torch.Tensor) -> torch.Tensor:
            if final_key.numel() == 0 or candidate_key.numel() == 0:
                return torch.zeros_like(final_key, dtype=torch.bool)
            candidate_key = torch.sort(candidate_key).values
            pos = torch.searchsorted(candidate_key, final_key)
            return (pos < candidate_key.numel()) & (
                candidate_key[pos.clamp_max(int(candidate_key.numel()) - 1)] == final_key
            )
        atomwise_mask = _candidate_membership(atomwise_key)
        route_quota_mask = _candidate_membership(route_key)
        if not bool((atomwise_mask | route_quota_mask).all().item()):
            raise RuntimeError("A final Static sparse edge lost selector provenance.")
        diag = {
            "pre_cap_unique_pair_n": float(pre_cap_unique_pair_n),
            "post_cap_pair_n": float(li.numel()),
            "configured_cap": float(configured_cap),
            "feasible_pair_n": float(feasible_pair_n),
            "cap_evaluable": float(feasible_pair_n > 0),
            "cap_applied": float(cap_applied),
        }
        return (
            (li, ri, atomwise_mask, route_quota_mask, diag)
            if return_diagnostics
            else (li, ri)
        )

    def _select_workspace8_edges(
        self,
        pair_logits: torch.Tensor,
        candidate_valid: torch.Tensor,
        lig_ids: torch.Tensor,
        res_ids: torch.Tensor,
        *,
        threshold_logit: float,
        selector_protocol: str = "threshold_v1",
        tau_low_logit: Optional[float] = None,
        return_diagnostics: bool = False,
        return_provenance: bool = False,
        expand_to_cover: bool = False,
    ):
        """Select label-free Workspace8 edges under an explicit routing protocol.

        ``threshold_v1`` preserves the historical V6C behavior exactly: threshold
        admission, one emergency edge if nothing is admitted, and residue-protected
        truncation only among already admitted residues.

        ``recall_safety_v1`` is the Phase-II recall-first proposal contract. It
        uses only Workspace8 logits and inference-valid Broad pairs. Every Broad
        residue and ligand atom with at least one valid pair contributes its
        highest-scoring safety anchor; core/boundary edges are then unioned with
        those anchors. Capacity is a ceiling, never a fill target. GT/holo inputs
        are intentionally absent from this function signature.
        """
        if pair_logits.ndim != 2 or candidate_valid.shape != pair_logits.shape:
            raise ValueError("Workspace8 selector expects aligned [A,R] logits/valid tensors.")
        A, R = int(pair_logits.shape[0]), int(pair_logits.shape[1])
        if int(lig_ids.numel()) != A or int(res_ids.numel()) != R:
            raise ValueError("Workspace8 selector lig_ids/res_ids do not match [A,R] logits.")
        cap = max(1, int(self.max_refined_edges))
        protocol = str(selector_protocol).strip().lower()
        if protocol not in {"threshold_v1", "recall_safety_v1"}:
            raise ValueError(f"Unsupported Workspace8 selector protocol: {protocol!r}")
        tau_core = float(threshold_logit)
        tau_low = float(
            getattr(self, "workspace8_tau_low_logit", -0.5)
            if tau_low_logit is None
            else tau_low_logit
        )
        if protocol == "recall_safety_v1" and tau_low > tau_core:
            raise ValueError(
                "WORKSPACE8_INVALID_RECALL_THRESHOLDS: "
                f"tau_low={tau_low} must be <= tau_core={tau_core}"
            )

        empty = lig_ids.new_zeros((0,), dtype=torch.long)
        empty_mask = empty.to(torch.bool)

        def _empty_provenance() -> Dict[str, torch.Tensor]:
            return {
                "residue_anchor": empty_mask.clone(),
                "ligand_anchor": empty_mask.clone(),
                "core": empty_mask.clone(),
                "boundary": empty_mask.clone(),
            }

        def _pack_return(
            selected_lig: torch.Tensor,
            selected_res: torch.Tensor,
            workspace_mask: torch.Tensor,
            provenance: Dict[str, torch.Tensor],
            diag: Dict[str, Any],
        ):
            if return_diagnostics and return_provenance:
                return selected_lig, selected_res, workspace_mask, provenance, diag
            if return_diagnostics:
                return selected_lig, selected_res, workspace_mask, diag
            if return_provenance:
                return selected_lig, selected_res, workspace_mask, provenance
            return selected_lig, selected_res

        if A == 0 or R == 0:
            diag: Dict[str, Any] = {
                "pre_cap_unique_pair_n": 0.0,
                "pre_cap_candidate_n": 0.0,
                "post_cap_pair_n": 0.0,
                "configured_cap": float(cap),
                "feasible_pair_n": 0.0,
                "cap_evaluable": 0.0,
                "cap_applied": 0.0,
                "workspace8_emergency": 0.0,
                "workspace8_admitted_residue_n": 0.0,
                "residue_anchor_n": 0.0,
                "ligand_anchor_n": 0.0,
                "unique_anchor_n": 0.0,
                "core_n": 0.0,
                "boundary_n": 0.0,
                "selected_residue_n": 0.0,
                "ligand_atom_covered_n": 0.0,
                "ligand_atom_evaluable_n": 0.0,
                "anchor_cap_infeasible": 0.0,
                "tau_core": float(tau_core),
                "tau_low": float(tau_low) if protocol == "recall_safety_v1" else float("nan"),
                "selector_protocol": protocol,
            }
            return _pack_return(empty, empty, empty_mask, _empty_provenance(), diag)

        score = pair_logits.to(torch.float32)
        valid = candidate_valid.to(device=score.device, dtype=torch.bool) & torch.isfinite(score)
        valid_flat = torch.nonzero(valid.reshape(-1), as_tuple=False).view(-1)
        if valid_flat.numel() == 0:
            raise RuntimeError("Workspace8 has no inference-valid Broad pair.")

        if protocol == "threshold_v1":
            # Historical behavior is intentionally kept byte-for-byte equivalent
            # in semantics so old stages/checkpoints do not silently change.
            admitted = valid & (score >= tau_core)
            emergency = not bool(admitted.any().item())
            if emergency:
                best = valid_flat[torch.argmax(score.reshape(-1)[valid_flat])]
                admitted = torch.zeros_like(valid)
                admitted.reshape(-1)[best] = True

            flat_ids = torch.nonzero(admitted.reshape(-1), as_tuple=False).view(-1)
            pre_cap = int(flat_ids.numel())
            local_lig = torch.div(flat_ids, R, rounding_mode="floor")
            local_res = flat_ids.remainder(R)
            cap_applied = pre_cap > cap

            if cap_applied:
                admitted_res = torch.unique(local_res, sorted=True)
                flat_score = score.reshape(-1)[flat_ids]
                best_by_res = flat_score.new_full((R,), -torch.inf)
                best_by_res.scatter_reduce_(
                    0, local_res, flat_score, reduce="amax", include_self=True
                )
                sentinel = int(A * R)
                tied_best_id = torch.where(
                    flat_score == best_by_res[local_res],
                    flat_ids,
                    flat_ids.new_full(flat_ids.shape, sentinel),
                )
                best_id_by_res = flat_ids.new_full((R,), sentinel)
                best_id_by_res.scatter_reduce_(
                    0, local_res, tied_best_id, reduce="amin", include_self=True
                )
                protected_ids = best_id_by_res[admitted_res]
                protected_value = best_by_res[admitted_res]
                if int(protected_ids.numel()) > cap:
                    keep_res = torch.argsort(protected_value, descending=True, stable=True)[:cap]
                    chosen = protected_ids[keep_res]
                else:
                    chosen = protected_ids
                    remaining_budget = cap - int(chosen.numel())
                    if remaining_budget > 0:
                        protected_flat_mask = torch.zeros(
                            (A * R,), device=flat_ids.device, dtype=torch.bool
                        )
                        protected_flat_mask[chosen] = True
                        is_protected = protected_flat_mask[flat_ids]
                        remaining = flat_ids[~is_protected]
                        if remaining.numel():
                            order = torch.argsort(
                                score.reshape(-1)[remaining], descending=True, stable=True
                            )[:remaining_budget]
                            chosen = torch.cat([chosen, remaining[order]])
                flat_ids = chosen
                local_lig = torch.div(flat_ids, R, rounding_mode="floor")
                local_res = flat_ids.remainder(R)

            selected_lig = lig_ids[local_lig]
            selected_res = res_ids[local_res]
            workspace_mask = torch.ones_like(selected_lig, dtype=torch.bool)
            provenance = {
                "residue_anchor": torch.zeros_like(workspace_mask),
                "ligand_anchor": torch.zeros_like(workspace_mask),
                "core": torch.zeros_like(workspace_mask),
                "boundary": torch.zeros_like(workspace_mask),
            }
            diag = {
                "pre_cap_unique_pair_n": float(pre_cap),
                "pre_cap_candidate_n": float(pre_cap),
                "post_cap_pair_n": float(selected_lig.numel()),
                "configured_cap": float(cap),
                "feasible_pair_n": float(min(A * R, cap)),
                "cap_evaluable": 1.0,
                "cap_applied": float(cap_applied),
                "workspace8_emergency": float(emergency),
                "workspace8_admitted_residue_n": float(torch.unique(local_res).numel()),
                "residue_anchor_n": 0.0,
                "ligand_anchor_n": 0.0,
                "unique_anchor_n": 0.0,
                "core_n": 0.0,
                "boundary_n": 0.0,
                "selected_residue_n": float(torch.unique(local_res).numel()),
                "ligand_atom_covered_n": float(torch.unique(local_lig).numel()),
                "ligand_atom_evaluable_n": float(valid.any(dim=1).sum().item()),
                "anchor_cap_infeasible": 0.0,
                "tau_core": float(tau_core),
                "tau_low": float("nan"),
                "selector_protocol": protocol,
            }
            return _pack_return(selected_lig, selected_res, workspace_mask, provenance, diag)

        # Phase-II recall-first protocol. Tie-breaking is deterministic: inputs
        # are atom-major flattened; stable score sorts therefore prefer the
        # smallest flattened pair index on equal scores.
        flat_score = score.reshape(-1)
        local_lig_all = torch.div(valid_flat, R, rounding_mode="floor")
        local_res_all = valid_flat.remainder(R)
        sentinel = int(A * R)

        def _best_ids_by_group(group: torch.Tensor, group_count: int) -> torch.Tensor:
            values = flat_score[valid_flat]
            best_value = values.new_full((group_count,), -torch.inf)
            best_value.scatter_reduce_(0, group, values, reduce="amax", include_self=True)
            tied = torch.where(
                values == best_value[group],
                valid_flat,
                valid_flat.new_full(valid_flat.shape, sentinel),
            )
            best_id = valid_flat.new_full((group_count,), sentinel)
            best_id.scatter_reduce_(0, group, tied, reduce="amin", include_self=True)
            return best_id[best_id != sentinel]

        residue_anchor_ids = _best_ids_by_group(local_res_all, R)
        ligand_anchor_ids = _best_ids_by_group(local_lig_all, A)
        residue_anchor_flat = torch.zeros((A * R,), device=score.device, dtype=torch.bool)
        ligand_anchor_flat = torch.zeros_like(residue_anchor_flat)
        residue_anchor_flat[residue_anchor_ids] = True
        ligand_anchor_flat[ligand_anchor_ids] = True
        anchor_flat = residue_anchor_flat | ligand_anchor_flat

        core_flat = (valid & (score >= tau_core)).reshape(-1)
        boundary_flat = (valid & (score >= tau_low) & (score < tau_core)).reshape(-1)
        candidate_flat = anchor_flat | core_flat | boundary_flat
        candidate_ids = torch.nonzero(candidate_flat, as_tuple=False).view(-1)
        pre_cap = int(candidate_ids.numel())
        unique_anchor_ids = torch.nonzero(anchor_flat, as_tuple=False).view(-1)
        base_cap = cap
        if expand_to_cover:
            # SC53 opt-in: retain the exact existing safety anchors. Grow only
            # to their actual union size, not all A*R pairs or a fill target.
            cap = max(cap, int(unique_anchor_ids.numel()))
        if int(unique_anchor_ids.numel()) > cap:
            raise RuntimeError(
                "WORKSPACE8_ANCHOR_CAP_INFEASIBLE "
                f"unique_anchors={int(unique_anchor_ids.numel())} cap={cap} "
                f"A={A} R={R}"
            )

        cap_applied = pre_cap > cap
        if cap_applied:
            remaining_budget = cap - int(unique_anchor_ids.numel())
            non_anchor_ids = candidate_ids[~anchor_flat[candidate_ids]]
            if remaining_budget > 0 and non_anchor_ids.numel() > 0:
                order = torch.argsort(
                    flat_score[non_anchor_ids], descending=True, stable=True
                )[:remaining_budget]
                flat_ids = torch.cat([unique_anchor_ids, non_anchor_ids[order]])
            else:
                flat_ids = unique_anchor_ids
        else:
            flat_ids = candidate_ids

        local_lig = torch.div(flat_ids, R, rounding_mode="floor")
        local_res = flat_ids.remainder(R)
        selected_lig = lig_ids[local_lig]
        selected_res = res_ids[local_res]
        workspace_mask = torch.ones_like(selected_lig, dtype=torch.bool)
        provenance = {
            "residue_anchor": residue_anchor_flat[flat_ids],
            "ligand_anchor": ligand_anchor_flat[flat_ids],
            "core": core_flat[flat_ids],
            "boundary": boundary_flat[flat_ids],
        }
        if not all(int(mask.numel()) == int(selected_lig.numel()) for mask in provenance.values()):
            raise RuntimeError("WORKSPACE8_PROVENANCE_ALIGNMENT_FAILURE")

        diag = {
            "pre_cap_unique_pair_n": float(pre_cap),
            "pre_cap_candidate_n": float(pre_cap),
            "post_cap_pair_n": float(selected_lig.numel()),
            "configured_cap": float(cap),
            "base_cap": float(base_cap),
            "anchor_cap_expanded": float(cap > base_cap),
            "feasible_pair_n": float(min(int(valid_flat.numel()), cap)),
            "cap_evaluable": 1.0,
            "cap_applied": float(cap_applied),
            "workspace8_emergency": 0.0,
            "workspace8_admitted_residue_n": float(torch.unique(local_res).numel()),
            "residue_anchor_n": float(provenance["residue_anchor"].sum().item()),
            "ligand_anchor_n": float(provenance["ligand_anchor"].sum().item()),
            "unique_anchor_n": float(anchor_flat[flat_ids].sum().item()),
            "core_n": float(provenance["core"].sum().item()),
            "boundary_n": float(provenance["boundary"].sum().item()),
            "selected_residue_n": float(torch.unique(local_res).numel()),
            "ligand_atom_covered_n": float(torch.unique(local_lig).numel()),
            "ligand_atom_evaluable_n": float(valid.any(dim=1).sum().item()),
            "anchor_cap_infeasible": 0.0,
            "tau_core": float(tau_core),
            "tau_low": float(tau_low),
            "selector_protocol": protocol,
        }
        return _pack_return(selected_lig, selected_res, workspace_mask, provenance, diag)

    def _global_to_legacy_distance_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits.new_zeros((*logits.shape[:-1], int(self.distance_bin_centers.numel())))
        prob = torch.softmax(logits.to(torch.float32), dim=-1)
        mapping = (
            self.global_distance_bin_centers.to(prob.device)[:, None]
            - self.distance_bin_centers.to(prob.device)[None, :]
        ).abs().argmin(dim=-1)
        out = prob.new_zeros((*prob.shape[:-1], int(self.distance_bin_centers.numel())))
        index = mapping.view(*([1] * (prob.ndim - 1)), -1).expand_as(prob)
        out.scatter_add_(-1, index, prob)
        return out.clamp_min(1e-8).log().to(logits.dtype)

    @staticmethod
    def _gather_global_pairs(
        values: torch.Tensor,
        all_lig: torch.Tensor,
        all_res: torch.Tensor,
        query_lig: torch.Tensor,
        query_res: torch.Tensor,
        n_res_total: int,
    ) -> torch.Tensor:
        if query_lig.numel() == 0:
            return values.new_zeros((0, *values.shape[1:]))
        if all_lig.numel() == 0:
            raise RuntimeError("Cannot gather selected pairs from an empty global distogram.")
        key = all_lig.to(torch.int64) * max(int(n_res_total), 1) + all_res.to(torch.int64)
        query = query_lig.to(torch.int64) * max(int(n_res_total), 1) + query_res.to(torch.int64)
        order = torch.argsort(key, stable=True)
        sorted_key = key[order]
        pos = torch.searchsorted(sorted_key, query)
        if not bool(((pos < sorted_key.numel()) & (sorted_key[pos.clamp_max(sorted_key.numel() - 1)] == query)).all()):
            raise RuntimeError("Global distogram pair lookup mismatch.")
        return values[order[pos]]

    @staticmethod
    def _merge_selected_pair_values(
        base_values: torch.Tensor,
        base_lig: torch.Tensor,
        base_res: torch.Tensor,
        selected_values: torch.Tensor,
        selected_lig: torch.Tensor,
        selected_res: torch.Tensor,
        n_res_total: int,
    ) -> torch.Tensor:
        """Return the complete Pairformer map with selected Sparse values overlaid."""
        if selected_lig.numel() == 0:
            return base_values
        if base_lig.numel() == 0:
            raise RuntimeError("Cannot overlay Sparse pairs onto an empty Pairformer map.")
        if int(selected_values.shape[0]) != int(selected_lig.numel()):
            raise RuntimeError("Sparse selected values and pair indices are inconsistent.")
        key = base_lig.to(torch.int64) * max(int(n_res_total), 1) + base_res.to(torch.int64)
        query = selected_lig.to(torch.int64) * max(int(n_res_total), 1) + selected_res.to(torch.int64)
        order = torch.argsort(key, stable=True)
        sorted_key = key[order]
        pos = torch.searchsorted(sorted_key, query)
        matched = (pos < sorted_key.numel()) & (
            sorted_key[pos.clamp_max(max(int(sorted_key.numel()) - 1, 0))] == query
        )
        if not bool(matched.all()):
            raise RuntimeError("Sparse pair is absent from the complete Pairformer map.")
        return base_values.index_copy(0, order[pos], selected_values)

    def _pool_pair_proximity_to_residues(
        self,
        pair_proximity: torch.Tensor,
        pair_res: torch.Tensor,
        route_logits_res: torch.Tensor,
        groups: Optional[list] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Broad-local, final whole-protein, and Broad-mask score views."""
        local_logits = torch.zeros_like(route_logits_res)
        final_logits = route_logits_res.clone()
        broad_mask = torch.zeros_like(route_logits_res, dtype=torch.bool)
        if pair_proximity.numel() == 0:
            return local_logits, final_logits, broad_mask
        pair_res = pair_res.to(device=final_logits.device, dtype=torch.long).view(-1)
        pair_proximity = pair_proximity.to(device=final_logits.device, dtype=torch.float32).view(-1)
        if int(pair_res.numel()) != int(pair_proximity.numel()):
            raise RuntimeError("Final Broad pair proximity/index shape mismatch.")
        if groups is not None:
            offset=0
            for atom_n,residues in groups:
                size=int(atom_n)*int(residues.numel())
                values=pair_proximity[offset:offset+size].reshape(int(atom_n),-1).T.contiguous().clamp(1e-6,1-1e-6)
                if self.pocket_pooling=="max":
                    probability=values.amax(-1)
                elif self.pocket_pooling=="topk_mean":
                    probability=values.topk(min(self.pocket_pool_topm,int(atom_n)),dim=-1).values.mean(-1)
                elif self.pocket_pooling=="normalized_logsumexp":
                    probability=(values.logit().logsumexp(-1)-math.log(int(atom_n))).sigmoid()
                else:
                    probability=1-(-values).log1p().mean(-1).exp()
                local_value=probability.clamp(1e-6,1-1e-6).logit().to(final_logits.dtype)
                local_logits=local_logits.index_copy(0,residues,local_value)
                final_logits=final_logits.index_copy(0,residues,local_value)
                broad_mask[residues]=True
                offset+=size
            if offset!=pair_res.numel():raise ValueError("SC53_POOL_GROUP_SIZE_MISMATCH")
            return local_logits,final_logits,broad_mask
        for residue_index in torch.unique(pair_res, sorted=True).tolist():
            values = pair_proximity[pair_res == int(residue_index)].clamp(1e-6, 1.0 - 1e-6)
            if values.numel() == 0:
                continue
            if self.pocket_pooling == "max":
                probability = values.max()
            elif self.pocket_pooling == "topk_mean":
                m = min(self.pocket_pool_topm, int(values.numel()))
                probability = torch.topk(values, k=m).values.mean()
            elif self.pocket_pooling == "normalized_logsumexp":
                odds_logits = torch.logit(values)
                probability = torch.sigmoid(
                    torch.logsumexp(odds_logits, dim=0) - math.log(max(int(values.numel()), 1))
                )
            else:
                # Ligand-size-normalized noisy-OR: geometric mean of the
                # non-contact probabilities rather than an atom-count-biased product.
                probability = 1.0 - torch.exp(torch.log1p(-values).mean())
            local_value = torch.logit(probability.clamp(1e-6, 1.0 - 1e-6)).to(final_logits.dtype)
            local_logits[int(residue_index)] = local_value
            final_logits[int(residue_index)] = local_value
            broad_mask[int(residue_index)] = True
        return local_logits, final_logits, broad_mask

    def forward(
        self,
        *,
        lig_atom_feat: torch.Tensor,
        lig_atom_pos_seed: torch.Tensor,
        lig_bond_edge_index: torch.Tensor,
        lig_bond_edge_attr: Optional[torch.Tensor] = None,
        atom_batch: torch.Tensor,
        n_atom: torch.Tensor,
        prot_res_feat: torch.Tensor,
        prot_res_pos: torch.Tensor,
        res_batch: torch.Tensor,
        prot_res_edge_index: Optional[torch.Tensor] = None,
        sidecar_esm_res_emb: Optional[torch.Tensor] = None,
        rotatable_bonds: Optional[torch.Tensor] = None,
        torsion_group_tid: Optional[torch.Tensor] = None,
        torsion_group_index: Optional[torch.Tensor] = None,
        sidecar_lig_partial_charge: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_donor: Optional[torch.Tensor] = None,
        sidecar_lig_is_hbond_acceptor: Optional[torch.Tensor] = None,
        sidecar_lig_is_aromatic: Optional[torch.Tensor] = None,
        sidecar_lig_is_hydrophobe: Optional[torch.Tensor] = None,
        workspace8_stage: str = "DISABLED",
        workspace8_threshold_logit: Optional[float] = None,
        workspace8_selector_protocol: Optional[str] = None,
        workspace8_tau_low_logit: Optional[float] = None,
        return_recycle_diagnostics: bool = False,
        _sc53_cache: Optional[dict] = None,
        _sc53_cache_only: bool = False,
        _sc53_broad_mask: Optional[torch.Tensor] = None,
        _sc53_topology: Optional[tuple] = None,
        _sc53_return_features: bool = False,
        _sc53_expand_workspace8: bool = False,
        _sc53_fast_pool: bool = False,
        _sc53_skip_center: bool = False,
        _sc53_instance_pair_bias: Optional[torch.Tensor] = None,
        _sc53_preserve_broad_order: bool = False,
        _sc53_center_legacy_single: bool = False,
    ) -> StaticApoLigandPriorOutput:
        if lig_atom_pos_seed is None or not torch.is_tensor(lig_atom_pos_seed):
            raise ValueError("Static Trunk requires lig_atom_pos_seed; x_t substitution is forbidden.")
        device = lig_atom_feat.device
        atom_batch = atom_batch.to(device=device, dtype=torch.long)
        res_batch = res_batch.to(device=device, dtype=torch.long)

        # Private same-forward SC53 split: Global is evaluated once, before PF.
        cache = _sc53_cache if _sc53_cache is not None else {}
        cached_global = "encoded" in cache
        if cached_global:
            protein_global = cache["encoded"]["protein_global"]
            ligand_global = cache["encoded"]["ligand_global"]
            ligand_base = cache["encoded"]["ligand_base"]
            lig_chem = cache["encoded"]["lig_chem"]
            res_chem = cache["encoded"]["res_chem"]
            res_edge = cache["encoded"]["res_edge"]
            res_pair_base = cache["encoded"]["res_pair_base"]
            lig_edge = cache["encoded"]["lig_edge"]
            lig_pair_base = cache["encoded"]["lig_pair_base"]
            global_lig_context = cache["encoded"]["global_lig_context"]
            global_res_context = cache["encoded"]["global_res_context"]
            global_recycle_delta = cache["encoded"]["global_recycle_delta"]
        else:
            protein_base = self.protein_input(prot_res_feat.to(device=device, dtype=torch.float32))
            if torch.is_tensor(sidecar_esm_res_emb) and sidecar_esm_res_emb.numel() > 0:
                esm = sidecar_esm_res_emb.to(device=device, dtype=torch.float32)
                if int(esm.shape[0]) == int(protein_base.shape[0]):
                    protein_base = protein_base + self.esm_input(esm)
            ligand_base = self.ligand_input(lig_atom_feat.to(device=device, dtype=torch.float32))
            lig_chem = self._ligand_chem(
                lig_atom_feat.to(torch.float32),
                donor=sidecar_lig_is_hbond_donor,
                acceptor=sidecar_lig_is_hbond_acceptor,
                aromatic=sidecar_lig_is_aromatic,
                hydrophobe=sidecar_lig_is_hydrophobe,
                charge=sidecar_lig_partial_charge,
            )
            res_chem = self._residue_chem(prot_res_feat.to(device=device, dtype=torch.float32))
            res_edge, res_pair_base = self._build_res_edges(
                prot_res_pos.to(device=device, dtype=torch.float32), prot_res_edge_index, res_batch
            )
            lig_edge, lig_pair_base = self._build_lig_edges(
                lig_atom_pos_seed.to(device=device, dtype=torch.float32),
                lig_bond_edge_index,
                lig_bond_edge_attr,
                atom_batch,
            )
            ligand_geometry_residual = self._build_ligand_geometry_residual(
                lig_atom_pos_seed.to(device=device, dtype=torch.float32),
                lig_bond_edge_index,
                rotatable_bonds,
                atom_batch,
            )
    
            # Route-free shared-weight intra recycling.
            protein_global = protein_base
            ligand_global = ligand_base
            global_recycle_delta: list[torch.Tensor] = []
            for recycle in range(self.intra_recycle_steps):
                protein = protein_base
                ligand = ligand_base
                if recycle > 0:
                    p_prev = protein_global.detach() if self.recycle_detach else protein_global
                    l_prev = ligand_global.detach() if self.recycle_detach else ligand_global
                    protein = protein + self.recycle_single(p_prev)
                    ligand = ligand + self.recycle_single(l_prev)
                protein, ligand, _, _ = self._run_single_blocks(
                    protein, ligand, res_edge, res_pair_base, lig_edge, lig_pair_base
                )
                if recycle > 0:
                    global_recycle_delta.append(
                        0.5 * (
                            (protein - protein_global.detach()).norm(dim=-1).mean()
                            + (ligand - ligand_global.detach()).norm(dim=-1).mean()
                        )
                    )
                protein_global, ligand_global = protein, ligand
    
            ligand_global = ligand_global + self.ligand_geometry_residual_scale.to(
                device=ligand_global.device, dtype=ligand_global.dtype
            ) * ligand_geometry_residual.to(ligand_global.dtype)
    
            global_lig_context = self.global_lig_context(ligand_global)
            global_res_context = self.global_res_context(protein_global)
            cache["encoded"] = dict(
                protein_global=protein_global,
                ligand_global=ligand_global,
                ligand_base=ligand_base,
                lig_chem=lig_chem,
                res_chem=res_chem,
                res_edge=res_edge,
                res_pair_base=res_pair_base,
                lig_edge=lig_edge,
                lig_pair_base=lig_pair_base,
                global_lig_context=global_lig_context,
                global_res_context=global_res_context,
                global_recycle_delta=global_recycle_delta,
            )
            cache["blocks"] = {}
        center_global = (protein_global.new_zeros((protein_global.shape[0], self.center_head.width),
                                                  dtype=torch.float32)
                         if self.center_head is not None else None)
        route_res = protein_global.new_zeros((int(protein_global.shape[0]),))
        ligand_pairformed = ligand_global
        protein_pairformed = protein_global
        all_lig: list[torch.Tensor] = []
        all_res: list[torch.Tensor] = []
        all_base_logits: list[torch.Tensor] = []
        all_logits: list[torch.Tensor] = []
        all_batch: list[torch.Tensor] = []
        pairformer_lig: list[torch.Tensor] = []
        pairformer_res: list[torch.Tensor] = []
        pairformer_logits_list: list[torch.Tensor] = []
        pairformer_z_list: list[torch.Tensor] = []
        pairformer_batch: list[torch.Tensor] = []
        broad_res_counts: list[int] = []
        pool_groups: list[tuple] = []
        selected_lig: list[torch.Tensor] = []
        selected_res: list[torch.Tensor] = []
        selected_atomwise_masks: list[torch.Tensor] = []
        selected_route_quota_masks: list[torch.Tensor] = []
        sparse_selection_diagnostics: list[Dict[str, float]] = []
        mixer_pair_update_norm: list[torch.Tensor] = []
        mixer_raw_logit_delta_norm: list[torch.Tensor] = []
        mixer_mixed_logit_delta_norm: list[torch.Tensor] = []
        global_belief_pair_delta: list[torch.Tensor] = []
        global_belief_logit_delta: list[torch.Tensor] = []
        global_belief_route_jsd: list[torch.Tensor] = []
        global_belief_route_entropy: list[torch.Tensor] = []
        debug_logits_by_pass: list[list[torch.Tensor]] = [
            [] for _ in range(self.global_recycle_steps)
        ]
        debug_route_res_by_pass: list[torch.Tensor] = [
            protein_global.new_zeros((int(protein_global.shape[0]),))
            for _ in range(self.global_recycle_steps)
        ] if return_recycle_diagnostics else []

        workspace8_stage = str(workspace8_stage or "DISABLED").strip().upper()
        if workspace8_stage not in {"DISABLED", "A1", "A2", "FRONT", "B_PROBATION", "B"}:
            raise ValueError(f"Unsupported Workspace8 stage: {workspace8_stage!r}")
        workspace8_active = bool(self.workspace8_enabled and self.workspace8_pair_head is not None)
        workspace8_front_only = bool(
            workspace8_active and workspace8_stage == "FRONT"
        )
        workspace8_takeover = bool(
            workspace8_active and workspace8_stage in {"B_PROBATION", "B"}
        )
        if workspace8_takeover and not workspace8_active:
            raise RuntimeError("Workspace8 takeover requested but the Workspace8 head is disabled.")
        workspace8_threshold = (
            self.workspace8_threshold_logit
            if workspace8_threshold_logit is None
            else float(workspace8_threshold_logit)
        )
        workspace8_protocol = (
            self.workspace8_selector_protocol
            if workspace8_selector_protocol is None
            else str(workspace8_selector_protocol).strip().lower()
        )
        if workspace8_protocol not in {"threshold_v1", "recall_safety_v1"}:
            raise ValueError(f"Unsupported Workspace8 selector protocol: {workspace8_protocol!r}")
        workspace8_tau_low = (
            self.workspace8_tau_low_logit
            if workspace8_tau_low_logit is None
            else float(workspace8_tau_low_logit)
        )
        workspace8_logits_list: list[torch.Tensor] = []
        workspace8_candidate_valid_list: list[torch.Tensor] = []
        workspace8_shadow_keep_list: list[torch.Tensor] = []
        workspace8_residue_logits = ligand_base.new_full(
            (int(res_batch.numel()),), -torch.inf, dtype=torch.float32
        )
        workspace8_residue_shadow_keep = torch.zeros(
            (int(res_batch.numel()),), device=device, dtype=torch.bool
        )
        selected_workspace8_masks: list[torch.Tensor] = []
        selected_workspace8_residue_anchor_masks: list[torch.Tensor] = []
        selected_workspace8_ligand_anchor_masks: list[torch.Tensor] = []
        selected_workspace8_core_masks: list[torch.Tensor] = []
        selected_workspace8_boundary_masks: list[torch.Tensor] = []
        workspace8_shadow_diagnostics: list[Dict[str, Any]] = []

        if cached_global:
            mixer_pair_update_norm = cache["diagnostics"]["mixer_pair_update_norm"]
            mixer_raw_logit_delta_norm = cache["diagnostics"]["mixer_raw_logit_delta_norm"]
            mixer_mixed_logit_delta_norm = cache["diagnostics"]["mixer_mixed_logit_delta_norm"]
            global_belief_pair_delta = cache["diagnostics"]["global_belief_pair_delta"]
            global_belief_logit_delta = cache["diagnostics"]["global_belief_logit_delta"]
            global_belief_route_jsd = cache["diagnostics"]["global_belief_route_jsd"]
            global_belief_route_entropy = cache["diagnostics"]["global_belief_route_entropy"]
            debug_logits_by_pass = cache["diagnostics"]["debug_logits_by_pass"]
            debug_route_res_by_pass = cache["diagnostics"]["debug_route_res_by_pass"]
        for b in range(int(n_atom.numel())):
            li = torch.nonzero(atom_batch == b, as_tuple=False).view(-1)
            ri = torch.nonzero(res_batch == b, as_tuple=False).view(-1)
            if li.numel() == 0 or ri.numel() == 0:
                continue
            if cached_global:
                saved = cache["blocks"][b]
                chem = saved["chem"]
                base_logits = saved["base_logits"]
                logits = saved["logits"]
                local_bond = saved["local_bond"]
                local_bond_attr = saved["local_bond_attr"]
                local_rotatable = saved["local_rotatable"]
                summary = saved["summary"]
                route_block = saved["route_block"]
            else:
                summary = None
                chem = self._chem_compat_matrix(lig_chem, res_chem, li, ri)
                base_logits = self._global_distogram_block(
                    global_lig_context[li], global_res_context[ri], chem
                )
                local_bond, local_bond_attr = self._local_edge_view(
                    lig_bond_edge_index, li, lig_bond_edge_attr
                )
                local_rotatable = None
                if torch.is_tensor(rotatable_bonds) and rotatable_bonds.numel() > 0:
                    local_rotatable_edge, _ = self._local_edge_view(
                        rotatable_bonds.to(device=device, dtype=torch.long).view(-1, 2).T,
                        li,
                    )
                    local_rotatable = local_rotatable_edge.T
                mixer_lig_edge, mixer_lig_feature = self._global_mixer_ligand_edges(
                    lig_atom_pos_seed.to(device=device, dtype=torch.float32)[li],
                    local_bond,
                    local_rotatable,
                )
                mixer_res_edge, mixer_res_feature = self._global_mixer_residue_edges(
                    prot_res_pos.to(device=device, dtype=torch.float32)[ri]
                )
                if _sc53_topology is not None:
                    chains, peptide_edges = _sc53_topology
                    src, dst = ri[mixer_res_edge[0]], ri[mixer_res_edge[1]]
                    peptide_keys = peptide_edges[0] * res_batch.numel() + peptide_edges[1]
                    both_keys = torch.cat((peptide_keys, peptide_edges[1] * res_batch.numel() + peptide_edges[0]))
                    covalent = torch.isin(src * res_batch.numel() + dst, both_keys)
                    mixer_res_feature = torch.cat((
                        mixer_res_feature[:, :-2],
                        (self.sc53_gamma_chain * (chains[src] == chains[dst])).float()[:, None],
                        (1 + self.sc53_gamma_peptide * covalent).float()[:, None]), -1)
                previous_pair = None
                previous_logits = None
                previous_route = None
                previous_uncertainty = None
                logits = base_logits
                pair = ligand_global.new_zeros(
                    (int(li.numel()), int(ri.numel()), self.pair_hidden)
                )
                mixer_stats: dict[str, torch.Tensor] = {}
                for global_recycle in range(self.global_recycle_steps):
                    final_pass = global_recycle + 1 == self.global_recycle_steps
                    grad_context = (
                        nullcontext()
                        if self.global_recycle_full_grad or final_pass
                        else torch.no_grad()
                    )
                    # The same mixer runs in no-grad belief passes and then in the
                    # gradient-bearing final pass. PyTorch 2.5 autocast may reuse a
                    # no-grad cached parameter cast during the checkpointed pass,
                    # making backward recomputation metadata differ from forward.
                    # A narrow cache-free autocast context preserves BF16 while
                    # keeping checkpoint forward/recompute semantics identical.
                    with grad_context, self._autocast_without_cache(device):
                        feedback = None
                        if global_recycle > 0:
                            if previous_pair is None or previous_logits is None or previous_route is None or previous_uncertainty is None:
                                raise RuntimeError("Global belief recycle lost its previous-pass state.")
                            feedback = self._global_belief_feedback(
                                pair=previous_pair,
                                logits=previous_logits,
                                route_logits_res=previous_route,
                                route_uncertainty=previous_uncertainty,
                            )
                        logits, pair, mixer_stats = self.global_pair_mixer(
                            ligand_single=ligand_global[li],
                            residue_single=protein_global[ri],
                            chemical_compatibility=chem,
                            base_distance_logits=base_logits,
                            ligand_edge_index=mixer_lig_edge,
                            ligand_edge_feature=mixer_lig_feature,
                            residue_edge_index=mixer_res_edge,
                            residue_edge_feature=mixer_res_feature,
                            initial_pair_bias=feedback,
                        )
                        proximity_pass = self._pair_proximity(logits)
                        route_pass = self._residue_route(proximity_pass)
                        uncertainty_pass = self._residue_route_uncertainty(logits, proximity_pass)
    
                    route_probability = torch.sigmoid(route_pass.to(torch.float32)).clamp(1e-6, 1.0 - 1e-6)
                    global_belief_route_entropy.append(
                        (-(route_probability * route_probability.log())
                         - (1.0 - route_probability) * (1.0 - route_probability).log()).mean()
                    )
                    if global_recycle > 0:
                        global_belief_pair_delta.append(
                            (pair.to(torch.float32) - previous_pair.detach().to(torch.float32)).norm(dim=-1).mean()
                        )
                        global_belief_logit_delta.append(
                            (logits.to(torch.float32) - previous_logits.detach().to(torch.float32)).norm(dim=-1).mean()
                        )
                        global_belief_route_jsd.append(self._belief_jsd(previous_route.detach(), route_pass))
                    if return_recycle_diagnostics:
                        debug_logits_by_pass[global_recycle].append(logits.detach().to(torch.bfloat16))
                        debug_route_res_by_pass[global_recycle] = debug_route_res_by_pass[global_recycle].index_copy(
                            0, ri, route_pass.detach().to(debug_route_res_by_pass[global_recycle].dtype)
                        )
                    previous_pair = pair.detach() if self.global_recycle_detach else pair
                    previous_logits = logits.detach() if self.global_recycle_detach else logits
                    previous_route = route_pass.detach() if self.global_recycle_detach else route_pass
                    previous_uncertainty = uncertainty_pass.detach() if self.global_recycle_detach else uncertainty_pass
    
                mixer_pair_update_norm.append(mixer_stats["pair_update_norm"])
                mixer_raw_logit_delta_norm.append(mixer_stats["raw_logit_delta_norm"])
                mixer_mixed_logit_delta_norm.append(mixer_stats["mixed_logit_delta_norm"])
                proximity = self._pair_proximity(logits)
                if self.center_head is not None:
                    # Final Global recycle only; pool here instead of retaining another A*R*H tensor.
                    local_res_index = torch.arange(ri.numel(), device=device).repeat(li.numel())
                    summary, _ = self.center_head.global_pool(
                        pair.reshape(-1, self.pair_hidden), logits.reshape(-1, self.global_distance_bins),
                        local_res_index, ri.numel())
                route_block = self._residue_route(proximity)
                cache["blocks"][b] = dict(
                    chem=chem,
                    base_logits=base_logits,
                    logits=logits,
                    local_bond=local_bond,
                    local_bond_attr=local_bond_attr,
                    local_rotatable=local_rotatable,
                    summary=summary,
                    route_block=route_block,
                )
            if self.center_head is not None:
                center_global = center_global.index_copy(0, ri, summary)
            route_res = route_res.index_copy(0, ri, route_block.to(route_res.dtype))
            pair_lig = li[:, None].expand(-1, int(ri.numel())).reshape(-1)
            pair_res = ri[None, :].expand(int(li.numel()), -1).reshape(-1)
            all_lig.append(pair_lig)
            all_res.append(pair_res)
            all_base_logits.append(base_logits.reshape(-1, self.global_distance_bins))
            all_logits.append(logits.reshape(-1, self.global_distance_bins))
            all_batch.append(torch.full_like(pair_lig, int(b)))

            # The route-free global distogram alone selects the broad pocket.
            # Holo labels never enter this forward selection.
            if _sc53_cache_only:
                continue
            if _sc53_broad_mask is None:
                broad_local = self._select_broad_residues(route_block)
            else:
                if _sc53_broad_mask.shape != res_batch.shape or _sc53_broad_mask.dtype != torch.bool:
                    raise ValueError("SC53_INITIAL_SUPPORT_SHAPE")
                broad_local = torch.nonzero(_sc53_broad_mask[ri], as_tuple=False).view(-1)
                if _sc53_preserve_broad_order:
                    original_order=self._select_broad_residues(route_block)
                    original_order=original_order[_sc53_broad_mask[ri[original_order]]]
                    is_original=torch.zeros_like(route_block,dtype=torch.bool)
                    is_original[original_order]=True
                    added=broad_local[~is_original[broad_local]]
                    broad_local=torch.cat((original_order,added))
                if not broad_local.numel():
                    raise ValueError("SC53_EMPTY_INITIAL_SUPPORT")
            broad_ri = ri[broad_local]
            broad_res_counts.append(int(broad_ri.numel()))
            pool_groups.append((int(li.numel()),broad_ri))
            local_res_edge, _ = self._local_edge_view(
                res_edge, broad_ri
            )
            pf_lig, pf_res, pf_z, pf_logits = self.local_pairformer(
                ligand_single=ligand_global[li],
                residue_single=protein_global[broad_ri],
                base_distance_logits=logits[:, broad_local, :],
                chemical_compatibility=chem[:, broad_local, :],
                ligand_seed_pos=lig_atom_pos_seed.to(device=device, dtype=torch.float32)[li],
                residue_apo_pos=prot_res_pos.to(device=device, dtype=torch.float32)[broad_ri],
                ligand_bond_edge_index=local_bond,
                ligand_bond_edge_attr=local_bond_attr,
                ligand_rotatable_bonds=local_rotatable,
                residue_edge_index=local_res_edge,
                instance_pair_bias=(None if _sc53_instance_pair_bias is None else
                                    _sc53_instance_pair_bias[broad_ri]),
            )
            ligand_pairformed = ligand_pairformed.index_copy(0, li, pf_lig)
            protein_pairformed = protein_pairformed.index_copy(0, broad_ri, pf_res)

            pf_pair_lig = li[:, None].expand(-1, int(broad_ri.numel())).reshape(-1)
            pf_pair_res = broad_ri[None, :].expand(int(li.numel()), -1).reshape(-1)
            pairformer_lig.append(pf_pair_lig)
            pairformer_res.append(pf_pair_res)
            pairformer_logits_list.append(pf_logits.reshape(-1, self.global_distance_bins))
            pairformer_z_list.append(pf_z.reshape(-1, self.pair_hidden))
            pairformer_batch.append(torch.full_like(pf_pair_lig, int(b)))

            if workspace8_active:
                head_input = pf_z.detach() if workspace8_stage == "A1" else pf_z
                if not bool(torch.isfinite(head_input).all().item()):
                    raise RuntimeError(
                        "WORKSPACE8_NONFINITE_PAIR_REPRESENTATION"
                    )
                ws_logits = self.workspace8_pair_head(head_input).squeeze(-1).to(torch.float32)
                # Every materialized ligand-atom x Broad-residue entry is a
                # structurally valid forward candidate. Numerical health is a
                # separate fail-fast contract; it must never silently remove a
                # bad logit from supervision/readiness by relabeling it invalid.
                ws_candidate_valid = torch.ones_like(ws_logits, dtype=torch.bool)
                if not bool(torch.isfinite(ws_logits).all().item()):
                    raise RuntimeError("WORKSPACE8_NONFINITE_LOGIT")
                shadow_sl, shadow_sr, shadow_workspace_mask, shadow_provenance, shadow_diag = self._select_workspace8_edges(
                    ws_logits,
                    ws_candidate_valid,
                    li,
                    broad_ri,
                    threshold_logit=workspace8_threshold,
                    selector_protocol=workspace8_protocol,
                    tau_low_logit=workspace8_tau_low,
                    return_diagnostics=True,
                    return_provenance=True,
                    expand_to_cover=_sc53_expand_workspace8,
                )
                ws_shadow_keep = torch.zeros_like(ws_candidate_valid, dtype=torch.bool)
                lig_lut = torch.full(
                    (int(atom_batch.numel()),), -1, device=device, dtype=torch.long
                )
                res_lut = torch.full(
                    (int(res_batch.numel()),), -1, device=device, dtype=torch.long
                )
                lig_lut[li] = torch.arange(int(li.numel()), device=device)
                res_lut[broad_ri] = torch.arange(int(broad_ri.numel()), device=device)
                ws_shadow_keep[lig_lut[shadow_sl], res_lut[shadow_sr]] = True
                workspace8_logits_list.append(ws_logits.reshape(-1))
                workspace8_candidate_valid_list.append(ws_candidate_valid.reshape(-1))
                workspace8_shadow_keep_list.append(ws_shadow_keep.reshape(-1))
                workspace8_shadow_diagnostics.append(shadow_diag)
                residue_logits_local = ws_logits.masked_fill(~ws_candidate_valid, -torch.inf).amax(dim=0)
                residue_keep_local = ws_shadow_keep.any(dim=0)
                workspace8_residue_logits = workspace8_residue_logits.index_copy(
                    0, broad_ri, residue_logits_local
                )
                workspace8_residue_shadow_keep[broad_ri] = residue_keep_local

            # Phase-I Front Consolidation ends at Workspace8.  It deliberately
            # does not create a legacy Top-K edge set or execute Sparse Cross;
            # the learned Workspace8 shadow selection remains fully available
            # for loss and diagnostics.
            if workspace8_front_only:
                continue

            pf_proximity = self._pair_proximity(pf_logits)
            if workspace8_takeover:
                sl, sr = shadow_sl, shadow_sr
                sl_workspace8, sparse_diag = shadow_workspace_mask, shadow_diag
                sl_atomwise = torch.zeros_like(sl_workspace8)
                sl_route_quota = torch.zeros_like(sl_workspace8)
                sl_workspace8_residue_anchor = shadow_provenance["residue_anchor"]
                sl_workspace8_ligand_anchor = shadow_provenance["ligand_anchor"]
                sl_workspace8_core = shadow_provenance["core"]
                sl_workspace8_boundary = shadow_provenance["boundary"]
            else:
                sl, sr, sl_atomwise, sl_route_quota, sparse_diag = self._select_static_edges(
                    selector_score_for_topk(pf_proximity, dtype=logits.dtype),
                    route_block[broad_local],
                    li,
                    broad_ri,
                    return_diagnostics=True,
                )
                sl_workspace8 = torch.zeros_like(sl_atomwise)
                sl_workspace8_residue_anchor = torch.zeros_like(sl_atomwise)
                sl_workspace8_ligand_anchor = torch.zeros_like(sl_atomwise)
                sl_workspace8_core = torch.zeros_like(sl_atomwise)
                sl_workspace8_boundary = torch.zeros_like(sl_atomwise)
            selected_lig.append(sl)
            selected_res.append(sr)
            selected_atomwise_masks.append(sl_atomwise)
            selected_route_quota_masks.append(sl_route_quota)
            selected_workspace8_masks.append(sl_workspace8)
            selected_workspace8_residue_anchor_masks.append(sl_workspace8_residue_anchor)
            selected_workspace8_ligand_anchor_masks.append(sl_workspace8_ligand_anchor)
            selected_workspace8_core_masks.append(sl_workspace8_core)
            selected_workspace8_boundary_masks.append(sl_workspace8_boundary)
            sparse_selection_diagnostics.append(sparse_diag)

        if _sc53_cache_only:
            cache["diagnostics"] = dict(
                mixer_pair_update_norm=mixer_pair_update_norm,
                mixer_raw_logit_delta_norm=mixer_raw_logit_delta_norm,
                mixer_mixed_logit_delta_norm=mixer_mixed_logit_delta_norm,
                global_belief_pair_delta=global_belief_pair_delta,
                global_belief_logit_delta=global_belief_logit_delta,
                global_belief_route_jsd=global_belief_route_jsd,
                global_belief_route_entropy=global_belief_route_entropy,
                debug_logits_by_pass=debug_logits_by_pass,
                debug_route_res_by_pass=debug_route_res_by_pass,
            )
            global_lig = torch.cat(all_lig) if all_lig else torch.zeros((0,), device=device, dtype=torch.long)
            global_res = torch.cat(all_res) if all_res else torch.zeros((0,), device=device, dtype=torch.long)
            global_logits = (
                torch.cat(all_logits)
                if all_logits
                else ligand_global.new_zeros((0, self.global_distance_bins))
            )
            global_base_logits = (
                torch.cat(all_base_logits)
                if all_base_logits
                else ligand_global.new_zeros((0, self.global_distance_bins))
            )
            global_batch = torch.cat(all_batch) if all_batch else torch.zeros((0,), device=device, dtype=torch.long)
            global_contact_prob = self._contact_probability(global_logits)
            global_contact_logits = torch.logit(global_contact_prob).to(global_logits.dtype)
            global_legacy_distance_logits = self._global_to_legacy_distance_logits(global_logits)
            global_uncertainty_logits = torch.logit(
                self._distance_uncertainty(global_logits)
            ).to(global_logits.dtype)
            cache["public"] = dict(
                global_lig=global_lig,
                global_res=global_res,
                global_logits=global_logits,
                global_base_logits=global_base_logits,
                global_batch=global_batch,
                global_contact_logits=global_contact_logits,
                global_legacy_distance_logits=global_legacy_distance_logits,
                global_uncertainty_logits=global_uncertainty_logits,
            )
            return cache

        if cached_global:
            global_lig=cache["public"]["global_lig"]
            global_res=cache["public"]["global_res"]
            global_logits=cache["public"]["global_logits"]
            global_base_logits=cache["public"]["global_base_logits"]
            global_batch=cache["public"]["global_batch"]
        else:
            global_lig = torch.cat(all_lig) if all_lig else torch.zeros((0,), device=device, dtype=torch.long)
            global_res = torch.cat(all_res) if all_res else torch.zeros((0,), device=device, dtype=torch.long)
            global_logits = (
                torch.cat(all_logits)
                if all_logits
                else ligand_global.new_zeros((0, self.global_distance_bins))
            )
            global_base_logits = (
                torch.cat(all_base_logits)
                if all_base_logits
                else ligand_global.new_zeros((0, self.global_distance_bins))
            )
            global_batch = torch.cat(all_batch) if all_batch else torch.zeros((0,), device=device, dtype=torch.long)
        pairformer_edge_lig = (
            torch.cat(pairformer_lig) if pairformer_lig else torch.zeros((0,), device=device, dtype=torch.long)
        )
        pairformer_edge_res = (
            torch.cat(pairformer_res) if pairformer_res else torch.zeros((0,), device=device, dtype=torch.long)
        )
        pairformer_logits = (
            torch.cat(pairformer_logits_list)
            if pairformer_logits_list
            else ligand_global.new_zeros((0, self.global_distance_bins))
        )
        pairformer_z = (
            torch.cat(pairformer_z_list)
            if pairformer_z_list
            else ligand_global.new_zeros((0, self.pair_hidden))
        )
        pairformer_edge_batch = (
            torch.cat(pairformer_batch) if pairformer_batch else torch.zeros((0,), device=device, dtype=torch.long)
        )
        ligand_global = ligand_pairformed
        protein_global = protein_pairformed
        edge_lig = torch.cat(selected_lig) if selected_lig else torch.zeros((0,), device=device, dtype=torch.long)
        edge_res = torch.cat(selected_res) if selected_res else torch.zeros((0,), device=device, dtype=torch.long)
        edge_atomwise_mask = (
            torch.cat(selected_atomwise_masks)
            if selected_atomwise_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        edge_route_quota_mask = (
            torch.cat(selected_route_quota_masks)
            if selected_route_quota_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        edge_workspace8_mask = (
            torch.cat(selected_workspace8_masks)
            if selected_workspace8_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        edge_workspace8_residue_anchor_mask = (
            torch.cat(selected_workspace8_residue_anchor_masks)
            if selected_workspace8_residue_anchor_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        edge_workspace8_ligand_anchor_mask = (
            torch.cat(selected_workspace8_ligand_anchor_masks)
            if selected_workspace8_ligand_anchor_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        edge_workspace8_core_mask = (
            torch.cat(selected_workspace8_core_masks)
            if selected_workspace8_core_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        edge_workspace8_boundary_mask = (
            torch.cat(selected_workspace8_boundary_masks)
            if selected_workspace8_boundary_masks
            else torch.zeros((0,), device=device, dtype=torch.bool)
        )
        if not (
            edge_atomwise_mask.numel()
            == edge_route_quota_mask.numel()
            == edge_workspace8_mask.numel()
            == edge_workspace8_residue_anchor_mask.numel()
            == edge_workspace8_ligand_anchor_mask.numel()
            == edge_workspace8_core_mask.numel()
            == edge_workspace8_boundary_mask.numel()
            == edge_lig.numel()
        ):
            raise RuntimeError("Static sparse selection provenance is not edge-aligned.")
        edge_batch = atom_batch[edge_lig] if edge_lig.numel() else torch.zeros((0,), device=device, dtype=torch.long)

        sparse_recycle_delta: list[torch.Tensor] = []
        if workspace8_front_only:
            # Preserve the public Static output schema without running a module
            # that Phase I neither supervises nor updates.  PF logits are the
            # canonical final local geometry for this phase; Z_lr is explicitly
            # empty until Phase II trains Sparse Cross.
            selected_base_logits = ligand_global.new_zeros(
                (0, self.global_distance_bins)
            )
            z_base = ligand_global.new_zeros((0, self.pair_hidden))
            ligand_sparse, protein_sparse, z_sparse = (
                ligand_global,
                protein_global,
                z_base,
            )
            refined_global_logits = selected_base_logits
            final_broad_logits = pairformer_logits
        else:
            selected_base_logits = self._gather_global_pairs(
                pairformer_logits,
                pairformer_edge_lig,
                pairformer_edge_res,
                edge_lig,
                edge_res,
                int(res_batch.numel()),
            )
            selected_pairformer_z = self._gather_global_pairs(
                pairformer_z,
                pairformer_edge_lig,
                pairformer_edge_res,
                edge_lig,
                edge_res,
                int(res_batch.numel()),
            )
            edge_chem = self._chem_compat_edges(lig_chem, res_chem, edge_lig, edge_res)
            edge_proximity_logit = torch.logit(
                self._pair_proximity(selected_base_logits).clamp(1e-6, 1.0 - 1e-6)
            ).to(ligand_global.dtype)
            if edge_lig.numel():
                z_base = self.cross_init(
                    torch.cat(
                        [
                            ligand_global[edge_lig],
                            protein_global[edge_res],
                            global_lig_context[edge_lig],
                            global_res_context[edge_res],
                            route_res[edge_res, None].to(ligand_global.dtype),
                            edge_proximity_logit[:, None],
                            edge_chem,
                        ],
                        dim=-1,
                    )
                )
                z_base = z_base + self.global_distogram_to_pair(
                    torch.log_softmax(selected_base_logits.to(torch.float32), dim=-1).to(z_base.dtype)
                )
                z_base = z_base + self.local_pairformer_bridge_scale.to(z_base.dtype) * selected_pairformer_z.to(z_base.dtype)
            else:
                z_base = ligand_global.new_zeros((0, self.pair_hidden))

            # Shared-weight sparse cross recycling over the distogram-selected
            # interface. The global route remains fixed and cannot be contaminated.
            ligand_sparse, protein_sparse, z_sparse = ligand_global, protein_global, z_base
            for recycle in range(self.sparse_recycle_steps):
                ligand = ligand_global
                protein = protein_global
                z_lr = z_base
                if recycle > 0:
                    l_prev = ligand_sparse.detach() if self.recycle_detach else ligand_sparse
                    p_prev = protein_sparse.detach() if self.recycle_detach else protein_sparse
                    z_prev = z_sparse.detach() if self.recycle_detach else z_sparse
                    ligand = ligand + self.sparse_recycle_single(l_prev)
                    protein = protein + self.sparse_recycle_single(p_prev)
                    z_lr = z_lr + self.recycle_pair(z_prev)
                for block in self.cross_blocks:
                    if self.training and self.checkpoint_cross_blocks:
                        ligand, protein, z_lr = checkpoint(
                            lambda l, r, z, _block=block: _block(
                                l, r, z, edge_lig, edge_res, lig_edge, lig_pair_base, res_edge, res_pair_base
                            ),
                            ligand,
                            protein,
                            z_lr,
                            use_reentrant=False,
                        )
                    else:
                        ligand, protein, z_lr = block(
                            ligand, protein, z_lr, edge_lig, edge_res, lig_edge, lig_pair_base, res_edge, res_pair_base
                        )
                if recycle > 0 and z_lr.numel():
                    sparse_recycle_delta.append((z_lr - z_sparse.detach()).norm(dim=-1).mean())
                ligand_sparse, protein_sparse, z_sparse = ligand, protein, z_lr

            refined_global_logits = selected_base_logits + self.sparse_distance_residual(z_sparse).to(selected_base_logits.dtype)
            final_broad_logits = self._merge_selected_pair_values(
                pairformer_logits,
                pairformer_edge_lig,
                pairformer_edge_res,
                refined_global_logits,
                edge_lig,
                edge_res,
                int(res_batch.numel()),
            )
        local_pocket_logits_res, final_pocket_logits_res, broad_res_mask = self._pool_pair_proximity_to_residues(
            self._pair_proximity(final_broad_logits),
            pairformer_edge_res,
            route_res,
            groups=pool_groups if _sc53_fast_pool else None,
        )
        if cached_global:
            global_contact_logits=cache["public"]["global_contact_logits"]
            global_legacy_distance_logits=cache["public"]["global_legacy_distance_logits"]
            global_uncertainty_logits=cache["public"]["global_uncertainty_logits"]
        else:
            global_contact_prob = self._contact_probability(global_logits)
            global_contact_logits = torch.logit(global_contact_prob).to(global_logits.dtype)
            global_legacy_distance_logits = self._global_to_legacy_distance_logits(global_logits)
            global_uncertainty_logits = torch.logit(
                self._distance_uncertainty(global_logits)
            ).to(global_logits.dtype)
        selected_contact = self._contact_probability(refined_global_logits)
        contact_logits = torch.logit(selected_contact).to(z_sparse.dtype)
        distance_logits = self._global_to_legacy_distance_logits(refined_global_logits)
        uncertainty_logits = torch.logit(self._distance_uncertainty(refined_global_logits)).to(z_sparse.dtype)
        # Retired auxiliary heads are represented by neutral, parameter-free
        # tensors so trained downstream scorer shapes remain loadable. New
        # terminal scorers should use canonical S/Z and distogram views.
        torsion_count = int(rotatable_bonds.shape[0]) if torch.is_tensor(rotatable_bonds) else 0
        nci_logits = z_sparse.new_zeros((int(z_sparse.shape[0]), self.nci_types))
        torsion_context = ligand_sparse.new_zeros((torsion_count, self.hidden))
        chi_context = protein_sparse.new_zeros((int(protein_sparse.shape[0]), self.hidden))
        res_context = protein_sparse.new_zeros((int(protein_sparse.shape[0]), self.hidden))
        torsion_relevance = ligand_sparse.new_zeros((torsion_count,))
        chi_relevance = protein_sparse.new_zeros((int(protein_sparse.shape[0]),))
        resframe_relevance = protein_sparse.new_zeros((int(protein_sparse.shape[0]),))
        recycle_stats: Dict[str, object] = {
            "recycle_steps": int(self.recycle_steps),
            "intra_recycle_steps": int(self.intra_recycle_steps),
            "global_recycle_steps": int(self.global_recycle_steps),
            "sparse_recycle_steps": int(self.sparse_recycle_steps),
            "recycle_detach": bool(self.recycle_detach),
            "global_recycle_detach": bool(self.global_recycle_detach),
            "global_recycle_full_grad": bool(self.global_recycle_full_grad),
            "edge_count": int(edge_lig.numel()),
            "global_single_delta_norm": (
                torch.stack(global_recycle_delta).mean()
                if global_recycle_delta
                else ligand_sparse.new_zeros(())
            ),
            "z_lr_delta_norm": (
                torch.stack(sparse_recycle_delta).mean()
                if sparse_recycle_delta
                else ligand_sparse.new_zeros(())
            ),
            "edge_jaccard": ligand_sparse.new_ones(()),
            "global_belief_pair_delta_norm": (
                torch.stack(global_belief_pair_delta).mean()
                if global_belief_pair_delta else ligand_sparse.new_zeros(())
            ),
            "global_belief_logit_delta_norm": (
                torch.stack(global_belief_logit_delta).mean()
                if global_belief_logit_delta else ligand_sparse.new_zeros(())
            ),
            "global_belief_route_jsd": (
                torch.stack(global_belief_route_jsd).mean()
                if global_belief_route_jsd else ligand_sparse.new_zeros(())
            ),
            "global_belief_route_entropy": (
                torch.stack(global_belief_route_entropy).mean()
                if global_belief_route_entropy else ligand_sparse.new_zeros(())
            ),
            "global_recycle_pair_scale": self.global_recycle_pair_scale.to(torch.float32).mean(),
            "global_recycle_distance_scale": self.global_recycle_distance_scale.to(torch.float32).mean(),
            "global_recycle_route_scale": self.global_recycle_route_scale.to(torch.float32).mean(),
        }
        if return_recycle_diagnostics:
            recycle_stats.update({
                "debug_global_distance_logits_by_pass": tuple(
                    torch.cat([value.reshape(-1, self.global_distance_bins) for value in values], dim=0)
                    if values else ligand_sparse.new_zeros((0, self.global_distance_bins), dtype=torch.bfloat16)
                    for values in debug_logits_by_pass
                ),
                "debug_route_logits_res_by_pass": tuple(
                    value.detach().to(torch.bfloat16) for value in debug_route_res_by_pass
                ),
            })
        global_stats: Dict[str, object] = {
            "pair_count": int(global_logits.shape[0]),
            "distance_bins": int(self.global_distance_bins),
            "route_topm": int(self.global_route_topm),
            "route_sigma": float(self.global_route_sigma),
            # Loss-only consumers use the exact forward buffer rather than
            # reconstructing an allegedly equivalent selector kernel.
            "route_kernel": self.global_route_kernel,
            "pre_cross_route_free": True,
            "retired_auxiliary_heads_present": False,
            "selected_refined_pair_count": int(refined_global_logits.shape[0]),
            "final_broad_pair_count": int(final_broad_logits.shape[0]),
            "anchor_free_static": True,
            "pocket_pooling": self.pocket_pooling,
            "pocket_pool_topm": int(self.pocket_pool_topm),
            "residue_proximity_cutoff": float(self.residue_proximity_cutoff),
            "residue_proximity_softness": float(self.residue_proximity_softness),
            "global_supervision_pre_route": True,
            "global_pair_mixer_pre_route": True,
            "global_pair_mixer_residual_scale": self.global_pair_mixer.residual_scale.to(torch.float32).mean(),
            "global_pair_mixer_pair_update_norm": (
                torch.stack(mixer_pair_update_norm).mean()
                if mixer_pair_update_norm else ligand_sparse.new_zeros(())
            ),
            "global_pair_mixer_raw_logit_delta_norm": (
                torch.stack(mixer_raw_logit_delta_norm).mean()
                if mixer_raw_logit_delta_norm else ligand_sparse.new_zeros(())
            ),
            "global_pair_mixer_mixed_logit_delta_norm": (
                torch.stack(mixer_mixed_logit_delta_norm).mean()
                if mixer_mixed_logit_delta_norm else ligand_sparse.new_zeros(())
            ),
        }
        pairformer_stats: Dict[str, object] = {
            "pair_count": int(pairformer_logits.shape[0]),
            "workspace8_capacity_policy": "minimum_anchor_cap_v1" if _sc53_expand_workspace8 else "legacy_fixed_v1",
            "workspace8_configured_caps": [item.get("configured_cap") for item in sparse_selection_diagnostics],
            "workspace8_cap_expanded_n": sum(item.get("anchor_cap_expanded", 0.) for item in sparse_selection_diagnostics),
            "broad_res_min": int(min(broad_res_counts)) if broad_res_counts else 0,
            "broad_res_max": int(max(broad_res_counts)) if broad_res_counts else 0,
            "broad_res_mean": float(sum(broad_res_counts) / max(len(broad_res_counts), 1)),
            "broad_res_cap": int(self.pairformer_broad_max_res),
            "label_free_route_selection": True,
            "sparse_configured_cap": int(self.max_refined_edges),
            "sparse_pre_cap_unique_pair_sum": float(
                sum(item["pre_cap_unique_pair_n"] for item in sparse_selection_diagnostics)
            ),
            "sparse_post_cap_pair_sum": float(
                sum(item["post_cap_pair_n"] for item in sparse_selection_diagnostics)
            ),
            "sparse_feasible_pair_sum": float(
                sum(item["feasible_pair_n"] for item in sparse_selection_diagnostics)
            ),
            "sparse_cap_evaluable_n": float(
                sum(item["cap_evaluable"] for item in sparse_selection_diagnostics)
            ),
            "sparse_cap_applied_n": float(
                sum(item["cap_applied"] for item in sparse_selection_diagnostics)
            ),
            "workspace8_enabled": bool(workspace8_active),
            "workspace8_stage": workspace8_stage,
            "workspace8_threshold_logit": float(workspace8_threshold),
            "workspace8_selector_protocol": workspace8_protocol,
            "workspace8_tau_core": float(workspace8_threshold),
            "workspace8_tau_low": float(workspace8_tau_low),
            "workspace8_emergency_n": float(
                sum(item.get("workspace8_emergency", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_admitted_residue_sum": float(
                sum(item.get("workspace8_admitted_residue_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_shadow_emergency_n": float(
                sum(item.get("workspace8_emergency", 0.0) for item in workspace8_shadow_diagnostics)
            ),
            "workspace8_shadow_cap_applied_n": float(
                sum(item.get("cap_applied", 0.0) for item in workspace8_shadow_diagnostics)
            ),
            "workspace8_pre_cap_candidate_sum": float(
                sum(item.get("pre_cap_candidate_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_residue_anchor_sum": float(
                sum(item.get("residue_anchor_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_ligand_anchor_sum": float(
                sum(item.get("ligand_anchor_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_unique_anchor_sum": float(
                sum(item.get("unique_anchor_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_core_sum": float(
                sum(item.get("core_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_boundary_sum": float(
                sum(item.get("boundary_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_selected_residue_sum_phase2": float(
                sum(item.get("selected_residue_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_ligand_atom_covered_sum": float(
                sum(item.get("ligand_atom_covered_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_ligand_atom_evaluable_sum": float(
                sum(item.get("ligand_atom_evaluable_n", 0.0) for item in sparse_selection_diagnostics)
            ),
            "workspace8_anchor_cap_infeasible_n": float(
                sum(item.get("anchor_cap_infeasible", 0.0) for item in sparse_selection_diagnostics)
            ),
        }
        center_logits = None
        center_features = None
        center_inputs = None
        if self.center_head is not None:
            center_inputs = dict(
                protein_global=(cache["encoded"]["protein_global"]
                    if _sc53_return_features and not _sc53_center_legacy_single else protein_global),
                protein_final=protein_sparse,
                ligand_final=ligand_sparse, atom_batch=atom_batch, res_batch=res_batch,
                global_summary=center_global, pf_pair=pairformer_z, pf_logits=pairformer_logits,
                pf_res=pairformer_edge_res, sparse_pair=z_sparse, sparse_logits=refined_global_logits,
                sparse_res=edge_res, route_logits=route_res, local_logits=local_pocket_logits_res,
                broad_mask=broad_res_mask, workspace_logits=workspace8_residue_logits,
                workspace_active=workspace8_active)
            if not _sc53_skip_center:
                center_logits = self.center_head(**center_inputs,return_features=_sc53_return_features)
                if _sc53_return_features:
                    center_logits, center_features = center_logits
        return StaticApoLigandPriorOutput(
            center_features_res=center_features,
            global_summary_res=center_global if _sc53_return_features else None,
            sc53_center_inputs=center_inputs if _sc53_skip_center else None,
            center_logits_res=center_logits,
            s_lig=ligand_sparse,
            s_res=protein_sparse,
            z_lr=z_sparse,
            edge_lig_index=edge_lig,
            edge_res_index=edge_res,
            edge_batch=edge_batch,
            route_logits_res=route_res,
            local_pocket_logits_res=local_pocket_logits_res,
            final_pocket_logits_res=final_pocket_logits_res,
            pocket_logits_res=final_pocket_logits_res,
            broad_res_mask=broad_res_mask,
            contact_logits=contact_logits,
            distance_logits=distance_logits,
            nci_logits=nci_logits,
            uncertainty_logits=uncertainty_logits,
            torsion_context=torsion_context,
            chi_context=chi_context,
            res_context=res_context,
            torsion_relevance_logits=torsion_relevance,
            chi_relevance_logits=chi_relevance,
            resframe_relevance_logits=resframe_relevance,
            broad_lig_query=global_lig_context,
            broad_res_key=global_res_context,
            global_distance_logits=global_logits,
            global_base_distance_logits=global_base_logits,
            global_edge_lig_index=global_lig,
            global_edge_res_index=global_res,
            global_edge_batch=global_batch,
            global_route_logits_res=route_res,
            global_distance_bin_centers=self.global_distance_bin_centers,
            global_contact_logits=global_contact_logits,
            global_legacy_distance_logits=global_legacy_distance_logits,
            global_uncertainty_logits=global_uncertainty_logits,
            selected_global_distance_logits=refined_global_logits,
            pairformer_distance_logits=pairformer_logits,
            pairformer_edge_lig_index=pairformer_edge_lig,
            pairformer_edge_res_index=pairformer_edge_res,
            pairformer_edge_batch=pairformer_edge_batch,
            final_broad_distance_logits=final_broad_logits,
            final_broad_edge_lig_index=pairformer_edge_lig,
            final_broad_edge_res_index=pairformer_edge_res,
            final_broad_edge_batch=pairformer_edge_batch,
            selected_pair_proximity=self._pair_proximity(refined_global_logits),
            selected_pair_atomwise_mask=edge_atomwise_mask,
            selected_pair_route_quota_mask=edge_route_quota_mask,
            workspace8_pair_logits=(
                torch.cat(workspace8_logits_list)
                if workspace8_logits_list
                else ligand_sparse.new_zeros((0,), dtype=torch.float32)
            ),
            workspace8_pair_candidate_valid=(
                torch.cat(workspace8_candidate_valid_list)
                if workspace8_candidate_valid_list
                else torch.zeros((0,), device=device, dtype=torch.bool)
            ),
            workspace8_pair_shadow_keep=(
                torch.cat(workspace8_shadow_keep_list)
                if workspace8_shadow_keep_list
                else torch.zeros((0,), device=device, dtype=torch.bool)
            ),
            workspace8_residue_logits=workspace8_residue_logits,
            workspace8_residue_shadow_keep=workspace8_residue_shadow_keep,
            selected_pair_workspace8_mask=edge_workspace8_mask,
            selected_pair_workspace8_residue_anchor_mask=edge_workspace8_residue_anchor_mask,
            selected_pair_workspace8_ligand_anchor_mask=edge_workspace8_ligand_anchor_mask,
            selected_pair_workspace8_core_mask=edge_workspace8_core_mask,
            selected_pair_workspace8_boundary_mask=edge_workspace8_boundary_mask,
            workspace8_stage=workspace8_stage,
            nci_available=False,
            pairformer_stats=pairformer_stats,
            global_distogram_stats=global_stats,
            recycle_stats=recycle_stats,
        )
