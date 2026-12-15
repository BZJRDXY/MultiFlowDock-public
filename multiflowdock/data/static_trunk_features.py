from __future__ import annotations

"""No-leak validation for apo/seed Static Trunk inputs."""

from dataclasses import dataclass
from typing import Any, Optional

import torch


STATIC_SEED_SOURCE_GRAPH = "graph"
STATIC_SEED_SOURCE_RDKIT_MIN = "rdkit_min_energy_sidecar"


@dataclass(frozen=True)
class StaticTrunkForwardInputs:
    lig_atom_feat: torch.Tensor
    lig_atom_pos_seed: torch.Tensor
    lig_bond_edge_index: torch.Tensor
    atom_batch: torch.Tensor
    n_atom: torch.Tensor
    prot_res_feat: torch.Tensor
    prot_res_pos: torch.Tensor
    res_batch: torch.Tensor
    prot_res_edge_index: Optional[torch.Tensor]
    edge_anchor_res_index: Optional[torch.Tensor]
    edge_anchor_res_weight: Optional[torch.Tensor]
    anchor_batch: Optional[torch.Tensor]
    sidecar_esm_res_emb: Optional[torch.Tensor]
    rotatable_bonds: Optional[torch.Tensor]
    seed_source: str


def _resolve_static_seed(batch: Any, cfg: Any) -> tuple[torch.Tensor, str]:
    source = str(getattr(cfg, "static_ligand_seed_source", STATIC_SEED_SOURCE_GRAPH) if cfg is not None else STATIC_SEED_SOURCE_GRAPH).strip().lower()
    if source == STATIC_SEED_SOURCE_GRAPH:
        seed = getattr(batch, "lig_atom_pos_seed", None)
        if not torch.is_tensor(seed) or seed.ndim != 2 or seed.shape[-1] != 3:
            raise ValueError("Static Trunk graph seed source requires packed lig_atom_pos_seed [A,3].")
        return seed, source

    if source != STATIC_SEED_SOURCE_RDKIT_MIN:
        raise ValueError(
            f"Unsupported static_ligand_seed_source={source!r}; expected "
            f"{STATIC_SEED_SOURCE_GRAPH!r} or {STATIC_SEED_SOURCE_RDKIT_MIN!r}."
        )

    seed = getattr(batch, "static_lig_atom_pos_seed", None)
    valid = getattr(batch, "static_lig_atom_seed_valid", None)
    energy = getattr(batch, "static_lig_atom_seed_energy", None)
    n_atom = getattr(batch, "n_atom", None)
    expected_atoms = int(n_atom.sum().item()) if torch.is_tensor(n_atom) else -1
    expected_batch = int(n_atom.numel()) if torch.is_tensor(n_atom) else -1
    if not torch.is_tensor(seed) or seed.ndim != 2 or seed.shape[-1] != 3:
        raise ValueError("RDKit min-energy Static seed requires packed static_lig_atom_pos_seed [A,3].")
    if expected_atoms < 0 or int(seed.shape[0]) != expected_atoms:
        raise ValueError(
            "RDKit min-energy Static seed atom count mismatch: "
            f"packed={int(seed.shape[0])} expected={expected_atoms}. "
            "Missing/invalid canonical sidecars must not fall back to graph seed."
        )
    if not bool(torch.isfinite(seed).all()):
        raise ValueError("RDKit min-energy Static seed contains non-finite coordinates.")
    require_valid = bool(getattr(cfg, "static_require_min_energy_seed", True) if cfg is not None else True)
    if not require_valid:
        raise ValueError(
            "static_ligand_seed_source='rdkit_min_energy_sidecar' is always strict; "
            "static_require_min_energy_seed=0 would permit invalid canonical geometry."
        )
    if not torch.is_tensor(valid) or int(valid.numel()) != expected_batch:
        raise ValueError("RDKit min-energy Static seed requires static_lig_atom_seed_valid [B].")
    if not torch.is_tensor(energy) or int(energy.numel()) != expected_batch:
        raise ValueError("RDKit min-energy Static seed requires static_lig_atom_seed_energy [B].")
    invalid = torch.nonzero(
        (valid.to(torch.bool) == 0) | (~torch.isfinite(energy.to(torch.float32))),
        as_tuple=False,
    ).view(-1)
    if invalid.numel() > 0:
        ids = getattr(batch, "complex_id", None)
        bad = []
        for idx in invalid[:16].tolist():
            bad.append(str(ids[idx]) if isinstance(ids, list) and idx < len(ids) else str(idx))
        raise ValueError(
            "RDKit min-energy Static seed contract invalid for samples "
            f"{bad}; crystal/graph fallback is forbidden."
        )
    return seed, source


def build_static_trunk_forward_inputs(batch: Any, *, device: torch.device, cfg: Any = None) -> StaticTrunkForwardInputs:
    seed, seed_source = _resolve_static_seed(batch, cfg)

    def pick(name: str):
        value = getattr(batch, name, None)
        return value.to(device=device, non_blocking=True) if torch.is_tensor(value) else None

    return StaticTrunkForwardInputs(
        lig_atom_feat=pick("lig_atom_feat"),
        lig_atom_pos_seed=seed.to(device=device, dtype=torch.float32, non_blocking=True),
        lig_bond_edge_index=pick("lig_bond_edge_index"),
        atom_batch=pick("atom_batch"),
        n_atom=pick("n_atom"),
        prot_res_feat=pick("prot_res_feat"),
        prot_res_pos=pick("prot_res_pos"),
        res_batch=pick("res_batch"),
        prot_res_edge_index=pick("prot_res_edge_index"),
        edge_anchor_res_index=pick("edge_anchor_res_index"),
        edge_anchor_res_weight=pick("edge_anchor_res_weight"),
        anchor_batch=pick("anchor_batch"),
        sidecar_esm_res_emb=pick("sidecar_esm_res_emb"),
        rotatable_bonds=pick("rotatable_bonds"),
        seed_source=seed_source,
    )
