#!/usr/bin/env python3
from __future__ import annotations

"""Executable contract check for Static/Dynamic ligand-seed isolation.

The check intentionally gives the legacy graph seed and the Static canonical
seed different values, then proves the Static input resolver selects only the
configured source without mutating the legacy batch tensor.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.data.static_trunk_features import build_static_trunk_forward_inputs


def _batch():
    legacy = torch.ones((3, 3), dtype=torch.float32)
    canonical = torch.full((3, 3), 2.0, dtype=torch.float32)
    return SimpleNamespace(
        complex_id=["seed_isolation_smoke"],
        lig_atom_feat=torch.zeros((3, 4), dtype=torch.float32),
        lig_atom_pos_seed=legacy.clone(),
        static_lig_atom_pos_seed=canonical.clone(),
        static_lig_atom_seed_valid=torch.tensor([1], dtype=torch.uint8),
        static_lig_atom_seed_energy=torch.tensor([-1.25], dtype=torch.float32),
        n_atom=torch.tensor([3], dtype=torch.long),
        lig_bond_edge_index=torch.zeros((2, 0), dtype=torch.long),
        atom_batch=torch.zeros((3,), dtype=torch.long),
        prot_res_feat=torch.zeros((1, 4), dtype=torch.float32),
        prot_res_pos=torch.zeros((1, 3), dtype=torch.float32),
        res_batch=torch.zeros((1,), dtype=torch.long),
        prot_res_edge_index=torch.zeros((2, 0), dtype=torch.long),
        edge_anchor_res_index=None,
        edge_anchor_res_weight=None,
        anchor_batch=None,
        sidecar_esm_res_emb=None,
        rotatable_bonds=torch.zeros((0, 2), dtype=torch.long),
    )


def main() -> None:
    batch = _batch()
    legacy_before = batch.lig_atom_pos_seed.clone()

    graph_cfg = SimpleNamespace(static_ligand_seed_source="graph", static_require_min_energy_seed=True)
    graph_inputs = build_static_trunk_forward_inputs(batch, device=torch.device("cpu"), cfg=graph_cfg)
    assert torch.equal(graph_inputs.lig_atom_pos_seed, torch.ones_like(graph_inputs.lig_atom_pos_seed))

    canonical_cfg = SimpleNamespace(
        static_ligand_seed_source="rdkit_min_energy_sidecar",
        static_require_min_energy_seed=True,
    )
    canonical_inputs = build_static_trunk_forward_inputs(batch, device=torch.device("cpu"), cfg=canonical_cfg)
    assert torch.equal(canonical_inputs.lig_atom_pos_seed, torch.full_like(canonical_inputs.lig_atom_pos_seed, 2.0))

    # The legacy tensor remains untouched for Dynamic/Decoder/StateFlow/CoFlow.
    assert torch.equal(batch.lig_atom_pos_seed, legacy_before)

    batch.static_lig_atom_seed_valid.zero_()
    try:
        build_static_trunk_forward_inputs(batch, device=torch.device("cpu"), cfg=canonical_cfg)
    except ValueError as exc:
        assert "fallback is forbidden" in str(exc)
    else:
        raise AssertionError("invalid canonical seed did not fail fast")
    print("STATIC_DYNAMIC_SEED_ISOLATION=PASS")


if __name__ == "__main__":
    main()
