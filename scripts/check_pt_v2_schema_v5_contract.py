from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from multiflowdock.data_v2.pt_schema_v2 import (  # noqa: E402
    build_ligand_torsion_targets,
    build_protein_geometry_input,
    build_strict_protein_targets,
    validate_ligand_torsion_targets,
)
from multiflowdock.data_v2.loader import _merge_input_payload, _merge_target_payload  # noqa: E402
from multiflowdock.data_v2.pt_builder import _to_torch_safe  # noqa: E402
from multiflowdock.data_v2 import pt_builder  # noqa: E402
from multiflowdock.graphs.protein_graph import build_protein_residue_graph  # noqa: E402


def check_target_merge_contract(atom: dict, endpoint: dict, provenance: dict) -> None:
    # Exercise the exact loader merge with a real producer payload, without pytest.
    inputs = dict(atom)
    targets: dict = {}
    _merge_target_payload(inputs, targets, endpoint, owner="protein_endpoint_target")
    _merge_target_payload(inputs, targets, provenance, owner="alignment_target_provenance")
    assert set(inputs).isdisjoint(targets)
    assert "target_res_frame_delta_trans" in targets
    for key in ("protein_residue_order_uid", "protein_atom_order_uid"):
        assert inputs[key] == endpoint[key]
        for bad_value in ("wrong-index-space", "", None):
            try:
                _merge_target_payload(
                    inputs, {}, {key: bad_value}, owner="protein_endpoint_target",
                )
            except ValueError as exc:
                assert f"PT_V2_SHARED_INPUT_TARGET_CONTRACT_MISMATCH:{key}" in str(exc)
            else:
                raise AssertionError("ENDPOINT_ACCEPTED_WRONG_INDEX_SPACE")
    for owner, key in (
        ("protein_endpoint_target", "prot_atom_pos_apo"),
        ("target_graph", "protein_residue_order_uid"),
        ("alignment_target_provenance", "protein_atom_order_uid"),
    ):
        try:
            _merge_target_payload(inputs, {}, {key: inputs[key]}, owner=owner)
        except ValueError as exc:
            assert f"PT_V2_INPUT_TARGET_KEY_COLLISION:{key}" in str(exc)
        else:
            raise AssertionError("UNAUTHORIZED_INPUT_TARGET_COLLISION_ACCEPTED")
    for key in inputs:
        assert inputs[key] is atom[key]  # No replacement of input by target.
    print("[PASS] PT V2 loader shared-order UID equality and target isolation")


def _atom_payload() -> dict:
    positions = np.asarray(
        [
            [0, 1, 0],
            [0, 0, 0],
            [1, 0, 0],
            [0.7, -1, 0],
            [0.7, -1, 1],
            [2, 0, 0],
            [3, 0.5, 0],
            [4, 0.5, 0],
        ],
        dtype=np.float32,
    )
    undirected = [(0, 1), (1, 2), (1, 3), (3, 4), (2, 5), (5, 6), (6, 7)]
    bonds = [edge for a, b in undirected for edge in ((a, b), (b, a))]
    return {
        "prot_res_ids": ["A:1:_:SER", "A:2:_:ALA"],
        "prot_atom_pos": positions,
        "prot_atom_name": ["N", "CA", "C", "CB", "OG", "N", "CA", "C"],
        "prot_atom_chain": ["A"] * 8,
        "prot_atom_resseq": np.asarray([1] * 5 + [2] * 3),
        "prot_atom_icode": ["_"] * 8,
        "prot_atom_resname": ["SER"] * 5 + ["ALA"] * 3,
        "prot_atom_res_index": np.asarray([0] * 5 + [1] * 3),
        "prot_atom_bond_index": np.asarray(bonds, dtype=np.int64).T,
    }


def _alignment(target_atom: np.ndarray) -> dict:
    return {
        "graph_res_keys": ["A:1:_", "A:2:_"],
        "protein_atom_pos_holo_aligned": target_atom,
        "protein_atom_holo_valid": np.ones((8,), dtype=np.uint8),
        "stable_core_mask": np.ones((2,), dtype=np.uint8),
        "common_res_mask": np.ones((2,), dtype=np.uint8),
        "holo_to_apo_R": np.eye(3, dtype=np.float32),
        "holo_to_apo_t": np.zeros((3,), dtype=np.float32),
        "stable_core_valid": np.ones((1,), dtype=np.uint8),
        "mapped_holo_res_keys": ["A:1:_", "A:2:_"],
        "mapping_method": "schema_v5_contract_fixture",
    }


def check_modified_residue_input_contract() -> None:
    for raw_name, modified in (("SER", 0), ("SEP", 1)):
        fixture = PROJECT / "tests/data_v2/fixtures" / f"minimal_{raw_name.lower()}_ala.pdb"
        graph = build_protein_residue_graph(str(fixture), preserve_pdb_residue_order=True)
        atom, flex = build_protein_geometry_input(_atom_payload(), apo_pdb=fixture)
        assert atom["prot_res_resname_raw"] == [raw_name, "ALA"]
        assert atom["prot_res_resname"] == ["SER", "ALA"]
        assert atom["prot_res_is_modified"].tolist() == [modified, 0]
        assert flex["prot_chi_action_valid"].tolist() == [1 - modified]
        # Roundtrip representation and all shared INPUT keys, not a raw-name whitelist.
        merged = _to_torch_safe(graph)
        _merge_input_payload(merged, _to_torch_safe(atom), owner="protein_atom_input")
        _merge_input_payload(merged, _to_torch_safe(flex), owner="protein_flex_topology_input")
        endpoint, _ = build_strict_protein_targets(
            atom_input=atom, flex_input=flex,
            alignment=_alignment(np.asarray(atom["prot_atom_pos_apo"])),
        )
        assert endpoint["target_chi_valid"].tolist() == [1]
        assert endpoint["target_chi_loss_weight"].tolist() == [float(1 - modified)]
        if modified:
            try:
                _merge_input_payload(
                    merged, {"prot_res_resname_raw": ["SER", "ALA"]},
                    owner="protein_atom_input",
                )
            except ValueError as exc:
                assert "INPUT_SIDECAR_KEY_COLLISION_NONIDENTICAL:prot_res_resname_raw" in str(exc)
            else:
                raise AssertionError("RAW_CANONICAL_NAME_COLLISION_ACCEPTED")
    print("[PASS] PT V2 apo raw/canonical residue identity and modified-chi safety")


def check_early_mapping_contract() -> None:
    qc = {"n_common_res": 20, "mapping_common_res_ratio": 0.80,
          "mapping_duplicate_target_res": 0}
    pt_builder._require_protein_mapping_contract(qc)
    for key, value, reason in (
        ("mapping_common_res_ratio", 0.799, "APO_HOLO_MAPPING_RATIO_BELOW_0P80"),
        ("n_common_res", 19, "TOO_FEW_COMMON_APO_HOLO_RESIDUES"),
        ("mapping_duplicate_target_res", 1, "APO_HOLO_MAPPING_NOT_PROVEN_INJECTIVE"),
    ):
        try:
            pt_builder._require_protein_mapping_contract({**qc, key: value})
        except ValueError as exc:
            assert reason in str(exc)
        else:
            raise AssertionError(f"MAPPING_GATE_ACCEPTED:{reason}")
    # No temporary data or pytest dependency: real two-residue PDB must reach
    # the common-residue gate before the ligand seed/ESM path is even called.
    fixture = PROJECT / "tests/data_v2/fixtures/minimal_ser_ala.pdb"
    source = fixture.parent
    manifest = {"docking_capability": "FLEXIBLE_APO_TO_HOLO",
                "protein_target_relative_path": fixture.name}
    real_check = pt_builder._check_protein_mapping_before_seed
    with patch.object(pt_builder, "_verify_aidocking_sample", return_value=manifest), \
         patch.object(pt_builder, "_check_protein_mapping_before_seed",
                      side_effect=lambda *_: real_check(fixture, fixture)), \
         patch.object(pt_builder, "_input_graph", side_effect=AssertionError("SEED_REACHED")) as seed:
        try:
            pt_builder.build_pt_v2_sample(
                aidocking_sample_dir=source, output_root=source / "must_not_create",
                esm_embedder=None, esm_model_sha256="unused", esm_protocol={},
            )
        except ValueError as exc:
            assert "TOO_FEW_COMMON_APO_HOLO_RESIDUES" in str(exc)
        else:
            raise AssertionError("EARLY_MAPPING_GATE_NOT_REACHED")
        seed.assert_not_called()
    print("[PASS] PT V2 unchanged protein mapping gate precedes seed/ESM")


def check_protein_coordinate_replay_contract() -> None:
    import torch
    from multiflowdock.data_v2.scientific_audit import (
        chi_coordinate_replay_error, protein_mapping_frame_checks,
        replay_protein_frame_and_chi,
    )
    from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta
    atom, flex = build_protein_geometry_input(
        _atom_payload(), apo_pdb=PROJECT / "tests/data_v2/fixtures/minimal_ser_ala.pdb",
    )
    xyz = torch.tensor(atom["prot_atom_pos_apo"], dtype=torch.float64)
    axis = torch.tensor(flex["prot_chi_axis"])
    group = torch.tensor(flex["prot_chi_group_index"])
    ptr = torch.tensor(flex["prot_chi_group_ptr"])
    for angle in (0.7, -1.2):
        target = apply_protein_chi_delta(xyz, torch.tensor([angle]), axis, group, ptr)
        target = target + torch.tensor([0.25, -0.5, 1.])
        endpoint, _ = build_strict_protein_targets(
            atom_input=atom, flex_input=flex, alignment=_alignment(target.numpy()),
        )
        _, replay = replay_protein_frame_and_chi(
            atom_pos_apo=xyz, atom_res_index=torch.tensor(atom["prot_atom_res_index"]),
            apo_res_pos=torch.tensor(flex["prot_res_frame_apo_t"]),
            target_res_translation=torch.tensor(endpoint["target_res_frame_delta_trans"]),
            target_res_rotation=torch.tensor(endpoint["target_res_frame_delta_rotvec"]),
            frame_valid_mask=torch.tensor(endpoint["target_res_frame_valid"]),
            chi_delta=torch.tensor(endpoint["target_chi_delta_rad"]),
            chi_axis_bonds=axis, chi_group_index=group,
            chi_group_cid=torch.zeros(len(group), dtype=torch.long),
            chi_valid_mask=torch.tensor(endpoint["target_chi_valid"]),
        )
        assert torch.allclose(replay, target, atol=1e-6, rtol=0)
        error = chi_coordinate_replay_error(
            replay, torch.tensor(flex["prot_chi_quad"]),
            torch.tensor(endpoint["target_chi_rad"], dtype=torch.float64),
            torch.tensor(flex["prot_chi_period_rad"], dtype=torch.float64),
            torch.tensor(endpoint["target_chi_valid"]).bool(),
        )
        assert float(error.max()) < 1e-6
    checks = protein_mapping_frame_checks(
        residue_pos=torch.ones(2, 3), frame_origin=torch.tensor([[1., 1., 1.], [0., 0., 0.]]),
        input_frame_valid=torch.tensor([True, False]), common_res=torch.tensor([True, True]),
        atom_res_index=torch.tensor([0, 1]), atom_target_valid=torch.tensor([True, True]),
    )
    assert all(checks.values())
    print("[PASS] PT V2 mapping/frame distinction and measured chi coordinate closure")


def check_native_static_endpoint_and_backward() -> None:
    """Real producer -> adapter -> packed collator -> Trunk -> loss/backward.

    No endpoint/label mocking: that would hide the V1-only provenance bug.
    This is an execution regression, not evidence about trained model quality.
    """
    from types import SimpleNamespace
    import torch
    from multiflowdock.data.cache_dataset import CacheGraph
    from multiflowdock.data.collate import collate_packed
    from multiflowdock.data.static_trunk_labels import build_static_endpoint_labels
    from multiflowdock.data_v2.loader import adapt_strict_pt_v2_for_frozen_trunk
    from multiflowdock.train.static_trunk_losses import compute_static_trunk_losses
    from scripts.check_static_v6c_workspace8_contract import _small_trunk
    from scripts.evaluate_static_gate12_u8_decision import static_kwargs
    from tools.audit_pt_v2_frozen_trunk_compatibility import _weighted_total, _ddp_static_loss_terms

    torch.manual_seed(17)
    fixture = PROJECT / "tests/data_v2/fixtures/minimal_ser_ala.pdb"
    payload = _atom_payload()
    payload["prot_atom_is_sidechain"] = np.array([0, 0, 0, 1, 1, 0, 0, 0])
    payload["prot_atom_feat"] = np.zeros((8, 12), dtype=np.float32)
    payload["prot_atom_feat"][:, 11] = 1
    atom, flex = build_protein_geometry_input(payload, apo_pdb=fixture)
    endpoint, provenance = build_strict_protein_targets(
        atom_input=atom, flex_input=flex, alignment=_alignment(atom["prot_atom_pos_apo"]),
    )
    graph = build_protein_residue_graph(str(fixture), preserve_pdb_residue_order=True)
    graph.update(
        lig_atom_feat=torch.zeros(3, 24),
        lig_atom_pos_seed=torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]),
        lig_bond_edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        lig_bond_edge_attr=torch.zeros(4, 4),
        rotatable_bonds=torch.empty(0, 2, dtype=torch.long),
        anchor_feat=torch.empty(0, 4), anchor_pos=torch.empty(0, 3),
        edge_anchor_res_index=torch.empty(2, 0, dtype=torch.long),
        edge_anchor_res_weight=torch.empty(0),
        ligand_identity_uid="fixture-lig", ligand_atom_order_uid="fixture-order",
        canonical_seed_energy=0., canonical_seed_optimizer_status=0,
        canonical_seed_optimizer_converged=True, canonical_seed_uid="fixture-seed",
        canonical_seed_protocol_signature="fixture-protocol", canonical_seed_force_field="MMFF94s",
        canonical_seed_embedding_strategy="ETKDGv3",
        canonical_seed_semantics="LOWEST_FINITE_ENERGY_PREFER_CONVERGED_AFTER_BOUNDED_REFINEMENT_UNDER_PINNED_PROTOCOL",
    )
    graph["lig_atom_feat"][:, 20] = 1.
    target_graph = dict(
        target_ligand_identity_uid="fixture-lig", target_ligand_atom_order_uid="fixture-order",
        target_lig_atom_pos_holo_apo=graph["lig_atom_pos_seed"] + torch.tensor([0., 2., 0.]),
        target_lig_atom_valid=torch.ones(3, dtype=torch.uint8),
        target_lig_atom_pos_reachable_projection=graph["lig_atom_pos_seed"],
    )
    targets = {**target_graph, **endpoint, **provenance}
    for key in ("protein_residue_order_uid", "protein_atom_order_uid"):
        targets.pop(key)
    artifacts = _to_torch_safe(dict(
        input_graph=graph, target_graph=target_graph, protein_atom_input=atom,
        protein_flex_topology_input=flex, protein_endpoint_target=endpoint,
        alignment_target_provenance=provenance, ligand_static_chemistry_input={},
        protein_esm_input={"esm_res_emb": torch.zeros(2, 32)},
    ))
    sample = SimpleNamespace(artifacts=artifacts, targets=_to_torch_safe(targets))
    view = adapt_strict_pt_v2_for_frozen_trunk(sample)
    assert "sidecar_v05_schema_version" not in view
    batch = collate_packed([CacheGraph("fixture", view, {}, {})])
    labels = build_static_endpoint_labels(batch, device=torch.device("cpu"))
    assert labels is not None and labels.valid
    assert labels.ligand_source == ["pt_v2_apo_aligned_holo"]
    assert labels.residue_source == ["pt_v2_apo_alignment"]
    assert labels.ligand_valid.all() and labels.residue_valid.all()
    cfg = SimpleNamespace(
        static_ligand_seed_source="rdkit_min_energy_sidecar", static_workspace8_stage="B",
        static_min_holo_res_valid_frac=0., static_min_holo_res_valid_n=1,
        static_min_valid_pair_n=1, static_distance_pairformer_refine_weight=0.25,
        static_distance_sparse_refine_weight=0.05,
        static_distance_sparse_refine_warmup_updates=0, static_distance_sparse_refine_ramp_updates=0,
        w_static_distance=0.5, w_static_workspace8=0.01,
    )
    trunk = _small_trunk().eval()
    kwargs = static_kwargs(batch, torch.device("cpu"), cfg)
    assert not any("holo" in key or "target" in key for key in kwargs)
    static = trunk(**kwargs)
    result = compute_static_trunk_losses(
        static=static, batch=batch, cfg=cfg, optimizer_step=2000, static_arch_update_step=2000,
    )
    assert result["stats"]["static_labels_available"] == 1
    total = _weighted_total(_ddp_static_loss_terms(result, cfg=cfg), cfg)
    assert torch.isfinite(total) and total.item() > 0
    total.backward()
    grads = [p.grad for p in trunk.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.square().sum()) for g in grads) > 0
    assert static.z_lr.numel() > 0 and torch.isfinite(static.z_lr).all()
    sample.targets = None
    input_view = adapt_strict_pt_v2_for_frozen_trunk(sample)
    assert "sidecar_pt_v2_endpoint_contract" not in input_view
    assert not any(key.startswith("target_") for key in input_view)
    print("[PASS] PT V2 native endpoint -> packed collate -> Trunk loss/backward (no update)")


def check_covalent_authority_contract() -> None:
    fixture = PROJECT / "tests/data_v2/fixtures/minimal_ser_ala.pdb"
    payload = _atom_payload()
    # Inject the specific false CB--next-N proximity edge from the legacy path.
    payload["prot_atom_bond_index"] = np.column_stack(
        [payload["prot_atom_bond_index"], np.asarray([[3, 5], [5, 3]])]
    )
    atom, flex = build_protein_geometry_input(payload, apo_pdb=fixture)
    bonds = {tuple(edge) for edge in atom["prot_atom_bond_index"].T.tolist()}
    assert (3, 5) not in bonds and (2, 5) in bonds and len(bonds) == 7
    assert flex["prot_res_frame_action_valid"].tolist() == [1, 1]
    assert flex["prot_chi_action_valid"].tolist() == [1]
    assert np.array_equal(atom["prot_atom_pos_apo"], payload["prot_atom_pos"])
    print("[PASS] PT V2 covalent authority excludes generic proximity without changing atom order")


def check_arg_chi4_period_contract() -> None:
    import torch
    from multiflowdock.geometry.protein_chi_torch import apply_protein_chi_delta

    fixture = PROJECT / "tests/data_v2/fixtures/minimal_arg.pdb"
    lines = [line for line in fixture.read_text(encoding="utf-8").splitlines() if line.startswith("ATOM")]
    xyz = np.asarray([[float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54))] for line in lines], dtype=np.float32)
    atom, flex = build_protein_geometry_input({
        "prot_res_ids": ["A:1:_:ARG"], "prot_atom_pos": xyz,
        "prot_atom_name": [line[12:16].strip() for line in lines],
        "prot_atom_chain": ["A"] * 10, "prot_atom_resseq": np.ones(10, dtype=np.int64),
        "prot_atom_icode": ["_"] * 10, "prot_atom_resname": ["ARG"] * 10,
        "prot_atom_res_index": np.zeros(10, dtype=np.int64),
        "prot_atom_bond_index": np.zeros((2, 0), dtype=np.int64),
    }, apo_pdb=fixture)
    assert flex["prot_chi_order"].tolist() == [1, 2, 3, 4]
    assert flex["prot_chi_action_valid"].tolist() == [1, 1, 1, 1]
    assert np.allclose(flex["prot_chi_period_rad"], 2 * np.pi)

    def apply(delta):
        return apply_protein_chi_delta(
            torch.tensor(xyz), torch.tensor(delta, dtype=torch.float32),
            torch.tensor(flex["prot_chi_axis"]), torch.tensor(flex["prot_chi_group_index"]),
            torch.tensor(flex["prot_chi_group_ptr"]),
            chi_mask=torch.tensor(flex["prot_chi_action_valid"], dtype=torch.bool),
        ).numpy()

    target_xyz = apply([0., 0., 0., np.pi])
    alignment = _alignment(target_xyz)
    alignment.update({
        "graph_res_keys": ["A:1:_"], "mapped_holo_res_keys": ["A:1:_"],
        "protein_atom_holo_valid": np.ones(10, dtype=np.uint8),
        "stable_core_mask": np.ones(1, dtype=np.uint8), "common_res_mask": np.ones(1, dtype=np.uint8),
    })
    endpoint, _ = build_strict_protein_targets(atom_input=atom, flex_input=flex, alignment=alignment)
    assert np.isclose(abs(endpoint["target_chi_delta_rad"][3]), np.pi, atol=1e-5)
    assert np.allclose(apply(endpoint["target_chi_delta_rad"]), target_xyz, atol=1e-5)
    print("[PASS] ARG chi4 2pi period preserves a pi endpoint motion and coordinate replay")


def check_ligand_torsion_validity_contract() -> None:
    from multiflowdock.geometry.torsion_geometry import signed_dihedral_from_coords_numpy, wrap_to_pi

    # Four independent quads: valid; seed-degenerate; target-degenerate; action-disabled.
    seed = np.tile(np.asarray([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]), (4, 1))
    target = seed.copy()
    seed[4] = [-1., 0., 0.]
    target[8] = [-1., 0., 0.]
    target[3] = [1., 0., 1.]
    quads = np.arange(16).reshape(4, 4)
    inputs = {"torsion_v2_dihedral_quads": quads,
              "torsion_v2_action_valid_mask": np.asarray([1, 1, 1, 0]), "lig_atom_pos_seed": seed}
    theta0, valid0 = signed_dihedral_from_coords_numpy(seed, quads)
    theta1, valid1 = signed_dihedral_from_coords_numpy(target, quads)
    reachability = {"seed_geometry_valid_mask": valid0, "target_geometry_valid_mask": valid1,
                    "target_delta_rad": wrap_to_pi(theta1 - theta0),
                    "optimized_delta_rad": np.full(4, .37)}
    targets = {"target_lig_atom_pos_holo_apo": target, "torsion_v2_reachability": reachability,
               **build_ligand_torsion_targets(inputs, seed, target, reachability)}
    assert targets["target_lig_torsion_valid"].tolist() == [1, 0, 0, 0]
    assert np.allclose(targets["target_lig_torsion_delta_rad"][1:], 0.)
    assert not np.isclose(targets["target_lig_torsion_delta_rad"][0], .37)
    validate_ligand_torsion_targets(inputs, targets)
    invalid = {**targets, "target_lig_torsion_valid": np.ones(4, dtype=np.uint8)}
    try:
        validate_ligand_torsion_targets(inputs, invalid)
    except ValueError as exc:
        assert "TORSION_TARGET_MISMATCH" in str(exc)
    else:
        raise AssertionError("ALL_ONES_INVALID_LIGAND_TARGET_MASK_ACCEPTED")
    print("[PASS] Ligand torsion target validity intersects action/seed/target; measured != optimized projection")


def main() -> int:
    check_covalent_authority_contract()
    check_arg_chi4_period_contract()
    check_ligand_torsion_validity_contract()
    check_early_mapping_contract()
    check_modified_residue_input_contract()
    check_protein_coordinate_replay_contract()
    check_native_static_endpoint_and_backward()
    fixture = PROJECT / "tests" / "data_v2" / "fixtures" / "minimal_ser_ala.pdb"
    if not fixture.is_file():
        raise FileNotFoundError(fixture)
    atom, flex = build_protein_geometry_input(_atom_payload(), apo_pdb=fixture)
    assert atom["prot_peptide_res_pair_index"].tolist() == [[0], [1]]
    assert atom["prot_peptide_atom_pair_index"].tolist() == [[2], [5]]
    assert atom["prot_chain_break_after"].tolist() == [0, 1]
    assert flex["prot_res_frame_input_valid"].tolist() == [1, 1]
    assert flex["prot_res_frame_action_valid"].tolist() == [1, 1]
    assert flex["prot_chi_res_index"].tolist() == [0]
    assert flex["prot_chi_action_valid"].tolist() == [1]

    shift = np.asarray([0.25, -0.5, 1.0], dtype=np.float32)
    target_atom = np.asarray(atom["prot_atom_pos_apo"], dtype=np.float32) + shift
    endpoint, provenance = build_strict_protein_targets(
        atom_input=atom,
        flex_input=flex,
        alignment=_alignment(target_atom),
    )
    assert np.allclose(endpoint["target_res_frame_delta_trans"], shift)
    assert np.allclose(endpoint["target_res_frame_delta_rotvec"], 0.0)
    assert endpoint["target_res_frame_valid"].tolist() == [1, 1]
    assert endpoint["target_res_frame_loss_weight"].tolist() == [1.0, 1.0]
    assert endpoint["target_chi_valid"].tolist() == [1]
    assert endpoint["target_chi_loss_weight"].tolist() == [1.0]
    assert float(np.max(np.abs(endpoint["target_chi_delta_rad"]))) < 1e-6
    assert provenance["alignment_visibility"] == "TARGET_ONLY_ALIGNMENT_GAUGE"
    check_target_merge_contract(atom, endpoint, provenance)

    malformed = _alignment(np.zeros((7, 3), dtype=np.float32))
    malformed["protein_atom_holo_valid"] = np.ones((7,), dtype=np.uint8)
    try:
        build_strict_protein_targets(
            atom_input=atom,
            flex_input=flex,
            alignment=malformed,
        )
    except ValueError as exc:
        if "SHAPE_MISMATCH" not in str(exc):
            raise
    else:
        raise AssertionError("STRICT_ENDPOINT_ACCEPTED_MALFORMED_TARGET_SHAPE")

    print("[PASS] PT V2 manifest-5 strict frame/chi/peptide endpoint contracts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
