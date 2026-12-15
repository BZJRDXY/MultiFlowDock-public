from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import AllChem

import multiflowdock.chemistry.torsion_v2.conformer as conformer_module
from multiflowdock.chemistry.torsion_v2.conformer import (
    CanonicalConformerProtocol,
    build_canonical_conformer_candidate,
)
from multiflowdock.chemistry.torsion_v2.identity import canonical_heavy_identity
from multiflowdock.data_v2.pt_schema_v2 import build_ligand_static_chemistry


def test_stereo_diagnostic_cannot_mutate_returned_identity(monkeypatch) -> None:
    original = Chem.FindPotentialStereo

    def destructive_probe(mol, **kwargs):
        result = original(mol, **kwargs)
        mol.SetProp("diagnostic_mutation", "yes")
        return result

    monkeypatch.setattr(Chem, "FindPotentialStereo", destructive_probe)
    mol, identity = canonical_heavy_identity(Chem.MolFromSmiles("CC(O)C"))
    assert not mol.HasProp("diagnostic_mutation")
    assert canonical_heavy_identity(mol)[1].identity_uid == identity.identity_uid


@pytest.mark.parametrize("smiles", ["C[Se]C", "C[As](C)C"])
def test_optional_charge_failure_keeps_valid_chemistry(smiles) -> None:
    mol = Chem.MolFromSmiles(smiles)
    before = Chem.MolToSmiles(mol)
    with pytest.warns(RuntimeWarning, match="OPTIONAL_CHARGE_UNAVAILABLE"):
        payload = build_ligand_static_chemistry(
            mol, ligand_identity_uid="identity", ligand_atom_order_uid="order")
    assert np.isfinite(payload["lig_partial_charge"]).all()
    assert not payload["lig_partial_charge_valid"].any()
    assert not payload["lig_partial_charge"].any()
    assert Chem.MolToSmiles(mol) == before


def test_supported_charge_features_remain_unchanged() -> None:
    mol = Chem.MolFromSmiles("CCO")
    work = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(work)
    expected = np.asarray([float(a.GetProp("_GasteigerCharge"))
                           for a in work.GetAtoms()], dtype=np.float32)
    payload = build_ligand_static_chemistry(
        mol, ligand_identity_uid="identity", ligand_atom_order_uid="order")
    np.testing.assert_array_equal(payload["lig_partial_charge"], expected)
    assert "lig_partial_charge_valid" not in payload


def test_nonconverged_finite_refinement_is_accepted_and_recorded(monkeypatch) -> None:
    def finite_nonconverged(work, protocol):
        return "MMFF94s", [(1, 7.5) for _ in work.GetConformers()]

    monkeypatch.setattr(conformer_module, "_optimize_conformers", finite_nonconverged)
    mol = Chem.MolFromSmiles("CCCC")
    result = build_canonical_conformer_candidate(
        mol,
        protocol=CanonicalConformerProtocol(num_confs=2, random_seed=17),
    )
    assert result.success is True
    assert result.optimizer_converged is False
    assert result.selected_optimizer_status == 1
    assert result.energy == pytest.approx(7.5)
    assert np.isfinite(result.xyz).all()


def test_historical_embedding_runs_first_then_no_symmetry_fallback(monkeypatch) -> None:
    original = AllChem.EmbedMultipleConfs
    seen: list[tuple[bool, bool]] = []

    def first_path_fails(mol, numConfs, params):
        seen.append((bool(params.useSymmetryForPruning), bool(params.useRandomCoords)))
        if len(seen) == 1:
            raise RuntimeError("synthetic query-molecule symmetry failure")
        return original(mol, numConfs=numConfs, params=params)

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", first_path_fails)
    result = build_canonical_conformer_candidate(
        Chem.MolFromSmiles("CCCO"),
        protocol=CanonicalConformerProtocol(num_confs=2, random_seed=19),
    )
    assert result.success is True
    assert seen[:2] == [(True, False), (False, False)]
    assert result.embedding_strategy == "ETKDGv3_NO_SYMMETRY_PRUNING"


def test_strict_convergence_remains_available_as_explicit_policy(monkeypatch) -> None:
    def finite_nonconverged(work, protocol):
        return "MMFF94s", [(1, 4.0) for _ in work.GetConformers()]

    monkeypatch.setattr(conformer_module, "_optimize_conformers", finite_nonconverged)
    result = build_canonical_conformer_candidate(
        Chem.MolFromSmiles("CCCC"),
        protocol=CanonicalConformerProtocol(
            num_confs=2,
            random_seed=23,
            require_optimizer_convergence=True,
        ),
    )
    assert result.success is False
    assert result.failure_code == "NO_CONVERGED_FORCE_FIELD_CONFORMER"
