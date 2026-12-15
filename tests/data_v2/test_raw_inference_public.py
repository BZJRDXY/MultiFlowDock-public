from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import gemmi
import numpy as np
import pytest
import torch
from rdkit import Chem

from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.dynamic_v2.contracts import DynamicV2Output
from multiflowdock.dynamic_v2.rollout import rollout_dynamic_v2, rollout_dynamic_v2_from_state
from multiflowdock.dynamic_v2.state import build_inference_state
from multiflowdock.raw_inference import prepare_raw_input, supplied_pocket, write_prediction

FIXTURE = Path(__file__).parent / "fixtures/minimal_ser_ala.pdb"


class FakeESM:
    dim = 1280
    device = "cpu"

    def embed(self, seq):
        return SimpleNamespace(emb=torch.arange(len(seq) * self.dim, dtype=torch.float32).reshape(len(seq), self.dim) * 0.0,
                               dim=self.dim)


def prep(protein: Path, work: Path, **kwargs):
    return prepare_raw_input(protein, work, esm_embedder=FakeESM(), esm_model_sha256="fixture-esm", **kwargs)


def _write_sdf(path: Path, mol: Chem.Mol) -> None:
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)


def _ligand_signature(raw):
    x = raw.sample.inputs
    keys = [
        "ligand_identity_uid", "ligand_atom_order_uid", "lig_atom_z", "lig_atom_pos_seed",
        "lig_bond_index", "lig_bond_type", "lig_torsion_axis", "lig_torsion_rotating_mask",
        "lig_torsion_action_valid",
    ]
    return {k: x[k] for k in keys if k in x}


def _assert_signature_equal(a, b):
    sa, sb = _ligand_signature(a), _ligand_signature(b)
    assert sa.keys() == sb.keys()
    for key in sa:
        if torch.is_tensor(sa[key]):
            torch.testing.assert_close(sa[key], sb[key], rtol=0, atol=0)
        else:
            assert sa[key] == sb[key]


def test_smiles_sdf_reorder_and_sdf_coordinates_have_same_canonical_input(tmp_path):
    source = Chem.MolFromSmiles("CCCOC")
    assert source is not None
    sdf_a = tmp_path / "a.sdf"
    _write_sdf(sdf_a, source)
    order = list(reversed(range(source.GetNumAtoms())))
    shuffled = Chem.RenumberAtoms(source, order)
    conf = Chem.Conformer(shuffled.GetNumAtoms())
    for i in range(shuffled.GetNumAtoms()):
        conf.SetAtomPosition(i, (100.0 + i, -50.0, 3.0))
    shuffled.AddConformer(conf)
    sdf_b = tmp_path / "b.sdf"
    _write_sdf(sdf_b, shuffled)

    a = prep(FIXTURE, tmp_path / "wa", ligand_sdf=sdf_a)
    b = prep(FIXTURE, tmp_path / "wb", ligand_sdf=sdf_b)
    c = prep(FIXTURE, tmp_path / "wc", smiles="CCCOC")
    _assert_signature_equal(a, b)
    _assert_signature_equal(a, c)
    assert a.ligand_canonical_to_supplied_atom != b.ligand_canonical_to_supplied_atom


def test_multirecord_and_multifragment_ligands_are_rejected(tmp_path):
    multi = tmp_path / "multi.sdf"
    with Chem.SDWriter(str(multi)) as writer:
        writer.write(Chem.MolFromSmiles("CCO"))
        writer.write(Chem.MolFromSmiles("CCN"))
    with pytest.raises(ValueError, match="AMBIGUOUS_MULTIRECORD_LIGAND"):
        prep(FIXTURE, tmp_path / "wm", ligand_sdf=multi)
    with pytest.raises(ValueError, match="MULTI_FRAGMENT"):
        prep(FIXTURE, tmp_path / "wf", smiles="CCO.[Na+]")


def test_explicit_hydrogen_mapping_keeps_original_source_indices(tmp_path):
    mol = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)F"))
    sdf = tmp_path / "with_h.sdf"
    _write_sdf(sdf, mol)
    raw = prep(FIXTURE, tmp_path / "w", ligand_sdf=sdf)
    assert len(raw.ligand_supplied_to_canonical_atom) == mol.GetNumAtoms()
    hydrogen_indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    assert hydrogen_indices
    assert all(raw.ligand_supplied_to_canonical_atom[i] == -1 for i in hydrogen_indices)
    assert sorted(raw.ligand_canonical_to_supplied_atom) == sorted(
        a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1
    )


def test_pdb_cif_and_gzip_are_supported_without_coordinate_reframing(tmp_path):
    st = gemmi.read_structure(str(FIXTURE))
    cif = tmp_path / "protein.cif"
    st.make_mmcif_document().write_file(str(cif))
    gz = tmp_path / "protein.pdb.gz"
    with gzip.open(gz, "wb") as out:
        out.write(FIXTURE.read_bytes())
    raws = [prep(p, tmp_path / f"w{i}", smiles="CCO") for i, p in enumerate((FIXTURE, cif, gz))]
    for raw in raws[1:]:
        torch.testing.assert_close(raw.sample.inputs["prot_atom_pos_apo"], raws[0].sample.inputs["prot_atom_pos_apo"], rtol=0, atol=0)
        assert raw.sample.inputs["prot_res_ids"] == raws[0].sample.inputs["prot_res_ids"]


def test_model_index_is_zero_based_and_explicit(tmp_path):
    base = FIXTURE.read_text().replace("END\n", "")
    moved = []
    for line in base.splitlines():
        if line.startswith("ATOM"):
            x = float(line[30:38]) + 20.0
            line = line[:30] + f"{x:8.3f}" + line[38:]
        moved.append(line)
    path = tmp_path / "models.pdb"
    path.write_text("MODEL        5\n" + base + "ENDMDL\nMODEL        9\n" + "\n".join(moved) + "\nENDMDL\nEND\n")
    a = prep(path, tmp_path / "wa", smiles="CCO", model_index=0)
    b = prep(path, tmp_path / "wb", smiles="CCO", model_index=1)
    delta = b.sample.inputs["prot_atom_pos_apo"] - a.sample.inputs["prot_atom_pos_apo"]
    torch.testing.assert_close(delta[:, 0], torch.full_like(delta[:, 0], 20.0), rtol=0, atol=1e-5)
    assert a.report["protein_selection"]["model_number"] == 5
    assert b.report["protein_selection"]["model_number"] == 9


def test_auth_and_label_chain_selection_are_explicit(tmp_path):
    st = gemmi.read_structure(str(FIXTURE))
    st[0][0].name = "AUTH_LONG"
    for residue in st[0][0]:
        residue.subchain = "LABEL_A"
    cif = tmp_path / "labels.cif"
    st.make_mmcif_document().write_file(str(cif))
    by_auth = prep(cif, tmp_path / "wa", smiles="CCO", chains=["AUTH_LONG"], chain_namespace="auth")
    by_label = prep(cif, tmp_path / "wl", smiles="CCO", chains=["LABEL_A"], chain_namespace="label")
    torch.testing.assert_close(by_auth.sample.inputs["prot_atom_pos_apo"], by_label.sample.inputs["prot_atom_pos_apo"], rtol=0, atol=0)
    assert by_auth.report["protein_selection"]["chain_namespace"] == "auth"
    assert by_label.report["protein_selection"]["chain_namespace"] == "label"


def test_altloc_selection_and_insertion_code_follow_production_normalizer(tmp_path):
    lines = FIXTURE.read_text().splitlines()
    ca = lines[1]
    a = ca[:16] + "A" + ca[17:54] + "  0.40" + ca[60:]
    b = ca[:16] + "B" + ca[17:30] + f"{9.0:8.3f}" + ca[38:54] + "  0.60" + ca[60:]
    # Keep the residue identity otherwise unchanged; production selects B for this residue.
    lines[1:2] = [a, b]
    lines = [line[:26] + "C" + line[27:] if line.startswith("ATOM") and line[22:26].strip() == "1" else line for line in lines]
    path = tmp_path / "altloc.pdb"
    path.write_text("\n".join(lines) + "\n")
    raw = prep(path, tmp_path / "w", smiles="CCO")
    assert any(":1:C:" in rid for rid in raw.sample.inputs["prot_res_ids"])
    ca_idx = list(raw.sample.artifacts["protein_atom_input"]["prot_atom_name"]).index("CA")
    assert float(raw.sample.inputs["prot_atom_pos_apo"][ca_idx, 0]) == pytest.approx(9.0, abs=1e-5)


def test_removed_nonprotein_coordinates_do_not_change_input_and_are_reported(tmp_path):
    base = FIXTURE.read_text().replace("END\n", "")
    def make(x):
        return base + f"HETATM  900  O   HOH Z  99      {x:8.3f}   4.000   5.000  1.00 20.00           O\nEND\n"
    p1, p2 = tmp_path / "a.pdb", tmp_path / "b.pdb"
    p1.write_text(make(10.0)); p2.write_text(make(900.0))
    a = prep(p1, tmp_path / "wa", smiles="CCO")
    b = prep(p2, tmp_path / "wb", smiles="CCO")
    torch.testing.assert_close(a.sample.inputs["prot_atom_pos_apo"], b.sample.inputs["prot_atom_pos_apo"], rtol=0, atol=0)
    assert a.report["removed_components"]["removed_nonprotein_residue_resname_counts"]["HOH"] == 1


def test_modified_residue_name_is_restored_in_output_and_complex_contains_only_modeled_scope(tmp_path):
    text = FIXTURE.read_text().replace(" SER ", " SEP ")
    path = tmp_path / "sep.pdb"
    path.write_text(text)
    raw = prep(path, tmp_path / "w", smiles="CCO")
    out = tmp_path / "out"
    write_prediction(raw, raw.sample.inputs["prot_atom_pos_apo"], raw.sample.inputs["lig_atom_pos_seed"], out)
    protein = gemmi.read_structure(str(out / "protein.cif"))
    assert protein[0][0][0].name == "SEP"
    complex_st = gemmi.read_structure(str(out / "complex.cif"))
    assert any(r.name == "LIG" for c in complex_st[0] for r in c)
    manifest = json.loads((out / "output_manifest.json").read_text())
    assert manifest["ligand_chemistry_authority"] == "ligand.sdf"
    assert "not reinserted" in manifest["omitted_components"]


def test_missing_sidechain_atom_is_not_silently_completed(tmp_path):
    lines = [line for line in FIXTURE.read_text().splitlines() if not (line.startswith("ATOM") and line[12:16].strip() == "OG")]
    path = tmp_path / "missing.pdb"
    path.write_text("\n".join(lines) + "\n")
    raw = prep(path, tmp_path / "w", smiles="CCO")
    assert "OG" not in list(raw.sample.artifacts["protein_atom_input"]["prot_atom_name"])
    assert raw.sample.inputs["prot_chi_action_valid"].numel() == 0


def test_ambiguous_conect_to_removed_nonprotein_is_not_promoted_to_covalent_edge(tmp_path):
    text = FIXTURE.read_text().replace("END\n", "")
    text += "HETATM  900 ZN   ZN  A  99       0.700  -1.000   2.000  1.00 20.00          ZN\n"
    text += "CONECT    5  900\nEND\n"
    path = tmp_path / "metal.pdb"
    path.write_text(text)
    raw = prep(path, tmp_path / "w", smiles="CCO")
    assert any("AMBIGUOUS_CONECT" in x for x in raw.report["warnings"])
    assert "pdb_conect" not in set(raw.sample.inputs["prot_atom_bond_source"])


def test_typed_covalent_link_to_removed_ligand_is_rejected(tmp_path):
    base = FIXTURE.read_text().replace("END\n", "")
    link = "LINK         OG  SER A   1                 C1  LIG A  10     1555   1555  1.50\n"
    ligand = "HETATM  900  C1  LIG A  10       0.700  -1.000   2.000  1.00 20.00           C\n"
    path = tmp_path / "covalent_ligand.pdb"
    path.write_text(link + base + ligand + "END\n")
    with pytest.raises(ValueError, match="COVALENT_CONNECTION_TO_REMOVED_NONPROTEIN_COMPONENT_UNSUPPORTED"):
        prep(path, tmp_path / "w", smiles="CCO")


def test_production_disulfide_detection_remains_available_without_raw_edge_injection(tmp_path):
    # Two isolated CYS residues with SG atoms close enough for the production CYS-specific rule.
    pdb = """ATOM      1  N   CYS A   1       0.000   1.000   0.000  1.00 20.00           N\nATOM      2  CA  CYS A   1       0.000   0.000   0.000  1.00 20.00           C\nATOM      3  C   CYS A   1       1.000   0.000   0.000  1.00 20.00           C\nATOM      4  CB  CYS A   1       0.700  -1.000   0.000  1.00 20.00           C\nATOM      5  SG  CYS A   1       0.700  -1.800   1.000  1.00 20.00           S\nTER\nATOM      6  N   CYS B   1       3.000   1.000   0.000  1.00 20.00           N\nATOM      7  CA  CYS B   1       3.000   0.000   0.000  1.00 20.00           C\nATOM      8  C   CYS B   1       4.000   0.000   0.000  1.00 20.00           C\nATOM      9  CB  CYS B   1       2.300  -1.000   0.000  1.00 20.00           C\nATOM     10  SG  CYS B   1       2.500  -1.800   1.000  1.00 20.00           S\nTER\nEND\n"""
    path = tmp_path / "ss.pdb"; path.write_text(pdb)
    raw = prep(path, tmp_path / "w", smiles="CCO")
    assert "disulfide_geometry" in set(raw.sample.inputs["prot_atom_bond_source"])


def test_rollout_from_state_reuses_exact_integrator_and_preserves_old_entry(tmp_path):
    raw = prep(FIXTURE, tmp_path / "w", smiles="CCCO")
    batch = collate_strict_pt_v2([raw.sample]).inputs
    mask, center = supplied_pocket(batch, [1.0, 2.0, 3.0], 20.0)

    class FixedModel(torch.nn.Module):
        def forward(self, batch, state, pocket, *, static_context=None):
            return DynamicV2Output(
                torch.full_like(state.lig_translation, 0.1),
                torch.full_like(state.lig_translation, 0.02),
                torch.full_like(state.lig_torsion, 0.03),
                torch.full_like(state.prot_frame_translation, 0.01),
                torch.full_like(state.prot_frame_translation, 0.005),
                torch.full_like(state.prot_chi, 0.004),
            )

    seed = 77
    q0 = build_inference_state(batch, mask, initial_center=center, generator=torch.Generator().manual_seed(seed))
    a = rollout_dynamic_v2_from_state(FixedModel(), batch, mask, q0, steps=3)
    b = rollout_dynamic_v2(FixedModel(), batch, mask, initial_center=center,
                           generator=torch.Generator().manual_seed(seed), steps=3)
    for field in ("lig_atom_pos", "prot_atom_pos", "lig_translation", "lig_rotation", "lig_torsion",
                  "prot_frame_translation", "prot_frame_rotation", "prot_chi"):
        torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)


def test_geometric_chain_gap_is_preserved_as_dynamic_break(tmp_path):
    lines = []
    for line in FIXTURE.read_text().splitlines():
        if line.startswith("ATOM") and line[22:26].strip() == "2":
            x = float(line[30:38]) + 30.0
            line = line[:30] + f"{x:8.3f}" + line[38:]
        lines.append(line)
    path = tmp_path / "gap.pdb"
    path.write_text("\n".join(lines) + "\n")
    raw = prep(path, tmp_path / "w", smiles="CCO")
    assert int(raw.sample.inputs["prot_chain_break_after"][0]) == 1
    assert not any(source == "peptide_sequence" for source in raw.sample.inputs["prot_atom_bond_source"])


def test_existing_nonprotein_ligand_coordinates_do_not_hint_seed_or_receptor_features(tmp_path):
    base = FIXTURE.read_text().replace("END\n", "")
    def make(x):
        return base + f"HETATM  900  C1  LIG Z  99      {x:8.3f}   4.000   5.000  1.00 20.00           C\nEND\n"
    p1, p2 = tmp_path / "bound_a.pdb", tmp_path / "bound_b.pdb"
    p1.write_text(make(5.0)); p2.write_text(make(500.0))
    a = prep(p1, tmp_path / "wa", smiles="CCCO")
    b = prep(p2, tmp_path / "wb", smiles="CCCO")
    for key in ("prot_atom_pos_apo", "prot_res_pos", "lig_atom_pos_seed", "esm_res_emb"):
        torch.testing.assert_close(a.sample.inputs[key], b.sample.inputs[key], rtol=0, atol=0)
    assert a.report["removed_components"]["removed_nonprotein_residue_resname_counts"]["LIG"] == 1


def test_label_selection_output_restores_author_chain_and_records_label(tmp_path):
    st = gemmi.read_structure(str(FIXTURE))
    st[0][0].name = "AUTH_A"
    for residue in st[0][0]:
        residue.subchain = "LABEL_X"
    cif = tmp_path / "input.cif"
    st.make_mmcif_document().write_file(str(cif))
    raw = prep(cif, tmp_path / "w", smiles="CCO", chains=["LABEL_X"], chain_namespace="label")
    out = tmp_path / "out"
    write_prediction(raw, raw.sample.inputs["prot_atom_pos_apo"], raw.sample.inputs["lig_atom_pos_seed"], out)
    predicted = gemmi.read_structure(str(out / "protein.cif"))
    assert predicted[0][0].name == "AUTH_A"
    assert {res.subchain for res in predicted[0][0]} == {"LABEL_X"}
    mapping = json.loads((tmp_path / "w" / "input_mapping.json").read_text())
    assert mapping["normalized_to_output_chain"] == {"A": "AUTH_A"}


def test_release_protocol_metadata_binds_seed_and_esm_but_rdkit_mismatch_can_warn(tmp_path):
    from multiflowdock.chemistry.torsion_v2.topology import resolve_torsion_v2_protocol
    from multiflowdock.data_v2.pt_builder import CanonicalConformerProtocol
    from multiflowdock.data_v2.pt_schema_v2 import LIGAND_STATIC_CHEMISTRY_PROTOCOL, PROTEIN_GEOMETRY_INPUT_PROTOCOL
    from multiflowdock.raw_inference import resolve_input_protocol

    torsion = resolve_torsion_v2_protocol()
    manifest = {
        "root_protocol_bundle": {
            "canonical_conformer": CanonicalConformerProtocol().payload(),
            "torsion": {"protocol": torsion.payload(), "protocol_signature": torsion.signature()},
            "protein_geometry_input": PROTEIN_GEOMETRY_INPUT_PROTOCOL,
            "ligand_static_chemistry": LIGAND_STATIC_CHEMISTRY_PROTOCOL,
            "protein_esm_input": {"model_sha256": "esm-hash", "backend": "esm2", "output_dtype": "fp16",
                                  "layer": 33, "model_dtype": "fp16", "chunk_len": 1022, "overlap": 128},
        },
        "root_software_versions": {"rdkit": "definitely-not-this-runtime"},
    }
    path = tmp_path / "root_manifest.json"
    path.write_text(json.dumps(manifest))
    resolved = resolve_input_protocol(path, esm_model_sha256="esm-hash", strict_versions=False)
    assert resolved.conformer_protocol.random_seed == CanonicalConformerProtocol().random_seed
    assert any("RDKIT_VERSION_DIFFERS" in w for w in resolved.report["warnings"])
    with pytest.raises(ValueError, match="RDKIT_VERSION_DIFFERS"):
        resolve_input_protocol(path, esm_model_sha256="esm-hash", strict_versions=True)
    with pytest.raises(ValueError, match="ESM_MODEL_SHA256_MISMATCH"):
        resolve_input_protocol(path, esm_model_sha256="wrong")


def test_explicit_heavy_connection_cannot_silently_lose_endpoint():
    from multiflowdock.raw_inference import _validate_explicit_connections
    atoms = dict(prot_atom_chain=['A'], prot_atom_resseq=[1], prot_atom_icode=['_'],
                 prot_atom_name=['CA'], prot_atom_bond_index=np.empty((2, 0), dtype=int))
    expected = [dict(a=('A', 1, '_', 'CA'), b=('A', 1, '_', 'OG'), source='typed_link')]
    with pytest.raises(ValueError, match='HEAVY_ATOM_REMOVED'):
        _validate_explicit_connections(atoms, expected)


def test_protocol_resolution_does_not_claim_measured_equivalence(tmp_path):
    from multiflowdock.raw_inference import resolve_input_protocol
    from multiflowdock.data_v2.pt_builder import CanonicalConformerProtocol
    path = tmp_path/'protocol.json'
    path.write_text(json.dumps({'canonical_conformer': CanonicalConformerProtocol().payload()}))
    result = resolve_input_protocol(path, esm_model_sha256='fixture')
    assert result.report['strict_pt_equivalence'] is False
