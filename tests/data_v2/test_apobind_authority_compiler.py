from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

pytest.importorskip("gemmi")
pytest.importorskip("rdkit")

from multiflowdock.data_v2.aidocking import load_authority_manifest
from multiflowdock.data_v2.apobind_authority import (
    P05_STEREO_RECOVERY_ACCEPTED_STATUS,
    STEREO_VALIDATION_PROTOCOL,
    _StereoValidationError,
    _validate_stereo_observation,
    compile_apobind_authority_manifest,
)
from multiflowdock.data_v2_candidate.apobind_authority_sources import (
    AUTHORITY_SOURCE_MANIFEST_CONTRACT,
)
from multiflowdock.data_v2_candidate.identity import sha256_file


def _raw_invalid_sdf(path: Path) -> None:
    path.write_text(
        """raw_invalid
  MultiFlowDock

  5  4  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.0000    1.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
  1  4  1  0
  1  5  1  0
M  END
$$$$
""",
        encoding="utf-8",
    )


def _protein(path: Path) -> None:
    path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n",
        encoding="utf-8",
    )


def _entry_text(*, alternate_conformations: bool = False) -> str:
    header = """data_1abc
_entry.id 1ABC
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
loop_
_pdbx_entity_nonpoly.entity_id
_pdbx_entity_nonpoly.name
_pdbx_entity_nonpoly.comp_id
2 'TEST LIGAND' LIG
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
X 2
loop_
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.label_alt_id
_atom_site.occupancy
_atom_site.pdbx_PDB_model_num
"""
    coordinates = [
        ("N1", "N", 0.0, 0.0, 0.0),
        ("C1", "C", 1.0, 0.0, 0.0),
        ("C2", "C", -1.0, 0.0, 0.0),
        ("C3", "C", 0.0, 1.0, 0.0),
        ("C4", "C", 0.0, 0.0, 1.0),
    ]
    rows: list[str] = []
    for atom_id, element, x, y, z in coordinates:
        if alternate_conformations:
            rows.append(
                f"X 2 LIG {atom_id} {element} {x} {y} {z} A 1 ? A 0.60 1"
            )
            rows.append(
                f"X 2 LIG {atom_id} {element} {x + 4.0} {y} {z} A 1 ? B 0.40 1"
            )
        else:
            rows.append(
                f"X 2 LIG {atom_id} {element} {x} {y} {z} A 1 ? . 1.00 1"
            )
    return header + "\n".join(rows) + "\n"


def _ccd_text() -> str:
    return """data_LIG
_chem_comp.id LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
N1 N 1 N
C1 C 0 N
C2 C 0 N
C3 C 0 N
C4 C 0 N
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
N1 C1 SING N N
N1 C2 SING N N
N1 C3 SING N N
N1 C4 SING N N
"""


def _fixture(
    tmp_path: Path,
    *,
    old_mapping: list[int],
    alternate_conformations: bool = False,
    p0_status: str = "RECOVERABLE_UNIQUE",
    p05_status: str = "",
    historical_entry_format_mismatch: bool = False,
) -> dict[str, Path]:
    fixed = tmp_path / "fixed.jsonl"
    fixed.write_text(json.dumps({"raw_sample_id": "1abc"}) + "\n", encoding="utf-8")
    raw_root = tmp_path / "raw"
    sample = raw_root / "1abc"
    sample.mkdir(parents=True)
    _raw_invalid_sdf(sample / "1abc_ligand.sdf")
    _protein(sample / "1abc_apo.pdb")
    _protein(sample / "1abc_protein_nowat.pdb")

    source_root = tmp_path / "sources"
    entry_root = source_root / "entry_mmcif"
    ccd_root = source_root / "ccd_subset"
    entry_root.mkdir(parents=True)
    ccd_root.mkdir()
    entry = entry_root / "1abc.cif.gz"
    with gzip.open(entry, "wt", encoding="utf-8") as handle:
        handle.write(
            _entry_text(alternate_conformations=alternate_conformations)
        )
    ccd = ccd_root / "LIG.cif"
    ccd.write_text(_ccd_text(), encoding="utf-8")
    components = source_root / "components.cif.gz"
    with gzip.open(components, "wt", encoding="utf-8") as handle:
        handle.write(_ccd_text())
    entry_index = source_root / "entry_index.tsv"
    entry_index.write_text(
        "raw_sample_id\tpdb_entry_id\tentry_mmcif_path\tentry_mmcif_sha256\tdownload_url\n"
        f"1abc\t1abc\t{entry.resolve()}\t{sha256_file(entry)}\thttps://example.invalid/1abc.cif.gz\n",
        encoding="utf-8",
    )
    source_manifest = {
        "contract_version": AUTHORITY_SOURCE_MANIFEST_CONTRACT,
        "fixed_sample_manifest": str(fixed.resolve()),
        "fixed_sample_manifest_sha256": sha256_file(fixed),
        "components_cif_gz": str(components.resolve()),
        "components_cif_gz_sha256": sha256_file(components),
        "entry_index_tsv": str(entry_index.resolve()),
        "entry_index_sha256": sha256_file(entry_index),
        "ccd_components": [
            {
                "comp_id": "LIG",
                "relative_path": "ccd_subset/LIG.cif",
                "content_sha256": sha256_file(ccd),
                "size": ccd.stat().st_size,
            }
        ],
    }
    (source_root / "authority_source_manifest.json").write_text(
        json.dumps(source_manifest), encoding="utf-8"
    )

    historical_entry = entry
    if historical_entry_format_mismatch:
        historical_root = tmp_path / "historical_entry"
        historical_root.mkdir()
        historical_entry = historical_root / "1abc.pdb.gz"
        with gzip.open(historical_entry, "wt", encoding="utf-8") as handle:
            handle.write("HEADER    LEGACY FORMAT PROVENANCE\nEND\n")

    closure = tmp_path / "closure.tsv"
    fields = [
        "sample_id",
        "is_raw_apo",
        "raw_strict_valid",
        "p0_status",
        "p05_status",
        "component_code",
        "component_instance_uid",
        "raw_to_ccd_index_json",
        "structure_path",
        "structure_sha256",
    ]
    with closure.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "1abc",
                "is_raw_apo": "true",
                "raw_strict_valid": "false",
                "p0_status": p0_status,
                "p05_status": p05_status,
                "component_code": "LIG",
                "component_instance_uid": "LIG:A:1:_",
                "raw_to_ccd_index_json": json.dumps(old_mapping),
                "structure_path": str(historical_entry.resolve()),
                "structure_sha256": sha256_file(historical_entry),
            }
        )
    return {
        "fixed": fixed,
        "raw_root": raw_root,
        "source_root": source_root,
        "closure": closure,
    }


def test_official_ccd_compiler_publishes_loader_valid_authority(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path, old_mapping=[0, 1, 2, 3, 4])
    output = tmp_path / "compiled"
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=fixture["fixed"],
        historical_closure_tsv=fixture["closure"],
        raw_root=fixture["raw_root"],
        authority_source_root=fixture["source_root"],
        output_root=output,
        release="fixture-v1",
        workers=1,
    )
    assert summary["status"] == "PASS"
    assert summary["n_pass"] == 1
    loaded = load_authority_manifest(output / "authority_manifest.jsonl")
    assert loaded["1abc"].comp_id == "LIG"
    assert loaded["1abc"].authority == "PDB_ENTRY_MMCIF_PLUS_OFFICIAL_CCD"
    assert (output / "authority_compiler_manifest.json").is_file()
    assert summary["stereo_validation_protocol"] == STEREO_VALIDATION_PROTOCOL
    assert summary["stereo_disposition_counts"] == {"PASS": 1}
    audit = json.loads(
        (output / "authority_revalidation_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert audit["stereo_disposition"] == "PASS"
    assert audit["stereo_atom_expected_n"] == 0
    assert audit["stereo_bond_expected_n"] == 0


def test_official_ccd_compiler_accepts_p05_validated_stereo_recovery(
    tmp_path: Path,
) -> None:
    fixture = _fixture(
        tmp_path,
        old_mapping=[0, 1, 2, 3, 4],
        p0_status="STEREO_CONFLICT",
        p05_status=P05_STEREO_RECOVERY_ACCEPTED_STATUS,
    )
    output = tmp_path / "compiled"
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=fixture["fixed"],
        historical_closure_tsv=fixture["closure"],
        raw_root=fixture["raw_root"],
        authority_source_root=fixture["source_root"],
        output_root=output,
        release="fixture-v1",
        workers=1,
    )
    assert summary["status"] == "PASS"
    loaded = load_authority_manifest(output / "authority_manifest.jsonl")
    assert (
        loaded["1abc"].ligand_decision_status
        == "CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED"
    )


def test_official_ccd_compiler_rebuilds_mapping_across_legacy_index_domains(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path, old_mapping=[0, 2, 1, 3, 4])
    output = tmp_path / "compiled"
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=fixture["fixed"],
        historical_closure_tsv=fixture["closure"],
        raw_root=fixture["raw_root"],
        authority_source_root=fixture["source_root"],
        output_root=output,
        release="fixture-v1",
        workers=1,
    )
    assert summary["status"] == "PASS"
    audit = json.loads(
        (output / "authority_revalidation_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert audit["official_mapping_rebuilt_independently"] is True
    assert audit["historical_mapping_matches_official_full_index"] is False


def test_official_ccd_compiler_accepts_verified_pdb_to_mmcif_source_transition(
    tmp_path: Path,
) -> None:
    fixture = _fixture(
        tmp_path,
        old_mapping=[0, 1, 2, 3, 4],
        historical_entry_format_mismatch=True,
    )
    output = tmp_path / "compiled"
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=fixture["fixed"],
        historical_closure_tsv=fixture["closure"],
        raw_root=fixture["raw_root"],
        authority_source_root=fixture["source_root"],
        output_root=output,
        release="fixture-v1",
        workers=1,
    )
    assert summary["status"] == "PASS"
    audit = json.loads(
        (output / "authority_revalidation_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert audit["historical_entry_id"] == "1abc"
    assert audit["official_entry_id"] == "1abc"
    assert audit["historical_entry_bytes_match_official"] is False


def test_partial_publication_has_explicit_status_and_failure_provenance(
    tmp_path: Path,
) -> None:
    fixture = _fixture(tmp_path, old_mapping=[0])
    output = tmp_path / "compiled"
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=fixture["fixed"],
        historical_closure_tsv=fixture["closure"],
        raw_root=fixture["raw_root"],
        authority_source_root=fixture["source_root"],
        output_root=output,
        release="fixture-v1",
        workers=1,
        require_all_pass=False,
    )
    assert summary["status"] == "PASS_WITH_EXCLUSIONS"
    failure = json.loads(
        (output / "failures.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert failure["p0_status"] == "RECOVERABLE_UNIQUE"
    assert failure["p05_status"] == ""
    assert (
        failure["ligand_decision_status"]
        == "CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED"
    )


def test_official_ccd_compiler_selects_one_coherent_altloc(tmp_path: Path) -> None:
    fixture = _fixture(
        tmp_path,
        old_mapping=[0, 1, 2, 3, 4],
        alternate_conformations=True,
    )
    output = tmp_path / "compiled"
    summary = compile_apobind_authority_manifest(
        fixed_sample_manifest=fixture["fixed"],
        historical_closure_tsv=fixture["closure"],
        raw_root=fixture["raw_root"],
        authority_source_root=fixture["source_root"],
        output_root=output,
        release="fixture-v1",
        workers=1,
    )
    assert summary["status"] == "PASS"
    audit = json.loads(
        (output / "authority_revalidation_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert audit["official_model_num"] == "1"
    assert audit["official_alt_id"] == "A"
    assert audit["coordinate_rmsd_angstrom"] == 0.0


@pytest.mark.parametrize(
    ("kind", "expected", "observed"),
    [
        ("ATOM", "R", "R"),
        ("ATOM", "S", "S"),
        ("BOND", "E", "E"),
        ("BOND", "Z", "Z"),
    ],
)
def test_stereo_observation_accepts_matching_accurate_descriptor(
    kind: str,
    expected: str,
    observed: str,
) -> None:
    _validate_stereo_observation(
        kind=kind,
        identifier="fixture",
        expected=expected,
        observed=observed,
    )


@pytest.mark.parametrize(
    ("kind", "expected", "observed"),
    [
        ("ATOM", "R", "S"),
        ("ATOM", "S", "R"),
        ("BOND", "E", "Z"),
        ("BOND", "Z", "E"),
    ],
)
def test_stereo_observation_marks_opposite_descriptor_as_conflict(
    kind: str,
    expected: str,
    observed: str,
) -> None:
    with pytest.raises(_StereoValidationError) as caught:
        _validate_stereo_observation(
            kind=kind,
            identifier="fixture",
            expected=expected,
            observed=observed,
        )
    assert caught.value.disposition == "CONFLICT"
    assert "_CONFLICT:" in str(caught.value)


@pytest.mark.parametrize(
    ("kind", "expected", "observed"),
    [
        ("ATOM", "R", ""),
        ("ATOM", "S", "UNASSIGNED"),
        ("BOND", "E", ""),
        ("BOND", "Z", "STEREONONE"),
    ],
)
def test_stereo_observation_marks_missing_perception_as_unresolved(
    kind: str,
    expected: str,
    observed: str,
) -> None:
    with pytest.raises(_StereoValidationError) as caught:
        _validate_stereo_observation(
            kind=kind,
            identifier="fixture",
            expected=expected,
            observed=observed,
        )
    assert caught.value.disposition == "UNRESOLVED"
    assert "_UNRESOLVED:" in str(caught.value)
