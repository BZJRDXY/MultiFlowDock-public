from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from multiflowdock.data_v2 import pt_builder as builder
from multiflowdock.data_v2.contracts import BuildProfile


def _ca_pdb(path: Path, count: int, *, no_ca_last: bool = False) -> None:
    lines = []
    for index in range(1, count + 1):
        atom = " N  " if no_ca_last and index == count else " CA "
        lines.append(f"ATOM  {index:5d} {atom} ALA A{index:4d}    "
                     f"{float(index):8.3f}{0.:8.3f}{0.:8.3f}  1.00 20.00           C\n")
    path.write_text("".join(lines) + "END\n", encoding="utf-8")


def check_mapping_admission_contract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "input").mkdir(parents=True)
    (source / "target").mkdir()
    apo = source / "input/apo.pdb"
    holo = source / "target/holo.pdb"
    _ca_pdb(apo, 40)
    _ca_pdb(holo, 31)
    manifest = {"docking_capability": "FLEXIBLE_APO_TO_HOLO",
                "protein_target_relative_path": "target/holo.pdb"}
    with patch.object(builder, "_verify_aidocking_sample", return_value=manifest), \
         patch.object(builder, "_input_graph", side_effect=AssertionError("SEED_REACHED")) as seed:
        try:
            builder.build_pt_v2_sample(
                aidocking_sample_dir=source, output_root=tmp_path / "pt",
                profile=BuildProfile.GENERATOR_TRAINING,
                esm_embedder=None, esm_model_sha256="unused", esm_protocol={},
            )
        except ValueError as exc:
            assert str(exc) == "PROTEIN_TARGET_CONTRACT_FAILED:APO_HOLO_MAPPING_RATIO_BELOW_0P80"
        else:
            raise AssertionError("MAPPING_GATE_DID_NOT_REJECT")
        seed.assert_not_called()
    assert not (tmp_path / "pt").exists()
    _ca_pdb(holo, 32)  # Existing exact 0.80 boundary stays accepted.
    builder._check_protein_mapping_before_seed(apo, holo)
    _ca_pdb(apo, 19)
    _ca_pdb(holo, 19)
    try:
        builder._check_protein_mapping_before_seed(apo, holo)
    except ValueError as exc:
        assert "TOO_FEW_COMMON_APO_HOLO_RESIDUES" in str(exc)
    else:
        raise AssertionError("MIN_COMMON_GATE_DID_NOT_REJECT")


def test_mapping_admission_before_seed(tmp_path: Path) -> None:
    check_mapping_admission_contract(tmp_path)


def test_no_ca_residue_is_not_removed_from_mapping_denominator(tmp_path: Path) -> None:
    apo, holo = tmp_path / "apo.pdb", tmp_path / "holo.pdb"
    _ca_pdb(apo, 26, no_ca_last=True)
    _ca_pdb(holo, 20)
    # 20/26 < .8; dropping the no-CA apo row would incorrectly yield 20/25.
    with pytest.raises(ValueError, match="APO_HOLO_MAPPING_RATIO_BELOW_0P80"):
        builder._check_protein_mapping_before_seed(apo, holo)


def test_shared_mapping_gate_still_rejects_missing_injectivity() -> None:
    with pytest.raises(ValueError, match="APO_HOLO_MAPPING_NOT_PROVEN_INJECTIVE"):
        builder._require_protein_mapping_contract({
            "n_common_res": 30, "mapping_common_res_ratio": 1.0,
        })
