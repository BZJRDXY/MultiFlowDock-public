from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import pytest

from multiflowdock.data_v2_candidate.apobind_authority_sources import (
    load_authority_entry_requests,
    prepare_apobind_authority_sources,
)
from multiflowdock.data_v2_candidate.identity import sha256_file


def _gzip_text(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"), mtime=0)


def test_noncanonical_sample_id_requires_explicit_entry_id(tmp_path: Path) -> None:
    manifest = tmp_path / "fixed.jsonl"
    manifest.write_text(
        json.dumps({"raw_sample_id": "sample-with-suffix"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="PDB_ENTRY_ID_REQUIRED"):
        load_authority_entry_requests(manifest)

    manifest.write_text(
        json.dumps(
            {
                "raw_sample_id": "sample-with-suffix",
                "pdb_entry_id": "1ABC",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    requests, digest = load_authority_entry_requests(manifest)
    assert requests[0].raw_sample_id == "sample-with-suffix"
    assert requests[0].pdb_entry_id == "1abc"
    assert len(digest) == 64


def test_prepare_downloads_once_and_extracts_ccd_subset(tmp_path: Path) -> None:
    manifest = tmp_path / "fixed.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"raw_sample_id": "1abc"}),
                json.dumps(
                    {
                        "raw_sample_id": "second-local-sample",
                        "pdb_entry_id": "1abc",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    entry_payload = _gzip_text(
        """data_1abc
_entry.id 1ABC
loop_
_pdbx_entity_nonpoly.entity_id
_pdbx_entity_nonpoly.comp_id
1 LIG
"""
    )
    components = tmp_path / "components.cif.gz"
    components.write_bytes(
        _gzip_text(
            """data_LIG
_chem_comp.id LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
C1 C 0 N
"""
        )
    )
    calls: list[str] = []

    def opener(url: str, *, timeout: float):
        calls.append(url)
        assert timeout == 5.0
        return io.BytesIO(entry_payload)

    output = tmp_path / "authority"
    result = prepare_apobind_authority_sources(
        fixed_sample_manifest=manifest,
        components_cif_gz=components,
        output_root=output,
        workers=2,
        base_url="https://official.invalid/download",
        timeout_sec=5.0,
        retries=1,
        expected_components_sha256=sha256_file(components),
        opener=opener,
    )
    assert calls == ["https://official.invalid/download/1abc.cif.gz"]
    assert result["n_samples"] == 2
    assert result["n_unique_entries"] == 1
    assert result["n_ccd_components"] == 1
    assert (output / "entry_mmcif" / "1abc.cif.gz").is_file()
    assert (output / "ccd_subset" / "LIG.cif").is_file()
    index_lines = (output / "entry_index.tsv").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(index_lines) == 3
    assert index_lines[1].startswith("1abc\t1abc\t")
    assert index_lines[2].startswith("second-local-sample\t1abc\t")
    published = json.loads(
        (output / "authority_source_manifest.json").read_text(encoding="utf-8")
    )
    assert published["contract_version"].endswith("-v1")
    with pytest.raises(FileExistsError, match="ALREADY_PUBLISHED"):
        prepare_apobind_authority_sources(
            fixed_sample_manifest=manifest,
            components_cif_gz=components,
            output_root=output,
            workers=1,
            opener=opener,
        )

    other = tmp_path / "wrong-hash"
    with pytest.raises(ValueError, match="COMPONENTS_CIF_SHA256_MISMATCH"):
        prepare_apobind_authority_sources(
            fixed_sample_manifest=manifest,
            components_cif_gz=components,
            output_root=other,
            workers=1,
            expected_components_sha256="0" * 64,
            opener=opener,
        )
