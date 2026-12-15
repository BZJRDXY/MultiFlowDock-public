import json
import math
import tempfile
import unittest
from pathlib import Path

from multiflowdock.plinder_apo_discovery import (
    ParquetSchemaError,
    chemistry_support_for_system,
    author_chain_support_for_system,
    enumerate_system_candidates,
    join_apo_links,
    load_target_ids,
    parse_apo_link_id,
    parse_plinder_system_id,
    select_link_optional_columns,
    to_json_compatible,
    validate_schema,
    validate_apo_link_kind,
    write_json,
    discover_plinder_apo_candidates,
)


class PlinderApoDiscoveryTest(unittest.TestCase):
    def test_smiles_punctuation_is_preserved(self):
        for smiles in ("C[NH3+]", "[Na+]", "[13CH3][C@@H](O)C", "[Cl-].[Na+]"):
            with self.subTest(smiles=smiles):
                support = chemistry_support_for_system(
                    [{"ligand_rdkit_canonical_smiles": smiles}],
                    {"canonical_isomeric_smiles": [smiles]},
                )
                self.assertEqual(support["plinder_canonical_smiles"], [smiles])
                self.assertTrue(support["strong_chemical_identity_support"])

    def test_unknown_chemistry_or_chain_retains_apo_links(self):
        for missing_field in ("ligand_rdkit_canonical_smiles", "system_protein_chains_auth_id"):
            for missing_value in (None, "", []):
                with self.subTest(field=missing_field, value=missing_value):
                    rows = [
                        {"entry_pdb_id": "1abc", "system_id": "1abc__1__1.A__1.X",
                         "ligand_rdkit_canonical_smiles": "CCO", "system_protein_chains_auth_id": ["A"]},
                        {"entry_pdb_id": "1abc", "system_id": "1abc__1__1.A__1.Y",
                         "ligand_rdkit_canonical_smiles": "CCO", "system_protein_chains_auth_id": ["A"]},
                    ]
                    rows[1][missing_field] = missing_value
                    systems, assessment = enumerate_system_candidates(
                        target_ids=["1abc"], annotation_rows=rows, annotation_optional_fields=[],
                        pdbbind_evidence={"1abc": {"canonical_isomeric_smiles": ["CCO"],
                                                   "contact_author_chain_hints_within_6A": ["A"]}},
                    )
                    self.assertEqual(assessment["1abc"]["apo_join_system_candidate_n"], 2)
                    self.assertTrue(assessment["1abc"]["mapping_ambiguous"])
                    self.assertTrue(all(s["apo_join_exclusion_reason"] is None for s in systems))
                    joined = join_apo_links(
                        system_candidates=systems,
                        apo_link_rows=[{"reference_system_id": r["system_id"], "id": "2def_A"} for r in rows],
                        link_optional_fields=[],
                    )
                    self.assertEqual(len(joined), 2)

    def test_id_case_comments_duplicates_and_invalid_records(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            path = Path(raw_tmp) / "ids.txt"
            path.write_text(
                "# comment\n6QQW\n6qqw  # duplicate\n\n7Q14\nnot-a-pdb\n",
                encoding="utf-8",
            )
            inv = load_target_ids(path)
            self.assertEqual(inv.valid_records, ("6qqw", "6qqw", "7q14"))
            self.assertEqual(inv.unique_ids, ("6qqw", "7q14"))
            self.assertEqual(inv.duplicate_record_n, 1)
            self.assertEqual(inv.duplicate_counts, {"6qqw": 2})
            self.assertEqual(len(inv.invalid_records), 1)
            self.assertEqual(inv.invalid_records[0]["line_number"], 6)

    def test_system_id_parser_preserves_multiple_chains(self):
        parsed = parse_plinder_system_id("7q14__3__1.E_2.E__1.AA_2.AA")
        self.assertTrue(parsed.parse_ok)
        self.assertEqual(parsed.pdb_id, "7q14")
        self.assertEqual(parsed.assembly_id, "3")
        self.assertEqual(parsed.receptor_chain_tokens, ("1.E", "2.E"))
        self.assertEqual(parsed.ligand_chain_tokens, ("1.AA", "2.AA"))

    def test_one_pdb_multiple_systems_remains_ambiguous(self):
        annotation = [
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.X",
                "system_proper_unique_ccd_codes": "LIG",
            },
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.B__1.Y",
                "system_proper_unique_ccd_codes": "DRG",
            },
        ]
        systems, assessment = enumerate_system_candidates(
            target_ids=["6qqw"],
            annotation_rows=annotation,
            annotation_optional_fields=["system_proper_unique_ccd_codes"],
            pdbbind_evidence={"6qqw": {"ccd_code_hints": []}},
        )
        self.assertEqual(len(systems), 2)
        self.assertTrue(assessment["6qqw"]["mapping_ambiguous"])
        self.assertEqual(assessment["6qqw"]["mapping_status"], "AMBIGUOUS_MULTIPLE_SYSTEMS")
        self.assertEqual(assessment["6qqw"]["apo_join_system_candidate_n"], 2)

    def test_one_system_multiple_annotation_rows_are_preserved_not_counted_as_systems(self):
        system_id = "6qqw__1__1.A__1.X"
        annotation = [
            {
                "entry_pdb_id": "6qqw",
                "system_id": system_id,
                "system_proper_unique_ccd_codes": "LIG",
            },
            {
                "entry_pdb_id": "6qqw",
                "system_id": system_id,
                "system_proper_unique_ccd_codes": "COF",
            },
        ]
        systems, assessment = enumerate_system_candidates(
            target_ids=["6qqw"],
            annotation_rows=annotation,
            annotation_optional_fields=["system_proper_unique_ccd_codes"],
            pdbbind_evidence={"6qqw": {"ccd_code_hints": []}},
        )
        self.assertEqual(len(systems), 1)
        self.assertEqual(systems[0]["annotation_row_count"], 2)
        self.assertEqual(len(systems[0]["annotation_evidence_rows"]), 2)
        self.assertEqual(assessment["6qqw"]["system_candidate_n"], 1)

    def test_same_chemical_identity_in_multiple_ligand_instances_stays_ambiguous(self):
        annotation = [
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.X",
                "ligand_rdkit_canonical_smiles": "CCO",
            },
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.Y",
                "ligand_rdkit_canonical_smiles": "CCO",
            },
        ]
        systems, assessment = enumerate_system_candidates(
            target_ids=["6qqw"],
            annotation_rows=annotation,
            annotation_optional_fields=["ligand_rdkit_canonical_smiles"],
            pdbbind_evidence={
                "6qqw": {
                    "canonical_isomeric_smiles": ["CCO"],
                    "inchikeys": [],
                    "ccd_code_hints": [],
                }
            },
        )
        self.assertEqual(sum(x["chemistry_support"]["strong_chemical_identity_support"] for x in systems), 2)
        self.assertEqual(
            assessment["6qqw"]["mapping_status"],
            "AMBIGUOUS_SAME_CHEMISTRY_MULTIPLE_SYSTEMS",
        )
        self.assertTrue(assessment["6qqw"]["mapping_ambiguous"])

    def test_exact_chemistry_narrows_apo_join_without_dropping_system_evidence(self):
        annotation = [
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.X",
                "ligand_rdkit_canonical_smiles": "CCO",
            },
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.Y",
                "ligand_rdkit_canonical_smiles": "CCN",
            },
        ]
        systems, assessment = enumerate_system_candidates(
            target_ids=["6qqw"],
            annotation_rows=annotation,
            annotation_optional_fields=["ligand_rdkit_canonical_smiles"],
            pdbbind_evidence={
                "6qqw": {
                    "canonical_isomeric_smiles": ["CCO"],
                    "inchikeys": [],
                    "ccd_code_hints": [],
                }
            },
        )
        self.assertEqual(len(systems), 2)
        self.assertEqual(assessment["6qqw"]["apo_join_system_candidate_n"], 1)
        self.assertFalse(assessment["6qqw"]["mapping_ambiguous"])
        eligible = [row for row in systems if row["apo_join_eligible"]]
        self.assertEqual([row["system_id"] for row in eligible], ["6qqw__1__1.A__1.X"])
        self.assertEqual(
            next(row for row in systems if not row["apo_join_eligible"])["apo_join_exclusion_reason"],
            "EXACT_CHEMISTRY_MISMATCH",
        )
        links = [
            {"reference_system_id": row["system_id"], "id": f"1ab{i}_A"}
            for i, row in enumerate(systems)
        ]
        joined = join_apo_links(
            system_candidates=systems,
            apo_link_rows=links,
            link_optional_fields=[],
        )
        self.assertEqual(len(joined), 1)
        self.assertEqual(joined[0]["reference_system_id"], "6qqw__1__1.A__1.X")

    def test_author_chain_narrows_only_after_a_real_intersection(self):
        annotation = [
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.X",
                "ligand_rdkit_canonical_smiles": "CCO",
                "system_protein_chains_auth_id": ["A"],
            },
            {
                "entry_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.B__1.Y",
                "ligand_rdkit_canonical_smiles": "CCO",
                "system_protein_chains_auth_id": ["B"],
            },
        ]
        evidence = {
            "canonical_isomeric_smiles": ["CCO"],
            "inchikeys": [],
            "ccd_code_hints": [],
            "contact_author_chain_hints_within_6A": ["B"],
        }
        support = author_chain_support_for_system([annotation[1]], evidence)
        self.assertTrue(support["author_chain_intersection_support"])
        systems, assessment = enumerate_system_candidates(
            target_ids=["6qqw"],
            annotation_rows=annotation,
            annotation_optional_fields=[
                "ligand_rdkit_canonical_smiles",
                "system_protein_chains_auth_id",
            ],
            pdbbind_evidence={"6qqw": evidence},
        )
        self.assertEqual(assessment["6qqw"]["apo_join_system_candidate_n"], 1)
        self.assertEqual(assessment["6qqw"]["narrowing_basis"], ["EXACT_CHEMISTRY", "AUTHOR_CHAIN_INTERSECTION"])
        self.assertEqual(
            [row["system_id"] for row in systems if row["apo_join_eligible"]],
            ["6qqw__1__1.B__1.Y"],
        )

    def test_non_apo_link_kind_is_rejected(self):
        validate_apo_link_kind([{"kind": "apo"}, {"kind": None}])
        with self.assertRaises(ParquetSchemaError):
            validate_apo_link_kind([{"kind": "pred"}])

    def test_system_without_apo_link_has_no_join_rows(self):
        systems = [
            {
                "target_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.X",
                "exact_target_instance_confirmed": False,
            }
        ]
        rows = join_apo_links(system_candidates=systems, apo_link_rows=[], link_optional_fields=[])
        self.assertEqual(rows, [])

    def test_one_apo_chain_can_remain_linked_to_multiple_targets_and_dedup_globally(self):
        systems = [
            {
                "target_pdb_id": "6qqw",
                "system_id": "6qqw__1__1.A__1.X",
                "exact_target_instance_confirmed": False,
            },
            {
                "target_pdb_id": "7q14",
                "system_id": "7q14__1__1.B__1.Y",
                "exact_target_instance_confirmed": False,
            },
        ]
        links = [
            {"reference_system_id": "6qqw__1__1.A__1.X", "id": "1abc_A", "target_id": "1abc"},
            {"reference_system_id": "7q14__1__1.B__1.Y", "id": "1abc_A", "target_id": "1abc"},
        ]
        joined = join_apo_links(
            system_candidates=systems,
            apo_link_rows=links,
            link_optional_fields=["target_id"],
        )
        self.assertEqual(len(joined), 2)
        self.assertEqual({row["target_pdb_id"] for row in joined}, {"6qqw", "7q14"})
        unique_apo = {(row["apo_pdb_id"], row["apo_chain_id"]) for row in joined}
        self.assertEqual(unique_apo, {("1abc", "A")})

    def test_missing_required_parquet_columns_reports_file_missing_and_related(self):
        with self.assertRaises(ParquetSchemaError) as ctx:
            validate_schema(
                path="annotation_table.parquet",
                columns=["entry_pdb_id", "system_biounit_id", "ligand_id"],
                required=["entry_pdb_id", "system_id"],
                kind="annotation",
            )
        message = str(ctx.exception)
        self.assertIn("annotation_table.parquet", message)
        self.assertIn("system_id", message)
        self.assertIn("system_biounit_id", message)
        self.assertIn("ligand_id", message)

    def test_nan_and_infinity_become_standard_json_null(self):
        payload = {
            "nan": float("nan"),
            "posinf": float("inf"),
            "neginf": -float("inf"),
            "ok": 1.25,
        }
        converted = to_json_compatible(payload)
        self.assertIsNone(converted["nan"])
        self.assertIsNone(converted["posinf"])
        self.assertIsNone(converted["neginf"])
        with tempfile.TemporaryDirectory() as raw_tmp:
            path = Path(raw_tmp) / "x.json"
            write_json(path, payload)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
            loaded = json.loads(text)
            self.assertIsNone(loaded["nan"])

    def test_apo_link_parser_uses_validated_pattern_not_fixed_slicing(self):
        parsed = parse_apo_link_id("1ABC_AA", "1abc")
        self.assertTrue(parsed["parse_ok"])
        self.assertEqual(parsed["apo_pdb_id"], "1abc")
        self.assertEqual(parsed["apo_chain_id"], "AA")
        self.assertTrue(parsed["target_id_consistent"])
        bad = parse_apo_link_id("not-valid")
        self.assertFalse(bad["parse_ok"])

    def test_ccd_metadata_match_is_weak_not_strong(self):
        support = chemistry_support_for_system(
            [{"system_proper_unique_ccd_codes": "LIG"}],
            {"ccd_code_hints": ["LIG"], "inchikeys": [], "canonical_isomeric_smiles": []},
        )
        self.assertTrue(support["weak_ccd_metadata_support"])
        self.assertFalse(support["strong_chemical_identity_support"])

    def test_actual_link_metric_family_is_preserved_without_aliasing(self):
        schema = [
            "reference_system_id",
            "id",
            "target_id",
            "protein_fident_qcov_weighted_sum",
            "unexpected_qcov_metric",
            "unrelated_text",
        ]
        selected = select_link_optional_columns(schema)
        self.assertIn("protein_fident_qcov_weighted_sum", selected)
        self.assertIn("unexpected_qcov_metric", selected)
        self.assertNotIn("unrelated_text", selected)

    def test_nonempty_output_directory_is_refused_before_source_reads(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            output = Path(raw_tmp) / "out"
            output.mkdir()
            (output / "existing.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError) as ctx:
                discover_plinder_apo_candidates(
                    ids_path=Path(raw_tmp) / "missing_ids.txt",
                    pdbbind_root=Path(raw_tmp) / "missing_pdbbind",
                    annotation_parquet=Path(raw_tmp) / "missing_annotation.parquet",
                    apo_links_parquet=Path(raw_tmp) / "missing_links.parquet",
                    output_dir=output,
                )
            self.assertIn("OUTPUT_DIR_NOT_EMPTY", str(ctx.exception))
            self.assertEqual((output / "existing.txt").read_text(encoding="utf-8"), "keep")


class OptionalSyntheticParquetIntegrationTest(unittest.TestCase):
    def test_small_synthetic_parquet_filter_when_pyarrow_available(self):
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            self.skipTest("pyarrow is not installed in this review sandbox")
        from multiflowdock.plinder_apo_discovery import parquet_schema_names, read_filtered_parquet

        with tempfile.TemporaryDirectory() as raw_tmp:
            path = Path(raw_tmp) / "tiny.parquet"
            table = pa.table(
                {
                    "entry_pdb_id": ["6qqw", "7q14", "2xyz"],
                    "system_id": [
                        "6qqw__1__1.A__1.X",
                        "7q14__1__1.B__1.Y",
                        "2xyz__1__1.A__1.Z",
                    ],
                }
            )
            pq.write_table(table, path)
            self.assertIn("system_id", parquet_schema_names(path))
            rows = read_filtered_parquet(
                path,
                columns=["entry_pdb_id", "system_id"],
                filter_column="entry_pdb_id",
                filter_values=["6qqw", "7q14"],
            )
            self.assertEqual({r["entry_pdb_id"] for r in rows}, {"6qqw", "7q14"})

    def test_end_to_end_real_schema_subset_and_apo_kind(self):
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            self.skipTest("pyarrow is not installed in this review sandbox")
        with tempfile.TemporaryDirectory() as raw_tmp:
            root = Path(raw_tmp)
            ids = root / "ids.txt"
            ids.write_text("6qqw\n", encoding="utf-8")
            pdbbind = root / "pdbbind"
            pdbbind.mkdir()
            annotation = root / "annotation.parquet"
            links = root / "apo_links.parquet"
            pq.write_table(
                pa.table(
                    {
                        "entry_pdb_id": ["6qqw", "6qqw"],
                        "system_id": [
                            "6qqw__1__1.A__1.X",
                            "6qqw__1__1.B__1.Y",
                        ],
                        "system_protein_chains_auth_id": [["A"], ["B"]],
                    }
                ),
                annotation,
            )
            pq.write_table(
                pa.table(
                    {
                        "reference_system_id": [
                            "6qqw__1__1.A__1.X",
                            "6qqw__1__1.B__1.Y",
                        ],
                        "id": ["1abc_A", "2def_B"],
                        "kind": ["apo", "apo"],
                    }
                ),
                links,
            )
            output = root / "output"
            summary = discover_plinder_apo_candidates(
                ids_path=ids,
                pdbbind_root=pdbbind,
                annotation_parquet=annotation,
                apo_links_parquet=links,
                output_dir=output,
            )
            self.assertEqual(summary["counts"]["input_target_n"], 1)
            self.assertEqual(summary["counts"]["system_candidate_n"], 2)
            self.assertEqual(summary["counts"]["apo_join_system_candidate_n"], 2)
            self.assertEqual(summary["counts"]["apo_link_n"], 2)
            self.assertTrue((output / "target_summary.tsv").is_file())


if __name__ == "__main__":
    unittest.main()
