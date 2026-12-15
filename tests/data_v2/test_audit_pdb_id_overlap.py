import json
import tempfile
import unittest
from pathlib import Path

from tools.audit_pdb_id_overlap import extract_pdb_id, run_audit


class PdbIdOverlapAuditTest(unittest.TestCase):
    def test_extract_pdb_id_handles_project_sample_names(self):
        self.assertEqual(extract_pdb_id("6qqw"), "6qqw")
        self.assertEqual(extract_pdb_id("7Q14__3__1.E__1.AA"), "7q14")
        self.assertEqual(extract_pdb_id("prefix/3txj__1__1.A__1.K/ligand.sdf"), "3txj")
        self.assertIsNone(extract_pdb_id("no_pdb_here"))
        self.assertIsNone(extract_pdb_id("6qqw_and_7q14"))

    def test_audit_root_manifest_preserves_multiple_complex_rows(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            query = tmp_path / "query.txt"
            query.write_text("6qqw\n7q14\n1abc\n", encoding="utf-8")
            root = tmp_path / "pt"
            root.mkdir()
            (root / "root_manifest.json").write_text(
                json.dumps(
                    {
                        "samples": [
                            {"raw_sample_id": "7q14__3__1.E__1.AA", "sample_uid": "a"},
                            {"raw_sample_id": "7q14__4__1.E__1.BB", "sample_uid": "b"},
                            {"raw_sample_id": "2xyz", "sample_uid": "c"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            output = tmp_path / "audit"
            summary = run_audit(
                query_path=query,
                sources=[("apo2mol", root)],
                output_dir=output,
            )

            source = summary["sources"][0]
            self.assertEqual(source["overlap_query_pdb_id_n"], 1)
            self.assertEqual(source["overlap_record_n"], 2)
            self.assertEqual(summary["query_without_overlap_n"], 2)
            matches = [
                json.loads(line) for line in (output / "matches.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                {row["raw_id"] for row in matches},
                {"7q14__3__1.E__1.AA", "7q14__4__1.E__1.BB"},
            )

    def test_audit_rejects_duplicate_query_ids(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            query = tmp_path / "query.txt"
            query.write_text("6qqw\n6QQW\n", encoding="utf-8")
            source = tmp_path / "source.jsonl"
            source.write_text('{"raw_sample_id":"6qqw"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "QUERY_PDB_IDS_NOT_UNIQUE"):
                run_audit(
                    query_path=query,
                    sources=[("source", source)],
                    output_dir=tmp_path / "audit",
                )

    def test_audit_raw_directory_uses_sample_directories_without_counting_files(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_path = Path(raw_tmp)
            query = tmp_path / "query.txt"
            query.write_text("6qqw\n7q14\n", encoding="utf-8")
            source = tmp_path / "CASF_2016"
            for relative in (
                "coreset/6QQW",
                "decoys_docking/6qqw",
                "power_scoring/2xyz",
            ):
                sample_dir = source / relative
                sample_dir.mkdir(parents=True)
                (sample_dir / f"{sample_dir.name}_protein.pdb").write_text(
                    "TEST\n", encoding="utf-8"
                )

            output = tmp_path / "audit"
            summary = run_audit(
                query_path=query,
                sources=[("casf", source)],
                output_dir=output,
            )

            source_summary = summary["sources"][0]
            self.assertEqual(source_summary["source_format"], "raw_directory_sample_names")
            self.assertEqual(source_summary["record_n"], 3)
            self.assertEqual(source_summary["unique_pdb_id_n"], 2)
            self.assertEqual(source_summary["overlap_query_pdb_id_n"], 1)
            self.assertEqual(source_summary["overlap_record_n"], 2)


if __name__ == "__main__":
    unittest.main()
