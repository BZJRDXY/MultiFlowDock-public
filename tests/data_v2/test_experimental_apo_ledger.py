import json
import tempfile
import unittest
from pathlib import Path

from multiflowdock.experimental_apo_ledger import (
    build_experimental_apo_candidate_ledger,
    inventory_apo2mol_pairs,
    inventory_apobind_pairs,
    pdb_header_id,
)


def write_pdb(path: Path, pdb_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("HEADER" + " " * 56 + pdb_id.upper() + "\nEND\n", encoding="utf-8")


class ExperimentalApoLedgerTest(unittest.TestCase):
    def test_pdb_header_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.pdb"
            write_pdb(path, "2def")
            self.assertEqual(pdb_header_id(path), "2def")

    def test_raw_pair_layouts_and_full_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = root / "ids.txt"
            ids.write_text("1abc\n2abc\n3abc\n", encoding="utf-8")

            apobind = root / "apobind" / "v2019-other-PL" / "1abc"
            write_pdb(apobind / "1abc_apo.pdb", "4apo")
            write_pdb(apobind / "1abc_apo_added.pdb", "4apo")
            write_pdb(apobind / "1abc_protein_nowat.pdb", "1abc")
            (apobind / "1abc_ligand.sdf").write_text("ligand\n", encoding="utf-8")

            apo2mol = root / "apo2mol" / "2abc__1__1.A__1.X"
            write_pdb(apo2mol / "receptor_apo_prot.pdb", "5apo")
            write_pdb(apo2mol / "receptor_holo_prot.pdb", "2abc")
            (apo2mol / "1.X.sdf").write_text("ligand\n", encoding="utf-8")

            plinder = root / "plinder_report"
            plinder.mkdir()
            (plinder / "apo_candidates.jsonl").write_text(
                json.dumps(
                    {
                        "target_pdb_id": "3abc",
                        "reference_system_id": "3abc__1__1.A__1.X",
                        "link_id": "6apo_A",
                        "apo_pdb_id": "6apo",
                        "apo_chain_id": "A",
                        "link_fields": {"pocket_fident": 95.0},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            a = inventory_apobind_pairs(root / "apobind", ["1abc", "2abc", "3abc"])
            b = inventory_apo2mol_pairs(root / "apo2mol", ["1abc", "2abc", "3abc"])
            self.assertEqual(len(a), 1)
            self.assertEqual(a[0]["apo_pdb_id_hint"], "4apo")
            self.assertTrue(a[0]["raw_pair_complete"])
            self.assertEqual(len(b), 1)
            self.assertEqual(b[0]["holo_system_id"], "2abc__1__1.A__1.X")

            output = root / "output"
            summary = build_experimental_apo_candidate_ledger(
                ids_path=ids,
                apobind_root=root / "apobind",
                apo2mol_root=root / "apo2mol",
                plinder_report_dir=plinder,
                output_dir=output,
            )
            self.assertEqual(summary["target_n"], 3)
            self.assertEqual(summary["target_with_existing_complete_pair_n"], 2)
            self.assertEqual(summary["target_with_only_plinder_candidate_n"], 1)
            self.assertEqual(summary["target_without_current_candidate_n"], 0)
            self.assertFalse(summary["primary_apo_selected"])
            self.assertTrue((output / "candidate_ledger.jsonl").is_file())

    def test_existing_output_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                build_experimental_apo_candidate_ledger(
                    ids_path=root / "missing.txt",
                    apobind_root=root,
                    apo2mol_root=root,
                    plinder_report_dir=root,
                    output_dir=output,
                )


if __name__ == "__main__":
    unittest.main()
