import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "tools/evaluate_trunk_training_stages.py"
SPEC = importlib.util.spec_from_file_location("stages", PATH)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class FixedStagesTests(unittest.TestCase):
    def test_fixed_random_selection_excludes_only_declared_uids(self):
        rows = [{"sample_uid": str(i)} for i in range(12)]
        a = M.select_rows(rows, {"1", "7"}, 8, 20261012)
        self.assertEqual(a, M.select_rows(rows, {"1", "7"}, 8, 20261012))
        self.assertEqual(len({r["sample_uid"] for r in a}), 8)
        self.assertFalse({"1", "7"} & {r["sample_uid"] for r in a})

    def test_bad_population_or_budget_fails(self):
        with self.assertRaisesRegex(ValueError, "DUPLICATE"):
            M.select_rows([{"sample_uid": "a"}]*2, set(), 1, 1)
        with self.assertRaisesRegex(ValueError, "INVALID_SAMPLE_COUNT"):
            M.select_rows([{"sample_uid": "a"}], {"a"}, 1, 1)

    def test_pairing_is_by_uid_not_order_and_failures_stay_visible(self):
        def row(uid, error):
            return {"sample_uid": uid, "status": "SUCCESS", "metrics": {
                "learned_center": {"oracle_center_a": error, "centroid_a": error,
                                   "nearest_atom_a": error}}}
        left = [row("a", 6), row("b", 3),
                {"sample_uid": "c", "status": "FAILED"}]
        right = [row("b", 7), row("a", 2), row("c", 1)]
        out = M.paired_summary(left, right)
        self.assertEqual(out["common_success_n"], 2)
        self.assertEqual(out["centroid_threshold_transitions"]["4"],
                         {"left_success": 1, "right_success": 1,
                          "rescued": 1, "lost": 1})
        self.assertEqual(out["delta_right_minus_left"]["center_target_error_a"]["mean"], 0)

    def test_macro_summary_does_not_drop_failures_from_requested_population(self):
        rows = [{"sample_uid": "a", "status": "SUCCESS", "metrics": {
            "learned_center": {"oracle_center_a": 2, "centroid_a": 3,
                               "nearest_atom_a": 1}}},
            {"sample_uid": "b", "status": "FAILED", "error": "OOM"}]
        out = M.summarize(rows)
        self.assertEqual((out["requested"], out["success"], out["failed"]), (2, 1, 1))
        self.assertEqual(out["metrics"]["center_ligand_centroid_error_a"]["mean"], 3)


if __name__ == "__main__":
    unittest.main()
