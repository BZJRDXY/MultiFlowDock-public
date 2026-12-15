"""Source selection changes the training population, never the published PT root."""
import ast
from pathlib import Path

import unittest


def selector():
    path = Path(__file__).resolve().parents[1] / 'scripts/train_static_center.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == 'selected_source_indices')
    ns = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
    return ns['selected_source_indices']


class SourceSelectionTests(unittest.TestCase):
    def test_legacy_source_unchanged(self):
        self.assertEqual(list(selector()({'count': 4}, 4)), [0, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, 'SOURCE_COUNT_CHANGED'):
            selector()({'count': 3}, 4)


    def test_selected_indices_preserve_original_pt_indices(self):
        self.assertEqual(selector()({'count': 2, 'root_count': 5, 'indices': [4, 1]}, 5), [4, 1])


    def test_invalid_selection_rejected(self):
        for indices, count, error in [
            ([1, 1], 2, 'DUPLICATE'), ([1, 5], 2, 'INDEX'),
            ([-1], 1, 'INDEX'), ([True], 1, 'INDEX'), ([1.0], 1, 'INDEX'),
            ([1], 2, 'COUNT'), ([], 0, 'COUNT'), ('1', 1, 'COUNT'),
        ]:
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, error):
                selector()({'count': count, 'root_count': 5, 'indices': indices}, 5)


    def test_changed_root_rejected(self):
        with self.assertRaisesRegex(ValueError, 'ROOT_COUNT_CHANGED'):
            selector()({'count': 1, 'root_count': 5, 'indices': [1]}, 6)


if __name__ == '__main__':
    unittest.main()
