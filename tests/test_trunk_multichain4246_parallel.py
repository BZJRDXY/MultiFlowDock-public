import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_trunk_multichain4246_parallel import split_pending, read_records


class ParallelContinuationTests(unittest.TestCase):
    def test_disjoint_and_complete_no_prefix_repeat(self):
        rows=[dict(UID=str(i),index=i) for i in range(17)]
        old={'0','1','2','3','7'}
        a=split_pending(rows,old,0);b=split_pending(rows,old,1)
        x={r['UID'] for r in a};y={r['UID'] for r in b}
        self.assertFalse(x&y);self.assertFalse((x|y)&old)
        self.assertEqual(x|y,{r['UID'] for r in rows}-old)

    def test_prefix_validation_and_incremental_collection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'results').mkdir()
            rows=[dict(UID=str(i),index=i) for i in range(2)]
            (root/'results/0000.json').write_text(json.dumps(rows[0]))
            records=read_records(root,rows);self.assertEqual(len(records),1)
            (root/'results/0001.json').write_text(json.dumps(rows[1]))
            self.assertEqual(len(read_records(root,rows,records)),2)

    def test_wrong_uid_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'results').mkdir()
            (root/'results/0000.json').write_text('{"UID":"wrong"}')
            with self.assertRaisesRegex(ValueError,'UID_MISMATCH'):
                read_records(root,[dict(UID='correct',index=0)])


if __name__=='__main__':unittest.main()
