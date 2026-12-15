"""Engineering-only parent completion/exit/lock gate tests; no controller launch."""
import fcntl
import json
import os
import tempfile
import unittest
from pathlib import Path

from continue_production import parent_ready


class ParentGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=os.environ['ATLAS_TEST_DIR'])
        self.root = Path(self.temporary.name)
        (self.root / 'receipts').mkdir()
        (self.root / 'controller.lock').touch()
        self.save('queue_inventory.json', dict(request_count=1, batches=[dict(name='fixture', count=1)]))
        self.save('status.json', dict(accounted_requests=0, remaining_batches=1, controller_pid=2147483647, completed_batches=0))

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, name, data):
        (self.root / name).write_text(json.dumps(data))

    def complete(self, failed=False):
        self.save('status.json', dict(accounted_requests=1, remaining_batches=0, controller_pid=2147483647, completed_batches=0 if failed else 1))
        self.save('completion_fixture.json', dict(all_scheduled_batches_accounted=True))
        self.save('receipts/fixture.json', dict(count=1, state='STAGE_FAILED' if failed else 'COMPLETE', failed_stage='audit'))

    def test_in_progress_does_not_pass(self):
        self.assertFalse(parent_ready(self.root)[0])

    def test_missing_receipt_does_not_pass(self):
        self.complete()
        (self.root / 'receipts/fixture.json').unlink()
        self.assertFalse(parent_ready(self.root)[0])

    def test_completed_exited_unlocked_passes(self):
        self.complete()
        self.assertTrue(parent_ready(self.root)[0])

    def test_failed_receipts_are_explicitly_preserved(self):
        self.complete(failed=True)
        ready, proof = parent_ready(self.root)
        self.assertTrue(ready)
        self.assertEqual(proof['failed_batches'][0]['count'], 1)

    def test_held_lock_does_not_pass(self):
        self.complete()
        with (self.root / 'controller.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertFalse(parent_ready(self.root)[0])
            fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == '__main__':
    unittest.main()
