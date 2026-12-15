import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('population_sync', Path(__file__).parents[1] / 'tools/sync_frozen_pt_population_20261113.py')
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


class PopulationSyncTests(unittest.TestCase):
    def test_host_independent_catalog(self):
        row = dict(sample_uid='u', raw_sample_id='r', build_uid='b', sample_manifest_sha256='h', root='/host')
        self.assertEqual(set(sync.catalog_record('u', row)), {'sample_uid','raw_sample_id','build_uid','sample_manifest_sha256'})

    def test_atomic_json_preserves_value(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.json'
            sync.dump(p, {'n': 1})
            sync.dump(p, {'n': 2})
            self.assertEqual(sync.read(p), {'n': 2})

    def test_checked_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p/'a').write_bytes(b'payload')
            with tarfile.open(p/'x.tar.gz','w:gz') as tf:
                tf.add(p/'a',arcname='samples/a',recursive=False)
            sync.extract_checked(p/'x.tar.gz',p/'ready',{'samples/a':sync.digest(p/'a')})
            self.assertEqual((p/'ready/samples/a').read_bytes(),b'payload')

    def test_reject_path_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            with tarfile.open(p/'x.tar','w') as tf:
                item = tarfile.TarInfo('../outside');item.size=1
                tf.addfile(item,io.BytesIO(b'x'))
            with self.assertRaisesRegex(ValueError,'UNSAFE'):
                sync.extract_checked(p/'x.tar',p/'ready',{'../outside':'x'})
            self.assertFalse((p/'outside').exists())

    def test_reject_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'a').write_bytes(b'x')
            with tarfile.open(p/'x.tar','w') as tf:
                tf.add(p/'a',arcname='a',recursive=False)
            with self.assertRaisesRegex(ValueError,'CHECKSUM'):
                sync.extract_checked(p/'x.tar',p/'ready',{'a':'bad'})

    def test_reject_missing_archive_member(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with tarfile.open(p/'x.tar','w'):
                pass
            with self.assertRaises(AssertionError):
                sync.extract_checked(p/'x.tar',p/'ready',{'missing':'x'})


if __name__ == '__main__':
    unittest.main()
