import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.package_new_pt_transfer import verify, delta_selection, merge_delta_sources, digest


class NewPTTransferTests(unittest.TestCase):
    def fixture(self, root):
        def write(name, obj):
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(obj))
            return hashlib.sha256(p.read_bytes()).hexdigest()
        payload_hash = write('pt/samples/s/input/a.pt', {'input': 1})
        am_hash = write('pt/samples/s/artifact_manifest.json', dict(sample_uid='uid1',
                        artifacts=[dict(relative_path='input/a.pt', content_sha256=payload_hash)]))
        rm_hash = write('pt/root_manifest.json', dict(n_published=1, aidocking_root_build_uid='a1',
                        samples=[dict(sample_uid='uid1', sample_directory='s', sample_manifest_sha256=am_hash)]))
        write('aidocking/root_manifest.json', dict(root_build_uid='a1'))
        write('migration_inventory.json', dict(counts={'RNP': 1}, selected_n=1,
              pt_roots=[dict(pt_root='pt', aidocking_root='aidocking', root_n=1,
                             root_manifest_sha256=rm_hash, indices=[0], selected_uids=['uid1'], family='RNP')]))
        files = sorted(p for p in root.rglob('*') if p.is_file())
        (root / 'FILE_SHA256SUMS').write_text(''.join(
            hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.relative_to(root).as_posix() + '\n'
            for p in files))

    def test_relocated_valid_payload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            self.assertEqual(verify(root)['selected_n'], 1)

    def test_changed_payload_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            (root / 'pt/samples/s/input/a.pt').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'TRANSFER_CONTENT_MISMATCH'):
                verify(root)

    def test_external_path_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.fixture(root)
            with (root / 'FILE_SHA256SUMS').open('a') as f:
                f.write('0' * 64 + '  ../outside\n')
            with self.assertRaisesRegex(ValueError, 'UNSAFE_OR_MISSING_FILE'):
                verify(root)

    def delta_fixture(self, root):
        def write(path, value):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value))
        pt=root/'pt';aid=root/'aid'
        write(aid/'root_manifest.json',dict(root_build_uid='a1'))
        write(pt/'root_manifest.json',dict(n_published=2,aidocking_root=str(aid),
            aidocking_root_build_uid='a1',samples=[dict(sample_uid=u,raw_sample_id=u) for u in ('old','new')]))
        population=root/'population';population.mkdir()
        (population/'selected_rows.jsonl').write_text(''.join(json.dumps(dict(root=str(pt),index=i,
            sample_uid=u,family='RNP'))+'\n' for i,u in enumerate(('old','new'))))
        baseline=root/'baseline.json'
        write(baseline,dict(selected_n=1,pt_roots=[dict(family='RNP',selected_uids=['old'])]))
        return population,baseline

    def test_delta_retains_full_root_and_only_new_index(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);population,baseline=self.delta_fixture(root)
            roots,rows,meta,counts=delta_selection(root,population,baseline)
            self.assertEqual(counts,{'RNP':1})
            self.assertEqual(roots[0]['indices'],[1])
            self.assertEqual(roots[0]['root_n'],2)
            self.assertEqual([r['sample_uid'] for r in rows],['new'])
            self.assertEqual(meta['baseline_rnp_n'],1)

    def test_delta_rejects_baseline_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);population,baseline=self.delta_fixture(root)
            baseline.write_text(json.dumps(dict(selected_n=1,pt_roots=[dict(family='RNP',selected_uids=['missing'])])))
            with self.assertRaisesRegex(ValueError,'DELTA_BASELINE_NOT_UNIQUE_SUBSET'):
                delta_selection(root,population,baseline)

    def test_delta_rejects_changed_uid_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);population,baseline=self.delta_fixture(root)
            p=root/'pt/root_manifest.json';data=json.loads(p.read_text())
            data['samples'][1]['sample_uid']='wrong';p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'DELTA_UID_BINDING_CHANGED'):
                delta_selection(root,population,baseline)

    def test_merge_sources_preserves_old_list_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,baseline=self.delta_fixture(root)
            old=root/'old_sources.json'
            old.write_text(json.dumps(dict(total=1,sources=[dict(family='RNP',root=str(root/'pt'),count=1,indices=[0])])))
            before=old.read_bytes()
            (root/'migration_inventory.json').write_text(json.dumps(dict(selected_n=1,
                delta=dict(baseline_inventory_sha256=digest(baseline),previous_new_selected_n=1),
                pt_roots=[dict(family='RNP',pt_root='pt',indices=[1])])) )
            task=root/'task';task.mkdir()
            result=merge_delta_sources(task,root,old,baseline)
            self.assertEqual(result['total'],2)
            self.assertEqual(result['counts'],{'RNP':2})
            self.assertEqual(old.read_bytes(),before)
            self.assertEqual(merge_delta_sources(task,root,old,baseline),result)

    def test_merge_rejects_duplicate_uid(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);_,baseline=self.delta_fixture(root)
            old=root/'old_sources.json'
            old.write_text(json.dumps(dict(total=1,sources=[dict(family='RNP',root=str(root/'pt'),count=1,indices=[1])])))
            (root/'migration_inventory.json').write_text(json.dumps(dict(selected_n=1,
                delta=dict(baseline_inventory_sha256=digest(baseline),previous_new_selected_n=1),
                pt_roots=[dict(family='RNP',pt_root='pt',indices=[1])])) )
            task=root/'task';task.mkdir()
            with self.assertRaisesRegex(ValueError,'DUPLICATE_SELECTED_PT_ACROSS_TRANSFERS'):
                merge_delta_sources(task,root,old,baseline)


if __name__ == '__main__':
    unittest.main()
