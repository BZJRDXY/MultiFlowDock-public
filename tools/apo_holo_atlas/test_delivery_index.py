"""Verify reference-only delivery accounting and coordinate/label boundaries."""
import json
import tempfile
import unittest
from pathlib import Path

from publish_verified_collection_view import delivery_index


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class DeliveryTests(unittest.TestCase):
    def fixture(self, root):
        raw = root / 'structures/raw.cif.gz'
        raw.parent.mkdir(parents=True)
        raw.write_bytes(b'unchanged raw source fixture')
        baseline = {}
        audit = []
        for i, status in enumerate(('候选待确认', '候选待确认', '明确不符合', '候选待确认')):
            folder = root / 'production/run/batches/ten' / ('relation-' + str(i))
            cid = 'source-request-' + str(i)
            observed = i != 3
            metadata = dict(candidate_id=cid, source='PLINDER', source_record=dict(source_release='fixture-v1',
                holo_entry='fixture-holo', apo_entry='fixture-apo', scope='small_molecule',
                annotation=dict(ligand_ccd_code='FIX'), production_source_reference=dict(source_row_zero_based=i)),
                apo_asset='structures/raw.cif.gz', holo_asset='structures/raw.cif.gz', reasons=['retained-note'],
                coordinate_contract='native observed coordinates')
            write(folder / 'metadata.json', metadata)
            if observed:
                for name in ('apo_protein.cif', 'holo_protein.cif', 'ligand_observed.cif'):
                    (folder / name).write_bytes(b'native observed fixture')
            rec = dict(candidate_id=cid, source='PLINDER', metadata=str((folder/'metadata.json').relative_to(root)),
                original_directory=str(folder.relative_to(root)), coordinate_status='PASS' if observed else 'FAIL',
                collection_status=status, relation_support='SUPPORTED' if observed else 'UNKNOWN',
                site_occupancy_status='OCCUPIED' if i == 2 else 'UNKNOWN', graph_status='graph_pending',
                annotations=['original scientific annotation'], independent_experimental_pair=True)
            baseline[cid] = (rec, 'production/run/original_assessment.json')
            audit.append(dict(candidate_id=cid, coordinate_status=rec['coordinate_status'],
                apo=dict(atoms=int(observed)), holo=dict(atoms=int(observed)), ligand=dict(atoms=int(observed))))
        write(root / 'production/run/batches/ten/coordinate_audit.json', dict(records=audit))
        rec = dict(baseline['source-request-0'][0], collection_status='可收录', site_occupancy_status='SITE_APO_SUPPORTED')
        overlay = {'source-request-0': (rec, 'recovery/verified_assessment.json')}
        return baseline, overlay, raw

    def test_overlays_replace_population_and_unknown_and_missing_assets_remain_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); baseline, overlays, raw = self.fixture(root)
            before = raw.read_bytes()
            out = root / 'releases/frozen'
            result = delivery_index(root, out, baseline, overlays, [], root/'releases/view.json')
            self.assertEqual(result['source_requests'], 4)
            self.assertEqual(result['collection_counts'], {'可收录': 1, '候选待确认': 2, '明确不符合': 1})
            self.assertEqual(raw.read_bytes(), before)
            accepted = json.loads((out/'collectable.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(accepted['latest_verified_assessment_ref'], 'recovery/verified_assessment.json')
            self.assertEqual(accepted['coordinate_assets']['ligand_bound.sdf']['bytes'], 0)
            self.assertEqual(accepted['graph_status'], 'graph_pending')
            candidates = [json.loads(line) for line in (out/'candidates.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual({r['site_occupancy_status'] for r in candidates}, {'UNKNOWN'})
            self.assertEqual([r['coordinate_evidence']['current_triple_files_present'] for r in candidates], [True, False])
            self.assertEqual(result['coordinate_delivery_counts'], {'existing_native_audit_and_assets_supported': 3,
                'coordinate_assets_or_audit_pending': 1})
            with self.assertRaises(FileExistsError):
                delivery_index(root, out, baseline, overlays, [], root/'releases/view.json')

    def test_collectable_cannot_hide_a_missing_observed_asset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); baseline, overlays, _ = self.fixture(root)
            folder = root / overlays['source-request-0'][0]['original_directory']
            (folder/'ligand_observed.cif').unlink()
            with self.assertRaisesRegex(ValueError, 'Collectable relation lacks'):
                delivery_index(root, root/'releases/failed', baseline, overlays, [], root/'releases/view.json')
            self.assertFalse((root/'releases/failed/inventory.json').exists())


if __name__ == '__main__':
    unittest.main()
