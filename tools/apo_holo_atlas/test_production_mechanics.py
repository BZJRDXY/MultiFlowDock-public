"""Verify shared download and exact-byte view reuse without formal data mutation."""
import concurrent.futures
import http.server
import tempfile
import threading
import unittest
import os
import time
from unittest.mock import patch
from pathlib import Path

import gemmi
import requests

import extract_pilot
from acquire_sources import download

TEST_ROOT = Path(os.environ['ATLAS_TEST_DIR'])
TEST_ROOT.mkdir(parents=True, exist_ok=True)


class ProductionMechanics(unittest.TestCase):
    def test_two_callers_get_one_http_download(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            calls = 0
            def do_GET(self):
                Handler.calls += 1
                data = b'Atlas engineering fixture; not biological source data\n'
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('ETag', '"fixture1"')
                self.end_headers()
                self.wfile.write(data)
            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
                target = Path(temporary) / 'fixture.bin'
                url = f'http://127.0.0.1:{server.server_port}/fixture.bin'
                def acquire(_):
                    with requests.Session() as session:
                        return download(url, target, session)
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    receipts = list(pool.map(acquire, range(8)))
                self.assertEqual(Handler.calls, 1)
                self.assertEqual(receipts[0]['sha256'], receipts[1]['sha256'])
        finally:
            server.shutdown()
            server.server_close()

    def test_network_slots_bound_distinct_downloads(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            active = peak = calls = 0
            lock = threading.Lock()
            def do_GET(self):
                with Handler.lock:
                    Handler.active += 1
                    Handler.calls += 1
                    Handler.peak = max(Handler.peak, Handler.active)
                time.sleep(0.15)
                data = b'network slot fixture\n'
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                with Handler.lock:
                    Handler.active -= 1
            def log_message(self, *args):
                pass
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
                root = Path(temporary)
                with patch.dict(os.environ, ATLAS_NETWORK_SLOT_DIR=str(root/'slots'), ATLAS_NETWORK_SLOTS='2'):
                    def acquire(index):
                        with requests.Session() as session:
                            return download(f'http://127.0.0.1:{server.server_port}/{index}', root/f'{index}.bin', session)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                        list(pool.map(acquire, range(8)))
                self.assertEqual(Handler.calls, 8)
                self.assertEqual(Handler.peak, 2)
        finally:
            server.shutdown()
            server.server_close()

    def test_identical_cif_is_one_inode(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root = Path(temporary)
            original_pool = extract_pilot.VIEW_POOL
            extract_pilot.VIEW_POOL = root / 'pool'
            row = dict(group_PDB='ATOM', id='1', type_symbol='C', label_atom_id='CA', label_alt_id='',
                label_comp_id='ALA', label_asym_id='1.A', label_entity_id='1', label_seq_id='1',
                auth_seq_id='1', auth_asym_id='1.A', pdbx_PDB_ins_code='',
                Cartn_x='1.000', Cartn_y='2.000', Cartn_z='3.000', occupancy='1.0',
                B_iso_or_equiv='10.0', pdbx_PDB_model_num='1')
            try:
                block = gemmi.cif.Document().add_new_block('fixture')
                extract_pilot.write_cif([row], block, root / 'first.cif')
                extract_pilot.write_cif([row], block, root / 'second.cif')
                self.assertEqual((root / 'first.cif').stat().st_ino, (root / 'second.cif').stat().st_ino)
                self.assertEqual(len(list((root / 'pool').rglob('*.cif'))), 1)
            finally:
                extract_pilot.VIEW_POOL = original_pool


if __name__ == '__main__':
    unittest.main()
