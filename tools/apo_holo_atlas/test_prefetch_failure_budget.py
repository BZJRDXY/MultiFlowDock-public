"""Ensure eager-prefetch failure is not retried per extraction alias."""
import hashlib
import http.server
import json
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

import acquire_sources
from acquire_sources import download, publish_json


class BudgetTests(unittest.TestCase):
    def test_partial_preserved_budget_shared_and_completed_cache_wins(self):
        root=Path(os.environ['ATLAS_TEST_DIR'])/'failure_budget_fixture'
        root.mkdir(parents=True,exist_ok=False)
        payload=b'F'*(3<<20)
        class Handler(http.server.BaseHTTPRequestHandler):
            calls=0
            def do_GET(self):
                Handler.calls+=1
                offset=int(self.headers.get('Range','bytes=0-').split('=')[1].split('-')[0])
                self.send_response(206 if offset else 200)
                self.send_header('Content-Length',str(len(payload)-offset))
                self.send_header('ETag','"fixture-stable"')
                if offset:self.send_header('Content-Range',f'bytes {offset}-{len(payload)-1}/{len(payload)}')
                self.end_headers()
                self.wfile.write(payload[offset:offset+(2<<20)] if not offset else b'F'*16384)
                self.wfile.flush();self.close_connection=True
            def log_message(self,*unused):pass
        server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        path=root/'fixture.bin';url=f'http://127.0.0.1:{server.server_port}/fixture.bin'
        try:
            with requests.Session() as session,patch.object(acquire_sources.time,'sleep',lambda _:None):
                with self.assertRaises(RuntimeError):download(url,path,session)
                partial=path.with_name(path.name+'.partial')
                before=partial.read_bytes()
                self.assertEqual(len(before),2<<20)
                for _ in range(3):
                    with self.assertRaises(RuntimeError):download(url,path,session)
                self.assertEqual(Handler.calls,4)
                self.assertEqual(partial.read_bytes(),before)
                self.assertFalse(path.exists())
                info=json.loads(path.with_name(path.name+'.partial.source.json').read_text())
                self.assertEqual(info['etag'],'"fixture-stable"')
                # A separately completed valid cache must win over process-local
                # exhaustion, exactly as another asset writer can finish it.
                path.write_bytes(payload)
                publish_json(path.with_name(path.name+'.source.json'),dict(url=url,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
                receipt=download(url,path,session)
                self.assertEqual(receipt['bytes'],len(payload))
                self.assertEqual(Handler.calls,4)
        finally:
            server.shutdown();server.server_close()


if __name__=='__main__':unittest.main()
