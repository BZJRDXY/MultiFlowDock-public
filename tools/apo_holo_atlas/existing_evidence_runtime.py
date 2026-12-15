"""Reuse the previously validated bounded read-only cache for offline recovery."""
import collections
import gzip
import io
from pathlib import Path
import resource
import threading
import gemmi
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import acquire_sources as ac
import extract_pilot as ex
from benchmark_reuse_frozen import FrozenDocument, load


class OfflineRuntime:
    def __init__(self, root, sequence_cache=None, rss_limit_bytes=3 * 1024**3):
        self.root = root
        if rss_limit_bytes not in (3 * 1024**3, 8 * 1024**3):
            raise ValueError('Use the original3GiB or explicitly authorized8GiB worker guard')
        self.rss_limit_bytes = rss_limit_bytes
        self.counts = collections.Counter()
        self.entries = set()
        self.cache = collections.OrderedDict()
        self.weight = 0
        self.maxweight = 384 * 1024**2
        self.table = None
        self.current_versions = None
        self.sequence_maps = collections.OrderedDict()
        local = threading.local()
        original_gzip, original_parse, original_parquet = gzip.open, gemmi.cif.read_string, pq.ParquetFile
        runtime = self

        def offline(url, path, session):
            path = Path(path)
            proof = path.with_name(path.name + '.source.json')
            if not path.is_file() or not proof.is_file():
                raise RuntimeError('OFFLINE_EXISTING_ASSET_MISSING:' + str(path))
            rec = load(proof)
            if rec['url'] != url or rec['bytes'] != path.stat().st_size:
                raise RuntimeError('OFFLINE_ASSET_RECEIPT_MISMATCH:' + str(path))
            runtime.counts['source_cache_receipt_hits'] += 1
            return rec

        ac.download = ex.download = offline

        original_mapping = ex.map_sequence

        self.shared_sequence_cache = None
        if sequence_cache is not None:
            from sequence_map_reuse import SequenceMapReuse
            self.shared_sequence_cache = SequenceMapReuse(sequence_cache, ex, original_mapping)

        def map_sequence(apo_block, apo_rows, holo_block, holo_rows):
            if runtime.shared_sequence_cache is not None:
                return runtime.shared_sequence_cache.map(apo_block, apo_rows, holo_block, holo_rows)
            if runtime.current_versions is None:
                return original_mapping(apo_block, apo_rows, holo_block, holo_rows)
            def instance(row):
                label=row['label_asym_id']
                return label if '.' in label else '1.'+label
            key=(runtime.current_versions,instance(apo_rows[0]),instance(holo_rows[0]))
            runtime.counts['sequence_mapping_requests'] += 1
            if key not in runtime.sequence_maps:
                runtime.sequence_maps[key]=original_mapping(apo_block,apo_rows,holo_block,holo_rows)
                runtime.counts['sequence_mapping_independent_computations'] += 1
                if len(runtime.sequence_maps)>4096:
                    runtime.sequence_maps.popitem(last=False)
                    runtime.counts['sequence_mapping_evictions'] += 1
            else:
                runtime.counts['sequence_mapping_cache_hits'] += 1
                runtime.sequence_maps.move_to_end(key)
            mapping,metadata=runtime.sequence_maps[key]
            return dict(mapping),dict(metadata)

        ex.map_sequence=map_sequence

        def deny(*args, **kwargs):
            runtime.counts['network_attempts_blocked'] += 1
            raise RuntimeError('SOURCE_NETWORK_DISABLED')

        requests.sessions.Session.request = deny

        class RawText:
            def __init__(self, path, kwargs):
                self.path, self.kwargs = Path(path), kwargs
                s = self.path.stat()
                self.key = (str(self.path.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, gemmi.__version__)
                self.text = self.doc = self.stream = None

            def __enter__(self):
                self.previous = getattr(local, 'stream', None)
                local.stream = self
                if self.key in runtime.cache:
                    self.text, self.doc, n = runtime.cache.pop(self.key)
                    runtime.cache[self.key] = (self.text, self.doc, n)
                    runtime.counts['raw_cache_hits'] += 1
                else:
                    self.stream = original_gzip(self.path, 'rt', **self.kwargs)
                    runtime.counts['raw_decompression_misses'] += 1
                return self

            def read(self, *args):
                if args:
                    raise ValueError('Expected complete source read')
                if self.text is None:
                    self.text = self.stream.read()
                return self.text

            def __exit__(self, *args):
                local.stream = self.previous
                if self.stream:
                    self.stream.close()

        def gzip_open(path, mode='rb', **kwargs):
            if str(path).endswith('.cif.gz') and 'structures/raw_mmcif' in str(path):
                if mode != 'rt':
                    raise ValueError('Unexpected source read mode')
                return RawText(path, kwargs)
            return original_gzip(path, mode, **kwargs)

        def parse(text, *args, **kwargs):
            stream = getattr(local, 'stream', None)
            if stream is None:
                return original_parse(text, *args, **kwargs)
            if stream.doc is not None:
                return stream.doc
            runtime.counts['raw_actual_parses'] += 1
            doc = FrozenDocument(original_parse(text, *args, **kwargs))
            stream.doc = doc
            weight = len(text.encode('utf-8')) * 12
            if weight <= runtime.maxweight:
                while runtime.cache and runtime.weight + weight > runtime.maxweight:
                    _, (_, _, old) = runtime.cache.popitem(last=False)
                    runtime.weight -= old
                runtime.cache[stream.key] = (text, doc, weight)
                runtime.weight += weight
            runtime.guard()
            return doc

        class Parquet:
            def __init__(self, path, *args, **kwargs):
                self.path = Path(path)
                self.original = original_parquet(path, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self.original, name)

            def iter_batches(self, *args, **kwargs):
                if self.path.name != 'entry_chains.parquet':
                    yield from self.original.iter_batches(*args, **kwargs)
                    return
                if runtime.table is None:
                    cols = ['entry_pdb_id', 'chain_asym_id', 'chain_uniprot_ids', 'chain_is_ligand_like', 'chain_receptor_type']
                    runtime.table = pa.Table.from_batches(list(self.original.iter_batches(columns=cols, use_threads=False)))
                    runtime.counts['chain_table_physical_scans'] += 1
                    runtime.counts['chain_table_rows_scanned'] += runtime.table.num_rows
                    runtime.guard()
                t = runtime.table.filter(pc.is_in(runtime.table['entry_pdb_id'], value_set=pa.array(sorted(runtime.entries))))
                cols = kwargs.get('columns') or t.column_names
                yield from t.select(cols).to_batches(max_chunksize=kwargs.get('batch_size', 65536))

        gzip.open, gemmi.cif.read_string, pq.ParquetFile = gzip_open, parse, Parquet

    def guard(self):
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > self.rss_limit_bytes:
            raise MemoryError('Offline recovery exceeded'+str(self.rss_limit_bytes//1024**3)+'GiB RSS')
