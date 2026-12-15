"""Optional cross-stage cache of the pure deposited-sequence alignment only.

No identity, chain choice, assembly, contact, occupancy or collection decision is
cached here. Each caller must retain those exact per-relation validations.
"""
import collections
import hashlib
import inspect
import json
from pathlib import Path
import gemmi


class SequenceMapReuse:
    def __init__(self, path, extract_module, original_mapping, max_entries=None):
        self.path = Path(path) if path is not None else None
        if max_entries is not None and not 1<=max_entries<=65536:
            raise ValueError('Bounded sequence cache must have1..65536 entries')
        self.max_entries=max_entries
        self.ex = extract_module
        self.compute = original_mapping
        self.counts = collections.Counter()
        self.algorithm = hashlib.sha256((gemmi.__version__ + inspect.getsource(original_mapping) + inspect.getsource(extract_module.full_sequence)).encode()).hexdigest()
        self.entries = collections.OrderedDict()
        if self.path is not None and self.path.exists():
            data = json.loads(self.path.read_text())
            if data['algorithm'] != self.algorithm:
                raise ValueError('Sequence cache algorithm/version mismatch')
            self.entries = collections.OrderedDict(data['entries'])
            while self.max_entries is not None and len(self.entries)>self.max_entries:
                self.entries.popitem(last=False)

    def map(self, ab, ar, hb, hr):
        # This is precisely the complete input used by extract.map_sequence;
        # missing/microheterogeneous entities still raise before lookup.
        aa, hh = self.ex.full_sequence(ab, ar), self.ex.full_sequence(hb, hr)
        payload = json.dumps([aa, hh], separators=(',', ':'))
        key = hashlib.sha256(payload.encode()).hexdigest()
        self.counts['requests'] += 1
        if key in self.entries:
            value = self.entries[key]
            if value['input'] != payload:
                raise ValueError('Sequence cache collision/corruption')
            self.counts['hits'] += 1
            self.entries.move_to_end(key)
        else:
            mp, meta = self.compute(ab, ar, hb, hr)
            value = dict(input=payload, mapping=mp, metadata=meta)
            self.entries[key] = value
            self.counts['computations'] += 1
            if self.max_entries is not None and len(self.entries)>self.max_entries:
                self.entries.popitem(last=False)
                self.counts['evictions']+=1
        # Current mapping and metadata values are scalar; detach both dictionaries.
        return dict(value['mapping']), dict(value['metadata'])

    def save(self):
        if self.path is None:
            return
        temporary = self.path.with_name(self.path.name + '.pending')
        with temporary.open('x') as f:
            json.dump(dict(algorithm=self.algorithm, entries=self.entries), f, separators=(',', ':'))
        temporary.replace(self.path)
