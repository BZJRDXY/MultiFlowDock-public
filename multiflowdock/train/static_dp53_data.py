"""Bounded caches for DP53; historical SC53 behavior remains unchanged."""
from collections import OrderedDict
from .static_sc53_data import FrozenSC53Data


class BoundedDP53Data(FrozenSC53Data):
    def __init__(self, *args, cache_entries=2, **kwargs):
        super().__init__(*args, **kwargs)
        if cache_entries < 1:
            raise ValueError('DP53_CACHE_ENTRIES_MUST_BE_POSITIVE')
        self.cache_entries = cache_entries
        self._inputs = OrderedDict()
        self._targets = OrderedDict()

    def _future(self, index, target=False):
        cache = self._targets if target else self._inputs
        with self._lock:
            if index in cache:
                cache.move_to_end(index)
                return cache[index]
            oldest = next(iter(cache)) if len(cache) >= self.cache_entries else None
            future = cache[oldest] if oldest is not None else None
        # Await outside the lock: _prepare also needs it. Backpressure bounds
        # queued work as well as retained results. Calls are from the main thread.
        if future is not None:
            future.result()
            with self._lock:
                del cache[oldest]
        with self._lock:
            cache[index] = self._executor.submit(self._prepare, index, target)
            return cache[index]
