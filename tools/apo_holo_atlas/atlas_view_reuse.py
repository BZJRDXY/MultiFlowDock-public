"""Bounded exact views of the existing immutable raw-block cache.

No ASU/assembly equivalence, chain renaming, coordinate approximation or new
scientific policy. Keys use the actual frozen block object, requested assembly
and complete requested-chain list in one worker's fixed recipe.
"""
from collections import Counter, OrderedDict
import copy
import weakref


class ImmutableViewReuse:
    def __init__(self, original, maxweight=96*2**20):
        self.original=original
        self.maxweight=maxweight
        self.weight=0
        self.cache=OrderedDict()
        self.counts=Counter()

    def __call__(self, block, assembly_id, requested=None):
        self.counts['view_requests']+=1
        # Gemmi mutable blocks or unknown wrappers never participate. The
        # already validated OfflineRuntime FrozenBlock exposes read-only data.
        if type(block).__name__!='FrozenBlock':
            self.counts['unfrozen_bypass']+=1
            return self.original(block,assembly_id,requested)
        key=(id(block),str(assembly_id),None if requested is None else tuple(sorted(requested)))
        old=self.cache.pop(key,None)
        if old is not None:
            ref,result,weight=old
            if ref() is block:
                self.cache[key]=old
                self.counts['exact_view_hits']+=1
                # Callers may mutate their own rows; no mutation reaches the
                # stored native view or the frozen raw source object.
                return copy.deepcopy(result)
            self.weight-=weight
        result=self.original(block,assembly_id,requested)
        self.counts['distinct_view_builds']+=1
        # Deliberately conservative per-row weight avoids serializing a huge
        # view just to estimate its cache weight. Oversize input is computed
        # by the original function but never retained by this extra cache.
        chains,metadata=result
        weight=sum(len(v) for v in chains.values())*4096+len(metadata.get('operators',{}))*4096
        if weight>self.maxweight:
            self.counts['oversize_view_bypass']+=1
            return result
        for oldkey,(ref,payload,n) in list(self.cache.items()):
            if ref() is None:
                del self.cache[oldkey]
                self.weight-=n
        while self.cache and self.weight+weight>self.maxweight:
            _,(_,_,n)=self.cache.popitem(last=False)
            self.weight-=n
            self.counts['view_evictions']+=1
        self.cache[key]=(weakref.ref(block),copy.deepcopy(result),weight)
        self.weight+=weight
        self.counts['max_accounted_view_weight_bytes']=max(self.counts['max_accounted_view_weight_bytes'],self.weight)
        return result
