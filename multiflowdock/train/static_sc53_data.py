"""Frozen UID/build lookup and strict INPUT/TARGET separation, one UID per call."""
from pathlib import Path
import json
import torch
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
import dataclasses

from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.collate import collate_strict_pt_v2


class FrozenSC53Data:
    def __init__(self,rows,device,cfg,workers=12):
        self.rows,self.device,self.cfg=rows,device,cfg
        self.roots={}
        self._lock=RLock()
        self._executor=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='sc53-data')
        self._inputs={};self._targets={};self._staged={}
        self._stream=torch.cuda.Stream(device=device) if device.type=='cuda' else None

    def _pin(self,value):
        if torch.is_tensor(value):return value.pin_memory() if self.device.type=='cuda' and value.numel() else value
        if isinstance(value,dict):return {k:self._pin(v) for k,v in value.items()}
        if isinstance(value,list):return [self._pin(v) for v in value]
        if isinstance(value,tuple):return tuple(self._pin(v) for v in value)
        return value

    def _move(self,value):
        if torch.is_tensor(value):return value.to(self.device,non_blocking=True)
        if isinstance(value,dict):return {k:self._move(v) for k,v in value.items()}
        if isinstance(value,list):return [self._move(v) for v in value]
        if isinstance(value,tuple):return tuple(self._move(v) for v in value)
        return value

    def _record(self,value,stream):
        if torch.is_tensor(value) and value.device.type=='cuda':value.record_stream(stream)
        elif isinstance(value,dict):
            for v in value.values():self._record(v,stream)
        elif isinstance(value,(tuple,list)):
            for v in value:self._record(v,stream)

    def _prepare(self,index,target=False):
        from evaluate_static_gate12_u8_decision import prepare_batch
        from evaluate_static_trunk_dynamic_init import frozen_item
        row=self.rows[index]
        with self._lock:
            loaders=self._loaders(row)
        sample=loaders[1 if target else 0].load_index(row['input_index'])
        legacy=prepare_batch(frozen_item(sample),torch.device('cpu'))
        legacy=type(legacy)(**self._pin(legacy.__dict__))
        if not target:return sample,legacy
        packed=collate_strict_pt_v2([sample])
        if packed.targets is None:raise ValueError('SC53_TARGETS_UNAVAILABLE:'+row['id'])
        return legacy,self._pin(packed.inputs),self._pin(packed.targets)

    def _future(self,index,target=False):
        with self._lock:
            cache=self._targets if target else self._inputs
            if index not in cache:cache[index]=self._executor.submit(self._prepare,index,target)
            return cache[index]

    def prefetch_inputs(self,indices):
        # Only INPUT_ONLY artifacts are opened by prefetch. TARGET stays loss-only.
        for index in indices:self._future(index)

    def stage_next_input(self,index):
        if self._stream is None or index in self._staged:return
        _,cpu=self._future(index).result()
        with torch.cuda.stream(self._stream):
            self._staged[index]=type(cpu)(**self._move(cpu.__dict__))

    def _loaders(self,row):
        root=str(row['root'])
        if root not in self.roots:
            manifest=json.loads((Path(root)/'root_manifest.json').read_text())
            self.roots[root]=(manifest,StrictPTV2Loader(root,profile='input_only'),
                              StrictPTV2Loader(root,profile=manifest['profile']))
        manifest,inputs,targets=self.roots[root]
        published=manifest['samples'][row['input_index']]
        if published['sample_uid']!=row['UID'] or published['build_uid']!=row['build_uid']:
            raise ValueError('SC53_FROZEN_UID_OR_BUILD_CHANGED:'+row['id'])
        return inputs,targets

    def forward_inputs(self,index):
        from evaluate_static_gate12_u8_decision import prepare_batch,static_kwargs
        from evaluate_static_trunk_dynamic_init import frozen_item
        from .static_sc53_runtime import topology_kwargs
        sample,cpu=self._future(index).result()
        if self._stream is not None:
            self.stage_next_input(index)
            stream=torch.cuda.current_stream(self.device);stream.wait_stream(self._stream)
            legacy=self._staged.pop(index)
            self._record(legacy.__dict__,stream)
        else:legacy=type(cpu)(**self._move(cpu.__dict__))
        kwargs=static_kwargs(legacy,self.device,self.cfg)
        return kwargs,topology_kwargs(sample.inputs,kwargs)

    def loss_inputs(self,index):
        from evaluate_static_gate12_u8_decision import prepare_batch
        from evaluate_static_trunk_dynamic_init import frozen_item
        legacy,inputs,targets=self._future(index,target=True).result()
        return type(legacy)(**self._move(legacy.__dict__)),self._move(inputs),self._move(targets)
