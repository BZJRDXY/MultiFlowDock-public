"""Instrument frozen Atlas pipeline; only raw parsing and chain-index reuse vary."""
import argparse,collections,copy,csv,functools,gzip,io,json,os,pathlib,resource,sys,threading,time
import gemmi
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
import acquire_sources as ac
import extract_pilot as ex
import audit_pilot as au
import review_pilot_relations as rv

def dump(p,x):ac.publish_json(p,x)
def load(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
def io_state():return {k:int(v) for k,v in (s.split(':') for s in pathlib.Path('/proc/self/io').read_text().splitlines())}

class FrozenTable:
 def __init__(self,t):self.tags=tuple(str(x) for x in t.tags);self.values=tuple(tuple(str(v) for v in row) for row in t)
 def __iter__(self):return iter(self.values)
 def __len__(self):return len(self.values)

class FrozenBlock:
 """Expose only detached categories and immutable tables, never a mutable block."""
 def __init__(self,b):self.__block=b;self.__atom_table=None
 def get_mmcif_category(self,k):return copy.deepcopy(self.__block.get_mmcif_category(k))
 def find_mmcif_category(self,k):
  if k=='_atom_site.':
   if self.__atom_table is None:self.__atom_table=FrozenTable(self.__block.find_mmcif_category(k))
   return self.__atom_table
  return FrozenTable(self.__block.find_mmcif_category(k))
 def find(self,keys):return tuple(tuple(str(x) for x in row) for row in self.__block.find(keys))

class FrozenDocument:
 def __init__(self,d):self.b=FrozenBlock(d.sole_block())
 def sole_block(self):return self.b

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--mode',choices=['baseline','reuse'],required=True);a=p.parse_args();r,w,out=a.root,a.work,a.output
 if out.exists():raise FileExistsError(out)
 out.mkdir();selection=load(w/'selection.json')['records'];manifests=load(w/'manifests.json')['manifests'];shared=a.mode=='reuse';counts=collections.Counter();seconds=collections.Counter();per=collections.defaultdict(collections.Counter);local=threading.local();current={'stage':'setup','cid':'__stage__'};start=time.monotonic();u0=resource.getrusage(resource.RUSAGE_SELF);io0=io_state();rawcache=collections.OrderedDict();cacheweight=0;maxweight=384*1024**2;tablecache=None;absent={}
 allentries={load(r/x['metadata_ref'])['source_record'][role+'_entry'] for x in selection for role in ('holo','apo')}
 def tick(name,n=1):counts[name]+=n;per[current['cid']][name]+=n
 def memory_guard():
  if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>3*1024**3:raise MemoryError('Bounded diagnostic exceeded3GiB RSS')
 originalgzip=gzip.open;originalparse=gemmi.cif.read_string;originalread=gemmi.cif.read;originalparquet=pq.ParquetFile
 def asset_key(path):
  f=pathlib.Path(path).resolve();s=f.stat();return (str(f),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,gemmi.__version__)
 class CountingFile:
  def __init__(self,f):self.f=f
  def read(self,*args):
   b=self.f.read(*args);tick('compressed_source_bytes_returned',len(b));return b
  def __getattr__(self,n):return getattr(self.f,n)
 class RawText:
  def __init__(self,path,mode,kwargs):self.path=path;self.key=asset_key(path);self.kwargs=kwargs;self.stream=None;self.backing=None;self.text=None;self.doc=None
  def __enter__(self):
   tick('raw_gzip_logical_opens');self.previous=getattr(local,'stream',None);local.stream=self
   if shared and self.key in rawcache:
    tick('raw_parse_cache_hits');self.text,self.doc,weight=rawcache.pop(self.key);rawcache[self.key]=(self.text,self.doc,weight)
   else:
    tick('raw_decompression_misses');self.backing=open(self.path,'rb');binary=gzip.GzipFile(fileobj=CountingFile(self.backing),mode='rb');self.stream=io.TextIOWrapper(binary,encoding=self.kwargs.get('encoding','utf-8'))
   return self
  def read(self,*args):
   if args:raise ValueError('Frozen input contract expects complete raw CIF read')
   if self.text is None:self.text=self.stream.read();tick('uncompressed_source_bytes_returned',len(self.text.encode('utf-8')))
   return self.text
  def __exit__(self,*args):
   local.stream=self.previous
   if self.stream:self.stream.close()
   if self.backing:self.backing.close()
 def gzip_open(path,mode='rb',**kwargs):
  if str(path).endswith('.cif.gz') and 'structures/raw_mmcif' in str(path):
   if mode!='rt':raise ValueError('Unexpected raw-source access mode')
   return RawText(path,mode,kwargs)
  return originalgzip(path,mode,**kwargs)
 def parse(text,*args,**kwargs):
  nonlocal cacheweight
  stream=getattr(local,'stream',None)
  if stream is None:return originalparse(text,*args,**kwargs)
  tick('raw_parse_logical_calls')
  if stream.doc is not None:return stream.doc
  t=time.monotonic();doc=originalparse(text,*args,**kwargs);seconds['actual_raw_parse']+=time.monotonic()-t;tick('raw_parse_actual_calls')
  if not shared:return doc
  # Read-only API prevents transform/filter mutation of a cached source object.
  stream.doc=FrozenDocument(doc);weight=len(text.encode('utf-8'))*12
  if weight<=maxweight:
   while rawcache and cacheweight+weight>maxweight:
    _,(_,_,old)=rawcache.popitem(last=False);cacheweight-=old;tick('raw_cache_evictions')
   rawcache[stream.key]=(text,stream.doc,weight);cacheweight+=weight
   counts['raw_cache_max_accounted_weight_bytes']=max(counts['raw_cache_max_accounted_weight_bytes'],cacheweight)
  else:tick('raw_cache_oversize_bypass')
  memory_guard();return stream.doc
 def read(path,*args,**kwargs):
  tick('nonraw_cif_file_parses');tick('nonraw_cif_file_bytes',pathlib.Path(path).stat().st_size);t=time.monotonic();v=originalread(path,*args,**kwargs);seconds['nonraw_cif_file_parse']+=time.monotonic()-t;return v
 gzip.open=gzip_open;gemmi.cif.read_string=parse;gemmi.cif.read=read
 # No download, no acquisition-lock mutation, no touching a source asset. The
 # successful cache validation is the same URL/length receipt test as production.
 def offline(url,path,session):
  path=pathlib.Path(path);tick('asset_acquire_logical_calls');receipt=path.with_name(path.name+'.source.json')
  if not path.is_file():
   tick('absent_asset_logical_calls');absent[str(path)]=dict(url=url,status='existing_asset_missing_no_network');raise RuntimeError('OFFLINE_EXISTING_ASSET_MISSING:'+str(path))
  if not receipt.is_file():raise RuntimeError('Existing asset has no acquisition receipt:'+str(path))
  record=load(receipt)
  if record['url']!=url or path.stat().st_size!=record['bytes']:raise RuntimeError('Existing asset/source mismatch:'+str(path))
  tick('asset_disk_cache_hits');return record
 ac.download=ex.download=offline
 def deny_network(*args,**kwargs):raise RuntimeError('NETWORK_DISABLED_FOR_EXISTING_ASSET_ENGINEERING_TEST')
 requests.sessions.Session.request=deny_network
 class Parquet:
  def __init__(self,path,*args,**kwargs):self.path=pathlib.Path(path);self.original=originalparquet(path,*args,**kwargs)
  def __getattr__(self,n):return getattr(self.original,n)
  def iter_batches(self,*args,**kwargs):
   nonlocal tablecache
   if self.path.name!='entry_chains.parquet':yield from self.original.iter_batches(*args,**kwargs);return
   tick('chain_table_scan_requests');columns=kwargs.get('columns');t=time.monotonic()
   if shared:
    if tablecache is None:
     tick('chain_table_physical_scans');batches=[];fields=['entry_pdb_id','chain_asym_id','chain_uniprot_ids','chain_is_ligand_like','chain_receptor_type'];fields=[f for f in fields if f in self.original.schema_arrow.names]
     for b in self.original.iter_batches(columns=fields,use_threads=False,batch_size=65536):
      tick('chain_table_rows_scanned',b.num_rows);batches.append(b.filter(pc.is_in(b.column('entry_pdb_id'),value_set=pa.array(sorted(allentries)))))
     tablecache=pa.Table.from_batches(batches);counts['chain_index_retained_rows']=tablecache.num_rows
    else:tick('chain_index_hits')
    columns=[c for c in columns if c in tablecache.column_names] if columns else tablecache.column_names
    for b in tablecache.select(columns).to_batches(max_chunksize=kwargs.get('batch_size',65536)):tick('chain_rows_returned_to_frozen_code',b.num_rows);yield b
   else:
    tick('chain_table_physical_scans')
    for b in self.original.iter_batches(*args,**kwargs):tick('chain_table_rows_scanned',b.num_rows);tick('chain_rows_returned_to_frozen_code',b.num_rows);yield b
   seconds['chain_table_scan_inclusive']+=time.monotonic()-t
 pq.ParquetFile=Parquet
 def instrument(module,name):
  f=getattr(module,name);label=module.__name__+'.'+name
  @functools.wraps(f)
  def prof(*args,**kwargs):
   old=current['cid']
   if name in ('extract','prepare_ahoj') and args:current['cid']=args[0]['candidate_id']
   elif name=='check_view':current['cid']=args[2]['candidate_id']
   elif name in ('coordinate_site','occupancy_proof'):current['cid']=args[1]['candidate_id']
   tick(label+'.calls');t=time.monotonic()
   try:return f(*args,**kwargs)
   finally:
    delta=time.monotonic()-t;seconds[label]+=delta;per[current['cid']][label+'.wall_seconds']+=delta;current['cid']=old
  setattr(module,name,prof)
 for mod,names in [(ex,('source_block','prepare_ahoj','assembly','conformer','map_sequence','ligand_sdf','extract','write_cif')),(au,('check_view',)),(rv,('coordinate_site','occupancy_proof'))]:
  for name in names:instrument(mod,name)
 def invoke(module,args,stage):
  current['stage']=stage;current['cid']='__stage__';sys.argv=[module.__file__]+args;t=time.monotonic();module.main();seconds['stage_'+stage]+=time.monotonic()-t;memory_guard()
 excluded=[];batchreports=[]
 selected={x['candidate_id']:x for x in selection}
 for ordinal,manifest in enumerate(manifests):
  records=load(manifest)['candidates'];ready=[]
  for rec in records:
   frozen=selected[rec['candidate_id']]
   if not frozen['native']:
    m=load(r/frozen['metadata_ref']);excluded.append(dict(candidate_id=rec['candidate_id'],original_error=m.get('error'),original_status=m['status'],source_record=m['source_record'],mode='existing failure receipt only; no new acquisition or success inference'));continue
   ready.append(rec)
  if not ready:continue
  # Only the 70 available native rows execute; the eight preselected failure
  # rows retain exact existing failures separately, identically in both arms.
  mf=out/f'manifest-{ordinal:03d}.json';dump(mf,dict(candidates=ready));batch=out/f'batch-{ordinal:03d}';t=time.monotonic()
  invoke(ex,['--root',str(r),'--manifest',str(mf),'--output-dir',str(batch),'--prefetch-workers','2'],'extract')
  au.raw.cache_clear();invoke(au,['--root',str(r),'--pilot',str(batch),'--output',str(batch/'coordinate_audit.json')],'audit');ci=au.raw.cache_info();counts['original_audit_LRU_hits']+=ci.hits;counts['original_audit_LRU_misses']+=ci.misses
  rv.raw_block.cache_clear();invoke(rv,['--root',str(r),'--pilot',str(batch),'--baseline',str(batch),'--output',str(batch/'collection_assessment')],'assess');ci=rv.raw_block.cache_info();counts['original_assess_LRU_hits']+=ci.hits;counts['original_assess_LRU_misses']+=ci.misses
  assessment=load(batch/'collection_assessment/assessment.json');batchreports.append(dict(batch=ordinal,requests=len(ready),wall_seconds=time.monotonic()-t,collection_counts=assessment['collection_counts']))
  dump(out/'progress.json',dict(completed_batches=len(batchreports),requests=sum(b['requests'] for b in batchreports),updated_at=ac.stamp(),counts=dict(counts),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
 dump(out/'existing_failures.json',dict(records=excluded));u=resource.getrusage(resource.RUSAGE_SELF);io1=io_state();wall=time.monotonic()-start
 dump(out/'metrics.json',dict(completed_at=ac.stamp(),mode=a.mode,wall_seconds=wall,cpu_seconds=u.ru_utime+u.ru_stime-u0.ru_utime-u0.ru_stime,peak_rss_bytes=u.ru_maxrss*1024,io_delta={k:io1[k]-io0[k] for k in io0},counts=dict(counts),function_wall_inclusive=dict(seconds),per_relation={k:dict(v) for k,v in per.items()},batches=batchreports,requests=len(selection),executed_native_requests=sum(b['requests'] for b in batchreports),existing_failure_receipts_preserved=len(excluded),network_requests=0,worker_count=1,prefetch_workers=2,cache_weight_limit_bytes=maxweight,scope='Same frozen eight microbatch order, single CPU worker/BLAS1, same protocol. Baseline resets original stage-local LRU caches; reuse adds read-only version/stat/Gemmi-keyed parsing across stages/microbatches and Arrow chain metadata subset index. Physical OS cache not flushed. Compressed bytes are actual backing read returns; /proc read_bytes is physical device IO; function times are inclusive, not additive. Index build cost included.'))
 print(json.dumps(dict(mode=a.mode,wall_seconds=wall,counts=dict(counts)),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
