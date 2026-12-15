"""Run one bounded B/R/R/B comparison without any production continuation."""
import argparse,datetime,hashlib,json,os,pathlib,subprocess,sys,time
from acquire_sources import publish_json,source_lock,stamp

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--work',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();r,w,out=a.root,a.work,a.output
 code=pathlib.Path(__file__).resolve().parent;marker=r/'production/first4000_20261013_0230/continuation_control/stop_after_current_batch.requested';assert marker.exists();out.mkdir(exist_ok=False)
 with source_lock(out/'comparison.lock'):
  publish_json(out/'execution_config.json',dict(started_at=stamp(),pid=os.getpid(),code=str(code),root=str(r),frozen_selection=str(w/'selection.json'),order=['baseline','reuse','reuse','baseline'],single_worker=True,network_disabled=True,production_stop_marker=str(marker),recipe_files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in code.glob('*.py')}))
  for i,mode in enumerate(('baseline','reuse','reuse','baseline')):
   assert marker.exists();trial=out/f'{i+1:02d}_{mode}';cmd=[sys.executable,'-u',str(code/'benchmark_reuse_frozen.py'),'--root',str(r),'--work',str(w),'--output',str(trial),'--mode',mode]
   with (out/f'{i+1:02d}_{mode}.log').open('xb') as log:
    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=code);publish_json(out/'status.json',dict(updated_at=stamp(),state='RUNNING_TRIAL',ordinal=i+1,mode=mode,pid=child.pid,command=cmd));rc=child.wait()
   if rc:publish_json(out/'status.json',dict(updated_at=stamp(),state='TRIAL_FAILED',ordinal=i+1,mode=mode,exit_code=rc));raise RuntimeError(f'{mode} trial {i+1} failed; preserve outputs and diagnose')
  publish_json(out/'status.json',dict(updated_at=stamp(),state='FOUR_TRIALS_COMPLETE_PENDING_SEMANTIC_COMPARISON',production_stop_marker_preserved=marker.exists()))

if __name__=='__main__':main()
