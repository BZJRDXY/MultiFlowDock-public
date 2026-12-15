"""One-shot qualification then fixed10 training, no retries or budget reset."""
import argparse,json,os,subprocess,sys,time,hashlib
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--recipe',type=Path,required=True);a=p.parse_args()
    recipe=json.loads(a.recipe.read_text());root=Path(recipe['output']).parent
    root.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parents[1]
    def put(name,value):
        (root/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    tracked=[source/'multiflowdock/models/static_dp53.py',source/'multiflowdock/train/static_dp53.py',
             source/'scripts/train_static_dp53.py',Path(__file__)]
    if recipe.get('instance_conditioned',False):
        tracked += [source/'multiflowdock/models/static_dp53_conditional.py',
                    source/'multiflowdock/train/static_dp53_conditional.py',
                    source/'multiflowdock/train/static_dp53_conditional_data.py',
                    source/'tools/check_dp53_course_gpu2.py',source/'multiflowdock/train/static_sc53_loss.py']
    if recipe.get('pocket_first_v2',False):
        tracked += [source/'multiflowdock/models/static_dp53_pocket_v2.py',
                    source/'multiflowdock/train/static_dp53_pocket_v2.py']
    if recipe.get('full_residue',False):
        tracked += [source/'multiflowdock/models/static_full_residue.py',
                    source/'multiflowdock/train/static_full_residue.py',source/'tools/check_fr50_gpu2.py']
    if recipe.get('retained_instance',False):
        tracked += [source/'multiflowdock/models/static_retained_instance.py',
                    source/'multiflowdock/train/static_retained_instance.py',
                    source/'multiflowdock/models/static_local_pairformer.py',
                    source/'multiflowdock/models/static_apo_ligand_prior_trunk.py']
    if recipe.get('without_center',False):
        tracked += [source/'multiflowdock/train/static_retained_no_center.py']
    if 'instance_reference_policies' in recipe:
        tracked += [source/'multiflowdock/train'/name for name in ('static_instance_references.py',
            'static_instance_policy.py','static_instance_reference_data.py','static_retained_multi_reference.py')]
    put('launch.json',dict(pid=os.getpid(),source=str(source),recipe=recipe,
        source_files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in tracked},started_unix=time.time()))
    path=root/'effective_recipe.json';path.write_text(json.dumps(recipe,indent=2))
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             CUBLAS_WORKSPACE_CONFIG=':4096:8')
    qualification=([sys.executable,'-u',str(source/'tools/check_fr50_gpu2.py'),'--output',str(root/'qualification'),
                   '--recipe',str(path)] if recipe.get('full_residue',False) else
                   [sys.executable,'-u',str(source/'tools/check_dp53_course_gpu2.py'),'--recipe',str(path)])
    for stage,command in [('qualification',qualification),
                          ('training',[sys.executable,'-u',str(source/'scripts/train_static_dp53.py'),'--recipe',str(path),'--device','gpu2'])]:
        put('controller_state.json',dict(status='RUNNING',stage=stage))
        with (root/(stage+'.log')).open('w') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            put('controller_state.json',dict(status='RUNNING',stage=stage,child_pid=child.pid))
            rc=child.wait()
        if rc:
            put('controller_failure.json',dict(stage=stage,returncode=rc));return rc
        if stage=='qualification':
            receipt=json.loads((root/'qualification/completion.json').read_text())
            recipe['prior_seconds']=recipe.get('prior_seconds',0.)+receipt['elapsed_seconds']
            path.write_text(json.dumps(recipe,indent=2))
    put('controller_completion.json',dict(status='EXITED',returncode=0))
    return 0


if __name__=='__main__':sys.exit(main())
