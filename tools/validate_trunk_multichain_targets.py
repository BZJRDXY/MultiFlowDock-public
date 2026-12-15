"""CPU admission for every frozen UID, reporting failures without excluding."""
import argparse,json,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    import torch
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.train.static_dp53 import build_pocket_targets
    torch.set_num_threads(1)
    rows=json.loads((a.root/'population.json').read_text())['training'];loaders={};lock=Lock()
    def one(row):
        try:
            with lock:
                if row['root'] not in loaders:
                    profile=json.loads((Path(row['root'])/'root_manifest.json').read_text())['profile']
                    loaders[row['root']]=StrictPTV2Loader(row['root'],profile=profile)
                loader=loaders[row['root']]
            s=loader.load_index(row['input_index']);packed=collate_strict_pt_v2([s])
            target=build_pocket_targets(packed.inputs,packed.targets)
            return dict(UID=row['UID'],id=row['id'],status='PASS',pocket=int(target.pocket.sum()),known=int(target.known.sum()))
        except Exception as e:return dict(UID=row['UID'],id=row['id'],status='FAIL',error=repr(e))
    with ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(one,rows))
    (a.root/'target_admission.json').write_text(json.dumps(results,indent=2))
    failures=[r for r in results if r['status']!='PASS']
    summary=dict(population=len(results),passed=len(results)-len(failures),failed=len(failures),
        exclusions=[],failures=failures,CUDA_initialized=torch.cuda.is_initialized())
    (a.root/'target_admission_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
