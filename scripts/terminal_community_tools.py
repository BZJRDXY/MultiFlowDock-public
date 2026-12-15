"""Existing official evaluators with shared-reference PLIF and retained caches."""
from pathlib import Path
import json
import os
import sys
import time
import traceback


def main(mode, case, reference):
    from joint_methods_evaluate import community
    if mode != 'PLIF':
        if mode == 'CCTBX':
            import shortcheck_joint_community as native
            original = native.cctbx
            def compact_header(case, reference):
                prior_file=case/'CCTBX_guard_original/cctbx_full.json'
                prior=json.loads(prior_file.read_text()) if prior_file.exists() else None
                if prior is not None:
                    prior={k:v for k,v in prior.items() if isinstance(v,dict) and not (
                        v.get('status')=='NA' and '/proc/' in str(v.get('error','')) and 'No such file' in str(v.get('error','')))}
                result = original(case, reference,prior_results=prior)
                # The evaluator already saves this exact object as the complete
                # cctbx_full.json, including every native field and outlier ID.
                saved = json.loads((case/'cctbx_full.json').read_text())
                assert saved == result['results'], 'NATIVE_GEOMETRY_RESULT_COPY_DIFFERS'
                result.pop('results')
                result['native_results_file'] = 'cctbx_full.json'
                result['storage'] = 'One complete native results object; compact launcher header'
                if prior is not None:result['reused_native_subresults']=list(prior)
                return result
            native.cctbx = compact_header
        return community(mode, case, reference)
    # Prepare the actual candidate even when its reference cannot be typed.
    # Scoring itself is the existing count-based evaluator, without a new metric.
    from joint_methods_plif import prepare, evaluate
    # Both pinned routes run the identical Reduce -NOFLIP command on the same
    # serialized protein. Reuse only a successful, fixed-heavy native receipt;
    # failed/unknown preparations still follow the original bounded path.
    h=case/'Peval_reduce_H.pdb';receipt=case/'Peval_reduce_H.pdb.receipt.json'
    destination=case/'Peval_PLIF_reduce_H.pdb'
    if h.exists() and receipt.exists() and not destination.exists():
        completed=json.loads(receipt.read_text())
        expected=[os.environ.get('COFLOWDOCK_REDUCE_BINARY',''),'-NOFLIP',str(case/'protein.pdb')]
        if completed.get('returncode')==0 and completed.get('stop_reason') is None and completed.get('argv')==expected:
            from shortcheck_joint_community import heavy_pdb
            assert heavy_pdb(h)==heavy_pdb(case/'protein.pdb'),'SHARED_REDUCE_CHANGED_HEAVY'
            destination.symlink_to(h)
            destination.with_name(destination.name+'.receipt.json').symlink_to(receipt)
            (case/'H_reuse.json').write_text(json.dumps(dict(source=str(h),receipt=str(receipt),
                exact_argv=expected,heavy_identity_coordinates_verified=True,
                protocol='Identical pinned Reduce -NOFLIP, no coordinate/H optimization between routes'),indent=2)+'\n')
    start = time.monotonic()
    predicted = None
    try:
        predicted = prepare(case)
        if case == reference:
            result = evaluate(case, reference)
        else:
            native = json.loads((reference/'PLIF.json').read_text())
            if native.get('status') != 'MEASURED':
                result = dict(status='NA', error='REFERENCE_NOT_MEASURED',
                              reference_error=native.get('error'),
                              predicted_count=sum(predicted.values()))
            else:
                result = evaluate(case, reference)
        result['reference_applicability'] = ('EMPTY_REFERENCE' if result.get('zero_native')
            else 'ELIGIBLE' if result.get('status') == 'MEASURED' else 'REFERENCE_UNAVAILABLE')
    except Exception as ex:
        result = dict(status='NA', error=type(ex).__name__+':'+str(ex),
                      predicted_count=sum(predicted.values()) if predicted is not None else None,
                      preparation_branch='Reduce_NOFLIP_no_MMFF_H_only')
        (case/'PLIF_traceback.log').write_text(traceback.format_exc())
    result['wall_seconds'] = time.monotonic()-start
    (case/'PLIF.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('PLIF', case.name, result['status'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
