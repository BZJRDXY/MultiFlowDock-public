"""Bounded offline replay using existing approved extraction/audit/review paths."""
import argparse
import collections
import copy
import functools
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import gemmi
import requests
import acquire_sources as ac
import extract_pilot as ex
import audit_pilot as au
import review_pilot_relations as rv
from existing_evidence_runtime import OfflineRuntime


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=4)
def preflight_receipt(path):
    value=read(path)
    return ({x['candidate_id']:x for x in value['selected']},{x['candidate_id']:x for x in value['diagnostics']})


def apply_preflight(source,x,root,runtime):
    selected,diagnostics=preflight_receipt(root/x['preflight_ref']);cid=x['candidate_id']
    assert selected[cid]['preflight_expected_pairs']==x['preflight_expected_pairs']
    proof=diagnostics[cid];assert proof['outcome']=='full_contact_chain_correspondence_possible'
    pairs=[tuple(v) for v in x['preflight_expected_pairs']];scope=source['query_chain_recovery_scope'];query=tuple(scope['recovered_source_declared_query_pair'])
    assert pairs[0]==query and len({v[0] for v in pairs})==len(pairs) and len({v[1] for v in pairs})==len(pairs)
    exact=[tuple(v) for v in proof['exact_context_pairs']];dbref=[tuple(v) for v in proof['dbref_context_pairs']]
    assert set(pairs)=={query}|set(exact)|set(dbref)
    for hc,ac in pairs:
        assert hc in scope['original_holo_group']
        if (hc,ac)!=query:
            role=source['apo_chain_role_annotations'][ac.split('.',1)[1]]
            assert role['chain_is_ligand_like'] is False and role['chain_receptor_type']=='protein'
    original=copy.deepcopy(source['link'])
    baseline=next(r for r in read(root/x['assessment_ref'])['records'] if r['candidate_id']==cid)
    site=baseline.get('site_mapping_evidence') or {}
    required={str(v[0]) for v in site.get('missing_contact_residues',[])}
    assert site.get('observed_target_contact_residues',0)>0, 'Proposal lacks observed target-contact evidence'
    assert required<={hc for hc,ac in pairs}, 'Proposal leaves required target-contact chains unmapped'
    source['link']['declared_holo_apo_chain_pairs']=[list(v) for v in pairs]
    source['link']['source_chain_instances']=list(dict.fromkeys(ac for hc,ac in pairs))
    # This flag controls execution of these validated scoped pairs, not whether
    # the original whole source chain group is completely resolved.
    source['link']['chain_correspondence_pending']=False
    source['resolved_correspondence_scope']=dict(required_observed_contact_chains=sorted(required),
        validated_pairs=[list(v) for v in pairs],original_group_correspondence_pending=original.get('chain_correspondence_pending'),
        whole_source_group_resolved=set(scope['original_holo_group'])<={hc for hc,ac in pairs},
        scope='Committed unique source query/context proof for required contact chains only; original link retained below, no new apo or assembly assertion')
    source['native_context_chain_recovery']=dict(recovered_pairs=exact,basis='Reused committed preflight exact full SEQRES/unique native ASU chain proof',preflight_ref=x['preflight_ref'])
    source['reference_context_chain_recovery']=dict(recovered_pairs=dbref,proofs=proof.get('dbref_proofs',[]),original_source_link=original,
        basis='Reused committed same deposited accession/range and per-contact sequence mapping; unique native ASU chain',preflight_ref=x['preflight_ref'],scope='Only chain evidence reused; native coordinates, identity and apo occupancy re-audited for this relation')
    runtime.counts['committed_context_proposals_reused']+=1
    return source


def invoke(module, args):
    previous = sys.argv
    try:
        sys.argv = [module.__file__] + args
        module.main()
    finally:
        sys.argv = previous


def timeout(signum, frame):
    raise TimeoutError('Per-relation180CPU-second bounded replay limit')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cpu-seconds', type=float, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--sequence-cache', type=Path, help='Optional task-local pure-sequence cache from prefilter; one writer only')
    a = p.parse_args()
    a.output.mkdir(exist_ok=a.resume)
    selected = read(a.selection)['records']
    assert len({x['candidate_id'] for x in selected}) == len(selected)
    start, cpu = time.monotonic(), time.process_time()
    runtime = OfflineRuntime(a.root, sequence_cache=a.sequence_cache)
    signal.signal(signal.SIGPROF, timeout)
    details, outcomes = [], collections.Counter()
    with ac.source_lock(a.output / 'replay.lock'):
        config = a.output / 'execution.json'
        if config.exists():
            assert read(config)['selection'] == str(a.selection)
        else:
            ac.publish_json(config, dict(started_at=ac.stamp(), command=sys.argv, pid=os.getpid(), selection=str(a.selection),
                scope='Same candidate IDs, exact existing versions only. Approved source query and unique exact-SEQRES context mechanism. No new source population or scientific policy.',
                memory_limit_bytes=3*1024**3, raw_cache_weight_limit_bytes=runtime.maxweight, raw_file_limit_bytes=12*1024**2, cpu_budget_seconds=a.cpu_seconds))
        for bi in range(0, len(selected), 8):
            if time.process_time() - cpu >= a.cpu_seconds:
                break
            items = selected[bi:bi+8]
            batch = a.output / f'batch-{bi//8:05d}'
            done = batch / 'verified.json'
            if done.exists():
                old = read(done)
                assert old['candidate_ids'] == [x['candidate_id'] for x in items]
                details.extend(old['details'])
                outcomes.update(old['outcomes'])
                continue
            batch.mkdir(exist_ok=a.resume)
            summaries, attempts = [], []
            runtime.entries = {entry for x in items for entry in (x['raw']['holo']['entry'], x['raw']['apo']['entry'])}
            with requests.Session() as session:
                for j, x in enumerate(items):
                    f = batch / f'relation-{j:04d}'
                    if f.exists():
                        raise FileExistsError('Uncommitted attempt preserved; resume requires explicit new attempt directory: ' + str(f))
                    f.mkdir()
                    old = read(a.root / x['metadata_ref'])
                    runtime.current_versions=(x['raw']['holo']['path'],old.get('holo_assembly',{}).get('model','1'),x['raw']['apo']['path'],old.get('apo_assembly',{}).get('model','1'))
                    rec = copy.deepcopy(old['source_record'])
                    assert rec['candidate_id'] == x['candidate_id']
                    for role in ('holo', 'apo'):
                        raw = x['raw'][role]
                        assert raw['available']
                        major, minor = raw['revision']
                        declared = rec.get(role + '_revision')
                        if declared is not None:
                            assert [declared['source_mmcif_major_revision'], declared['source_mmcif_minor_revision']] == [major, minor]
                        else:
                            rec[role + '_revision'] = dict(entry_pdb_id=raw['entry'], source_mmcif_major_revision=major, source_mmcif_minor_revision=minor)
                    if x.get('apply_query_context'):
                        assert rec['source'] == 'AHoJ-DB'
                        rec['recover_source_query_chain_only'] = True
                        rec['recover_unique_context_chains'] = True
                        if x.get('preflight_ref'):
                            rec['recover_unique_context_chains'] = False
                    t, c = time.monotonic(), time.process_time()
                    try:
                        if max((a.root / v['path']).stat().st_size for v in x['raw'].values()) > 12*1024**2:
                            raise ValueError('BOUNDED_LARGE_ASSET_DEFERRED_NO_RELABEL')
                        signal.setitimer(signal.ITIMER_PROF, 180)
                        if rec['source'] == 'AHoJ-DB':
                            rec = ex.prepare_ahoj(rec, a.root, session, {})
                            if x.get('preflight_ref'):
                                rec=apply_preflight(rec,x,a.root,runtime)
                            elif x.get('apply_dbref_context'):
                                from approved_dbref_context import recover
                                old_assessment=next(t for t in read(a.root/x['assessment_ref'])['records'] if t['candidate_id']==x['candidate_id'])
                                rec=recover(rec,old_assessment,a.root,session)
                        result = ex.extract(rec, a.root, f, session)
                    except (ValueError, RuntimeError, KeyError, IndexError, OSError, requests.RequestException, TimeoutError) as e:
                        result = dict(candidate_id=x['candidate_id'], source=x['source'], status='REVIEW', relation_evidence_status='unresolved',
                            asset_status='partial', error=type(e).__name__ + ':' + str(e), source_record=rec, completed_at=ac.stamp(),
                            pending_reason='BOUNDED_OFFLINE_REPLAY_REMAINS_UNKNOWN')
                    finally:
                        signal.setitimer(signal.ITIMER_PROF, 0)
                    ac.publish_json(f / 'metadata.json', result)
                    summaries.append(dict(candidate_id=x['candidate_id'], source=x['source'], status=result['status'], directory=str(f.relative_to(a.root)), error=result.get('error')))
                    attempts.append(dict(candidate_id=x['candidate_id'], original_metadata=x['metadata_ref'], original_assessment=x['assessment_ref'],
                        wall_seconds=time.monotonic()-t, cpu_seconds=time.process_time()-c, extraction_error=result.get('error'), apply_query_context=x.get('apply_query_context', False)))
                    runtime.guard()
            ac.publish_json(batch / 'summary.json', dict(records=summaries, same_existing_population=True))
            au.raw.cache_clear()
            with (batch / 'audit.log').open('x') as log:
                from contextlib import redirect_stdout
                with redirect_stdout(log):
                    invoke(au, ['--root', str(a.root), '--pilot', str(batch), '--output', str(batch/'coordinate_audit.json')])
            rv.raw_block.cache_clear()
            with (batch / 'review.log').open('x') as log:
                from contextlib import redirect_stdout
                with redirect_stdout(log):
                    invoke(rv, ['--root', str(a.root), '--pilot', str(batch), '--baseline', str(batch), '--output', str(batch/'assessment')])
            audits = {r['candidate_id']:r for r in read(batch/'coordinate_audit.json')['records']}
            reviews = read(batch/'assessment/assessment.json')['records']
            assert [r['candidate_id'] for r in reviews] == [x['candidate_id'] for x in items]
            local_counts = collections.Counter()
            for x, result, attempt in zip(items, reviews, attempts):
                old = next(r for r in read(a.root/x['assessment_ref'])['records'] if r['candidate_id']==x['candidate_id'])
                new_m = read(a.root/result['metadata'])
                old_m = read(a.root/x['metadata_ref'])
                if result['collection_status'] == '可收录':
                    assert audits[x['candidate_id']]['coordinate_status']=='PASS'
                    assert result['relation_support']=='SUPPORTED' and result['site_occupancy_status'] in ('SITE_APO_SUPPORTED','SITE_APO_WITH_ENVIRONMENT')
                    assert result['independent_experimental_pair'] and not result['definite_problems']
                    assert result['site_mapping_evidence']['complete_visible_selected_site']
                    assert all(s.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for s in result['chemical_review_signals'])
                if 'holo_asset' in new_m:
                    assert all(new_m[role+'_asset'] == x['raw'][role]['path'] for role in ('holo','apo'))
                    if 'holo_assembly' in old_m:
                        assert new_m['source_record']['annotation']['ligand_instance_chains']==old_m['source_record']['annotation']['ligand_instance_chains']
                        assert new_m['source_record']['annotation']['ligand_ccd_code']==old_m['source_record']['annotation']['ligand_ccd_code']
                        def native_atoms(path):
                            return {au.key(row):tuple(row['Cartn_'+axis] for axis in 'xyz') for row in au.rows(gemmi.cif.read(str(path)).sole_block())}
                        old_folder=(a.root/x['metadata_ref']).parent
                        new_folder=(a.root/result['metadata']).parent
                        for name in ('holo_protein.cif','ligand_observed.cif'):
                            assert native_atoms(old_folder/name)==native_atoms(new_folder/name), 'Original holo/complete target changed:'+x['candidate_id']+':'+name
                        old_atoms=native_atoms(old_folder/'apo_protein.cif')
                        new_atoms=native_atoms(new_folder/'apo_protein.cif')
                        assert all(new_atoms.get(k)==v for k,v in old_atoms.items()), 'Original apo atoms changed'
                        attempt['original_observed_atoms_preserved']=True
                attempt.update(before=old['collection_status'], after=result['collection_status'], relation_before=old['relation_support'], relation_after=result['relation_support'],
                    site_before=old['site_occupancy_status'], site_after=result['site_occupancy_status'], native_audit=audits[x['candidate_id']]['coordinate_status'],
                    current_metadata=result['metadata'], current_assessment=str((batch/'assessment/assessment.json').relative_to(a.root)),
                    current_audit=str((batch/'coordinate_audit.json').relative_to(a.root)), site_evidence=result.get('site_mapping_evidence'),
                    recovered_query=new_m.get('source_record',{}).get('query_chain_recovery_scope'), recovered_context=new_m.get('source_record',{}).get('native_context_chain_recovery'))
                attempt['recovered_dbref_context']=new_m.get('source_record',{}).get('reference_context_chain_recovery')
                local_counts[result['collection_status']] += 1
            report=dict(completed_at=ac.stamp(), candidate_ids=[x['candidate_id'] for x in items], details=attempts, outcomes=dict(local_counts))
            ac.publish_json(done, report)
            details.extend(attempts)
            outcomes.update(local_counts)
            ac.publish_json(a.output/'progress.json', dict(updated_at=ac.stamp(), completed=len(details), selected=len(selected), outcomes=dict(outcomes),
                wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu, counts=dict(runtime.counts), peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
        if runtime.shared_sequence_cache is not None:
            runtime.shared_sequence_cache.save()
        ac.publish_json(a.output/'completion.json', dict(completed_at=ac.stamp(), processed=len(details), selected=len(selected), outcomes=dict(outcomes), details=details,
            shared_sequence_counts=dict(runtime.shared_sequence_cache.counts) if runtime.shared_sequence_cache is not None else None,
            wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, counts=dict(runtime.counts),
            budget_reached=len(details)<len(selected), source_http_downloads=0, scope='New derived attempts only; original files/assessments preserved, per-record native/relation/occupancy review reused. No production/monitor/PT/GPU.'))


if __name__ == '__main__':
    main()
