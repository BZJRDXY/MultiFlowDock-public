"""One bounded metadata pass over the frozen existing-material unknown cohort."""
import argparse
import collections
import functools
import hashlib
import json
import resource
import time
from pathlib import Path

from acquire_sources import publish_json, source_lock, stamp


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@functools.lru_cache(maxsize=64)
def assessments(path):
    return {x['candidate_id']: x for x in read(path)['records']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    start, cpu = time.monotonic(), time.process_time()
    totals, axes, reasons, errors = (collections.Counter() for _ in range(4))
    tasks, holo_tasks, signatures = {}, {}, collections.Counter()
    with source_lock(a.output / 'group.lock'), (a.output / 'relations.jsonl').open('x') as out:
        publish_json(a.output / 'execution.json', dict(started_at=stamp(), scope='Existing90289 only; metadata/audit references, no coordinate parse or network. FourCPU-hour overall budget; stage fails above2GiB RSS.'))
        for shard in sorted((a.catalog / 'shards').glob('*.jsonl')):
            for line in shard.open():
                x = json.loads(line)
                if x['action'] != 'evidence_insufficient_keep_unknown':
                    continue
                m = read(a.root / x['metadata_ref'])
                rec = assessments(a.root / x['assessment_ref'])[x['candidate_id']]
                sr = m['source_record']
                site = rec.get('site_mapping_evidence') or {}
                annotations = sorted(r for r in rec.get('annotations', []) if r)
                error = rec.get('error') or ''
                errorkind = ':'.join(error.split(':')[:2])
                mapping = m.get('chain_mapping') or []
                flags = []
                if not x['existing_native_audit_reused']:
                    flags.append('derived_extraction_or_audit_missing')
                if not mapping:
                    flags.append('chain_mapping_absent')
                if sr.get('link', {}).get('chain_correspondence_pending'):
                    flags.append('source_chain_group_pending')
                if site.get('missing_contact_atoms'):
                    flags.append('observed_contact_atoms_missing_in_apo')
                if site.get('missing_contact_residues'):
                    mapped = {pair['holo_chain'] for pair in mapping}
                    gaps = site['missing_contact_residues']
                    flags.append('contact_chain_unmapped' if any(k[0] not in mapped for k in gaps) else 'contact_residue_unobserved_or_alignment_gap')
                if rec.get('identity_review_reason'):
                    flags.append('protein_identity_evidence_conflict')
                if rec.get('occupancy_review_reasons'):
                    flags.extend('occupancy:' + s for s in rec['occupancy_review_reasons'])
                if rec.get('chemical_review_signals'):
                    flags.append('chemical_algorithm_only' if all(s.startswith('CHEMISTRY:CCD_COORDINATE_STEREO_CONFLICT:') for s in rec['chemical_review_signals']) else 'chemical_identity_conflict')
                ann, link = sr.get('annotation', {}), sr.get('link', {})
                identity = dict(source=x['source'], raw={role: x['raw_assets'][role]['path'] for role in ('holo', 'apo')},
                    models=[x['holo_model'], x['apo_model']], assemblies=[ann.get('system_biounit_id'), link.get('source_biounit_id')],
                    protein=ann.get('ligand_protein_chains_asym_id') or ann.get('system_protein_chains_asym_id'),
                    target=ann.get('ligand_instance_chains'), apo=link.get('source_chain_instances') or [link.get('source_chain_instance')],
                    declared=link.get('declared_holo_apo_chain_pairs'), query=[sr.get('query_auth_chain'), sr.get('upstream', {}).get('aln_q_chains'), sr.get('upstream', {}).get('chains3')],
                    mapped=mapping, reasons=flags, error=errorkind)
                tk = digest(identity)
                hk = digest([x['source'], identity['raw']['holo'], identity['models'][0], identity['assemblies'][0], identity['protein'], identity['target']])
                if tk not in tasks:
                    tasks[tk] = dict(task_key=tk, count=0, dependency=identity, examples=[])
                group = tasks[tk]
                group['count'] += 1
                if len(group['examples']) < 3:
                    group['examples'].append(dict(candidate_id=x['candidate_id'], metadata_ref=x['metadata_ref'], assessment_ref=x['assessment_ref']))
                holo_tasks[hk] = holo_tasks.get(hk, 0) + 1
                totals[x['source']] += 1
                axes.update(flags)
                reasons.update(annotations)
                errors[errorkind] += 1
                signatures['|'.join(flags)] += 1
                out.write(json.dumps(dict(candidate_id=x['candidate_id'], source=x['source'], metadata_ref=x['metadata_ref'], assessment_ref=x['assessment_ref'],
                    audit_ref=x['audit_ref'], task_key=tk, holo_task_key=hk, flags=flags, error=errorkind,
                    target_ccd=x['target_ccd'], target_instances=x['declared_target_instances'], scope=sr.get('scope'),
                    query_recovery_already_applied=bool(sr.get('query_chain_recovery_scope')), context_recovery_already_applied=bool(sr.get('native_context_chain_recovery')),
                    native=x['existing_native_audit_reused'], relation=rec['relation_support'], site=rec['site_occupancy_status'],
                    missing_contact_residues=len(site.get('missing_contact_residues', [])), missing_contact_atom_residues=len(site.get('missing_contact_atoms', [])),
                    mapped_chains=len(mapping), total_contacts=site.get('observed_target_contact_residues'), raw=x['raw_assets'], coordinate_assets=x['coordinate_assets']), ensure_ascii=False) + '\n')
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                    raise MemoryError('Evidence grouping exceeded2GiB')
            publish_json(a.output / 'progress.json', dict(updated_at=stamp(), rows=sum(totals.values()), wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu))
        assert sum(totals.values()) == 90289
        with (a.output / 'shared_tasks.jsonl').open('x') as f:
            for task in sorted(tasks.values(), key=lambda t: (-t['count'], t['task_key'])):
                f.write(json.dumps(task, ensure_ascii=False) + '\n')
        report = dict(completed_at=stamp(), rows=sum(totals.values()), sources=dict(totals), overlapping_axes=dict(axes), annotations=dict(reasons), errors=dict(errors),
            signatures=dict(signatures), shared_complete_dependency_tasks=len(tasks), shared_holo_target_tasks=len(holo_tasks),
            top_tasks=sorted(tasks.values(), key=lambda t: -t['count'])[:12], top_holo_counts=sorted(holo_tasks.values(), reverse=True)[:12],
            wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            scope='Source-scoped declared inputs and original evidence gaps only. Same error does not define equivalent repair; no cross-source normalization or label change.')
        publish_json(a.output / 'grouping.json', report)
        print(json.dumps({k:v for k,v in report.items() if k not in ('annotations','signatures','top_tasks')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
