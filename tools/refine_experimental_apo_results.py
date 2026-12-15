#!/usr/bin/env python3
"""Incremental common repair for completed 363/308 results; never overwrite inputs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
from pathlib import Path
import sys
import threading
import urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.expand_experimental_apo_candidates import (
    val, review_entry, REVIEW_METHOD, search_sequence, entry_ids, _quality_sort_key,
    _download_one_entry, RCSB_ENTRY_MMCIF_BASE_URL)
from tools.run_posebusters_apo_validation import read_rows
from multiflowdock.apo_retrieval import entity_queries, paged_search, paged_entity_search
from tools.summarize_experimental_apo_readiness import classify_candidate, candidate_sort_key
from multiflowdock.plinder_apo_discovery import write_json, write_jsonl, locate_pdbbind_sample_dirs, load_target_ids
from multiflowdock.experimental_apo_selection import is_site_candidate_selectable

TERMINAL_STATES = frozenset({
    'SCREEN_EMPTY', 'PROVISIONAL_REVIEW',
    'NOT_FOUND_WITHIN_SEARCH_BUDGET',
    'REFERENCE_REVIEW_REQUIRED',
    'NATIVE_SITE_READY',
})


def save_candidates(path, rows):
    temporary = path.with_suffix('.jsonl.tmp')
    write_jsonl(temporary, rows)
    temporary.replace(path)


def needs_broader_search(result):
    """Use new entry hits, not raw pages containing self/previous entities."""
    return not result.get('result_set')


def load_official_posebusters_holo(target, official_dir, raw_dir, *, search_parent=False):
    from tools.resolve_posebusters_ligand_instances import _raw_path
    from tools.audit_local_apo_pocket_occupancy import _load_posebusters_holo
    from multiflowdock.posebusters_targets import resolve_posebusters_ligand_instance
    refs = [p for p in official_dir.rglob('*_ligand.sdf')
            if p.name.split('_', 1)[0].lower() == target.lower()]
    if not refs and search_parent:
        refs = [p for p in official_dir.parent.rglob('*_ligand.sdf')
                if p.name.split('_', 1)[0].lower() == target.lower()]
        # Identical backup copies do not create different scientific references.
        refs = list({p.read_bytes():p for p in sorted(refs)}.values())
    if len(refs) != 1:
        raise ValueError(f'OFFICIAL_REFERENCE_COUNT:{target}:{len(refs)}')
    ccd = refs[0].name[:-len('_ligand.sdf')].split('_', 1)[1]
    raw = _raw_path(raw_dir, target, ccd)
    instance = resolve_posebusters_ligand_instance(raw, refs[0], ccd)
    if instance['status'] != 'EXACT' or not instance.get('contact_polymer_chains'):
        raise ValueError(f'OFFICIAL_INSTANCE_UNRESOLVED:{target}:{instance}')
    # This argument only seeds the loader; all official contact chains survive.
    holo, metadata = _load_posebusters_holo(
        raw, instance['contact_polymer_chains'][0], refs[0])
    return holo, metadata


def export_selected_pair(folder, selected, holo):
    """Export observed mapped proteins in native frames, without atom repair."""
    import gemmi
    mapping = selected['contact_chain_mapping']['chain_mapping']
    destination = folder / 'sample'
    destination.mkdir(exist_ok=True)
    counts = {}
    for name, source, keep, label_mode in (
        ('apo_protein.cif', selected['apo_path'], set(mapping.values()), True),
        ('holo_protein.cif', holo['protein_path'], set(mapping), False),
    ):
        structure = val.read_coordinate_structure(source)
        if not len(structure):
            raise ValueError(f'EXPORT_EMPTY_STRUCTURE:{source}')
        model_index = holo.get('model_index', 1) - 1 if not label_mode else 0
        for i in range(len(structure)-1, -1, -1):
            if i != model_index:
                del structure[i]
        found, atom_n = set(), 0
        model = structure[0]
        for ci in range(len(model)-1, -1, -1):
            chain = model[ci]
            for ri in range(len(chain)-1, -1, -1):
                residue = chain[ri]
                key = residue.subchain if label_mode else chain.name
                if key not in keep or not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                    del chain[ri]
                    continue
                for ai in range(len(residue)-1, -1, -1):
                    if residue[ai].element.name in {'H', 'D'}:
                        del residue[ai]
                if len(residue):
                    found.add(key)
                    atom_n += len(residue)
            if not len(chain):
                del model[ci]
        if found != keep or atom_n == 0:
            raise ValueError(f'EXPORT_CHAIN_MISMATCH:{name}:expected={keep}:found={found}')
        structure.make_mmcif_document().write_file(str(destination/name))
        counts[name] = atom_n
    ligand = Path(holo['ligand_path'])
    if ligand.suffix.lower() != '.sdf':
        raise ValueError(f'EXPORT_REQUIRES_REFERENCE_SDF:{ligand}')
    shutil.copy2(ligand, destination/'holo_ligand.sdf')
    write_json(destination/'pair.json', dict(
        candidate_id=selected['candidate_id'], chain_mapping=mapping,
        contact_chain_mapping=selected['contact_chain_mapping'],
        protein_heavy_atom_counts=counts,
        source_apo=selected['apo_path'], source_holo=holo['protein_path'], source_ligand=str(ligand),
        **({'assembly_source': selected['assembly_source']} if selected.get('assembly_source') else {}),
        scope='Observed mapped protein contact subcomplex; native coordinates; no atom completion or relaxation. See mapping evidence for ASU versus deposited-assembly support.',
    ))
    return str(destination.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous-dir', type=Path, required=True)
    p.add_argument('--additional-previous-dir', type=Path, action='append', default=[])
    p.add_argument('--entity-search', action='store_true')
    p.add_argument('--accept-simple-components', action='store_true')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--posebusters-targets', type=Path)
    p.add_argument('--posebusters-official-dir', type=Path)
    p.add_argument('--posebusters-raw-dir', type=Path)
    p.add_argument('--target-ids', type=Path)
    p.add_argument('--pdbbind-root', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--entry-budget', type=int, default=60)
    p.add_argument('--review-only', action='store_true',
                   help='Recheck existing candidates without new sequence searches; use a new directory')
    p.add_argument('--final-rescue', action='store_true',
                   help='At most 12 eligible old entries + 8 unseen SIFTS entries; native assembly/site review')
    p.add_argument('--closeout-reference', action='store_true',
                   help='Resolve reference frame and isolate optional accession failures; use a new run')
    p.add_argument('--resume', action='store_true',
                   help='Reuse an interrupted output directory; retry non-terminal results')
    p.add_argument('--target-id', action='append', dest='selected_target_ids',
                   help='Restrict processing to this PDB ID; may be repeated')
    a = p.parse_args()
    method = REVIEW_METHOD
    if a.final_rescue:
        from multiflowdock.apo_final_rescue import REVIEW_METHOD as method
    if a.posebusters_targets and not all(
        x is not None and x.is_dir()
        for x in (a.posebusters_official_dir, a.posebusters_raw_dir)
    ):
        p.error('PoseBusters requires existing --posebusters-official-dir and --posebusters-raw-dir')
    if a.resume and a.selected_target_ids:
        p.error('--target-id requires a new output directory; do not combine with --resume')
    if a.resume and a.review_only:
        p.error('--review-only requires a new output directory; do not combine with --resume')
    if not 1 <= a.workers <= 8 or not 20 <= a.entry_budget <= 100:
        p.error('workers 1..8; entry budget 20..100')
    if a.posebusters_targets:
        targets = {str(r['target_pdb_id']).strip().lower(): r
                   for r in read_rows(a.posebusters_targets)}
        locations = None
    else:
        if not a.target_ids or not a.pdbbind_root:
            p.error('provide PB targets or PDBbind root and target IDs')
        targets = {t:None for t in load_target_ids(a.target_ids).unique_ids}
        locations, _ = locate_pdbbind_sample_dirs(a.pdbbind_root, list(targets))
    if a.selected_target_ids:
        requested = {str(t).strip().lower() for t in a.selected_target_ids}
        missing = requested.difference(targets)
        if missing:
            p.error(f'unknown target-id(s): {sorted(missing)}')
        targets = {t: value for t, value in targets.items() if t in requested}
    previous = a.previous_dir
    sources = [previous, *a.additional_previous_dir]
    primary = previous / ('provisional_primary_pairs.jsonl' if a.posebusters_targets else 'merged_primary_pairs.jsonl')
    # Interrupted review-only runs may have durable per-target candidates but
    # no aggregate primary file yet.  Those targets remain recoverable from
    # targets/<id>/reviewed_candidates.jsonl.
    old = ({r['target_pdb_id']: r for r in read_rows(primary)}
           if primary.is_file() else {})
    if a.resume:
        if not a.output_dir.is_dir():
            p.error('--resume requires an existing output directory')
    else:
        a.output_dir.mkdir(parents=True, exist_ok=False)
    mutex, locks, cache = threading.Lock(), {}, {}

    def fetch(entry, existing=None):
        with mutex:
            lock = locks.setdefault(('entry',entry), threading.Lock())
        with lock:
            for path in [existing, previous/'candidate_mmcif'/f'{entry}.cif.gz',
                         *sorted(previous.glob(f'attempts/{entry}_*/candidate_mmcif/{entry}.cif.gz'), reverse=True)]:
                if path and Path(path).is_file():
                    if str(path).lower().endswith(('.pdb', '.pdb.gz', '.ent', '.ent.gz')):
                        print(f'[RAW_MMCIF_REQUIRED] entry={entry} protein_only_source={path}', flush=True)
                        continue
                    try:
                        val._load_entry(Path(path), entry)
                        return Path(path)
                    except (ValueError, RuntimeError, OSError) as exc:
                        # Keep the broken prior file as evidence; fetch a new
                        # raw copy into this run instead of repeating its error.
                        print(f'[INVALID_PRIOR_MMCIF] entry={entry} path={path} error={exc}', flush=True)
            path = a.output_dir/'candidate_mmcif'/f'{entry}.cif.gz'
            _download_one_entry(entry_id=entry,destination=path,base_url=RCSB_ENTRY_MMCIF_BASE_URL,
                                timeout_sec=60,retries=3,opener=urllib.request.urlopen)
            return path

    def search(seq, identity, excluded):
        key = ('search',seq,identity,tuple(sorted(excluded)))
        with mutex:
            lock = locks.setdefault(key,threading.Lock())
        with lock:
            if key not in cache:
                search_fn = paged_entity_search if a.entity_search else paged_search
                cache[key] = search_fn(seq,search_sequence,budget=a.entry_budget,
                                         identity=identity,exclude=excluded)
            return cache[key]

    def run(target):
        folder = a.output_dir/'targets'/target
        folder.mkdir(parents=True, exist_ok=a.resume)
        errors, issues, reviewed, query_records = [], [], [], []
        record = targets[target]
        if record is not None:
            holo, metadata = load_official_posebusters_holo(
                target, a.posebusters_official_dir, a.posebusters_raw_dir,
                **({'search_parent':True} if a.closeout_reference else {}))
            write_json(folder/'official_instance.json', metadata)
        else:
            holo = val._load_holo(locations.get(target,[]),target)
        holo['repair_reference_frame'] = a.closeout_reference
        prev_rows = []
        for source in reversed(sources):
            # SIGTERM may leave durable entry results inside an attempt before
            # the supervisor has copied them into targets/.
            files = [source/'targets'/target/'reviewed_candidates.jsonl',
                     *sorted(source.glob(f'attempts/{target}_*/targets/{target}/reviewed_candidates.jsonl'))]
            for prev_rows_path in files:
                if prev_rows_path.is_file():
                    prev_rows.extend(read_rows(prev_rows_path))
        if target in old:
            prev_rows.append(old[target])
        paths = {r['apo_pdb_id']:r.get('apo_path') for r in prev_rows if r.get('apo_pdb_id')}
        known = set(paths)-{target}
        if a.final_rescue:
            from multiflowdock.apo_final_rescue import rescue_priority
            try:
                holo['raw_reference_path'] = str(fetch(target))
            except Exception as exc:
                issues.append(f'OPTIONAL_RAW_REFERENCE_CONTEXT:{type(exc).__name__}:{exc}')
        ordered_known = sorted(known, key=lambda entry: min(
            candidate_sort_key(r) for r in prev_rows if r.get('apo_pdb_id') == entry))
        matched_entities = {}
        reusable = {}
        for entry in known:
            rows = [r for r in prev_rows if r.get('apo_pdb_id') == entry
                    and r.get('review_method') == method]
            if rows and not a.closeout_reference:
                reusable[entry] = list({r['candidate_id']: r for r in rows}.values())
        def clean():
            tiers = {'READY_STRICT_CLEAN_SCREEN', 'READY_MAPPED_POCKET_EMPTY', 'READY_NATIVE_SITE_CONTEXT'}
            if a.accept_simple_components:
                tiers.add('CONDITIONAL_SIMPLE_COMPONENT_REVIEW')
            return any(classify_candidate(r) in tiers for r in reviewed)
        def review(entries):
            for entry in entries:
                print(f'[ENTRY_REVIEW_START] target={target} entry={entry}', flush=True)
                try:
                    kwargs = ({'entity_ids': matched_entities[entry]}
                              if entry in matched_entities else {})
                    if a.final_rescue:
                        kwargs['final_rescue'] = True
                    if entry in reusable:
                        reviewed.extend(reusable[entry])
                        print(f'[ENTRY_REUSED] target={target} entry={entry}', flush=True)
                    else:
                        reviewed.extend(review_entry(fetch(entry,paths.get(entry)),entry,target,holo, **kwargs))
                except Exception as exc:
                    errors.append(f'{entry}:{type(exc).__name__}:{exc}')
                    print(f'[ENTRY_REVIEW_ERROR] target={target} entry={entry} error={exc}', flush=True)
                save_candidates(folder/'reviewed_candidates.jsonl', reviewed)
                print(f'[ENTRY_REVIEW_DONE] target={target} entry={entry} rows={len(reviewed)}', flush=True)
                if a.accept_simple_components and clean():
                    break
        # Previously screen-empty targets only need their selected entry rescanned.
        only_old = (target in old and
                    not (old[target].get('component_screen') or {}).get('component_review_required', True))
        if a.final_rescue:
            # Failed quality rules are unchanged: don't spend another fit on
            # the same known failing entries. Preserve them as failure evidence.
            eligible_entries = {r['apo_pdb_id'] for r in prev_rows if r.get('sequence_pocket_eligible')}
            reviewed.extend(r for r in prev_rows if r.get('apo_pdb_id') not in eligible_entries)
            ranked = sorted(eligible_entries, key=lambda e:min(
                (rescue_priority(r),candidate_sort_key(r)) for r in prev_rows
                if r.get('apo_pdb_id') == e and r.get('sequence_pocket_eligible')))
            plan = ranked[:12]
            write_json(folder/'rescue_plan.json',dict(known_entry_n=len(known),review_entries=plan,
                unreviewed_known_entry_n=len(known-set(plan)),new_sifts_entry_limit=8,
                unchanged_quality_thresholds=True))
            review(plan)
        else:
            review([old[target]['apo_pdb_id']] if only_old else ordered_known)
        if only_old and not clean() and not a.final_rescue:
            review([e for e in ordered_known if e != old[target]['apo_pdb_id']])
        if a.final_rescue and not clean() and not a.review_only:
            from multiflowdock.apo_final_rescue import uniprot_candidates
            try:
                # Use actual target contact chains, not every distant chain.
                from scipy.spatial import cKDTree
                tree = cKDTree(holo['ligand_xyz'])
                contact = {c for c,rs in holo['chains'].items() if any(r['atoms'] and
                    min(tree.query(list(r['atoms'].values()))[0]) <= 6 for r in rs)}
                entries, evidence = uniprot_candidates(target,contact,known,
                    tolerate_accession_errors=a.closeout_reference)
                query_records.append(evidence)
                issues.extend('IDENTITY_LOOKUP:'+x for x in evidence.get('mapping_issues',[]))
                issues.extend('SIFTS_ACCESSION:'+q['uniprot']+':'+q['error']
                              for q in evidence.get('queries',[]) if q.get('error'))
                write_jsonl(folder/'searches.jsonl',query_records)
                review(entries)
            except Exception as exc:
                issues.append(f'SIFTS_RETRIEVAL:{type(exc).__name__}:{exc}')
        if not clean() and not a.review_only and not a.final_rescue:
            try:
                queries = entity_queries(fetch(target),target,holo,issues=issues)
                write_json(folder/'entity_queries.json',dict(queries=queries,issues=issues))
                search_results = []
                for seq in sorted({q['sequence'] for q in queries}):
                    try:
                        result = search(seq,.95,known | {target})
                        query_records.append(dict(sequence=seq,identity=.95,**result))
                        if needs_broader_search(result):
                            result = search(seq,.85,known | {target})
                            query_records.append(dict(sequence=seq,identity=.85,**result))
                        search_results.append({**result,'result_set':[h for h in result['result_set'] if h['identifier'].lower() not in known]})
                    except Exception as exc:
                        issues.append(f'SEQUENCE_SEARCH:{type(exc).__name__}:{exc}')
                for result in search_results:
                    for hit in result.get('result_set', []):
                        if hit.get('entity_ids'):
                            matched_entities.setdefault(hit['identifier'].lower(), set()).update(hit['entity_ids'])
                write_jsonl(folder/'searches.jsonl',query_records)
                review(entry_ids(search_results,target,a.entry_budget))
            except Exception as exc:
                errors.append(f'RETRIEVAL:{type(exc).__name__}:{exc}')
        eligible = [r for r in reviewed if is_site_candidate_selectable(r)]
        chosen = min(eligible,key=candidate_sort_key) if eligible else None
        exported = None
        if chosen and classify_candidate(chosen) in {
            'READY_STRICT_CLEAN_SCREEN', 'READY_MAPPED_POCKET_EMPTY',
            'READY_NATIVE_SITE_CONTEXT',
            'CONDITIONAL_SIMPLE_COMPONENT_REVIEW'}:
            try:
                exported = export_selected_pair(folder, chosen, holo)
                chosen['sample_dir'] = exported
            except Exception as exc:
                errors.append(f'EXPORT:{type(exc).__name__}:{exc}')
        write_jsonl(folder/'reviewed_candidates.jsonl',reviewed)
        write_jsonl(folder/'searches.jsonl',query_records)
        issues.extend(x for x in set(holo.get('reference_context_issues', [])) if x not in issues)
        warnings = []
        if a.closeout_reference:
            warnings = [x for x in issues if x == 'RAW_REFERENCE_FRAME_NOT_CONFIRMED'
                        or x.startswith('OPTIONAL_RAW_REFERENCE_CONTEXT:')]
            issues = [x for x in issues if x not in warnings]
        return dict(target_pdb_id=target,selected=chosen,errors=errors,issues=issues,
            warnings=warnings, reference_frame_resolution=holo.get('reference_frame_resolution'),
            review_method=method,
            search_enabled=not a.review_only,
            sample_dir=exported,
            state=('NATIVE_SITE_READY' if exported and chosen and classify_candidate(chosen)=='READY_NATIVE_SITE_CONTEXT'
                   else 'PROCESSING_INCOMPLETE' if errors or issues
                   else 'SCREEN_EMPTY' if chosen and classify_candidate(chosen) in {
                       'READY_STRICT_CLEAN_SCREEN', 'READY_MAPPED_POCKET_EMPTY'}
                   else 'PROVISIONAL_REVIEW' if chosen or any(
                       r['sequence_pocket_eligible'] for r in reviewed)
                   else 'NO_ELIGIBLE_EXISTING_CANDIDATE' if a.review_only
                   else 'NOT_FOUND_WITHIN_SEARCH_BUDGET'),
            previous_primary_preserved_in_source=target in old)

    results=[]
    pending=[]
    for target in targets:
        completed = a.output_dir/'targets'/target/'result.json'
        if a.resume and completed.is_file():
            result = json.loads(completed.read_text(encoding='utf-8'))
            if result.get('target_pdb_id') != target or 'state' not in result:
                raise ValueError(f'INVALID_COMPLETED_TARGET_RESULT:{completed}')
            retry_failed_review = (result['state'] == 'PROVISIONAL_REVIEW'
                                   and (result.get('errors') or result.get('issues')))
            if (result['state'] in TERMINAL_STATES and not retry_failed_review
                    and result.get('review_method') == method):
                results.append(result)
            else:
                pending.append(target)
                print(f'[RESUME_RETRY] target={target} state={result["state"]}', flush=True)
        else:
            pending.append(target)
    if a.resume:
        print(f'[RESUME] completed={len(results)} pending={len(pending)} total={len(targets)}',
              flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(run,t):t for t in pending}
        for job in as_completed(jobs):
            target=jobs[job]
            try: result=job.result()
            except Exception as exc:
                result=dict(target_pdb_id=target,selected=None,state='PROCESSING_INCOMPLETE',
                            errors=[f'{type(exc).__name__}:{exc}'],issues=[])
            results.append(result)
            write_json(a.output_dir/'targets'/target/'result.json',result)
            print(f"[APO_REPAIR] {len(results)}/{len(targets)} {target} {result['state']}",flush=True)
    from collections import Counter
    results.sort(key=lambda r:r['target_pdb_id'])
    write_jsonl(a.output_dir/'target_results.jsonl',results)
    output_primary = ('provisional_primary_pairs.jsonl' if a.posebusters_targets
                      else 'merged_primary_pairs.jsonl')
    write_jsonl(a.output_dir/output_primary,[r['selected'] for r in results if r['selected']])
    summary=dict(target_n=len(results),states=dict(Counter(r['state'] for r in results)),
                 review_only=a.review_only,
                 error_target_n=sum(bool(r['errors']) for r in results),
                 issue_target_n=sum(bool(r['issues']) for r in results),
                 semantics=('Bounded native-site rescue; NATIVE_SITE_READY is reference-context/assembly-supported, not chemically empty.'
                            if a.final_rescue else 'Uniform ASU screening; SCREEN_EMPTY is not full biological assembly admission. No source deletion.'),
                 limitations=['Component roles and biological assembly still require evidence; overlap is geometric triage, not chemistry proof.',
                              'Reference issues such as 8J79 are preserved, not silently substituted.'])
    write_json(a.output_dir/'summary.json',summary)
    print(summary,flush=True)
    # Per-target failures are durable review states and must not discard a completed batch.
    return 0

if __name__=='__main__':
    raise SystemExit(main())
