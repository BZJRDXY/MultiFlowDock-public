"""Task-local PLINDER context proposals under the existing strict chain rules.

Preserve the verified source-linked anchor, enumerate the original complete
assembly, and require a unique unused protein copy. No spatial chain choice.
Final extraction/audit/site classification always runs independently.
"""
import collections
import copy
import functools
import json
import os
from pathlib import Path
import resource
import sys
import time

import requests
import extract_pilot as ex
import run_existing_evidence as replay
from existing_evidence_runtime import OfflineRuntime
from diagnose_ahoj_percent100 import references
from acquire_sources import publish_json, source_lock


def read(p):
    return json.loads(p.read_text())


def prefilter(root, work):
    start, cpu = time.monotonic(), time.process_time()
    cohort = read(work / 'plinder47_fixed.json')['records']
    assert len(cohort) <= 64
    runtime = OfflineRuntime(root)
    decisions, selected = [], []

    @functools.lru_cache(maxsize=16)
    def assessment(ref):
        return {x['candidate_id']: x for x in read(root / ref)['records']}

    @functools.lru_cache(maxsize=16)
    def native(path, entry, major, minor, assembly, session):
        block, found = ex.source_block(root, entry, dict(
            source_mmcif_major_revision=major, source_mmcif_minor_revision=minor), session)
        assert found == path
        # Every assembly instance participates in ambiguity checks; the old
        # 12A context view is insufficient to prove global uniqueness.
        chains, info = ex.assembly(block, assembly)
        return block, chains, info

    with source_lock(work / 'plinder_prefilter.lock'), requests.Session() as session:
        for x in cohort:
            d = dict(candidate_id=x['candidate_id'], status='UNRESOLVED')
            decisions.append(d)
            try:
                old = read(root / x['metadata_ref'])
                rec = assessment(x['assessment_ref'])[x['candidate_id']]
                site = rec.get('site_mapping_evidence') or {}
                if site.get('missing_contact_atoms'):
                    raise ValueError('EXISTING_MAPPED_CONTACT_ATOMS_MISSING_NO_REPLAY_GAIN')
                if any('AMBIGUOUS' in s for s in (rec.get('annotations') or [])):
                    raise ValueError('ANCHOR_CORRESPONDENCE_AMBIGUOUS')
                if rec.get('identity_review_reason') or rec['relation_support'] != 'SUPPORTED':
                    raise ValueError('EXISTING_ANCHOR_NOT_VERIFIED_SUPPORTED')
                sr = old['source_record']
                original = [(v['holo_chain'], v['apo_chain']) for v in old['chain_mapping']]
                assert len(original) == 1 and original[0][1] == sr['link']['source_chain_instance']
                missing = sorted({v[0] for v in site['missing_contact_residues']} - {p[0] for p in original})
                if not missing:
                    raise ValueError('NO_NEW_UNMAPPED_CONTACT_CHAIN')
                for raw in x['raw'].values():
                    if (root / raw['path']).stat().st_size > 12 * 1024**2:
                        raise ValueError('BOUNDED_LARGE_ASSET_DEFERRED_NO_RELABEL')
                facts = {}
                for role in ('holo', 'apo'):
                    raw = x['raw'][role]
                    facts[role] = native(raw['path'], raw['entry'], *raw['revision'],
                                         old[role + '_assembly']['assembly_id'], session)
                    assert facts[role][2]['model'] == old[role + '_assembly']['model']
                    for c, op in old[role + '_assembly']['operators'].items():
                        assert facts[role][2]['operators'][c] == op
                hb, hc, hi = facts['holo']
                ab, ac, ai = facts['apo']
                poly = ab.get_mmcif_category('_entity_poly.')
                protein_entities = {e for e, t in zip(poly.get('entity_id', []), poly.get('type', []))
                                    if t and t.startswith('polypeptide')}
                used = {p[1] for p in original}
                roles = sr['apo_chain_role_annotations']
                options, proofs = {}, {}
                for h in missing:
                    hrows = hc[h]
                    hseq = ex.full_sequence(hb, hrows)[1]
                    exact, dbref = [], []
                    for a, arows in ac.items():
                        if a in used:
                            continue
                        role = roles.get(ai['operators'][a]['source_asym_id'], {})
                        if role.get('chain_is_ligand_like') is not False or role.get('chain_receptor_type') != 'protein':
                            continue
                        if {r['label_entity_id'] for r in arows} - protein_entities:
                            continue
                        try:
                            aseq = ex.full_sequence(ab, arows)[1]
                        except ValueError:
                            continue
                        if aseq == hseq:
                            exact.append(a)
                            proofs[(h, a)] = dict(kind='exact_full_deposited_sequence',
                                holo_operator=hi['operators'][h], apo_operator=ai['operators'][a])
                            continue
                        try:
                            hr = references(hb, hi['operators'][h]['source_auth_asym_id'])
                            ar = references(ab, ai['operators'][a]['source_auth_asym_id'])
                            shared = [(hv, av) for hv in hr for av in ar if hv['accession'] == av['accession']]
                            if len(shared) != 1:
                                continue
                            hv, av = shared[0]
                            mapping, _ = ex.map_sequence(ab, arows, hb, hrows)
                            expected = {}
                            for contact in site['missing_contact_residues']:
                                if contact[0] != h:
                                    continue
                                n = int(contact[1])
                                ref = hv['reference_begin'] + n - hv['label_begin']
                                if not hv['label_begin'] <= n <= hv['label_end'] or not av['reference_begin'] <= ref <= av['reference_end']:
                                    break
                                target = str(av['label_begin'] + ref - av['reference_begin'])
                                if mapping.get(str(n)) != target:
                                    break
                                expected[str(n)] = target
                            else:
                                if expected:
                                    dbref.append(a)
                                    proofs[(h, a)] = dict(kind='deposited_reference_and_per_contact_sequence_agreement',
                                        holo_reference=hv, apo_reference=av, contact_mapping=expected,
                                        holo_operator=hi['operators'][h], apo_operator=ai['operators'][a])
                        except ValueError:
                            continue
                    # Count every scientifically plausible copy, even if one
                    # is exact and another has reference-supported mutations.
                    options[h] = sorted(set(exact + dbref))
                d.update(original_anchor=original, options=options,
                         complete_apo_assembly_instances=len(ac))
                if any(len(v) != 1 for v in options.values()):
                    raise ValueError('NATIVE_CONTEXT_CHAIN_UNAVAILABLE_OR_AMBIGUOUS')
                extra = [(h, v[0]) for h, v in options.items()]
                if len({a for h, a in extra}) != len(extra):
                    raise ValueError('NONINJECTIVE_CONTEXT_CORRESPONDENCE')
                # This bounded bridge only promotes the previously supported
                # native identity-operator range, not new symmetry semantics.
                for h, a in extra:
                    for op in (hi['operators'][h], ai['operators'][a]):
                        if op['rotation'] != [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] or any(abs(v) > 1e-8 for v in op['translation']):
                            raise ValueError('NONIDENTITY_OPERATOR_EXTENSION_NOT_VALIDATED')
                pairs = original + extra
                d.update(status='PROPOSAL', pairs=pairs,
                         proofs=[dict(holo=h, apo=a, **proofs[(h, a)]) for h, a in extra])
                selected.append(dict(x, context_proposal=d))
            except (ValueError, KeyError, AssertionError, OSError) as e:
                d['reason'] = type(e).__name__ + ':' + str(e)
            runtime.guard()
    report = dict(records=decisions, selected=len(selected), counts=dict(collections.Counter(
        x.get('reason', x['status']) for x in decisions)), cpu_seconds=time.process_time() - cpu,
        wall_seconds=time.monotonic() - start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        runtime_counts=dict(runtime.counts), source_population_scanned=len(cohort),
        downloads=0, formal_labels_changed=0)
    publish_json(work / 'plinder_prefilter.json', report)
    publish_json(work / 'plinder_proposals.json', dict(records=selected))
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False))


def run(root, selection, output):
    original_extract = ex.extract
    proposals = {x['candidate_id']: x.get('context_proposal') for x in read(selection)['records']}

    def extract(source, r, folder, session):
        proposal = proposals[source['candidate_id']]
        if proposal:
            assert source['source'] == 'PLINDER'
            source = copy.deepcopy(source)
            original_link = copy.deepcopy(source['link'])
            pairs = proposal['pairs']
            source['link']['declared_holo_apo_chain_pairs'] = pairs
            source['link']['source_chain_instances'] = [a for h, a in pairs]
            source['native_context_chain_recovery'] = dict(
                recovered_pairs=pairs[1:], basis='Unique full original-assembly native sequence/reference context; original anchor unchanged',
                source_proposal=proposal, original_link=original_link)
        return original_extract(source, r, folder, session)

    ex.extract = extract
    sys.argv = ['run_existing_evidence.py', '--root', str(root), '--selection', str(selection),
                '--output', str(output), '--cpu-seconds', '1800']
    replay.main()


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'prefilter':
        prefilter(*map(Path, sys.argv[2:4]))
    elif mode == 'replay':
        run(*map(Path, sys.argv[2:5]))
    else:
        raise ValueError(mode)
