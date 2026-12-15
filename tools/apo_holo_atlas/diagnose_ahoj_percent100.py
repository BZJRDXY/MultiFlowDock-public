"""Bounded four-case DBREF diagnostic; never changes the production apo gate."""
import argparse
import collections
import copy
import json
import subprocess
import sys
from pathlib import Path

import requests

from acquire_sources import publish_json, stamp
from extract_pilot import atom_rows, extract, full_sequence, map_sequence
from review_pilot_relations import raw_block


def references(block, author):
    category = block.get_mmcif_category('_struct_ref_seq.')
    results = []
    for i, strand in enumerate(category.get('pdbx_strand_id', [])):
        if strand != author:
            continue
        keys = ('seq_align_beg', 'seq_align_end', 'db_align_beg', 'db_align_end')
        values = [int(category[k][i]) for k in keys]
        if values[1]-values[0] != values[3]-values[2]:
            raise ValueError('Nonlinear DBREF range requires separate verification')
        if any(category.get(k, [None]*len(category['pdbx_strand_id']))[i] not in (None, '', '.', '?')
               for k in ('pdbx_seq_align_beg_ins_code','pdbx_seq_align_end_ins_code',
                         'pdbx_db_align_beg_ins_code','pdbx_db_align_end_ins_code')):
            raise ValueError('DBREF insertion code requires separate verification')
        results.append(dict(accession=category['pdbx_db_accession'][i], label_begin=values[0], label_end=values[1],
                            reference_begin=values[2], reference_end=values[3]))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--input-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    selected = json.loads((args.input_run/'selection.json').read_text())
    if len(selected) != 4:
        raise ValueError('This diagnostic is bounded to the four frozen source records')
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(created_at=stamp(),command=sys.argv,code=str(Path(__file__).parent),
                  science_scope='Unique native context chain anchored by source query plus explicit deposited DBREF; apo gate unchanged')
    publish_json(args.output/'execution_config.json',config)
    (args.output/'diagnostic_source.py').write_text(Path(__file__).read_text(),encoding='utf-8')
    records, diagnostics = [], []
    with requests.Session() as session:
        for i,item in enumerate(selected,1):
            original = item['baseline']
            previous_folder = args.input_run/'batches/fixed-four'/f'relation-{i:04d}'
            metadata = json.loads((previous_folder/'metadata.json').read_text())
            source = copy.deepcopy(metadata['source_record'])
            hb, ab = raw_block(str(args.root/metadata['holo_asset'])), raw_block(str(args.root/metadata['apo_asset']))
            hr, ar = atom_rows(hb), atom_rows(ab)
            hm, am = metadata['holo_assembly']['model'], metadata['apo_assembly']['model']
            hr = [r for r in hr if r.get('pdbx_PDB_model_num','1')==hm]
            ar = [r for r in ar if r.get('pdbx_PDB_model_num','1')==am]
            query_pair = source['query_chain_recovery_scope']['recovered_source_declared_query_pair']
            used = {query_pair[1]}
            missing_chains = source['query_chain_recovery_scope']['unmapped_holo_group']
            options, proofs = {}, {}
            for hc in missing_chains:
                hoperator = metadata['holo_assembly']['operators'][hc]
                holo_rows = [r for r in hr if r['label_asym_id']==hoperator['source_asym_id']]
                href = references(hb,hoperator['source_auth_asym_id'])
                possible = []
                for asym,role in source['apo_chain_role_annotations'].items():
                    ac = '1.'+asym
                    if ac in used or role.get('chain_is_ligand_like') is not False or role.get('chain_receptor_type')!='protein':
                        continue
                    apo_rows = [r for r in ar if r['label_asym_id']==asym]
                    if not apo_rows:
                        continue
                    aref = references(ab,apo_rows[0]['auth_asym_id'])
                    shared = [(h,a) for h in href for a in aref if h['accession']==a['accession']]
                    if len(shared)!=1:
                        continue
                    h,a = shared[0]
                    mapping,_ = map_sequence(ab,apo_rows,hb,holo_rows)
                    contacts = [k for k in original['site_mapping_evidence']['missing_contact_residues'] if k[0]==hc]
                    expected = {}
                    for key in contacts:
                        label = int(key[1]);reference = h['reference_begin']+label-h['label_begin']
                        if not h['label_begin']<=label<=h['label_end'] or not a['reference_begin']<=reference<=a['reference_end']:
                            break
                        apo_label = str(a['label_begin']+reference-a['reference_begin'])
                        if mapping.get(str(label))!=apo_label:
                            break
                        expected[str(label)] = apo_label
                    else:
                        if contacts:
                            possible.append(ac)
                            proofs[(hc,ac)] = dict(holo_reference=h,apo_reference=a,contact_mapping=expected,
                                sequence_differences_preserved=True,scope='Deposited common reference region, not exact complete SEQRES')
                options[hc] = sorted(possible)
            counts = collections.Counter(v[0] for v in options.values() if len(v)==1)
            pairs = [(hc,v[0]) for hc,v in options.items() if len(v)==1 and counts[v[0]]==1]
            if len(pairs)!=len(missing_chains):
                raise ValueError('No complete unique deposited-reference context: '+source['candidate_id'])
            source['link']['source_chain_instances'].extend(ac for _,ac in pairs)
            source['link']['declared_holo_apo_chain_pairs'].extend(pairs)
            source['reference_context_chain_recovery'] = dict(recovered_pairs=pairs,options=options,
                proofs=[dict(holo=hc,apo=ac,**proofs[(hc,ac)]) for hc,ac in pairs],
                basis='Explicit same deposited reference accession/range, source receptor role, query-anchored unique remaining native ASU chain, existing sequence mapping agrees for every contact',
                original_source_link=copy.deepcopy(metadata['source_record']['link']),
                scope='Experimental chain correspondence only; original source group retained; no symmetry copy or biological assembly claim')
            folder = args.output/f'relation-{i:04d}'
            folder.mkdir()
            result = extract(source,args.root,folder,session)
            result['reasons'] = sorted(set(result['reasons']+['SOURCE_DBREF_ANCHORED_NATIVE_CONTEXT_CHAIN_RECOVERED']))
            publish_json(folder/'metadata.json',result)
            records.append(dict(candidate_id=result['candidate_id'],source=result['source'],status=result['status'],
                directory=str(folder.relative_to(args.root)),error=None,reasons=result['reasons']))
            diagnostics.append(dict(candidate_id=result['candidate_id'],recovered_pairs=pairs,
                reference_proofs=source['reference_context_chain_recovery']['proofs'],
                original_declared_holo_group=source['query_chain_recovery_scope']['original_holo_group'],
                upstream_counts={k:source['upstream'][k] for k in ('#resis5','#resis3','%mapped_obs','aln_q_chains','chains3','pocket_len')}))
    publish_json(args.output/'summary.json',dict(completed_at=stamp(),selected=len(records),records=records,engineering_only=True))
    publish_json(args.output/'reference_diagnostic.json',dict(checked_at=stamp(),records=diagnostics))
    code = Path(__file__).parent
    for command in ([sys.executable,str(code/'audit_pilot.py'),'--root',str(args.root),'--pilot',str(args.output),'--output',str(args.output/'coordinate_audit.json')],
                    [sys.executable,str(code/'review_pilot_relations.py'),'--root',str(args.root),'--pilot',str(args.output),'--baseline',str(args.output),'--output',str(args.output/'collection_assessment')]):
        subprocess.run(command,check=True)


if __name__ == '__main__':
    main()
