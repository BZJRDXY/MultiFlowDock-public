"""Apply the existing four-case deposited-reference context mechanism unchanged."""
import collections
import copy
from diagnose_ahoj_percent100 import references
from extract_pilot import atom_rows, map_sequence, source_block


def recover(source, original_assessment, root, session):
    scope=source.get('query_chain_recovery_scope')
    if not scope:return source
    link=source['link'];used=set(link['source_chain_instances']);mapped={h for h,a in link['declared_holo_apo_chain_pairs']}
    contacts=original_assessment.get('site_mapping_evidence',{}).get('missing_contact_residues',[])
    missing=[hc for hc in scope['unmapped_holo_group'] if hc not in mapped and any(k[0]==hc for k in contacts)]
    if not missing:return source
    hb,_=source_block(root,source['holo_entry'],source['holo_revision'],session);ab,_=source_block(root,source['apo_entry'],source['apo_revision'],session)
    hr,ar=atom_rows(hb),atom_rows(ab);hm,am=hr[0].get('pdbx_PDB_model_num','1'),ar[0].get('pdbx_PDB_model_num','1')
    hr=[r for r in hr if r.get('pdbx_PDB_model_num','1')==hm];ar=[r for r in ar if r.get('pdbx_PDB_model_num','1')==am]
    options,proofs={},{}
    for hc in missing:
        hrows=[r for r in hr if r['label_asym_id']==hc.split('.',1)[1]]
        if not hrows:options[hc]=[];continue
        try:href=references(hb,hrows[0]['auth_asym_id'])
        except ValueError:options[hc]=[];continue
        possible=[]
        for asym,role in source['apo_chain_role_annotations'].items():
            ac='1.'+asym
            if ac in used or role.get('chain_is_ligand_like') is not False or role.get('chain_receptor_type')!='protein':continue
            arows=[r for r in ar if r['label_asym_id']==asym]
            if not arows:continue
            try:
                aref=references(ab,arows[0]['auth_asym_id']);shared=[(h,a) for h in href for a in aref if h['accession']==a['accession']]
                if len(shared)!=1:continue
                h,a=shared[0];mapping,_=map_sequence(ab,arows,hb,hrows)
            except ValueError:continue
            expected={};relevant=[k for k in contacts if k[0]==hc]
            for key in relevant:
                label=int(key[1]);reference=h['reference_begin']+label-h['label_begin']
                if not h['label_begin']<=label<=h['label_end'] or not a['reference_begin']<=reference<=a['reference_end']:break
                apo_label=str(a['label_begin']+reference-a['reference_begin'])
                if mapping.get(str(label))!=apo_label:break
                expected[str(label)]=apo_label
            else:
                if relevant:
                    possible.append(ac);proofs[(hc,ac)]=dict(holo_reference=h,apo_reference=a,contact_mapping=expected,sequence_differences_preserved=True)
        options[hc]=sorted(possible)
    counts=collections.Counter(v[0] for v in options.values() if len(v)==1)
    pairs=[(hc,v[0]) for hc,v in options.items() if len(v)==1 and counts[v[0]]==1]
    source['reference_context_chain_recovery']=dict(recovered_pairs=pairs,options=options,
        proofs=[dict(holo=hc,apo=ac,**proofs[(hc,ac)]) for hc,ac in pairs],original_source_link=copy.deepcopy(link),
        basis='Explicit same deposited reference accession/range, source receptor role, query-anchored unique remaining native ASU chain, existing sequence mapping agrees for every contact',
        scope='Existing approved20261013 DBREF policy; partial unmatched chains remain UNKNOWN, no RMSD selection or biological assembly claim')
    link['source_chain_instances'].extend(ac for hc,ac in pairs);link['declared_holo_apo_chain_pairs'].extend(pairs)
    return source
