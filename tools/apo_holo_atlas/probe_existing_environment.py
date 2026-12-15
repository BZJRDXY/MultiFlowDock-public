"""Four native connection diagnostics; never assigns environment/occupancy labels."""
import argparse
import csv
import json
from pathlib import Path
import resource
import time
import gemmi
import numpy as np
import extract_pilot as ex
import review_pilot_relations as rv
from acquire_sources import publish_json,stamp


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def atomkey(row):return (row['label_asym_id'],row['label_seq_id'],row['label_atom_id'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args();start=time.monotonic();cpu=time.process_time();out=a.work/'environment_probe4';out.mkdir(exist_ok=False)
    current59=read(a.work/'trace/current59_evidence.json');screen=read(a.work/'current_screen/screening.json')
    first=current59['examples'][0];chosen=[dict(candidate_id=first['candidate_id'],metadata_ref=first['metadata_ref'],assessment_ref=first['assessment_ref'],reason='Current59 GLU role unknown; do not assume a free amino-acid component is harmless')]
    for entry,target in [('3e3l','PDP'),('1enq','MN'),('1enq','CA')]:
        group=next(g for g in screen['top_nonpolymer_units'] if Path(g['apo_asset']).name.startswith(entry+'_'))
        example=next((e for e in group['examples'] if e['target_ccd']==target),group['examples'][0]);chosen.append(dict(example,reason='Shared foreign-component unit; explicit deposited connection evidence only'))
    publish_json(out/'selection.json',dict(frozen_at=stamp(),records=chosen,scope='Before new native connection results; no outcome-based replacements'))
    records=[];assets=set()
    for item in chosen:
        m=read(a.root/item['metadata_ref']);rec=next(x for x in read(a.root/item['assessment_ref'])['records'] if x['candidate_id']==item['candidate_id']);folder=(a.root/item['metadata_ref']).parent;sr=m['source_record'];ann=sr['annotation']
        hb=rv.raw_block(str(a.root/m['holo_asset']));ab=rv.raw_block(str(a.root/m['apo_asset']));assets.update((m['holo_asset'],m['apo_asset']))
        lig=ex.heavy(ex.atom_rows(gemmi.cif.read(str(folder/'ligand_observed.cif')).sole_block()));target_instances=sorted({v['label_asym_id'] for v in lig});hparts=set();hrecords=[]
        if len(target_instances)==1:
            hparts,hrecords=rv.deposited_partners(hb,m['holo_assembly'],target_instances[0],lig[0]['auth_seq_id'],m['mapped_holo_chains'])
        with (folder/'residue_mapping.tsv').open() as f:maps=list(csv.DictReader(f,delimiter='\t'))
        mapping={(v['holo_chain_instance'],v['holo_label_seq']):(v['apo_chain_instance'],v['apo_label_seq']) for v in maps if v['correspondence']!='missing'}
        translated={(mapping[(c,s)][0],mapping[(c,s)][1],at) for c,s,at in hparts if (c,s) in mapping}
        whole_partner_map=bool(hparts) and len(translated)==len(hparts)
        apochains=sorted({p['apo_chain'] for p in m['chain_mapping']});rows=[]
        ah,hh=(ex.conformer(ex.atom_rows(gemmi.cif.read(str(folder/n)).sole_block()))[0] for n in ('apo_protein.cif','holo_protein.cif'));alook={atomkey(v):v for v in ah};hlook={atomkey(v):v for v in hh};araw=None
        for env in rec.get('mapped_site_environment') or []:
            if env.get('environment_role')=='structural_receptor_polymer':continue
            ac=env['chain_instance'];apart,arecords=rv.deposited_partners(ab,m['apo_assembly'],ac,env['auth_seq'],apochains)
            same=whole_partner_map and bool(apart) and apart==translated;distance=None;fit_rmsd=None;foreign_atoms=None
            if same and len(lig)==1 and len(hparts)>=3:
                x=[];y=[]
                for hc,seq,atom in sorted(hparts):
                    pc,ps=mapping[(hc,seq)];hrow=hlook.get((hc,seq,atom));arow=alook.get((pc,ps,atom))
                    if hrow and arow:x.append(ex.xyz([arow])[0]);y.append(ex.xyz([hrow])[0])
                if len(x)>=3:
                    x,y=np.array(x),np.array(y);xc,yc=x-x.mean(0),y-y.mean(0);u,_,vh=np.linalg.svd(xc.T@yc);rot=vh.T@np.diag([1,1,np.linalg.det(vh.T@u.T)])@u.T;trans=y.mean(0)-rot@x.mean(0);fit_rmsd=float(np.sqrt(np.mean(np.sum((x@rot.T+trans-y)**2,axis=1))))
                    if araw is None:araw=ex.atom_rows(ab)
                    op=m['apo_assembly']['operators'][ac];foreign=[v for v in araw if v['label_asym_id']==op['source_asym_id'] and str(v['auth_seq_id'])==str(env['auth_seq']) and v.get('pdbx_PDB_model_num','1')==m['apo_assembly']['model'] and v['label_comp_id']==env['component'] and v['type_symbol'].upper() not in ('H','D')];foreign_atoms=len(foreign)
                    if len(foreign)==1:
                        native=np.array(op['rotation'])@ex.xyz(foreign)[0]+np.array(op['translation']);distance=float(np.linalg.norm(rot@native+trans-ex.xyz(lig)[0]))
            rows.append(dict(component=env['component'],chain_instance=ac,auth_seq=env['auth_seq'],original_role=env.get('environment_role'),apo_binding_partners=sorted(apart),apo_deposited_connections=arecords,same_complete_mapped_binding_partner_set=same,target_differs_from_component=env['component']!=ann['ligand_ccd_code'],local_coordinating_atom_fit_rmsd_angstrom=fit_rmsd,aligned_single_atom_center_distance_angstrom=distance,foreign_observed_atoms=foreign_atoms))
        records.append(dict(candidate_id=item['candidate_id'],source=m['source'],source_protein_identity=rec.get('protein_identity_annotations'),relation_type=rec.get('relation_type'),target_ccd=ann['ligand_ccd_code'],target_observed_heavy_atoms=len(lig),holo_asset=m['holo_asset'],apo_asset=m['apo_asset'],holo_title=hb.get_mmcif_category('_struct.').get('title'),apo_title=ab.get_mmcif_category('_struct.').get('title'),current_site=rec['site_occupancy_status'],current_reason=rec.get('occupancy_review_reasons'),complete_visible_site=rec['site_mapping_evidence']['complete_visible_selected_site'],holo_target_binding_partners=sorted(hparts),holo_target_deposited_connections=hrecords,all_target_partners_mapped=whole_partner_map,translated_target_binding_partners=sorted(translated),foreign_components=rows))
    report=dict(completed_at=stamp(),records=records,distinct_existing_version_assets=len(assets),cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,scope='Native deposited covalent/metal connections and diagnostic local-frame fit only, no identity/chain/RMSD selection or labels changed. Different-component same-site competition or structural-environment semantics require coordinator review. No native coordinate export, fabrication or full-population scan.')
    publish_json(out/'connection_evidence.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
