"""Inspect only the two fixed mixed-receptor controls; no label changes."""
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import requests
from scipy.spatial import cKDTree
import extract_pilot as ex
from existing_evidence_runtime import OfflineRuntime


def main():
    root,work=map(Path,sys.argv[1:]);t=time.process_time();start=time.monotonic();runtime=OfflineRuntime(root)
    selected=[x for x in json.loads((work/'representatives32_v2.json').read_text())['records']if x['representative_role']=='mixed_receptor_boundary_control']
    assert len(selected)==2
    details=[]
    with requests.Session() as session:
        for x in selected:
            m=json.loads((root/x['metadata_ref']).read_text());sr=m['source_record'];ann=sr['annotation']
            b,_=ex.source_block(root,sr['holo_entry'],sr['holo_revision'],session)
            proteins=ann.get('ligand_protein_chains_asym_id')or ann['system_protein_chains_asym_id'];target=ann['ligand_instance_chains']
            chains,assembly=ex.assembly(b,ann['system_biounit_id'],proteins+target)
            poly=b.get_mmcif_category('_entity_poly.');types=dict(zip(poly.get('entity_id',[]),poly.get('type',[])))
            lig=ex.heavy([a for c in target for a in chains[c]]);tree=cKDTree(ex.xyz(lig));contacts=[]
            for c,values in chains.items():
                if c in target or not values:continue
                kind=types.get(values[0]['label_entity_id'])
                if kind is None:continue
                heavy=ex.heavy(values)
                if not heavy:continue
                distance=float(np.min(tree.query(ex.xyz(heavy))[0]))
                if distance<=4.5:contacts.append(dict(chain=c,polymer_type=kind,minimum_heavy_distance=distance,source_declared_receptor=c in proteins))
            details.append(dict(candidate_id=x['candidate_id'],source_target=ann['ligand_ccd_code'],source_is_ion=ann.get('ligand_is_ion'),model=assembly['model'],assembly=assembly['assembly_id'],contacts_4_5A=contacts,declared_receptor_types={c:types.get(chains[c][0]['label_entity_id'])for c in proteins},label_unchanged=True))
            runtime.guard()
    out=dict(details=details,native_relation_audits=2,cpu_seconds=time.process_time()-t,wall_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,scope='Fixed source assembly/model/complete observed ion target; actual contact identity diagnostic only, not a protein docking dataset admission.')
    with (work/'mixed_contacts2.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(out),flush=True)


if __name__=='__main__':main()
