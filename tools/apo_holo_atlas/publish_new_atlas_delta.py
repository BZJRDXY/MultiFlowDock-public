"""Publish an immutable new-source Atlas delta from mature audited assessments."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

from acquire_sources import publish_json, stamp, source_lock
from publish_verified_collection_view import delivery_index


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def exact_identity(metadata, folder):
    sr=metadata["source_record"]
    annotation=sr.get("annotation",{})
    required=("holo_asset","apo_asset","holo_assembly","apo_assembly","chain_mapping")
    if any(not metadata.get(x) for x in required) or not annotation.get("ligand_instance_chains"):
        return None
    mapping=folder/"residue_mapping.tsv"
    if not mapping.is_file():return None
    return dict(holo_version_asset=metadata["holo_asset"],apo_version_asset=metadata["apo_asset"],
        holo_assembly=metadata["holo_assembly"],apo_assembly=metadata["apo_assembly"],
        complete_target_instances=sorted(annotation["ligand_instance_chains"]),
        selected_holo_receptor_instances=sorted(annotation.get("ligand_protein_chains_asym_id") or annotation.get("system_protein_chains_asym_id") or []),
        selected_apo_instances=sorted(sr.get("link",{}).get("source_chain_instances") or [sr.get("link",{}).get("source_chain_instance")]),
        ligand_ccd=annotation.get("ligand_ccd_code"),
        holo_altloc=metadata.get("holo_calculation_altloc"),apo_altloc=metadata.get("apo_calculation_altloc"),
        ligand_altloc=metadata.get("ligand_altloc"),
        mapped_chains=sorted((x["holo_chain"],x["apo_chain"]) for x in metadata["chain_mapping"]),
        exact_residue_correspondence=mapping.read_text(encoding="utf-8"))


def publish(root, processing, parent, receipt_path, output_name):
    receipt=read(receipt_path)
    if receipt["state"]!="COMPLETE":raise RuntimeError("Processing receipt is not complete")
    assessment=Path(receipt["assessment"])
    records=read(assessment)["records"]
    if len({x["candidate_id"] for x in records})!=len(records):
        raise RuntimeError("Duplicate candidate in processing result")
    staging=processing/"staging"/output_name
    target=root/"releases"/output_name
    if target.exists() or staging.exists():raise FileExistsError(output_name)
    staging.mkdir(parents=True)
    baseline={x["candidate_id"]:(x,str(assessment.relative_to(root))) for x in records}
    view=target/"processing_view.json"
    index=staging/"index"
    inventory=delivery_index(root,index,baseline,{},[str(receipt_path.relative_to(root))],view)
    groups={}
    kinds=Counter()
    examples=[]
    with (staging/"source_index.jsonl").open("x",encoding="utf-8") as output:
        for record in records:
            metadata=read(root/record["metadata"])
            folder=(root/record["metadata"]).parent
            source=metadata["source_record"]
            assets={n:dict(path=str((folder/n).relative_to(root)),bytes=(folder/n).stat().st_size)
                for n in ("apo_protein.cif","holo_protein.cif","ligand_observed.cif","residue_mapping.tsv","ligand_atom_mapping.tsv","environment.cif","ligand_bound.sdf","apo_to_holo_transform.json")
                if (folder/n).is_file()}
            status=record["collection_status"]
            if status=="可收录":
                if record["coordinate_status"]!="PASS" or record["relation_support"]!="SUPPORTED" or record["site_occupancy_status"] not in ("SITE_APO_SUPPORTED","SITE_APO_WITH_ENVIRONMENT"):
                    raise RuntimeError("Accepted row lacks required mature evidence")
                if any(n not in assets for n in ("apo_protein.cif","holo_protein.cif","ligand_observed.cif","residue_mapping.tsv")):
                    raise RuntimeError("Accepted structure delivery incomplete")
                identity=exact_identity(metadata,folder)
                if identity is not None:
                    key=json.dumps(identity,sort_keys=True,separators=(",",":"))
                    group=groups.setdefault(key,dict(identity=identity,candidate_ids=[],sources=[]))
                    group["candidate_ids"].append(record["candidate_id"])
                    group["sources"].append(dict(source=record["source"],candidate_id=record["candidate_id"],
                        reference=source.get("download_source_reference",source.get("production_source_reference"))))
                kinds[source.get("scope","UNCLASSIFIED_SOURCE")]+=1
            row=dict(candidate_id=record["candidate_id"],source=record["source"],collection_status=status,
                relation_support=record["relation_support"],site_occupancy_status=record["site_occupancy_status"],
                graph_status=record["graph_status"],source_reference=source.get("download_source_reference",source.get("production_source_reference")),
                raw_version_assets={role:metadata.get(role+"_asset") for role in ("apo","holo")},
                coordinate_assets=assets,metadata_ref=record["metadata"],assessment_ref=str(assessment.relative_to(root)),
                native_audit_ref=str((folder.parent/"coordinate_audit.json").relative_to(root)),
                scope=source.get("scope","UNCLASSIFIED_SOURCE"),quality_flags=record.get("annotations",[]),
                topology_evidence=dict(chemistry=metadata.get("chemistry"),graph_status=record["graph_status"],
                    scope="Observed complete selected instances retained; graph_pending/partial is not a claim of fully resolved chemical graph"))
            output.write(json.dumps(row,ensure_ascii=False)+"\n")
            if status=="可收录" and len(examples)<3:examples.append(row)
    with (staging/"canonical_pairs.jsonl").open("x",encoding="utf-8") as output:
        for group in groups.values():output.write(json.dumps(group,ensure_ascii=False)+"\n")
    publish_json(staging/"processing_view.json",dict(parent_release=str(parent),incremental_source_requests=len(records),
        scientific_policy_unchanged=True,scope="Append candidate-ID delta only; parent remains immutable; strict exact equivalence among this delta, no global cross-source independence claim"))
    readchecks=[]
    import gemmi
    for example in examples:
        counts={}
        for role in ("apo_protein.cif","holo_protein.cif","ligand_observed.cif"):
            p=root/example["coordinate_assets"][role]["path"]
            block=gemmi.cif.read(str(p)).sole_block()
            counts[role]=len(block.find_values("_atom_site.id"))
            if not counts[role]:raise RuntimeError("Read example has no observed atoms")
        readchecks.append(dict(candidate_id=example["candidate_id"],coordinate_atom_counts=counts))
    publish_json(staging/"read_example.json",dict(checked_at=stamp(),verification="PASS",records=readchecks,
        command="python read_atlas_dataset_record.py --root ROOT --release RELEASE --candidate-id ID --check",
        location="Actual structures remain server-side under the original dataset root; this delta contains resolvable relative references"))
    report=dict(completed_at=stamp(),state="COMPLETE",parent_release=str(parent),release=str(target),
        source_requests=len(records),collection_counts=inventory["collection_counts"],
        accepted_kind_counts=dict(kinds),strict_exact_pairs_in_delta=len(groups),
        canonical_scope="Within this delta only; unresolved equivalence retained and parent-wide canonical merging not claimed",
        existing_accepted_relations_preserved=True,read_examples=readchecks,
        processing_receipt=str(receipt_path),code_scope="Only scheduling/publication; original native audit and scientific decisions reused unchanged")
    publish_json(staging/"release_complete.json",report)
    with source_lock(processing/"publish.lock"):
        if target.exists():raise FileExistsError(target)
        staging.rename(target)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--processing",type=Path,required=True)
    p.add_argument("--parent",type=Path,required=True);p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--name",required=True);a=p.parse_args()
    print(json.dumps(publish(a.root,a.processing,a.parent,a.receipt,a.name),ensure_ascii=False))


if __name__=="__main__":main()

