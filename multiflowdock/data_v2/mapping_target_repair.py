"""Stage and validate a TARGET-only PT-V2 mapping repair, never publish in-place.

Reuses exact existing INPUT/seed/ESM payloads. A shared frame transform transports
the existing legal ligand projection; internal torsions are rigid invariants.
No NN, ESM call, conformer sampling, training or raw-coordinate mutation.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from rdkit import Chem
from multiflowdock.coflowdock.apo2mol import Apo2MolFiles, build_apo_holo_sidecars
from multiflowdock.coflowdock.assembly_mapping import PROTOCOL, ACCEPTED_REPAIR_STATES, PROVISIONAL_PROTOCOL
from multiflowdock.chemistry.torsion_v2.identity import canonical_heavy_identity
from multiflowdock.geometry.torsion_geometry import signed_dihedral_from_coords_numpy, wrap_to_pi
from multiflowdock.data_v2_candidate.identity import (
    build_uid, canonical_json_bytes, sha256_bytes, sha256_file, runtime_versions)
from .pt_builder import (
    _align_protein_atom_target_order, _load_canonical_target_from_aidocking_pair,
    _mol_with_xyz, _save_pt_checked, _artifact_entry, _require_protein_mapping_contract)
from .pt_schema_v2 import build_strict_protein_targets, build_ligand_torsion_targets
from .loader import StrictPTV2Loader, _payload_equal
from .contracts import BuildProfile

def transport_frame(xyz, old_r, old_t, new_r, new_t):
    xyz=np.asarray(xyz,dtype=np.float64)
    if xyz.ndim!=2 or xyz.shape[1]!=3:
        raise ValueError("REPAIR_XYZ_SHAPE")
    return (xyz-np.asarray(old_t).reshape(1,3))@np.asarray(old_r)@np.asarray(new_r).T+np.asarray(new_t).reshape(1,3)

def rebuild_one(*, old_root, source_dir, raw_id, stage_root, expected_old_manifest_sha,
                provisional_mapping=None):
    old_root,source_dir,stage_root=map(Path,(old_root,source_dir,stage_root))
    old_dir=old_root/"samples"/raw_id
    old_manifest_path=old_dir/"artifact_manifest.json"
    if sha256_file(old_manifest_path)!=expected_old_manifest_sha:
        raise ValueError("OLD_SAMPLE_CHANGED_BEFORE_REBUILD")
    old=json.loads(old_manifest_path.read_text())
    root=json.loads((old_root/"root_manifest.json").read_text())
    def read(rel):
        return torch.load(old_dir/rel,map_location="cpu",weights_only=True)
    # Verify every source artifact before reuse.
    for entry in old["artifacts"]:
        if sha256_file(old_dir/entry["relative_path"])!=entry["content_sha256"]:
            raise ValueError("OLD_ARTIFACT_CORRUPT:"+entry["relative_path"])
    graph=read("input/graph.pt");atoms=read("input/protein_atom_input.pt")
    flex=read("input/protein_flex_topology_input.pt")
    old_target=read("target/target_graph.pt")
    old_prov=read("target/alignment_target_provenance.pt")
    raw_mol=Chem.SDMolSupplier(str(source_dir/"input/ligand_identity.sdf"),removeHs=False)[0]
    canonical,ident=canonical_heavy_identity(raw_mol)
    if ident.identity_uid!=old["ligand_identity_uid"] or ident.atom_order_uid!=old["ligand_atom_order_uid"]:
        raise ValueError("REPAIR_WOULD_CHANGE_LIGAND_CHEMICAL_IDENTITY_OR_ATOM_ORDER")
    canonical=_mol_with_xyz(canonical,np.asarray(graph["lig_atom_pos_seed"]))
    raw_target=_load_canonical_target_from_aidocking_pair(
        identity_sdf=source_dir/"input/ligand_identity.sdf",
        target_sdf=source_dir/"target/ligand_holo_target.sdf",
        canonical_reference_mol=canonical,
        canonical_to_artifact_atom=graph["ligand_canonical_heavy_to_artifact_atom"],
        expected_identity_uid=old["ligand_identity_uid"],
        expected_artifact_atom_order_uid=graph["aidocking_ligand_artifact_atom_order_uid"])
    alignment,bridge,qc,ligand_new=build_apo_holo_sidecars(
        files=Apo2MolFiles(sample_dir=source_dir,complex_id=raw_id,
            apo_prot=source_dir/"input/apo.pdb",holo_prot=source_dir/"target/holo.pdb",
            ligand_sdf=source_dir/"target/ligand_holo_target.sdf"),
        apo_graph_res_ids=graph["prot_res_ids"],ligand_mol_holo=raw_target,
        protein_atom_scope="heavy",provisional_mapping=provisional_mapping)
    evidence=alignment["mapping_assembly_evidence"]
    provisional=provisional_mapping is not None
    repair_protocol=PROVISIONAL_PROTOCOL if provisional else PROTOCOL
    if not provisional and (not evidence.get("changed") or evidence["status"] not in ACCEPTED_REPAIR_STATES):
        raise ValueError("TARGET_REBUILD_NOT_AN_ACCEPTED_UNIQUE_REPAIR")
    if provisional and (evidence.get('protocol')!=PROVISIONAL_PROTOCOL or evidence.get('status')!='HEURISTIC_PROVISIONAL_CANDIDATE'):
        raise ValueError('PROVISIONAL_REBUILD_METADATA_MISMATCH')
    alignment,bridge=_align_protein_atom_target_order(
        protein_atom_input=atoms,alignment=alignment,bridge=bridge)
    _require_protein_mapping_contract(qc)
    endpoint,provenance=build_strict_protein_targets(atom_input=atoms,flex_input=flex,alignment=alignment)
    new_target=copy.deepcopy(old_target)
    old_r=np.asarray(old_prov["target_alignment_R"],dtype=np.float64)
    old_t=np.asarray(old_prov["target_alignment_t"],dtype=np.float64)
    new_r=np.asarray(provenance["target_alignment_R"],dtype=np.float64)
    new_t=np.asarray(provenance["target_alignment_t"],dtype=np.float64)
    for r in (old_r,new_r):
        if abs(np.linalg.det(r)-1)>1e-4 or not np.allclose(r.T@r,np.eye(3),atol=1e-4):
            raise ValueError("REPAIR_ALIGNMENT_NOT_PROPER_RIGID")
    measured=transport_frame(old_target["target_lig_atom_pos_holo_apo"],old_r,old_t,new_r,new_t)
    direct=np.asarray(ligand_new.GetConformer().GetPositions())
    bridge_error=float(np.abs(measured-direct).max())
    if bridge_error>1e-3:
        raise ValueError("REPAIR_SHARED_PROTEIN_LIGAND_FRAME_MISMATCH:"+str(bridge_error))
    new_target["target_lig_atom_pos_holo_apo"]=direct.astype(np.float32)
    for key in ["target_lig_atom_pos_reachable_projection"]:
        new_target[key]=transport_frame(old_target[key],old_r,old_t,new_r,new_t).astype(np.float32)
    reach=copy.deepcopy(old_target["torsion_v2_reachability"])
    transported=transport_frame(reach["optimized_xyz"],old_r,old_t,new_r,new_t)
    reach["optimized_xyz"]=tuple(tuple(float(v) for v in x) for x in transported)
    topology=read("input/torsion_v2_topology.pt")
    quads=np.asarray(topology['torsion_v2_dihedral_quads'],dtype=np.int64)
    rounding_delta=0.
    if len(quads):
        st,sv=signed_dihedral_from_coords_numpy(np.asarray(graph['lig_atom_pos_seed'],dtype=np.float64),quads)
        nt,nv=signed_dihedral_from_coords_numpy(direct.astype(np.float32).astype(np.float64),quads)
        if not np.array_equal(sv,np.asarray(reach['seed_geometry_valid_mask'],dtype=bool)) or not np.array_equal(nv,np.asarray(reach['target_geometry_valid_mask'],dtype=bool)):
            raise ValueError('REPAIR_FRAME_ROUNDING_CHANGED_TORSION_VALIDITY')
        delta=wrap_to_pi(nt-st)
        rounding_delta=float(np.abs(wrap_to_pi(delta-np.asarray(reach['target_delta_rad'])))[sv&nv].max()) if (sv&nv).any() else 0.
        if rounding_delta>1e-3:raise ValueError('REPAIR_FRAME_ROUNDING_TOO_LARGE:'+str(rounding_delta))
        reach['target_delta_rad']=tuple(float(v) for v in delta)
    new_target["torsion_v2_reachability"]=reach
    # Recompute measured torsion labels through the production builder. Even a
    # rigid frame change can cross float32/periodic representation boundaries;
    # copying the old angle array would fail the strict target-consistency gate.
    new_target.update(build_ligand_torsion_targets(
        topology, graph["lig_atom_pos_seed"],
        direct.astype(np.float32), reach))
    # Internal targets/valid masks and legal projection error are invariant under
    # the SAME global transform applied to measured and projected ligand.
    old_err=float(np.sqrt(np.square(np.asarray(old_target["target_lig_atom_pos_reachable_projection"])-np.asarray(old_target["target_lig_atom_pos_holo_apo"])).sum(1).mean()))
    new_err=float(np.sqrt(np.square(new_target["target_lig_atom_pos_reachable_projection"]-direct).sum(1).mean()))
    if abs(new_err-old_err)>1e-3:raise ValueError("REPAIR_PROJECTION_INVARIANT_CHANGED")
    versions=runtime_versions()
    versions['mapping_target_repair_source_sha256']=sha256_file(Path(__file__))
    repair_bundle={"parent_build_uid":old["build_uid"],"mapping_repair":repair_protocol,
                   "same_input_and_seed":True}
    if provisional:
        mapping,metadata=provisional_mapping
        repair_bundle['provisional_mapping_uid']=sha256_bytes(canonical_json_bytes(dict(
            pairs=[[list(a),list(h)] for a,h in sorted(mapping.items())],metadata=metadata)))
    new_build=build_uid(manifest_sha256=expected_old_manifest_sha,
        protocol_bundle=repair_bundle,
        software_versions=versions,build_parameters={"raw_id":raw_id,"target_only":True})
    stage_root.mkdir(parents=True,exist_ok=False)
    target_dir=stage_root/"samples"/raw_id
    target_dir.mkdir(parents=True)
    shutil.copytree(old_dir/"input",target_dir/"input")
    new_graph=dict(graph,build_uid=new_build)
    _save_pt_checked(target_dir/"input/graph.pt",new_graph)
    meta_path=target_dir/"input/source_metadata.json"
    source_meta=json.loads(meta_path.read_text());source_meta["build_uid"]=new_build
    meta_path.write_bytes(canonical_json_bytes(source_meta))
    _save_pt_checked(target_dir/"target/target_graph.pt",new_target)
    _save_pt_checked(target_dir/"target/protein_endpoint_target.pt",endpoint)
    _save_pt_checked(target_dir/"target/alignment_target_provenance.pt",provenance)
    entries=[]
    for entry in old["artifacts"]:
        path=target_dir/entry["relative_path"]
        payload=json.loads(path.read_text()) if path.suffix==".json" else torch.load(path,map_location="cpu",weights_only=True)
        entries.append(_artifact_entry(stage=target_dir,relative_path=entry["relative_path"],
            artifact_type=entry["artifact_type"],visibility=entry["visibility"],
            payload_keys=list(payload),sample_uid=old["sample_uid"],
            source_snapshot_uid=old["source_snapshot_uid"],build_uid_value=new_build))
    new_manifest=dict(old,build_uid=new_build,artifacts=entries,
        qc=dict(old["qc"],mapping_repair_protocol=repair_protocol,
                mapping_target_quality="HEURISTIC_PROVISIONAL" if provisional else "VERIFIED_REPAIR",
                mapping_parent_build_uid=old["build_uid"],
                mapping_shared_frame_bridge_max_A=bridge_error))
    (target_dir/"artifact_manifest.json").write_bytes(canonical_json_bytes(new_manifest))
    row=dict(sample_uid=old["sample_uid"],build_uid=new_build,raw_sample_id=raw_id,
             sample_directory=raw_id,
             sample_manifest_sha256=sha256_file(target_dir/"artifact_manifest.json"))
    index_hash=sha256_bytes(canonical_json_bytes([row]))
    new_root=dict(root,samples=[row],n_published=1,n_selected=1,n_failed=0,failures=[],
        sample_manifest_sha256=index_hash)
    new_root["root_build_parameters"]=dict(root["root_build_parameters"],n_selected=1)
    new_root["root_protocol_bundle"]=dict(root["root_protocol_bundle"],mapping_repair=repair_protocol)
    new_root["root_software_versions"]=versions
    new_root["root_build_uid"]=build_uid(manifest_sha256=index_hash,
        protocol_bundle=new_root["root_protocol_bundle"],software_versions=versions,
        build_parameters=new_root["root_build_parameters"])
    (stage_root/"root_manifest.json").write_bytes(canonical_json_bytes(new_root))
    loaded=StrictPTV2Loader(stage_root,profile=BuildProfile.GENERATOR_TRAINING).load_index(0)
    input_only=StrictPTV2Loader(stage_root,profile=BuildProfile.INPUT_ONLY).load_index(0)
    if input_only.targets is not None:raise ValueError("REPAIR_INPUT_ONLY_TARGET_LEAK")
    for key,value in graph.items():
        if key=="build_uid":continue
        if not _payload_equal(value,loaded.inputs[key]):raise ValueError("REPAIR_CHANGED_INPUT:"+key)
    for entry in old["artifacts"]:
        if entry["visibility"]=="INPUT" and entry["relative_path"] not in ["input/graph.pt","input/source_metadata.json"]:
            if sha256_file(target_dir/entry["relative_path"])!=entry["content_sha256"]:
                raise ValueError("REPAIR_CHANGED_CACHED_INPUT:"+entry["relative_path"])
    report=dict(status="PROVISIONAL_CANDIDATE_VALIDATED_NOT_INSTALLED" if provisional else "REBUILT_STAGED_VALIDATED_NOT_INSTALLED",id=raw_id,UID=old["sample_uid"],
        old_root=str(old_root),old_manifest_SHA256=expected_old_manifest_sha,stage_root=str(stage_root),
        old_build_uid=old["build_uid"],new_build_uid=new_build,mapping_evidence=evidence,
        shared_protein_ligand_frame_max_A=bridge_error,
        old_projection_RMSD_A=old_err,new_projection_RMSD_A=new_err,
        numeric_frame_rounding_max_torsion_delta_rad=rounding_delta,
        INPUT_arrays_unchanged=True,INPUT_ONLY_TARGET_opened=False,
        strict_loader=True,NN_calls=0,GPU_used=False,original_cache_modified=False,
        mapping_target_quality="HEURISTIC_PROVISIONAL" if provisional else "VERIFIED_REPAIR")
    (stage_root/"repair_receipt.json").write_bytes(canonical_json_bytes(report))
    return report

