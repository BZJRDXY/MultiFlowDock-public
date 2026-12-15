#!/usr/bin/env python3
"""Prepare a bounded RNP experimental-apo bridge pilot; retain every failure.

The pilot exercises existing single-protein conversion. Multichain/environment
cases remain explicit review work, not scientifically rejected or pseudo apo.
No RMSD ceiling or closest-holo apo selection is imposed.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from tools.prepare_runs_n_poses import write_json, write_jsonl
from tools.prepare_dockgen_apo_comparison import download
from multiflowdock import experimental_apo_validation as val

# Explicit train-only omission policy. Metals, cofactors, unknown components
# and anything with deposited connection evidence are not admitted by this list.
TRAIN_ADDITIVES = frozenset({'GOL', 'EDO', 'PEG', 'PGE', 'PG4', 'MPD', 'DMS',
                            'ACT', 'ACY', 'TRS', 'MES', 'HEP', 'SO4', 'PO4'})


def can_omit_train_additive(name, *, relaxed=False, connected=False):
    return bool(relaxed and not connected and str(name).upper() in TRAIN_ADDITIVES)


def connected_residue(structure, chain, residue):
    return any(partner.chain_name == chain.name and partner.res_id.seqid == residue.seqid
               for con in structure.connections for partner in (con.partner1, con.partner2))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require_apo_input_frames(sample):
    """Use the actual PT frame definition before admitting a prepared pair.

    This is the existing nonzero-input-frame requirement, not an apo/holo
    similarity threshold. C-alpha-only experimental records remain discovery
    evidence but cannot supply the current full-atom model input.
    """
    from multiflowdock.data_v2.pt_schema_v2 import _frame
    structure = gemmi.read_structure(str(sample / 'apo.pdb'))
    residues = valid = 0
    for chain in structure[0]:
        for residue in chain:
            if not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                continue
            residues += 1
            atoms = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z]) for a in residue}
            if {'N', 'CA', 'C'} <= atoms.keys():
                valid += int(_frame(atoms['N'], atoms['CA'], atoms['C'])[2])
    if not valid:
        raise ValueError('APO_INPUT_NO_VALID_RESIDUE_FRAME:' + str(sample))
    return dict(input_residues=residues, valid_input_frames=valid)


def verify_prepared_pocket_mapping(sample):
    """Re-read bridge output; sequence-site mapping must match the real PT mapper."""
    from multiflowdock.coflowdock.apo2mol import read_residue_atom_table, build_apo_holo_residue_mapping_for_audit
    evidence=json.loads((sample / "rnp_provenance.json").read_text())
    conversion=evidence["conversion"]
    normalized={tuple(row['original']):tuple(row['normalized']) for row in
        conversion.get('target_residue_id_normalization',{}).get('original_to_normalized',[])}
    a=read_residue_atom_table(sample / "apo.pdb"); h=read_residue_atom_table(sample / "holo.pdb")
    mapping,meta=build_apo_holo_residue_mapping_for_audit(a,h)
    if len(mapping)<20 or meta["common_res_ratio"]<.8:
        raise ValueError("PT_COMMON_RESIDUE_CONTRACT_NOT_MET")
    checked=0
    for pair in evidence["comparison"]["pocket_residue_mapping"]:
        if pair["apo_key"] is None: continue
        ak,hk=pair["apo_key"],pair["holo_key"]
        apo_key=(conversion["apo_label_to_pdb"][ak[0]],int(ak[2]),ak[3] or "_")
        holo_key=(conversion["holo_author_to_pdb"][hk[1]],int(hk[2]),hk[3] or "_")
        holo_key=normalized.get(holo_key,holo_key)
        if apo_key in a and a[apo_key].get("has_ca") and holo_key in h and h[holo_key].get("has_ca"):
            if mapping.get(apo_key)!=holo_key:
                raise ValueError("OBSERVED_POCKET_CORRESPONDENCE_PT_MAPPER_DISAGREES:"+str(sample))
            checked+=1
    if not checked: raise ValueError("NO_CHECKED_POCKET_CORRESPONDENCE")
    return dict(sample=str(sample),status="POCKET_PT_MAPPING_VERIFIED",checked_pocket_residues=checked,pt_mapping=meta)


def protein_only(structure, label=None):
    result = gemmi.Structure(); model = gemmi.Model("1")
    for chain in structure[0]:
        kept = gemmi.Chain(chain.name)
        for residue in chain:
            if not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                continue
            if label is not None and residue.subchain != label:
                continue
            clone = residue.clone()
            for i in range(len(clone)-1, -1, -1):
                if clone[i].element.name in {"H", "D"}:
                    del clone[i]
            kept.add_residue(clone)
        if len(kept): model.add_chain(kept)
    result.add_model(model)
    return result


def target_chemistry(row, folder, ccd, *, relaxed_additives=False):
    from tools.build_dockgen_target_ligands import build_single
    st = gemmi.read_structure(row["system_path"])
    residues = [(c,r) for c in st[0] for r in c if c.name == row["ligand_instance_chain"]]
    if len(residues) != 1:
        raise ValueError("MULTICOMPONENT_TARGET_REVIEW")
    chain, residue = residues[0]
    if any(con.partner1.chain_name == chain.name or con.partner2.chain_name == chain.name for con in st.connections):
        raise ValueError("TARGET_DEPOSITED_CONNECTION_REVIEW")
    ligand_xyz = np.array([list(a.pos) for a in residue if a.element.name not in {"H","D"}])
    tree = cKDTree(ligand_xyz)
    ignored = []
    for c in st[0]:
        for r in c:
            if c.name == chain.name or gemmi.find_tabulated_residue(r.name).is_amino_acid() or r.name in {"HOH","WAT","DOD"}:
                continue
            atoms = [list(a.pos) for a in r if a.element.name not in {"H","D"}]
            if atoms and min(tree.query(atoms)[0]) <= 4.0:
                if can_omit_train_additive(r.name, relaxed=relaxed_additives,
                                          connected=connected_residue(st,c,r)):
                    ignored.append(dict(ccd=r.name,chain=c.name,residue=str(r.seqid),
                        min_distance_a=float(min(tree.query(atoms)[0])),
                        policy='train_only_known_unconnected_additive_omitted_not_proven_nonessential'))
                    continue
                raise ValueError("TARGET_REQUIRED_ENVIRONMENT_REVIEW:" + r.name)
    lig = gemmi.Structure(); model = gemmi.Model("1"); c = gemmi.Chain("L")
    r = residue.clone(); r.seqid = gemmi.SeqId(1," "); r.het_flag = "H"
    for i in range(len(r)-1,-1,-1):
        if r[i].element.name in {"H","D"}: del r[i]
    c.add_residue(r); model.add_chain(c); lig.add_model(model)
    lig.write_pdb(str(folder / "ligand_observed.pdb"))
    chemistry = build_single(dict(target_components=[dict(ccd=residue.name)],
        official_ligand=str(folder / "ligand_observed.pdb")), ccd, folder / "holo_ligand.sdf", accurate_cip=True)
    original = Chem.SDMolSupplier(row["official_ligand"], removeHs=True)[0]
    reconstructed = Chem.SDMolSupplier(str(folder / "holo_ligand.sdf"), removeHs=True)[0]
    if original is None or reconstructed is None or Chem.MolToSmiles(original) != Chem.MolToSmiles(reconstructed):
        raise ValueError("OFFICIAL_SDF_CCD_CHEMICAL_IDENTITY_REVIEW")
    if relaxed_additives:
        chemistry['relaxed_train_omitted_holo_additives'] = ignored
    return chemistry


def attempt(row, candidates, out, *, relaxed_additives=False):
    from multiflowdock.data_v2.experimental_pairs import prepare_pair
    from multiflowdock.coflowdock.apo2mol import read_residue_atom_table, build_apo_holo_residue_mapping_for_audit
    st = gemmi.read_structure(row["receptor_path"])
    protein = protein_only(st)
    if len(protein[0]) != 1:
        raise ValueError("MULTICHAIN_PILOT_DEFERRED_NOT_INVALID")
    hchain = protein[0][0].name
    folder = out / "targets" / row["case_id"]
    folder.mkdir(parents=True)
    chemistry = target_chemistry(row, folder, out / "ccd", relaxed_additives=relaxed_additives)
    holo_path = folder / "holo_protein.cif"
    protein.make_mmcif_document().write_file(str(holo_path))
    holo = val.load_holo_files(holo_path, folder / "holo_ligand.sdf")
    failures = []
    # Source-specific identity/coverage ordering; never sort by holo RMSD.
    def quality(candidate):
        meta = candidate["metadata"]
        if candidate.get("source") == "AHoJ":
            return (-float(meta.get("%Mapped_bndg_rsds") or 0),
                    -float(meta.get("%UniProt_overlap") or 0), candidate["apo_id"])
        return (-float(meta.get("pocket_fident") or 0),
                -float(meta.get("protein_fident_qcov_weighted_sum") or 0), candidate["apo_id"])
    for candidate in sorted(candidates, key=quality):
        identifier = candidate["apo_id"]
        match = re.fullmatch(r"([0-9A-Za-z]{4})_(.+)", identifier)
        if match is None:
            failures.append(dict(apo_id=identifier,error="CANDIDATE_ID_NOT_PARSEABLE")); continue
        pdb, chain = match.group(1).lower(), match.group(2)
        path = out / "raw_apo" / (pdb + ".cif")
        try:
            if pdb == row["pdb_id"].lower():
                raise ValueError("NOT_INDEPENDENT_EXPERIMENTAL_ENTRY")
            download("https://files.rcsb.org/download/" + pdb.upper() + ".cif", path)
            entry = val._load_entry(path,pdb)
            atoms, namespace = val.resolve_chain_rows(entry,chain,namespace=candidate.get("chain_namespace","auto"))
            precheck = val.evaluate_chain_precheck(method_names=entry["methods"], atom_rows=atoms)
            if not atoms or not precheck["raw_chain_precheck_pass"]:
                raise ValueError("CHAIN_OR_EXPERIMENTAL_PRECHECK:" + namespace)
            labels = {a["label_chain"] for a in atoms}
            if len(labels) != 1: raise ValueError("APO_POLYMER_SUBCHAIN_NOT_UNIQUE")
            label = next(iter(labels))
            apo_res = val._protein_residues(atoms)
            comparison = val.compare_holo_chain(apo_res, holo["chains"][hchain], holo["ligand_xyz"],
                [a for a in entry["atom_rows"] if not a["is_polymer"]],
                resolve_pocket_ambiguity=True, return_transform=True)
            if comparison["pocket_alignment_ambiguous"] or not comparison["pocket_residue_n"]:
                raise ValueError("POCKET_CORRESPONDENCE_AMBIGUOUS_OR_MISSING")
            anames={tuple(r["key"]):r["name"] for r in apo_res}
            hnames={tuple(r["key"]):r["name"] for r in holo["chains"][hchain]}
            if any(p["apo_key"] is not None and anames[tuple(p["apo_key"])] != hnames[tuple(p["holo_key"])]
                   for p in comparison["pocket_residue_mapping"]):
                raise ValueError("POCKET_RESIDUE_MUTATION_NOT_CONFORMATIONAL_CHANGE")
            n = comparison["pocket_residue_n"]
            if comparison["pocket_mapped_residue_n"]/n < .8 or comparison["pocket_backbone_complete_n"]/n < .8:
                raise ValueError("EXISTING_POCKET_MAPPING_COVERAGE_CONTRACT")
            occupancy = comparison["occupancy_status"]
            occupancy_hits = comparison.get('mapped_pocket_occupancy', {}).get('hits', []) \
                if occupancy == 'UNRESOLVED_POOR_POCKET_FIT' else comparison['nearby_nonwater_nonpolymer']
            ignored_occupancy = []
            if relaxed_additives and occupancy_hits:
                native_for_connections = gemmi.read_structure(str(path))
                for hit in occupancy_hits:
                    key = hit['residue_key']
                    matched = [(c,r) for c in native_for_connections[0] for r in c
                        if c.name == key[1] and str(r.seqid.num) == str(key[2])
                        and (r.seqid.icode.strip() or '') == (key[3] or '').strip()
                        and r.name == key[-1]]
                    if len(matched) != 1 or not can_omit_train_additive(key[-1], relaxed=True,
                            connected=connected_residue(native_for_connections,*matched[0])):
                        break
                    ignored_occupancy.append(hit)
                else:
                    occupancy = 'NONE_NEAR_TRANSFERRED_LIGAND'
                    comparison['relaxed_train_omitted_apo_occupancy_additives'] = ignored_occupancy
            if occupancy != "NONE_NEAR_TRANSFERRED_LIGAND" and not (
                occupancy == "UNRESOLVED_POOR_POCKET_FIT" and
                comparison.get("mapped_pocket_occupancy",{}).get("status") == "MAPPED_POCKET_NONPOLYMER_EMPTY"):
                raise ValueError("APO_SITE_OCCUPANCY_REVIEW:" + occupancy)
            native = gemmi.read_structure(str(path))
            # Confirm the observed anchor belongs to a deposited identity copy.
            assembly_evidence = []
            for assembly in native.assemblies:
                for generator in assembly.generators:
                    if label not in generator.subchains and atoms[0]["auth_chain"] not in generator.chains:
                        continue
                    if any(np.allclose(np.asarray(op.transform.mat), np.eye(3)) and
                           np.allclose(list(op.transform.vec),[0,0,0]) for op in generator.operators):
                        assembly_evidence.append(assembly.name)
            if not assembly_evidence:
                raise ValueError("NATIVE_APO_ASSEMBLY_IDENTITY_ANCHOR_REVIEW")
            # Check all deposited copies: extra contact chains cannot be silently
            # discarded to make a single-chain pair.
            from multiflowdock.apo_assembly_export import build_assembly
            mapped_xyz=[xyz for p in comparison["pocket_residue_mapping"] if p["apo_key"]
                for r in apo_res if tuple(r["key"])==tuple(p["apo_key"]) for xyz in r["atoms"].values()]
            site = cKDTree(mapped_xyz)
            supported = []
            assembly_omissions = {}
            for aid in sorted(set(assembly_evidence)):
                expanded,copies=build_assembly(path,aid)
                blocked=False
                omissions=[]
                for c in expanded[0]:
                    for r in c:
                        source=copies[r.subchain]
                        anchor=(source["source_label_chain"]==label and
                            np.allclose(source["rotation"],np.eye(3)) and np.allclose(source["translation"],[0,0,0]))
                        if anchor or r.name in {"HOH","DOD","WAT"}: continue
                        heavy=[list(a.pos) for a in r if a.element.name not in {"H","D"}]
                        if heavy and min(site.query(heavy)[0]) <= 4.0:
                            # Check the deposited source residue, because transformed
                            # assembly copies do not carry the original connection table.
                            original=[(nc,nr) for nc in native[0] for nr in nc
                                if nr.subchain == source['source_label_chain'] and nr.seqid == r.seqid]
                            if len(original)==1 and can_omit_train_additive(r.name,
                                    relaxed=relaxed_additives, connected=connected_residue(native,*original[0])):
                                omissions.append(dict(ccd=r.name, generated_chain=c.name,
                                    residue=str(r.seqid),source=source,
                                    min_distance_a=float(min(site.query(heavy)[0]))))
                                continue
                            blocked=True; break
                    if blocked: break
                if not blocked:
                    supported.append(aid)
                    assembly_omissions[aid]=omissions
            if not supported:
                raise ValueError("APO_ASSEMBLY_ENVIRONMENT_REQUIRES_MULTICHAIN_OR_COMPONENT_REVIEW")
            pairdir = folder / ("pair_" + identifier); pairdir.mkdir()
            protein_only(native,label).make_mmcif_document().write_file(str(pairdir / "apo_protein.cif"))
            shutil.copy2(holo_path,pairdir / "holo_protein.cif")
            shutil.copy2(folder / "holo_ligand.sdf",pairdir / "holo_ligand.sdf")
            write_json(pairdir / "pair.json",dict(candidate_id=row["case_id"]+"__"+identifier,
                chain_mapping={hchain:label}, scope="RNP experimental apo single-protein bridge pilot",
                source_apo=str(path),source_holo=row["official_processed_receptor"],source_ligand=row["official_ligand"],
                official_record=row, chemistry=chemistry, apo_link=candidate,
                apo_assembly_identity_ids=supported, comparison=comparison,
                relaxed_train_additives=relaxed_additives,
                apo_assembly_omitted_additives=assembly_omissions if relaxed_additives else {}))
            sample=out / "prepared/samples" / (row["case_id"]+"__"+identifier)
            conversion=prepare_pair(pairdir,sample)
            a=read_residue_atom_table(sample / "apo.pdb"); h=read_residue_atom_table(sample / "holo.pdb")
            mapping,meta=build_apo_holo_residue_mapping_for_audit(a,h)
            if len(mapping)<20 or meta["common_res_ratio"]<.8:
                raise ValueError("PT_COMMON_RESIDUE_CONTRACT_NOT_MET")
            for pair in comparison["pocket_residue_mapping"]:
                if pair["apo_key"] is None: continue
                ak,hk=pair["apo_key"],pair["holo_key"]
                apo_key=(conversion["apo_label_to_pdb"][ak[0]],int(ak[2]),ak[3] or "_")
                holo_key=(conversion["holo_author_to_pdb"][hk[1]],int(hk[2]),hk[3] or "_")
                if apo_key in a and a[apo_key].get("has_ca") and holo_key in h and h[holo_key].get("has_ca"):
                    if mapping.get(apo_key)!=holo_key:
                        raise ValueError("OBSERVED_POCKET_CORRESPONDENCE_PT_MAPPER_DISAGREES")
            result=dict(case_id=row["case_id"],apo_id=identifier,status="PREPARED_NOT_PT",sample_dir=str(sample),
                conversion=conversion,comparison=comparison,chemistry=chemistry,previous_candidate_reviews=failures)
            if relaxed_additives:
                result.update(training_only=True,quality_flags=['KNOWN_ADDITIVE_OMISSION_POLICY'],
                    apo_assembly_omitted_additives=assembly_omissions,
                    model_loss_masks_changed=False,automatic_training_weight=None)
            result['input_frame_check'] = require_apo_input_frames(sample)
            write_json(sample / "rnp_provenance.json",result)
            return result
        except Exception as exc:
            failures.append(dict(apo_id=identifier,error=f"{type(exc).__name__}:{exc}"))
            # Failed partial payload is never included in production selection.
            sample=out / "prepared/samples" / (row["case_id"]+"__"+identifier)
            if sample.exists():
                failed=out / "failed_prepared" / sample.name
                failed.parent.mkdir(exist_ok=True); sample.rename(failed)
    return dict(case_id=row["case_id"],status="CANDIDATES_REVIEW_NOT_PREPARED",candidate_reviews=failures)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--max-targets",type=int,default=128)
    p.add_argument("--candidate-manifest",type=Path,help="Explicit candidate source; default remains original PLINDER discovery")
    p.add_argument("--exclude-attempts",type=Path,action="append",default=[],help="Do not repeat cases already attempted in these preserved ledgers")
    p.add_argument('--relaxed-additives',action='store_true',
                   help='Train-only known unconnected additive omissions, fully recorded; default stays strict')
    args=p.parse_args()
    if args.count<0 or args.max_targets<0: p.error("count/max-targets must be >=0; zero means all")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    candidates=defaultdict(list)
    candidate_manifest=args.candidate_manifest or args.preparation / "apo_candidates.jsonl"
    for row in read_rows(candidate_manifest):
        candidates[row["case_id"]].append(row)
    excluded={r['case_id'] for path in args.exclude_attempts for r in read_rows(path)}
    targets=[r for r in read_rows(args.preparation / "targets.jsonl") if r["case_id"] in candidates and r["case_id"] not in excluded]
    targets.sort(key=lambda r:hashlib.sha256(("20261004:"+r["case_id"]).encode()).hexdigest())
    results=[]; ready=[]
    (args.output_dir / "prepared/samples").mkdir(parents=True)
    write_json(args.output_dir / "run_config.json",dict(args=vars(args),candidate_manifest=str(candidate_manifest),
        selected_target_count=len(targets),excluded_case_count=len(excluded),training=False,rmsd_selection=False))
    write_json(args.output_dir / "status.json",dict(status="PAIR_PILOT_RUNNING",requested=args.count))
    with (args.output_dir / "attempts.jsonl").open("w") as ledger:
        for row in targets[:args.max_targets] if args.max_targets else targets:
            try: result=attempt(row,candidates[row["case_id"]],args.output_dir,
                               relaxed_additives=args.relaxed_additives)
            except Exception as exc: result=dict(case_id=row["case_id"],status="TARGET_REVIEW",error=f"{type(exc).__name__}:{exc}")
            results.append(result)
            if result["status"]=="PREPARED_NOT_PT": ready.append(result)
            ledger.write(json.dumps(result)+"\n"); ledger.flush()
            print("[RNP_PAIR]",len(results),"prepared=",len(ready),row["case_id"],result["status"],result.get("error",""),flush=True)
            if args.count and len(ready)>=args.count: break
    write_jsonl(args.output_dir / "selected.jsonl",ready)
    write_json(args.output_dir / "status.json",dict(status="PILOT_PAIR_PREPARATION_COMPLETE",prepared=len(ready),
        attempted=len(results),target_status=dict(Counter(r["status"] for r in results)),
        pt_count=0,training=False, remaining_targets_not_rejected=len(targets)-len(results)))


if __name__=="__main__": main()
