#!/usr/bin/env python3
"""Read-only target DOF reconstruction in the existing Dynamic decoder.

No learned network/checkpoint, training or free rollout. Official 4.5-A pocket
and target-distance 8-A training pocket are reported separately in fixed apo
gauge. Decode residuals are finite witnesses, never a global expressivity bound.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import traceback

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]

import numpy as np
import torch
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.dynamic_v2.state import build_fm_training_state, build_true_pocket_training_mask
from scripts.audit_dynamic_v3_endpoint_targets import _load_bound_canonical_ligand
from multiflowdock.chemistry.torsion_v2.reachability import bounded_symmetry_rmsd


def rmsd(a, b, mask):
    if not bool(mask.any()):
        return None
    return float(((a[mask] - b[mask]).square().sum(-1).mean()).sqrt())


def summarize(values):
    values = [float(x) for x in values if x is not None]
    return dict(n=len(values), mean=statistics.fmean(values) if values else None,
                median=statistics.median(values) if values else None,
                max=max(values) if values else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, help="New directory for a diagnostic retry; existing evidence is retained")
    p.add_argument("--relations-manifest", type=Path)
    p.add_argument("--prepared-root", type=Path)
    p.add_argument("--limit", type=int, default=0, help="Explicit diagnostic subset; zero checks every sample")
    args = p.parse_args(); root = args.workspace.resolve()
    out = args.output_dir or root / "target_decode_audit"; out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    loader = StrictPTV2Loader(root / "pt_v2", profile=BuildProfile.GENERATOR_TRAINING)
    relation_file=args.relations_manifest or root / "preparation/selected.jsonl"
    prepared=args.prepared_root or root / 'preparation/prepared/samples'
    selected = {r.get("raw_sample_id",r.get('sample_id')): r for r in
        (json.loads(s) for s in relation_file.read_text().splitlines())}
    rows=[]; failures=[]
    requested=min(len(loader),args.limit) if args.limit>0 else len(loader)
    for index in range(requested):
        sample = loader.load_index(index); source = selected[sample.complex_id]
        row = dict(sample_id=sample.complex_id, pRMSD_official=source["pRMSD"], difficulty_bin=source["difficulty_bin"],
                   apo=source["apo_pdb_id"], holo=source["holo_pdb_id"], ligand=source["ligand"],
                   official_fold=source["official_fold"], status="RUNNING")
        try:
            packed = collate_strict_pt_v2([sample]); inputs=packed.inputs; targets=packed.targets
            pocket8 = build_true_pocket_training_mask(inputs, targets)
            res_ids = inputs["prot_res_ids"][0]
            import gemmi
            conversion=json.loads((prepared/sample.complex_id/'conversion.json').read_text())
            native=gemmi.read_structure(str(Path(conversion['source_sample'])/'apo_protein.cif'))
            author_to_pdb={}
            for chain in native[0]:
                labels={r.subchain for r in chain}
                if len(labels)!=1:raise ValueError('AUDIT_APO_AUTHOR_LABEL_AMBIGUOUS')
                author_to_pdb[chain.name]=conversion['apo_label_to_pdb'][next(iter(labels))]
            pocket_keys=set()
            from multiflowdock.data_v2.experimental_pairs import parse_author_residue_id
            for item in source['apo_pocket_selection']:
                author,number=item.rsplit('_',1);num,icode=parse_author_residue_id(number)
                pocket_keys.add((author_to_pdb[author],num,icode))
            # PT res IDs are display strings (A:2:_:ALA). Use explicit identity
            # fields instead of interpreting those strings as tuple keys.
            pocket45 = torch.tensor([(str(chain),int(number), str(icode).strip() or "_") in pocket_keys
                for chain,number,icode in zip(sample.inputs['prot_res_chain'],sample.inputs["prot_res_resseq"], sample.inputs["prot_res_icode"])], dtype=torch.bool)
            atom_res = inputs["prot_atom_res_index"].long()
            valid = targets["target_prot_atom_valid"].bool()
            names = inputs["prot_atom_name"]
            backbone = torch.tensor([n in {"N","CA","C","O"} for n in names])
            ca = torch.tensor([n == "CA" for n in names])
            masks = dict(all=valid, ca=valid & ca,
                         official_pocket_all=valid & pocket45[atom_res],
                         official_pocket_bb=valid & pocket45[atom_res] & backbone,
                         training8_pocket_all=valid & pocket8[atom_res],
                         training8_pocket_bb=valid & pocket8[atom_res] & backbone)
            row.update(residue_n=len(res_ids), atom_n=int(valid.numel()), common_atom_n=int(valid.sum()),
                atom_target_coverage=float(valid.float().mean()), official_pocket_res_n=int(pocket45.sum()),
                official_pocket_expected_res_n=len(pocket_keys), training8_res_n=int(pocket8.sum()),
                frame_action_n=int(inputs["prot_res_frame_action_valid"].sum()),
                frame_supervised_n=int((inputs["prot_res_frame_action_valid"] & targets["target_res_frame_valid"]).sum()),
                chi_action_n=int(inputs["prot_chi_action_valid"].sum()), chi_supervised_n=int(targets["target_chi_valid"].sum()))
            required45=pocket45[atom_res]
            row["official_pocket_common_atom_coverage"]=float(valid[required45].float().mean()) if bool(required45.any()) else None
            target=targets["target_prot_atom_pos_holo_aligned"]
            for key, mask in masks.items():
                row[key+"_atom_n"]=int(mask.sum())
                row["apo_"+key+"_rmsd_a"]=rmsd(inputs["prot_atom_pos_apo"],target,mask)
            generator=torch.Generator().manual_seed(20261002)
            state, velocity=build_fm_training_state(inputs, targets, pocket8, generator=generator,
                time=1.0, protein_source_policy="exact_apo",
                ligand_endpoint_target_policy="best_legal_reachable_v1")
            for key, mask in masks.items():
                row["decoded_"+key+"_rmsd_a"]=rmsd(velocity.reachable_prot_target_pos,target,mask)
            molecule=_load_bound_canonical_ligand(sample,root/"workspace/aidocking_v2")
            row["ligand_selected_endpoint_canonical_rmsd_a"]=float(velocity.lig_endpoint_chosen_rmsd_a[0])
            row["ligand_optimized_selected"]=bool(velocity.lig_endpoint_optimized_selected_mask[0])
            symmetry=bounded_symmetry_rmsd(molecule,velocity.reachable_lig_target_pos.numpy(),
                targets["target_lig_atom_pos_holo_apo"].numpy(), max_matches=4096)
            row["ligand_selected_endpoint_symmetry_kabsch_rmsd_a"]=float(symmetry.rmsd)
            pairs=inputs["prot_peptide_atom_pair_index"].long()
            chain_ids=sample.inputs['prot_res_chain']
            row['cross_chain_peptide_pair_n']=sum(chain_ids[int(atom_res[int(i)])]!=chain_ids[int(atom_res[int(j)])]
                for i,j in zip(pairs[0],pairs[1]))
            if row['cross_chain_peptide_pair_n']:
                raise ValueError('CROSS_CHAIN_PEPTIDE_EDGE')
            row['protein_chain_n']=len(set(chain_ids))
            d=(state.prot_atom_pos[pairs[0]]-state.prot_atom_pos[pairs[1]]).norm(dim=-1)
            d0=(inputs["prot_atom_pos_apo"][pairs[0]]-inputs["prot_atom_pos_apo"][pairs[1]]).norm(dim=-1)
            row.update(peptide_pair_n=int(d.numel()), peptide_gt2a_n=int((d>2).sum()),
                       peptide_length_max_change_a=float((d-d0).abs().max()) if d.numel() else None, status="DECODED")
            torch.save(dict(sample_id=sample.complex_id,apo_protein_pos=inputs["prot_atom_pos_apo"],
                measured_holo_protein_pos=target,decoded_target_protein_pos=state.prot_atom_pos,
                measured_holo_ligand_pos=targets["target_lig_atom_pos_holo_apo"],
                decoded_target_ligand_pos=state.lig_atom_pos,prot_atom_names=names,
                prot_res_ids=res_ids,prot_atom_res_index=atom_res,target_atom_valid=valid,
                official_pocket_mask=pocket45,training8_pocket_mask=pocket8),out/(sample.complex_id+".pt"))
        except Exception as exc:
            row.update(status="DECODE_FAILED",error=f"{type(exc).__name__}:{exc}")
            failures.append(dict(sample_id=sample.complex_id,error=row["error"]));traceback.print_exc()
        rows.append(row)
        (out/"results.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows),encoding="utf-8")
        print("[TARGET_DECODE]",json.dumps(row,allow_nan=False),flush=True)
    keys=sorted({key for row in rows for key in row})
    with (out/"results.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    summary=dict(requested=requested,root_sample_n=len(loader),decoded=len(rows)-len(failures),failures=failures,
        metrics={k:summarize([r.get(k) for r in rows]) for k in keys if k.endswith("_rmsd_a")},
        protocol=dict(protein_source="exact_apo",ligand_endpoint="best_legal_reachable_v1",time=1.0,
            coordinates="fixed PT apo gauge; no posthoc protein fit",official_pocket="official 4.5A mapped selections",
            symmetry="ligand-only symmetry Kabsch diagnostic, not docking pose success",trained_model=False))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("[TARGET_DECODE_SUMMARY]",json.dumps(summary,allow_nan=False),flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
