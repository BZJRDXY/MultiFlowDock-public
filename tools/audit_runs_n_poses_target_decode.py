#!/usr/bin/env python3
"""CPU read-only teacher DOF reconstruction for RNP pilot; not model inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import traceback

import torch
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO),str(REPO / "tools")]
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.data_v2.contracts import BuildProfile
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.dynamic_v2.state import build_fm_training_state,build_true_pocket_training_mask
from tools.audit_cryptobench_target_decode import rmsd,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pt-workspace",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2); torch.set_grad_enabled(False)
    loader=StrictPTV2Loader(args.pt_workspace / "pt_v2",profile=BuildProfile.GENERATOR_TRAINING)
    rows=[]
    with (args.output_dir / "results.jsonl").open("w") as ledger:
        for index in range(len(loader)):
            sample=loader.load_index(index)
            row=dict(sample_id=sample.complex_id,status="RUNNING")
            try:
                packed=collate_strict_pt_v2([sample]); inputs,targets=packed.inputs,packed.targets
                valid=targets["target_prot_atom_valid"].bool()
                atom_res=inputs["prot_atom_res_index"].long()
                measured=targets["target_prot_atom_pos_holo_aligned"]
                ligand=targets["target_lig_atom_pos_holo_apo"]
                pocket8=build_true_pocket_training_mask(inputs,targets)
                # RNP has no CryptoBench-style explicit pocket-residue list.
                # This mask uses reliable common measured atoms only, for audit.
                local_atom=valid & (torch.cdist(measured,ligand).amin(dim=1)<=4.5)
                pocket45=torch.zeros(len(inputs["prot_res_ids"][0]),dtype=torch.bool)
                pocket45[atom_res[local_atom]]=True
                backbone=torch.tensor([n in {"N","CA","C","O"} for n in inputs["prot_atom_name"]])
                ca=torch.tensor([n=="CA" for n in inputs["prot_atom_name"]])
                masks=dict(common_all=valid,common_ca=valid & ca,
                    common_holo45_all=valid & pocket45[atom_res],
                    common_holo45_bb=valid & pocket45[atom_res] & backbone,
                    training8_all=valid & pocket8[atom_res])
                state,velocity=build_fm_training_state(inputs,targets,pocket8,
                    generator=torch.Generator().manual_seed(20261004),time=1.0,
                    protein_source_policy="exact_apo",ligand_endpoint_target_policy="best_legal_reachable_v1")
                for tensor in (state.prot_atom_pos,state.lig_atom_pos,velocity.reachable_prot_target_pos):
                    if not torch.isfinite(tensor).all(): raise ValueError("NONFINITE_TEACHER_RECONSTRUCTION")
                row.update(atom_n=int(valid.numel()),common_atom_n=int(valid.sum()),
                    target_atom_coverage=float(valid.float().mean()),common_holo45_residue_n=int(pocket45.sum()),
                    frame_action_n=int(inputs["prot_res_frame_action_valid"].sum()),
                    frame_supervised_n=int((inputs["prot_res_frame_action_valid"] & targets["target_res_frame_valid"]).sum()),
                    chi_action_n=int(inputs["prot_chi_action_valid"].sum()),chi_supervised_n=int(targets["target_chi_valid"].sum()))
                for name,mask in masks.items():
                    row["apo_"+name+"_rmsd_a"]=rmsd(inputs["prot_atom_pos_apo"],measured,mask)
                    row["decoded_"+name+"_rmsd_a"]=rmsd(velocity.reachable_prot_target_pos,measured,mask)
                row["ligand_selected_endpoint_canonical_rmsd_a"]=float(velocity.lig_endpoint_chosen_rmsd_a[0])
                pairs=inputs["prot_peptide_atom_pair_index"].long(); chains=sample.inputs["prot_res_chain"]
                cross=sum(chains[int(atom_res[int(i)])]!=chains[int(atom_res[int(j)])] for i,j in zip(pairs[0],pairs[1]))
                if cross: raise ValueError("CROSS_CHAIN_PEPTIDE_EDGE")
                d=(state.prot_atom_pos[pairs[0]]-state.prot_atom_pos[pairs[1]]).norm(dim=-1)
                row.update(cross_chain_peptide_pair_n=cross,decoded_peptide_gt2a_n=int((d>2).sum()),status="DECODED")
                torch.save(dict(sample_id=sample.complex_id,apo_protein_pos=inputs["prot_atom_pos_apo"],
                    measured_holo_protein_pos=measured,decoded_target_protein_pos=state.prot_atom_pos,
                    measured_holo_ligand_pos=ligand,decoded_target_ligand_pos=state.lig_atom_pos,
                    target_atom_valid=valid,common_holo45_residue_mask=pocket45,training8_pocket_mask=pocket8),
                    args.output_dir / (sample.complex_id+".pt"))
            except Exception as exc:
                row.update(status="DECODE_FAILED",error=f"{type(exc).__name__}:{exc}"); traceback.print_exc()
            rows.append(row); ledger.write(json.dumps(row,allow_nan=False)+"\n"); ledger.flush()
            print("[RNP_TEACHER]",index+1,"/",len(loader),row["status"],flush=True)
    keys={k for r in rows for k in r if k.endswith("_rmsd_a")}
    summary=dict(requested=len(loader),decoded=sum(r["status"]=="DECODED" for r in rows),
        failures=[r for r in rows if r["status"]!="DECODED"],
        metrics={k:summarize([r.get(k) for r in rows]) for k in sorted(keys)},
        protocol=dict(training=False,trained_model=False,protein_source="exact_apo",time=1.0,
            ligand_endpoint="best_legal_reachable_v1",coordinates="fixed PT apo gauge",
            holo45_pocket="reliable common target atoms only, NOT an official RNP annotation",
            interpretation="finite teacher witness, not docking success or global expressivity bound"))
    (args.output_dir / "summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("[RNP_TEACHER_COMPLETE]",summary["decoded"],"/",len(loader),flush=True)
    return 0 if not summary["failures"] else 1


if __name__=="__main__": raise SystemExit(main())
