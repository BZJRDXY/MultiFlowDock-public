from __future__ import annotations
import json
from pathlib import Path
import traceback
import numpy as np

from multiflowdock.io import locate_files, read_ligand_sdf
from multiflowdock.graphs.protein_graph import build_protein_residue_graph
from multiflowdock.graphs.ligand_graph import build_ligand_graph
from multiflowdock.supervision.project_gt import choose_seed_mol, project_crystal_to_reachable
from multiflowdock.anchors import AnchorConfig, build_anchors_from_pdb
from multiflowdock.graphs.hetero_graph import build_inter_topology, build_anchor_res_mapping
from multiflowdock.utils.serialize import save_graph

GRAPH_VERSION = "v1.4.6"

QC_CODES = {
    "OK": "OK",
    "MISSING_FILES": "MISSING_FILES",
    "BAD_PROTEIN": "BAD_PROTEIN",
    "BAD_LIGAND": "BAD_LIGAND",
    "SEED_FAIL": "SEED_FAIL",
    "PROJECTION_FAIL": "PROJECTION_FAIL",
    "FPOCKET_FAIL": "FPOCKET_FAIL",
    "UNKNOWN": "UNKNOWN",
}

def build_one(
    input_root: str,
    complex_id: str,
    output_root: str,
    anchor_cfg: dict | None = None,
    seed_source: str = "etkdg",
    seed_conformer_seed: int = 0,
    seed_max_attempts: int = 50,
    seed_use_uff_opt: bool = False,
    seed_n_confs: int = 0,
    seed_prune_rms_thresh: float = 0.35,
    seed_max_ff_iters: int = 200,
    seed_energy_window: float = 15.0,
    seed_topk_project: int = 6,
    proj_n_random: int = 64,
    proj_refine_steps: int = 15,
    inter_mode: str = "implicit",
) -> dict:
    out_dir = Path(output_root) / complex_id
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "complex_id": complex_id,
        "graph_version": GRAPH_VERSION,
        "anchor_method": "pocketanchor",
    }
    qc = {
        "ok": False,
        "code": QC_CODES["UNKNOWN"],
        "message": "",
        "n_res": 0,
        "n_atom": 0,
        "n_anchor": 0,
        "has_3d_conformer": False,
        "proj_rmsd": None,
        "rigid_only_rmsd": None,
        "prot_bb_complete_rate": None,
        "prot_chi1_valid_rate": None,
        "prot_modified_rate": None,
        "prot_unk_rate": None,
    }

    try:
        try:
            pdb_path, sdf_path = locate_files(input_root, complex_id)
        except Exception as e:
            qc["code"] = QC_CODES["MISSING_FILES"]
            raise

        meta["input_protein_pdb"] = str(pdb_path)
        meta["input_ligand_sdf"] = str(sdf_path)

        # protein
        try:
            prot = build_protein_residue_graph(str(pdb_path))
        except Exception as e:
            qc["code"] = QC_CODES["BAD_PROTEIN"]
            raise
        n_res = len(prot["prot_res_ids"])
        try:
            # light QC for missing/backbone/chi1 + non-standard residues
            bb = prot.get("prot_res_bb_complete", None)
            chi1 = prot.get("prot_res_chi1_valid", None)
            mod = prot.get("prot_res_is_modified", None)
            resname = prot.get("prot_res_resname", None)

            if bb is not None and len(bb) > 0:
                qc["prot_bb_complete_rate"] = float(np.mean(bb.astype(np.float32)))
            if chi1 is not None and len(chi1) > 0:
                qc["prot_chi1_valid_rate"] = float(np.mean(chi1.astype(np.float32)))
            if mod is not None and len(mod) > 0:
                qc["prot_modified_rate"] = float(np.mean(mod.astype(np.float32)))
            if resname is not None and len(resname) > 0:
                qc["prot_unk_rate"] = float(np.mean(np.asarray([1.0 if r == "UNK" else 0.0 for r in resname], dtype=np.float32)))
        except Exception:
            # never fail cache build because of QC-only issues
            pass

        # ligand crystal graph
        try:
            mol_crystal = read_ligand_sdf(str(sdf_path))
            lig = build_ligand_graph(mol_crystal)
        except Exception as e:
            qc["code"] = QC_CODES["BAD_LIGAND"]
            raise
        qc["has_3d_conformer"] = True
        n_atom = int(lig["lig_atom_feat"].shape[0])

        # seed conformer (defines the reachable manifold; independent of crystal by default)
        try:
            mol_seed, seed_meta = choose_seed_mol(
                mol_crystal,
                seed_source=seed_source,
                seed=seed_conformer_seed,
                max_attempts=seed_max_attempts,
                use_uff_opt=seed_use_uff_opt,
                seed_n_confs=seed_n_confs,
                seed_prune_rms_thresh=seed_prune_rms_thresh,
                seed_max_ff_iters=seed_max_ff_iters,
                seed_energy_window=seed_energy_window,
                seed_topk_project=seed_topk_project,
            )
        except Exception as e:
            qc["code"] = QC_CODES["SEED_FAIL"]
            raise
        conf = mol_seed.GetConformer()
        lig_pos_seed = np.asarray(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_seed.GetNumAtoms())],
            dtype=np.float32,
        )
        lig["lig_atom_pos_seed"] = lig_pos_seed

        # projection target
        # projection target (labels)
        try:
            proj = project_crystal_to_reachable(
                mol_seed=mol_seed,
                mol_crystal=mol_crystal,
                torsion_groups=lig.get("torsion_groups", None),
                torsion_bonds=lig.get("rotatable_bonds", None),
                n_random=proj_n_random,
                refine_steps=proj_refine_steps,
                rng_seed=seed_conformer_seed,
            )
        except Exception as e:
            qc["code"] = QC_CODES["PROJECTION_FAIL"]
            raise
        lig["lig_atom_pos_proj"] = proj["coords_proj"]
        lig["proj_torsion_angles_deg"] = proj["torsion_angles_deg"]
        lig["proj_rigid_R"] = proj["rigid_R"]
        lig["proj_rigid_t"] = proj["rigid_t"]

        # ensure torsion definitions are written into the cache in a single place
        # (canonical schema: rotatable_bonds [T,2] + torsion_groups list[list[int]])
        lig["torsion_groups"] = proj["torsion_groups"]
        lig["rotatable_bonds"] = proj["rotatable_bonds"]
        if proj.get("torsion_groups_meta", None) is not None:
            lig["torsion_groups_meta"] = proj["torsion_groups_meta"]

        qc["proj_rmsd"] = float(proj["rmsd"])
        qc["rigid_only_rmsd"] = float(proj["rigid_only_rmsd"])

        # anchors (cached, deterministic, no external pocket tool dependency)
        cfg = AnchorConfig(**(anchor_cfg or {}))
        anchor_pos, anchor_feat, anchor_stats = build_anchors_from_pdb(pdb_path, cfg=cfg)
        meta["anchor_stats"] = anchor_stats

        # inter topology
        inter = build_inter_topology(n_atom=n_atom, n_res=n_res, n_anchor=int(anchor_pos.shape[0]), mode=inter_mode)
        # anchor-res mapping (for heatmap propagation later)
        ar_map = build_anchor_res_mapping(anchor_pos, prot["prot_res_pos"])

        graph = {}
        graph.update(prot)
        graph.update(lig)
        graph["anchor_pos"] = anchor_pos
        graph["anchor_feat"] = anchor_feat
        graph.update(inter)
        graph.update(ar_map)

        qc["n_res"] = int(n_res)
        qc["n_atom"] = int(n_atom)
        qc["n_anchor"] = int(anchor_pos.shape[0])
        qc["ok"] = True
        qc["code"] = QC_CODES["OK"]

        # save
        graph_file = out_dir / "graph.pt"
        saved_name = save_graph(graph, graph_file)
        meta["graph_file"] = saved_name

        # meta (seed/proj info)
        try:
            import rdkit
            meta["rdkit_version"] = getattr(rdkit, "__version__", None)
        except Exception:
            meta["rdkit_version"] = None
        meta["seed"] = seed_meta
        meta["projection"] = {
            "n_random": int(proj_n_random),
            "refine_steps": int(proj_refine_steps),
            "rng_seed": int(seed_conformer_seed),
        }
        meta["inter_topology"] = {"mode": str(inter_mode).lower().strip()}

    except Exception as e:
        qc["ok"] = False
        qc["message"] = f"{type(e).__name__}: {e}"
        if qc.get("code") is None or qc.get("code") == QC_CODES["UNKNOWN"]:
            qc["code"] = QC_CODES["UNKNOWN"]
        meta["traceback"] = traceback.format_exc(limit=20)

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    return {"meta": meta, "qc": qc}
