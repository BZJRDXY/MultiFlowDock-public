from __future__ import annotations

import numpy as np

from multiflowdock.chemistry.protein import parse_pdb_residues, residue_features


def build_protein_residue_graph(
    pdb_path: str,
    k: int = 30,
    add_seq_edges: bool = True,
    seq_dist_threshold: float = 1.9,
    ca_neighbor_threshold: float = 4.5,
    preserve_pdb_residue_order: bool = False,
) -> dict:
    """Build a lightweight residue graph.

    - Nodes: residues (AA20 or UNK after mapping)
    - Positions: CA if present else centroid
    - Features: 21+4 dims (AA20+UNK one-hot + coarse physchem flags)
    - Edges: CA kNN + optional sequence edges

    Extra masks to stabilize downstream training / supervision:
    - prot_res_bb_complete: backbone atoms N/CA/C/O are present
    - prot_res_chi1_valid: chi1 torsion is computable from available atoms
    - prot_res_is_modified: raw residue name != canonical mapping
    """
    residues = parse_pdb_residues(
        pdb_path, preserve_observed_order=preserve_pdb_residue_order
    )
    if len(residues) == 0:
        raise ValueError("No residues parsed from PDB (ATOM records).")

    ids = [f"{r.chain}:{r.resseq}:{r.icode}:{r.resname}" for r in residues]
    chain = [r.chain for r in residues]
    resseq = np.asarray([int(r.resseq) for r in residues], dtype=np.int32)
    icode = [r.icode for r in residues]

    resname_raw = [r.resname_raw for r in residues]
    resname = [r.resname for r in residues]
    is_modified = np.asarray([bool(r.is_modified) for r in residues], dtype=np.uint8)

    has_ca = np.asarray([bool(r.has_ca) for r in residues], dtype=np.uint8)
    bb_complete = np.asarray([bool(r.bb_complete) for r in residues], dtype=np.uint8)
    chi1_valid = np.asarray([bool(r.chi1_valid) for r in residues], dtype=np.uint8)

    pos = np.stack([r.ca for r in residues], axis=0).astype(np.float32)
    pos_centroid = np.stack([r.centroid for r in residues], axis=0).astype(np.float32)
    feat = np.stack([residue_features(r.resname) for r in residues], axis=0).astype(np.float32)

    # kNN edges on CA coordinates
    N = pos.shape[0]
    d2 = np.sum((pos[:, None, :] - pos[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    knn = np.argsort(d2, axis=1)[:, : min(k, N - 1)]

    edges = []
    etype = []  # 0=knn, 1=seq
    for i in range(N):
        for j in knn[i]:
            edges.append((i, int(j)))
            etype.append(0)

    # add seq edges
    if add_seq_edges:
        seq_dist_threshold = float(seq_dist_threshold)
        ca_neighbor_threshold = float(ca_neighbor_threshold)
        for i in range(N - 1):
            ri = residues[i]
            rj = residues[i + 1]
            if ri.chain != rj.chain:
                continue

            ok = False
            if ri.c is not None and rj.n is not None:
                if float(np.linalg.norm(ri.c - rj.n)) <= seq_dist_threshold:
                    ok = True
            else:
                # fallback: CA proximity + roughly consecutive residue number
                if abs(int(rj.resseq) - int(ri.resseq)) <= 1:
                    if float(np.linalg.norm(pos[i + 1] - pos[i])) <= ca_neighbor_threshold:
                        ok = True

            if ok:
                edges.append((i, i + 1))
                etype.append(1)
                edges.append((i + 1, i))
                etype.append(1)

    edge_index = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
    edge_type = np.asarray(etype, dtype=np.uint8) if etype else np.zeros((0,), dtype=np.uint8)

    # edge attr: vector + dist
    src = edge_index[0]
    dst = edge_index[1]
    vec = pos[dst] - pos[src]
    dist = np.linalg.norm(vec, axis=1, keepdims=True)
    edge_attr = np.concatenate([vec, dist], axis=1).astype(np.float32)

    return {
        "prot_res_ids": ids,
        "prot_res_chain": chain,
        "prot_res_resseq": resseq,
        "prot_res_icode": icode,
        "prot_res_resname_raw": resname_raw,
        "prot_res_resname": resname,
        "prot_res_is_modified": is_modified,
        "prot_res_has_ca": has_ca,
        "prot_res_bb_complete": bb_complete,
        "prot_res_chi1_valid": chi1_valid,
        "prot_res_pos": pos,
        "prot_res_pos_centroid": pos_centroid,
        "prot_res_feat": feat,
        "prot_res_edge_index": edge_index,
        "prot_res_edge_attr": edge_attr,
        "prot_res_edge_type": edge_type,
    }
