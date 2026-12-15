#!/usr/bin/env python3
"""Inventory official CryptoBench and prepare a bounded, stratified TRAIN subset.

Native coordinates are preserved. Chemistry and CIF/PDB conversion reuse the
existing experimental-pair bridge. Difficulty is never an admission threshold.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import gemmi
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def difficulty(value):
    return "2-3" if value < 3 else "3-4" if value < 4 else "4-6" if value < 6 else "6+"


def inventory(raw, output):
    data = json.loads((raw / "dataset.json").read_text())
    folds = json.loads((raw / "folds.json").read_text())
    membership = {}
    for fold, apoes in folds.items():
        for apo in apoes:
            if apo in membership:
                raise ValueError("OVERLAPPING_OFFICIAL_FOLDS:" + apo)
            membership[apo] = fold
    if set(membership) != set(data):
        raise ValueError("OFFICIAL_FOLDS_DATASET_MISMATCH")
    archive = zipfile.ZipFile(raw / "auxiliary-data/cif-files.zip")
    names = {Path(n).stem.lower(): n for n in archive.namelist() if n.endswith(".cif")}
    rows = []
    for apo in sorted(data):
        for index, record in enumerate(data[apo]):
            row = dict(record, apo_pdb_id=apo, record_index=index, official_fold=membership[apo],
                       split="test" if membership[apo] == "test" else "train")
            row["sample_id"] = "CB_" + "_".join(str(x) for x in (
                apo, record["apo_chain"], record["holo_pdb_id"], record["holo_chain"],
                record["ligand"], record["ligand_chain"], record["ligand_index"], f"R{index:04}"))
            from multiflowdock.data_v2.contracts import safe_raw_sample_component
            safe_raw_sample_component(row["sample_id"])
            row["difficulty_bin"] = difficulty(float(record["pRMSD"]))
            row["single_chain_record"] = all(len({v.rsplit("_", 1)[0] for v in record[k]}) == 1
                for k in ("apo_pocket_selection", "holo_pocket_selection"))
            row["cif_present"] = apo in names and record["holo_pdb_id"].lower() in names
            rows.append(row)
    (output / "all_relations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = dict(apo_n=len(data), relation_n=len(rows), folds={k: len(v) for k, v in folds.items()},
                   split_relations=dict(Counter(r["split"] for r in rows)),
                   main_train_bins=dict(Counter(r["difficulty_bin"] for r in rows
                       if r["split"] == "train" and r.get("is_main_holo_structure"))),
                   missing_cif_relations=sum(not r["cif_present"] for r in rows),
                   single_chain_relations=sum(r["single_chain_record"] for r in rows),
                   source_hashes={n: digest(raw / n) for n in ("dataset.json", "folds.json")},
                   selection_policy="official TRAIN main records; four pRMSD bins; SHA256(seed=20261002, sample_id) order; round-robin; one apo/UniProt; max 64 attempts",
                   cross_dataset_overlap="PDB entry scan below; sequence/ligand similarity audit still required for generalization")
    write_json(output / "inventory.json", summary)
    return rows, archive, names


def extract_structure(pdb, archive, names, output):
    destination = output / "cif" / (pdb.lower() + ".cif")
    if not destination.exists():
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(archive.read(names[pdb.lower()]))
    return gemmi.read_structure(str(destination)), destination


def protein_chain(structure, author):
    if len(structure) != 1:
        raise ValueError("MULTIPLE_MODELS_REQUIRE_REVIEW")
    matches = [c for c in structure[0] if c.name == author]
    if len(matches) != 1:
        raise ValueError("AUTHOR_CHAIN_NOT_UNIQUE:" + author)
    chain = gemmi.Chain(author)
    for residue in matches[0]:
        if residue.entity_type == gemmi.EntityType.Polymer:
            chain.add_residue(residue.clone())
    labels = {r.subchain for r in chain}
    if not len(chain) or len(labels) != 1:
        raise ValueError("POLYMER_LABEL_NOT_UNIQUE:" + author)
    result = gemmi.Structure(); model = gemmi.Model("1"); model.add_chain(chain); result.add_model(model)
    return result, next(iter(labels))


def ligand_instance(structure, row, *, protein_chains=None, forced_altloc=None):
    protein_chains = set(protein_chains or [row['holo_chain']])
    matches = [(c, r) for c in structure[0] for r in c
               if c.name == row["ligand_chain"] and r.name == row["ligand"]
               and str(r.seqid) == str(row["ligand_index"])]
    if len(matches) != 1:
        raise ValueError("LIGAND_INSTANCE_NOT_UNIQUE:" + str(len(matches)))
    chain, residue = matches[0]
    alts = sorted({a.altloc for a in residue if a.altloc not in ("\x00", " ")})
    selected = max(alts, key=lambda alt: (sum(a.occ for a in residue if a.altloc == alt), -ord(alt))) if alts else "\x00"
    if forced_altloc is not None:
        if forced_altloc not in alts:
            raise ValueError('LIGAND_ALTLOC_NOT_DEPOSITED')
        selected = forced_altloc
    kept = gemmi.Residue(); kept.name = residue.name; kept.seqid = residue.seqid; kept.het_flag = "H"
    for atom in residue:
        if atom.element.name.upper() not in {"H", "D"} and atom.altloc in ("\x00", " ", selected):
            clone = atom.clone(); clone.altloc = "\x00"; kept.add_atom(clone)
    if len({a.name for a in kept}) != len(kept) or not len(kept):
        raise ValueError("LIGAND_HEAVY_ATOMS_NOT_UNIQUE")
    for connection in structure.connections:
        for partner in (connection.partner1, connection.partner2):
            if partner.chain_name == chain.name and partner.res_id.seqid == residue.seqid:
                raise ValueError("DEPOSITED_LIGAND_LINK_REQUIRES_REVIEW")
    xyz = np.array([list(a.pos) for a in kept]); tree = cKDTree(xyz)
    for c in structure[0]:
        for r in c:
            if c.name == chain.name and r.seqid == residue.seqid and r.name == residue.name:
                continue
            for a in r:
                if a.element.is_metal and tree.query(list(a.pos))[0] < 3.5:
                    raise ValueError("NEAR_LIGAND_METAL_REQUIRES_REVIEW")
                if r.entity_type == gemmi.EntityType.Polymer and c.name not in protein_chains:
                    if a.element.name not in {"H", "D"} and tree.query(list(a.pos))[0] <= 4.5:
                        raise ValueError("OTHER_PROTEIN_CHAIN_CONTACT_REQUIRES_MULTICHAIN")
    result = gemmi.Structure(); model = gemmi.Model("1"); out_chain = gemmi.Chain("L")
    out_chain.add_residue(kept); model.add_chain(out_chain); result.add_model(model)
    return result, xyz, selected


def _multichain_proteins(apo, holo, row, *, pocket_pairs=None):
    """Use only official bijective chain pairs present in native biological assemblies."""
    if len(row['apo_pocket_selection']) != len(row['holo_pocket_selection']):
        raise ValueError('OFFICIAL_POCKET_LENGTH_MISMATCH')
    correspondence = {}
    for ak, hk in pocket_pairs if pocket_pairs is not None else zip(row['apo_pocket_selection'], row['holo_pocket_selection']):
        ac, hc = ak.rsplit('_', 1)[0], hk.rsplit('_', 1)[0]
        if hc in correspondence and correspondence[hc] != ac:
            raise ValueError('OFFICIAL_CHAIN_PAIR_NONBIJECTIVE')
        correspondence[hc] = ac
    if len(set(correspondence.values())) != len(correspondence):
        raise ValueError('OFFICIAL_CHAIN_PAIR_NONBIJECTIVE')
    def select(structure, authors):
        if len(structure) != 1:
            raise ValueError('MULTIPLE_MODELS_REQUIRE_REVIEW')
        evidence = []
        for assembly in structure.assemblies:
            for generator in assembly.generators:
                covered = set(generator.chains)
                for chain in structure[0]:
                    if any(r.subchain in generator.subchains for r in chain):
                        covered.add(chain.name)
                identity_present = any(np.allclose(np.asarray(op.transform.mat), np.eye(3), atol=1e-8)
                    and np.allclose(list(op.transform.vec), [0,0,0], atol=1e-8)
                    for op in generator.operators)
                if set(authors) <= covered and identity_present:
                    evidence.append(assembly.name)
        if not evidence:
            raise ValueError('MULTICHAIN_NATIVE_ASSEMBLY_EVIDENCE_MISSING')
        out=gemmi.Structure(); model=gemmi.Model('1'); labels={}; xyz={}
        for author in sorted(authors):
            one,label=protein_chain(structure,author)
            model.add_chain(one[0][0].clone());labels[author]=label
            xyz[author]=np.array([list(a.pos) for r in one[0][0] for a in r if a.element.name not in ('H','D')])
        # Connected native receptor contact graph; no independent per-chain fit.
        reached={next(iter(authors))}
        while True:
            added={other for other in authors if other not in reached and any(
                float(np.min(cKDTree(xyz[first]).query(xyz[other])[0])) <= 5.0 for first in reached)}
            if not added: break
            reached.update(added)
        if reached != set(authors):
            raise ValueError('MULTICHAIN_NATIVE_CONTACT_GRAPH_DISCONNECTED')
        out.add_model(model)
        return out,labels,evidence
    a,al,ae=select(apo,set(correspondence.values()))
    h,hl,he=select(holo,set(correspondence))
    return a,h,{hc:al[ac] for hc,ac in correspondence.items()},al,dict(
        official_chain_pairs=correspondence,apo_assembly_ids=ae,holo_assembly_ids=he,
        native_contact_cutoff_a=5.0,coordinates_transformed=False)


def prepare(row, archive, names, output, ccd_sources, *, accurate_cip=False, allow_multichain=False,
            recover_unknown_charge=False, validated_pocket_pairs=None, residue_correspondence_evidence=None,
            normalize_sifts_targets=False):
    from build_dockgen_target_ligands import build_single
    from multiflowdock.data_v2.experimental_pairs import prepare_pair,parse_author_residue_id
    from multiflowdock.coflowdock.apo2mol import read_residue_atom_table, build_apo_holo_residue_mapping_for_audit, _kabsch_mobile_to_target
    source = output / "exports" / row["sample_id"]; source.mkdir(parents=True)
    if validated_pocket_pairs is not None:
        if (not residue_correspondence_evidence or len(validated_pocket_pairs)!=len(row['apo_pocket_selection'])
            or len(validated_pocket_pairs)!=len(row['holo_pocket_selection'])
            or {p[0] for p in validated_pocket_pairs}!=set(row['apo_pocket_selection'])
            or {p[1] for p in validated_pocket_pairs}!=set(row['holo_pocket_selection'])):
            raise ValueError('VALIDATED_POCKET_CORRESPONDENCE_SET_MISMATCH')
    apo, apo_path = extract_structure(row["apo_pdb_id"], archive, names, output)
    holo, holo_path = extract_structure(row["holo_pdb_id"], archive, names, output)
    multichain = allow_multichain and not row['single_chain_record']
    if multichain:
        apo_protein,holo_protein,chain_mapping,apo_labels,assembly_evidence = _multichain_proteins(apo,holo,row,pocket_pairs=validated_pocket_pairs)
        apo_label=holo_label=None
    else:
        apo_protein, apo_label = protein_chain(apo, row["apo_chain"])
        holo_protein, holo_label = protein_chain(holo, row["holo_chain"])
        chain_mapping={row['holo_chain']:apo_label};apo_labels={row['apo_chain']:apo_label}
        assembly_evidence=None
    lig, lig_xyz, altloc = ligand_instance(holo, row, protein_chains=chain_mapping)
    lig.write_pdb(str(source / "ligand_observed.pdb"))
    # CCD files already downloaded by another study are read-only reuse sources.
    ccd = output / "ccd"; ccd.mkdir(exist_ok=True)
    for root in ccd_sources:
        old = root / (row["ligand"] + ".cif")
        if old.is_file() and not (ccd / old.name).exists():
            shutil.copy2(old, ccd / old.name); break
    chemistry = build_single(dict(target_components=[dict(ccd=row["ligand"])],
        official_ligand=str(source / "ligand_observed.pdb")), ccd, source / "holo_ligand.sdf",
        accurate_cip=accurate_cip, recover_unknown_charge=recover_unknown_charge)
    apo_protein.make_mmcif_document().write_file(str(source / "apo_protein.cif"))
    holo_protein.make_mmcif_document().write_file(str(source / "holo_protein.cif"))
    authority_pairs=None
    if normalize_sifts_targets:
        if validated_pocket_pairs is None:raise ValueError('SIFTS_POCKET_EVIDENCE_REQUIRED')
        from tools.audit_cryptobench_sifts_pairs import sifts_mapping,observed_residues,full_observed_pairs
        # Chain identity came from unique official-set SIFTS assignment, not
        # spatial fitting. Expand only within those already confirmed chains.
        authority_chains={h.rsplit('_',1)[0]:a.rsplit('_',1)[0] for a,h in validated_pocket_pairs}
        authority_pairs=full_observed_pairs(
            sifts_mapping(Path(residue_correspondence_evidence['apo_sifts'])),
            sifts_mapping(Path(residue_correspondence_evidence['holo_sifts'])),
            observed_residues(apo_protein),observed_residues(holo_protein),authority_chains)
        if not set(map(tuple,validated_pocket_pairs))<=set(authority_pairs):
            raise ValueError('FULL_SIFTS_OFFICIAL_POCKET_NOT_COVERED')
    write_json(source / "pair.json", dict(candidate_id=row["sample_id"],
        chain_mapping=chain_mapping, scope="CryptoBench official experimental pair",
        official_record=row, source_apo_cif=str(apo_path), source_holo_cif=str(holo_path),
        apo_label_chain=apo_label, holo_label_chain=holo_label, ligand_altloc=altloc, chemistry=chemistry,
        recovery_policy=dict(accurate_cip=accurate_cip,multichain=multichain),assembly_evidence=assembly_evidence,
        validated_pocket_pairs=validated_pocket_pairs,residue_correspondence_evidence=residue_correspondence_evidence))
    if authority_pairs is not None:
        pair=json.loads((source/'pair.json').read_text())
        pair['authoritative_target_residue_pairs']=authority_pairs
        write_json(source/'pair.json',pair)
    dest = output / "prepared" / "samples" / row["sample_id"]
    result = prepare_pair(source, dest)
    a = read_residue_atom_table(dest / "apo.pdb"); h = read_residue_atom_table(dest / "holo.pdb")
    mapping, mapping_meta = build_apo_holo_residue_mapping_for_audit(a, h)
    # Official residue correspondence must agree with the exact PT mapper.
    official_pairs = validated_pocket_pairs if validated_pocket_pairs is not None else list(zip(row["apo_pocket_selection"], row["holo_pocket_selection"]))
    if len(row["apo_pocket_selection"]) != len(row["holo_pocket_selection"]):
        raise ValueError("OFFICIAL_POCKET_LENGTH_MISMATCH")
    def key(value, role):
        residue = value.rsplit("_", 1)[1];num,icode=parse_author_residue_id(residue)
        author=value.rsplit('_',1)[0]
        chain=(result['apo_label_to_pdb'][apo_labels[author]] if role=='apo'
               else result['holo_author_to_pdb'][author])
        original=(chain,num,icode)
        if role=='holo' and authority_pairs is not None:
            lookup={tuple(x['original']):tuple(x['normalized']) for x in result['target_residue_id_normalization']['original_to_normalized']}
            return lookup[original]
        return original
    if any(mapping.get(key(ak,'apo')) != key(hk,'holo') for ak, hk in official_pairs):
        raise ValueError("OFFICIAL_POCKET_PT_MAPPING_DISAGREES")
    ca_pairs = [(ak, hk) for ak, hk in mapping.items() if "CA" in a[ak]["atoms"] and "CA" in h[hk]["atoms"]]
    if len(ca_pairs) < 20 or mapping_meta["common_res_ratio"] < 0.8:
        raise ValueError("PT_MAPPING_CONTRACT_NOT_MET")
    r, t, fit = _kabsch_mobile_to_target(np.array([h[hk]["atoms"]["CA"] for ak,hk in ca_pairs]),
                                      np.array([a[ak]["atoms"]["CA"] for ak,hk in ca_pairs]))
    # Occupancy screening only; this global fit never changes exported coordinates.
    normalized = gemmi.read_structure(str(dest / "holo.pdb"))
    # Single chain is always renamed to A by prepare_pair, ligand gauge is unchanged.
    transferred = lig_xyz @ r.T + t; occupancy = []
    tree = cKDTree(transferred)
    for c in apo[0]:
        for residue in c:
            if residue.entity_type == gemmi.EntityType.Polymer or residue.name in {"HOH", "DOD", "WAT"}:
                continue
            heavy = [list(at.pos) for at in residue if at.element.name not in {"H", "D"}]
            if heavy and min(tree.query(np.array(heavy))[0]) <= 4.5:
                occupancy.append(dict(chain=c.name, residue=str(residue.seqid), component=residue.name))
    if occupancy:
        raise ValueError("APO_SITE_COMPONENT_REQUIRES_REVIEW:" + json.dumps(occupancy))
    result.update(raw_sample_id=row["sample_id"], official_record=row, chemistry=chemistry,
                  mapping=mapping_meta, global_ca_fit_rmsd_a=float(fit), site_occupancy=occupancy)
    if validated_pocket_pairs is not None:
        result.update(validated_pocket_pairs=validated_pocket_pairs,
                      residue_correspondence_evidence=residue_correspondence_evidence)
    write_json(dest / "cryptobench_provenance.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--ccd-source", type=Path, action="append", default=[])
    p.add_argument("--count", type=int, default=16)
    args = p.parse_args()
    if not 8 <= args.count <= 16:
        p.error("count must be 8..16")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows, archive, names = inventory(args.raw_root, args.output_dir)
    queues = {b: [] for b in ("2-3", "3-4", "4-6", "6+")}
    for row in rows:
        if row["split"] == "train" and row.get("is_main_holo_structure") and row["single_chain_record"] and row["cif_present"]:
            queues[row["difficulty_bin"]].append(row)
    for queue in queues.values():
        queue.sort(key=lambda r: hashlib.sha256(("20261002:" + r["sample_id"]).encode()).hexdigest())
    passed=[]; attempts=[]; used_apo=set(); used_protein=set(); bin_counts=Counter()
    while len(passed) < args.count and len(attempts) < 64 and any(queues.values()):
        for b, queue in queues.items():
            if len(passed) >= args.count or len(attempts) >= 64:
                break
            if bin_counts[b] >= (args.count + 3)//4:
                continue
            while queue and (queue[0]["apo_pdb_id"] in used_apo or queue[0]["uniprot_id"] in used_protein):
                queue.pop(0)
            if not queue:
                continue
            row=queue.pop(0)
            try:
                result=prepare(row, archive, names, args.output_dir, args.ccd_source)
                passed.append(result); bin_counts[b]+=1; used_apo.add(row["apo_pdb_id"]); used_protein.add(row["uniprot_id"])
                attempt=dict(sample_id=row["sample_id"], difficulty_bin=b, status="PREPARED", pRMSD=row["pRMSD"])
            except Exception as exc:
                attempt=dict(sample_id=row["sample_id"], difficulty_bin=b, status="FAILED", pRMSD=row["pRMSD"], error=f"{type(exc).__name__}:{exc}")
                failed_dir=args.output_dir/"prepared"/"samples"/row["sample_id"]
                if failed_dir.exists():
                    target=args.output_dir/"failed_prepared"/row["sample_id"];target.parent.mkdir(exist_ok=True);failed_dir.rename(target)
            attempts.append(attempt)
            (args.output_dir/"preparation_attempts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in attempts))
            print("[PREPARE]",json.dumps(attempt),flush=True)
        if all(not q or bin_counts[b] >= (args.count+3)//4 for b,q in queues.items()):
            break
    selected=[dict(raw_sample_id=r["raw_sample_id"], sample_dir=r["source_sample"], **r["official_record"]) for r in passed]
    (args.output_dir/"selected.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected),encoding="utf-8")
    write_json(args.output_dir/"preparation_summary.json",dict(requested=args.count,prepared=len(passed),attempted=len(attempts),bins=dict(bin_counts),
        status="PREPARED" if len(passed)>=8 else "INSUFFICIENT_PREPARED", no_training=True))
    archive.close()
    if len(passed)<8:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
