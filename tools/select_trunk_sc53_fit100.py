"""Freeze SC53 rich100 from the full existing survey; CPU, no NN/PT writes."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

def band(v, cuts, labels):
    if v is None or not math.isfinite(v):
        return "UNKNOWN"
    return labels[sum(v >= x for x in cuts)]

MAPPING_POLICY = "trunk-sc53-fit100-mapping-policy-v1"

def read_mapping_policy(path, alerts):
    policy = json.loads(path.read_text(encoding="utf-8"))
    if policy.get("protocol") != MAPPING_POLICY or policy.get("scope") != "SC53_RICH100_ONLY":
        raise ValueError("FIT_MAPPING_POLICY_SCOPE_OR_PROTOCOL")
    repaired = {r["UID"]: r for r in policy["repaired"]}
    excluded = {r["UID"]: r for r in policy["excluded"]}
    if (len(repaired) != len(policy["repaired"]) or len(excluded) != len(policy["excluded"])
            or repaired.keys() & excluded.keys()
            or repaired.keys() | excluded.keys() != set(alerts)):
        raise ValueError("FIT_MAPPING_POLICY_UID_PARTITION")
    for uid, row in repaired.items():
        g, a = row["geometry"], row["alias"]
        if (g.get("sample_uid") != uid or g.get("status") != "MEASURED"
                or a.get("sample_build_uid") != row["new_build_uid"]):
            raise ValueError("FIT_MAPPING_POLICY_REPAIRED_IDENTITY")
    return repaired, excluded

def selection_reference(original, geometry, repaired, excluded):
    """Use fresh descriptors for repaired builds, never relabel an uncertain UID."""
    uid = original["sample_uid"]
    if uid in excluded:
        return None
    if uid in repaired:
        row = repaired[uid]
        a = row["alias"]
        if not any(x["root"] == a["root"] and x["index"] == a["index"]
                   for x in original["aliases"]):
            raise ValueError("FIT_REPAIRED_ALIAS_NOT_IN_SURVEY:" + uid)
        return a, row["geometry"]
    a = min(original["aliases"], key=lambda a: (
        any(s in a["root"].lower() for s in ("transfer", "package", "view", "trial", "pilot")),
        len(a["root"]), a["root"]))
    return a, geometry

def select(survey, chain_screen, correspondence, output, mapping_policy):
    import numpy as np
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import csr_matrix, vstack
    start = time.process_time()
    inventory = json.loads((survey/"inventory.json").read_text())["rows"]
    print("SC53_SELECTION inventory_loaded", len(inventory), flush=True)
    chem = json.loads((survey/"chemistry_all.json").read_text())
    geo = {r["sample_uid"]: r for r in map(json.loads, (survey/"geometry_all.jsonl").open())}
    chains = {r["sample_uid"]: r for r in map(json.loads, chain_screen.open())}
    alerts = {r["sample_uid"] for r in json.loads(correspondence.read_text())}
    repaired, unresolved = read_mapping_policy(mapping_policy, alerts)
    print("SC53_SELECTION descriptors_loaded", flush=True)
    # Only the 17 repaired identities need refreshing; no all-PT rescan.
    for uid, row in repaired.items():
        manifest = json.loads((Path(row["geometry"]["directory"])/"artifact_manifest.json").read_text())
        if manifest["sample_uid"] != uid or manifest["build_uid"] != row["new_build_uid"]:
            raise ValueError("FIT_REPAIRED_BUILD_CHANGED_REFRESH_POLICY:" + uid)
    rows, excluded = [], Counter()
    for original in inventory:
        uid = original["sample_uid"]
        g, c, ch = geo.get(uid, {}), chem.get(uid, {}), chains.get(uid)
        if ch is None:
            raise ValueError("CHAIN_CENSUS_UID_MISSING:"+uid)
        reference = selection_reference(original, g, repaired, unresolved)
        if reference is None:
            excluded["reference_mapping_alert_not_selected_for_fit"] += 1
            continue
        a, g = reference
        if not g.get("ligand_reference_complete") or not g.get("alignment_valid"):
            excluded["reference_incomplete_or_alignment_invalid"] += 1
            continue
        if g.get("target_atom_coverage", 0) < .9:
            excluded["fit_reference_coverage_lt90pct"] += 1
            continue
        feat = c.get("chemistry") or {}
        seqs = sorted(set(c.get("chains") or []))
        # Incorrect cached chain counts are NOT used; real chain census owns it.
        nchain = ch["actual_chain_n"]
        mw, rot = feat.get("molecular_weight_Da"), feat.get("rdkit_rotatable_bonds")
        nr = g["n_res"]
        row = dict(UID=uid, id=a["id"], root=a["root"], input_index=a["index"],
            build_uid=a["sample_build_uid"], family=a["family"], n_res=nr,
            ligand_heavy_atoms=g["ligand_heavy_atoms"], actual_chain_n=nchain,
            labels=feat.get("labels") or ["UNKNOWN"], MW_Da=mw, rotors=rot,
            motion_A=g.get("PT_gauge_R5_BB_A"), reference_coverage=g["target_atom_coverage"],
            reference_alignment_valid=True, chain_sequence_keys=seqs,
            MW_bin=band(mw,[200,400,700],["lt200","200_400","400_700","ge700"]),
            rotor_bin=band(rot,[1,6,16],["0","1_5","6_15","ge16"]),
            motion_bin=band(g.get("PT_gauge_R5_BB_A"),[.35,1,2],["lt035","035_1","1_2","ge2"]),
            receptor_bin=band(nr,[250,600,1200],["lt250","250_600","600_1200","ge1200"]),
            chain_bin="single" if nchain==1 else "multi",
            mapping_alert=False, mapping_repaired_current_build=uid in repaired,
            symmetry_risk=ch.get("symmetry_site_risk",False))
        rows.append(row)
    rows.sort(key=lambda r:r["UID"])
    n=len(rows)
    print("SC53_SELECTION eligible", n, flush=True)
    feats=[set(["family:"+r["family"],"chain:"+r["chain_bin"],
        "MW:"+r["MW_bin"],"rotor:"+r["rotor_bin"],"motion:"+r["motion_bin"],
        "size:"+r["receptor_bin"]]+["chem:"+k for k in r["labels"]]) for r in rows]
    counts=Counter(k for f in feats for k in f)
    mats=[csr_matrix(np.ones((1,n)))];lo=[100.];hi=[100.]
    minimums={}
    def constraint(mask, low, high):
        mats.append(csr_matrix(np.asarray(mask,dtype=float).reshape(1,-1)));lo.append(low);hi.append(high)
    constraint([r["chain_bin"]=="single" for r in rows],50,50)
    constraint([r["actual_chain_n"]>=3 for r in rows],10,25)
    constraint([r["n_res"]>=2500 for r in rows],2,np.inf)
    for k,num in sorted(counts.items()):
        if k.endswith("UNKNOWN"):continue
        required=min(num,4 if k.startswith("family:") else 5 if k.startswith("chem:") else
                     6 if k=="size:ge1200" else 12 if not k.startswith("chain:") else 0)
        if required:
            constraint([k in f for f in feats],required,np.inf);minimums[k]=required
    fixed_ids=["6h9v","1o6i","1bqn","4u2y","3m3r","2zux__1__1.A__1.O",
               "1ew9","1dqx","1c5f","1d7i"]
    fixed, unavailable=[],[]
    for ident in fixed_ids:
        found=[i for i,r in enumerate(rows) if r["id"]==ident]
        if len(found)==1:
            mask=np.zeros(n);mask[found[0]]=1;constraint(mask,1,1);fixed.append(ident)
        else:unavailable.append(dict(id=ident,reason="reference eligibility or exact ID unavailable",n=len(found)))
    # Avoid multiplying one exact receptor sequence across ligands; capped at2.
    # The fixed regression witnesses remain explicit; no claim of family-independent sampling.
    groups={}
    for i,r in enumerate(rows):
        key=tuple(r["chain_sequence_keys"])
        if key:groups.setdefault(key,[]).append(i)
    for inds in groups.values():
        if len(inds)>2:
            mask=np.zeros(n);mask[inds]=1;constraint(mask,0,2)
    tie=np.array([int(hashlib.sha256(("SC53_fit100_20261111|"+r["UID"]).encode()).hexdigest()[:12],16)/16**12 for r in rows])
    print("SC53_SELECTION solve", n, "variables", len(lo), "constraints", flush=True)
    result=milp(tie,integrality=np.ones(n),bounds=Bounds(0,1),
        constraints=LinearConstraint(vstack(mats,format='csc'),np.array(lo),np.array(hi)),
        options={"time_limit":90,"mip_rel_gap":0})
    if result.x is None:
        raise RuntimeError("RICH100_SELECTION_NO_FEASIBLE_PANEL:"+result.message)
    chosen=[r for r,x in zip(rows,result.x) if x>.5]
    if len(chosen)!=100:raise ValueError("NOT100")
    actual=Counter(k for r in chosen for k in feats[rows.index(r)])
    if not all(actual[k]>=v for k,v in minimums.items()):raise ValueError("COVERAGE_CONSTRAINT")
    output.mkdir(parents=True,exist_ok=False)
    receipt=dict(status="FROZEN_SC53_RICH100_CPU_SELECTION",seed=20261111,
        objective="training-only capacity/convergence, not generalization",
        total_published_UIDs=len(inventory),eligible=n,excluded_selection_only=dict(excluded),
        mapping_policy=str(mapping_policy),mapping_exclusion_scope="SC53_RICH100_ONLY",
        mapping_repaired_descriptor_n=len(repaired),mapping_unresolved_excluded_n=len(unresolved),
        selection_uses="existing input/reference/chemistry descriptors and explicit historical witnesses; no new model output",
        fixed_witnesses=fixed,unavailable_witnesses=unavailable,requirements=minimums,
        counts=dict(actual),solver=result.message,solver_optimal=bool(result.success),
        selected_UID_n=len({r["UID"] for r in chosen}),
        unmodified_PT=True,NN_calls=0,GPU_used=False,CPU_seconds=time.process_time()-start)
    for name,data in [("panel100.json",dict(training=chosen,evaluation=chosen)),
                      ("selection_receipt.json",receipt)]:
        with (output/name).open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(receipt,ensure_ascii=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--survey",type=Path,required=True)
    p.add_argument("--chain-screen",type=Path,required=True)
    p.add_argument("--correspondence",type=Path,required=True)
    p.add_argument("--mapping-policy",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();select(a.survey,a.chain_screen,a.correspondence,a.output,a.mapping_policy)
if __name__=="__main__":main()

