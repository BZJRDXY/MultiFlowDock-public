"""Resolve a new Atlas delta or its immutable legacy parent by candidate ID."""
import argparse
import csv
import json
from pathlib import Path


def resolve(root,release,candidate_id,identity_index=None):
    if identity_index is not None:
        from atlas_shared_queue import ExistingPublishedQueue
        reference=ExistingPublishedQueue(root,identity_index).resolve(candidate_id)
        # Resolve this exact original member, never a coarse group's label.
        row=resolve(root,Path(reference["release"]),candidate_id)
        row["global_identity_reference"]={k:reference[k] for k in ("canonical_relation","state","gaps")}
        return row
    visited=set()
    while (release/"source_index.jsonl").exists():
        release=release.resolve()
        if release in visited:raise RuntimeError("Release parent cycle")
        visited.add(release)
        if not (release/"release_complete.json").exists():raise RuntimeError("Uncommitted release")
        with (release/"source_index.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                if row["candidate_id"]==candidate_id:return row
        release=Path(json.loads((release/"processing_view.json").read_text())["parent_release"])
    from audit_existing_access import resolve as legacy_resolve
    with (release/"asset_relation_index.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["candidate_id"]==candidate_id:return legacy_resolve(root,row)
    raise KeyError(candidate_id)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--release",type=Path,required=True)
    p.add_argument("--candidate-id",required=True);p.add_argument("--check",action="store_true")
    p.add_argument("--identity-index",type=Path,help="Optional exact global member index; original source labels/evidence preserved")
    a=p.parse_args()
    row=resolve(a.root,a.release,a.candidate_id,a.identity_index)
    if a.check:
        assets=row.get("coordinate_assets") or row.get("observed_assets")
        checked={}
        for name,value in assets.items():
            relative=value["path"] if isinstance(value,dict) else value
            path=a.root/relative
            if not path.is_file():raise FileNotFoundError(path)
            checked[name]=path.stat().st_size
        row["read_check"]=checked
    print(json.dumps(row,ensure_ascii=False))


if __name__=="__main__":main()

