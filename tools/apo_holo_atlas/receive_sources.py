#!/usr/bin/env python3
"""Verify a local relay against its acquisition receipts, then publish source assets."""
import argparse
import json
from pathlib import Path

from acquire_sources import sha256, publish_json, inspect_plinder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--incoming", type=Path, required=True)
    parser.add_argument("--source", choices=("plinder", "ahoj"), required=True)
    args = parser.parse_args()
    root, incoming = args.root.resolve(), args.incoming.resolve()
    if root not in incoming.parents:
        raise ValueError("Relay staging must remain within the dataset root")
    published = []
    for receipt in sorted(incoming.rglob("*.source.json")):
        if receipt.name.endswith(".partial.source.json"):
            continue
        record = json.loads(receipt.read_text())
        asset = receipt.with_name(receipt.name[:-12])
        if asset.stat().st_size != record["bytes"] or sha256(asset) != record["sha256"]:
            raise RuntimeError(f"Relay content checksum mismatch: {asset}")
        relative = asset.relative_to(incoming)
        target = root / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.stat().st_size != record["bytes"] or sha256(target) != record["sha256"]:
                raise RuntimeError(f"Preserve conflicting existing source: {target}")
            print(f"[MATCH_EXISTING] {relative}", flush=True)
        else:
            asset.replace(target)
            print(f"[PUBLISHED] {relative}", flush=True)
        destination_receipt = target.with_name(target.name + ".source.json")
        if not destination_receipt.exists():
            receipt.replace(destination_receipt)
        published.append({"path": str(relative), "sha256": record["sha256"]})
    publish_json(incoming / "relay_verified.json", published)
    if args.source == "plinder":
        inspect_plinder(root)


if __name__ == "__main__":
    main()
