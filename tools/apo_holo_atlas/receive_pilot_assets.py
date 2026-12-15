"""Verify explicit pilot assets in staging, preserving conflicting targets."""
import argparse
import json
import tarfile
from pathlib import Path, PurePosixPath
from acquire_sources import sha256, publish_json, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--staging', type=Path, required=True)
    args = p.parse_args()
    root, staging = args.root.resolve(), args.staging.resolve()
    if root not in staging.parents or staging.exists():
        raise ValueError('Require a new staging directory within Atlas')
    staging.mkdir(parents=True)
    with tarfile.open(args.package, 'r:gz') as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or '..' in relative.parts or not member.isfile():
                raise ValueError('Unsafe archive member')
            if not (member.name.startswith('structures/raw_mmcif/') or member.name.startswith('sources/CCD/')):
                raise ValueError('Unexpected pilot asset prefix')
            target = staging / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('xb') as dest:
                while block := source.read(8 << 20):
                    dest.write(block)
    verified = []
    for receipt in sorted(staging.rglob('*.source.json')):
        record = json.loads(receipt.read_text())
        asset = receipt.with_name(receipt.name[:-12])
        if asset.stat().st_size != record['bytes'] or sha256(asset) != record['sha256']:
            raise RuntimeError('Pilot relay checksum mismatch:' + str(asset))
        relative = asset.relative_to(staging)
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        old_partial = target.with_name(target.name + '.partial.source.json')
        if old_partial.exists():
            previous = json.loads(old_partial.read_text())
            if previous['url'] != record['url'] or (previous.get('etag') and record.get('etag') and previous['etag'] != record['etag']):
                raise RuntimeError('Preserve source-validator conflict:' + str(target))
        if target.exists():
            if target.stat().st_size != record['bytes'] or sha256(target) != record['sha256']:
                raise RuntimeError('Preserve existing asset conflict:' + str(target))
        else:
            asset.replace(target)
        target_receipt = target.with_name(target.name + '.source.json')
        if not target_receipt.exists():
            receipt.replace(target_receipt)
        verified.append(dict(relative=str(relative), bytes=record['bytes'], sha256=record['sha256']))
    publish_json(staging / 'relay_verified.json', dict(completed_at=stamp(), verified=verified, count=len(verified)))
    print('[PILOT_ASSETS_VERIFIED] ' + str(len(verified)), flush=True)


if __name__ == '__main__':
    main()
