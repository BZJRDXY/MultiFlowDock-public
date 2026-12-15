"""Freeze explicit newer-minor pilot validation assets; preserve original pins."""
import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import requests

from acquire_sources import publish_json, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    probe = json.loads(args.probe.read_text())
    listings = {urlsplit(r['url']).path: r for r in probe['requests'] if 'listed_coordinate_files' in r}
    assets, unresolved, checks = [], [], []
    with requests.Session() as session:
        session.headers['User-Agent'] = 'Experimental-ApoHolo-Atlas/explicit-snapshot-review'
        for original in probe['requested_exact_revisions']:
            path = urlsplit(original).path
            directory = path.rsplit('/', 1)[0] + '/'
            match = re.fullmatch(r'(pdb_[a-z0-9]{8})_xyz_v(\d+)-(\d+)\.cif\.gz', path.rsplit('/', 1)[1])
            if not match:
                raise ValueError('Unexpected exact-revision asset name')
            extended, major, minor = match.group(1), int(match.group(2)), int(match.group(3))
            listing = listings.get(directory)
            if listing is None:
                url = 'https://files-versioned.rcsb.org' + directory
                try:
                    response = session.get(url, timeout=(10, 20))
                    response.raise_for_status()
                    if len(response.content) > 2 << 20:
                        raise ValueError('Directory exceeded bounded size')
                    listing = dict(url=url, http_status=response.status_code,
                                   listed_coordinate_files=sorted(set(re.findall(
                                       r'pdb_[a-z0-9]{8}_xyz_v\d+-\d+\.cif\.gz', response.text))))
                    checks.append(listing)
                except (requests.RequestException, ValueError) as exc:
                    unresolved.append(dict(original_url=original, error=str(exc)))
                    continue
            available = []
            for filename in listing['listed_coordinate_files']:
                version = re.fullmatch(re.escape(extended) + r'_xyz_v(\d+)-(\d+)\.cif\.gz', filename)
                if version and int(version.group(1)) == major and int(version.group(2)) > minor:
                    available.append((int(version.group(2)), filename))
            if not available:
                unresolved.append(dict(original_url=original, reason='No explicitly listed newer minor in same major'))
                continue
            new_minor, filename = max(available)
            entry = extended.removeprefix('pdb_').lstrip('0')
            if len(entry) != 4:
                raise ValueError('This bounded pilot has only legacy four-character accessions')
            assets.append(dict(relative=f'structures/raw_mmcif/{entry}_v{major}-{new_minor}.cif.gz',
                               url='https://files-versioned.rcsb.org' + directory + filename,
                               entry=entry, declared_revision=[major, minor], validation_revision=[major, new_minor],
                               original_url=original, directory_evidence=listing['url']))
    report = dict(created_at=stamp(), purpose='Explicit new validation snapshot for the fixed pilot; not reproduction of unavailable published minor',
                  assets=assets, unresolved=unresolved, additional_directory_checks=checks,
                  original_probe=str(args.probe))
    publish_json(args.output, report)
    print(json.dumps(dict(assets=len(assets), unresolved=len(unresolved), output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
