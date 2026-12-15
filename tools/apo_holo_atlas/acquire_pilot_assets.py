"""Acquire the explicit missing pilot assets locally and pack only verified files."""
import argparse
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from acquire_sources import download, publish_json, stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--package', type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    if args.package.exists():
        raise FileExistsError(args.package)
    assets = json.loads(args.plan.read_text())['assets']

    def acquire(item):
        path = (root / item['relative']).resolve()
        if root not in path.parents:
            raise ValueError('Asset path outside Atlas root')
        with requests.Session() as session:
            session.headers['User-Agent'] = 'Experimental-ApoHolo-Atlas/pilot-source-relay'
            try:
                record = download(item['url'], path, session)
                return dict(relative=item['relative'], status='ACQUIRED', receipt=record)
            except (OSError, RuntimeError, requests.RequestException) as exc:
                return dict(relative=item['relative'], status='TECHNICAL_FAILED', error=str(exc))

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(acquire, assets):
            results.append(result)
            if len(results) % 25 == 0:
                print('[ASSETS] processed=' + str(len(results)), flush=True)
    report = dict(completed_at=stamp(), requested=len(assets),
                  acquired=sum(r['status'] == 'ACQUIRED' for r in results), records=results)
    publish_json(args.package.with_suffix('.inventory.json'), report)
    partial = args.package.with_name(args.package.name + '.partial')
    with tarfile.open(partial, 'w:gz') as archive:
        for row in results:
            if row['status'] == 'ACQUIRED':
                path = root / row['relative']
                archive.add(path, arcname=row['relative'], recursive=False)
                archive.add(path.with_name(path.name + '.source.json'),
                            arcname=row['relative'] + '.source.json', recursive=False)
    partial.replace(args.package)
    print('[PACKAGE_READY] ' + str(args.package) + ' acquired=' + str(report['acquired']), flush=True)


if __name__ == '__main__':
    main()
