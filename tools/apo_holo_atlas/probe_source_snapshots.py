"""Check exact missing pilot revisions on official mirrors, without substitution."""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import requests

from acquire_sources import publish_json, stamp


def probe(url, listing=False):
    result = dict(url=url, checked_at=stamp())
    try:
        with requests.Session() as session:
            session.headers['User-Agent'] = 'Experimental-ApoHolo-Atlas/exact-revision-probe'
            with session.get(url, stream=True, timeout=(10, 15)) if listing else session.head(url, allow_redirects=True, timeout=(10, 15)) as response:
                result.update(http_status=response.status_code, effective_url=response.url)
                if listing and response.ok:
                    data = bytearray()
                    for chunk in response.iter_content(65536):
                        data.extend(chunk)
                        if len(data) > 2 << 20:
                            raise ValueError('Directory listing exceeded 2 MiB')
                    result['listed_coordinate_files'] = sorted(set(re.findall(
                        r'pdb_[a-z0-9]{8}_xyz_v\d+-\d+\.cif\.gz', data.decode('utf-8'))))
    except (requests.RequestException, ValueError, UnicodeDecodeError) as exc:
        result['error'] = type(exc).__name__ + ':' + str(exc)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--accounting', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    errors = json.loads(args.accounting.read_text())['pending_errors']
    originals = sorted({error.split('SOURCE_SNAPSHOT_PENDING:', 1)[1] for error in errors
                        if 'SOURCE_SNAPSHOT_PENDING:https://' in error})
    roots = ['https://files-versioned.wwpdb.org', 'https://files-versioned.pdbj.org',
             'https://ftp.ebi.ac.uk/pub/databases']
    jobs = []
    for original in originals:
        path = urlsplit(original).path
        for root in roots:
            jobs.append((root + path, False))
        jobs.append((roots[0] + path.rsplit('/', 1)[0] + '/', True))
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda job: probe(*job), jobs))
    report = dict(completed_at=stamp(), requested_exact_revisions=originals,
                  policy='Read-only mirror availability and directory evidence; no content verification or revision substitution',
                  requests=responses)
    publish_json(args.output, report)
    print(json.dumps(dict(output=str(args.output), exact_revisions=len(originals),
                         requests=len(responses), available_head=sum(r.get('http_status') == 200 for r in responses if 'listed_coordinate_files' not in r),
                         errors=sum('error' in r for r in responses))), flush=True)


if __name__ == '__main__':
    main()
