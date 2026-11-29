#!/usr/bin/env python3
"""Check a downloaded Hugging Face snapshot against the hub's published SHA-256 hashes.

  python3 scripts/verify_checkpoint.py --hub ~/.cache/huggingface/hub \
    --repo reflection/Beam-1.0-501B-A23B-NVFP4 --revision c5621fc926758c3fb0a2944645760bcdc17cf084

Large (LFS) files are compared with their published SHA-256. Small files are only checked for presence
and size, because the hub publishes a git blob ID for them, not a SHA-256. Stdlib only. Written for this
repo; our own project verified checkpoints with a different internal script.
"""
import argparse, hashlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(16 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hub', type=Path, required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    url = f'https://huggingface.co/api/models/{a.repo}/revision/{a.revision}?blobs=true'
    with urllib.request.urlopen(url, timeout=60) as r:
        meta = json.load(r)
    if meta.get('sha') != a.revision:
        sys.exit(f"hub returned revision {meta.get('sha')}, expected {a.revision}")
    snap = a.hub / ('models--' + a.repo.replace('/', '--')) / 'snapshots' / a.revision
    files = meta['siblings']

    def check(f):
        path = snap / f['rfilename']
        if not path.exists():
            return f['rfilename'], 'MISSING'
        if f.get('size') is not None and path.stat().st_size != f['size']:
            return f['rfilename'], f"SIZE {path.stat().st_size} != {f['size']}"
        lfs = f.get('lfs') or {}
        if lfs.get('sha256'):
            return f['rfilename'], 'OK' if sha256(path) == lfs['sha256'] else 'SHA256 MISMATCH'
        return f['rfilename'], 'OK (size only)'

    bad = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for name, result in pool.map(check, files):
            print(f'{result:16s} {name}')
            bad += not result.startswith('OK')
    print(f'{len(files) - bad}/{len(files)} files OK in {snap}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
