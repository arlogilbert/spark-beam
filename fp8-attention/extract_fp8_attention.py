"""Extract only the pinned official FP8 attention tensors by validated HTTPS ranges.

  python3 fp8-attention/extract_fp8_attention.py --metadata fp8-attention/metadata --output <DIR>

Builds <DIR>/attention.safetensors (5,454,681,688 bytes, SHA-256 f99f05ef...ccec) from
the q/k/v/o/gate weights and scales of reflection/Beam-1.0-501B-A23B-FP8 at revision
acc3abd4. Only those byte ranges are downloaded (about 5.1 GiB from four shards). Resumable:
rerun after an interruption. Stdlib only, no token needed.

This is the script we used (Nov 15, 2026), unchanged apart from this docstring.
Local hashes verify resumability/integrity, not the un-downloaded original shard's SHA256.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import time
import urllib.request


def sha_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    assert 1 <= a.workers <= 8
    meta = a.metadata
    selected = json.loads((meta / 'attention-tensors.json').read_text())
    revision = json.loads((meta / 'repository.json').read_text())['sha']
    assert revision == 'acc3abd45767664dd1891b794eeec8c439367fb7'
    assert len(selected) == 520
    a.output.mkdir(parents=True, exist_ok=True)
    receipt = a.output / 'receipt.json'
    dest = a.output / 'attention.safetensors'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        assert old['revision'] == revision and sha_file(dest) == old['sha256']
        print('ALREADY_VERIFIED', old['sha256'], flush=True)
        return

    out_header = {'__metadata__': {'source': 'reflection/Beam-1.0-501B-A23B-FP8',
                                  'revision': revision, 'format': 'pt'}}
    offset = 0
    for key, v in sorted(selected.items()):
        n = v['data_offsets'][1] - v['data_offsets'][0]
        assert v['dtype'] in ('F8_E4M3', 'BF16') and n > 0
        expected = 1 if v['dtype'] == 'F8_E4M3' else 2
        for dim in v['shape']:
            expected *= dim
        assert expected == n
        out_header[key] = dict(dtype=v['dtype'], shape=v['shape'],
                               data_offsets=[offset, offset + n])
        offset += n
    hb = json.dumps(out_header, separators=(',', ':')).encode()
    hb += b' ' * (-len(hb) % 8)
    prefix = struct.pack('<Q', len(hb)) + hb
    part = a.output / 'attention.safetensors.part'
    done_dir = a.output / 'ranges'
    done_dir.mkdir(exist_ok=True)
    fd = os.open(part, os.O_CREAT | os.O_RDWR, 0o644)
    if os.fstat(fd).st_size:
        assert os.fstat(fd).st_size == len(prefix) + offset
        assert os.pread(fd, len(prefix), 0) == prefix
    else:
        os.posix_fallocate(fd, 0, len(prefix) + offset)
        os.pwrite(fd, prefix, 0)

    def get(url, start, end):
        request = urllib.request.Request(url, headers={
            'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
        with urllib.request.urlopen(request, timeout=90) as r:
            cr = r.headers.get('Content-Range', '')
            assert r.status == 206 and cr.startswith(f'bytes {start}-{end}/'), cr
            data = r.read(end - start + 2)
            assert len(data) == end - start + 1, 'truncated or oversized range'
            return data

    jobs = []
    for shard in sorted({v['shard'] for v in selected.values()}):
        url = f'https://huggingface.co/reflection/Beam-1.0-501B-A23B-FP8/resolve/{revision}/{shard}'
        base = 8 + struct.unpack('<Q', get(url, 0, 7))[0]
        original = json.loads((meta / (shard + '.header.json')).read_text())
        spans = []
        for key, v in selected.items():
            if v['shard'] != shard:
                continue
            assert {k: v[k] for k in ('dtype', 'shape', 'data_offsets')} == original[key]
            lo, hi = v['data_offsets']
            spans.append((base + lo, base + hi,
                          len(prefix) + out_header[key]['data_offsets'][0], key))
        spans.sort()
        groups = []
        for lo, hi, _, _ in spans:
            if groups and lo - groups[-1][1] <= 65536:
                groups[-1][1] = hi
            else:
                groups.append([lo, hi])
        for lo, hi in groups:
            for start in range(lo, hi, 16 * 1024 * 1024):
                end = min(hi, start + 16 * 1024 * 1024)
                pieces = [(max(start, s), min(end, e), dst + max(start, s) - s)
                          for s, e, dst, _ in spans if s < end and e > start]
                jobs.append((shard, url, start, end, pieces))
    plan = dict(revision=revision, output_bytes=offset + len(prefix),
                tensor_bytes=offset, network_bytes=sum(j[3] - j[2] for j in jobs),
                ranges=len(jobs), workers=a.workers,
                original_shard_sha256_verified=False)
    (a.output / 'plan.json').write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan), flush=True)
    lock = threading.Lock()
    finished = 0

    def work(job):
        nonlocal finished
        shard, url, start, end, pieces = job
        record = done_dir / f'{shard}.{start}-{end}.json'
        if record.exists():
            saved = json.loads(record.read_text())
            if all(hashlib.sha256(os.pread(fd, n, dst)).hexdigest() == digest
                   for dst, n, digest in saved['pieces']):
                with lock:
                    finished += 1
                return
        for attempt in range(5):
            try:
                data = get(url, start, end - 1)
                checks = []
                for lo, hi, dst in pieces:
                    chunk = data[lo - start:hi - start]
                    assert os.pwrite(fd, chunk, dst) == len(chunk)
                    checks.append([dst, len(chunk), hashlib.sha256(chunk).hexdigest()])
                temp = record.with_suffix('.tmp')
                temp.write_text(json.dumps(dict(source_range_sha256=hashlib.sha256(data).hexdigest(),
                                               pieces=checks)))
                os.replace(temp, record)
                with lock:
                    finished += 1
                    if finished % 16 == 0 or finished == len(jobs):
                        print('COMPLETED_RANGES', finished, '/', len(jobs), flush=True)
                return
            except Exception as exc:
                print('RETRY', shard, start, attempt + 1, type(exc).__name__, flush=True)
                if attempt == 4:
                    raise
                time.sleep(min(8, 2 ** attempt))

    try:
        with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(work, jobs))
        os.fsync(fd)
    finally:
        os.close(fd)
    hashes = {}
    with part.open('rb') as f:
        for key, v in out_header.items():
            if key == '__metadata__':
                continue
            lo, hi = v['data_offsets']
            f.seek(len(prefix) + lo)
            h = hashlib.sha256()
            remaining = hi - lo
            while remaining:
                chunk = f.read(min(remaining, 1024 * 1024))
                assert chunk
                h.update(chunk)
                remaining -= len(chunk)
            hashes[key] = h.hexdigest()
    digest = sha_file(part)
    os.replace(part, dest)
    receipt.write_text(json.dumps(dict(**plan, sha256=digest, tensors=hashes,
                                      provenance='Pinned official HTTPS byte ranges; per-range and local tensor hashes. Full source shard hashes not verified.'), indent=2))
    print('EXTRACTED_OFFICIAL_ATTENTION', digest, flush=True)


if __name__ == '__main__':
    main()
