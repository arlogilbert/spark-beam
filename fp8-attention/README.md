# FP8 attention overlay

`extract_fp8_attention.py` downloads the 520 attention tensors (260 FP8 E4M3 weights, 260 BF16 scales) from
Reflection's FP8 checkpoint and writes them to one `attention.safetensors`. The serving image loads them in place of
the BF16 attention projections in the NVFP4 checkpoint.

| File | Purpose |
|---|---|
| `extract_fp8_attention.py` | The extractor (HTTP range requests, per-range hashes, resumable) |
| `metadata/attention-tensors.json` | Which tensors to fetch: shard, dtype, shape, byte offsets |
| `metadata/*.header.json` | Safetensors headers of the four source shards, used to cross-check offsets |
| `metadata/repository.json` | The pinned revision |
| `expected-receipt.json` | Our run's output: file SHA-256 and a SHA-256 for every tensor, so you can compare yours |

Expected result: `attention.safetensors`, 5,454,681,688 bytes, SHA-256
`f99f05ef418c77e8ef54e871fc9b287670ec275fd830abab3a0873d1e8c6ccec`. The extractor writes `receipt.json` next to it in
the same format as `expected-receipt.json`.
