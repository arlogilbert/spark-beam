# Native-engine port: a projection, not a result

**Nothing on this page was built or measured.** It summarizes a read-only code audit from Nov 28, 2026.

## The idea

[bertholomus/TensorFold](https://github.com/bertholomus/TensorFold) has a Beam branch (`beam-1.0-tp2`, audited at
commit `d00201b4`) with its own CUDA implementation of Beam, a 4-bit DFlash2 drafter option, graph-captured
peer-to-peer collectives and a preemptive chunked-prefill scheduler. Its published recipe
([bertholomus/beam-1.0-2x-dgx-spark](https://github.com/bertholomus/beam-1.0-2x-dgx-spark)) runs on two Sparks with a
3-bit EXL3 pack.

The audit looked at porting it to this repo's setup: four Sparks, Reflection's official NVFP4 experts plus FP8 attention
(staying at 4-bit), TP4.

## What it would take

1. Swap the EXL3 weight path for TensorFold's existing SM121 NVFP4 kernels plus FP8 attention.
2. Generalize its reduce-scatter path from two ranks to four. Beam's dimensions divide cleanly by four.
3. Check API parity: reasoning and tool-call parsers, 8 slots.

Estimated 3–5 engineering days, then the full quality gate (131 API checks, 30-question AIME at one and eight users).

## Projected numbers

| Metric | This repo, measured | TensorFold 2× Spark 3-bit, published | Port, **projected** |
|---|---:|---:|---:|
| Single-user decode, prose | 39.95 tok/s | 30.6 tok/s | ~52–60 tok/s |
| Single-user decode, code | 56.71 tok/s | 45.5 tok/s | ~75–88 tok/s |
| Short chat behind a 46K cold read | 12.3 s | 2.17 s | ~2.0–2.5 s |
| Max context KV | 1M, BF16 | 868K, FP8, 2× Spark | 1M, FP8, with headroom |

The projection scales the published two-Spark numbers by the extra memory bandwidth of four Sparks, discounts for
4-bit experts being a third larger than 3-bit, and assumes some gain from removing Python and scheduler overhead.
It's arithmetic, not a test.

## Risks

- TensorFold's NVFP4 kernels were tuned on other models' shapes; Beam's may land on poor tile sizes.
- FP8 KV, a 4-bit drafter and new kernels all have to pass the quality gate together.
- It depends on an unmerged community branch.

We chose not to pursue it for now. If you do, we'd like to hear how it goes.
