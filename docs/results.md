# Results

All numbers are from our four DGX Sparks (GB10, 128 GB each), one 200 Gb/s ConnectX-7 link per Spark into a RoCE v2
switch with PFC, November 2026. Times are America/Chicago.

Unless stated otherwise: thinking off (zero reasoning budget, verified on every response), temperature 0, seed 0,
512 forced output tokens for generation, cold prompt cache (unique cache salt, zero cached tokens on every request),
model and kernels warm. Method details: [benchmark-method.md](benchmark-method.md).

## Winner, single user

Same prompts and harness on both profiles, five repeats each. Winner measured Nov 17, 2026, stock-tuned measured
Nov 13, 2026. Raw medians and samples: [results/stock-vs-winner-c1.json](../results/stock-vs-winner-c1.json).

| Workload | Stock-tuned (official image, no patches) | Winner median | Winner range | Change |
|---|---:|---:|---:|---:|
| Prose generation (83-token prompt) | 31.99 tok/s | **39.95 tok/s** | 36.87–41.19 | +24.9% |
| Code generation (77-token prompt) | 43.69 tok/s | **56.71 tok/s** | 54.38–58.07 | +29.8% |
| Cold prefill 4,097 tokens, server | 3,214 tok/s | **3,340 tok/s** | 3,331–3,349 | +3.9% |
| Cold prefill 32,768 tokens, server | 3,310 tok/s | **3,480 tok/s** | 3,294–3,536 | +5.1% |
| Cold prefill 131,072 tokens, server | 2,620 tok/s | **2,970 tok/s** | 2,938–3,005 | +13.4% |

Prefill as the client sees it (prompt tokens ÷ time to first token, median):

| Prompt | Time to first token | Client prefill rate |
|---|---:|---:|
| 4,097 tokens | 1.51 s | 2,713 tok/s |
| 32,768 tokens | 9.76 s | 3,358 tok/s |
| 131,072 tokens | 44.83 s | 2,924 tok/s |

Time to first token on the short generation prompts was 0.44 s (prose) and 0.42 s (code).

Code is faster than prose because the drafter guesses code tokens correctly more often: about 2 accepted tokens per
draft on code versus about 1.2 on prose in these runs.

## Winner, eight users

Latest homogeneous eight-user control (Nov 18, 2026). Eight distinct tasks per category, all eight decoding
at once, 512 forced tokens each.

| Metric | Prose | Code |
|---|---:|---:|
| Total generation, all eight active | **105.20 tok/s** | **150.00 tok/s** |
| Total generation, whole cohort including ramp-up and tail | 100.76 tok/s | 142.00 tok/s |
| Median per-user generation | 13.58 tok/s | 19.35 tok/s |
| Median per-user time between tokens | 73.65 ms | 51.71 ms |
| Median time to first visible token | 1.118 s | 1.053 s |

The server showed 8 running and 0 waiting throughout sustained decode. When we raised the limit from 2 to 8
sequences (Nov 16), C8 total went from 48.82 to 104.91 tok/s (prose) and 77.29 to 145.23 tok/s (code), and p95 time to
first visible token fell from 64.15 s to 1.16 s (prose) and 41.00 s to 1.01 s (code), because requests stopped queueing.
That change also re-ran FlashInfer autotuning, so the gain isn't purely from the admission limit.

Mixed-task sweep on the winner (Nov 18), total generation:

| Users | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Prose | 34.33 | 54.14 | 70.54 | 84.52 |
| Code | 53.54 | 75.88 | 101.23 | 135.46 |

Throughput was still rising from 4 to 8 users, and 8 was the configured limit, so we don't know where it tops out.

## Quality

Final accepted boot, Nov 18, 2026, all on the exact same unprofiled boot:

| Check | Result |
|---|---:|
| Official functional API tests ([beam-verifier](https://github.com/reflection-oss/beam-verifier) `9f5818a6`) | 131/131 |
| Our 11-item smoke test (the same three known misses as every earlier build) | 8/11 |
| Our canaries (reasoning, 32K and 128K retrieval) | 3/3 |
| AIME, 30 questions, one user | 29/30 |
| AIME, 30 questions, eight users | 29/30 |

AIME used maximum reasoning, temperature 0.7, top-p 0.99, seed 0, 32,768-token output cap. Both AIME runs matched
the reference on every question; the one miss (question 15) hit the output cap in both.

Separately, scoring 999 fixed tokens across two identical boots, 977–982 positions agreed on the top token.
Greedy decoding on this stack is close to, but not exactly, deterministic.

## How we got from 26.8 to 56.7

These were measured at different times and under slightly different conditions, so treat the steps as approximate.

| Date | Step | Prose | Code | Notes |
|---|---|---:|---:|---|
| Nov 12 | Official image, no drafter, defaults | 26.8 | 26.8 | Reasoning on (low effort) |
| Nov 12 | + DFlash2 depth 3, FlashInfer autotune | 37.8 | 38.1 | Reasoning on (low effort) |
| Nov 13 | Same profile, thinking off | 31.99 | 43.69 | All later rows are thinking off |
| Nov 13 | + Sparknet small collectives | 37.29 / 37.74 | 52.60 / 50.15 | Two independent boot pairs, +8.3% to +16.5% |
| Nov 15 | + Official FP8 attention projections | 39.47 / 40.85 | 57.87 / 55.50 | Two hybrid boots, 20 repeats, +7.2% to +11.8% vs a fresh parent |
| Nov 16 | + 8 sequences (retuned cache) | 39.92 | 57.33 | 20-repeat C1 check after the change |
| Nov 17 | Final matched comparison | **39.95** | **56.71** | Five repeats vs the Nov 13 profile |

Reasoning-on and thinking-off decode rates are not comparable: with reasoning on, the 512 tokens are mostly
reasoning, which the drafter predicts differently.

## Against published two-Spark results

[bertholomus/beam-1.0-2x-dgx-spark](https://github.com/bertholomus/beam-1.0-2x-dgx-spark) publishes Beam on two Sparks with
TensorFold and a 3-bit EXL3 pack. We replayed its workloads on our four Sparks (Nov 18–19). Different hardware count,
different weights, different engine: this shows where each setup is strong, not which is "better".

| Four concurrent streams, warm prefix, its low-effort request | Ours, 4× Spark | Published, 2× Spark |
|---|---:|---:|
| Code, ~2K prompt | 104.54 tok/s | 64.7 tok/s |
| Code, ~46K prompt | 80.63 tok/s | 63.9 tok/s |
| Prose, ~46K prompt | 76.15 tok/s | 60.7 tok/s |

| Latency test | Ours | Published |
|---|---:|---:|
| Short chat sent while a cold 46K-token document is being read: first token | 12.36 s | 2.17 s |

The second table is our main weakness. vLLM's scheduler keeps giving the long read full 8K-token batches, and the
short request only gets in near the end. Two scheduler patches (a 3,584-token cap and a one-chunk lookahead) did not
fix it without other costs. Details: [experiment-ledger.md](experiment-ledger.md).

## Stage 1 follow-up (Nov 28, 2026)

Three more ideas, each against the unchanged winner, three repeats, servers fully stopped between runs.

| Candidate | Decode prose / code | Prefill 4K client / server | 32K | 128K | Verdict |
|---|---:|---:|---:|---:|---|
| Winner (baseline) | 39.95 / 56.71 | 2,713 / 3,340 | 3,358 / 3,480 | 2,924 / 2,970 | kept |
| Overlap prefill communication with compute | 40.53 / 60.98 | 1,727 / 1,954 (−36%) | 2,584 / 2,657 (−23%, 1 run) | not run | rejected |
| FP8 all-gather in prefill | 40.76 / 55.81 | 2,708 / 3,339 | 3,368 / 3,490 | 3,034 / 3,081 (+3.8%) | not promoted |
| Expert parallel (EP4) | 31.37 / 47.75 (−21.5% / −15.8%) | 2,846 / 3,718 | 3,751 / 3,928 | 3,270 / 3,328 (+11.8%) | rejected |

Eight-user throughput and the full quality suite were not run for these candidates (an 11-item smoke test passed for
the FP8 all-gather). Summary: [results/stage1-2026-11-28.json](../results/stage1-2026-11-28.json).
