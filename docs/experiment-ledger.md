# Experiment ledger

Everything we tried on Beam, kept or not, Nov 12–28, 2026. "C1" is one user, "C8" eight users at once. Unless noted,
decode numbers are thinking off with 512 forced tokens, and each comparison is against a fresh boot of the
then-current best config. Most entries are five-repeat medians on sequential boots, so changes under ~3% are inside
normal boot-to-boot variation.

## Kept (in the winner)

| Change | Evidence | Caveats |
|---|---|---|
| **DFlash2 drafter, depth 3** | Nov 12 sweep, reasoning on: 26.8 → 35.2 prose, 26.8 → 35.9 code tok/s. Depth 7 was lower (31.9 / 30.4). | Measured with reasoning on, before the thinking-off protocol. |
| **FlashInfer autotune** | Nov 12: 35.5 → 37.8 prose, 37.5 → 38.1 code; prefill up 2–5%. | Small, single comparison. |
| **Sparknet one-shot RoCE collectives** for small TP4 all-reduce/all-gather | Two independent boot pairs: prose +14.2% and +16.5%, code +15.6% and +8.3%. FlashInfer tactic caches were byte-identical before and after, so this isn't a hidden retune. | Large transfers stay on NCCL. Code gain varies by run. |
| **Official FP8 attention projections** over NVFP4 experts | 20-repeat runs vs a fresh parent: prose +7.47% / +11.22%, code +11.82% / +7.24% on two hybrid boots. AIME: hybrid 29/30 vs parent 27/30 in the fresh rerun. | The first AIME pair went the other way (parent 29, hybrid 28). It's a lossy change (W8A8), not bit-exact. |
| **8 sequences** (up from 2) with a retuned kernel cache | C8 total 48.82 → 104.91 prose, 77.29 → 145.23 code. p95 time to first visible token 64.15 s → 1.16 s (prose). C1 and C8 AIME both 29/30. | Each user decodes slower under 8-way sharing; the latency gain is queue removal. Admission and retuning changed together. |

## Rejected or not promoted

### Launch settings (Nov 12, reasoning on, low effort)

| Idea | Result |
|---|---|
| 16K prefill chunks instead of 8K | 128K prefill fell (2,610 → 2,500 tok/s), decode flat. Kept 8K. |
| One Torch CPU thread instead of 8 | Decode identical, 128K prefill a little higher (2,728 → 2,812). Not adopted; within noise of later runs. |
| B12X kernels | 24.4 / 24.0 tok/s vs 37.8 / 38.1. Much slower on this setup. |
| FlashInfer attention backend | Same decode as FlashAttention within noise. Kept FlashAttention. |
| FP8 KV cache at first bring-up | Logged uncalibrated q/k/v scale warnings. Replaced with BF16 KV before any measurement. |

### Engine and kernel work (Nov 13–18)

| Idea | Result |
|---|---|
| Sparknet for large prefill transfers too | Beat NCCL at 10 and 20 MiB, lost at 40 and 80 MiB. A normal 8,192-token prefill transfer is in the losing range. |
| Sharding the drafter's feature projection | Passed quality checks; the endpoint comparison didn't support it. |
| Lossless packed BF16 attention projection (ZipServ-based) | Won its BF16 comparison at the time. Made irrelevant by the FP8 attention path, which bypasses it. |
| Custom small-batch MoE kernel | Took 2.00–2.15× the stock kernel's time on real shapes. |
| TMA cache hints for MoE | A good first result didn't reproduce across four boots. |
| Fusing the attention gate with FP8 quantization | Worked correctly; 5-repeat and 20-repeat results disagreed in direction, intervals spanned zero. |
| BF16 output-head and feature packing | The early gain came from a control boot that had been slowed by file copies. A clean rerun didn't support it. |
| Native FP32 MoE router | Failed the four-rank expert-selection check on real inputs. Stopped before any speed test. |
| Drafter depth 5 | −9.6% prose, +4.5% code at C1. |
| Drafter depth 7 (native) | Prose regressed at C1 and C8; some code metrics improved. |
| Adaptive drafter depth (three prototypes) | Each dropped AIME from 29/30 to 28/30, on different questions. |
| High-occupancy depth 2 | AIME dropped to 27/30. |
| Packed top-K gather for the drafter | Verified correct; C1 inconclusive, C8 sensitive to completion tails. |
| Grammar-aware padded drafting, physical 24-row draft buckets | Two boot orders gave +2.7% and −3.9% steady C8 prose; per-user throughput fell in both. |
| Shorter physical draft graph | Steady C8 prose change reversed between boot orders; per-user prose and code fell in both. |
| FlashInfer XQA attention with FP8 KV | Doubled the KV pool to 3.10M tokens; C8 code −5.13%, 128K prefill −2.61%. Retrieval passed. |
| Four API frontends on one engine | C8 time to first token up about 0.17 s; server prefill slower in all six cohorts. |
| Staggered prefill every 9 steps | C8 time to first token up about 26%, and the first mixed cohort broke its zero-reasoning guard. |
| 3,584-token prefill cap under mixed load | Short streams got 28–29% more output during a 32K read and their worst gaps shrank 39–54%; the long request's first token came 1.0–1.4 s later. Still missed the short-chat latency target (6.41 s vs 2.17 s published). Kept as an alternative, not the default. |
| One-chunk scheduler lookahead | First mixed output 13.31 s vs 12.30 s for its control. Missed the target. |

### Stage 1 (Nov 28)

| Idea | Result |
|---|---|
| Overlap prefill collectives with compute (two streams, MoE split in 4) | Decode up slightly (40.53 / 60.98), prefill −36% at 4K and −23% at 32K. Splitting the MoE made each layer reread its expert weights from memory several times. |
| FP8 all-gather in prefill (BF16 reduce-scatter + E4M3 all-gather) | +3.8% at 128K, flat at 4K/32K, decode within noise. The quantize/dequantize ran as six unfused PyTorch ops, which ate most of the gain. Would need a fused kernel. |
| Expert parallel (`--enable-expert-parallel`, EP4) | Prefill +11.8% to +12.9%, decode −21.5% prose and −15.8% code. With one user, expert load is uneven across ranks, and one path fell back to PyNCCL. |

## Things we learned about the platform

- **Page cache vs GPU memory.** GB10 shares RAM between CPU and GPU. After large copies, the Linux page cache can make
  vLLM's startup memory check fail. We dropped caches before every start.
- **Slow mode after disk I/O.** A running deployment that had large files copied onto its host sometimes stayed slow
  (we saw it persist for 191 consecutive decode gaps) until restarted. We never found the internal cause, so we
  restart after any staging and never copy during tests.
- **Fabric.** Each Spark had one physical 200 Gb/s link. The two logical ConnectX ports don't add up to 400 Gb/s.
  Generic custom all-reduce paths in vLLM turn themselves off on this four-host layout, so NCCL is the default
  transport unless something like Sparknet replaces it.
- **Where decode time goes** (winner, prose, per decode round of about 53.5 ms): target model 41.2 ms, drafter 6.3 ms,
  collectives 2.7 ms. The biggest GPU buckets are NVFP4 MoE gate/up (18.7 ms), dense GEMMs (17.5 ms) and NVFP4 MoE
  down (9.2 ms). That's memory bandwidth, which is why reading fewer bytes was the lever that worked.
- **Where prefill time goes** (two 8K chunks of a 32K prompt): 3,424 ms compute and 1,212 ms collectives, with no
  overlap between them. Stage 1 tried to overlap them and lost more than it saved.
- **Thinking off is a request setting.** `reasoning_effort: "none"` is rejected by the template. What worked:
  `reasoning_effort: "minimal"`, `chat_template_kwargs: {"enable_thinking": false}`, `thinking_token_budget: 0`. We
  checked every benchmark response for zero reasoning tokens.
- **Forced length skews code numbers.** With thinking off, forcing 400+ tokens past the natural end of a long code
  answer dropped the rate (37.79 → 22.40 tok/s in one diagnostic) because the grammar's end state stops the drafter
  from proposing. Natural-stop runs on short tasks stayed within 2% of the forced runs.
