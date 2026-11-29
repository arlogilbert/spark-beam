# How it works

## The model

[Beam 1.0](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4) (Reflection AI, Oct 16, 2026, Apache-2.0) is a
501B-parameter mixture-of-experts model with about 23B parameters active per token: 52 layers, 256 routed experts
per layer with 8 chosen per token, no shared expert. Attention is grouped-query (48 query heads, 8 KV heads). 43 layers
use a 512-token sliding window and 9 use full attention, which keeps the KV cache small enough for a 1M-token
context. It reasons natively and supports tool calls. Technical report: [arXiv:2611.26358](https://arxiv.org/abs/2611.26358).

Reflection publishes the NVFP4 checkpoint we use. Its routed experts are 4-bit NVFP4; attention, the first dense
layers, embeddings and the output head stay in higher precision (BF16). 273.5 GiB in total.

## The layout

One vLLM engine spans all four Sparks with tensor parallelism 4: every layer is split four ways, so each Spark holds a
quarter of every expert and every attention head group (12 query heads and 2 KV heads per Spark). Rank 0 runs the
API; ranks 1–3 run headless. Every token needs the four Sparks to exchange partial results many times: 119 small
collective operations per decode round, plus large ones during prefill.

On a Spark, decode speed is mostly set by how many bytes of weights each token has to read from memory. The winner
spends about 41 ms of each ~54 ms decode round in the target model, mostly in MoE and dense matrix multiplies, 6 ms in
the drafter and under 3 ms in collectives.

## The four changes, file by file

### 1. FP8 attention projections (patches 04, 05 and `overlay/`)

The NVFP4 checkpoint keeps attention q/k/v/o/gate projections in BF16. Reflection also publishes an FP8 checkpoint whose
attention projections are E4M3 with per-channel scales, meant for dynamic per-token FP8 activations (W8A8). Those
weights are half the bytes.

- `fp8-attention/extract_fp8_attention.py` downloads only those 260 weights and 260 scales (5.1 GiB) from four shards
  of the FP8 repo by HTTP range request, into one `attention.safetensors`. No full FP8 checkpoint download.
- `overlay/beam_fp8_attention.py` wraps the model's weight iterator: when it sees a BF16 attention projection from the
  NVFP4 checkpoint, it substitutes Reflection's FP8 tensor and injects its scale. Everything else (experts, router,
  norms, dense MLPs, embeddings, output head, the BF16 drafter) loads unchanged. It refuses to run unless the file's
  SHA-256, the tensor set, shapes, dtypes and the TP4 layout all match. After loading, it checks every rank's
  FP8 weights byte-for-byte against the official shard and runs 312 numerical checks per rank.
- Patch 04 hands the attention layers a compressed-tensors FP8 config (`overlay/quantization.json`) instead of the
  NVFP4 one. Patch 05 hooks the overlay and the post-load audit into `load_weights`.
- `overlay/beam_fp8_capture_verify.py` (hooked by patch 03) watches CUDA graph capture and the first single-user decode
  replay, and logs `BEAM_FP8_ATTENTION_REAL_CAPTURE` and `BEAM_FP8_ATTENTION_REPLAY_VERIFIED` once it has seen all 104
  FP8 projections per rank inside the captured graph. It then removes its own hooks. Metadata only; it doesn't change
  outputs.

Core attention and the KV cache stay BF16.

### 2. Sparknet collectives (patches 01, 02, 03)

[Sparknet](https://github.com/christopherowen/dgx-spark-networking) implements one-shot all-reduce and all-gather over
RoCE for DGX Spark clusters. With `BEAM_SPARKNET_ONESHOT=1`:

- Patch 01 creates a Sparknet communicator for the tensor-parallel group (it insists on TP4) and sends all-reduce and
  all-gather calls to it when Sparknet says the tensor is small enough (`should_custom_ar`, `should_all_gather`).
  Anything larger falls through to NCCL. We set the thresholds at 2 MiB (all-reduce) and 4 MiB (all-gather).
- Patch 02 enters Sparknet's capture context during CUDA graph capture, so the collectives are recorded into the
  decode graphs.
- Patch 03 freezes Sparknet's kernel selection once warm-up is done.

Without `BEAM_SPARKNET_ONESHOT=1` these patches do nothing and NCCL handles everything.

### 3. Speculative decoding

Reflection's DFlash2 drafter (3.6 GiB, BF16) proposes three tokens per step; Beam verifies them in one pass. It runs at
TP4 alongside the target. On code it averages about 2.1 accepted tokens per draft, on prose about 1.2, which is most of
why code is faster.

### 4. Serving limits

8 active sequences, 8,192-token prefill chunks, 16 GiB BF16 KV cache per rank (about 1.55M cached tokens in total,
shared by active requests), 1,048,576-token maximum context, prefix caching on.

## What's not in this repo

Our image also contained a lossless packed-BF16 attention projection based on
[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26). It only engages for unquantized BF16 attention projections,
which never happens once the FP8 overlay is loaded, so it did nothing in the winner. We removed its hook from patch 04
rather than ship a compiled kernel that never runs. Every other patched file is byte-identical to what ran in our
winner image; the Dockerfile checks this.
