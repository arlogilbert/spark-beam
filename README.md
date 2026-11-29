<p align="center">
  <img src="docs/images/beam-results.png" alt="Bar charts: Beam 1.0 on four DGX Sparks, stock vs tuned. One user: 39.95 tok/s prose, 56.71 tok/s code. Eight users: 105.2 prose, 150.0 code. Cold prefill: 3,340 / 3,480 / 2,970 tok/s at 4K / 32K / 128K." width="100%">
</p>

<h1 align="center">spark-beam</h1>

<p align="center"><b>Reflection AI's Beam 1.0 (501B) on four NVIDIA DGX Sparks: 57 tok/s for code, 150 tok/s across eight users, 1M-token context.</b></p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Hardware: 4x DGX Spark (GB10)" src="https://img.shields.io/badge/hardware-4x%20DGX%20Spark%20(GB10)-76b900">
  <a href="https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4"><img alt="Model: Beam 1.0 501B NVFP4" src="https://img.shields.io/badge/model-Beam%201.0%20501B%20NVFP4-6e40c9"></a>
  <img alt="Engine: vLLM, TP4" src="https://img.shields.io/badge/engine-vLLM%20TP4-30a2ff">
  <img alt="Measured: November 2026" src="https://img.shields.io/badge/measured-Nov%202026-555">
</p>

**About the chart.** The grey bars are Beam exactly as it ships (official image, no drafter, reasoning on at low
effort, two sequences at a time), so the single-user gains of +49% and +111% include the effect of turning reasoning
off; measured like-for-like against the stock image with Reflection's drafter and launch-flag tuning, thinking off on
both sides, the winner is +25% for prose and +30% for code (32.0 to 40.0 and 43.7 to 56.7 tok/s), and +4% / +5% / +13%
for prefill. The grey eight-user bars are the same tuned engine held to the stock two-sequence limit. The dashed
orange lines are a different model, DeepSeek V4.1 Flash, on the same four Sparks, shown for scale.

---

**Start here** (about five minutes): [What this is](#what-this-is) · [Results](#results) · [What you need](#what-you-need) · [Set it up with your agent](#set-it-up-with-your-agent) · [Using it](#using-it)

**Going deeper** (optional): [How it works](#how-it-works) · [What we changed](#what-we-changed) · [What didn't work](#what-didnt-work) · [Honest limitations](#honest-limitations) · [Reproducing our benchmarks](#reproducing-our-benchmarks) · [What might come next](#what-might-come-next) · [Repo map](#repo-map) · [Credits](#credits)

---

# Start here

## What this is

The recipe and the evidence from tuning [Beam 1.0](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4) on a
four-Spark cluster in November 2026: the settings, two small changes to vLLM (five patch files), the scripts that measured everything,
and an honest list of the 25+ ideas that did not survive testing. It's written so you can hand it to a coding agent
(Codex, Claude Code, or similar) and let it do the setup.

No weights, images or binaries are included. Everything is downloaded from the original publishers.

## Results

Measured on our four Sparks, Nov 16–19, 2026. Medians of five runs, one user unless stated, thinking off,
temperature 0, prompt cache cold.

| What we measured | Result | What it means in practice |
|---|---:|---|
| Writing code, one user | **56.7 tok/s** | A 500-token function arrives in about 9 seconds. Faster than you can read it. |
| Writing prose, one user | **40.0 tok/s** | A 500-token answer in about 13 seconds. |
| Eight users at once, total | **150 tok/s** code, **105 tok/s** prose | Each person still gets 14–19 tok/s, and the first word shows up in about 1.1 s. |
| Reading a 4K-token prompt | **1.5 s** (2,713 tok/s) | A long email or a couple of source files: near-instant. |
| Reading a 32K-token prompt | **9.8 s** (3,358 tok/s) | A mid-size module or a long document. |
| Reading a 128K-token prompt | **44.8 s** (2,924 tok/s) | A large slice of a repo. Pour a coffee. |
| Context window | **1,048,576 tokens** configured | The KV pool holds about 1.55M tokens shared across active users. The longest prompt we actually tested was 128K. |
| Quality | **131/131** official API checks, **29/30** AIME | Same AIME score at one user and at eight users, matching our reference run. |

> [!NOTE]
> **Read these numbers fairly.** "Thinking off" means Beam's reasoning budget was forced to zero so every test
> generates the same kind of tokens. With reasoning on, you get better answers on hard problems and wait longer for the
> first visible word. Decode counts every generated token. The prompt-reading times above are measured at the client,
> including network and first-token overhead; the server-side rates in the chart are a little higher (3,340 / 3,480 /
> 2,970 tok/s). Full tables, ranges and dates: [docs/results.md](docs/results.md).

## What you need

- **Four DGX Sparks** (GB10, 128 GB each), on DGX OS. Ours ran NVIDIA driver 580.178.04 with CUDA 13.0.
- **A RoCE network between them.** We cabled each Spark's ConnectX-7 at 200 Gb/s to one switch with RoCE v2 and
  priority flow control (PFC) set up, jumbo frames (MTU 9000). NCCL must already work across all four.
- **About 400 GB free disk on every Spark.** The 273.5 GiB model, 3.6 GiB drafter, 5.1 GiB attention overlay and the
  image come to roughly 320 GiB. Keep at least 60 GB free on top of that.
- **Docker with GPU support, and key-based SSH** from one control machine to all four Sparks.
- No Hugging Face token is required. All three Beam repos are public, Apache-2.0.

## Set it up with your agent

Clone the repo, open your coding agent in it, and paste this:

```text
Read AGENTS.md and README.md in this repo, then set up Reflection Beam 1.0 on my four DGX Sparks
using the "winner" profile.

My Sparks (SSH aliases, in order; the first one serves the API): spark1 spark2 spark3 spark4

Work in this order and stop to ask me before anything that downloads more than 10 GB, builds an
image, stops a running model, or needs sudo:
1. Preflight: check SSH, GPUs, disk, Docker, the RoCE fabric and anything already serving.
   Show me what you found and fill in configs/cluster.env.
2. Download the pinned model, drafter and FP8 attention overlay once, then copy them to the
   other Sparks over the fabric. Verify every checksum.
3. Build the image on one Spark, copy it to the others, and check the image ID matches.
4. Start Beam with scripts/spark_beam.py and confirm /health, /v1/models and the FP8 replay
   marker on all four ranks.
5. Run the single-user benchmark and compare against the numbers in docs/results.md.

Follow every hard rule in AGENTS.md. Tell me plainly if something doesn't match what this repo
says, and don't guess.
```

That's the whole setup from your side. [AGENTS.md](AGENTS.md) holds the steps, checks and hard rules your agent will
follow.

> [!TIP]
> **Why an agent?**  A four-node cluster has a lot of state: which model owns the GPUs, whether a copy is still running, how full each disk is, which container is the known-good one. We ran this whole project through a coding agent with written rules, and the rules mattered more than any single optimization. Ours caught half-finished copies, stale containers and slow boots before they turned into bad measurements. AGENTS.md is those rules, cleaned up.

**Doing it by hand** is the same five steps: fill in `configs/cluster.env`, download the pinned model and drafter on
one Spark and copy them to the others, extract the FP8 attention overlay, build the image with `docker/Dockerfile`,
then start with `scripts/spark_beam.py`. Commands are in [docs/manual-setup.md](docs/manual-setup.md). If you can't
build the networking layer (Sparknet), the stock profile runs on the official image unchanged.

## Using it

Once it's up, Beam is an OpenAI-compatible endpoint on the first Spark:

```bash
curl http://<SPARK1_LAN_IP>:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "beam-nvfp4",
  "messages": [{"role": "user", "content": "Write a Python function that merges overlapping intervals."}],
  "reasoning_effort": "low"
}'
```

Point any OpenAI-compatible tool at `http://<SPARK1_LAN_IP>:8000/v1` with model `beam-nvfp4`. Tool calling and the
reasoning parser are on. To turn reasoning off for a request, add
`"reasoning_effort": "minimal", "chat_template_kwargs": {"enable_thinking": false}, "thinking_token_budget": 0`.

---

# Going deeper

Everything below is optional. It explains how the numbers above came about and what we learned along the way.

## How it works

Beam 1.0 is a 501B-parameter mixture-of-experts model. Each token only uses about 23B parameters: 8 of 256 experts
per layer. Reflection publishes it in NVFP4 (4-bit experts), which is what makes it fit on four 128 GB Sparks.

We split the model across all four Sparks (tensor parallel 4), so every token needs all four machines to talk to
each other more than a hundred times. Most of the speed on this hardware comes from three things:

1. **Reading fewer bytes.** Decode on a Spark is mostly limited by memory bandwidth. Reflection's official FP8
   attention weights are half the size of the BF16 ones in the NVFP4 checkpoint, so we load those for the
   attention projections and keep the official NVFP4 experts. (+7–12% decode.)
2. **Talking faster.** Each decode step sends 119 small messages between the four Sparks. We route those through
   Sparknet's one-shot RoCE collectives instead of NCCL; big prefill transfers stay on NCCL. (+8–16% decode.)
3. **Guessing ahead.** Reflection's DFlash2 drafter proposes three tokens at a time and Beam checks them in one
   pass. Depth 3 was the best of the depths we tried (2, 3, 5, 7 and adaptive).

Then we let eight requests run at once instead of two, which roughly doubled total throughput with no measurable
single-user slowdown. Details, file by file: [docs/how-it-works.md](docs/how-it-works.md).

## What we changed

| Change | Where | Measured effect |
|---|---|---|
| Official FP8 (E4M3 W8A8) attention projections over the NVFP4 experts | [patches/04](patches/04-fp8-attention-projections.patch), [05](patches/05-fp8-attention-overlay-loader.patch), [overlay/](overlay/) | +7.5–11.2% prose, +7.2–11.8% code. AIME 29/30 vs the parent's 27/30 in the fresh rerun (the first run had 28/30 vs 29/30) |
| Sparknet one-shot RoCE collectives for small TP4 transfers | [patches/01](patches/01-sparknet-cuda_communicator.patch), [02](patches/02-sparknet-parallel_state.patch), [03](patches/03-gpu_worker-sparknet-freeze-and-fp8-verify.patch) | +14.2–16.5% prose, +8.3–15.6% code across two independent boot pairs |
| DFlash2 drafter at depth 3, FlashInfer autotune | [configs/beam-tp4-winner.json](configs/beam-tp4-winner.json) | 26.8 → 35–38 tok/s over the untuned launch (reasoning on, low effort) |
| 8 active sequences instead of 2 | same | C8 total 48.8 → 104.9 tok/s prose, 77.3 → 145.2 tok/s code |

Model weights are never modified or re-quantized. The FP8 attention tensors are byte-for-byte Reflection's.

## What didn't work

We tested more ideas than we kept. The short version, with the full ledger in
[docs/experiment-ledger.md](docs/experiment-ledger.md):

| Idea | What happened |
|---|---|
| Expert parallelism (EP4) | Prefill +12%, but single-user decode −16% to −22%. Rejected. |
| Overlapping prefill communication with compute | Prefill −23% to −36%: splitting the work made each Spark reread its expert weights several times. |
| FP8 all-gather during prefill | +3.8% at 128K, flat elsewhere. Not worth the extra code. |
| FP8 KV cache (FlashInfer) | Doubled cache capacity to 3.1M tokens, but cost 5% on eight-user code and 2.6% on 128K prefill. |
| Drafter depth 5 or 7, adaptive depth | Faster on some code, slower on prose; adaptive versions lost an AIME question. |
| Custom MoE kernel, FP32 router, TMA hints, kernel fusion | Slower, failed correctness checks, or didn't reproduce across boots. |
| Four API frontends | Added ~0.17 s to first-token time at eight users. |
| B12X kernels | 24 tok/s, slower than stock. |

## Honest limitations

- **Short questions wait behind long reads.** If someone sends a 46K-token document, a short chat sent right after
  waited 12.4 s for its first token in our test. A published two-Spark TensorFold setup does this in 2.2 s. vLLM's
  scheduler gives the long read the full batch until it's nearly done.
- **1M context is configured, not proven.** We tested prompts up to 128K. Quality at the full 1M is unverified.
- **Four Sparks and a switch.** We never ran this on two Sparks, a switchless ring, or a different switch.
- **Restart after big copies.** Copying images or weights to a running deployment sometimes left it in a slow mode
  until restart. We never found the root cause. AGENTS.md makes "restart after staging" a rule.
- **Short-run measurements.** Most comparisons are five-repeat medians on sequential boots. Small differences
  (under ~3%) are within boot-to-boot noise.
- **Not a ranking.** Other published Spark results use different node counts, weights or test methods. We can't say
  this is the fastest Beam setup anywhere, only the best one we found.

## Reproducing our benchmarks

```bash
python3 scripts/benchmark_beam.py --url http://<SPARK1_LAN_IP>:8000 --corpus federalist.txt \
  --output runs/first --reasoning-effort minimal --request-options configs/thinking-off-request.json \
  --require-zero-reasoning --ignore-eos --repeats 5
```

The corpus is the plain text of *The Federalist Papers* (public domain, Project Gutenberg eBook #1404; our copy's
SHA-256 is listed in the method doc). Method, metric
definitions and the eight-user test are in [docs/benchmark-method.md](docs/benchmark-method.md).

## What might come next

A read-only audit (Nov 28) of [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold)'s Beam branch suggests a native engine
port could reach 52–60 prose and 75–88 code tok/s on four Sparks at 4-bit. **That is a projection. Nobody has built
or measured it.** See [docs/native-engine-projection.md](docs/native-engine-projection.md).

## Repo map

| Path | What's in it |
|---|---|
| [AGENTS.md](AGENTS.md) | Instructions for your coding agent: steps, checks, hard rules |
| [configs/](configs/) | Winner and stock launch profiles, cluster template, thinking-off request |
| [docker/Dockerfile](docker/Dockerfile) | Builds the winner image on top of the official vLLM image, with hash checks |
| [patches/](patches/) | The five vLLM source patches, as unified diffs |
| [overlay/](overlay/) | FP8 attention loader, its quantization config, and the startup self-check |
| [fp8-attention/](fp8-attention/) | Extracts the 5.1 GiB of official FP8 attention tensors by HTTP range request |
| [scripts/](scripts/) | Cluster start/stop/status and the benchmark harness |
| [docs/](docs/) | Results, how it works, experiment ledger, manual setup, method, projection |
| [results/](results/) | Machine-readable summaries of the measured runs |

## Credits

- [Reflection AI](https://huggingface.co/reflection) for Beam 1.0, its NVFP4 and FP8 checkpoints and the DFlash2
  drafter, all Apache-2.0. Technical report: [arXiv:2611.26358](https://arxiv.org/abs/2611.26358).
- The [vLLM project](https://github.com/vllm-project/vllm) and its official Beam build
  ([recipe](https://recipes.vllm.ai/reflection/Beam-1.0-501B-A23B)); our patches apply to that image's source
  (vLLM commit `8e0922e88`).
- [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) (Sparknet) for
  the one-shot RoCE collectives, which we took from a
  [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f) image.
- [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold) and
  [bertholomus/beam-1.0-2x-dgx-spark](https://github.com/bertholomus/beam-1.0-2x-dgx-spark) for the published
  two-Spark Beam results we compared against.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [NCCL](https://github.com/NVIDIA/nccl) and
  [NVIDIA's DGX Spark playbooks](https://github.com/NVIDIA/dgx-spark-playbooks).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The patches modify Apache-2.0 vLLM source files.
