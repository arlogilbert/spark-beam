# AGENTS.md: running Beam 1.0 on four DGX Sparks

You are helping someone run Reflection AI's Beam 1.0 (501B MoE, NVFP4) across four DGX Sparks with tensor
parallelism 4, using the settings in this repo. Read README.md for context. This file is your operating manual.

Work step by step, verify each step before the next, and report what you actually observed. If something
doesn't match this file, stop and tell the user. Do not guess, and do not paper over a failed check.

## Hard rules

1. **One model owns the GPUs.** Before starting Beam, check all four Sparks for running containers or GPU
   processes (`docker ps`, `nvidia-smi`). If anything is running, show the user what it is and ask before stopping it.
   Never run two deployments at once.
2. **No copies during tests.** Never download, copy, `docker save/load`, or move model files or images while a
   benchmark or quality test is running on any Spark. Finish all transfers first.
3. **Restart after staging.** After any large copy (weights, images) to a Spark, restart Beam before measuring
   anything. We saw a running deployment stay slow after heavy disk I/O until it was restarted.
4. **Fully stop between benchmark configs.** Stop all four containers and confirm the GPUs are idle before starting
   a different config. Never compare two configs from the same boot.
5. **Watch the disk.** Before any download, copy or build, check `df -h` on all four. Tell the user if any Spark is at
   90% used or more, or has under 60 GB free, and don't start the transfer.
6. **Download once, copy over the fabric.** Fetch each file from Hugging Face on one Spark only, then copy it to the
   other three over the RoCE network. Verify checksums on every Spark.
7. **Don't change the platform.** No driver, firmware, kernel, network, switch, or QoS changes. If NCCL across the four
   Sparks doesn't work, say so and point the user to NVIDIA's guide; don't improvise fabric settings.
8. **Don't change the weights.** No re-quantization, merging, or editing. This recipe is measured at 4-bit NVFP4
   experts with official FP8 attention; lower-bit packs (for example 3-bit EXL3) are a different recipe.
9. **Keep the known-good.** Don't delete a working image, container, or cache until the replacement has passed the
   checks in step 5. Stop and keep it instead.
10. **Ask first** before anything that downloads more than 10 GB, builds an image, stops a running service, or needs
    `sudo`.
11. **Secrets stay private.** Never print, log, or commit tokens, passwords, SSH keys, or the filled-in
    `configs/cluster.env`. No Hugging Face token is needed for Beam.

## Pinned versions

| Item | Pin |
|---|---|
| Target model | `reflection/Beam-1.0-501B-A23B-NVFP4` @ `c5621fc926758c3fb0a2944645760bcdc17cf084` (273.5 GiB) |
| Drafter | `reflection/Beam-1.0-501B-A23B-DFlash2` @ `163b276be744c8ce2b8385ea85de54edb3088211` (3.6 GiB) |
| FP8 attention source | `reflection/Beam-1.0-501B-A23B-FP8` @ `acc3abd45767664dd1891b794eeec8c439367fb7` (only 520 tensors, 5.1 GiB) |
| FP8 overlay file SHA-256 | `f99f05ef418c77e8ef54e871fc9b287670ec275fd830abab3a0873d1e8c6ccec` |
| Base image | `vllm/vllm-openai@sha256:7fc940745c389123cf06d150f0dc5022b7d7dafa5e958426248f46b4442b198d` (ARM64) |
| Sparknet | `dgx-spark-networking` 0.5.x (see step 3) |

Always pass the revision. The Hugging Face `main` branch has moved since we tested.

## Step 0: Preflight

On each Spark (`ssh <alias>`), collect and show the user:

- `nvidia-smi` (GB10 visible, no compute processes), driver version (we ran 580.178.04, CUDA 13.0)
- `docker info` works without sudo, and the NVIDIA runtime is available
- `docker ps -a` (anything running? any old `spark-beam` container?)
- `ibdev2netdev` and `ip -br addr` (RoCE ports up, fabric IPs, MTU 9000)
- `df -h` on the disk holding the Hugging Face cache (rule 5; plan for about 400 GB free per Spark)

Then copy `configs/cluster.env.example` to `configs/cluster.env` and fill it in with the user. Rank 0 (first host)
serves the API. If the interface or HCA names differ from `enp1s0f0np0` / `rocep1s0f0,roceP2p1s0f0`, update the
`environment` block of the profile you'll use and tell the user. Ask the user which RoCE traffic class and GID index
their switch uses; ours were 106 and 3.

`python3 scripts/spark_beam.py preflight --profile configs/beam-tp4-winner.json` checks most of this once the files
exist. Expect it to fail on missing image/weights before steps 1–3.

## Step 1: Model and drafter

On rank 0 only:

```bash
hf download reflection/Beam-1.0-501B-A23B-NVFP4 --revision c5621fc926758c3fb0a2944645760bcdc17cf084
hf download reflection/Beam-1.0-501B-A23B-DFlash2 --revision 163b276be744c8ce2b8385ea85de54edb3088211
```

(`huggingface-cli download` on older installs.) These land in `$HF_HUB/models--reflection--...`. Copy both
`models--...` directories to the same path on ranks 1–3 over the fabric IPs (for example `rsync -a --info=progress2`
to `<SPARKn_FABRIC_IP>`), preserving the snapshot symlinks. Then on every Spark run
`python3 scripts/verify_checkpoint.py --hub "$HF_HUB" --repo <repo> --revision <rev>` for both repos. It compares
every file's SHA-256 with Hugging Face's published hashes. All must pass.

## Step 2: FP8 attention overlay

On rank 0:

```bash
python3 fp8-attention/extract_fp8_attention.py --metadata fp8-attention/metadata --output "$BEAM_FP8_ATTENTION_DIR"
sha256sum "$BEAM_FP8_ATTENTION_DIR/attention.safetensors"   # must be f99f05ef...ccec
```

This fetches only the attention q/k/v/o/gate weights and scales from four shards of the FP8 repo by HTTP range
request (about 5.1 GiB, not the full FP8 checkpoint). It is resumable. Copy `attention.safetensors` to the same path on
ranks 1–3 and check the SHA-256 on each. The serving image refuses to load a file with a different hash.

## Step 3: Image

Two choices. Explain them to the user and let them pick.

- **Winner** (measured: 39.95 / 56.71 tok/s): build `docker/Dockerfile`. It needs `SPARKNET_IMAGE`, an image that
  already contains Sparknet (`dgx-spark-networking` 0.5.x in `/usr/local/lib/python3.12/dist-packages` and its proxy in
  `/opt/sparknet/roce`). We took ours from a
  [spark-ds41f](https://github.com/christopherowen/spark-ds41f) TileLang runtime image (target
  `runtime-tilelang-sparknet`). Building one from
  [dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) source directly is possible but
  **we have not tested it**, and upstream is now 0.6.0, whose vLLM integration may differ. Read upstream's docs and tell
  the user exactly what you built.
- **Stock** (measured: 31.99 / 43.69 tok/s): no build. Use `configs/beam-tp4-stock.json` with the official image as-is.
  Good for a first bring-up.

Winner build, on rank 0:

```bash
docker build -f docker/Dockerfile --build-arg SPARKNET_IMAGE=<IMAGE_WITH_SPARKNET> -t spark-beam:winner .
```

The build verifies the SHA-256 of every vLLM file before and after patching. If a check fails, stop: the base
image is not the one we measured. Then copy the image to ranks 1–3 (`docker save spark-beam:winner | ssh <host>
docker load`, ideally over the fabric) and confirm `docker image inspect -f '{{.Id}}' spark-beam:winner` is identical
on all four. For the stock profile, pull the pinned digest on rank 0 and copy it the same way.

## Step 4: Start

Make sure no transfers are running (rule 2), then:

```bash
python3 scripts/spark_beam.py start --profile configs/beam-tp4-winner.json --drop-caches
```

`--drop-caches` clears the Linux page cache on all four first (needs passwordless sudo; ask). GB10 shares RAM
between CPU and GPU, and page cache left by big copies can make vLLM's startup memory check fail. First boot can
take a long time (FlashInfer autotune, CUDA graph capture); the script waits up to 60 minutes and stops if any
rank's container exits.

## Step 5: Verify

All must hold. Report each one.

1. `curl http://<SPARK1_LAN_IP>:8000/health` returns 200.
2. `/v1/models` lists exactly one model, `beam-nvfp4`, with `max_model_len` 1048576.
3. A test request works: ask for "17 multiplied by 19" and expect 323.
4. Winner profile only: after the first short single-user request, each rank's log
   (`docker logs spark-beam 2>&1 | grep BEAM_FP8`) shows `BEAM_FP8_ATTENTION_REAL_CAPTURE` and
   `BEAM_FP8_ATTENTION_REPLAY_VERIFIED`. Those prove the FP8 attention path is inside the captured decode graph.
   Also check startup didn't log "Target attention fell back from FP8".
5. Ranks 1–3 run headless; only rank 0 listens on the API port.

## Step 6: Benchmark

Get the corpus (Project Gutenberg eBook #1404, *The Federalist Papers*, plain text) and run, with nothing else using
the cluster:

```bash
python3 scripts/benchmark_beam.py --url http://<SPARK1_LAN_IP>:8000 --corpus federalist.txt \
  --output runs/$(date +%Y%m%d-%H%M) --runtime-profile configs/beam-tp4-winner.json \
  --reasoning-effort minimal --request-options configs/thinking-off-request.json \
  --require-zero-reasoning --ignore-eos --repeats 5
```

Each 128K prefill takes about 45 seconds on our cluster, and the script runs six of them. Compare `summary.json` with docs/results.md: decode
`generation_tokens_per_s` median (ours 39.95 prose / 56.71 code) and `server_prefill_tokens_per_s` (ours 3,340 /
3,480 / 2,970). Within about 5% is normal boot-to-boot variation. Further off means a difference worth explaining:
check rules 2–4, then the fabric settings. Report raw medians and ranges, not just the best run.

## Stop and roll back

```bash
python3 scripts/spark_beam.py stop     # stops and removes spark-beam on all four, checks GPUs are idle
python3 scripts/spark_beam.py status
```

To fall back, start the stock profile instead. Nothing in this repo changes the host outside Docker, except
`--drop-caches`.

## Changing things

If the user wants to tune further, read docs/experiment-ledger.md first. Most obvious ideas are in it with
results. Change one thing at a time, measure against a fresh boot of the unchanged config, keep both results, and
gate any change on quality as well as speed. We used the 131 functional API checks from Reflection's
[beam-verifier](https://github.com/reflection-oss/beam-verifier) (commit `9f5818a6`) and its 30-question AIME
runner on `math-ai/aime26`. See docs/benchmark-method.md.
