# Manual setup (short version)

The same steps as [AGENTS.md](../AGENTS.md), for people doing it by hand. Read the hard rules there first. The most
important ones: one model on the GPUs at a time, no copies during tests, restart after big copies, keep 60 GB free.

Run these from a control machine that can `ssh` to all four Sparks. `spark1` is rank 0 and serves the API.

```bash
# 0. Configure
cp configs/cluster.env.example configs/cluster.env   # fill in hosts, fabric IPs, LAN IP, paths
# check driver, docker, RoCE ports, disk and running containers on each Spark

# 1. Model + drafter (on spark1), then copy to spark2-4 over the fabric and verify everywhere
hf download reflection/Beam-1.0-501B-A23B-NVFP4  --revision c5621fc926758c3fb0a2944645760bcdc17cf084
hf download reflection/Beam-1.0-501B-A23B-DFlash2 --revision 163b276be744c8ce2b8385ea85de54edb3088211
python3 scripts/verify_checkpoint.py --hub "$HF_HUB" --repo reflection/Beam-1.0-501B-A23B-NVFP4 --revision c5621fc926758c3fb0a2944645760bcdc17cf084

# 2. FP8 attention overlay (on spark1), then copy attention.safetensors to spark2-4
python3 fp8-attention/extract_fp8_attention.py --metadata fp8-attention/metadata --output "$BEAM_FP8_ATTENTION_DIR"
sha256sum "$BEAM_FP8_ATTENTION_DIR/attention.safetensors"   # f99f05ef418c77e8ef54e871fc9b287670ec275fd830abab3a0873d1e8c6ccec

# 3. Image (on spark1), then docker save | ssh sparkN docker load, and compare image IDs
docker build -f docker/Dockerfile --build-arg SPARKNET_IMAGE=<IMAGE_WITH_SPARKNET> -t spark-beam:winner .

# 4. Start, check, benchmark, stop
python3 scripts/spark_beam.py start --profile configs/beam-tp4-winner.json --drop-caches
curl http://<SPARK1_LAN_IP>:8000/v1/models
python3 scripts/benchmark_beam.py --url http://<SPARK1_LAN_IP>:8000 --corpus federalist.txt --output runs/first \
  --reasoning-effort minimal --request-options configs/thinking-off-request.json --require-zero-reasoning --ignore-eos
python3 scripts/spark_beam.py stop
```

## Getting Sparknet

The winner image copies Sparknet (`dgx-spark-networking` 0.5.x) out of another image passed as `SPARKNET_IMAGE`. We
used an image built from [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f) (its
`runtime-tilelang-sparknet` target). That project's lock file pins Sparknet 0.5.0 at commit `1fd6a1f` with a small
transfer-size change. We copied the installed package rather than building it, so the exact commit inside our image
isn't independently recorded.

Building Sparknet straight from [dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) should
also work, but we haven't tried it. Upstream is at 0.6.0 now, and its vLLM integration API may have changed.

No Sparknet? Use `configs/beam-tp4-stock.json` with the official image, unchanged. That's the 32 / 44 tok/s profile.
An image with only the FP8 attention patches (no Sparknet, `BEAM_SPARKNET_ONESHOT` unset) should work as well, since
the Sparknet patches do nothing without that variable, but we never measured that combination.

## Network notes

Our profile assumes the DGX Spark default interface names (`enp1s0f0np0`, HCAs `rocep1s0f0` and `roceP2p1s0f0`),
RoCE v2 with GID index 3, and traffic class 106 for the lossless queue on our switch. If NCCL across four Sparks isn't
working yet, start with [NVIDIA's DGX Spark playbooks](https://github.com/NVIDIA/dgx-spark-playbooks) before you
touch Beam.
