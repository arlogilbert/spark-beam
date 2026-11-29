# syntax=docker/dockerfile:1
#
# spark-beam serving image: Reflection's official vLLM image for Beam, plus
#   1. Sparknet one-shot RoCE collectives for small TP4 all-reduce/all-gather
#   2. Official FP8 (E4M3 W8A8) attention projections loaded over the NVFP4 checkpoint
#
# Build on one Spark (ARM64), then copy the image to the other three:
#   docker build -f docker/Dockerfile \
#     --build-arg SPARKNET_IMAGE=<IMAGE_WITH_SPARKNET_0.5> \
#     -t spark-beam:winner .
#
# Every patched file is checked against the SHA-256 of the file that ran in our
# Nov 19, 2026 winner image, except attention.py (see docs/how-it-works.md:
# we removed an inert, unused ZipServ hook). If the base image differs, the
# build stops instead of producing something we never measured.

# Reflection's official vLLM build for Beam (ARM64 child of the multi-arch index
# sha256:c1a6be6ad08016f8cebcb449146b3d992791fe1868f9a26f3e48a51040517b77).
# vLLM 0.1.dev23042+g8e0922e88, Torch 2.13.0+cu130, CUDA 13.0, FlashInfer 0.7.2.dev20261014.
ARG BASE_IMAGE=vllm/vllm-openai@sha256:7fc940745c389123cf06d150f0dc5022b7d7dafa5e958426248f46b4442b198d

# Any image that already has sparknet (dgx-spark-networking) 0.5.x installed in
# /usr/local/lib/python3.12/dist-packages and its RoCE proxy in /opt/sparknet/roce.
# We used a spark-ds41f TileLang runtime image. See docs/manual-setup.md.
ARG SPARKNET_IMAGE

FROM ${SPARKNET_IMAGE} AS sparknet

FROM ${BASE_IMAGE}
ARG PY=/usr/local/lib/python3.12/dist-packages

# Refuse to patch an unexpected vLLM tree.
RUN cd ${PY} && printf '%s\n' \
  "3f6b76870ad28e7cd78a589c1f8953db99ea8f7cccd6ade8ef047faed495d660  vllm/models/beam/nvidia/attention.py" \
  "225e6a0cd775940205261fef9416d7eee0de55107c3cefc952c94dda0c300504  vllm/models/beam/nvidia/model.py" \
  "a99f4959ff120ca8ce35f6320b35c12232668ab7c4fa0d25535b2368eaa93c13  vllm/v1/worker/gpu_worker.py" \
  "47f4011524aa772336aef1065aee40fe58e845f54ce1f85b5c67e942b1c4a4a8  vllm/distributed/parallel_state.py" \
  "2f5368d6ca1856a7b2b49fc423cc4728483d0c9289f913a7bc7cbe0baa040ec0  vllm/distributed/device_communicators/cuda_communicator.py" \
  | sha256sum -c -

# 1. Sparknet (copied as installed, the same way we built our image).
COPY --from=sparknet /usr/local/lib/python3.12/dist-packages/sparknet ${PY}/sparknet
COPY --from=sparknet /usr/local/lib/python3.12/dist-packages/dgx_spark_networking-0.5.0.dist-info ${PY}/dgx_spark_networking-0.5.0.dist-info
COPY --from=sparknet /opt/sparknet/roce /opt/sparknet/roce

# 2. Patches (Sparknet routing + FP8 attention overlay hooks).
COPY patches/ /tmp/spark-beam-patches/
RUN command -v patch >/dev/null || (apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*)
RUN cd ${PY} && for p in /tmp/spark-beam-patches/*.patch; do patch -p1 --forward --no-backup-if-mismatch < "$p"; done \
 && printf '%s\n' \
  "db550536484f865bcd5ddaf33a3c3ddcc3ae0dd77ece7e65c81a8ee08e766e03  vllm/models/beam/nvidia/attention.py" \
  "34500788e30e4aa60488c4e04e525f587d8214d6b4951a81ed5744f85fee7993  vllm/models/beam/nvidia/model.py" \
  "c89faee6a181cca40d42529ed79a068492d0c191b611457d47416ae69de976e5  vllm/v1/worker/gpu_worker.py" \
  "376c7556d6985524a7c35625b74d7648491551250a1b566f4d4e7b1a3c1c03bd  vllm/distributed/parallel_state.py" \
  "e714339eb7c56293cc33f1f3a10769c3b730fe735aa4af7a701b09a2e35701b7  vllm/distributed/device_communicators/cuda_communicator.py" \
  | sha256sum -c - && rm -rf /tmp/spark-beam-patches

# 3. FP8 attention overlay loader, its quantization config, and the capture/replay check.
COPY --chmod=0644 overlay/beam_fp8_attention.py ${PY}/vllm/models/beam/nvidia/beam_fp8_attention.py
COPY --chmod=0644 overlay/beam_fp8_capture_verify.py ${PY}/beam_fp8_capture_verify.py
COPY --chmod=0644 overlay/quantization.json /opt/beam-fp8-attention/quantization.json

LABEL org.opencontainers.image.title="spark-beam" \
      org.opencontainers.image.description="Reflection Beam 1.0 NVFP4 + FP8 attention + Sparknet collectives for 4x DGX Spark" \
      org.opencontainers.image.licenses="Apache-2.0"
