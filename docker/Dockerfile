# Reference container for ds4 on DGX Spark / GB10 (aarch64).
#
# The GB10 build target is `make cuda-spark` (sm_121 SASS). A generic
# `make cuda CUDA_ARCH=...` build serves on a GB10 at roughly a third of
# the prefill and half the decode speed (NVIDIA forum 378855 post 48);
# ds4-server prints a boot advisory when that happens.
#
# Build (no GPU needed, from the repo root):
#
#   docker build -t ds4:spark -f docker/Dockerfile .
#
# Run. Models stay OUTSIDE the image, bind-mounted from the host:
#
#   docker run --gpus all --ipc=host --ulimit memlock=-1 \
#     -v /path/to/models:/models -p 8000:8000 ds4:spark \
#     ds4-server -m /models/model.gguf --host 0.0.0.0 --port 8000
#
# MEMORY: never set a container memory limit (-m/--memory, mem_limit).
# ds4 mmaps the GGUF and reads cold weights from the host page cache;
# under a cgroup cap the kernel evicts exactly those pages and every
# later read goes back to disk. The bind mount keeps that cache shared
# with the host and warm across container restarts.
#
# Keep the CUDA tag at or below the host driver's CUDA version.
ARG CUDA_TAG=13.5.1

FROM nvidia/cuda:${CUDA_TAG}-devel-ubuntu24.04 AS build

# cmake builds libjpeg-turbo for the Rust image decoder (turbojpeg-sys).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ds4
ENV PATH="/root/.cargo/bin:${PATH}"
COPY rust-toolchain.toml .
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o /tmp/rustup-init.sh \
    && sh /tmp/rustup-init.sh -y --default-toolchain none \
    && rm /tmp/rustup-init.sh \
    && rustup show active-toolchain

COPY . .
RUN make -j"$(nproc)" cuda-spark

# Runtime: CUDA runtime + cuBLAS only; the driver comes from --gpus.
FROM nvidia/cuda:${CUDA_TAG}-runtime-ubuntu24.04

COPY --from=build /opt/ds4/ds4 /opt/ds4/ds4-server /opt/ds4/ds4-bench /opt/ds4/ds4-eval /usr/local/bin/

EXPOSE 8000
CMD ["ds4-server", "--help"]
