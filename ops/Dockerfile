# Multi-stage production Dockerfile for Q4Engine (SM120 / Blackwell).
# Build the local image from the repository root.
#   docker build -f ops/Dockerfile -t q4engine-local:0.2.0 .
# Override base images if needed:
#   --build-arg CUDA_DEVEL_IMAGE=... --build-arg CUDA_RUNTIME_IMAGE=...
# Production security setup: pin both base images to immutable @sha256 digests, e.g.:
#   CUDA_DEVEL_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:<digest>
#   CUDA_RUNTIME_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu24.04@sha256:<digest>

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:13.0.0-runtime-ubuntu24.04

# Pin @sha256 digest in production builds:
FROM ${CUDA_DEVEL_IMAGE} AS builder

ARG CMAKE_BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      cmake \
      g++ \
      libssl-dev \
      ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt LICENSE THIRD_PARTY_NOTICES.md ./
COPY native/ native/
COPY scripts/limit_cuda_compile.sh scripts/limit_cuda_compile.sh
RUN chmod +x scripts/limit_cuda_compile.sh

# Keep build concurrency capped at -j4 (with limit_cuda_compile.sh capping nvcc to 2).
RUN cmake -S /src -B /src/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/q4engine \
      -DQ4_CUDA=ON \
      -DBUILD_TESTING=OFF \
    && cmake --build /src/build -j"${CMAKE_BUILD_JOBS}" --target q4_cli q4_serve q4_bench \
    && cmake --install /src/build --prefix /opt/q4engine

# Pin @sha256 digest in production builds:
FROM ${CUDA_RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    RAYON_NUM_THREADS=2 \
    MALLOC_MMAP_THRESHOLD_=16777216

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      libssl3t64 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 q4serve \
    && useradd --system --uid 10001 --gid q4serve --create-home \
         --home-dir /srv/q4engine --shell /usr/sbin/nologin q4serve \
    && mkdir -p /srv/q4engine \
    && chown q4serve:q4serve /srv/q4engine

COPY --from=builder /opt/q4engine/bin/q4_cli /usr/local/bin/q4_cli
COPY --from=builder /opt/q4engine/bin/q4_serve /usr/local/bin/q4_serve
COPY --from=builder /opt/q4engine/bin/q4_bench /usr/local/bin/q4_bench

COPY --from=builder /opt/q4engine/share/doc/q4engine/ /usr/local/share/doc/q4engine/

USER q4serve
WORKDIR /srv/q4engine
EXPOSE 31004

HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=6 \
  CMD curl -sf "http://127.0.0.1:${Q4_PORT:-31004}/ready" | grep -q '"ready":true' || exit 1

ENTRYPOINT ["/usr/local/bin/q4_serve"]
