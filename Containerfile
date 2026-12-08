# mojo-baro in a container: no toolchain on the host beyond the amdgpu kernel driver.
#   docker build -t mojo-baro -f Containerfile .
#   docker run --rm --device /dev/kfd --device /dev/dri --group-add video --group-add render \
#     -v ~/Models:/models:ro -v baro-cache:/cache -p 8080:8080 mojo-baro serve /models/MODEL.gguf --host 0.0.0.0
# First serve of a model shape compiles its engine into the baro-cache volume; later runs start in seconds.
ARG BASE=docker.io/rocm/dev-ubuntu-24.04:7.2.4
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends curl jq git ca-certificates build-essential cmake bc \
 && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
 && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.local/bin:/root/.cargo/bin:$PATH BARO_CACHE=/cache BARO_MODELS=/models
WORKDIR /opt/mojo-baro
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
RUN cd serve && cargo build --release && rm -rf target/release/deps target/release/build
EXPOSE 8080
ENTRYPOINT ["tools/baro"]
CMD ["doctor"]
