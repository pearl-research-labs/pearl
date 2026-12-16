# Build from the repository root:
#   docker build -f miner/pearl-stratum-proxy/Dockerfile -t pearl-stratum-proxy .
# Dependencies come from uv.lock (hash-checked), never from a live resolve.
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv UV_COMPILE_BYTECODE=1
WORKDIR /src
# uv needs every workspace member's pyproject to read the lock.
COPY pyproject.toml uv.lock ./
COPY miner/miner-base/pyproject.toml miner/miner-base/
COPY miner/pearl-gateway/pyproject.toml miner/pearl-gateway/
COPY miner/vllm-miner/pyproject.toml miner/vllm-miner/
COPY miner/pearl-gemm-build-utils/pyproject.toml miner/pearl-gemm-build-utils/
COPY miner/pearl-gemm/pyproject.toml miner/pearl-gemm/
COPY py-pearl-mining/pyproject.toml py-pearl-mining/
COPY miner/miner-utils miner/miner-utils
COPY miner/pearl-stratum-proxy miner/pearl-stratum-proxy
RUN uv sync --frozen --no-dev --no-editable --package pearl-stratum-proxy

FROM python:3.12-slim
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
USER 10001
EXPOSE 3333 8340
ENTRYPOINT ["pearl-stratum-proxy"]
