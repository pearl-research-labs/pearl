# Build from the repository root:
#   docker build -f miner/pearl-stratum-proxy/Dockerfile -t pearl-stratum-proxy .
FROM python:3.12-slim
COPY miner/miner-utils /src/miner-utils
COPY miner/pearl-stratum-proxy /src/pearl-stratum-proxy
RUN pip install --no-cache-dir /src/miner-utils /src/pearl-stratum-proxy && rm -rf /src
USER 10001
EXPOSE 3333 8340
ENTRYPOINT ["pearl-stratum-proxy"]
