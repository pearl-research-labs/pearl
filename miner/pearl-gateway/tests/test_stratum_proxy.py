"""A pool-mode gateway behind pearl-stratum-proxy, against a fake pool."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

from pearl_gateway.comm.dataclasses import MiningJob
from pearl_gateway.pearl_gateway import PearlGateway
from pearl_stratum_proxy.config import ProxyConfig, ProxyPoolConfig
from pearl_stratum_proxy.server import StratumProxy

# A cert-v4 job: the last param is the ancestor headers, parent first. The coinbase
# script length (09) covers the 2-byte extranonce1 and 4-byte extranonce2 below.
NOTIFY = [
    "job-1",
    "00" * 32,
    "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff0904",
    "0101ffffffff0100f2052a01000000232102" + "deadbeef" * 8 + "ac00000000",
    [],
    "20000000",
    "1e010000",
    "69df47a7",
    True,
    4,
    [bytes(range(108)).hex()],
]


class FakePool:
    def __init__(self) -> None:
        self.submits: list[list] = []

    async def serve(self, reader, writer) -> None:
        def send(**message) -> None:
            writer.write(json.dumps(message).encode() + b"\n")

        while line := await reader.readline():
            request = json.loads(line)
            method = request["method"]
            if method == "mining.submit":
                self.submits.append(request["params"])
            result = [[], "abcd", 4] if method == "mining.subscribe" else True
            send(id=request["id"], result=result, error=None)
            if method == "mining.authorize":
                send(id=None, method="mining.set_difficulty", params=[0x1D00FFFF])
                send(id=None, method="mining.notify", params=NOTIFY)


async def _get_job(socket_path: str) -> MiningJob:
    reader, writer = await asyncio.open_unix_connection(socket_path)
    try:
        async with asyncio.timeout(5):
            while True:
                writer.write(b'{"jsonrpc": "2.0", "method": "getMiningInfo", "id": 1}\n')
                response = json.loads(await reader.readline())
                if "result" in response:
                    return MiningJob.from_dict(response["result"])
                await asyncio.sleep(0.01)
    finally:
        writer.close()


async def test_gateway_gets_a_job_and_a_share_accepted_through_the_proxy(monkeypatch, tmp_path):
    pool = FakePool()
    pool_server = await asyncio.start_server(pool.serve, "127.0.0.1", 0)
    pool_port = pool_server.sockets[0].getsockname()[1]

    monkeypatch.setenv("POOL_STRATUM_URL", f"stratum+tcp://127.0.0.1:{pool_port}")
    monkeypatch.setenv("POOL_MINING_ADDRESS", "prl1fleet")
    monkeypatch.setenv("POOL_WORKER", "proxy")
    proxy = StratumProxy(ProxyConfig(bind_host="127.0.0.1", bind_port=0), ProxyPoolConfig())
    await proxy.start()
    async with asyncio.timeout(5):
        while proxy.job_id is None:
            await asyncio.sleep(0.01)

    # The gateway's whole pool config: no address, the proxy's wallet is paid.
    proxy_port = proxy._server.sockets[0].getsockname()[1]
    monkeypatch.delenv("POOL_MINING_ADDRESS")
    monkeypatch.delenv("PEARLD_MINING_ADDRESS", raising=False)
    monkeypatch.setenv("POOL_STRATUM_URL", f"stratum+tcp://127.0.0.1:{proxy_port}")
    monkeypatch.setenv("POOL_WORKER", "rig-1")
    socket_path = str(tmp_path / "gw.sock")
    monkeypatch.setenv("MINER_RPC_SOCKET_PATH", socket_path)

    # Proving is the one part left out: it runs in a worker process and is slow.
    with patch("pearl_gateway.pearl_gateway.ProofPool", return_value=AsyncMock()):
        gateway = PearlGateway()
    try:
        await gateway.start()
        job = await _get_job(socket_path)
        assert job.parent_header == bytes(range(108))

        template = gateway.work_cache.current_template
        assert await gateway.pool_client.submit_zk_cert(
            job_id=template.job_id,
            ntime_hex=f"{template.header.timestamp:08x}",
            zkcert_hex="ab" * 100,
            extranonce2_hex=template.extranonce2.hex(),
        )
        assert pool.submits == [
            ["prl1fleet.proxy", "job-1", template.extranonce2.hex(), "69df47a7", "ab" * 100]
        ]
    finally:
        await gateway.stop()
        await proxy.stop()
        pool_server.close()
