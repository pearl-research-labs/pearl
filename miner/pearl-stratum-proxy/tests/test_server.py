import asyncio
import json
import socket

import pytest
from pearl_stratum_proxy import metrics
from pearl_stratum_proxy.config import ProxyConfig, ProxyPoolConfig
from pearl_stratum_proxy.server import StratumProxy
from prometheus_client import REGISTRY

SUBMIT = ["gw1.rig", "job1", "0a0b0c0d", "6650a1b2", "ab" * 100]
# A cert-v4 job: the 11th param carries the 108-byte ancestor headers.
NOTIFY_V4 = ["job1", "00" * 32, "", "", [], "", "", "", True, 4, ["11" * 108, "22" * 108]]


class FakePool:
    def __init__(self) -> None:
        self.received: list[dict] = []
        self.extranonce1 = "abcd"
        self.submit_error: list | None = None

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return self.server.sockets[0].getsockname()[1]

    async def _serve(self, reader, writer) -> None:
        self.writer = writer
        while line := await reader.readline():
            msg = json.loads(line)
            self.received.append(msg)
            result = {"mining.subscribe": [[], self.extranonce1, 4]}.get(msg["method"], True)
            error = self.submit_error if msg["method"] == "mining.submit" else None
            if error:
                result = None
            writer.write(json.dumps({"id": msg["id"], "result": result, "error": error}).encode())
            writer.write(b"\n")
            if msg["method"] == "mining.authorize":
                for method, params in (
                    ("mining.set_difficulty", [0x1D00FFFF]),
                    ("mining.notify", NOTIFY_V4),
                ):
                    writer.write(
                        json.dumps({"id": None, "method": method, "params": params}).encode()
                    )
                    writer.write(b"\n")
        writer.close()

    def drop(self) -> None:
        self.writer.close()

    async def flood(self, lines: int, size: int) -> None:
        """Push big notifies, as a gateway that stops reading would see them pile up."""
        for i in range(lines):
            params = [f"big{i}", "00" * 32, "ab" * (size // 2), "", [], "", "", "", True, 0]
            msg = {"id": None, "method": "mining.notify", "params": params}
            self.writer.write(json.dumps(msg).encode() + b"\n")
            await self.writer.drain()

    def calls(self, method: str) -> list[list]:
        return [m["params"] for m in self.received if m["method"] == method]


class Gateway:
    opened: list["Gateway"] = []

    async def connect(self, port: int) -> "Gateway":
        self.reader, self.writer = await asyncio.open_connection("127.0.0.1", port)
        Gateway.opened.append(self)
        self._id = 0
        return self

    async def send(self, method: str, params: list) -> None:
        self._id += 1
        msg = {"id": self._id, "method": method, "params": params}
        self.writer.write(json.dumps(msg).encode() + b"\n")
        await self.writer.drain()

    async def recv(self) -> dict:
        line = await asyncio.wait_for(self.reader.readline(), 5)
        return json.loads(line) if line else {}

    async def call(self, method: str, params: list) -> dict:
        await self.send(method, params)
        return await self.recv()


@pytest.fixture
async def setup(monkeypatch):
    pool = FakePool()
    pool_port = await pool.start()
    monkeypatch.setenv("POOL_STRATUM_URL", f"stratum+tcp://127.0.0.1:{pool_port}")
    monkeypatch.setenv("POOL_MINING_ADDRESS", "prl1fleet")
    monkeypatch.setenv("POOL_WORKER", "proxy")
    monkeypatch.setenv("POOL_DIFFICULTY", "128")
    cfg = ProxyConfig(
        bind_host="127.0.0.1",
        bind_port=0,
        password="secret",
        max_invalid_submits=2,
        max_pool_rejects=2,
        auth_timeout_seconds=0.5,
    )
    agg = StratumProxy(cfg, ProxyPoolConfig())
    await agg.start()
    port = agg._server.sockets[0].getsockname()[1]
    yield pool, agg, port
    for gw in Gateway.opened:
        gw.writer.close()
    Gateway.opened.clear()
    await agg.stop()
    pool.server.close()


async def _attached(port: int) -> Gateway:
    gw = await Gateway().connect(port)
    assert (await gw.call("mining.subscribe", ["pearl-gateway/1.0"]))["result"] == [[], "abcd", 4]
    assert (await gw.call("mining.authorize", ["gw1.rig", "secret;d=64"]))["result"] is True
    assert (await gw.recv())["method"] == "mining.set_difficulty"
    assert (await gw.recv())["params"] == NOTIFY_V4
    return gw


def _sample(name: str, **labels: str) -> float | None:
    return REGISTRY.get_sample_value(f"pearl_stratum_proxy_{name}", labels)


async def _wait(cond) -> None:
    for _ in range(200):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


async def test_relays_fleet_over_one_pool_connection(setup):
    pool, agg, port = setup
    # The pool connection opens at startup, before any gateway attaches.
    await _wait(lambda: agg.job_id == "job1")
    assert pool.calls("mining.authorize") == [["prl1fleet.proxy", "x;d=128"]]

    gw = await _attached(port)
    assert (await gw.call("mining.submit", SUBMIT))["result"] is True
    assert pool.calls("mining.submit") == [["prl1fleet.proxy", *SUBMIT[1:]]]

    stale = await gw.call("mining.submit", ["gw1.rig", "job0", *SUBMIT[2:]])
    assert stale["error"][0] == 21
    assert len(pool.calls("mining.submit")) == 1


async def test_subscribe_is_refused_until_the_pool_session_exists(setup):
    _, agg, port = setup
    await _wait(lambda: agg.job_id == "job1")
    agg.extranonce1 = None  # As before the first pool subscribe completes.
    gw = await Gateway().connect(port)
    assert (await gw.call("mining.subscribe", []))["error"][1] == "upstream not ready"
    assert await gw.recv() == {}


async def test_rejects_bad_password_and_quarantines(setup):
    pool, agg, port = setup
    await _wait(lambda: agg.job_id == "job1")

    gw = await Gateway().connect(port)
    await gw.call("mining.subscribe", [])
    assert (await gw.call("mining.authorize", ["gw1.rig", "wrong;d=64"]))["error"][0] == 24
    assert await gw.recv() == {}  # closed

    gw = await _attached(port)
    await gw.call("mining.submit", ["gw1.rig", "job1"])
    await gw.send("mining.suggest_difficulty", [1])
    await gw.recv()
    assert await gw.recv() == {}  # dropped at max_invalid_submits=2


async def test_quarantines_address_whose_shares_the_pool_refuses(setup):
    pool, agg, port = setup
    await _wait(lambda: agg.job_id == "job1")
    gw, other = await _attached(port), await _attached(port)
    dropped = _sample("sessions_dropped_total", reason=metrics.DROP_POOL_REJECTS) or 0

    # The pool's own faults (generic code) are not held against the gateway.
    pool.submit_error = [20, "verifier busy, retry", None]
    for _ in range(3):
        assert (await gw.call("mining.submit", SUBMIT))["result"] is False

    # An accept offsets one refusal; a second session from the address shares the count.
    pool.submit_error = [23, "below share difficulty", None]
    assert (await gw.call("mining.submit", SUBMIT))["result"] is False
    pool.submit_error = None
    assert (await other.call("mining.submit", SUBMIT))["result"] is True
    pool.submit_error = [23, "below share difficulty", None]
    assert (await gw.call("mining.submit", SUBMIT))["result"] is False
    await gw.send("mining.submit", SUBMIT)

    # At the limit every session from the address is dropped, and reconnects are refused.
    await _wait(lambda: not agg.sessions)
    assert _sample("sessions_dropped_total", reason=metrics.DROP_POOL_REJECTS) == dropped + 2
    assert await (await Gateway().connect(port)).recv() == {}
    assert len(pool.calls("mining.submit")) == 7


async def test_extranonce_change_drops_fleet(setup):
    pool, agg, port = setup
    await _wait(lambda: agg.job_id)
    gw = await _attached(port)

    pool.extranonce1 = "beef"
    pool.drop()
    assert await gw.recv() == {}
    await _wait(lambda: agg.extranonce1 == "beef")


async def test_empty_extranonce1_is_served(setup):
    pool, agg, port = setup
    await _wait(lambda: agg.job_id)
    pool.extranonce1 = ""
    pool.drop()
    await _wait(lambda: agg.extranonce1 == "")
    gw = await Gateway().connect(port)
    assert (await gw.call("mining.subscribe", []))["result"] == [[], "", 4]


async def test_drops_connection_that_never_authorizes(setup):
    _, agg, port = setup
    before = _sample("sessions_dropped_total", reason=metrics.DROP_AUTH_TIMEOUT)
    gw = await Gateway().connect(port)
    assert await gw.recv() == {}  # Closed at the deadline, not held forever.
    assert _sample("sessions_dropped_total", reason=metrics.DROP_AUTH_TIMEOUT) == before + 1


async def test_drops_gateway_that_stops_reading(setup):
    pool, agg, port = setup
    await _wait(lambda: agg.job_id)
    gw = await _attached(port)  # Then never reads again.
    # Linux would otherwise grow the socket buffers enough to hold the whole flood.
    gw.writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    before = _sample("sessions_dropped_total", reason=metrics.DROP_WEDGED)

    await pool.flood(lines=100, size=100_000)
    await _wait(lambda: not agg.sessions)
    assert agg.authorized_count == 0
    assert _sample("sessions_dropped_total", reason=metrics.DROP_WEDGED) == before + 1


async def test_metrics_carry_fleet_and_per_worker_series(setup):
    _, agg, port = setup
    await _wait(lambda: agg.job_id)
    gw = await _attached(port)
    assert _sample("worker_connected_sessions", worker="gw1.rig") == 1

    before = _sample("shares_forwarded_total", result="accepted")
    # The submit's own worker field is ignored: series use the authorized name.
    await gw.call("mining.submit", ["someone-else", *SUBMIT[1:]])
    assert _sample("shares_forwarded_total", result="accepted") == before + 1
    assert _sample("worker_shares_forwarded_total", worker="gw1.rig", result="accepted") >= 1
    assert (
        _sample("worker_shares_forwarded_total", worker="someone-else", result="accepted") is None
    )
