"""pearl-stratum-proxy entry point."""

import asyncio
import contextlib
import signal

from prometheus_client import start_http_server

from pearl_stratum_proxy import metrics
from pearl_stratum_proxy.config import ProxyConfig, ProxyPoolConfig
from pearl_stratum_proxy.server import StratumProxy


async def run() -> None:
    proxy = StratumProxy(ProxyConfig(), ProxyPoolConfig())
    if proxy.cfg.metrics_port:
        metrics.bind_live_gauges(
            lambda: len(proxy.sessions),
            lambda: proxy.authorized_count,
            lambda: proxy.upstream.is_connected,
        )
        start_http_server(proxy.cfg.metrics_port, proxy.cfg.metrics_bind_host)
    await proxy.start()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    await stop.wait()
    await proxy.stop()


def main() -> None:
    asyncio.run(run())
