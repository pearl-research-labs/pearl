"""The single pool connection, held for the proxy's whole run."""

from collections.abc import Awaitable, Callable

from miner_utils.stratum import (
    METHOD_SUBSCRIBE,
    AsyncStratumConnection,
    NotificationCallback,
    authorize,
    parse_subscribe_result,
    submit_share,
)

from pearl_stratum_proxy import metrics
from pearl_stratum_proxy.config import ProxyPoolConfig
from pearl_stratum_proxy.protocol import SUBSCRIBE_AGENT


class Upstream:
    def __init__(
        self,
        pool: ProxyPoolConfig,
        *,
        on_subscribed: Callable[[str, int], Awaitable[None]],
        on_notification: NotificationCallback,
        on_disconnect: Callable[[], Awaitable[None]],
    ) -> None:
        self.pool = pool
        self._on_subscribed = on_subscribed
        self._conn = AsyncStratumConnection(
            pool.stratum_host,
            pool.stratum_port,
            tls=pool.stratum_tls,
            reconnect_delay_seconds=pool.reconnect_delay_seconds,
            max_reconnect_delay_seconds=pool.max_reconnect_delay_seconds,
            handshake=self._handshake,
            on_notification=on_notification,
            on_disconnect=on_disconnect,
        )

    @property
    def user(self) -> str:
        return f"{self.pool.mining_address}.{self.pool.worker}"

    @property
    def is_connected(self) -> bool:
        return self._conn.is_connected

    async def start(self) -> None:
        await self._conn.start()

    async def stop(self) -> None:
        await self._conn.stop()

    async def submit(self, job_id: str, extranonce2: str, ntime: str, zkcert: str) -> bool | None:
        """Forward a share under the fleet's identity; extranonce2 passes through."""
        with metrics.SUBMIT_SECONDS.time():
            return await submit_share(self._conn, self.user, job_id, ntime, zkcert, extranonce2)

    async def _handshake(self) -> None:
        result = await self._conn.call(METHOD_SUBSCRIBE, [SUBSCRIBE_AGENT])
        extranonce1, extranonce2_size = parse_subscribe_result(result)
        if extranonce2_size < 4:
            # Each gateway draws one random extranonce2 per job; a smaller space
            # makes fleet gateways collide on the same coinbase.
            raise ConnectionError(
                f"Pool advertised extranonce2_size={extranonce2_size}; "
                "a fleet needs at least 4 bytes to avoid coinbase collisions"
            )
        metrics.UPSTREAM_HANDSHAKES.inc()
        await self._on_subscribed(extranonce1.hex(), extranonce2_size)
        await authorize(self._conn, self.user, self.pool.authorize_password)
