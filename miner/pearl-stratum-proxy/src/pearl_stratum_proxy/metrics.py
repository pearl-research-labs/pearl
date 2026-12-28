"""Prometheus metrics, fleet-wide and per worker, under the pearl_stratum_proxy_ prefix."""

from collections.abc import Callable

from prometheus_client import Counter, Gauge, Histogram

DROP_QUARANTINE = "quarantine"
DROP_POOL_REJECTS = "pool_rejects"
DROP_WEDGED = "wedged"
DROP_AUTH_TIMEOUT = "auth_timeout"
DROP_EXTRANONCE_RESYNC = "extranonce_resync"

REJECT_STALE = "stale"
REJECT_MALFORMED = "malformed"
REJECT_UNAUTHORIZED = "unauthorized"


def _name(name: str) -> str:
    return f"pearl_stratum_proxy_{name}"


class FleetCounter:
    """A fleet-wide counter plus its per-worker ``worker_*`` twin."""

    def __init__(self, name: str, doc: str, label: str, values: tuple[str, ...]) -> None:
        self.total = Counter(_name(name), doc, (label,))
        self.by_worker = Counter(_name(f"worker_{name}"), f"{doc} By worker.", ("worker", label))
        for value in values:
            self.total.labels(value)  # Pre-create at 0 so rate() sees the first event.

    def inc(self, worker: str, value: str) -> None:
        self.total.labels(value).inc()
        self.by_worker.labels(worker, value).inc()


UPSTREAM_HANDSHAKES = Counter(_name("upstream_handshakes"), "Completed upstream subscribes.")
JOBS_RELAYED = Counter(_name("jobs_relayed"), "mining.notify jobs relayed to the fleet.")
SHARES_FORWARDED = FleetCounter(
    "shares_forwarded", "Shares forwarded to the pool.", "result", ("accepted", "rejected")
)
SHARES_REJECTED_LOCALLY = FleetCounter(
    "shares_rejected_locally",
    "Submits answered locally.",
    "reason",
    (REJECT_STALE, REJECT_MALFORMED, REJECT_UNAUTHORIZED),
)
SESSIONS_DROPPED = FleetCounter(
    "sessions_dropped",
    "Gateway sessions the proxy dropped.",
    "reason",
    (DROP_QUARANTINE, DROP_POOL_REJECTS, DROP_WEDGED, DROP_AUTH_TIMEOUT, DROP_EXTRANONCE_RESYNC),
)
WORKER_CONNECTED = Gauge(
    _name("worker_connected_sessions"), "Authorized gateway sessions.", ("worker",)
)
WORKER_HASHES_FORWARDED = Counter(
    _name("worker_hashes_forwarded"), "Hashes in accepted shares; rate() is H/s.", ("worker",)
)
WORKER_LAST_SHARE = Gauge(
    _name("worker_last_share_timestamp_seconds"), "Unix time of the last submit.", ("worker",)
)
SUBMIT_SECONDS = Histogram(
    _name("submit_roundtrip_seconds"),
    "Upstream mining.submit latency.",
    buckets=[0.001 * 2**i for i in range(14)],
)


def bind_live_gauges(
    sessions: Callable[[], float],
    authorized: Callable[[], float],
    upstream_connected: Callable[[], float],
) -> None:
    """Gauges read at scrape time."""
    Gauge(_name("downstream_sessions"), "Connected gateway sockets.").set_function(sessions)
    Gauge(_name("authorized_sessions"), "Authorized gateway sessions.").set_function(authorized)
    Gauge(_name("upstream_connected"), "1 while the pool connection is up.").set_function(
        upstream_connected
    )
