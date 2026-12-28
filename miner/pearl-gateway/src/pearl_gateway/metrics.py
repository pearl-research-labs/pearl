"""Prometheus metrics for the gateway, served by ``start_metrics_server``."""

from prometheus_client import Counter, Gauge, start_http_server

TERA_HASH = 1e12

blocks_submitted = Counter(
    "pearl_gateway_blocks_submitted_total",
    "Blocks submitted to the node (shares sent to the pool in pool mode)",
)
blocks_accepted = Counter(
    "pearl_gateway_blocks_accepted_total",
    "Blocks accepted by the node (shares accepted by the pool in pool mode)",
)
blocks_rejected = Counter(
    "pearl_gateway_blocks_rejected_total",
    "Blocks rejected by the node (pool share attempts without confirmed acceptance)",
)
stale_proofs_dropped = Counter(
    "pearl_gateway_stale_proofs_dropped_total",
    "Proofs dropped because their job was no longer current",
)
proofs_rejected_queue_full = Counter(
    "pearl_gateway_proofs_rejected_queue_full_total",
    "Proofs for the current job rejected because the submission queue was full",
)
getblocktemplate_errors = Counter(
    "pearl_gateway_getblocktemplate_errors_total",
    "Errors calling getblocktemplate on the node",
)
connected_miners = Gauge(
    "pearl_gateway_connected_miners",
    "Currently connected miner processes",
)
# Exported as pearl_gateway_total_hash_count_total. Multiply its per-second
# rate by 1e12 to get effective work units per second. Approximate: a report
# whose reply is lost is sent again after the miner reconnects, so the counter
# can overcount by up to one report interval of work per lost reply.
total_hash_count = Counter(
    "pearl_gateway_total_hash_count",
    "Difficulty-normalized mining work reported by miners, in trillions of work units",
)


def start_metrics_server(bind: str) -> None:
    """Serve /metrics on ``host:port`` from a daemon thread."""
    host, sep, port = bind.rpartition(":")
    if not sep or not port.isdigit():
        raise ValueError(f"Invalid metrics bind address {bind!r}, expected host:port")
    start_http_server(int(port), addr=host.strip("[]"))
