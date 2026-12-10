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
    "Blocks rejected by the node (shares rejected by the pool in pool mode)",
)
getblocktemplate_errors = Counter(
    "pearl_gateway_getblocktemplate_errors_total",
    "Errors calling getblocktemplate on the node",
)
connected_miners = Gauge(
    "pearl_gateway_connected_miners",
    "Currently connected miner processes",
)
# Exported as pearl_gateway_total_hash_count_total; hashrate in H/s is
# rate(pearl_gateway_total_hash_count_total[5m]) * 1e12.
total_hash_count = Counter(
    "pearl_gateway_total_hash_count",
    "Inner hashes reported by all miners, in TH",
)


def start_metrics_server(bind: str) -> None:
    """Serve /metrics on ``host:port`` from a daemon thread."""
    host, sep, port = bind.rpartition(":")
    if not sep or not port.isdigit():
        raise ValueError(f"Invalid metrics bind address {bind!r}, expected host:port")
    start_http_server(int(port), addr=host.strip("[]"))
