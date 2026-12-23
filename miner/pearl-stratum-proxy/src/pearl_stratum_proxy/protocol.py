"""Pool-side Stratum details: what the proxy answers gateways with.
Method names and the password convention are shared in miner_utils.stratum."""

import json
import re
from typing import Any

from miner_utils.stratum import bits_to_target

SUBSCRIBE_AGENT = "pearl-stratum-proxy/1.0"

# Stratum error tuples [code, message, traceback], matching the pool's.
ERR_MALFORMED = [20, "malformed", None]
ERR_JOB_NOT_FOUND = [21, "Job not found", None]
ERR_UPSTREAM_NOT_READY = [21, "upstream not ready", None]
ERR_UNAUTHORIZED = [24, "Unauthorized worker", None]
ERR_NOT_SUBSCRIBED = [25, "Not subscribed", None]

NTIME_HEX_LEN = 8
# The largest cert the node accepts: V4, with full public data, proof and three
# ancestor headers. It must fit the pool's 128 KiB line limit, since an oversized
# line would sever the shared pool connection for the whole fleet.
MAX_ZKCERT_HEX_LEN = 2 * (4 + 32 + 4 + 832 + 4 + 62_000 + 1 + 3 * 108)

# The pool's difficulty-1 target (Pearl's PoW limit).
POOL_DIFF_MAX_BITS = 0x1B00FFFF
# A difficulty-1 share is ~2**48 attempts.
HASHES_PER_DIFFICULTY = 1 << 48

_HEX = re.compile(r"[0-9a-fA-F]*")


def encode_line(msg: dict[str, Any]) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode() + b"\n"


def valid_submit(params: list[Any], extranonce2_size: int) -> bool:
    """[worker, job_id, extranonce2, ntime, zkcert], bounded like the pool's checks."""
    if len(params) != 5 or not all(isinstance(p, str) for p in params):
        return False
    _, job_id, extranonce2, ntime, zkcert = params
    return (
        bool(job_id)
        and len(extranonce2) == 2 * extranonce2_size
        and len(ntime) == NTIME_HEX_LEN
        and 0 < len(zkcert) <= MAX_ZKCERT_HEX_LEN
        and len(zkcert) % 2 == 0
        and all(_HEX.fullmatch(h) for h in (extranonce2, ntime, zkcert))
    )


def share_difficulty(bits: Any) -> float:
    """mining.set_difficulty nbits -> pool difficulty, for hashrate accounting; 0 when unusable."""
    if type(bits) is not int or bits_to_target(bits) <= 0:
        return 0.0
    return bits_to_target(POOL_DIFF_MAX_BITS) / bits_to_target(bits)
