"""Keeps the pool's share difficulty in step with what the prover can certify."""

import asyncio
import statistics
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from miner_utils import get_logger

from pearl_gateway.blockchain_utils.blockchain_utils import bits_to_target, target_to_bits

if TYPE_CHECKING:
    from pearl_gateway.pool_stratum_client import PoolStratumClient

logger = get_logger(__name__)


class SharePacer:
    """Asks the pool for a harder share target when shares are found faster than
    they can be proven.

    A pool's vardiff only sees shares that reach it, and each one needs a ZK
    proof from the single proving worker first. At too low a difficulty the
    miners find shares far faster than that, so the pool sees the prover's pace
    instead of the hashrate: it raises the difficulty slowly or not at all, while
    most finds expire in the queue when the job changes. The gateway sees every
    find, so it measures the real rate and requests the difficulty directly with
    mining.suggest_difficulty. The pool's vardiff takes over from there.
    """

    # Finds needed before the rate is trusted (about 35% standard error).
    MIN_FINDS = 8
    # Rate window; old finds fall out so a past burst does not linger.
    MAX_FINDS = 32
    # Share of the prover's time the requested difficulty should leave in use.
    # Below 1 so that Poisson bursts drain instead of queueing up.
    TARGET_LOAD = 0.5
    # Proof durations kept; the median ignores a slow first proof.
    PROOF_SAMPLES = 5
    # Pause between requests, so a pool that ignores or clamps one is not spammed.
    COOLDOWN_SECONDS = 30.0

    def __init__(
        self,
        pool_client: "PoolStratumClient",
        clock: Callable[[], float] = time.monotonic,
    ):
        self._pool_client = pool_client
        self._clock = clock
        self._bits: int | None = None
        self._finds: deque[float] = deque(maxlen=self.MAX_FINDS)
        self._proof_seconds: deque[float] = deque(maxlen=self.PROOF_SAMPLES)
        self._next_request_at = 0.0
        self._request: asyncio.Task | None = None

    def record_proof(self, seconds: float) -> None:
        """Note how long one ZK proof took."""
        if seconds > 0:
            self._proof_seconds.append(seconds)

    def record_find(self, share_bits: int) -> None:
        """Note a share found at the current share target ``share_bits``, whether
        or not there is room to prove it."""
        now = self._clock()
        if share_bits != self._bits:
            # The rate depends on the difficulty: start over when it changes.
            self._bits = share_bits
            self._finds.clear()
        self._finds.append(now)

        if (
            len(self._finds) < self.MIN_FINDS
            or not self._proof_seconds
            or now < self._next_request_at
            or (self._request is not None and not self._request.done())
        ):
            return
        span = now - self._finds[0]
        if span <= 0:
            return
        finds_per_second = (len(self._finds) - 1) / span
        proof_seconds = statistics.median(self._proof_seconds)
        # Prover time needed per second of mining; above 1 the queue only grows.
        load = finds_per_second * proof_seconds
        if load <= 1:
            return

        factor = load / self.TARGET_LOAD
        new_bits = target_to_bits(max(1, int(bits_to_target(share_bits) / factor)))
        if new_bits == share_bits:
            return
        logger.info(
            f"Shares found every {1 / finds_per_second:.1f}s but a proof takes "
            f"{proof_seconds:.1f}s; asking the pool for {factor:.1f}x share difficulty "
            f"(bits=0x{new_bits:08x})"
        )
        self._finds.clear()
        self._next_request_at = now + self.COOLDOWN_SECONDS
        self._request = asyncio.create_task(self._pool_client.suggest_difficulty(new_bits))
