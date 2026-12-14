"""SharePacer: request a harder share target when finds outrun the prover."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pearl_gateway.blockchain_utils.blockchain_utils import bits_to_target, target_to_bits
from pearl_gateway.share_pacer import SharePacer

BITS = 0x1B00FFFF


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def pool_client():
    client = MagicMock()
    client.suggest_difficulty = AsyncMock(return_value=True)
    return client


def find_every(pacer: SharePacer, clock: Clock, seconds: float, count: int, bits: int = BITS):
    for _ in range(count):
        clock.now += seconds
        pacer.record_find(bits)


@pytest.mark.parametrize(
    "target", [1, 0x7F, 0x80, 0xFFFF, 0x800000, 0xFFFF << 192, 0x123456 << 200, (1 << 256) - 1]
)
def test_target_to_bits_round_trips_within_compact_precision(target):
    decoded = bits_to_target(target_to_bits(target))
    assert decoded <= target
    # Compact keeps at least 15 significant bits.
    assert target - decoded <= target >> 15


def test_target_to_bits_matches_known_encodings():
    assert target_to_bits(bits_to_target(0x1B00FFFF)) == 0x1B00FFFF
    assert target_to_bits(bits_to_target(0x1D00FFFF)) == 0x1D00FFFF
    assert target_to_bits(0x80) == 0x02008000


async def test_asks_for_harder_shares_when_finds_outrun_the_prover(pool_client):
    clock = Clock()
    pacer = SharePacer(pool_client, clock=clock)
    pacer.record_proof(20.0)

    # A find every 0.5s against 20s proofs is 40x what the prover can take.
    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS)
    await pacer._request

    pool_client.suggest_difficulty.assert_awaited_once()
    (new_bits,) = pool_client.suggest_difficulty.await_args.args
    factor = bits_to_target(BITS) / bits_to_target(new_bits)
    # 40x load brought down to TARGET_LOAD.
    assert factor == pytest.approx(40 / SharePacer.TARGET_LOAD, rel=0.01)


async def test_leaves_difficulty_alone_when_the_prover_keeps_up(pool_client):
    clock = Clock()
    pacer = SharePacer(pool_client, clock=clock)
    pacer.record_proof(20.0)

    find_every(pacer, clock, 30.0, SharePacer.MAX_FINDS * 2)

    pool_client.suggest_difficulty.assert_not_called()


async def test_waits_for_a_proof_time_and_enough_finds(pool_client):
    clock = Clock()
    pacer = SharePacer(pool_client, clock=clock)

    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS * 2)
    pool_client.suggest_difficulty.assert_not_called()

    pacer = SharePacer(pool_client, clock=clock)
    pacer.record_proof(20.0)
    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS - 1)
    pool_client.suggest_difficulty.assert_not_called()


async def test_difficulty_change_restarts_the_measurement(pool_client):
    clock = Clock()
    pacer = SharePacer(pool_client, clock=clock)
    pacer.record_proof(20.0)

    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS - 1)
    # Finds at the old difficulty say nothing about the rate at the new one.
    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS - 1, bits=0x1A00FFFF)

    pool_client.suggest_difficulty.assert_not_called()


async def test_does_not_repeat_a_request_during_the_cooldown(pool_client):
    clock = Clock()
    pacer = SharePacer(pool_client, clock=clock)
    pacer.record_proof(20.0)

    # The pool ignored the request: the share target never changes.
    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS)
    await pacer._request
    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS * 2)
    assert pool_client.suggest_difficulty.await_count == 1

    clock.now += SharePacer.COOLDOWN_SECONDS
    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS)
    await pacer._request
    assert pool_client.suggest_difficulty.await_count == 2


async def test_slow_first_proof_does_not_inflate_the_request(pool_client):
    clock = Clock()
    pacer = SharePacer(pool_client, clock=clock)
    for seconds in (120.0, 20.0, 20.0):
        pacer.record_proof(seconds)

    find_every(pacer, clock, 0.5, SharePacer.MIN_FINDS)
    await pacer._request

    (new_bits,) = pool_client.suggest_difficulty.await_args.args
    factor = bits_to_target(BITS) / bits_to_target(new_bits)
    assert factor == pytest.approx(40 / SharePacer.TARGET_LOAD, rel=0.01)
