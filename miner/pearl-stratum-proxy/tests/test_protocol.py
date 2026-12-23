from pearl_stratum_proxy.protocol import (
    POOL_DIFF_MAX_BITS,
    encode_line,
    share_difficulty,
    valid_submit,
)

SUBMIT = ["gw1.rig", "job1", "0a0b0c0d", "6650a1b2", "ab" * 100]


def test_valid_submit():
    assert valid_submit(SUBMIT, 4)
    assert not valid_submit(SUBMIT, 3)
    assert not valid_submit([*SUBMIT[:4], "zz"], 4)
    assert not valid_submit([*SUBMIT[:3], "6650a1b", SUBMIT[4]], 4)
    assert not valid_submit(SUBMIT[:4], 4)
    # The largest V4 cert passes, and its submit line fits the pool's 128 KiB limit.
    largest = [f"{'p' * 90}.{'w' * 64}", *SUBMIT[1:4], "ab" * 63_201]
    assert valid_submit(largest, 4)
    assert len(encode_line({"id": 2**32, "method": "mining.submit", "params": largest})) < 2**17
    assert not valid_submit([*SUBMIT[:4], "ab" * 63_202], 4)


def test_share_difficulty():
    assert share_difficulty(POOL_DIFF_MAX_BITS) == 1
    assert share_difficulty(0x1A00FFFF) == 256
    assert share_difficulty("junk") == 0
    assert share_difficulty(0) == 0
