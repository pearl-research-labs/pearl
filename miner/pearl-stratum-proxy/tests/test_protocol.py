from pearl_stratum_proxy.protocol import POOL_DIFF_MAX_BITS, share_difficulty, valid_submit

SUBMIT = ["gw1.rig", "job1", "0a0b0c0d", "6650a1b2", "ab" * 100]


def test_valid_submit():
    assert valid_submit(SUBMIT, 4)
    assert not valid_submit(SUBMIT, 3)
    assert not valid_submit([*SUBMIT[:4], "zz"], 4)
    assert not valid_submit([*SUBMIT[:3], "6650a1b", SUBMIT[4]], 4)
    assert not valid_submit(SUBMIT[:4], 4)
    # A full submit line must fit the pool's 128 KiB line limit.
    assert valid_submit([*SUBMIT[:4], "ab" * 63_000], 4)
    assert not valid_submit([*SUBMIT[:4], "ab" * 63_001], 4)


def test_share_difficulty():
    assert share_difficulty(POOL_DIFF_MAX_BITS) == 1
    assert share_difficulty(0x1A00FFFF) == 256
    assert share_difficulty("junk") == 0
    assert share_difficulty(0) == 0
