"""CPU B bindings: the buffer contract (bit-exactness is tested in zk-pow and
against the vLLM miner's torch chain)."""

from array import array

import numpy as np
import pearl_mining
import pytest

R = pearl_mining.CPU_B_RANK
KEY = bytes(range(32))
ONE_BF16 = 0x3F80


def lines(side, factor, count, threads=2):
    out = array("B", bytes(count * R))
    pearl_mining.cpu_b_noise_lines(KEY, side, factor, out, threads)
    return out


def test_noise_lines_are_addressed_and_thread_independent():
    f_b = lines(1, 1, 300)
    assert f_b == lines(1, 1, 300, threads=7)
    assert f_b[: 10 * R] == lines(1, 1, 10)
    assert f_b != lines(0, 1, 300)
    assert all(b & 0x7F != 0x7F for b in f_b)


def test_noise_lines_reject_bad_buffers():
    with pytest.raises(ValueError, match="whole lines"):
        pearl_mining.cpu_b_noise_lines(KEY, 1, 1, array("B", bytes(R + 1)), 1)
    with pytest.raises(ValueError, match="writable"):
        pearl_mining.cpu_b_noise_lines(KEY, 1, 1, bytes(R), 1)
    with pytest.raises(ValueError, match="threads"):
        pearl_mining.cpu_b_noise_lines(KEY, 1, 1, array("B", bytes(R)), 0)


def prepare(n, k, threads=2, b_prime=None, mid=None, **override):
    rows = {
        "codes": array("b", [(i * 37) % 255 - 127 for i in range(n * k)]),
        "scales": array("H", [0x3C00] * (n * k // 8)),
        "alpha": array("H", [ONE_BF16] * n),
        "beta": array("H", [0x3A00] * n),
        "l2": array("H", [0x4300] * n),
        "e_b": lines(1, 0, n),
        "f_a": lines(0, 1, k),
        "f_b": lines(1, 1, k),
    }
    rows.update(override)
    if b_prime is None:
        b_prime = array("B", bytes(n * k))
    if mid is None:
        mid = array("H", bytes(2 * n * R))
    pearl_mining.cpu_b_prepare_rows(
        *rows.values(),
        window_bits=26,
        strip_g=0.08,
        strip_g_small_rms=0.1,
        b_prime=b_prime,
        mid=mid,
        threads=threads,
    )
    return b_prime, mid


def test_prepare_rows_fills_both_outputs_independent_of_threads():
    b_prime, mid = prepare(20, 512)
    assert any(b_prime) and any(mid)
    assert (b_prime, mid) == prepare(20, 512, threads=5)


def test_prepare_rows_rejects_bad_shapes():
    with pytest.raises(ValueError, match="multiple of"):
        prepare(4, 128)
    with pytest.raises(ValueError, match="one value per row"):
        prepare(4, 256, beta=array("H", [ONE_BF16] * 3))


def row_norms(codes, scales, k, threads=2):
    n = len(codes) // k
    l2, linf = array("H", bytes(2 * n)), array("H", bytes(2 * n))
    pearl_mining.cpu_b_row_norms(codes, scales, k, l2, linf, threads)
    return l2, linf


def test_row_norms_fill_both_outputs_independent_of_threads():
    codes = array("b", [(i * 37) % 255 - 127 for i in range(30 * 64)])
    scales = array("H", [0x3C00 + i % 50 for i in range(30 * 8)])
    l2, linf = row_norms(codes, scales, 64)
    assert all(l2) and all(linf)
    assert (l2, linf) == row_norms(codes, scales, 64, threads=7)
    assert row_norms(array("b", [1] * 8), array("H", [ONE_BF16]), 8) == (
        array("H", [ONE_BF16]),
        array("H", [ONE_BF16]),
    )


def test_row_norms_reject_bad_buffers():
    with pytest.raises(ValueError, match="multiple of"):
        row_norms(array("b", bytes(12)), array("H", [0, 0]), 6)
    with pytest.raises(ValueError, match="one value per row"):
        pearl_mining.cpu_b_row_norms(
            array("b", bytes(16)), array("H", [0, 0]), 8, array("H", [0, 0]), array("H", [0]), 1
        )
    with pytest.raises(ValueError, match="writable"):
        readonly = memoryview(bytes(2)).cast("H")
        pearl_mining.cpu_b_row_norms(
            array("b", bytes(8)), array("H", [0]), 8, readonly, array("H", [0]), 1
        )
    with pytest.raises(ValueError, match="not finite"):
        row_norms(array("b", [1] * 8), array("H", [0x7F80]), 8)


def subtree_roots(data, first_leaf, chunk_len=256, subtree_leaves=4, threads=2):
    out = array("B", bytes(-(-len(data) // (chunk_len * subtree_leaves)) * 32))
    pearl_mining.cpu_b_subtree_roots(KEY, data, first_leaf, chunk_len, subtree_leaves, out, threads)
    return out


def test_subtree_roots_tile_and_are_thread_independent():
    data = bytes((i * 7) % 251 for i in range(256 * 4 * 5))
    whole = subtree_roots(data, 0)
    assert len({whole[i : i + 32].tobytes() for i in range(0, len(whole), 32)}) == 5
    assert whole == subtree_roots(data, 0, threads=7)
    # A slice starting at a subtree gives that slice's nodes of the same tree.
    assert subtree_roots(data[256 * 8 :], 8) == whole[64:]
    # The leaf position is hashed: the same bytes elsewhere are other nodes.
    assert subtree_roots(data[: 256 * 4], 4) != whole[:32]


def test_subtree_roots_reject_bad_arguments():
    data = bytes(256 * 8)
    with pytest.raises(ValueError, match="roots holds"):
        pearl_mining.cpu_b_subtree_roots(KEY, data, 0, 256, 4, array("B", bytes(32)), 1)
    with pytest.raises(ValueError, match="does not start"):
        subtree_roots(data, 2)
    with pytest.raises(ValueError, match="whole 256-byte leaves"):
        subtree_roots(data[:300], 0)
    with pytest.raises(ValueError, match="not in"):
        subtree_roots(bytes(100 * 8), 0, chunk_len=100)
    with pytest.raises(ValueError, match="positive"):
        pearl_mining.cpu_b_subtree_roots(KEY, data, 0, 0, 4, array("B", bytes(32)), 1)
    with pytest.raises(ValueError, match="positive"):
        pearl_mining.cpu_b_subtree_roots(KEY, data, 0, 256, 0, array("B", bytes(32)), 1)


# An output buffer that overlaps another buffer of the same call is refused.


def test_row_norms_refuse_one_buffer_for_both_outputs():
    shared = array("H", [0])
    with pytest.raises(ValueError, match="l2 overlaps linf"):
        pearl_mining.cpu_b_row_norms(
            array("b", [1] * 8), array("H", [ONE_BF16]), 8, shared, shared, 1
        )


def test_row_norms_refuse_an_output_overlapping_an_input():
    scales = np.full(2, ONE_BF16, dtype=np.uint16)
    with pytest.raises(ValueError, match="l2 overlaps scales"):
        pearl_mining.cpu_b_row_norms(
            np.ones(16, dtype=np.int8), scales, 8, scales[:1], np.zeros(2, np.uint16), 1
        )


def test_row_norms_accept_adjacent_views_of_one_buffer():
    out = np.zeros(2, dtype=np.uint16)
    pearl_mining.cpu_b_row_norms(
        np.ones(8, dtype=np.int8), np.array([ONE_BF16], np.uint16), 8, out[:1], out[1:], 1
    )
    assert out.tolist() == [ONE_BF16, ONE_BF16]


def test_prepare_rows_refuses_overlapping_outputs():
    n, k = 4, 256
    mid = np.zeros(n * R, dtype=np.uint16)
    with pytest.raises(ValueError, match="b_prime overlaps mid"):
        prepare(n, k, threads=1, b_prime=mid.view(np.uint8)[: n * k], mid=mid)


def test_subtree_roots_refuse_roots_inside_data():
    data = np.zeros(1024, dtype=np.uint8)
    with pytest.raises(ValueError, match="roots overlaps data"):
        pearl_mining.cpu_b_subtree_roots(KEY, data, 0, 256, 4, data[:32], 1)
