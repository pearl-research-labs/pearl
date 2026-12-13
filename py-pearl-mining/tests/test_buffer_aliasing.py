"""CPU B bindings refuse an output buffer that overlaps another buffer of the same call."""

from array import array

import numpy as np
import pearl_mining
import pytest

R = pearl_mining.CPU_B_RANK
KEY = bytes(range(32))
ONE_BF16 = 0x3F80


def _lines(side, factor, count):
    out = array("B", bytes(count * R))
    pearl_mining.cpu_b_noise_lines(KEY, side, factor, out, 1)
    return out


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
        pearl_mining.cpu_b_prepare_rows(
            np.ones(n * k, np.int8),
            np.full(n * k // 8, 0x3C00, np.uint16),
            np.full(n, ONE_BF16, np.uint16),
            np.full(n, 0x3A00, np.uint16),
            np.full(n, 0x4300, np.uint16),
            _lines(1, 0, n),
            _lines(0, 1, k),
            _lines(1, 1, k),
            window_bits=26,
            strip_g=0.08,
            strip_g_small_rms=0.1,
            b_prime=mid.view(np.uint8)[: n * k],
            mid=mid,
            threads=1,
        )


def test_subtree_roots_refuse_roots_inside_data():
    data = np.zeros(1024, dtype=np.uint8)
    with pytest.raises(ValueError, match="roots overlaps data"):
        pearl_mining.cpu_b_subtree_roots(KEY, data, 0, 256, 4, data[:32], 1)
