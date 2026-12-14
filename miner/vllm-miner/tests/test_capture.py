"""Tests for graph setup mining guards."""

import vllm_miner.capture as capture
from vllm_miner.capture import graph_setup_no_mining


def _gate_raised() -> bool:
    return capture._process_global_depth > 0


def test_graph_setup_no_mining_context_is_reentrant():
    assert not _gate_raised()
    with graph_setup_no_mining():
        assert _gate_raised()
        with graph_setup_no_mining():
            assert _gate_raised()
        assert _gate_raised()
    assert not _gate_raised()
