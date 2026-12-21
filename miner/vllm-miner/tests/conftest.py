import pytest
import torch
from miner_base.settings import MinerSettings


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "no_runtime: the test needs no GPU mining runtime (``async_manager`` is None)"
    )


@pytest.fixture
def miner_settings():
    return MinerSettings(no_gateway=True)


@pytest.fixture(autouse=True)
def cleanup_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


@pytest.fixture(autouse=True)
def no_graph_capture(monkeypatch):
    """Graph-capture detection is process-wide: a test that loads a layer under
    vLLM's default config must not enable mining in CUDA graphs for later tests."""
    from vllm_miner.mining import credit as graph_replay

    monkeypatch.setattr(graph_replay, "_captures_graphs", False)


@pytest.fixture
def gpu_async_manager(miner_settings):
    from vllm_miner.plugin.runtime import delete_state, init_async_manager, try_get_async_manager
    from vllm_miner.settings import set_miner_settings

    init_async_manager(miner_settings)
    am = try_get_async_manager()
    assert am is not None
    am._conf = miner_settings
    set_miner_settings(miner_settings)
    yield am
    delete_state()


@pytest.fixture(autouse=True)
def async_manager(request):
    """The GPU mining runtime; ``None`` under the ``no_runtime`` marker."""
    if request.node.get_closest_marker("no_runtime"):
        yield None
    else:
        yield request.getfixturevalue("gpu_async_manager")
