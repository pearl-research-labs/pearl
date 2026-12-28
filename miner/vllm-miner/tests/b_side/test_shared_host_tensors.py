"""Host tensors the CPU B helper process maps: file-backed in a directory when one is
configured, else anonymous memory."""

import os

import pytest
import torch
from vllm_miner import b_side

pytestmark = pytest.mark.gpu


def test_host_planes_kept_in_a_directory_are_file_backed_and_attachable(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(b_side._LOGGER, "warning", warnings.append)
    source = torch.arange(4096 * 8, dtype=torch.int16).view(4096, 8)
    plane = b_side.shared_copy(source, directory=str(tmp_path / "planes"))
    assert torch.equal(plane, source)
    assert warnings == []
    # The file is unnamed: nothing is left behind when the process ends.
    assert list((tmp_path / "planes").iterdir()) == []
    handle = b_side.shared_handle(plane)
    assert handle is not None
    backing = os.stat(f"/proc/{handle.pid}/fd/{handle.fd}")
    assert backing.st_blocks * 512 >= source.numel() * 2
    # On the directory's filesystem, not the memory fallback (a memfd lives on another).
    assert backing.st_dev == os.stat(tmp_path / "planes").st_dev
    assert torch.equal(b_side.attach(handle), source)


def test_host_planes_fall_back_to_memory_when_the_directory_is_unusable(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    source = torch.arange(64, dtype=torch.int8).view(8, 8)
    plane = b_side.shared_copy(source, directory=str(blocker / "planes"))
    assert torch.equal(plane, source)
    handle = b_side.shared_handle(plane)
    assert os.stat(f"/proc/{handle.pid}/fd/{handle.fd}").st_dev != os.stat(tmp_path).st_dev
    assert torch.equal(b_side.attach(b_side.shared_handle(plane)), source)
