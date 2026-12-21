"""A CPU-prepared B reaches the device off the serving path: the service's worker uploads
it into a device staging, and publication copies it out device to device."""

import os
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
from vllm_miner.b_side import cpu_service
from vllm_miner.b_side.cpu_service import CpuBService, _slot_views, slot_bytes, staging_bytes
from vllm_miner.mining.lottery import JOB_B_TENSORS

pytestmark = pytest.mark.gpu

N, K = 256, 1024
PARENT = b"\x01" * 80


@dataclass(frozen=True)
class _Prepared:
    b_proof: object
    f1: torch.Tensor
    f1_hl: torch.Tensor
    f2: torch.Tensor
    e2: torch.Tensor
    alpha_b: torch.Tensor
    beta_b: torch.Tensor
    inv_alpha_b: torch.Tensor
    b_prime: torch.Tensor
    b_peel: torch.Tensor


class _Preparer:
    """Stands in for the helper process: fills the host slot with the layer's byte."""

    def __init__(self, states, *, threads, cpus=(), slots=1):
        self.slot_bytes = slot_bytes(N, K)
        self._slots = [torch.zeros(self.slot_bytes, dtype=torch.uint8).pin_memory()]
        self.prepared = []
        self.closed = False

    @property
    def slots(self):
        return len(self._slots)

    def slot(self, index):
        return self._slots[index]

    def prepare(self, layer, job, device, slot, cancelled):
        self._slots[slot].fill_(layer + 1)
        self.prepared.append(layer)
        proof = SimpleNamespace(ancestor_header=bytes(job.parent_header))
        return _Prepared(b_proof=proof, **_slot_views(self._slots[slot], N, K))

    def close(self, unregister=True):
        self.closed = True


def _job(parent=PARENT, ancestors=()):
    return SimpleNamespace(parent_header=parent, ancestor_headers=[parent, *ancestors])


def _state():
    return SimpleNamespace(
        weight=torch.empty(0, device="cuda"),
        committed_device=None,
        layer_name="layer",
        lock=threading.Lock(),
        job_ctx=None,
        mineable=True,
        has_host_planes=True,
        n=N,
        k=K,
    )


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(cpu_service, "ProcessPreparer", _Preparer)
    states = [_state(), _state()]
    manager = SimpleNamespace(
        job=_job(),
        get_mining_job=lambda: manager.job,
        register_mining_job_changed_callback=lambda callback: None,
    )
    service = CpuBService(states, manager, threads=1)
    yield service, states, manager
    service.close()


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _values(tensor):
    return set(tensor.cpu().view(torch.uint8).unique().tolist())


def _bytes(prepared):
    return set().union(*(_values(getattr(prepared, name)) for name in JOB_B_TENSORS))


def test_staging_is_one_result_slot_of_the_largest_served_layer():
    served, unserved = _state(), _state()
    unserved.has_host_planes = False
    unserved.n = 4 * N
    assert staging_bytes([served, unserved]) == slot_bytes(N, K)
    assert staging_bytes([unserved]) == 0


def test_a_result_is_offered_from_the_device_staging_one_layer_at_a_time(service):
    service, states, manager = service
    _wait(lambda: service.waiting(states[0]))
    # The second layer is prepared meanwhile but waits for the staging.
    _wait(lambda: service._preparer.prepared == [0, 1])
    time.sleep(0.05)
    assert not service.waiting(states[1])

    taken = service.take(states[0], manager.job, None)
    assert taken is not None
    assert all(getattr(taken.prepared, name).is_cuda for name in JOB_B_TENSORS)
    assert _bytes(taken.prepared) == {1}
    # Still the first layer's until its copies are enqueued.
    time.sleep(0.05)
    assert not service.waiting(states[1])
    assert _bytes(taken.prepared) == {1}

    steady = taken.prepared.b_prime.clone()
    event = torch.cuda.Event()
    event.record()
    taken.uploaded(event)
    _wait(lambda: service.waiting(states[1]))
    second = service.take(states[1], manager.job, None)
    assert _bytes(second.prepared) == {2}
    assert _values(steady) == {1}
    second.uploaded(event)


def test_a_dropped_result_frees_the_staging(service):
    service, states, manager = service
    _wait(lambda: service.waiting(states[0]))
    # The layer already holds a B keyed by the same ancestor: the result is not needed.
    assert service.take(states[0], manager.job, PARENT) is None
    _wait(lambda: service.waiting(states[1]))
    # A new parent outside the result's window drops it too.
    manager.job = _job(b"\x02" * 80)
    service._job_changed()
    assert not service.any_waiting()
    _wait(lambda: service.waiting(states[0]))
    taken = service.take(states[0], manager.job, None)
    assert _bytes(taken.prepared) == {1}
    event = torch.cuda.Event()
    event.record()
    taken.uploaded(event)


def test_a_layer_disabled_after_staging_does_not_block_the_next_layer(service):
    service, states, manager = service
    _wait(lambda: service.waiting(states[0]))
    # A failed forward or completion disables the layer: no serving path takes its result.
    states[0].mineable = False
    _wait(lambda: service.waiting(states[1]))
    assert not service.waiting(states[0])
    second = service.take(states[1], manager.job, None)
    assert _bytes(second.prepared) == {2}
    event = torch.cuda.Event()
    event.record()
    second.uploaded(event)
    # A new pass does not prepare the disabled layer again.
    prepared = len(service._preparer.prepared)
    manager.job = _job(b"\x02" * 80)
    service._job_changed()
    _wait(lambda: service.waiting(states[1]))
    assert service._preparer.prepared[prepared:] == [1]


def test_key_uploads_do_not_wait_for_the_stream_and_survive_ring_reuse():
    from vllm_miner.b_side import prepare as job_prep

    device = torch.device("cuda:0")
    rows = job_prep._KEY_ROWS
    count = rows * 2 + 7
    targets = [torch.zeros(32, dtype=torch.uint8, device=device) for _ in range(count)]
    payloads = [(index + 1).to_bytes(32, "little") for index in range(count)]
    torch.cuda.synchronize(device)

    # Keep the stream busy, so every upload enqueued behind this work stays pending.
    busy = torch.randn(12288, 12288, device=device)
    for _ in range(12):
        busy = busy @ busy
        busy = busy / busy.abs().max()
    done = torch.cuda.Event()
    done.record()

    for target, payload in zip(targets[:rows], payloads[:rows], strict=True):
        job_prep._enqueue_bytes(target, job_prep._as_bytes_tensor(payload))
    # One ring of uploads was enqueued without waiting for the work ahead of it.
    assert not done.query()
    # The ring now wraps onto rows whose copies are pending: these uploads wait instead
    # of overwriting a row that has not been read.
    for target, payload in zip(targets[rows:], payloads[rows:], strict=True):
        job_prep._enqueue_bytes(target, job_prep._as_bytes_tensor(payload))
    torch.cuda.synchronize(device)
    assert [bytes(target.cpu().tolist()) for target in targets] == payloads


def test_host_planes_kept_in_a_directory_are_file_backed_and_attachable(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(cpu_service._LOGGER, "warning", warnings.append)
    source = torch.arange(4096 * 8, dtype=torch.int16).view(4096, 8)
    plane = cpu_service.shared_copy(source, directory=str(tmp_path / "planes"))
    assert torch.equal(plane, source)
    assert warnings == []
    # The file is unnamed: nothing is left behind when the process ends.
    assert list((tmp_path / "planes").iterdir()) == []
    handle = cpu_service.shared_handle(plane)
    assert handle is not None
    backing = os.stat(f"/proc/{handle.pid}/fd/{handle.fd}")
    assert backing.st_blocks * 512 >= source.numel() * 2
    # On the directory's filesystem, not the memory fallback (a memfd lives on another).
    assert backing.st_dev == os.stat(tmp_path / "planes").st_dev
    assert torch.equal(cpu_service.attach(handle), source)


def test_host_planes_fall_back_to_memory_when_the_directory_is_unusable(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    source = torch.arange(64, dtype=torch.int8).view(8, 8)
    plane = cpu_service.shared_copy(source, directory=str(blocker / "planes"))
    assert torch.equal(plane, source)
    handle = cpu_service.shared_handle(plane)
    assert os.stat(f"/proc/{handle.pid}/fd/{handle.fd}").st_dev != os.stat(tmp_path).st_dev
    assert torch.equal(cpu_service.attach(cpu_service.shared_handle(plane)), source)
