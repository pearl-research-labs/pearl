"""Background CPU B-side preparation service and memfd-backed shared host tensors."""

import atexit
import contextlib
import math
import mmap
import multiprocessing
import os
import queue
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.multiprocessing as mp
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.protocol import Device
from miner_utils import get_logger
from pearl_gateway.comm.dataclasses import STATE_WINDOW_DEPTH, MiningJob

from ..mining.lottery import JOB_B_TENSORS, job_b_tensors
from ..settings import parse_cpu_list, runtime_settings

if TYPE_CHECKING:
    from ..layer_state import LayerState
    from .cpu_compute import CpuBContext, RowScales

_LOGGER = get_logger(__name__)
_POLL_S = 0.01
# How often a worker waiting for the staging checks that its holder still mines.
_DISABLED_POLL_S = 0.1
_CLOSE_TIMEOUT_S = 10.0
_HELPER_ENV = {"THP_MEM_ALLOC_ENABLE": "1"}
_NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")
_PCI_DEVICES = Path("/sys/bus/pci/devices")
_SLOTS = 3

# ---------------------------------------------------------------------------
# memfd-backed shared host tensors (avoids /dev/shm tmpfs limits)
# ---------------------------------------------------------------------------

_SHARED_ATTR = "_pearl_shared_region"


def _memfd_create(name: str) -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, os.MFD_CLOEXEC)
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    libc.memfd_create.restype = ctypes.c_int
    fd = libc.memfd_create(name.encode(), 1)  # MFD_CLOEXEC
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"memfd_create: {os.strerror(error)}")
    return fd


class _Region:
    def __init__(self, fd: int, nbytes: int) -> None:
        self.fd = fd
        self.nbytes = nbytes

    def __del__(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self.fd)


@dataclass(frozen=True)
class SharedHandle:
    pid: int
    fd: int
    nbytes: int
    dtype: torch.dtype
    shape: tuple[int, ...]


def _map_memfd(fd: int, nbytes: int, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
    mapping = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    return torch.frombuffer(mapping, dtype=torch.uint8, count=nbytes).view(dtype).view(shape)


def _unlinked_file(directory: str, nbytes: int) -> int | None:
    """An unnamed file of ``nbytes`` in ``directory`` with its blocks reserved (it is gone
    when its last descriptor and mapping close), or None when the directory cannot hold it."""
    fd = None
    try:
        os.makedirs(directory, exist_ok=True)
        try:
            fd = os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
        except OSError:  # a filesystem without O_TMPFILE
            fd, path = tempfile.mkstemp(prefix="pearl-host-planes-", dir=directory)
            os.unlink(path)
        os.posix_fallocate(fd, 0, nbytes)
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        _LOGGER.warning(
            f"host planes cannot be kept in {directory} ({exc}); keeping them in memory"
        )
        return None
    return fd


def shared_empty(
    shape: tuple[int, ...] | torch.Size, dtype: torch.dtype, *, directory: str | None = None
) -> torch.Tensor:
    """A host tensor another process can map (:func:`shared_handle`, :func:`attach`).

    It is anonymous memory unless ``directory`` is given; then it maps an unnamed file
    there, so its pages are file-backed: the kernel writes them out and may drop them under
    memory pressure, and a later read faults them back from the disk."""
    shape = tuple(int(dim) for dim in shape)
    nbytes = torch.empty(0, dtype=dtype).element_size()
    for dim in shape:
        nbytes *= dim
    if nbytes <= 0:
        raise ValueError(f"a shared host tensor needs a nonempty shape, got {shape}")
    fd = _unlinked_file(directory, nbytes) if directory else None
    if fd is None:
        fd = _memfd_create("pearl-host-tensor")
        os.ftruncate(fd, nbytes)
    region = _Region(fd, nbytes)
    tensor = _map_memfd(fd, nbytes, dtype, shape)
    setattr(tensor, _SHARED_ATTR, region)
    return tensor


def shared_copy(source: torch.Tensor, *, directory: str | None = None) -> torch.Tensor:
    tensor = shared_empty(source.shape, source.dtype, directory=directory)
    tensor.copy_(source)
    return tensor


def shared_handle(tensor: torch.Tensor) -> SharedHandle | None:
    region = getattr(tensor, _SHARED_ATTR, None)
    if region is None:
        return None
    return SharedHandle(os.getpid(), region.fd, region.nbytes, tensor.dtype, tuple(tensor.shape))


def attach(handle: SharedHandle) -> torch.Tensor:
    fd = os.open(f"/proc/{handle.pid}/fd/{handle.fd}", os.O_RDWR | os.O_CLOEXEC)
    try:
        return _map_memfd(fd, handle.nbytes, handle.dtype, handle.shape)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# CPU topology & helper process
# ---------------------------------------------------------------------------


def gpu_local_cpus(device: torch.device) -> tuple[int, ...]:
    """Return ``device``'s share of its NUMA-local CPUs for PEARL_CPU_B_PREPARE_CPUS=auto."""
    props = torch.cuda.get_device_properties(device)
    address = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    try:
        peers = sorted(entry.name for entry in _NVIDIA_GPUS.iterdir())
        local = {gpu: (_PCI_DEVICES / gpu / "local_cpulist").read_text().strip() for gpu in peers}
    except OSError as exc:
        raise RuntimeError(
            f"PEARL_CPU_B_PREPARE_CPUS=auto: cannot read GPU topology: {exc}"
        ) from exc
    if address not in local:
        raise RuntimeError(
            f"PEARL_CPU_B_PREPARE_CPUS=auto: {device} ({address}) is not under {_NVIDIA_GPUS}"
        )
    node = [gpu for gpu in peers if local[gpu] == local[address]]
    cpus = parse_cpu_list(local[address])
    index = node.index(address)
    share = cpus[index * len(cpus) // len(node) : (index + 1) * len(cpus) // len(node)]
    permitted = set(os.sched_getaffinity(0))
    share = tuple(cpu for cpu in share if cpu in permitted)
    if not share:
        raise RuntimeError(
            f"PEARL_CPU_B_PREPARE_CPUS=auto: none of {address}'s local CPUs "
            f"({local[address]}, share {index + 1} of {len(node)}) is in this process's affinity"
        )
    return share


@contextmanager
def _environ(updates: dict[str, str]) -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name)
            else:
                os.environ[name] = value


@contextmanager
def _children_allowed() -> Iterator[None]:
    """Allow vLLM's daemonic multiproc workers to spawn the daemonic CPU B helper."""
    config = multiprocessing.current_process()._config
    daemon = config.pop("daemon", None)
    try:
        yield
    finally:
        if daemon is not None:
            config["daemon"] = daemon


class PreparationProcessError(RuntimeError):
    pass


def _check_cuda(status: object) -> None:
    if status != torch.cuda.cudart().cudaError.success:
        raise PreparationProcessError(f"CUDA host registration of a result slot failed: {status}")


def _pinned_shared(nbytes: int) -> torch.Tensor:
    buffer = shared_empty((nbytes,), torch.uint8)
    _check_cuda(torch.cuda.cudart().cudaHostRegister(buffer.data_ptr(), nbytes, 0))
    return buffer


def _unpin(buffer: torch.Tensor) -> None:
    _check_cuda(torch.cuda.cudart().cudaHostUnregister(buffer.data_ptr()))


def _shared(tensor: torch.Tensor) -> SharedHandle | torch.Tensor:
    handle = shared_handle(tensor)
    return handle if handle is not None else tensor.share_memory_()


def _attached(shared: SharedHandle | torch.Tensor) -> torch.Tensor:
    return attach(shared) if isinstance(shared, SharedHandle) else shared


# Everything a prepared B uploads to the GPU travels in its pinned result slot, packed in
# ``job_b_tensors`` order at ``_SLOT_ALIGN``-aligned offsets (the B proof's few small fields
# travel by queue).
_SLOT_ALIGN = 256
_SlotLayout = tuple[tuple[str, int, tuple[int, ...], torch.dtype], ...]


def _slot_layout(n: int, k: int) -> _SlotLayout:
    """Where each of ``JOB_B_TENSORS`` of an ``n x k`` layer's prepared B lies in its slot."""
    layout, offset = [], 0
    for name, (shape, dtype) in job_b_tensors(n, k).items():
        layout.append((name, offset, shape, dtype))
        nbytes = math.prod(shape) * dtype.itemsize
        offset += -(-nbytes // _SLOT_ALIGN) * _SLOT_ALIGN
    return tuple(layout)


def slot_bytes(n: int, k: int) -> int:
    _, offset, shape, dtype = _slot_layout(n, k)[-1]
    return offset + math.prod(shape) * dtype.itemsize


def _slot_views(slot: torch.Tensor, n: int, k: int) -> dict[str, torch.Tensor]:
    """The prepared-B tensors packed in ``slot`` (views, valid while the slot is not reused)."""
    views = {}
    for name, offset, shape, dtype in _slot_layout(n, k):
        size = math.prod(shape) * dtype.itemsize
        views[name] = slot[offset : offset + size].view(dtype).view(shape)
    return views


def _pack(slot: torch.Tensor, prepared: "CpuBContext") -> None:
    n, k = prepared.b_prime.shape
    for name, view in _slot_views(slot, n, k).items():
        view.copy_(getattr(prepared, name))


@dataclass(frozen=True)
class _LayerTask:
    """One preparation of served layer ``layer`` into result slot ``slot``."""

    layer: int
    job: MiningJob
    device: Device
    slot: int


@dataclass(frozen=True)
class _TransientTask:
    """One load-time preparation of planes the helper does not serve: they are attached for
    this task only and its prepared B is packed into ``out``."""

    codes: SharedHandle
    scales: SharedHandle
    experts: int
    out: SharedHandle | torch.Tensor
    job: MiningJob
    device: Device
    retain: bool


def _run_task(
    task: _LayerTask | _TransientTask,
    layers: list[tuple[torch.Tensor, torch.Tensor, int]],
    slots: list[torch.Tensor],
    row_scales: "dict[int, RowScales]",
    cancelled: Callable[[], bool],
) -> tuple[str | None, dict[str, object] | None]:
    """Prepare ``task`` into its slot; the ``(error, prepared B)`` the parent receives. A
    transient task's buffers are mapped only within this call, so the parent's free releases
    them as soon as it returns."""
    from .cpu_compute import prepare_b_cpu, without_b_proof

    layer = None  # a transient task's planes and row scales are not kept
    try:
        if isinstance(task, _TransientTask):
            experts, retain = task.experts, task.retain
            codes, scales, out = (_attached(h) for h in (task.codes, task.scales, task.out))
        else:
            layer = task.layer
            (codes, scales, experts), out, retain = layers[layer], slots[task.slot], False
        result = prepare_b_cpu(
            codes,
            scales,
            task.job,
            device=task.device,
            experts=experts,
            cancelled=cancelled,
            row_scales=None if layer is None else row_scales.get(layer),
            retain=retain,
        )
    except Exception as exc:
        return repr(exc), None
    if result is None:
        return None, None
    prepared, scales_of_rows = result
    if layer is not None:
        row_scales[layer] = scales_of_rows
    _pack(out, prepared)
    return None, without_b_proof(prepared) | dict.fromkeys(JOB_B_TENSORS)


def _serve(
    layers: list[tuple[SharedHandle | torch.Tensor, SharedHandle | torch.Tensor, int]],
    slots: list[SharedHandle | torch.Tensor],
    threads: int,
    cpus: tuple[int, ...],
    tasks: "mp.SimpleQueue",
    results: "mp.Queue",
    cancel: "mp.Event",
    ready: "mp.Event",
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if cpus:
        # Before the first parallel region: the intra-op pool and the native
        # kernels' pool inherit it.
        os.sched_setaffinity(0, cpus)
    torch.set_num_threads(threads)
    planes = [(_attached(codes), _attached(scales), experts) for codes, scales, experts in layers]
    out_slots = [_attached(slot) for slot in slots]
    row_scales: dict[int, RowScales] = {}
    ready.set()
    while (task := tasks.get()) is not None:
        results.put(_run_task(task, planes, out_slots, row_scales, cancel.is_set))


class ProcessPreparer:
    """Helper subprocess preparing layers one at a time into pinned shared DMA slots."""

    def __init__(
        self,
        states: "Sequence[LayerState]",
        *,
        threads: int,
        cpus: Sequence[int] = (),
        slots: int = _SLOTS,
    ) -> None:
        if threads < 1:
            raise ValueError("the preparation process needs a thread")
        if states and slots < 1:
            raise ValueError("the preparation process needs a result slot to serve layers")
        self._states = tuple(states)
        self._planes = tuple((state.weight_cpu, state.weight_scale_cpu) for state in self._states)
        if any(codes is None for codes, _ in self._planes):
            raise ValueError("the preparation process serves layers that keep host planes")
        size = max((slot_bytes(*codes.shape) for codes, _ in self._planes), default=0)
        self.slot_bytes = size
        self._slots = [_pinned_shared(size) for _ in range(slots)]
        self._pinned = list(self._slots)
        context = mp.get_context("spawn")
        self._tasks = context.SimpleQueue()
        self._results = context.Queue()
        self._cancel = context.Event()
        ready = context.Event()
        self._process = context.Process(
            target=_serve,
            args=(
                [
                    (_shared(codes), _shared(scales), state.experts)
                    for (codes, scales), state in zip(self._planes, self._states, strict=True)
                ],
                [_shared(slot) for slot in self._slots],
                threads,
                tuple(cpus),
                self._tasks,
                self._results,
                self._cancel,
                ready,
            ),
            name="cpu-b-prepare",
            daemon=True,
        )
        with _environ(_HELPER_ENV), _children_allowed():
            self._process.start()
        while not ready.wait(_POLL_S):
            if not self._process.is_alive():
                raise PreparationProcessError(
                    f"the preparation process exited with code {self._process.exitcode}"
                )

    @property
    def slots(self) -> int:
        return len(self._slots)

    def slot(self, index: int) -> torch.Tensor:
        """The pinned host slot ``index``: a result's packed tensors (:func:`_slot_views`)."""
        return self._slots[index]

    def prepare(
        self, layer: int, job: MiningJob, device: Device, slot: int, cancelled: Callable[[], bool]
    ) -> "CpuBContext | None":
        from .cpu_compute import with_b_proof

        detached = self._run(_LayerTask(layer, job, device, slot), cancelled)
        if detached is None:
            return None
        codes, scales = self._planes[layer]
        detached.update(_slot_views(self._slots[slot], *codes.shape))
        return with_b_proof(detached, codes, scales)

    def prepare_transient(
        self,
        codes: SharedHandle,
        scales: SharedHandle,
        out: SharedHandle | torch.Tensor,
        *,
        experts: int,
        job: MiningJob,
        device: Device,
        retain: bool,
    ) -> "dict[str, object] | None":
        """Prepare planes this helper does not serve; the prepared B without the tensors
        packed into ``out``, or None."""
        task = _TransientTask(codes, scales, experts, out, job, device, retain)
        return self._run(task, lambda: False)

    def _run(
        self, task: _LayerTask | _TransientTask, cancelled: Callable[[], bool]
    ) -> "dict[str, object] | None":
        self._cancel.clear()
        self._tasks.put(task)
        while True:
            try:
                error, detached = self._results.get(timeout=_POLL_S)
            except queue.Empty:
                if not self._process.is_alive():
                    raise PreparationProcessError(
                        f"the preparation process exited with code {self._process.exitcode}"
                    ) from None
                if cancelled():
                    self._cancel.set()
                continue
            if error is not None:
                raise PreparationProcessError(error)
            return detached

    def close(self, unregister: bool = True) -> None:
        if self._process.is_alive():
            self._cancel.set()
            self._tasks.put(None)
            self._process.join(_CLOSE_TIMEOUT_S)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join()
        while unregister and self._pinned:
            _unpin(self._pinned.pop())


def staging_bytes(states: "Sequence[LayerState]") -> int:
    """Device bytes of the upload staging a :class:`CpuBService` over ``states`` holds: one
    result slot, the size of the largest served layer's. Zero when none keeps host planes."""
    served = [state for state in states if state.mineable and state.has_host_planes]
    return max((slot_bytes(state.n, state.k) for state in served), default=0)


@dataclass
class CpuPrepared:
    """A prepared B taken for publication. Its tensors lie in the service's device staging:
    publishing them is device-to-device copies on the caller's stream."""

    prepared: "CpuBContext"
    _service: "CpuBService"

    def uploaded(self, event: torch.cuda.Event) -> None:
        """The copies out of the staging are enqueued; ``event`` follows the last one."""
        self._service._release(event)


def b_key_depth(ancestor: bytes, job: MiningJob) -> int | None:
    window = [bytes(header) for header in job.ancestor_headers[:STATE_WINDOW_DEPTH]]
    return window.index(bytes(ancestor)) if bytes(ancestor) in window else None


class CpuBService:
    """Prepares each layer's next B side off-GPU ahead of ancestor expiration.

    A result reaches the device off the serving path: the worker thread uploads its pinned
    host slot into one device staging on a stream of its own, and only then offers it
    (:meth:`take`). Publication on the serving stream is therefore device-to-device copies
    (a fraction of a millisecond for a stacked MoE B) instead of the host upload (tens of
    milliseconds) ahead of a serving step. The staging holds one result, so layers are
    offered one at a time; the helper prepares the next one meanwhile.
    """

    def __init__(
        self,
        states: "Sequence[LayerState]",
        manager: AsyncLoopManager,
        *,
        threads: int,
        cpus: Sequence[int] = (),
        replace_lead: int = 1,
    ) -> None:
        if not 1 <= replace_lead < STATE_WINDOW_DEPTH:
            raise ValueError(
                f"replace_lead must be 1..{STATE_WINDOW_DEPTH - 1} tip changes, got {replace_lead}"
            )
        self._states = tuple(states)
        self._index = {id(state): layer for layer, state in enumerate(self._states)}
        self._manager = manager
        self._replace_lead = replace_lead
        # One host slot: the worker returns it (upload finished) before the next prepare.
        self._preparer = ProcessPreparer(self._states, threads=threads, cpus=cpus, slots=1)
        self._device = self._states[0].weight.device
        # Allocated before the worker starts: a device that cannot hold it leaves B on
        # inline GPU preparation (start_cpu_b_service's caller), not a half-started service.
        try:
            self._staging = torch.empty(
                self._preparer.slot_bytes, dtype=torch.uint8, device=self._device
            )
            self._stream = torch.cuda.Stream(self._device)
        except BaseException:
            self._preparer.close()
            raise
        self._cond = threading.Condition()
        self._job: MiningJob | None = None
        self._next_layer = 0
        # The layer whose result the staging holds or is being uploaded into, until its
        # publication's copies are enqueued (``_release``) or it is dropped.
        self._staged: int | None = None
        self._ready: dict[int, CpuBContext] = {}
        self._free = list(range(self._preparer.slots))
        # Follows the last copy out of the staging: waited for before its next upload.
        self._pending: torch.cuda.Event | None = None
        self._taken = False
        self._pass_started = 0.0
        self._pass_prepared = 0
        self._pass_taken = 0
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="cpu-b-prepare", daemon=True)
        self._worker.start()
        manager.register_mining_job_changed_callback(self._job_changed)
        self._job_changed()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._worker.join(_CLOSE_TIMEOUT_S)
        with self._cond:
            drained = self._cond.wait_for(lambda: not self._taken, _CLOSE_TIMEOUT_S)
            pending = self._pending
        if pending is not None:
            pending.synchronize()
        if not drained:
            _LOGGER.warning("CPU B: a publication is still outstanding; its staging is kept")
        self._preparer.close(unregister=not self._worker.is_alive())

    def any_waiting(self) -> bool:
        with self._cond:
            return bool(self._ready)

    def waiting(self, state: "LayerState") -> bool:
        layer = self._index.get(id(state))
        with self._cond:
            return layer in self._ready

    def take(
        self, state: "LayerState", job: MiningJob, current: bytes | None
    ) -> CpuPrepared | None:
        layer = self._index.get(id(state))
        if layer is None:
            return None
        with self._cond:
            prepared = self._ready.pop(layer, None)
            if prepared is None:
                return None
            depth = b_key_depth(prepared.b_proof.ancestor_header, job)
            current_depth = None if current is None else b_key_depth(current, job)
            if depth is None or (current_depth is not None and current_depth <= depth):
                self._staged = None
                self._cond.notify_all()
                return None
            self._taken = True
            self._pass_taken += 1
            if self._pass_taken == self._pass_prepared and self._next_layer >= len(self._states):
                _LOGGER.info(
                    f"CPU B: {self._pass_taken} layer(s) mine on B prepared for the job's parent, "
                    f"{time.monotonic() - self._pass_started:.2f}s after the job change"
                )
        return CpuPrepared(prepared, self)

    def discard(self) -> None:
        with self._cond:
            if self._ready:
                self._ready.clear()
                self._staged = None
            self._cond.notify_all()

    def _release(self, event: torch.cuda.Event) -> None:
        with self._cond:
            self._taken = False
            self._pending = event
            self._staged = None
            self._cond.notify_all()

    def _job_changed(self) -> None:
        job = self._manager.get_mining_job()
        if job is None:
            return
        with self._cond:
            if self._pass_prepared:
                _LOGGER.info(
                    f"CPU B: {self._pass_prepared} layer(s) prepared and {self._pass_taken} "
                    "taken for the previous parent before this job change"
                )
            self._job = job
            self._next_layer = 0
            self._pass_started = time.monotonic()
            self._pass_prepared = 0
            self._pass_taken = 0
            for layer in [
                layer
                for layer, prepared in self._ready.items()
                if b_key_depth(prepared.b_proof.ancestor_header, job) is None
            ]:
                del self._ready[layer]
                self._staged = None
            self._cond.notify_all()

    def _needs(self, layer: int, job: MiningJob) -> bool:
        prepared = self._ready.get(layer)
        if prepared is not None and b_key_depth(prepared.b_proof.ancestor_header, job) == 0:
            return False
        state = self._states[layer]
        if not state.mineable:
            return False
        with state.lock:
            ctx = state.job_ctx
        if ctx is None:
            return True
        depth = b_key_depth(ctx.b_proof.ancestor_header, job)
        return depth is None or (depth > 0 and STATE_WINDOW_DEPTH - depth <= self._replace_lead)

    def _stage(
        self, prepared: "CpuBContext", slot: int, job: MiningJob, pending: torch.cuda.Event | None
    ) -> "CpuBContext | None":
        """Upload ``prepared``'s host slot into the staging, on this thread's own stream,
        and return it over the staged tensors; None when the service closed or ``job`` was
        superseded first. On return every byte is on the device and nothing still reads
        the host slot.

        The upload holds a mining producer slot: a CUDA graph capture forbids CUDA calls
        from every thread, so it closes admission and waits for the producers to leave.
        """
        from ..mining.gate import gpu_mining_producer

        n, k = prepared.b_prime.shape
        nbytes = slot_bytes(n, k)
        while True:
            with gpu_mining_producer() as admitted:
                if admitted:
                    if pending is not None:
                        pending.synchronize()
                    torch.cuda.set_device(self._device)
                    try:
                        with torch.cuda.stream(self._stream):
                            self._staging[:nbytes].copy_(
                                self._preparer.slot(slot)[:nbytes], non_blocking=True
                            )
                    finally:
                        self._stream.synchronize()
                    return replace(prepared, **_slot_views(self._staging, n, k))
            with self._cond:
                if self._cond.wait_for(lambda: self._closed or self._superseded(job), _POLL_S):
                    return None

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: (
                        self._closed
                        or (
                            self._job is not None
                            and self._next_layer < len(self._states)
                            and bool(self._free)
                        )
                    )
                )
                if self._closed:
                    return
                job = self._job
                assert job is not None
                layer = self._next_layer
                self._next_layer += 1
                if not self._needs(layer, job):
                    self._cond.notify_all()
                    continue
                slot = self._free.pop()
            state = self._states[layer]
            prepared = staged = None
            reserved = False
            try:
                prepared = self._preparer.prepare(
                    layer, job, state.committed_device, slot, partial(self._superseded, job)
                )
                if prepared is not None:
                    reserved, pending = self._reserve_staging(layer, job)
                    if reserved:
                        staged = self._stage(prepared, slot, job, pending)
            except Exception as exc:
                _LOGGER.error(f"{state.layer_name}: CPU B preparation failed: {exc!r}")
            with self._cond:
                # The upload finished (or never started): nothing reads the host slot.
                self._free.append(slot)
                if staged is None or self._superseded(job) or not state.mineable:
                    if reserved:
                        self._staged = None
                else:
                    self._ready[layer] = staged
                    self._pass_prepared += 1
                    if self._next_layer >= len(self._states):
                        _LOGGER.info(
                            f"CPU B: prepared {self._pass_prepared} layer(s) for the job's "
                            f"parent in {time.monotonic() - self._pass_started:.2f}s"
                        )
                self._cond.notify_all()
            del prepared, staged

    def _reserve_staging(self, layer: int, job: MiningJob) -> tuple[bool, torch.cuda.Event | None]:
        """Wait until the staging is free (its last result published or dropped) and claim
        it for ``layer``: whether it was claimed (not when the service closed or ``job`` was
        superseded meanwhile), and the event following the last copies out of it, which the
        upload waits for."""
        with self._cond:
            while not self._cond.wait_for(
                lambda: self._closed or self._superseded(job) or self._staged is None,
                _DISABLED_POLL_S,
            ):
                self._drop_disabled()
            if self._closed or self._superseded(job) or not self._states[layer].mineable:
                return False, None
            self._staged = layer
            pending, self._pending = self._pending, None
        return True, pending

    def _drop_disabled(self) -> None:
        """Free the staging when the layer it is offered to stopped mining (a failed forward
        or completion disables a layer at any time): the serving paths skip that layer, so
        nobody would take its result and every later layer would wait behind it. Caller
        holds ``_cond``."""
        layer = self._staged
        if layer is None or layer not in self._ready or self._states[layer].mineable:
            return
        del self._ready[layer]
        self._staged = None
        _LOGGER.warning(
            f"{self._states[layer].layer_name}: mining is disabled; dropped its prepared B"
        )
        self._cond.notify_all()

    def _superseded(self, job: MiningJob) -> bool:
        latest = self._job
        return self._closed or (
            latest is not None and b_key_depth(job.parent_header, latest) is None
        )


_service: CpuBService | None = None


class LoadTimePreparer:
    """CPU B preparation at model load (``MINER_PIN_MINING_JOB``): each mined layer's planes are
    copied D2H into a transient pinned shared buffer, prepared synchronously by the CPU B helper
    process, and returned in a pinned result slot. Both buffers are reused (grown on demand)
    across layers and freed by :meth:`close`, so a layer keeps no host copy of its planes."""

    def __init__(self, threads: int, cpus: Sequence[int]):
        self._preparer = ProcessPreparer((), threads=threads, cpus=cpus, slots=0)
        self._codes: torch.Tensor | None = None
        self._scales: torch.Tensor | None = None
        self._out: torch.Tensor | None = None
        self.peak_bytes = 0
        self.prepared = 0
        self.seconds = 0.0

    @staticmethod
    def _grow(buffer: torch.Tensor | None, nbytes: int) -> torch.Tensor:
        if buffer is not None and buffer.numel() >= nbytes:
            return buffer
        if buffer is not None:
            _unpin(buffer)
        return _pinned_shared(nbytes)

    @staticmethod
    def _handle(buffer: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...]) -> SharedHandle:
        whole = shared_handle(buffer)
        assert whole is not None
        nbytes = math.prod(shape) * dtype.itemsize
        return SharedHandle(whole.pid, whole.fd, nbytes, dtype, shape)

    def prepare(self, state: "LayerState", job: MiningJob) -> "CpuBContext | None":
        from .cpu_compute import with_b_proof

        started = time.monotonic()
        n, k = state.n, state.k
        codes_bytes, scales_bytes = n * k, n * (k // 8) * 2
        self._codes = self._grow(self._codes, codes_bytes)
        self._scales = self._grow(self._scales, scales_bytes)
        self._out = self._grow(self._out, slot_bytes(n, k))
        self.peak_bytes = max(
            self.peak_bytes, self._codes.numel() + self._scales.numel() + self._out.numel()
        )
        codes = self._codes[:codes_bytes].view(torch.int8).view(n, k)
        scales = self._scales[:scales_bytes].view(torch.bfloat16).view(n, k // 8)
        codes.copy_(state.weight, non_blocking=True)
        scales.copy_(state.weight_scale, non_blocking=True)
        torch.cuda.current_stream(state.weight.device).synchronize()
        detached = self._preparer.prepare_transient(
            self._handle(self._codes, torch.int8, (n, k)),
            self._handle(self._scales, torch.bfloat16, (n, k // 8)),
            _shared(self._out),
            experts=state.experts,
            job=job,
            device=state.committed_device,
            retain=not state.has_host_planes,
        )
        if detached is None:
            return None
        detached.update(_slot_views(self._out, n, k))
        self.prepared += 1
        self.seconds += time.monotonic() - started
        if state.has_host_planes:
            return with_b_proof(detached, state.weight_cpu, state.weight_scale_cpu)
        return with_b_proof(detached, None, None, regenerate=state.host_planes)

    def close(self) -> None:
        self._preparer.close()
        for buffer in (self._codes, self._scales, self._out):
            if buffer is not None:
                _unpin(buffer)
        self._codes = self._scales = self._out = None


_load_preparer: LoadTimePreparer | None = None


def configured_cpus(device: torch.device) -> tuple[tuple[int, ...], int]:
    """The CPU B helper's CPUs for ``device`` (empty: unpinned) and its thread count."""
    settings = runtime_settings()
    cpus = (
        gpu_local_cpus(device)
        if settings.cpu_b_prepare_cpus == "auto"
        else _rank_cpus(settings.cpu_b_prepare_cpus)
    )
    return cpus, settings.cpu_b_prepare_threads


def prepare_at_load(state: "LayerState", job: MiningJob) -> "CpuBContext | None":
    """Synchronously prepare ``state``'s B for ``job`` on the CPU at load time. The returned
    context's uploads view a pinned slot that the next call reuses: publish it first."""
    global _load_preparer
    if _load_preparer is None:
        cpus, threads = configured_cpus(state.weight.device)
        _load_preparer = LoadTimePreparer(threads, cpus)
        # A model load that raises before the CPU B service starts still stops the helper.
        atexit.register(finish_load_time_preparation)
    return _load_preparer.prepare(state, job)


def finish_load_time_preparation() -> None:
    """Stop the load-time helper and free its transient pinned buffers."""
    global _load_preparer
    preparer, _load_preparer = _load_preparer, None
    if preparer is None:
        return
    preparer.close()
    _LOGGER.info(
        f"CPU B: prepared {preparer.prepared} layer(s) at load in {preparer.seconds:.1f}s "
        f"(peak transient pinned host buffers {preparer.peak_bytes / 2**30:.2f} GiB, freed)"
    )


def _rank_cpus(cpus: Sequence[int]) -> tuple[int, ...]:
    cpus = tuple(cpus)
    if not cpus or not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return cpus
    world, rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
    share = len(cpus) // world
    if world <= 1 or share < 1:
        return cpus
    return cpus[rank * share : (rank + 1) * share]


def start_cpu_b_service(manager: AsyncLoopManager) -> None:
    global _service
    from ..layer_state import all_states
    from .cpu_compute import ARITHMETIC

    finish_load_time_preparation()
    if _service is not None:
        return
    # Layers without host planes (MINER_PIN_MINING_JOB) prepared their B once at load.
    states = [state for state in all_states() if state.mineable and state.has_host_planes]
    if not states:
        return
    unsupported = {state.committed_device for state in states} - set(ARITHMETIC)
    if unsupported:
        _LOGGER.info(
            f"CPU B preparation has no arithmetic for {sorted(d.name for d in unsupported)}; "
            "B stays on inline GPU preparation."
        )
        return
    settings = runtime_settings()
    cpus, threads = configured_cpus(states[0].weight.device)
    if cpus and threads > len(cpus):
        _LOGGER.warning(
            f"PEARL_CPU_B_PREPARE_THREADS={threads} exceeds the helper's {len(cpus)} CPUs"
        )
    _service = CpuBService(
        states,
        manager,
        threads=threads,
        cpus=cpus,
        replace_lead=settings.cpu_b_replace_lead,
    )
    cpulist = ",".join(str(c) for c in cpus) or "any"
    _LOGGER.info(
        f"CPU B: {len(states)} layers prepare their next B on the CPU "
        f"({threads} threads, CPUs {cpulist}), "
        f"{settings.cpu_b_replace_lead} tip change(s) before ancestor expiration"
    )


def take_cpu_prepared(
    state: "LayerState", job: MiningJob, current: bytes | None
) -> CpuPrepared | None:
    service = _service
    return None if service is None else service.take(state, job, current)


def cpu_prepared_waiting(state: "LayerState") -> bool:
    service = _service
    return service is not None and service.waiting(state)


def any_cpu_prepared_waiting() -> bool:
    service = _service
    return service is not None and service.any_waiting()


def discard_cpu_prepared() -> None:
    if _service is not None:
        _service.discard()


def stop_cpu_b_service() -> None:
    global _service
    finish_load_time_preparation()
    if _service is not None:
        _service.close()
        _service = None
