"""B side of a mining job: prepare a layer's noised B' for a job on the GPU or
on the CPU, and re-read the committed rows a proof opens.

Here: the memfd-backed host tensors the CPU B helper process maps (a layer's host planes,
the result slots). memfd, not /dev/shm, avoids the tmpfs size limit."""

import contextlib
import mmap
import os
import tempfile
from dataclasses import dataclass

import torch
from miner_utils import get_logger

_LOGGER = get_logger(__name__)
_SHARED_ATTR = "_pearl_shared_region"


class _Region:
    """Owns a shared tensor's file descriptor: closed with the last tensor referencing it."""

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


def _memfd_create(name: str) -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, os.MFD_CLOEXEC)
    # A CPython built against a glibc without memfd_create lacks os.memfd_create.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.memfd_create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    libc.memfd_create.restype = ctypes.c_int
    fd = libc.memfd_create(name.encode(), 1)  # MFD_CLOEXEC
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"memfd_create: {os.strerror(error)}")
    return fd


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
    region = _Region(fd, nbytes)  # closes fd with the last reference, also if mapping fails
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
