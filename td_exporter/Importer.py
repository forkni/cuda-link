# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
Importer — deep consumer-side module for CUDA IPC GPU memory.

Importer.open() is the single entry point. It returns a fully-initialized
Importer ready for get_frame*() calls. Each method returns an ImportResult
typed to the backend (torch.Tensor, np.ndarray, cp.ndarray).

ReceiverSession is the receiver side of the wire protocol: connect, new frame, restart, shutdown,
crash, teardown. The Importer and the .tox Receiver (td_exporter/TDReceiver.py) each have one.

Value objects (moved from cuda_ipc_importer.py, interface unchanged):
    Format          — parsed frame geometry + dtype; from_shm / from_overrides.
    IPCConnection   — live CUDA IPC connection (SHM handle, per-slot ptrs + events).
    TorchBuffers    — per-slot zero-copy torch.Tensor views (built eagerly when
                      torch has CUDA; skipped for a CPU-only torch build).
    CupyBuffers     — per-slot zero-copy CuPy array views (built eagerly).
    NumpyBuffers    — pinned host buffer + D2H streams (built lazily).
"""

from __future__ import annotations

import contextlib
import ctypes
import enum
import logging
import os
import struct
import sys
import time
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Protocol, TypeVar

import Doorbell as _doorbell
import NVTXShim as _nvtx
from ImporterPort import (
    ImportOutcome,
    ImportPolicy,
    ImportResult,
    ImportSpec,
)
from FrameProfile import STATS_LOG_EVERY
from CUDARuntimeTypes import (
    IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
    CudaIpcError,
    FormatMismatchError,
    IncompatiblePeerError,
    IPCEventOpenError,
    ProducerTimeoutError,
    ProtocolError,
)
from SHMProtocol import (
    EMPTY_SLOT_META,
    IPC_HANDLE_SIZE,
    MAX_SLOTS,
    PROTOCOL_MAGIC,
    SAME_PROCESS_MESSAGE,
    AcquireResult,
    DtypeCodec,
    Metadata,
    SHMLayout,
    SlotMeta,
    SlotState,
    acquire_slot,
    is_same_process_sender,
    is_valid_num_slots,
    protocol_mismatch_message,
    read_magic,
    read_num_slots,
    read_sender_pid,
    read_version,
    read_write_idx,
)

if TYPE_CHECKING:
    from cuda_link._wait_backend import WaitBackend

    from ImporterPort import ImporterCudaPort
    from NVMLObserver import NVMLObserver

logger = logging.getLogger(__name__)

# wait_for_doorbell() slice: the longest single doorbell wait before write_idx is polled
# again (same 1 ms as the In TOP's kFrameWaitSliceMs and the .tox Receiver).
_DOORBELL_SLICE_MS = 1

# The process id the same-process check compares with the segment's sender_pid. A module
# attribute so tests that run an Exporter and an Importer in one process on fake CUDA can
# replace it (real CUDA IPC cannot loop back within one process).
_current_pid = os.getpid

# Pre-built NVTX strings eliminate f-string allocation on the hot path.
_NVTX_GET_NAMES: tuple[str, ...] = _nvtx.slot_names("cudalink.importer.get_frame.slot")
_NVTX_NUMPY_NAMES: tuple[str, ...] = _nvtx.slot_names("cudalink.importer.get_frame_numpy.slot")
_NVTX_CUPY_NAMES: tuple[str, ...] = _nvtx.slot_names("cudalink.importer.get_frame_cupy.slot")


# Windows timer-resolution helper — reduces time.sleep floor from ~15ms to ~1ms.
# timeBeginPeriod/timeEndPeriod return their status directly (TIMERR_NOERROR=0,
# TIMERR_NOCANDO=97); they do NOT use GetLastError, so use_last_error is omitted.
_TIMERR_NOCANDO = 97  # mmsystem.h TIMERR_NOCANDO — period granularity unsupported
if sys.platform == "win32" and sys.version_info < (3, 11):
    # CPython 3.11+ uses a high-resolution waitable timer on Windows (100 ns class),
    # so timeBeginPeriod is unnecessary and the syscall pair would be wasted work.
    # On 3.10 and earlier, timeBeginPeriod(1) reduces time.sleep()'s floor from ~15 ms
    # to ~1 ms — see cpython/issues/89592 and What's New in Python 3.11.
    try:
        _winmm = ctypes.WinDLL("winmm")
        _winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
        _winmm.timeBeginPeriod.restype = ctypes.c_uint
        _winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
        _winmm.timeEndPeriod.restype = ctypes.c_uint
    except OSError:
        _winmm = None
else:
    _winmm = None


class _HighResTimer:
    """Context manager: request 1ms timer resolution on Windows; no-op elsewhere."""

    __slots__ = ("_active",)

    def __enter__(self) -> _HighResTimer:
        self._active = _winmm is not None
        if self._active:
            r = _winmm.timeBeginPeriod(1)
            if r != 0:
                logger.debug(
                    "timeBeginPeriod(1) returned %d (TIMERR_NOCANDO=%d); "
                    "high-resolution timer unavailable — sleep floor stays at ~15ms",
                    r,
                    _TIMERR_NOCANDO,
                )
        return self

    def __exit__(self, *_: object) -> None:
        if self._active:
            _winmm.timeEndPeriod(1)


def _python_wait_slot(
    query: Any, evt: Any, wait_start: float, spin_us: float, deadline: float
) -> tuple[str, float, float, bool]:
    """Wait for ``evt`` with the Python spin-then-sleep loop (the path with no native backend).

    Returns (status, waited_us, blocked_us, slept). ``status`` is a WaitStatus name:
    "READY_SPIN" (the spin phase caught it), "READY_POLL" (the sleep phase caught it) or
    "TIMEOUT". ``waited_us`` counts from ``wait_start``; ``blocked_us`` is the time in the
    sleep phase only; ``slept`` says whether that phase slept at least once.
    """
    if spin_us > 0:
        # Clamp spin_deadline to the overall deadline so the loop needs
        # only one perf_counter() call per iteration — no inner deadline
        # check required (spin budget << timeout_ms in all practical cases).
        spin_deadline = min(wait_start + spin_us / 1_000_000, deadline)
        while (now := time.perf_counter()) < spin_deadline:
            if query(evt):
                return "READY_SPIN", (now - wait_start) * 1_000_000, 0.0, False
        # If we exited because spin_deadline == deadline, we timed out.
        if time.perf_counter() >= deadline:
            return "TIMEOUT", (time.perf_counter() - wait_start) * 1_000_000, 0.0, False

    phase2_start = time.perf_counter()
    slept = False
    with _HighResTimer():
        while True:
            if query(evt):
                break
            if time.perf_counter() >= deadline:
                return "TIMEOUT", (time.perf_counter() - wait_start) * 1_000_000, 0.0, slept
            time.sleep(0.0001)
            slept = True
    end = time.perf_counter()
    return "READY_POLL", (end - wait_start) * 1_000_000, (end - phase2_start) * 1_000_000, slept


# Optional dependencies
try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

# Cached (torch module, usable) pair; keyed on the module so a swapped-in torch re-probes.
_TORCH_CUDA: tuple[object, bool] | None = None


def _torch_cuda_usable() -> bool:
    """Return True when torch is importable AND it is a CUDA build with a device.

    A CPU-only torch wheel (e.g. ``torch 2.x+cpu``) imports fine, so
    TORCH_AVAILABLE alone is not enough: ``torch.as_tensor(..., device="cuda")``
    raises on it, which would fail connect() for numpy/CuPy consumers too.
    """
    global _TORCH_CUDA
    if not TORCH_AVAILABLE:
        return False
    if _TORCH_CUDA is None or _TORCH_CUDA[0] is not torch:
        try:
            usable = bool(torch.cuda.is_available())
        except Exception as e:  # broken/partial torch install: treat as no CUDA
            logger.warning("torch.cuda.is_available() raised; torch views disabled: %s", e)
            usable = False
        _TORCH_CUDA = (torch, usable)
    return _TORCH_CUDA[1]


try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None  # type: ignore[assignment]
    CUPY_AVAILABLE = False

# Cached (cupy module, usable) pair; keyed on the module so a swapped-in cp re-probes.
_CUPY_CUDA: tuple[object, bool] | None = None


def _cupy_cuda_usable() -> bool:
    """Return True when cupy is importable AND it can reach at least one CUDA device.

    cupy imports fine on a host with no usable device (no GPU, or a driver too old
    for the cupy wheel), and then the eager view build raises a CUDA error, which
    would fail connect() for numpy/torch consumers too.
    """
    global _CUPY_CUDA
    if not CUPY_AVAILABLE:
        return False
    if _CUPY_CUDA is None or _CUPY_CUDA[0] is not cp:
        try:
            usable = int(cp.cuda.runtime.getDeviceCount()) > 0
        except Exception as e:  # no driver, no device, or broken install
            logger.warning("cupy cannot reach a CUDA device; CuPy views disabled: %s", e)
            usable = False
        _CUPY_CUDA = (cp, usable)
    return _CUPY_CUDA[1]


def _numpy_dtype_for(dtype_str: str) -> object:
    """Return np.dtype for dtype_str, handling bfloat16 specially.

    Returns None when NumPy is unavailable.  For bfloat16 (DtypeCodec.numpy_name
    returns None), attempts ml_dtypes.bfloat16 and returns None if that package is
    absent (NumpyBuffers will raise a clear error rather than silently miscompute).
    """
    if not NUMPY_AVAILABLE:
        return None
    name = DtypeCodec.numpy_name(dtype_str)
    if name is None:  # bfloat16 — needs ml_dtypes
        try:
            import ml_dtypes  # noqa: PLC0415

            return np.dtype(ml_dtypes.bfloat16)
        except ImportError:
            return None
    return np.dtype(name)


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Format:
    """Parsed frame format — shape, dtype, and precomputed derivations.

    Immutable after construction. Two constructors:
      from_shm():       parse extended metadata block in SharedMemory.
      from_overrides(): build from caller-supplied shape/dtype (no SHM read).
    """

    width: int
    height: int
    num_comps: int
    kind: int
    bits: int
    flags: int
    dtype_str: str
    shape: tuple
    numpy_dtype: object  # np.dtype | None when numpy not available
    frame_nbytes: int

    @classmethod
    def from_metadata(cls, md: Metadata) -> Format:
        """Build from an already-read Metadata value object.

        The caller is responsible for reading and validating the Metadata
        (e.g. checking md.data_size == md.expected_size) before calling this.
        Use from_shm() when reading directly from shared memory.
        """
        dtype_str = DtypeCodec.decode(md.format_kind, md.bits_per_comp, md.flags)
        itemsize = DtypeCodec.itemsize(dtype_str)
        shape = (md.height, md.width, md.num_comps)
        frame_nbytes = md.height * md.width * md.num_comps * itemsize
        numpy_dtype = _numpy_dtype_for(dtype_str)
        return cls(
            width=md.width,
            height=md.height,
            num_comps=md.num_comps,
            kind=md.format_kind,
            bits=md.bits_per_comp,
            flags=md.flags,
            dtype_str=dtype_str,
            shape=shape,
            numpy_dtype=numpy_dtype,
            frame_nbytes=frame_nbytes,
        )

    @classmethod
    def from_shm(cls, shm_buf: object, num_slots: int) -> Format | None:
        """Parse extended metadata block from shared memory.

        Returns None when the block is absent or contains zeros.
        Routes through shm_protocol.Metadata.read_from — do not replicate
        the struct decoding here.
        """
        layout = SHMLayout(num_slots)
        try:
            md = Metadata.read_from(shm_buf, layout)
            if md.width > 0 and md.height > 0 and md.num_comps > 0:
                return cls.from_metadata(md)
        except (struct.error, ValueError, IndexError):
            pass
        return None

    @classmethod
    def from_overrides(cls, shape: tuple, dtype_str: str) -> Format:
        """Build from caller-supplied shape/dtype (no SHM read).

        kind/bits/flags are 0 sentinels — diagnostic wire-format fields that
        cannot be known without reading the SHM metadata block.  These sentinel
        zeros participate in the auto-generated ``__eq__``, so do NOT use
        ``fmt_a == fmt_b`` to detect layout changes between an override-derived
        and an SHM-derived Format — use ``fmt_a.layout_differs_from(fmt_b)``
        instead (see ``Importer._build_views``).
        """
        height, width, num_comps = shape
        try:
            itemsize = DtypeCodec.itemsize(dtype_str)
        except KeyError:
            itemsize = 4  # safe fallback for caller-supplied unknown dtypes
        frame_nbytes = height * width * num_comps * itemsize
        numpy_dtype = _numpy_dtype_for(dtype_str)
        return cls(
            width=width,
            height=height,
            num_comps=num_comps,
            kind=0,
            bits=0,
            flags=0,
            dtype_str=dtype_str,
            shape=shape,
            numpy_dtype=numpy_dtype,
            frame_nbytes=frame_nbytes,
        )

    def layout_differs_from(self, other: Format) -> bool:
        """True when shape or dtype changed between two Formats.

        Do NOT use == (Format.__eq__) for layout-change detection — kind/bits/flags
        sentinel zeros in from_overrides() would false-positive against SHM-derived
        real values. Compare only the load-bearing layout fields.
        """
        return self.shape != other.shape or self.dtype_str != other.dtype_str


@dataclass
class IPCConnection:
    """Live CUDA IPC connection — runtime, SHM handle, per-slot GPU resources, layout.

    Mutable: ReceiverSession populates dev_ptrs/ipc_events/ipc_handles slot by slot,
    then close_ipc_handles() / close() null them in place.
    """

    cuda: ImporterCudaPort
    shm_handle: SharedMemory | None  # None after close()
    ipc_version: int
    num_slots: int
    ipc_handles: list[Any]  # cudaIpcMemHandle_t per slot (None until read)
    dev_ptrs: list[Any]  # c_void_p per slot (None after close_ipc_handles())
    ipc_events: list[Any]  # CUDA event per slot (None when the sender published none)
    layout: SHMLayout
    shutdown_offset: int
    # R2: Win32 doorbell handle (None with ImportPolicy(doorbell=False) or non-Windows)
    doorbell_handle: object = None
    # Tells when the sender's process ended without a shutdown flag. None: not watched.
    sender_watch: _doorbell.ProcessWatch | None = None

    def close_ipc_handles(self) -> None:
        """Close IPC mem handles and events. SharedMemory stays open."""
        for slot, dev_ptr in enumerate(self.dev_ptrs):
            if dev_ptr is not None:
                try:
                    self.cuda.ipc_close_mem_handle(dev_ptr)
                    logger.info("Closed IPC handle for slot %d", slot)
                except (RuntimeError, OSError) as e:
                    logger.error("Error closing IPC handle for slot %d: %s", slot, e)
                    _clear_handled_error(self.cuda)
                self.dev_ptrs[slot] = None

        for slot, event in enumerate(self.ipc_events):
            if event is not None:
                try:
                    self.cuda.destroy_event(event)
                    logger.info("Destroyed IPC event for slot %d", slot)
                except (RuntimeError, OSError) as e:
                    logger.error("Error destroying event for slot %d: %s", slot, e)
                    _clear_handled_error(self.cuda)
                self.ipc_events[slot] = None

        # R2: close doorbell handle alongside IPC handles
        if self.doorbell_handle is not None:
            _doorbell.close(self.doorbell_handle)
            self.doorbell_handle = None

        if self.sender_watch is not None:
            self.sender_watch.close()
            self.sender_watch = None

    def sender_exited(self) -> bool:
        """True when the watched process of the sender has ended."""
        return self.sender_watch is not None and self.sender_watch.exited()

    def close(self) -> None:
        """Close IPC handles and SharedMemory. Idempotent."""
        self.close_ipc_handles()
        if self.shm_handle is not None:
            try:
                self.shm_handle.close()
                logger.info("Closed SharedMemory")
            except (OSError, BufferError) as e:
                logger.error("Error closing SharedMemory: %s", e)
            self.shm_handle = None


class CUDAArrayWrapper:
    """Adapts a raw __cuda_array_interface__ dict for torch.as_tensor()."""

    def __init__(self, interface: dict) -> None:
        self.__cuda_array_interface__ = interface


@dataclass
class TorchBuffers:
    """Per-slot zero-copy torch.Tensor views of GPU memory (built eagerly at init)."""

    tensors: list
    wrappers: list  # GC keep-alive refs for __cuda_array_interface__ wrappers

    @classmethod
    def build(cls, conn: IPCConnection, fmt: Format, device: int = 0) -> TorchBuffers:
        """Create one zero-copy tensor view per slot via __cuda_array_interface__.

        device: the CUDA ordinal the IPC handles were opened on (ImportSpec.device).
        A bare device="cuda" means torch's *current* device, so on a multi-GPU host
        with device != current, torch would copy every frame to the wrong GPU.

        bfloat16: the CAI protocol has no bfloat16 typestr, so we use a uint16
        backing view ("<u2") and reinterpret with tensor.view(torch.bfloat16).
        DtypeCodec.typestr() returns "<u2" for bfloat16 exactly for this reason.
        """
        try:
            typestr = DtypeCodec.typestr(fmt.dtype_str)
        except KeyError:
            raise ValueError(f"Unsupported dtype for torch: {fmt.dtype_str}") from None

        tensors = []
        wrappers = []
        for slot in range(conn.num_slots):
            if conn.dev_ptrs[slot] is None:
                raise RuntimeError(f"Device pointer for slot {slot} not initialized")

            ptr_value = int(conn.dev_ptrs[slot].value) if conn.dev_ptrs[slot].value is not None else 0
            cuda_array_interface = {
                "shape": fmt.shape,
                "typestr": typestr,
                "data": (ptr_value, False),
                "version": 3,
                "strides": None,
            }

            wrapper = CUDAArrayWrapper(cuda_array_interface)
            tensor = torch.as_tensor(wrapper, device=f"cuda:{device}")
            if fmt.dtype_str == "bfloat16":
                tensor = tensor.view(torch.bfloat16)
            wrappers.append(wrapper)
            tensors.append(tensor)

        return cls(tensors=tensors, wrappers=wrappers)


@dataclass
class CupyBuffers:
    """Per-slot zero-copy CuPy array views of GPU memory (built eagerly at init)."""

    arrays: list

    @classmethod
    def build(cls, conn: IPCConnection, fmt: Format) -> CupyBuffers:
        """Create one zero-copy CuPy array view per slot via UnownedMemory.

        bfloat16 is not supported by CuPy (no cp.bfloat16 dtype); callers
        should use get_frame() to receive a torch.Tensor for bfloat16 data.
        DtypeCodec.cupy_name() returns None for bfloat16 to signal this.
        """
        cupy_name = DtypeCodec.cupy_name(fmt.dtype_str)
        if cupy_name is None:
            raise ValueError(
                f"{fmt.dtype_str} is not supported by the CuPy consumer "
                f"(CuPy has no {fmt.dtype_str} dtype). "
                "Use get_frame() to retrieve a torch.Tensor instead."
            )
        try:
            cp_dtype = cp.dtype(cupy_name)
        except (TypeError, AttributeError):
            raise ValueError(f"Unsupported dtype for CuPy: {fmt.dtype_str}") from None

        arrays = []
        for slot in range(conn.num_slots):
            if conn.dev_ptrs[slot] is None:
                raise RuntimeError(f"Device pointer for slot {slot} not initialized")
            ptr_value = int(conn.dev_ptrs[slot].value)
            mem = cp.cuda.UnownedMemory(ptr_value, fmt.frame_nbytes, owner=conn)
            memptr = cp.cuda.MemoryPointer(mem, 0)
            arrays.append(cp.ndarray(fmt.shape, dtype=cp_dtype, memptr=memptr))

        return cls(arrays=arrays)


def _build_cupy_views(conn: IPCConnection, fmt: Format) -> CupyBuffers | None:
    """CuPy views for fmt, or None when CuPy is absent, cannot reach a CUDA device,
    or has no dtype for fmt (bfloat16).

    A dtype CuPy cannot represent must not block torch/numpy consumers, so its
    ValueError only drops the views; get_frame_cupy() then raises a clear RuntimeError.
    Any other build failure propagates.
    """
    if not _cupy_cuda_usable():
        return None
    try:
        return CupyBuffers.build(conn, fmt)
    except ValueError as e:
        logger.warning("CuPy views dropped: %s", e)
        return None


def _clear_handled_error(cuda: ImporterCudaPort) -> None:
    """Clear the CUDA error of a failed call that the caller handled or reports by an exception.

    CUDA keeps the code of a failed call, so check_sticky_error() would raise for each later
    good frame. An error of a broken context comes back at the next CUDA call.
    """
    with contextlib.suppress(RuntimeError, OSError, AttributeError):
        cuda.clear_last_error()


def _destroy_stream(cuda: ImporterCudaPort, stream: object) -> None:
    """Destroy a D2H stream. A CUDA failure is only logged."""
    try:
        cuda.destroy_stream(stream)
        logger.debug("Destroyed D2H stream")
    except (RuntimeError, OSError) as e:
        logger.debug("D2H stream destroy skipped (context gone): %s", e)
        _clear_handled_error(cuda)


@dataclass
class _HostBuffer:
    """One host buffer that D2H copies write to, with its allocation and its release.

    Its memory is a block of cudaHostAlloc (``pinned_ptr``), an array that cudaHostRegister
    page-locked (``registered``), or pageable (neither).

    The caller holds the object before it allocates, so its release() also frees the memory when
    an interrupt such as Ctrl+C comes right after the allocation.
    """

    cuda: ImporterCudaPort
    array: object = None  # np.ndarray | None — None before the allocation and after its pinned block is freed
    pinned_ptr: object = None  # c_void_p | None
    registered: bool = False
    is_back: bool = False  # the pipelined back buffer; only the log texts use it

    def allocate(self, fmt: Format, allow_pageable: bool) -> None:
        """Allocation ladder: cudaHostAlloc (portable pinned) → cudaHostRegister (page-locked) → pageable.

        Without allow_pageable only the first step is tried, and its failure raises RuntimeError.
        """
        nbytes = fmt.frame_nbytes
        try:
            self._allocate_pinned(fmt)
            logger.debug("Allocated portable pinned numpy buffer: %s, %s", fmt.shape, fmt.dtype_str)
            return
        except (RuntimeError, OSError) as e:
            if not allow_pageable:
                raise RuntimeError(
                    f"Pinned-memory allocation failed for {nbytes} bytes ({nbytes / 1_048_576:.1f} MB). "
                    f"Set allow_pageable_fallback=True in ImportPolicy to allow ~2x slower pageable fallback. "
                    f"Original error: {e}"
                ) from e
            logger.warning(
                "cudaMallocHost failed for %d bytes (%.1f MB); trying cudaHostRegister: %s",
                nbytes,
                nbytes / 1_048_576,
                e,
            )
            self.release()  # the block, when only the array over it failed
            _clear_handled_error(self.cuda)
        try:
            self._allocate_registered(fmt)
            logger.info("cudaHostRegister succeeded — using registered pinned memory")
            return
        except (RuntimeError, OSError) as e:
            logger.warning(
                "cudaHostRegister also failed — falling back to pageable memory (expect ~2x slower D2H bandwidth): %s",
                e,
            )
            self.release()
            _clear_handled_error(self.cuda)
        self._allocate_pageable(fmt)

    def allocate_like(self, front: _HostBuffer, fmt: Format) -> None:
        """Allocate the pipelined back buffer, on the path that worked for front. A failure raises."""
        if front.pinned_ptr is not None:
            self._allocate_pinned(fmt)
        elif front.registered:
            self._allocate_registered(fmt)
        else:
            self._allocate_pageable(fmt)
        logger.debug("Allocated pipelined D2H back buffer: %s %s", fmt.shape, fmt.dtype_str)

    def _allocate_pinned(self, fmt: Format) -> None:
        self.pinned_ptr = self.cuda.malloc_host_alloc(fmt.frame_nbytes, flags=0x01)
        mem = (ctypes.c_ubyte * fmt.frame_nbytes).from_address(self.pinned_ptr.value)
        self.array = np.frombuffer(mem, dtype=fmt.numpy_dtype).reshape(fmt.shape)

    def _allocate_registered(self, fmt: Format) -> None:
        self._allocate_pageable(fmt)
        self.cuda.host_register(self.array.ctypes.data, self.array.nbytes)
        self.registered = True

    def _allocate_pageable(self, fmt: Format) -> None:
        self.array = np.empty(fmt.shape, dtype=fmt.numpy_dtype)

    def release(self) -> None:
        """Free or unregister the memory. Idempotent; a CUDA failure is only logged."""
        if self.pinned_ptr is not None:
            try:
                self.cuda.free_host(self.pinned_ptr)
                logger.debug("Freed pipelined back buffer" if self.is_back else "Freed pinned numpy buffer")
            except (RuntimeError, OSError) as e:
                logger.debug(
                    "free_host(back) skipped: %s" if self.is_back else "free_host skipped (context gone): %s", e
                )
                _clear_handled_error(self.cuda)
            self.pinned_ptr = None
            self.array = None  # a view into the freed block
        if self.registered:
            try:
                self.cuda.host_unregister(self.array.ctypes.data)
            except (RuntimeError, OSError) as e:
                logger.debug("host_unregister(back) failed: %s" if self.is_back else "host_unregister failed: %s", e)
                _clear_handled_error(self.cuda)
            self.registered = False


@dataclass
class NumpyBuffers:
    """Pinned host buffer + D2H streams for numpy frame consumption (built lazily).

    NumpyBuffers owns the CUDA streams and the host buffers (front, back).
    close() tears them down idempotently.
    """

    cuda: ImporterCudaPort
    fmt: Format
    front: _HostBuffer  # owns the memory; rotate() swaps buffer/back_buffer, not the owners
    buffer: object  # np.ndarray — reusable D2H destination
    pinned_memory_available: bool
    primary_stream: object
    d2h_streams: list
    num_streams: int
    chunk_plan: list  # [(offset, size), ...] for multi-stream D2H; empty when num_streams <= 1
    buffer_ptr: object  # ctypes.c_void_p | None — precomputed dst for D2H copy (fixed for buffer lifetime)
    # pipelined D2H double-buffer state (all None / False when not pipelined)
    back: _HostBuffer | None = None  # owns the memory of the second host buffer
    back_buffer: object = None  # second host buffer
    back_buffer_ptr: object = None  # precomputed c_void_p for back_buffer
    pipelined: bool = False  # pipelined D2H active
    priming: bool = False  # True before the first copy completes

    @classmethod
    def build(
        cls,
        conn: IPCConnection,
        fmt: Format,
        num_streams: int,
        high_priority: bool = False,
        allow_pageable: bool = False,
        pipelined: bool = False,
    ) -> NumpyBuffers:
        """Allocate pinned host buffer + D2H streams.

        _HostBuffer.allocate() has the allocation ladder. When a step fails, the streams and
        buffers of the steps before it are released and the error propagates.

        Raises ValueError for dtypes with no NumPy representation (bfloat16
        without ml_dtypes installed).  Use get_frame() for those dtypes.
        """
        if fmt.numpy_dtype is None:
            raise ValueError(
                f"NumPy consumer cannot be used for dtype {fmt.dtype_str!r}: "
                "no compatible NumPy dtype is available. "
                "For bfloat16, install ml_dtypes; or use get_frame() (torch) instead."
            )
        cuda = conn.cuda
        nbytes = fmt.frame_nbytes

        chunk_plan: list[tuple[int, int]] = []
        if num_streams > 1:
            chunk = ((nbytes + num_streams - 1) // num_streams + 15) & ~15
            for i in range(num_streams):
                offset = i * chunk
                size = min(chunk, nbytes - offset)
                if size <= 0:
                    break
                chunk_plan.append((offset, size))

        d2h_streams: list = []
        front = _HostBuffer(cuda)
        back = _HostBuffer(cuda, is_back=True) if pipelined else None
        try:
            create_stream = cuda.create_stream_with_priority if high_priority else cuda.create_stream
            for _ in range(max(1, num_streams)):
                d2h_streams.append(create_stream(flags=0x01))
            if high_priority:
                logger.info("D2H streams created at HIGH priority")
            logger.debug("Created D2H stream: primary=%r", d2h_streams[0])
            if num_streams > 1:
                logger.info("Multi-stream D2H enabled: %d streams", num_streams)

            front.allocate(fmt, allow_pageable)
            if back is not None:
                back.allocate_like(front, fmt)

            return cls(
                cuda=cuda,
                fmt=fmt,
                front=front,
                buffer=front.array,
                pinned_memory_available=front.pinned_ptr is not None or front.registered,
                primary_stream=d2h_streams[0],
                d2h_streams=d2h_streams,
                num_streams=num_streams,
                chunk_plan=chunk_plan,
                buffer_ptr=ctypes.c_void_p(front.array.ctypes.data),
                back=back,
                back_buffer=back.array if back is not None else None,
                back_buffer_ptr=ctypes.c_void_p(back.array.ctypes.data) if back is not None else None,
                pipelined=pipelined,
                priming=pipelined,
            )
        except BaseException as e:
            front.release()
            if back is not None:
                back.release()
            for stream in d2h_streams:
                _destroy_stream(cuda, stream)
            if isinstance(e, (RuntimeError, OSError)):  # a CUDA call failed
                _clear_handled_error(cuda)
            raise

    def needs_rebuild(self, fmt: Format) -> bool:
        """True when the pre-allocated buffer doesn't match the new format."""
        return self.buffer.shape != fmt.shape or self.buffer.dtype != fmt.numpy_dtype

    def rotate(self) -> None:
        """Swap front/back buffers and their precomputed pointers (pipelined mode)."""
        self.buffer, self.back_buffer = self.back_buffer, self.buffer
        self.buffer_ptr, self.back_buffer_ptr = self.back_buffer_ptr, self.buffer_ptr

    def drain(self) -> None:
        """Block until every enqueued D2H copy completes. Best-effort, idempotent.

        Pipelined mode leaves one async copy in flight after each materialize(), and an
        exception (Ctrl+C) in the other mode can leave one on each stream;
        callers must drain before freeing the pinned destination (close) or
        closing the IPC source mapping (Importer._leave_ring) — otherwise the
        copy can still be running when its endpoint is released (CUDA 719-class
        source-lifetime race).
        """
        for stream in (self.primary_stream, *self.d2h_streams[1:]):  # d2h_streams[0] is the primary
            if stream is not None:
                try:
                    self.cuda.stream_synchronize(stream)
                except (RuntimeError, OSError) as e:
                    logger.debug("Wait for the D2H copy failed: %s", e)
                    _clear_handled_error(self.cuda)

    def close(self) -> None:
        """Idempotent teardown: free pinned allocation, destroy streams."""
        self.drain()  # a copy in flight writes into the buffers freed below
        self.front.release()
        if self.front.array is None:
            # Drop the numpy view that aliases the now-freed CUDA-pinned allocation.
            # ctypes docs: a ctypes buffer's Python owner must outlive every view into it.
            # Clearing here ensures post-close access fails loudly (AttributeError on None)
            # instead of silently touching freed GPU memory.
            self.buffer = None
            self.buffer_ptr = None  # precomputed pointer into freed allocation — clear it

        # Each stream leaves the object before its destroy: after an interrupt here, the next
        # close() must not use a destroyed stream.
        while len(self.d2h_streams) > 1:
            stream = self.d2h_streams.pop()
            if stream is not None:
                _destroy_stream(self.cuda, stream)
        self.d2h_streams.clear()  # [0] is primary_stream

        primary, self.primary_stream = self.primary_stream, None
        if primary is not None:
            _destroy_stream(self.cuda, primary)

        if self.back is not None:
            self.back.release()
            self.back_buffer = None
            self.back_buffer_ptr = None


# ---------------------------------------------------------------------------
# Connect helpers
# ---------------------------------------------------------------------------
# Plain functions with typed results and no logging. ReceiverSession uses them, and so does the
# .tox Receiver of each older component down to the glue floor (ADR-0018): it imports
# BackoffNotice, Format, HeaderFault, SlotEventOpenError, _RetryState, check_header, open_slot and
# read_slot_handle_bytes. Keep their names, arguments and results until the floor rises.


class ConnectFault(enum.Enum):
    """What a receiver could not connect to: ``fault`` of the exception of ReceiverSession.connect().

    For a receiver with its own words for the user. An exception without a fault did not come from
    the segment (the CUDA runtime, the consumer of the session).
    """

    NO_SEGMENT = "no_segment"
    UNREADABLE_HEADER = "unreadable_header"
    INCOMPATIBLE = "incompatible"  # another protocol version, or a sender in this process
    BAD_NUM_SLOTS = "bad_num_slots"
    UNREADABLE_SHUTDOWN_FLAG = "unreadable_shutdown_flag"
    SHUT_DOWN = "shut_down"
    NOT_PUBLISHED = "not_published"  # version 0
    SENDER_ENDED = "sender_ended"
    NO_METADATA = "no_metadata"
    EMPTY_METADATA = "empty_metadata"
    WRONG_SIZE = "wrong_size"
    NO_MEM_HANDLE = "no_mem_handle"
    MEM_HANDLE_OPEN = "mem_handle_open"
    EVENT_HANDLE_OPEN = "event_handle_open"


_AnyError = TypeVar("_AnyError", bound=Exception)


def _with_fault(error: _AnyError, fault: ConnectFault, **detail: object) -> _AnyError:
    """Put ``fault`` on the error of a connect, and the values that a text about it needs."""
    error.__dict__.update(fault=fault, detail=detail)
    return error


class HeaderFault(enum.Enum):
    """Why a segment header cannot be used."""

    UNREADABLE = "unreadable"  # the magic or the sender pid could not be read
    BAD_MAGIC = "bad_magic"  # another protocol version, or not a cuda-link segment
    SAME_PROCESS = "same_process"  # the sender is this process
    BAD_NUM_SLOTS = "bad_num_slots"


@dataclass(frozen=True)
class HeaderCheck:
    """Result of check_header(). ``fault`` is None when the header is usable.

    ``magic`` is set from BAD_MAGIC on, ``num_slots`` and ``ipc_version`` from
    BAD_NUM_SLOTS on. ``error`` is the exception behind UNREADABLE.
    """

    fault: HeaderFault | None = None
    magic: int = 0
    num_slots: int = 0
    ipc_version: int = 0
    error: Exception | None = None


def check_header(buf: Any, current_pid: int) -> HeaderCheck:
    """Validate the segment header: magic, then the same-process rule, then num_slots."""
    try:
        magic = read_magic(buf)
        if magic != PROTOCOL_MAGIC:
            return HeaderCheck(HeaderFault.BAD_MAGIC, magic=magic)
        if is_same_process_sender(read_sender_pid(buf), current_pid):
            return HeaderCheck(HeaderFault.SAME_PROCESS, magic=magic)
    except (struct.error, ValueError, IndexError) as e:
        return HeaderCheck(HeaderFault.UNREADABLE, error=e)
    ipc_version = read_version(buf)
    num_slots = read_num_slots(buf)
    fault = None if is_valid_num_slots(num_slots) else HeaderFault.BAD_NUM_SLOTS
    return HeaderCheck(fault, magic=magic, num_slots=num_slots, ipc_version=ipc_version)


def read_format(buf: Any, num_slots: int) -> Format:
    """The frame format that the metadata of a segment names.

    Raises ProtocolError for metadata that no sender publishes: a sender writes it before the
    version, and its data_size is always the size of one frame.
    """
    try:
        md = Metadata.read_from(buf, SHMLayout(num_slots))
    except (struct.error, ValueError, IndexError) as e:
        raise _with_fault(ProtocolError(f"Cannot read the frame metadata: {e}"), ConnectFault.NO_METADATA) from e
    if 0 in (md.width, md.height, md.num_comps, md.bits_per_comp, md.data_size):
        raise _with_fault(
            ProtocolError("Producer has not written the frame metadata yet — SharedMemory is not ready"),
            ConnectFault.EMPTY_METADATA,
        )
    if md.data_size != md.expected_size:
        raise _with_fault(
            ProtocolError(
                f"Frame metadata does not agree: {md.width}x{md.height}x{md.num_comps} with {md.bits_per_comp} bits "
                f"is {md.expected_size} bytes, but data_size is {md.data_size}"
            ),
            ConnectFault.WRONG_SIZE,
            expected_size=md.expected_size,
            data_size=md.data_size,
        )
    return Format.from_metadata(md)


@dataclass(frozen=True)
class SlotHandleBytes:
    """The raw IPC handle bytes of one ring slot, copied out of the segment."""

    mem: bytes
    event: bytes

    @property
    def has_mem(self) -> bool:
        """False while the sender has not written the memory handle (all zeros)."""
        return any(self.mem)

    @property
    def has_event(self) -> bool:
        """False for a sender that publishes no IPC event for this slot."""
        return any(self.event)


def read_slot_handle_bytes(buf: Any, layout: SHMLayout, slot: int) -> SlotHandleBytes:
    """Copy the memory handle and the event handle of ``slot`` out of the segment."""
    mem_off = layout.mem_handle_offset(slot)
    evt_off = layout.event_handle_offset(slot)
    return SlotHandleBytes(
        mem=bytes(buf[mem_off : mem_off + IPC_HANDLE_SIZE]),
        event=bytes(buf[evt_off : evt_off + IPC_HANDLE_SIZE]),
    )


class SlotEventOpenError(Exception):
    """open_slot() opened the memory handle of a slot, then failed on its event.

    Not a RuntimeError, so a caller's ``except RuntimeError`` for the memory open does
    not take it. ``dev_ptr`` is still open: the caller must close it in its rollback.
    """

    def __init__(self, cause: Exception, ipc_handle: Any, dev_ptr: Any) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.ipc_handle = ipc_handle
        self.dev_ptr = dev_ptr


def open_slot(cuda: Any, raw: SlotHandleBytes) -> tuple[Any, Any, Any]:
    """Open one slot's IPC handles. Returns (ipc_handle, dev_ptr, event).

    ``event`` is None when the slot has no event handle. A failed memory open raises
    whatever the CUDA port raises and leaves nothing open. A failed event open raises
    SlotEventOpenError: without the event the wait has nothing to order against the
    sender, so the caller must fail the connect instead of reading unsynced frames.
    """
    from CUDARuntimeTypes import cudaIpcEventHandle_t, cudaIpcMemHandle_t

    ipc_handle = cudaIpcMemHandle_t.from_buffer_copy(raw.mem)
    dev_ptr = cuda.ipc_open_mem_handle(ipc_handle, flags=IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
    event = None
    if raw.has_event:
        try:
            event = cuda.ipc_open_event_handle(cudaIpcEventHandle_t.from_buffer_copy(raw.event))
        except (RuntimeError, OSError) as e:
            raise SlotEventOpenError(e, ipc_handle, dev_ptr) from e
    return ipc_handle, dev_ptr, event


# ---------------------------------------------------------------------------
# Reconnect state machine
# ---------------------------------------------------------------------------


class BackoffNotice(enum.Enum):
    """What a caller should log after a failed connect attempt (_RetryState.back_off)."""

    WAITING = "waiting"  # report the attempt and the wait before the next one
    NOW_SILENT = "now_silent"  # the last report: later attempts are not reported
    SILENT = "silent"


@dataclass
class _RetryState:
    """Retry policy and transient counters for the connection-attempt loop."""

    connect_attempts: int = 0
    max_connect_attempts: int = 20
    backoff_intervals: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 120)
    retry_interval_frames: int = 1
    frames_since_last_retry: int = 0

    def request_immediate_reconnect(self) -> None:
        """Force the next get_frame*() call to attempt reconnection without waiting."""
        self.frames_since_last_retry = self.retry_interval_frames

    def tick(self) -> bool:
        """Count one frame. True when a connect attempt is due; that attempt is then counted."""
        self.frames_since_last_retry += 1
        if self.frames_since_last_retry < self.retry_interval_frames:
            return False
        self.frames_since_last_retry = 0
        self.connect_attempts += 1
        return True

    def back_off(self) -> BackoffNotice:
        """After a failed attempt: set the wait before the next one and say what to log."""
        backoff_idx = min(self.connect_attempts, len(self.backoff_intervals) - 1)
        self.retry_interval_frames = self.backoff_intervals[backoff_idx]
        if self.connect_attempts <= self.max_connect_attempts:
            return BackoffNotice.WAITING
        if self.connect_attempts == self.max_connect_attempts + 1:
            return BackoffNotice.NOW_SILENT
        return BackoffNotice.SILENT

    def reset(self) -> None:
        """Forget the attempts and the backoff, so the next attempt is immediate."""
        self.connect_attempts = 0
        self.frames_since_last_retry = 0
        self.retry_interval_frames = 1


# ---------------------------------------------------------------------------
# Receiver session
# ---------------------------------------------------------------------------


class SessionState(enum.Enum):
    """What ReceiverSession.poll() found."""

    NEW_FRAME = "new_frame"
    NO_FRAME = "no_frame"
    WAITING = "waiting"  # not connected: no attempt was due, or the attempt failed (``error``)
    RESTARTED = "restarted"  # the sender started again. With an ``error``, its new ring did not open
    SHUTDOWN = "shutdown"  # the sender closed
    CRASHED = "crashed"  # the sender's process ended without a shutdown flag


class SessionStep(NamedTuple):
    """Result of ReceiverSession.poll(). ``slot``, ``write_idx`` and ``meta`` belong to NEW_FRAME."""

    state: SessionState
    slot: int = -1
    write_idx: int = 0
    meta: SlotMeta = EMPTY_SLOT_META
    error: Exception | None = None  # why a connect or a restart failed
    notice: BackoffNotice | None = None  # what to log about the wait after a failed connect


_WAITING = SessionStep(SessionState.WAITING)
_NO_FRAME = SessionStep(SessionState.NO_FRAME)
_RESTARTED = SessionStep(SessionState.RESTARTED)
_SHUTDOWN = SessionStep(SessionState.SHUTDOWN)
_CRASHED = SessionStep(SessionState.CRASHED)

# A connect that fails with one of these is tried again. Other exceptions are bugs and go to the caller.
_CONNECT_ERRORS = (RuntimeError, ValueError, OSError)


@dataclass(frozen=True)
class SessionConsumer:
    """The part of a receiver in its ReceiverSession: what it does with each ring of the sender.

    ``accept(fmt)`` looks at the sender's format before any GPU handle opens. ``attach(conn, fmt)``
    gets the open handles and builds what the frames need. An exception from one of them fails the
    connect, and the session closes everything again.

    ``detach()`` lets go of everything that reads through the handles, which close just after it.
    It is also called after a connect that failed, so attach() may not have run to its end.
    """

    accept: Callable[[Format], None]
    attach: Callable[[IPCConnection, Format], None]
    detach: Callable[[], None]


class ReceiverSession:
    """A receiver's link to one segment name, from its first connect attempt until close().

    poll() is the receiver side of the wire protocol: it connects to the live sender with a
    growing wait between the attempts, follows it through a restart, and lets go of it after a
    shutdown or a crash. Then it looks for the next sender.
    """

    def __init__(
        self,
        shm_name: str,
        get_cuda: Callable[[], ImporterCudaPort],
        consumer: SessionConsumer,
        retry: _RetryState,
        *,
        reconnects: bool = True,
    ) -> None:
        self._shm_name = shm_name
        self._get_cuda = get_cuda
        self._consumer = consumer
        self.retry = retry
        # False: poll() makes no connect attempt, until a restart that fails turns it on.
        self.reconnects = reconnects
        self.conn: IPCConnection | None = None
        self.fmt: Format | None = None
        self.last_write_idx = 0
        self._prev_write_idx = 0  # last_write_idx before the latest new frame
        self._undelivered_idx: int | None = None  # the frame of give_back()

    def connect(self) -> None:
        """Connect to the live sender now. Does nothing when connected.

        A failure raises, and everything that this call opened is closed again. ``fault`` of the
        exception says what was wrong with the segment (ConnectFault).
        """
        if self.conn is not None:
            return
        cuda = self._get_cuda()
        try:
            shm = SharedMemory(name=self._shm_name)
        except FileNotFoundError as e:
            logger.debug("SharedMemory %r not found", self._shm_name)
            _with_fault(e, ConnectFault.NO_SEGMENT)
            raise
        logger.info("Opened SharedMemory: %s", self._shm_name)
        try:
            self._open_ring(shm, cuda)
        except BaseException:
            with contextlib.suppress(OSError, BufferError):
                shm.close()
            raise

    def adopt(self, conn: IPCConnection, fmt: Format, last_write_idx: int = 0) -> None:
        """Take over a connection that the caller opened. The consumer is not called."""
        self.conn = conn
        self.fmt = fmt
        self.last_write_idx = last_write_idx

    def needs_poll(self) -> bool:
        """False when poll() would find nothing: connected, no new frame, and a live sender.

        A few reads of the segment, for a receiver that can skip its work then. Takes nothing.
        """
        conn = self.conn
        if conn is None:
            return True
        try:
            buf = conn.shm_handle.buf
            return (
                read_write_idx(buf) != self.last_write_idx
                or read_version(buf) != conn.ipc_version
                or buf[conn.shutdown_offset] != 0
                or conn.sender_exited()
            )
        except (AttributeError, struct.error, ValueError, IndexError, OSError):
            return True  # the segment cannot be read: poll() decides

    def poll(self) -> SessionStep:
        """One frame of the receiver: connect when that is due, then look for a new frame."""
        if self.conn is None:
            if not self.reconnects or not self.retry.tick():
                return _WAITING
            try:
                self.connect()
            except _CONNECT_ERRORS as e:
                return SessionStep(SessionState.WAITING, error=e, notice=self.retry.back_off())

        try:
            found = self._acquire()
            sender_exited = self._nothing_new(found) and self.conn.sender_exited()
            if sender_exited:
                # The sender may have written between the read above and its exit (a frame,
                # the shutdown flag), or a new sender may have started. Read once more.
                found = self._acquire()
        except (OSError, BufferError) as e:
            logger.debug("SHM buffer inaccessible: %s", e)
            return _NO_FRAME

        if sender_exited and self._nothing_new(found):
            self.close()
            return _CRASHED
        if found.state is SlotState.NEW_FRAME:
            self._prev_write_idx = self.last_write_idx
            self.last_write_idx = found.write_idx
            return SessionStep(SessionState.NEW_FRAME, found.slot, found.write_idx, found.slot_meta)
        if found.state is SlotState.SHUTDOWN:
            self.close()
            return _SHUTDOWN
        if found.state is SlotState.VERSION_CHANGED:
            return self._follow_restart(found.new_version)
        return _NO_FRAME

    def give_back(self) -> None:
        """The frame of the last poll() was not delivered: the next poll() gives it again."""
        self._undelivered_idx = self.last_write_idx
        self.last_write_idx = self._prev_write_idx

    def give_back_unsignaled(self) -> SessionState:
        """The event of the last poll()'s frame did not signal in time. Give the frame back.

        A sender that died after it announced the frame never signals the event, and the pending
        frame keeps poll() from asking for the process. So this asks:

        NEW_FRAME: the event can still signal, and the next poll() gives the frame again.
        CRASHED: the sender ended and left the frame behind.
        NO_FRAME: before its end the sender closed or wrote a newer frame, or a new sender
        started. The next poll() reads that.
        """
        unsignaled = self.last_write_idx
        self.last_write_idx = self._prev_write_idx
        if not self.conn.sender_exited():
            return SessionState.NEW_FRAME
        found = self._acquire()
        if found.state is SlotState.NEW_FRAME and found.write_idx == unsignaled:
            self.close()
            return SessionState.CRASHED
        return SessionState.NO_FRAME

    def close(self) -> None:
        """Let go of the sender. A later poll() looks for a sender again, at once. Idempotent."""
        conn, self.conn, self.fmt = self.conn, None, None
        if conn is not None:
            self._close_ring(conn)
            conn.close()
        # The attempts before this connection say nothing about the next sender.
        self.retry.reset()

    # ------------------------------------------------------------------
    # The ring of the sender
    # ------------------------------------------------------------------

    def _open_ring(self, shm: SharedMemory, cuda: ImporterCudaPort) -> None:
        """Check what the sender published, then open its ring: at a connect and after a restart."""
        ipc_version, num_slots = self._read_header(shm.buf)
        layout = SHMLayout(num_slots)
        sender_pid = read_sender_pid(shm.buf)
        conn = IPCConnection(
            cuda=cuda,
            shm_handle=shm,
            ipc_version=ipc_version,
            num_slots=num_slots,
            ipc_handles=[None] * num_slots,
            dev_ptrs=[None] * num_slots,
            ipc_events=[None] * num_slots,
            layout=layout,
            shutdown_offset=layout.shutdown_offset,
            # Open from this first check until the connection closes, so that the system cannot
            # give the process id to another process.
            sender_watch=_doorbell.ProcessWatch(sender_pid),
        )
        try:
            # A crash leaves the segment without a shutdown flag, and its handles lead nowhere.
            if conn.sender_exited():
                raise _with_fault(
                    ProtocolError(f"Producer process {sender_pid} has ended — SharedMemory is stale"),
                    ConnectFault.SENDER_ENDED,
                    pid=sender_pid,
                )
            self._check_shutdown_flag(shm.buf, layout)
            fmt = read_format(shm.buf, num_slots)
            self._consumer.accept(fmt)
            self._open_slots(conn)
            self._consumer.attach(conn, fmt)
        except BaseException as e:
            self._close_ring(conn)
            if isinstance(e, (RuntimeError, OSError)):  # a CUDA call failed, for example the open of a handle
                _clear_handled_error(cuda)
            raise
        self.conn, self.fmt = conn, fmt
        # A sender counts write_idx from scratch at each start: with the index of the ring before
        # it, the first frame would read as already consumed.
        self.last_write_idx = self._prev_write_idx = 0
        self._undelivered_idx = None

    @staticmethod
    def _read_header(buf: Any) -> tuple[int, int]:
        """Validate the header. Returns (ipc_version, num_slots)."""
        header = check_header(buf, _current_pid())
        if header.fault is HeaderFault.UNREADABLE:
            # ProtocolError is a ValueError, so poll() takes it as one more failed attempt.
            # A bare struct.error went through it.
            raise _with_fault(
                ProtocolError(f"Cannot read the SHM header: {header.error}"), ConnectFault.UNREADABLE_HEADER
            ) from header.error
        if header.fault is HeaderFault.BAD_MAGIC:
            raise _with_fault(IncompatiblePeerError(protocol_mismatch_message(header.magic)), ConnectFault.INCOMPATIBLE)
        if header.fault is HeaderFault.SAME_PROCESS:
            raise _with_fault(IncompatiblePeerError(SAME_PROCESS_MESSAGE), ConnectFault.INCOMPATIBLE)
        if header.fault is HeaderFault.BAD_NUM_SLOTS:
            raise _with_fault(
                ProtocolError(f"Invalid num_slots={header.num_slots} in SHM (expected 1–{MAX_SLOTS})"),
                ConnectFault.BAD_NUM_SLOTS,
                num_slots=header.num_slots,
            )
        # The version is the last write of a sender's start: at 0 the rest is not complete.
        if header.ipc_version == 0:
            raise _with_fault(
                ProtocolError("Producer has not published yet — SharedMemory is not ready"), ConnectFault.NOT_PUBLISHED
            )
        logger.info("Ring buffer with %d slots (v%d)", header.num_slots, header.ipc_version)
        return header.ipc_version, header.num_slots

    @staticmethod
    def _check_shutdown_flag(buf: Any, layout: SHMLayout) -> None:
        """Refuse a sender that closed. Its process can still run, and open the segment again."""
        try:
            shutdown_flag = buf[layout.shutdown_offset]
        except (OSError, BufferError, IndexError) as e:
            raise _with_fault(
                CudaIpcError(f"Could not read shutdown flag: {e}"), ConnectFault.UNREADABLE_SHUTDOWN_FLAG
            ) from e
        if shutdown_flag == 1:
            raise _with_fault(
                ProtocolError("Producer shutdown flag set — SharedMemory is stale"), ConnectFault.SHUT_DOWN
            )

    @staticmethod
    def _open_slots(conn: IPCConnection) -> None:
        """Open the memory handle and the event handle of each slot into ``conn``."""
        for slot in range(conn.num_slots):
            raw = read_slot_handle_bytes(conn.shm_handle.buf, conn.layout, slot)
            if not raw.has_mem:
                raise _with_fault(
                    ProtocolError(f"Producer has not written the memory handle of slot {slot} yet"),
                    ConnectFault.NO_MEM_HANDLE,
                    slot=slot,
                )
            logger.debug("Slot %d IPC read handle prefix: %s...", slot, raw.mem[:16].hex())
            try:
                conn.ipc_handles[slot], conn.dev_ptrs[slot], conn.ipc_events[slot] = open_slot(conn.cuda, raw)
            except SlotEventOpenError as e:
                # A published event that won't open leaves the wait with nothing to
                # order against the producer, so every frame would be read unsynced.
                # Fail the connect instead of degrading silently.
                conn.ipc_handles[slot], conn.dev_ptrs[slot] = e.ipc_handle, e.dev_ptr
                raise _with_fault(
                    IPCEventOpenError(
                        f"Failed to open IPC event for slot {slot}: {e.cause}", code=getattr(e.cause, "code", None)
                    ),
                    ConnectFault.EVENT_HANDLE_OPEN,
                    slot=slot,
                    cause=str(e.cause),
                ) from e.cause
            except (RuntimeError, OSError) as e:
                _with_fault(e, ConnectFault.MEM_HANDLE_OPEN, slot=slot, cause=str(e))
                raise
            logger.info(
                "Slot %d: GPU ptr=0x%016x, event=%s",
                slot,
                conn.dev_ptrs[slot].value,
                "YES" if conn.ipc_events[slot] else "NO",
            )
        logger.info("Opened %d IPC buffer slots", conn.num_slots)

    def _close_ring(self, conn: IPCConnection) -> None:
        """Close the GPU handles of ``conn``. The segment stays open."""
        try:
            self._consumer.detach()
        finally:
            conn.close_ipc_handles()

    def _follow_restart(self, new_version: int) -> SessionStep:
        """Each start of a sender allocates a new ring: close the old one first, then open that one."""
        conn = self.conn
        logger.debug("Producer re-initialized (v%d → v%d), reopening IPC handles", conn.ipc_version, new_version)
        self._close_ring(conn)
        try:
            self._open_ring(conn.shm_handle, self._get_cuda())
        except BaseException as e:
            self.close()
            self.reconnects = True  # the segment is live, so its sender can still finish the start
            if isinstance(e, _CONNECT_ERRORS):
                return SessionStep(SessionState.RESTARTED, error=e)
            raise
        return _RESTARTED

    # ------------------------------------------------------------------
    # Slot acquisition
    # ------------------------------------------------------------------

    def _acquire(self) -> AcquireResult:
        """Read the state of the segment for this connection."""
        conn = self.conn
        return acquire_slot(conn.shm_handle.buf, conn.layout, self.last_write_idx, conn.ipc_version)

    def _nothing_new(self, found: AcquireResult) -> bool:
        """True for no frame, and for the frame that already could not be delivered."""
        return found.state is SlotState.NO_FRAME or (
            found.state is SlotState.NEW_FRAME and found.write_idx == self._undelivered_idx
        )


# ---------------------------------------------------------------------------
# IPC-event pointer helper
# ---------------------------------------------------------------------------


def _event_to_int(evt: object) -> int:
    """Resolve an opened IPC event to its integer cudaEvent_t pointer.

    Normally a CUDAEvent_t (ctypes c_uint64); be robust to a raw bytes handle
    (8-byte little-endian pointer) or a plain int, so the cupy backend matches
    the torch/CPU paths that hand the event straight to ctypes.
    """
    val = getattr(evt, "value", evt)
    if isinstance(val, (bytes, bytearray)):
        return int.from_bytes(val, "little")
    if isinstance(val, int):
        return val
    return int(val)  # type: ignore[arg-type]  # ctypes c_uint64.value is int at runtime


# ---------------------------------------------------------------------------
# Frame-consume backends (private, one instance per get_frame* call)
# ---------------------------------------------------------------------------


class _FrameBackend(Protocol):
    """Private per-call backend for Importer._consume_frame. One instance per call.

    Concrete implementations: _TorchBackend, _NumpyBackend, _CupyBackend.
    The interface is the test surface — each backend is independently verifiable.
    """

    nvtx_slot_names: tuple[str, ...]
    nvtx_color: str
    backend_name: str  # passed to _log_frame_stats

    def prepare(self, importer: Importer) -> None:
        """Pre-NVTX setup. Called before the outer NVTX range is pushed.

        NumpyBuffers lazy rebuild goes here. Torch and CuPy are no-ops.
        May mutate importer state (e.g. importer._numpy).
        """

    def wait(self, conn: IPCConnection, read_slot: int) -> float:
        """Wait for the producer event for *read_slot*.

        Returns microseconds waited (for debug telemetry via total_wait_event_time).
        CPU-spin backends raise TimeoutError on timeout.
        GPU-side backends (cupy) return 0.0 immediately — the stream waits on the GPU.
        """

    def materialize(self, conn: IPCConnection, read_slot: int) -> Any:
        """Return the frame after wait(). Called inside the outer NVTX range.

        May add inner NVTX sub-ranges (e.g. numpy adds a d2h_copy range).
        """


class _TorchBackend:
    """Zero-copy torch.Tensor backend. CPU-spin or GPU-side wait depending on stream."""

    nvtx_slot_names = _NVTX_GET_NAMES
    nvtx_color = "purple"
    backend_name = "torch"

    def __init__(self, importer: Importer, stream: object | None) -> None:
        self._imp = importer
        self._stream = stream
        # Cached raw CUDA stream handle for torch_gpu_wait path.  Populated lazily
        # on first call to avoid paying the torch.cuda.current_stream() Python→C++
        # crossing on every frame.  Valid as long as the caller uses a single default
        # stream per device (the common case).  Pass stream= to get_frame() explicitly
        # if you switch CUDA streams between calls.
        self._gpu_wait_cs: int | None = None

    def prepare(self, importer: Importer) -> None:  # noqa: ARG002
        pass

    def wait(self, conn: IPCConnection, read_slot: int) -> float:
        evt = conn.ipc_events[read_slot]
        if self._stream is not None:
            # Explicit stream= provided: GPU-side wait (existing behaviour).
            cs = self._imp._resolve_stream(self._stream)
            if evt:
                conn.cuda.stream_wait_event(cs, evt, 0)
            else:
                # No IPC event for this slot — fall back to full sync so the
                # GPU read is not unordered.
                self._imp._wait_for_slot(read_slot)
            return 0.0
        if self._imp._policy.torch_gpu_wait or self._imp._gpu_wait_active:
            # R1 opt-in (explicit) or R1-adaptive (auto-latched): GPU-side wait on torch.cuda.current_stream().
            # CPU returns immediately; ordering enforced by the GPU scheduler.
            # TIMEOUT is unreachable on this path (hung producer = stalled stream).
            # Stream handle cached after first call to skip repeated Python→C++ crossing.
            import torch

            if torch.cuda.is_available():
                if self._gpu_wait_cs is None:
                    # The views live on ImportSpec.device; a bare current_stream() is the
                    # current device's stream, which would not order work on the views.
                    self._gpu_wait_cs = torch.cuda.current_stream(self._imp._spec.device).cuda_stream
                cs = self._gpu_wait_cs
                if evt:
                    conn.cuda.stream_wait_event(cs, evt, 0)
                    return 0.0
                # No IPC event — fall through to CPU wait.
        return self._imp._wait_for_slot(read_slot)  # may raise TimeoutError

    def materialize(self, conn: IPCConnection, read_slot: int) -> Any:  # noqa: ARG002
        return self._imp._torch.tensors[read_slot]


class _NumpyBackend:
    """D2H-copy numpy ndarray backend. CPU-spin wait; lazy NumpyBuffers build."""

    nvtx_slot_names = _NVTX_NUMPY_NAMES
    nvtx_color = "orange"
    backend_name = "numpy"

    def __init__(self, importer: Importer) -> None:
        self._imp = importer

    def prepare(self, importer: Importer) -> None:
        session = importer._session
        fmt = session.fmt
        if importer._numpy is None or importer._numpy.needs_rebuild(fmt):
            importer._close_numpy()  # also drops it: when the build raises, the next call builds again
            importer._numpy = NumpyBuffers.build(
                session.conn,
                fmt,
                num_streams=importer._policy.d2h_num_streams,
                high_priority=importer._policy.d2h_stream_high_priority,
                allow_pageable=importer._policy.allow_pageable_fallback,
                pipelined=importer._policy.d2h_pipelined,
            )

    def wait(self, conn: IPCConnection, read_slot: int) -> float:
        return self._imp._wait_for_slot(read_slot)  # may raise TimeoutError

    def materialize(self, conn: IPCConnection, read_slot: int) -> Any:
        nb = self._imp._numpy
        nbytes = self._imp._session.fmt.frame_nbytes
        with _nvtx.verbose_range("cudalink.importer.d2h_copy", self.nvtx_color):
            if nb.pipelined:
                if nb.priming:
                    # First call: enqueue copy into back buffer; no prior data to return.
                    conn.cuda.memcpy_async(
                        dst=nb.back_buffer_ptr,
                        src=conn.dev_ptrs[read_slot],
                        count=nbytes,
                        kind=2,
                        stream=nb.primary_stream,
                    )
                    nb.priming = False
                    # Rotate: back (just filled) becomes new front for next call.
                    nb.rotate()
                    conn.cuda.check_sticky_error("get_frame_numpy[pipelined-prime]")
                    return None  # get_frame_numpy surfaces as NO_FRAME
                # Steady state: sync the previous call's copy (now in nb.buffer = front),
                # enqueue this call's copy into nb.back_buffer, then return front.
                try:
                    conn.cuda.stream_synchronize(nb.primary_stream)
                except (RuntimeError, OSError):
                    nb.priming = True  # the buffer of the failed copy must not go out later as a frame
                    raise
                conn.cuda.memcpy_async(
                    dst=nb.back_buffer_ptr,
                    src=conn.dev_ptrs[read_slot],
                    count=nbytes,
                    kind=2,
                    stream=nb.primary_stream,
                )
                result = nb.buffer
                nb.rotate()
                conn.cuda.check_sticky_error("get_frame_numpy[pipelined]")
                return result
            n_streams = nb.num_streams
            if n_streams <= 1:
                conn.cuda.memcpy_async(
                    dst=nb.buffer_ptr,  # precomputed c_void_p; stable for buffer lifetime
                    src=conn.dev_ptrs[read_slot],
                    count=nbytes,
                    kind=2,  # cudaMemcpyDeviceToHost
                    stream=nb.primary_stream,
                )
                conn.cuda.stream_synchronize(nb.primary_stream)
            else:
                dst_base = nb.buffer.ctypes.data
                src_base = conn.dev_ptrs[read_slot].value
                for i, (offset, size) in enumerate(nb.chunk_plan):
                    conn.cuda.memcpy_async(
                        dst=ctypes.c_void_p(dst_base + offset),
                        src=ctypes.c_void_p(src_base + offset),
                        count=size,
                        kind=2,
                        stream=nb.d2h_streams[i],
                    )
                for stream in nb.d2h_streams[: len(nb.chunk_plan)]:
                    conn.cuda.stream_synchronize(stream)
        conn.cuda.check_sticky_error("get_frame_numpy")
        return nb.buffer


class _CupyBackend:
    """Zero-copy CuPy ndarray backend. GPU-side streamWaitEvent; TIMEOUT unreachable."""

    nvtx_slot_names = _NVTX_CUPY_NAMES
    nvtx_color = "green"
    backend_name = "cupy"

    def __init__(self, importer: Importer, stream: object | None) -> None:
        self._imp = importer
        self._stream = stream

    def prepare(self, importer: Importer) -> None:
        if importer._cupy is None:
            # Views are dropped when the current format has no CuPy dtype (bfloat16).
            raise RuntimeError(
                f"CuPy views are unavailable for {importer._format.dtype_str} frames. "
                "Use get_frame() to retrieve a torch.Tensor instead."
            )

    def wait(self, conn: IPCConnection, read_slot: int) -> float:
        evt = conn.ipc_events[read_slot]
        if not evt:
            # No IPC event for this slot — fall back to CPU wait so the GPU
            # read is not unordered.  TimeoutError may be raised.
            return self._imp._wait_for_slot(read_slot)
        stream = self._stream
        if stream is None:
            # The views live on ImportSpec.device, not necessarily the current device.
            stream = cp.cuda.get_current_stream(self._imp._spec.device)
        elif not isinstance(stream, cp.cuda.Stream):
            cuda_stream_ptr = self._imp._resolve_stream(stream)
            stream = cp.cuda.ExternalStream(cuda_stream_ptr)
        cp.cuda.runtime.streamWaitEvent(stream.ptr, _event_to_int(evt), 0)
        return 0.0  # GPU-side wait — CPU returns immediately; TimeoutError unreachable

    def materialize(self, conn: IPCConnection, read_slot: int) -> Any:  # noqa: ARG002
        return self._imp._cupy.arrays[read_slot]


# ---------------------------------------------------------------------------
# Importer
# ---------------------------------------------------------------------------


class Importer:
    """Deep consumer-side importer for CUDA IPC GPU memory.

    Do not construct directly — use Importer.open().

    Responsibilities:
    - Read IPC handles from SharedMemory (once at open)
    - Open handles via cudaIpcOpenMemHandle (once per connect)
    - Per-frame: acquire the next updated ring slot, wait on its IPC event,
      and return the frame as a typed ImportResult.

    Performance:
    - Per-frame (torch/cupy): < 1 μs (zero-copy pointer return)
    - Per-frame (numpy): ~300 μs–5 ms (GPU→CPU D2H copy)
    """

    def __init__(
        self,
        spec: ImportSpec,
        policy: ImportPolicy,
        cuda: ImporterCudaPort,
    ) -> None:
        """Internal constructor. Use Importer.open() instead."""
        self._spec = spec
        self._policy = policy
        self._cuda = cuda

        # The connection to the sender; it calls the three methods below for each ring.
        self._session = ReceiverSession(
            spec.shm_name,
            lambda: self._cuda,
            SessionConsumer(accept=self._check_spec, attach=self._build_views, detach=self._leave_ring),
            _RetryState(
                max_connect_attempts=policy.reconnect_max_attempts,
                backoff_intervals=policy.reconnect_backoff_frames,
            ),
            reconnects=policy.reconnect_enabled,
        )
        self._torch: TorchBuffers | None = None
        self._cupy: CupyBuffers | None = None
        self._numpy: NumpyBuffers | None = None

        # Cached backend instances — each holds only a back-ref to this Importer
        # plus (for torch/cupy) the per-call stream, refreshed in-place rather than
        # constructing a new object each frame.  Avoids one allocation per get_frame* call.
        self._numpy_backend: _NumpyBackend | None = None
        self._torch_backend: _TorchBackend | None = None
        self._cupy_backend: _CupyBackend | None = None

        # R5: resolved native wait backend (compiled _native_waiter extension,
        # built into this wheel on Windows; see _native_loader.py).
        # None until/unless _open_waits resolves one; re-resolved on every
        # connect and every producer restart, so none of them leaves a stale
        # backend/address behind. See _wait_for_slot().
        self._wait_backend: WaitBackend | None = None

        # write_idx whose wait already timed out in full; while it is still the pending
        # frame, later calls only re-check the event once instead of blocking again
        self._timed_out_write_idx: int | None = None
        # True once an event-open connect failure was logged at WARNING this streak
        self._event_open_warned = False
        self.frame_count = 0
        self.last_latency = 0.0
        # Slot meta of the last acquired frame (protocol v0.6): producer_frame, stream_id, ...
        self.last_slot_meta: SlotMeta = EMPTY_SLOT_META

        # NVML telemetry (attached after open() via attach_nvml_observer())
        self._nvml_observer: NVMLObserver | None = None

        # Performance metrics (debug mode)
        self.total_wait_event_time = 0.0
        self.total_get_frame_time = 0.0
        self.total_shm_read_us = 0.0
        self.total_wait_spin_us = 0.0
        self.total_wait_sleep_us = 0.0
        self.wait_spin_hits = 0
        self.wait_sleep_hits = 0

        # R1-adaptive: one-way latch state
        # _gpu_wait_active flips True once and stays True for the session.
        # Precompute the minimum sleeps needed to trigger (ceil of window × pct / 100).
        self._gpu_wait_active = False
        self._gpu_wait_latched_frame: int | None = None
        self._adaptive_frames = 0
        self._adaptive_sleeps = 0
        _w = policy.gpu_wait_adaptive_window
        _p = policy.gpu_wait_adaptive_sleep_pct
        self._adaptive_min_sleeps: int = max(1, -(-_w * _p // 100))  # ceil without math.ceil

    @classmethod
    def open(
        cls,
        spec: ImportSpec,
        *,
        policy: ImportPolicy | None = None,
        cuda: ImporterCudaPort | None = None,
    ) -> Importer:
        """Open a CUDA IPC channel and return a connected Importer.

        Args:
            spec:   Channel geometry, SHM routing, and timeout.
            policy: Behavioural knobs (spin-wait, D2H streams, etc.).
                    Defaults to ImportPolicy.from_env().
            cuda:   CUDA Port adapter. Defaults to CTypesCUDAAdapter (production).
                    Pass FakeCUDAAdapter() in tests to avoid requiring a GPU.

        Raises:
            FormatMismatchError: ``spec`` has a shape or dtype that is not the sender's.
        """
        if policy is None:
            policy = ImportPolicy.from_env()
        if cuda is None:
            from CUDAAdapters import CTypesCUDAAdapter

            cuda = CTypesCUDAAdapter.for_device(device=spec.device)

        imp = cls(spec, policy, cuda)
        try:
            imp._session.connect()
        except _CONNECT_ERRORS as e:
            if isinstance(e, FileNotFoundError):
                logger.error("SharedMemory %r not found — producer must be running first", spec.shm_name)
            # With a FormatMismatchError the caller's spec is wrong for this sender: waiting would hide it.
            if not policy.reconnect_enabled or isinstance(e, FormatMismatchError):
                raise
            imp._log_connect_failure(e, logging.INFO, "Producer not yet available (%s) — will retry on get_frame*()")
        return imp

    @classmethod
    def from_connection(
        cls,
        spec: ImportSpec,
        policy: ImportPolicy,
        conn: IPCConnection,
        fmt: Format,
        *,
        cuda: ImporterCudaPort | None = None,
        torch: Any | None = None,
        cupy: Any | None = None,
        numpy: Any | None = None,
        last_write_idx: int = 0,
    ) -> Importer:
        """Wrap an already-open IPCConnection into a connected Importer.

        Intended for GPU-free tests (pass a FakeCUDAAdapter-backed IPCConnection via
        ``fakes.make_connected_importer``) and for advanced callers that open a
        connection out-of-band.  Production code uses ``Importer.open()`` instead.

        Args:
            spec:           Channel geometry, SHM routing, and timeout (must match conn).
            policy:         Behavioural knobs (spin-wait, D2H streams, etc.).
            conn:           A live IPCConnection (dev_ptrs already opened). The Importer
                            takes ownership — ``conn.close()`` is called by
                            ``Importer.close()``.
            fmt:            Format describing the frame geometry and dtype.
            cuda:           CUDA adapter used for operations *after* the connection (e.g.
                            after a sender restart). Defaults to ``conn.cuda`` if not given,
                            which is always correct in production. Tests may pass
                            ``FakeCUDAAdapter()`` explicitly so that a restart uses a
                            proper fake rather than the MagicMock stored on the
                            connection.
            torch:          Pre-built TorchBuffers, or None (skips torch frame returns).
            cupy:           Pre-built CupyBuffers, or None (skips cupy frame returns).
            numpy:          Pre-built NumpyBuffers, or None (built lazily on first
                            ``get_frame_numpy()`` call).
            last_write_idx: The write-index this Importer should treat as already-consumed
                            at connect time (default 0). Pass a non-zero value to simulate
                            an Importer that has already seen some frames — useful in tests
                            that verify NO_FRAME / new-frame edge cases without private
                            attribute injection.
        """
        imp = cls(spec, policy, conn.cuda if cuda is None else cuda)
        imp._session.adopt(conn, fmt, last_write_idx)
        imp._torch = torch
        imp._cupy = cupy
        imp._numpy = numpy
        return imp

    # ------------------------------------------------------------------
    # Connection state, owned by the session
    #
    # These properties are for the code that runs at a connect, a restart or a status read.
    # The code that runs for each frame reads self._session: a property read is a Python call.
    # ------------------------------------------------------------------

    @property
    def _conn(self) -> IPCConnection | None:
        return self._session.conn

    @property
    def _format(self) -> Format | None:
        return self._session.fmt

    @property
    def _initialized(self) -> bool:
        return self._session.conn is not None

    @property
    def _last_write_idx(self) -> int:
        return self._session.last_write_idx

    @property
    def _retry(self) -> _RetryState | None:
        """The reconnect state. None while a lost sender is not looked for (reconnect_enabled=False)."""
        return self._session.retry if self._session.reconnects else None

    # ------------------------------------------------------------------
    # What the session calls for each ring of the sender (SessionConsumer)
    # ------------------------------------------------------------------

    def _check_spec(self, fmt: Format) -> None:
        """Refuse a sender that is not the one the ImportSpec asks for.

        Raises:
            FormatMismatchError: the spec asks for a shape or dtype that is not the
                sender's. A view with that geometry could read past the ring slot.
        """
        spec = self._spec
        shape = fmt.shape if spec.shape is None else tuple(spec.shape)
        dtype_str = fmt.dtype_str if spec.dtype is None else spec.dtype
        if shape != fmt.shape or dtype_str != fmt.dtype_str:
            raise FormatMismatchError(
                f"The sender on {spec.shm_name!r} publishes {fmt.shape} {fmt.dtype_str}, but ImportSpec asks for "
                f"{shape} {dtype_str} (height, width, channels). Leave out shape and dtype to follow the sender."
            )
        if spec.shape is None:
            logger.info("Auto-detected shape: %s", fmt.shape)
        if spec.dtype is None:
            logger.info("Auto-detected dtype: %s", fmt.dtype_str)

    def _build_views(self, conn: IPCConnection, fmt: Format) -> None:
        """Open the waits and build the torch and CuPy views of this ring. numpy follows with its first frame."""
        self._open_waits(conn)

        # Compares via layout_differs_from(), not Format.__eq__ — __eq__ would
        # false-positive when self._format is override-derived (kind=bits=flags=0
        # sentinels) against an SHM-derived fmt with real non-zero values.
        old_fmt = self._format  # None at a connect, the format before it at a restart
        if old_fmt is not None and fmt.layout_differs_from(old_fmt):
            logger.info("Format changed: %s %s → %s %s", old_fmt.shape, old_fmt.dtype_str, fmt.shape, fmt.dtype_str)
            self._close_numpy()

        # CPU-only torch: skip the views; get_frame() raises, numpy/CuPy still work.
        self._torch = TorchBuffers.build(conn, fmt, self._spec.device) if _torch_cuda_usable() else None
        # None for a dtype that CuPy does not have. The next supported dtype gets views again.
        self._cupy = _build_cupy_views(conn, fmt)
        self._timed_out_write_idx = None
        self._event_open_warned = False
        logger.info("Importer ready — device %d, shm=%r", self._spec.device, self._spec.shm_name)

    def _leave_ring(self) -> None:
        """Let go of the views, and of a D2H copy in flight, before the handles close."""
        self._torch = None
        self._cupy = None
        if self._numpy is not None:
            # An async D2H copy can be in flight, whose source is an IPC mapping that closes
            # now — drain before releasing it. Pipelined mode always leaves one. The other mode
            # leaves one when an exception (Ctrl+C) came between the copy and the wait for it.
            self._numpy.drain()
            # Re-prime so the first pipelined call of the new session returns NO_FRAME instead
            # of surfacing the dead session's last frame as NEW_FRAME.
            self._numpy.priming = self._numpy.pipelined

    def _open_waits(self, conn: IPCConnection) -> None:
        """Open the doorbell of the sender and resolve the native wait backend, as the policy asks."""
        # R5: the native wait backend needs the doorbell to reach its <10us target
        # (its block phase has nothing faster to wait on otherwise) — so wanting
        # native forces the doorbell open even if policy.doorbell is False.
        want_native = self._policy.wait_backend in ("auto", "native") and os.name == "nt"

        # R2: open the doorbell event if the policy (or R5 above) requests it
        if self._policy.doorbell or want_native:
            name = _doorbell.doorbell_event_name(self._spec.shm_name)
            conn.doorbell_handle = _doorbell.open_doorbell(name)
            if conn.doorbell_handle is not None:
                logger.info("Doorbell opened: %r", name)
            elif self._policy.doorbell:
                logger.warning(
                    "Doorbell event not found (producer not ready or not Windows); falling back to poll-sleep"
                )

        # R5: resolve the native wait backend now, while the doorbell is known — a
        # backend without a doorbell can't beat the Python fallback, so only
        # resolve when one was actually opened above.
        has_doorbell = conn.doorbell_handle is not None
        self._wait_backend = self._resolve_wait_backend() if (want_native and has_doorbell) else None
        if self._wait_backend is None and want_native and not self._policy.doorbell and has_doorbell:
            # Doorbell was opened speculatively for native only (policy.doorbell
            # was False) and native failed to resolve — don't leave a doorbell
            # handle open that nothing will wait on.
            _doorbell.close(conn.doorbell_handle)
            conn.doorbell_handle = None

    def _resolve_wait_backend(self) -> WaitBackend | None:
        """Best-effort resolve the native wait backend (cuda_link._native_waiter).

        Returns None on any failure (extension not built for this platform,
        this CUDA adapter can't supply a cudaEventQuery pointer, or the
        extension rejects it) — callers must treat None as "use the existing
        Python spin/sleep path", never as an error.

        The resolved function-pointer address is obtained from *this
        connection's own* CUDA adapter (`self._cuda`) and handed to the
        native module explicitly, rather than letting the native module
        rediscover cudart independently — a bare-name GetModuleHandle lookup
        there is not guaranteed to find the same cudart instance this
        process is actually using when more than one same-named cudart DLL
        is loaded from different directories. Diagnosed 2026-07-04 (PLAN-002
        R5): an earlier version of this seam resolved the wrong instance and
        silently misreported a genuinely-pending CUDA event as complete.
        """
        try:
            from cuda_link._native_loader import load_native_backend  # noqa: PLC0415
        except ImportError:
            logger.info("cuda_link._native_waiter not built for this platform; using Python wait path")
            return None
        try:
            fn_ptr = self._cuda.cudart_event_query_fn_ptr()
        except AttributeError:
            # e.g. FakeCUDAAdapter in tests — never expected in practice since
            # ImportPolicy.for_testing() forces wait_backend="python", but stay
            # defensive rather than raise.
            logger.info("CUDA adapter has no cudart_event_query_fn_ptr(); using Python wait path")
            return None
        try:
            backend = load_native_backend(fn_ptr)
        except RuntimeError as e:
            logger.info("Native wait backend unavailable (%s); using Python wait path", e)
            return None
        logger.info("Native wait backend engaged")
        return backend

    # ------------------------------------------------------------------
    # Reconnect helpers
    # ------------------------------------------------------------------

    def _log_connect_failure(self, exc: Exception, level: int, msg: str) -> None:
        """Log a failed connect at ``level``, except a failed IPC event open or an
        incompatible peer (other protocol version, same process).

        Those mean the producer is up but this consumer cannot use it, which retrying
        quietly would hide: warn on the first failure of a streak, then drop to DEBUG
        until a connect succeeds (``_build_views`` clears the flag).
        """
        persistent = isinstance(exc, (IPCEventOpenError, IncompatiblePeerError))
        if persistent and not self._event_open_warned:
            self._event_open_warned = True
            logger.warning("%s — will keep retrying", exc)
        elif persistent:
            logger.debug(msg, exc)
        else:
            logger.log(level, msg, exc)

    def request_immediate_reconnect(self) -> None:
        """Force the next get_frame*() call to attempt reconnection without waiting."""
        if self._retry is not None:
            self._retry.request_immediate_reconnect()

    def _on_no_frame(self, step: SessionStep) -> ImportOutcome:
        """Log what the session found in place of a new frame, and name it for the caller.

        Raises the FormatMismatchError of a connect or a restart: it is about the caller's spec.
        """
        if step.state is SessionState.NO_FRAME:
            return ImportOutcome.NO_FRAME
        if step.state in (SessionState.SHUTDOWN, SessionState.CRASHED):
            return self._on_sender_end(step.state)
        if step.error is not None:
            self._on_connect_failure(step)
        return ImportOutcome.RECONNECTING

    def _on_sender_end(self, state: SessionState) -> ImportOutcome:
        """The session let go of a sender that closed or crashed. Wait for the next one, or close."""
        if state is SessionState.CRASHED:
            logger.warning("Producer process ended without a clean close (crash or forced end)")
        else:
            logger.info("Producer shutdown detected")
        if self._session.reconnects:
            self._close_numpy()
            logger.info("Waiting for producer restart")
        else:
            self.close()
        return ImportOutcome.SHUTDOWN

    def _on_connect_failure(self, step: SessionStep) -> None:
        """Log a failed connect or restart, or raise it when only the caller can change it."""
        self._close_numpy()
        if isinstance(step.error, FormatMismatchError):
            raise step.error
        if step.state is SessionState.RESTARTED:
            self._log_connect_failure(
                step.error, logging.INFO, "Reinitialize failed (%s) — waiting for producer restart"
            )
            return
        self._log_connect_failure(step.error, logging.DEBUG, "Connect attempt failed: %s")
        if step.notice is BackoffNotice.WAITING:
            logger.info(
                "Waiting for producer... (attempt %d, next retry in %d frames)",
                self._session.retry.connect_attempts,
                self._session.retry.retry_interval_frames,
            )
        elif step.notice is BackoffNotice.NOW_SILENT:
            logger.warning("Producer not found. Will keep retrying silently.")

    # ------------------------------------------------------------------
    # Slot wait
    # ------------------------------------------------------------------

    def _adaptive_observe_wait(self, slept: bool) -> None:
        """Record one cpu-spin/sleep outcome and latch gpu-wait when the sleep rate crosses the threshold.

        Called from _wait_for_slot only — a no-op once latched or when the feature is disabled.
        The latch is one-way: once _gpu_wait_active is True it stays True for the session.
        """
        if not self._policy.torch_gpu_wait_adaptive or self._gpu_wait_active:
            return
        self._adaptive_frames += 1
        if slept:
            self._adaptive_sleeps += 1
        if self._adaptive_sleeps >= self._adaptive_min_sleeps:
            self._gpu_wait_active = True
            self._gpu_wait_latched_frame = self.frame_count
        elif self._adaptive_frames >= self._policy.gpu_wait_adaptive_window:
            # Full window passed without hitting the threshold — reset and keep watching.
            self._adaptive_frames = 0
            self._adaptive_sleeps = 0

    def _wait_for_slot(self, slot: int) -> float:
        """CPU-side wait until producer signals the slot event.

        Returns wait time in microseconds. Raises TimeoutError on timeout.
        """
        session = self._session
        conn = session.conn
        last_write_idx = session.last_write_idx
        policy = self._policy
        wait_start = time.perf_counter()
        deadline = wait_start + self._spec.timeout_ms / 1000

        # This frame already burned a full timeout_ms: look at the event once instead of
        # blocking again, so polling a stuck producer stays cheap.
        if self._timed_out_write_idx == last_write_idx and conn.ipc_events[slot]:
            if conn.cuda.query_event(conn.ipc_events[slot]):
                return (time.perf_counter() - wait_start) * 1_000_000
            raise ProducerTimeoutError(f"IPC event still not signaled (slot={slot})")

        evt = conn.ipc_events[slot]
        if not evt:
            conn.cuda.synchronize()
            return (time.perf_counter() - wait_start) * 1_000_000

        # R5: native wait backend — only engaged when resolved AND an open doorbell exists
        # (the backend needs both to reach its <10us target). Otherwise the Python loop
        # runs, so CUDALINK_WAIT_BACKEND=python (or any resolution failure) gives the
        # pre-R5 behavior exactly.
        if self._wait_backend is not None and conn.doorbell_handle is not None:
            # write_idx_addr (third argument) is 0: the native side has not read it since
            # the 2026-07-04 torn-frame fix, and the parameter stays only for its ABI.
            result = self._wait_backend.wait_slot(
                int(evt.value),
                int(conn.doorbell_handle),
                0,
                last_write_idx,
                policy.wait_spin_us,
                int(self._spec.timeout_ms),
            )
            status = result.status.name  # avoid importing WaitStatus in core
            waited_us = blocked_us = result.waited_us
            # READY_DOORBELL / READY_POLL / READY_LATE(retired) all count as blocked;
            # only READY_DOORBELL counts as a sleep for the adaptive gpu-wait latch.
            slept = status == "READY_DOORBELL"
        else:
            status, waited_us, blocked_us, slept = _python_wait_slot(
                conn.cuda.query_event, evt, wait_start, policy.wait_spin_us, deadline
            )

        if status == "TIMEOUT":
            raise ProducerTimeoutError(f"IPC event wait timed out after {self._spec.timeout_ms}ms (slot={slot})")
        if status == "READY_SPIN":
            self.total_wait_spin_us += waited_us
            self.wait_spin_hits += 1
            self._adaptive_observe_wait(False)
        else:
            self.total_wait_sleep_us += blocked_us
            self.wait_sleep_hits += 1
            self._adaptive_observe_wait(slept)
        return waited_us

    # ------------------------------------------------------------------
    # R2: Doorbell wait primitive
    # ------------------------------------------------------------------

    def wait_for_doorbell(self, timeout_ms: float) -> bool:
        """Block until the producer signals a new frame or timeout_ms elapses.

        Lost-wakeup-safe: before blocking the function checks whether a new
        frame has already arrived (write_idx advanced) and returns True
        immediately if so, consuming no signal from the kernel event.

        Returns:
            True  — a new frame *may* be waiting; caller should call get_frame().
            False — timed out, or doorbell is disabled / not opened / non-Windows.
                    Caller should fall back to its poll-sleep path.

        Notes:
            * The event is auto-reset and wakes ONE waiter. Another consumer of
              the same name (an In TOP, a `.tox` Receiver, a second Importer) can
              take a signal, so the wait runs in slices of _DOORBELL_SLICE_MS and
              polls write_idx after each: a taken signal costs one slice, not the
              whole timeout. Caller always re-checks with get_frame() after True.
            * Returns False immediately with ImportPolicy(doorbell=False), on non-Windows,
              or when the producer made no event (1.x, doorbell off) — the caller
              falls back to its poll-sleep path without any guards.
        """
        session = self._session
        conn = session.conn
        h = conn.doorbell_handle if conn is not None else None
        if h is None or not self._policy.doorbell:
            # Disabled / not opened / non-Windows → caller polls.  The handle is
            # also opened for the native wait backend, so policy.doorbell must be
            # checked here or a disabled doorbell would still block.
            return False

        # Early return: frame already arrived since last get_frame() call.
        last_write_idx = session.last_write_idx  # only get_frame*() moves it, not this wait
        cur = read_write_idx(conn.shm_handle.buf)
        if cur != 0 and cur != last_write_idx:
            return True

        if timeout_ms <= 0:
            return _doorbell.wait(h, 0)
        # Block in slices; auto-reset clears the event on wake. A slice that times out
        # polls write_idx (the signal may have gone to another consumer). The iteration
        # cap stops a failed wait (returns False at once) from spinning to the deadline.
        deadline = time.perf_counter() + timeout_ms / 1000.0
        for _ in range(int(timeout_ms / _DOORBELL_SLICE_MS) + 2):
            remaining_ms = (deadline - time.perf_counter()) * 1000.0
            if remaining_ms <= 0:
                break
            if _doorbell.wait(h, max(1, min(_DOORBELL_SLICE_MS, int(remaining_ms + 0.999)))):
                return True
            cur = read_write_idx(conn.shm_handle.buf)
            if cur != 0 and cur != last_write_idx:
                return True
        return False

    # ------------------------------------------------------------------
    # Frame consumers
    # ------------------------------------------------------------------

    def _consume_frame(self, backend: _FrameBackend) -> ImportResult:
        """Shared frame-consume core used by all get_frame* methods.

        Owns: _begin_frame preamble, backend.prepare(), outer NVTX push/pop,
        event_wait verbose_range, TimeoutError handling, frame_count increment,
        and debug telemetry. Backend owns: pre-NVTX buffer setup (prepare),
        event wait (wait), and frame materialisation (materialize).
        """
        early, read_slot, latency_ms, debug, frame_start = self._begin_frame()
        if early is not None:
            return early
        self.last_latency = latency_ms
        conn = self._session.conn

        pushed = False
        try:
            backend.prepare(self)

            _nvtx.push_range(backend.nvtx_slot_names[read_slot], backend.nvtx_color)
            pushed = True
            with _nvtx.verbose_range("cudalink.importer.event_wait", backend.nvtx_color):
                try:
                    wait_us = backend.wait(conn, read_slot)
                except TimeoutError:
                    return self._on_wait_timeout(read_slot)
                if debug:
                    self.total_wait_event_time += wait_us

            frame = backend.materialize(conn, read_slot)

            self._timed_out_write_idx = None
            self.frame_count += 1
            if debug:
                frame_time = (time.perf_counter() - frame_start) * 1_000_000
                self.total_get_frame_time += frame_time
                self._log_frame_stats(backend.backend_name, read_slot, conn)

            return ImportResult(outcome=ImportOutcome.NEW_FRAME, frame=frame)
        except Exception:
            self._session.give_back()  # never delivered, so the next call gets it again
            raise
        finally:
            if pushed:
                _nvtx.pop_range()

    def _on_wait_timeout(self, read_slot: int) -> ImportResult:
        """Give back a frame whose wait timed out and pick the outcome.

        The first timeout for a given write_idx reports TIMEOUT (and logs). While that
        same frame stays pending, ``_wait_for_slot`` only re-checks the event, so a
        repeat reports NO_FRAME without blocking or logging again.
        """
        timed_out_idx = self._last_write_idx
        state = self._session.give_back_unsignaled()
        if state is SessionState.CRASHED:
            return ImportResult(outcome=self._on_sender_end(state))
        if state is SessionState.NO_FRAME or self._timed_out_write_idx == timed_out_idx:
            return ImportResult(outcome=ImportOutcome.NO_FRAME)
        logger.error("Producer timeout — slot %d", read_slot)
        self._timed_out_write_idx = timed_out_idx
        return ImportResult(outcome=ImportOutcome.TIMEOUT)

    def _begin_frame(self) -> tuple:
        """Common preamble for all get_frame* methods.

        Returns ``(early_result, read_slot, latency_ms, debug, frame_start)``.
        When ``early_result`` is not None the caller must return it immediately.
        All three paths — torch, numpy, cupy — open with::

            early, read_slot, latency_ms, debug, frame_start = self._begin_frame()
            if early is not None:
                return early
            self.last_latency = latency_ms
        """
        debug = self._policy.debug
        frame_start = time.perf_counter() if debug else 0.0

        step = self._session.poll()
        if step.state is not SessionState.NEW_FRAME:
            return ImportResult(outcome=self._on_no_frame(step)), -1, 0.0, debug, frame_start

        self.last_slot_meta = step.meta
        producer_timestamp = step.meta.host_timestamp
        latency_ms = (time.perf_counter() - producer_timestamp) * 1000 if producer_timestamp > 0 else 0.0
        return None, step.slot, latency_ms, debug, frame_start

    def get_frame(self, stream: object | None = None) -> ImportResult:
        """Get current frame as a zero-copy torch.Tensor on GPU.

        Args:
            stream: Optional CUDA stream (torch.cuda.Stream, cupy.cuda.Stream,
                    or int). When provided, issues cudaStreamWaitEvent (GPU-side
                    ordering, non-blocking CPU). When None, the wait mode depends
                    on ImportPolicy.torch_gpu_wait:

                    False (default): CPU spins on cudaEventQuery then sleeps.
                        get_frame() blocks until the producer event fires.
                        ImportOutcome.TIMEOUT is raised after timeout_ms.

                    True (opt-in, CUDALINK_TORCH_GPU_WAIT=1): cudaStreamWaitEvent
                        on torch.cuda.current_stream(). CPU returns immediately;
                        the tensor is valid in **stream order**, not at return.
                        ImportOutcome.TIMEOUT is unreachable on this path —
                        a hung producer stalls the stream instead of raising.
                        See get_frame_cupy() for the same trade-off.

        Returns:
            ImportResult[torch.Tensor] with outcome NEW_FRAME, NO_FRAME,
            SHUTDOWN, RECONNECTING, or TIMEOUT.

        Raises:
            RuntimeError: torch is not installed, or torch has no usable CUDA
                (a CPU-only wheel, no CUDA device, or a failed CUDA probe).
                Use get_frame_numpy() or get_frame_cupy() in those cases.
            FormatMismatchError: the sender changed to a shape or dtype that is not the
                fixed one of the ImportSpec. A later call connects again when the sender
                is back at it.

        Frame lifetime:
            The tensor is a view of one slot of the producer's ring buffer, not a
            copy. The producer starts to write that slot again during its
            ``num_slots``-th next export (3 slots by default: less than 50 ms after
            the publish at 60 fps, and less from the time you get it). Read
            the tensor before then, or copy it with ``tensor.clone()`` to keep it
            longer. A read that takes longer shows a mix of two frames. A first
            read can be slow: torch builds its kernels on first use.
            close() and a reconnect (RECONNECTING) unmap all slots at once. A GPU
            read of an uncopied tensor after them, even with no new frame, can
            raise an illegal-address error that stops all later CUDA work.
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("torch is required for get_frame(). Use get_frame_numpy() instead.")
        if not _torch_cuda_usable():
            raise RuntimeError(
                f"get_frame() needs a CUDA build of torch, but torch {getattr(torch, '__version__', '?')} "
                "has no usable CUDA (CPU-only wheel, no CUDA device, or a failed CUDA probe). "
                "Install a CUDA torch build, or use get_frame_numpy() / get_frame_cupy() instead."
            )
        if self._torch_backend is None:
            self._torch_backend = _TorchBackend(self, stream)
        else:
            self._torch_backend._stream = stream
        return self._consume_frame(self._torch_backend)

    def get_frame_numpy(self) -> ImportResult:
        """Get current frame as a numpy ndarray (CPU; involves D2H copy).

        Returns:
            ImportResult[np.ndarray] with outcome NEW_FRAME, NO_FRAME,
            SHUTDOWN, RECONNECTING, or TIMEOUT.

        When ImportPolicy.d2h_pipelined is True the first call returns NO_FRAME
        (priming the back buffer) and each subsequent call returns the previous
        frame with +1 frame latency, hiding D2H copy time behind consumer CPU work.
        A producer restart re-primes: the first call after RECONNECTING returns
        NO_FRAME again rather than the previous session's last frame.

        The array is a host buffer that the importer uses again: the next call
        writes into it. close() and a format change free the buffer, so reading
        the array after them can crash the process. Use ``array.copy()`` to keep
        a frame past the next call or past close().
        """
        if not NUMPY_AVAILABLE:
            raise RuntimeError("numpy is required for get_frame_numpy()")
        if self._numpy_backend is None:
            self._numpy_backend = _NumpyBackend(self)
        result = self._consume_frame(self._numpy_backend)
        # pipelined path signals the priming call with frame=None; surface as NO_FRAME.
        if self._policy.d2h_pipelined and result.outcome is ImportOutcome.NEW_FRAME and result.frame is None:
            return ImportResult(outcome=ImportOutcome.NO_FRAME)
        return result

    def get_frame_cupy(self, stream: object | None = None) -> ImportResult:
        """Get current frame as a zero-copy CuPy ndarray on GPU.

        Args:
            stream: Optional CuPy/torch stream or int. When provided, issues
                    cudaStreamWaitEvent. When None, uses CuPy's current stream.

        Returns:
            ImportResult[cp.ndarray] with outcome NEW_FRAME, NO_FRAME,
            SHUTDOWN, or RECONNECTING.

        Frame lifetime:
            The array is a view of one ring slot, as for get_frame(). Read it
            before the producer starts its ``num_slots``-th next export, or copy
            it with ``arr.copy()``. CuPy compiles its kernels per dtype on first
            use, so the first read after open() can take longer than that.
            close() and a reconnect (RECONNECTING) unmap all slots at once; a GPU
            read of the array after them can raise an illegal-address error.

        Note:
            TIMEOUT is not reachable via this path — streamWaitEvent is a
            non-blocking CPU call; the stream waits on the GPU side. See
            _CupyBackend.wait() for details. Use get_frame() or
            get_frame_numpy() if producer-timeout detection is required.
        """
        if not CUPY_AVAILABLE:
            raise RuntimeError("cupy is required for get_frame_cupy(). Install: pip install cupy-cuda12x")
        if not _cupy_cuda_usable():
            raise RuntimeError(
                "get_frame_cupy() needs cupy to reach a CUDA device, but it cannot "
                "(no GPU, a driver too old for this cupy wheel, or a failed probe). "
                "Use get_frame_numpy() or get_frame() instead."
            )
        if self._cupy_backend is None:
            self._cupy_backend = _CupyBackend(self, stream)
        else:
            self._cupy_backend._stream = stream
        return self._consume_frame(self._cupy_backend)

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def _close_numpy(self) -> None:
        """Free the host buffer and the D2H streams of get_frame_numpy(). Idempotent."""
        if self._numpy is not None:
            self._numpy.close()
            self._numpy = None

    def close(self) -> None:
        """Release all CUDA and SHM resources. Idempotent."""
        self._session.close()
        self._close_numpy()
        logger.info("Importer closed")

    def __del__(self) -> None:
        # The numpy buffer can outlive the connection: after an exception that ended poll().
        if getattr(self, "_initialized", False) or getattr(self, "_numpy", None) is not None:
            self.close()

    def __enter__(self) -> Importer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_stream(self, stream: object) -> int:
        """Extract raw CUDA stream pointer from torch/cupy stream or int."""
        if isinstance(stream, int):
            return stream
        if TORCH_AVAILABLE and hasattr(stream, "cuda_stream"):
            return stream.cuda_stream
        if hasattr(stream, "ptr"):
            return stream.ptr
        raise TypeError(
            f"Unsupported stream type: {type(stream)}. Expected torch.cuda.Stream, cupy.cuda.Stream, or int."
        )

    def _log_frame_stats(self, mode: str, slot: int, conn: IPCConnection) -> None:
        n = self.frame_count
        if n > 0 and n % STATS_LOG_EVERY == 0:
            sync_mode = "GPU-Events" if all(conn.ipc_events) else "CPU-Sync"
            spin_hit_pct = 100.0 * self.wait_spin_hits / n if n > 0 else 0.0
            logger.debug(
                "Frame %d [%s/%s]: wait=%.1fus total=%.1fus latency=%.2fms "
                "spin_hit=%.0f%% avg_spin=%.1fus avg_sleep=%.1fus",
                n,
                mode,
                sync_mode,
                self.total_wait_event_time / n,
                self.total_get_frame_time / n,
                self.last_latency,
                spin_hit_pct,
                self.total_wait_spin_us / self.wait_spin_hits if self.wait_spin_hits > 0 else 0.0,
                self.total_wait_sleep_us / self.wait_sleep_hits if self.wait_sleep_hits > 0 else 0.0,
            )

    def is_ready(self) -> bool:
        """True when connected and all slot pointers are open."""
        if not self._initialized or self._conn is None:
            return False
        return len(self._conn.dev_ptrs) > 0 and all(ptr is not None for ptr in self._conn.dev_ptrs)

    @property
    def wait_backend_name(self) -> str:
        """Which wait path ``_wait_for_slot`` uses: ``"native"`` or ``"python"``.

        Resolved per-connection (re-resolved on every reconnect, see
        ``_open_waits``); reads ``"python"`` before the first successful
        connect and whenever the native sidecar failed to resolve.
        """
        return "native" if self._wait_backend is not None else "python"

    def attach_nvml_observer(self, observer: NVMLObserver) -> None:
        """Attach an NVMLObserver for GPU telemetry in get_stats()."""
        self._nvml_observer = observer

    def get_stats(self) -> dict[str, object]:
        """Return current importer statistics."""
        conn = self._conn
        dev_ptrs = conn.dev_ptrs if conn is not None else []
        num_slots = conn.num_slots if conn is not None else 0
        tensors = self._torch.tensors if self._torch is not None else []
        spec = self._spec

        stats: dict[str, object] = {
            "initialized": self._initialized,
            "shm_name": spec.shm_name,
            "shape": self._format.shape if self._format is not None else spec.shape,
            "dtype": self._format.dtype_str if self._format is not None else spec.dtype,
            "device": spec.device,
            "num_slots": num_slots,
            "frame_count": self.frame_count,
            "torch_available": TORCH_AVAILABLE,
            "numpy_available": NUMPY_AVAILABLE,
            "dev_ptrs": [f"0x{ptr.value:016x}" if ptr else "NULL" for ptr in dev_ptrs],
            "tensor_device": (
                str(tensors[0].device) if TORCH_AVAILABLE and tensors and tensors[0] is not None else "N/A"
            ),
            "wait_backend": self.wait_backend_name,
            "wait_spin_hits": self.wait_spin_hits,
            "wait_sleep_hits": self.wait_sleep_hits,
            "avg_spin_us": self.total_wait_spin_us / self.wait_spin_hits if self.wait_spin_hits > 0 else 0.0,
            "avg_sleep_us": self.total_wait_sleep_us / self.wait_sleep_hits if self.wait_sleep_hits > 0 else 0.0,
            "gpu_wait_active": self._gpu_wait_active,
            "gpu_wait_latched_frame": self._gpu_wait_latched_frame,
        }
        if self._nvml_observer is not None:
            stats["nvml"] = self._nvml_observer.snapshot()
        return stats
