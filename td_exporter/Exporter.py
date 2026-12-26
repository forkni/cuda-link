# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
Exporter — deep module for zero-copy GPU frame export via CUDA IPC.

Public surface:
  Exporter.open(spec, *, policy, cuda) -> Exporter
  exporter.export(frame) -> FrameOutcome
  exporter.close() -> None
  exporter.record_source_sync(producer_stream_handle) -> None  (GPU-side ordering)

Context manager: ``with Exporter.open(...) as exp: ...``

**Producer-stream ordering** — the IPC stream is non-blocking and high-priority,
so the D2D memcpy is NOT automatically ordered after producer kernels.  Arm
ordering before export() via either:
  • GpuFrame(..., producer_stream=<raw stream handle>)
  • exporter.record_source_sync(<raw stream handle>)
PyTorch: ``torch.cuda.current_stream().cuda_stream``
CuPy:    ``cupy.cuda.get_current_stream().ptr``
Synchronous writers (e.g. cudaMemcpy H2D) may pass stream 0.
CUDALINK_EXPORT_SYNC=1 is NOT a substitute (post-launch sync ≠ pre-copy ordering).
Omitting ordering triggers a logger.warning (once per instance); set
ExportPolicy(require_source_sync=True) / CUDALINK_REQUIRE_SOURCE_SYNC=1 to raise.

See _exporter_port.py for FrameSpec, ExportPolicy, GpuFrame, FrameOutcome, CudaPort.
See _cuda_adapters.py for CTypesCUDAAdapter (production) and FakeCUDAAdapter (tests).
"""

from __future__ import annotations

import contextlib
import logging
import operator
import os
import sys
import threading
import time
import weakref
from collections import deque
from ctypes import c_void_p
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING

import Doorbell as _doorbell
import NVTXShim as _nvtx
import SenderDirectory as sender_directory
from CUDAAdapters import CTypesCUDAAdapter
from ExporterPort import (
    CudaPort,
    ExportPolicy,
    FrameOutcome,
    FrameSpec,
    GpuFrame,
)
from FrameProfile import STATS_LOG_EVERY, FrameProfile
from ActivationBarrier import CheckerBarrier
from CUDARuntimeTypes import (
    CUDART_GRAPHS_MIN_VERSION,
    CUDAGraph_t,
    CUDAGraphExec_t,
    CUDAGraphNode_t,
    CudaIpcError,
    CUDAStream_t,
    SenderConflictError,
)
from SenderDirectory import SenderKind
from SHMProtocol import (
    EMPTY_SLOT_META,
    IPC_HANDLE_SIZE,
    MAX_SLOTS,
    DtypeCodec,
    Metadata,
    SHMLayout,
    SlotMeta,
    bump_version,
    clear_shutdown,
    clear_slot,
    is_valid_num_slots,
    publish_frame,
    running_sender_pid,
    set_shutdown,
    write_header,
)

if TYPE_CHECKING:
    from NVMLObserver import NVMLObserver

logger = logging.getLogger(__name__)

# The Exporter of each shm_name in this process, from its name check on. The sender pid in the
# segment cannot tell two senders of one process apart (two sender COMPs in one TouchDesigner),
# so this is the check for that case. Weak: an Exporter dropped without close() does not block the name.
_OPEN_EXPORTERS: weakref.WeakValueDictionary[str, Exporter] = weakref.WeakValueDictionary()

# Seconds that the GPU buffers and the IPC events of a closed Exporter stay valid. A consumer
# closes its handles when it sees the shutdown flag, at its next poll. A use of a handle after
# the exporting process freed the memory or destroyed the event is undefined behavior (CUDA IPC
# docs). The C++ Out TOP has the same margin (cpp_top/src/core/retire_queue.h).
_IPC_CLOSE_GRACE_S = 0.1

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5
_STILL_ACTIVE = 259


def _process_is_running(pid: int) -> bool:
    """True when a process with this id exists and has not exited.

    The id can belong to a new, unrelated process when the system reused it. A process
    that this one may not query counts as running.
    """
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415 -- Windows only
        from ctypes import wintypes  # noqa: PLC0415

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return True
            return exit_code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        # OverflowError: the header field is 32 bits unsigned; a value above the system's
        # pid type is no process id.
        return False
    except PermissionError:
        return True
    return True


def _segment_conflict(shm_name: str, buf: memoryview) -> str | None:
    """Why the running sender of another process keeps us off this open segment; None when free."""
    try:
        sender_pid = running_sender_pid(buf)
    except (OSError, BufferError, IndexError, ValueError):
        return None  # an unreadable header names no sender
    if sender_pid not in (0, os.getpid() & 0xFFFFFFFF) and _process_is_running(sender_pid):
        return _process_conflict(shm_name, sender_pid)
    return None


def _process_conflict(shm_name: str, pid: int) -> str:
    """The refusal for a name that process *pid* holds; this process for a C++ Out TOP in it."""
    if pid == os.getpid():
        return _in_process_conflict(shm_name)
    return (
        f"SharedMemory {shm_name!r} already has a running sender (process {pid}); "
        "close that sender or use a different shm_name"
    )


def _in_process_conflict(shm_name: str) -> str:
    return f"SharedMemory {shm_name!r} already has a sender in this process; close it or use a different shm_name"


class _RetiredRing:
    """The GPU buffers and IPC events of a closed Exporter: a consumer can still have them open."""

    def __init__(self, shm_name: str, cuda: CudaPort, dev_ptrs: list, ipc_events: list) -> None:
        self.shm_name = shm_name
        self.free_at = time.monotonic() + _IPC_CLOSE_GRACE_S
        self._cuda = cuda
        self._dev_ptrs = dev_ptrs
        self._ipc_events = ipc_events

    def free(self) -> None:
        """Destroy the events and free the buffers (deadline-bounded parallel cudaFree)."""
        for event in self._ipc_events:
            if event:
                with contextlib.suppress(RuntimeError, OSError):
                    self._cuda.destroy_event(event)
        free_threads: list[tuple[threading.Thread, int]] = []
        for slot, dev_ptr in enumerate(self._dev_ptrs):
            if dev_ptr:

                def _free(ptr: c_void_p, s: int = slot) -> None:
                    with contextlib.suppress(RuntimeError, OSError):
                        self._cuda.free(ptr)
                        logger.debug("Freed GPU buffer slot %d", s)

                t = threading.Thread(target=_free, args=(dev_ptr,), daemon=True)
                t.start()
                free_threads.append((t, slot))

        deadline = time.perf_counter() + 0.5
        for t, slot in free_threads:
            remaining = deadline - time.perf_counter()
            t.join(timeout=max(remaining, 0.0))
            if t.is_alive():
                logger.warning("cudaFree slot %d timed out — receiver may not have closed the IPC handle.", slot)


# The rings that Exporter.close(wait=False) left behind, oldest first. For the process, not for
# one Exporter: the .tox Sender drops the Exporter, and often the engine that owned it.
_RETIRED_RINGS: deque[_RetiredRing] = deque()


def free_retired_rings(*, wait: bool = False) -> None:
    """Free the rings of ``Exporter.close(wait=False)`` whose grace period is over.

    Call it again and again (the .tox does at each frame start), from the thread that closes the
    Exporters. ``wait=True`` waits for the last ring too: for a caller that does not come back.
    """
    while _RETIRED_RINGS:
        remaining = _RETIRED_RINGS[0].free_at - time.monotonic()
        if remaining > 0:
            if not wait:
                return
            time.sleep(remaining)
        _RETIRED_RINGS.popleft().free()


def has_retired_ring(shm_name: str) -> bool:
    """True while a ring that was published on *shm_name* waits in ``free_retired_rings()``."""
    return any(ring.shm_name == shm_name for ring in _RETIRED_RINGS)


def sender_conflict(shm_name: str, kind: SenderKind = SenderKind.PYTHON) -> str | None:
    """Why ``Exporter.open()`` would refuse *shm_name* now; None when the name is free.

    Takes nothing and allocates nothing, so a refused sender can ask again and again. The
    text is the one of the ``SenderConflictError`` that ``open()`` raises. The caller must
    not hold the name itself.
    """
    if _OPEN_EXPORTERS.get(shm_name) is not None:
        return _in_process_conflict(shm_name)
    try:
        existing = SharedMemory(name=shm_name)
    except FileNotFoundError:
        pass
    else:
        try:
            conflict = _segment_conflict(shm_name, existing.buf)
        finally:
            existing.close()
        if conflict is not None:
            return conflict
    holder = sender_directory.name_holder(shm_name, kind)
    return None if holder is None else _process_conflict(shm_name, holder)


_NVTX_EXPORTER_SLOT_NAMES: tuple[str, ...] = _nvtx.slot_names("cudalink.exporter.slot")

_EXPORTER_PROFILE_REGIONS: tuple[str, ...] = (
    "stream_wait",
    "memcpy",
    "record_event",
    "shm_write",
    "export",
    "sync",
    "sticky_check",
    "flush_probe",
    "ptr_cache_miss",
)

# cudaEventWaitExternal (0x01) — passed to stream_wait_event() during graph capture
# so that waiting on source_sync_event (recorded OUTSIDE the capture on the producer
# stream) creates an external event-wait node rather than failing the capture.
# Mirrors CUDA_EVENT_WAIT_EXTERNAL from cuda_ipc_wrapper; defined locally to avoid a
# module-level import of the wrapper from the exporter.
_GRAPH_EVENT_WAIT_EXTERNAL: int = 0x01


def _read_hws_mode() -> str:
    try:
        import winreg  # noqa: PLC0415

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers")
        value, _ = winreg.QueryValueEx(key, "HwSchMode")
        winreg.CloseKey(key)
        return str(value)
    except (ImportError, OSError):
        # ImportError: winreg is Windows-only — non-Windows platforms have no
        # HwSchMode registry key, so the HWS state is simply unknown there.
        return "unknown"


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


def _coerce_device_ptr(ptr: object) -> int:
    """Return ``ptr`` as an int, or raise ValueError naming the offending value.

    Uses ``operator.index`` so only true integers (``int``, numpy ints, anything with
    ``__index__``) pass; ``int()`` would silently truncate a float or parse a string.
    """
    try:
        return operator.index(ptr)  # type: ignore[call-overload]
    except TypeError as exc:
        hint = " (pass .value)" if isinstance(ptr, c_void_p) else ""
        raise ValueError(f"export: frame.ptr must be an int device pointer, got {ptr!r}{hint}") from exc


class Exporter:
    """Deep module: zero-copy GPU frame export over a CUDA IPC ring buffer.

    Responsibilities:
    - Allocate a persistent GPU ring buffer (cudaMalloc, 2 MiB aligned).
    - Export IPC handles + metadata via SharedMemory (v0.5.0 protocol, once at open).
    - Per-frame: accept a GpuFrame, async D2D memcpy to ring slot, record IPC event.
    - 7-step close: shutdown signal → sync event → stream → SHM close → grace → events and buffers → unlink.

    Construction: always via Exporter.open() — the classmethod is the only valid
    constructor because ``__init__`` alone leaves the instance uninitialized.
    """

    def __init__(self, spec: FrameSpec, policy: ExportPolicy, cuda: CudaPort) -> None:
        if spec.dtype not in DtypeCodec.supported():
            raise ValueError(f"Unsupported dtype: {spec.dtype!r}. Must be one of {list(DtypeCodec.supported())}")
        if not is_valid_num_slots(spec.num_slots):
            raise ValueError(f"num_slots must be 1-{MAX_SLOTS}, got {spec.num_slots}")
        if spec.height <= 0 or spec.width <= 0:
            raise ValueError(f"height and width must be positive, got {spec.height}x{spec.width}")

        self._spec = spec
        self._policy = policy
        self._cuda = cuda

        self._initialized = False
        self._closed = False

        # GPU graphs state
        self._graphs_disabled: bool = False
        self._source_sync_recorded: bool = False
        self._graph_execs: list[CUDAGraphExec_t | None] = [None] * spec.num_slots
        self._graph_templates: list[CUDAGraph_t | None] = [None] * spec.num_slots
        self._graph_memcpy_nodes: list[CUDAGraphNode_t | None] = [None] * spec.num_slots
        # cache last src pointer per slot to skip redundant node-param updates
        self._graph_last_src: list[int | None] = [None] * spec.num_slots

        # CUDA handles (set during _initialize)
        self.ipc_stream = None
        self.source_sync_event = None
        self.dev_ptrs: list = [None] * spec.num_slots
        self.ipc_handles: list = [None] * spec.num_slots
        self.ipc_events: list = [None] * spec.num_slots
        self.ipc_event_handles: list = [None] * spec.num_slots
        self.write_idx: int = 0

        # R2: Win32 doorbell handle (set in _initialize when policy.doorbell=True)
        self._doorbell: object = None

        # SharedMemory
        self.shm_handle: SharedMemory | None = None
        itemsize = DtypeCodec.itemsize(spec.dtype)
        self.data_size: int = spec.height * spec.width * spec.channels * itemsize
        self.buffer_size: int = self.data_size  # 2 MiB-aligned in _initialize

        # Profiling
        self.frame_count: int = 0
        # Slot meta of the last published frame (protocol v0.6).
        self.last_slot_meta: SlotMeta = EMPTY_SLOT_META
        self._profile: FrameProfile = FrameProfile(_EXPORTER_PROFILE_REGIONS)

        # Cached layout offsets (set by _write_handles_to_shm)
        self._layout: SHMLayout = SHMLayout(spec.num_slots)
        self._shutdown_offset: int = self._layout.shutdown_offset

        # Device-affinity cache
        self._source_sync_device_warned: bool = False
        self._ptr_device_cache: set[int] = set()
        self._unordered_export_warned: bool = False

        # Activation barrier
        self._barrier = CheckerBarrier(enabled=policy.barrier_enabled, stale_ns=policy.barrier_stale_ns)

        # Place in the sender directory (ADR-0019), from the name check to the shutdown flag
        self._sender_kind: SenderKind = SenderKind.PYTHON
        self._name_claim: sender_directory.Claim | None = None

        # WDDM HWS mode (populated in _initialize; "unknown" until then)
        self._hws_mode: str = "unknown"

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def open(
        cls,
        spec: FrameSpec,
        *,
        policy: ExportPolicy | None = None,
        cuda: CudaPort | None = None,
        barrier: CheckerBarrier | None = None,
        sender_kind: SenderKind = SenderKind.PYTHON,
    ) -> Exporter:
        """Construct and fully initialize an Exporter. Raises on failure; leaves no half-state.

        Args:
            spec:    Frame geometry + SHM routing (FrameSpec).
            policy:  Behavioural knobs. None → ExportPolicy.from_env().
            cuda:    CudaPort adapter. None → CTypesCUDAAdapter.for_device(spec.device).
                     Pass a FakeCUDAAdapter() for unit tests.
            barrier: CheckerBarrier to use. None → construct from policy.
                     Pass CheckerBarrier(shm=FakeShmAdapter(...)) for unit tests.
            sender_kind: What list_senders() and the In TOP show for this sender. The .tox
                     Sender passes SenderKind.TOX.

        Returns:
            A ready-to-use Exporter.

        Raises:
            ValueError: dtype or num_slots invalid, or device mismatch.
            RuntimeError: CUDA or SHM allocation failed.
            SenderConflictError: a running sender holds spec.shm_name (a RuntimeError;
                raised before any GPU allocation).
            OSError: SHM create/open failed.
        """
        if policy is None:
            policy = ExportPolicy.from_env()
        if cuda is None:
            cuda = CTypesCUDAAdapter.for_device(spec.device)

        exp = cls(spec, policy, cuda)
        if barrier is not None:
            exp._barrier.close()
            exp._barrier = barrier
        exp._sender_kind = sender_kind
        try:
            exp._initialize()
        except Exception:
            exp._free_failed_open()
            raise
        return exp

    def _free_failed_open(self) -> None:
        """Release what an _initialize() that raised had already made.

        The .tox Sender opens the new size while its old ring is still allocated, so the GPU
        memory can end between two slots. The caller tries again: slots left behind here would
        take the room that the next try needs.
        """
        published = self._initialized  # it raised after the handles were written
        ring = _RetiredRing(self._spec.shm_name, self._cuda, self.dev_ptrs, self.ipc_events)
        self._do_cleanup(cuda_valid=False)  # not the GPU objects: a failed call latches its error
        if self.ipc_stream is None:
            return  # nothing is made before the stream
        if published:
            time.sleep(_IPC_CLOSE_GRACE_S)
        ring.free()
        if self.source_sync_event:
            with contextlib.suppress(RuntimeError, OSError):
                self._cuda.destroy_event(self.source_sync_event)
            self.source_sync_event = None
        with contextlib.suppress(RuntimeError, OSError):
            self._cuda.destroy_stream(self.ipc_stream)
        self.ipc_stream = None
        # As in close(): left latched, the error makes the first export() of the next Exporter fail.
        with contextlib.suppress(OSError, RuntimeError, AttributeError):
            self._cuda.clear_last_error()

    # ------------------------------------------------------------------
    # Initialization (called only from open())
    # ------------------------------------------------------------------

    def _check_existing_shm(self) -> None:
        """Reject a name that a running sender holds, or a live segment too small for this
        layout, before any GPU allocation. Then take the name (_give_name_back() undoes it).

        A second sender would write its IPC handles over the first one's (the open below
        attaches to an existing segment and then writes the header). Three cases:
        - an Exporter of this process on the same name (_OPEN_EXPORTERS);
        - a segment whose header names another process as its sender, with the shutdown
          flag clear, while that process still runs. A sender that closed set the flag; a
          sender that crashed left a pid that no longer runs. Both leave the name free;
        - a claim in the sender directory (ADR-0019). It also sees a sender that has no segment
          yet, and a C++ Out TOP of this process, whose segment names this process.

        The segment is not ours to unlink: another process may still hold it. (On POSIX
        with Python < 3.13 any attach registers the name with ``resource_tracker``, which
        unlinks it when this process exits; that applies to every attach in the package.)
        """
        name = self._spec.shm_name
        other = _OPEN_EXPORTERS.get(name)
        if other is not None and other is not self:
            raise SenderConflictError(_in_process_conflict(name))
        try:
            existing = SharedMemory(name=name)
        except FileNotFoundError:
            pass
        else:
            try:
                existing_size = existing.size
                conflict = _segment_conflict(name, existing.buf)
            finally:
                existing.close()
            if conflict is not None:
                raise SenderConflictError(conflict)
            required = self._layout.total_size
            if existing_size < required:
                raise RuntimeError(
                    f"Existing SharedMemory {self._spec.shm_name!r} is {existing_size} bytes but "
                    f"{required} are required for {self._spec.num_slots} slots; "
                    "close the other producer or use a different shm_name"
                )
        # Again, and in one step: a thread of this process can have opened the name since the top.
        if _OPEN_EXPORTERS.setdefault(name, self) is not self:
            raise SenderConflictError(_in_process_conflict(name))
        try:
            self._name_claim = sender_directory.claim(name, self._sender_kind)
        except sender_directory.NameHeldError as e:
            raise SenderConflictError(_process_conflict(name, e.pid)) from None

    def _give_name_back(self) -> None:
        """Undo _check_existing_shm(). Call it after the shutdown flag is set, not before."""
        if _OPEN_EXPORTERS.get(self._spec.shm_name) is self:
            del _OPEN_EXPORTERS[self._spec.shm_name]
        claim, self._name_claim = self._name_claim, None
        if claim is not None:
            claim.release()

    def _initialize(self) -> None:
        actual_device = self._cuda.get_device()
        if actual_device != self._spec.device:
            raise CudaIpcError(
                f"Device mismatch: requested device {self._spec.device} but CUDA context "
                f"is bound to device {actual_device}. Ensure no other code calls "
                "cudaSetDevice() with a different index before Exporter.open()."
            )
        logger.info("Loaded CUDA runtime on device %d", actual_device)
        self._check_existing_shm()

        # Raises only when the driver reports CUDA IPC as flatly unsupported on this
        # device; Windows WDDM (this project's normal, undocumented-but-validated
        # configuration — see docs/adr/0004-legacy-cuda-ipc-over-vmm.md) returns a
        # message here rather than raising. Logged before any IPC handle is minted so
        # a later error 400/801 has this context available.
        ipc_capability_note = self._cuda.check_ipc_capability()
        if ipc_capability_note:
            logger.info(ipc_capability_note)

        hws_mode = _read_hws_mode()
        logger.info("WDDM HwSchMode: %s (0=software, 2=hardware/GPU-P, unknown=non-Windows)", hws_mode)
        if hws_mode == "0":
            logger.warning(
                "[PERFORMANCE] WDDM Hardware-Accelerated GPU Scheduling is DISABLED "
                "(HwSchMode=0). Each cudaStreamSynchronize call adds ~0.6 ms of submission "
                "overhead. Enable HWS: Windows Settings → Display → Graphics → "
                "Hardware-Accelerated GPU Scheduling → On (requires reboot). "
                "See PROFILING.md §7 for details."
            )
        self._hws_mode = hws_mode
        with _nvtx.annotate(f"cudalink.startup.hws_mode={hws_mode}", "cyan"):
            pass

        if self.ipc_stream is None:
            if self._policy.high_priority_stream:
                self.ipc_stream = self._cuda.create_stream_with_priority(flags=0x01)
                logger.info("Created IPC stream (high-priority): %s", self.ipc_stream)
            else:
                self.ipc_stream = self._cuda.create_stream(flags=0x01)
                logger.info("Created IPC stream (normal-priority): %s", self.ipc_stream)
        else:
            logger.debug("Reusing IPC stream: %s", self.ipc_stream)

        if self.source_sync_event is None:
            self.source_sync_event = self._cuda.create_sync_event()
            logger.info("Created cross-stream source sync event")

        alignment = 2 * 1024 * 1024
        self.buffer_size = ((self.data_size + alignment - 1) // alignment) * alignment
        logger.info(
            "Buffer: %.1f KB data, %.1f KB aligned, %d slots",
            self.data_size / 1024,
            self.buffer_size / 1024,
            self._spec.num_slots,
        )

        # Switch to CUDA primary context before allocating IPC buffers.  TD's cook thread
        # may have entered TD's interop context (via top.cudaMemory / cudaGraphicsMap*)
        # between CUDARuntimeAPI.__init__ and here.  cudaMalloc in the interop context
        # mints IPC handles bound to that context; a second process (with its own primary
        # context) cannot open them (error 400).  We save the current context and restore
        # it after the alloc block so TD's interop machinery is unaffected.
        _ctx_token = self._cuda.set_device(self._spec.device)
        try:
            for slot in range(self._spec.num_slots):
                self.dev_ptrs[slot] = self._cuda.malloc(self.buffer_size)
                logger.info(
                    "Slot %d: allocated %.1f KB at 0x%016x", slot, self.buffer_size / 1024, self.dev_ptrs[slot].value
                )
                self.ipc_handles[slot] = self._cuda.ipc_get_mem_handle(self.dev_ptrs[slot])
                logger.debug("Slot %d: created IPC mem handle (64 bytes)", slot)
                self.ipc_events[slot] = self._cuda.create_ipc_event()
                self.ipc_event_handles[slot] = self._cuda.ipc_get_event_handle(self.ipc_events[slot])
                logger.debug("Slot %d: created IPC event (64 bytes)", slot)
        finally:
            # Bonus fix alongside #4 (cuda_ipc_wrapper.py primary-context refcount leak):
            # without this finally, a raise anywhere in the alloc loop above (e.g. malloc
            # OOM on a later slot) skipped restore_context() entirely, leaking the
            # set_device() retain and leaving TD's interop context un-restored.
            self._cuda.restore_context(_ctx_token)
        logger.info("Created %d IPC buffer slots with GPU-side sync", self._spec.num_slots)

        shm_size = self._layout.total_size
        try:
            self.shm_handle = SharedMemory(name=self._spec.shm_name)
            logger.info("Opened existing SharedMemory: %s", self._spec.shm_name)
        except FileNotFoundError:
            self.shm_handle = SharedMemory(name=self._spec.shm_name, create=True, size=shm_size)
            logger.info("Created SharedMemory: %s (%d bytes)", self._spec.shm_name, shm_size)

        # Metadata first: the version bump inside _write_handles_to_shm is the publish
        # point, so a consumer that sees the new version also sees the new metadata.
        self._write_metadata_to_shm()
        self._write_handles_to_shm()
        self._initialized = True

        if self._policy.doorbell:
            self._doorbell = _doorbell.create_doorbell(_doorbell.doorbell_event_name(self._spec.shm_name))
            if self._doorbell is not None:
                logger.info("Doorbell created: %r", _doorbell.doorbell_event_name(self._spec.shm_name))
            else:
                logger.warning("Doorbell creation failed; consumer will fall back to poll-sleep")

        if self._policy.use_graphs:
            try:
                rt_version = self._cuda.get_runtime_version()
            except (RuntimeError, OSError) as exc:
                rt_version = 0
                logger.warning("cudaRuntimeGetVersion failed (%s) — disabling graphs", exc)
            if rt_version >= CUDART_GRAPHS_MIN_VERSION:
                self._build_export_graphs()
            else:
                logger.warning(
                    "ExportPolicy.use_graphs=True ignored: cudart %d < %d "
                    "(cudaGraphInstantiateWithFlags requires 11.4+). "
                    "Falling back to legacy stream path.",
                    rt_version,
                    CUDART_GRAPHS_MIN_VERSION,
                )
                self._graphs_disabled = True

        logger.info("Initialization complete — ready for zero-copy GPU transfer")

    # ------------------------------------------------------------------
    # Protocol write helpers
    # ------------------------------------------------------------------

    def _write_handles_to_shm(self) -> None:
        if self.shm_handle is None or not all(self.ipc_handles):
            return
        # Before bump_version: the version fence covers the header, sender pid included.
        write_header(self.shm_handle.buf, self._spec.num_slots, os.getpid())
        for slot in range(self._spec.num_slots):
            mem_off = self._layout.mem_handle_offset(slot)
            evt_off = self._layout.event_handle_offset(slot)
            _mem_bytes = bytes(self.ipc_handles[slot].internal)
            logger.debug("Slot %d IPC mem handle prefix: %s...", slot, _mem_bytes[:16].hex())
            self.shm_handle.buf[mem_off : mem_off + IPC_HANDLE_SIZE] = _mem_bytes
            if self.ipc_event_handles[slot]:
                self.shm_handle.buf[evt_off : evt_off + IPC_HANDLE_SIZE] = bytes(self.ipc_event_handles[slot].reserved)
        clear_shutdown(self.shm_handle.buf, self._layout)
        # Last write: consumers re-read everything above when they see the new version.
        new_version = bump_version(self.shm_handle.buf)
        logger.info("Wrote IPC handles v%d to SharedMemory", new_version)

    def _write_metadata_to_shm(self) -> None:
        if self.shm_handle is None or self.data_size == 0:
            return
        kind, bits, flags = DtypeCodec.encode(self._spec.dtype)
        flags |= self._spec.extra_flags  # caller-provided flag bits (e.g. FLAGS_MONO_ALPHA)
        Metadata(
            width=self._spec.width,
            height=self._spec.height,
            num_comps=self._spec.channels,
            format_kind=kind,
            bits_per_comp=bits,
            flags=flags,
            data_size=self.data_size,
        ).pack_into(self.shm_handle.buf, self._layout)

    # ------------------------------------------------------------------
    # CUDA Graph helpers
    # ------------------------------------------------------------------

    def _build_export_graphs(self) -> None:
        placeholder_src = self.dev_ptrs[0]
        # ensure source_sync_event has a recorded state before capturing external
        # event-wait nodes.  cudaStreamWaitEvent(cudaEventWaitExternal) during capture
        # requires the waited event to already be in a "recorded" state (validated by
        # ipc_event_in_graph_probe [4/4]).  This one-time warm-up has no hot-path cost.
        if self.ipc_events[0]:
            self._cuda.record_event(self.source_sync_event, stream=self.ipc_stream)
            self._cuda.stream_synchronize(self.ipc_stream)
        for slot in range(self._spec.num_slots):
            ipc_event = self.ipc_events[slot]
            capture_started = False
            try:
                self._cuda.stream_begin_capture(self.ipc_stream, mode=2)
                capture_started = True
                if ipc_event:
                    # external wait on source_sync folds cross-stream ordering
                    # into the graph (no per-frame stream_wait_event submission).
                    self._cuda.stream_wait_event(self.ipc_stream, self.source_sync_event, _GRAPH_EVENT_WAIT_EXTERNAL)
                self._cuda.memcpy_async(
                    dst=self.dev_ptrs[slot],
                    src=placeholder_src,
                    count=self.data_size,
                    kind=3,
                    stream=self.ipc_stream,
                )
                if ipc_event:
                    # record IPC event with External flag inside the graph — folds
                    # the per-frame record_event into one graph_launch (3 → 1 WDDM submit).
                    self._cuda.record_event_external(ipc_event, self.ipc_stream)
                template_graph = self._cuda.stream_end_capture(self.ipc_stream)
                capture_started = False
                nodes = self._cuda.graph_get_nodes(template_graph)
                # 3-node graph: [EventWaitNode, MemcpyNode, EventRecordNode]
                # 1-node graph: [MemcpyNode] (fallback when ipc_event is falsy)
                expected = 3 if ipc_event else 1
                if len(nodes) != expected:
                    self._cuda.graph_destroy(template_graph)
                    kind = "Wait+Memcpy+EventRecord" if ipc_event else "Memcpy"
                    raise RuntimeError(f"Unexpected graph node count {len(nodes)} (expected {expected}: {kind}).")
                graph_exec = self._cuda.graph_instantiate(template_graph)
                self._graph_execs[slot] = graph_exec
                self._graph_templates[slot] = template_graph
                # graph_get_nodes returns nodes in capture order; memcpy is nodes[-2]
                # for the 3-node graph and nodes[0] for the 1-node fallback.
                self._graph_memcpy_nodes[slot] = nodes[-2] if ipc_event else nodes[0]
                if ipc_event:
                    logger.debug("Built export graph for slot %d (3-node: Wait+Memcpy+EventRecord)", slot)
                else:
                    logger.debug("Built export graph for slot %d (1-node: Memcpy)", slot)
            except (RuntimeError, OSError) as exc:
                if capture_started:
                    with contextlib.suppress(RuntimeError, OSError):
                        abandoned = self._cuda.stream_end_capture(self.ipc_stream)
                        self._cuda.graph_destroy(abandoned)
                logger.warning(
                    "CUDA Graph build failed for slot %d (%s) — "
                    "disabling graphs, falling back to legacy stream path. "
                    "Set ExportPolicy(use_graphs=False) to suppress.",
                    slot,
                    exc,
                )
                self._graphs_disabled = True
                self._destroy_export_graphs()
                self._clear_graph_error("build")
                return
        logger.info("CUDA export graphs built for %d slots (use_graphs=True)", self._spec.num_slots)

    def _clear_graph_error(self, phase: str) -> None:
        """Consume the CUDA error a failed graph build or launch latched.

        Without this, export()'s check_sticky_error() would raise on this and every
        later frame despite the legacy fallback. A truly sticky error re-latches on
        the legacy path and is still caught there.
        """
        cleared = self._cuda.clear_last_error()
        if cleared:
            logger.warning("Cleared latched CUDA error %d after graph-%s failure", cleared, phase)

    def _destroy_export_graphs(self) -> None:
        for slot, graph_exec in enumerate(self._graph_execs):
            if graph_exec is not None:
                with contextlib.suppress(RuntimeError, OSError):
                    self._cuda.graph_exec_destroy(graph_exec)
                self._graph_execs[slot] = None
        for slot, template in enumerate(getattr(self, "_graph_templates", [])):
            if template is not None:
                with contextlib.suppress(RuntimeError, OSError):
                    self._cuda.graph_destroy(template)
                self._graph_templates[slot] = None
        self._graph_memcpy_nodes = [None] * self._spec.num_slots
        self._graph_last_src = [None] * self._spec.num_slots  # reset src cache on graph rebuild

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def _ordering_armed(self) -> bool:
        """True when producer-stream ordering is fully in effect.

        Both conditions must hold: a source-sync event has been recorded on the
        producer stream AND the source_sync_event handle is valid.  Used as the
        single gate for stream_wait_event in both the graph and legacy copy paths.
        """
        return self._source_sync_recorded and self.source_sync_event is not None

    def record_source_sync(self, producer_stream_handle: int) -> None:
        """Record the cross-stream sync event on the producer's CUDA stream.

        Call this AFTER your GPU kernel writes to the source buffer and BEFORE export().
        The Exporter's IPC stream will then GPU-wait on this event before the D2D memcpy,
        preserving ordering without blocking the CPU.

        Equivalent to passing ``producer_stream=producer_stream_handle`` in GpuFrame —
        this method is provided for callers who prefer the two-step pattern.

        Args:
            producer_stream_handle: Raw stream handle as int.
                PyTorch: ``torch.cuda.current_stream().cuda_stream``
                CuPy:    ``cupy.cuda.get_current_stream().ptr``
        """
        if self.source_sync_event is not None:
            if not self._source_sync_device_warned:
                current_device = self._cuda.get_device()
                if current_device != self._spec.device:
                    msg = (
                        f"record_source_sync: current CUDA device ({current_device}) "
                        f"does not match exporter device ({self._spec.device}). "
                        "Call cudaSetDevice(device) before creating your producer stream. "
                        "Set ExportPolicy(strict_device=True) to raise instead of warn."
                    )
                    if self._policy.strict_device:
                        raise ValueError(msg)
                    logger.error(msg)
                    self._source_sync_device_warned = True
            self._cuda.record_event(self.source_sync_event, CUDAStream_t(producer_stream_handle))
            self._source_sync_recorded = True

    def export(self, frame: GpuFrame) -> FrameOutcome:
        """Export one frame via CUDA IPC ring buffer.

        Non-blocking on the steady path. Returns FrameOutcome rather than raising
        on backpressure.

        Args:
            frame: GpuFrame(ptr, size, producer_stream=None, producer_frame=None,
                   source_timestamp_us=0, stream_id=0).
                   ptr must be a device-resident pointer; size must equal the
                   FrameSpec geometry (height * width * channels * itemsize).
                   producer_stream, if given, triggers a GPU-side ordering event
                   before the D2D memcpy (replaces record_source_sync()).
                   producer_frame / source_timestamp_us / stream_id go into the
                   slot meta; producer_frame None publishes write_idx.

        Returns:
            PUBLISHED           — frame delivered to the ring buffer.
            SKIPPED_BARRIER     — activation barrier blocked this frame.
            FAILED              — unrecoverable error; caller should call close().

        Raises:
            ValueError: if ``ExportPolicy(require_source_sync=True)`` /
                ``CUDALINK_REQUIRE_SOURCE_SYNC=1`` and no producer-stream ordering
                has been armed (no ``producer_stream`` in GpuFrame and
                ``record_source_sync()`` not called).  In the default (warn-once)
                mode a ``logger.warning`` is emitted instead of raising.
        """
        if not self._initialized:
            logger.warning("Exporter not initialized")
            return FrameOutcome.FAILED
        if frame.size != self.data_size:
            logger.error("Size mismatch: expected %d, got %d", self.data_size, frame.size)
            return FrameOutcome.FAILED

        # Activation-barrier check
        if self._barrier.evaluate().should_skip:
            if self.shm_handle is not None:
                with contextlib.suppress(OSError, BufferError):
                    clear_shutdown(self.shm_handle.buf, self._layout)
            return FrameOutcome.SKIPPED_BARRIER

        profile = self._policy.export_profile
        _cuda = self._cuda
        frame_start = 0.0
        _t = 0.0
        _t_sync = 0.0
        _t_sticky = 0.0
        _t_fp = 0.0
        if profile:
            frame_start = time.perf_counter()

        _nvtx.push_range(_NVTX_EXPORTER_SLOT_NAMES[self.write_idx % self._spec.num_slots], "green")
        try:
            slot = self.write_idx % self._spec.num_slots

            # Handle producer_stream from GpuFrame (equivalent to record_source_sync)
            if frame.producer_stream is not None:
                self.record_source_sync(frame.producer_stream)

            # Warn (or raise) when no producer-stream ordering has been armed.
            # The D2D memcpy on the non-blocking high-priority IPC stream is NOT
            # ordered after producer kernels unless record_source_sync() / producer_stream
            # has been used.  Waiting on a never-recorded event is a CUDA no-op, so this
            # is a real race that can produce torn/gray frames silently.
            if not self._source_sync_recorded:
                _unordered_msg = (
                    "export: no producer-stream ordering is armed -- the D2D memcpy on the "
                    "(high-priority, non-blocking) IPC stream is NOT ordered after your "
                    "kernels and may read a half-written buffer (torn/gray frames). "
                    "Pass GpuFrame(..., producer_stream=<raw stream handle>) "
                    "(PyTorch: torch.cuda.current_stream().cuda_stream) or call "
                    "record_source_sync() before export(). "
                    "Set ExportPolicy(require_source_sync=True) / CUDALINK_REQUIRE_SOURCE_SYNC=1 "
                    "to raise instead of warn."
                )
                if self._policy.require_source_sync:
                    raise ValueError(_unordered_msg)
                if not self._unordered_export_warned:
                    logger.warning(_unordered_msg)
                    self._unordered_export_warned = True

            # Device-affinity pointer check (first appearance; capped cache)
            gpu_ptr_int = frame.ptr if isinstance(frame.ptr, int) else _coerce_device_ptr(frame.ptr)
            if gpu_ptr_int not in self._ptr_device_cache:
                self._profile.record("ptr_cache_miss", 1.0)
                attrs = _cuda.pointer_get_attributes(gpu_ptr_int)
                if attrs.type not in (2, 3):
                    msg = (
                        f"export: gpu_ptr 0x{gpu_ptr_int:016x} is not device/managed memory "
                        f"(type={attrs.type}). Pass a GPU-resident pointer."
                    )
                    if self._policy.strict_device:
                        raise ValueError(msg)
                    logger.error(msg)
                elif attrs.device != self._spec.device:
                    msg = (
                        f"export: gpu_ptr 0x{gpu_ptr_int:016x} belongs to device "
                        f"{attrs.device}, but exporter is bound to device {self._spec.device}."
                    )
                    if self._policy.strict_device:
                        raise ValueError(msg)
                    logger.error(msg)
                if len(self._ptr_device_cache) < 64:
                    self._ptr_device_cache.add(gpu_ptr_int)

            # --- Graph or legacy copy path ---
            if self._policy.use_graphs and not self._graphs_disabled:
                if profile:
                    _t = time.perf_counter()
                try:
                    # skip the CPU-only node-params update when src pointer
                    # is unchanged (same ring slot, same caller buffer).
                    if gpu_ptr_int != self._graph_last_src[slot]:
                        _cuda.graph_exec_memcpy_node_set_params_1d(
                            self._graph_execs[slot],
                            self._graph_memcpy_nodes[slot],
                            dst=self.dev_ptrs[slot],
                            src=c_void_p(gpu_ptr_int),
                            count=self.data_size,
                            kind=3,
                        )
                        self._graph_last_src[slot] = gpu_ptr_int
                    # stream_wait_event and record_event are captured inside the
                    # graph (Wait+Memcpy+EventRecord), so graph_launch is the only
                    # per-frame WDDM submission (3 → 1).  The legacy path below retains
                    # the original per-frame stream_wait_event + record_event calls.
                    _cuda.graph_launch(self._graph_execs[slot], self.ipc_stream)
                except (RuntimeError, OSError) as _graph_err:
                    logger.warning("Graph launch failed (%s) — disabling graphs, retrying via legacy path", _graph_err)
                    self._graphs_disabled = True
                    self._clear_graph_error("launch")
                    goto_legacy = True
                else:
                    goto_legacy = False
                if profile:
                    self._profile.record("memcpy", (time.perf_counter() - _t) * 1_000_000)
            else:
                goto_legacy = True

            if goto_legacy:
                if profile:
                    _t = time.perf_counter()
                if self._ordering_armed:
                    _cuda.stream_wait_event(self.ipc_stream, self.source_sync_event, 0)
                if profile:
                    self._profile.record("stream_wait", (time.perf_counter() - _t) * 1_000_000)
                    _t = time.perf_counter()
                with _nvtx.verbose_range("cudalink.exporter.memcpy", "green"):
                    _cuda.memcpy_async(
                        dst=self.dev_ptrs[slot],
                        src=c_void_p(gpu_ptr_int),
                        count=self.data_size,
                        kind=3,
                        stream=self.ipc_stream,
                    )
                if profile:
                    self._profile.record("memcpy", (time.perf_counter() - _t) * 1_000_000)
                    _t = time.perf_counter()
                with _nvtx.verbose_range("cudalink.exporter.record_event", "green"):
                    if self.ipc_events[slot]:
                        _cuda.record_event(self.ipc_events[slot], stream=self.ipc_stream)
                if profile:
                    self._profile.record("record_event", (time.perf_counter() - _t) * 1_000_000)

            if self._policy.export_sync or not self.ipc_events[slot]:
                if profile:
                    _t_sync = time.perf_counter()
                _cuda.stream_synchronize(self.ipc_stream)
                if profile:
                    self._profile.record("sync", (time.perf_counter() - _t_sync) * 1_000_000)

            if profile:
                _t_sticky = time.perf_counter()
            _cuda.check_sticky_error("export")
            if profile:
                self._profile.record("sticky_check", (time.perf_counter() - _t_sticky) * 1_000_000)

            if self._policy.flush_probe and not self._policy.export_sync:
                if profile:
                    _t_fp = time.perf_counter()
                with _nvtx.verbose_range("cudalink.exporter.flush_probe", "green"):
                    _cuda.stream_query(self.ipc_stream)
                if profile:
                    self._profile.record("flush_probe", (time.perf_counter() - _t_fp) * 1_000_000)

            if profile:
                _t = time.perf_counter()
            with _nvtx.verbose_range("cudalink.exporter.shm_write", "green"):
                self.write_idx += 1
                meta = SlotMeta(
                    host_timestamp=time.perf_counter(),
                    producer_frame=self.write_idx if frame.producer_frame is None else frame.producer_frame,
                    source_timestamp_us=frame.source_timestamp_us,
                    stream_id=frame.stream_id,
                )
                publish_frame(
                    self.shm_handle.buf,
                    self._layout,
                    self.write_idx,
                    host_timestamp=meta.host_timestamp,
                    producer_frame=meta.producer_frame,
                    source_timestamp_us=meta.source_timestamp_us,
                    stream_id=meta.stream_id,
                )
                self.last_slot_meta = meta
                if self._doorbell:
                    _doorbell.signal(self._doorbell)
            if profile:
                self._profile.record("shm_write", (time.perf_counter() - _t) * 1_000_000)

            self.frame_count += 1

            if profile:
                frame_time = (time.perf_counter() - frame_start) * 1_000_000
                self._profile.record("export", frame_time)
                if self.frame_count % STATS_LOG_EVERY == 0:
                    n = self.frame_count
                    avg_wait = self._profile.avg("stream_wait", n)
                    avg_memcpy = self._profile.avg("memcpy", n)
                    avg_record = self._profile.avg("record_event", n)
                    avg_sync = self._profile.avg("sync", n)
                    avg_sticky = self._profile.avg("sticky_check", n)
                    avg_fp = self._profile.avg("flush_probe", n)
                    avg_shm = self._profile.avg("shm_write", n)
                    avg_total = self._profile.avg("export", n)
                    avg_unacc = avg_total - (
                        avg_wait + avg_memcpy + avg_record + avg_sync + avg_sticky + avg_fp + avg_shm
                    )
                    logger.debug(
                        "Frame %d [PROFILE] memcpy=%.1fus record=%.1fus sync=%.1fus"
                        " sticky=%.1fus flush_probe=%.1fus shm=%.1fus unacc=%.1fus total=%.1fus",
                        n,
                        avg_memcpy,
                        avg_record,
                        avg_sync,
                        avg_sticky,
                        avg_fp,
                        avg_shm,
                        avg_unacc,
                        avg_total,
                    )

            return FrameOutcome.PUBLISHED

        except (OSError, RuntimeError):
            logger.exception("Export failed")
            return FrameOutcome.FAILED
        finally:
            _nvtx.pop_range()

    def close(self, *, wait: bool = True) -> None:
        """Shutdown the exporter and release all resources. Idempotent.

        Consumers get _IPC_CLOSE_GRACE_S to close their IPC handles before the GPU buffers are
        freed. By default this call waits for that time. With ``wait=False`` it returns at once,
        and the caller must call free_retired_rings() later: until then the buffers stay allocated.
        """
        if self._closed:
            return
        self._closed = True
        cuda_valid = self._is_cuda_context_valid()
        self._do_cleanup(cuda_valid=cuda_valid, wait=wait)
        if not cuda_valid:
            # The latched error is per thread and has done its work here: the GPU cleanup
            # was skipped. Left latched, it makes the first export() of the next Exporter on
            # this thread fail. A permanent error comes back on the next CUDA call.
            with contextlib.suppress(OSError, RuntimeError, AttributeError):
                self._cuda.clear_last_error()

    def _is_cuda_context_valid(self) -> bool:
        try:
            return self._cuda.peek_last_error() == 0
        except (OSError, RuntimeError, AttributeError):
            return False

    def _do_cleanup(self, *, cuda_valid: bool, wait: bool = True) -> None:
        """7-step shutdown. Called from close() and open() failure handler."""
        if not self._initialized and self.shm_handle is None:
            # No segment yet: give the name back and clean up any barrier SHM
            self._give_name_back()
            self._barrier.close()
            return

        if not cuda_valid:
            logger.warning("CUDA context already destroyed — skipping GPU cleanup")

        # STEP 1: Signal shutdown + zero IPC handles in SHM
        if self.shm_handle:
            try:
                set_shutdown(self.shm_handle.buf, self._layout)
                logger.info("Shutdown signal sent to consumer")
            except (OSError, BufferError) as e:
                logger.warning("Could not write shutdown signal: %s", e)
            # Wake a blocked consumer so it can observe the shutdown flag.
            if self._doorbell:
                _doorbell.signal(self._doorbell)
            try:
                for slot in range(self._spec.num_slots):
                    clear_slot(self.shm_handle.buf, self._layout, slot)
            except (OSError, BufferError) as e:
                logger.warning("Could not zero IPC handles: %s", e)
        self._give_name_back()

        # STEP 1b: Drain any in-flight async D2D before tearing down GPU resources.
        # An async export() may have returned with a memcpy still queued on the IPC stream;
        # destroying events/stream or freeing dev_ptrs underneath it races the copy → CUDA 719.
        if cuda_valid and self.ipc_stream:
            with contextlib.suppress(RuntimeError, OSError):
                self._cuda.stream_synchronize(self.ipc_stream)

        # STEP 1c: Destroy graph execs
        if cuda_valid and self._policy.use_graphs:
            self._destroy_export_graphs()

        # STEP 2: Destroy the sync event (no consumer has it, unlike the IPC events)
        if cuda_valid and self.source_sync_event:
            with contextlib.suppress(RuntimeError, OSError):
                self._cuda.destroy_event(self.source_sync_event)
            self.source_sync_event = None

        # STEP 3: Destroy IPC stream
        if cuda_valid and self.ipc_stream:
            with contextlib.suppress(RuntimeError, OSError):
                self._cuda.destroy_stream(self.ipc_stream)
            self.ipc_stream = None

        # STEP 4: Close SHM
        if self.shm_handle:
            with contextlib.suppress(OSError, BufferError):
                self.shm_handle.close()
            self.shm_handle = None

        # STEP 5: Grace period for the consumer to close its IPC handles
        # STEP 6: Destroy the IPC events and free the GPU buffers
        if cuda_valid:
            ring = _RetiredRing(self._spec.shm_name, self._cuda, self.dev_ptrs, self.ipc_events)
            if wait:
                time.sleep(_IPC_CLOSE_GRACE_S)
                ring.free()
            else:
                _RETIRED_RINGS.append(ring)

        # STEP 7: Unlink SHM (producer owns it)
        try:
            shm_temp = SharedMemory(name=self._spec.shm_name)
            shm_temp.close()
            shm_temp.unlink()
            logger.info("Unlinked SharedMemory")
        except FileNotFoundError:
            pass
        except (OSError, RuntimeError) as e:
            logger.warning("Could not unlink SharedMemory: %s", e)

        self._barrier.close()

        # R2: Close doorbell handle after barrier (all wakers done).
        if self._doorbell:
            _doorbell.close(self._doorbell)
            self._doorbell = None

        # Reset state — empty lists, not null-filled slots: Exporter.open() always
        # constructs a fresh instance, so these never need to be pre-sized here.
        self.dev_ptrs = []
        self.ipc_events = []
        self.ipc_handles = []
        self.ipc_event_handles = []
        self._initialized = False
        logger.info("Exporter closed")

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> Exporter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_initialized", False) and not getattr(self, "_closed", True):
            self.close()

    # ------------------------------------------------------------------
    # Status / telemetry
    # ------------------------------------------------------------------

    def is_ready(self) -> bool:
        """True if open() succeeded and close() has not been called."""
        return self._initialized and not self._closed and all(ptr is not None for ptr in self.dev_ptrs)

    def slot_copy_done(self, slot: int) -> bool:
        """Non-blocking: True when the copy last queued for ``slot`` has completed.

        For a producer that exports async (``export_sync=False``) and must keep the source
        buffer alive until the queued copy has read it. A slot with no IPC event is always
        done: export() blocks on the stream for such a slot.
        """
        event = self.ipc_events[slot] if 0 <= slot < len(self.ipc_events) else None
        if not event:
            return True
        return bool(self._cuda.query_event(event))

    def drain(self) -> None:
        """CPU-blocking wait until every copy queued on the IPC stream has completed.

        No-op on a closed Exporter: close() leaves ``ipc_stream`` set when the CUDA context
        was not valid, and that stream must not be used again.
        """
        if not self._closed and self.ipc_stream:
            self._cuda.stream_synchronize(self.ipc_stream)

    def recover(self) -> int:
        """Consume a latched CUDA error, then wait for the IPC stream. Returns a CUDA error code.

        0: no error is latched after the wait, so every queued copy has completed and the
        context is usable. Any other value: the error that is latched now (-1 when the code
        is not known, and on a closed Exporter, where nothing can be proved). A permanent
        error such as 719 comes back on the wait; an error that is not permanent does not.
        Does not raise.
        """
        if self._closed or not self.ipc_stream:
            return -1
        cuda = self._cuda
        try:
            cuda.clear_last_error()
            cuda.stream_synchronize(self.ipc_stream)
            return int(cuda.peek_last_error())
        except (OSError, RuntimeError):
            try:
                return int(cuda.peek_last_error()) or -1
            except (OSError, RuntimeError, AttributeError):
                return -1

    def attach_nvml_observer(self, observer: NVMLObserver) -> None:
        """Attach an NVMLObserver for GPU telemetry in get_stats()."""
        self._nvml_observer = observer

    def get_stats(self) -> dict:
        """Return a dict with current exporter state and frame-averaged metrics."""
        n = self.frame_count
        stats: dict = {
            "initialized": self._initialized,
            "closed": self._closed,
            "shm_name": self._spec.shm_name,
            "resolution": f"{self._spec.width}x{self._spec.height}x{self._spec.channels}",
            "dtype": self._spec.dtype,
            "num_slots": self._spec.num_slots,
            "data_size_kb": self.data_size / 1024,
            "buffer_size_mb": self.buffer_size / (1024 * 1024),
            "frame_count": n,
            "write_idx": self.write_idx,
            "hws_mode": self._hws_mode,
            "avg_memcpy_us": self._profile.avg("memcpy", n),
            "avg_total_us": self._profile.avg("export", n),
            "dev_ptrs": [f"0x{ptr.value:016x}" if ptr else "NULL" for ptr in self.dev_ptrs],
        }
        observer = getattr(self, "_nvml_observer", None)
        if observer is not None:
            stats["nvml"] = observer.snapshot()
        return stats
