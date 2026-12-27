# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
CUDA adapters — concrete implementations of CudaPort and ImporterCudaPort.

CTypesCUDAAdapter  — production adapter; thin delegation to CUDARuntimeAPI.
FakeCUDAAdapter    — in-memory adapter; no GPU required; for unit tests.

Both classes satisfy the CudaPort Protocol (exporter side) and the
ImporterCudaPort Protocol (importer side) structurally — the same two classes
serve both sides without any code duplication.
"""

from __future__ import annotations

import ctypes
from ctypes import c_void_p
from typing import Any

from .cuda_ipc_wrapper import CUDARuntimeAPI

# ---------------------------------------------------------------------------
# Production adapter
# ---------------------------------------------------------------------------


class CTypesCUDAAdapter:
    """CudaPort adapter backed by a real CUDARuntimeAPI instance.

    Delegates all CUDA operations to the underlying CUDARuntimeAPI via
    ``__getattr__``, satisfying ``CudaPort`` (and its alias ``ImporterCudaPort``)
    structurally without maintaining a mechanical list of one-line forwarders.

    Construction:
        adapter = CTypesCUDAAdapter.for_device(device=0)
        # or, when a singleton is already loaded:
        from cuda_link.cuda_ipc_wrapper import get_cuda_runtime
        adapter = CTypesCUDAAdapter(get_cuda_runtime(device=0))
    """

    def __init__(self, api: CUDARuntimeAPI) -> None:
        self._api = api

    @classmethod
    def for_device(cls, device: int = 0) -> CTypesCUDAAdapter:
        """Construct a production adapter bound to the given CUDA device."""
        from .cuda_ipc_wrapper import get_cuda_runtime

        return cls(get_cuda_runtime(device=device))

    def __getattr__(self, name: str) -> Any:
        """Delegate any attribute lookup to the underlying CUDARuntimeAPI.

        Called only when normal instance/class lookup fails — i.e., for any
        CUDARuntimeAPI method not explicitly defined here.  FakeCUDAAdapter is
        unaffected: it still satisfies CudaPort with its own explicit methods.

        The resolved attribute is cached on the instance dict so subsequent
        calls skip __getattr__ entirely (~0.1–0.2 µs per hot CUDA call saved).
        """
        attr = getattr(self._api, name)
        object.__setattr__(self, name, attr)  # cache: next lookup hits instance dict
        return attr


# ---------------------------------------------------------------------------
# Test adapter — helpers
# ---------------------------------------------------------------------------


class _FakePointerAttributes:
    """Minimal stand-in for cudaPointerAttributes in the test fake."""

    def __init__(self, type: int = 2, device: int = 0) -> None:
        self.type = type  # 2 = cudaMemoryTypeDevice
        self.device = device


class _FakeHandle:
    """Opaque handle sentinel used by FakeCUDAAdapter for events, streams, etc."""

    def __init__(self, tag: str, value: int = 0) -> None:
        self._tag = tag
        self.value = value  # a stream: the raw handle, as c_void_p.value of the real one
        self.done_after = 0  # an event: done when this many copies of the adapter have completed

    def __repr__(self) -> str:
        return f"<FakeHandle {self._tag}>"


class _FakeIpcHandle:
    """64-byte IPC handle sentinel (cudaIpcMemHandle_t / cudaIpcEventHandle_t shape).

    Both IPC handle types are 64 bytes but use different field names:
      cudaIpcMemHandle_t   → .internal  (c_byte * 64)
      cudaIpcEventHandle_t → .reserved  (c_byte * 64)
    This fake satisfies both so a single class covers both call sites.

    A receiver takes an all-zero memory handle as "not written yet" and waits, so ``internal`` is
    not zero. An all-zero event handle means "no event", which is right for this fake.
    """

    internal: bytes = b"\x01" * 64
    reserved: bytes = bytes(64)

    def __init__(self, tag: str) -> None:
        self._tag = tag

    def __repr__(self) -> str:
        return f"<FakeIpcHandle {self._tag}>"


# ---------------------------------------------------------------------------
# Test adapter
# ---------------------------------------------------------------------------


class FakeCUDAAdapter:
    """In-memory CudaPort / ImporterCudaPort for unit tests — no GPU, no ctypes DLL.

    Satisfies both CudaPort (exporter) and ImporterCudaPort (importer) structurally.

    Allocation tracking:
      - malloc() records allocations in self.allocations (ptr_int → size).
      - free() removes the entry and appends to self.freed.
      - After the test, assert len(adapter.allocations) == 0 to detect leaks.

    Importer-side IPC fakes:
      - ipc_open_mem_handle() records the handle in self.opened_mem_handles and
        returns a fake c_void_p pointer.
      - ipc_close_mem_handle() removes the entry from self.opened_mem_handles.
      - ipc_open_event_handle() returns a _FakeHandle sentinel.
      - query_event() returns True (event immediately ready), except with hold_copies.
      - synchronize() is a no-op.
      - malloc_host_alloc() allocates a real ctypes buffer (no real DMA pinning).
      - free_host() frees it.
      - host_register() / host_unregister() are no-ops.

    Failure injection:
      - Set fail_on_malloc_count = N to make the Nth malloc() call raise.
      - Set fail_on_stream_create = True to make create_stream / _with_priority raise.
      - Set fail_on_event_create = True to make create_ipc_event raise.
      - Set fail_ipc_capability = True to make check_ipc_capability() raise (simulates
        cudaDevAttrIpcEventSupport == 0).
      - Call fail_stream(code) to give the stream a CUDA error.

    Stream simulation:
      - Each stream has a handle value of its own in ``.value``.
      - Set hold_copies = True to keep each memcpy_async() copy queued until finish_copy() or a
        stream_synchronize(). The copies complete in order, as on one stream. query_event() is
        False while a copy that was queued before the record_event() of that event is queued.
      - queued_copies is the number of copies that are queued now; stream_waits counts the
        stream_synchronize() calls.

    Graph simulation:
      - graph_instantiate / graph_launch are no-ops (returns _FakeHandle).
      - graph_exec_memcpy_node_set_params_1d is a no-op.

    All handle objects are _FakeHandle instances — they satisfy isinstance checks
    but carry no CUDA state.
    """

    def __init__(self, device: int = 0) -> None:
        self.device = device
        self.allocations: dict[int, int] = {}  # ptr int → size
        self.freed: list[int] = []
        self._next_ptr = 0x1000_0000

        # Failure injection knobs
        self.fail_on_malloc_count: int | None = None
        self.fail_on_stream_create: bool = False
        self.fail_on_event_create: bool = False
        self.fail_ipc_capability: bool = False
        self._malloc_call_count = 0

        # Sticky-error simulation
        self._sticky_error: int = 0

        # Stream simulation
        self.hold_copies: bool = False
        self.stream_waits: int = 0
        self._next_stream = 0x5000
        self._copies_started = 0
        self._copies_done = 0
        self._stream_error: int = 0
        self._stream_error_calls: int | None = None  # None: each call

        # Recorded events: list of (event_tag, stream_tag) tuples
        self.recorded_events: list[tuple[str, str]] = []

        # float16_to_float32() calls: (dst, src, count, stream)
        self.float16_conversions: list[tuple] = []

        # IPC tracking (importer-side)
        self.opened_mem_handles: dict[int, Any] = {}  # fake_ptr_int → handle

        # Host pinned memory tracking (importer-side)
        self._host_allocs: dict[int, ctypes.Array] = {}  # ptr_int → ctypes buf

    def _alloc_ptr(self, size: int) -> int:
        ptr_int = self._next_ptr
        self._next_ptr += max(size, 4096)
        return ptr_int

    # --- Device ------------------------------------------------------------

    def get_device(self) -> int:
        return self.device

    def set_device(self, device: int) -> int:
        return 0  # no-op in fake; real impl saves/restores the driver-API context

    def restore_context(self, token: int) -> None:
        pass  # no-op in fake

    def peek_last_error(self) -> int:
        return self._sticky_error

    def clear_last_error(self) -> int:
        code, self._sticky_error = self._sticky_error, 0
        return code

    # --- Memory (device) ---------------------------------------------------

    def malloc(self, size: int) -> c_void_p:
        self._malloc_call_count += 1
        if self.fail_on_malloc_count is not None and self._malloc_call_count >= self.fail_on_malloc_count:
            raise RuntimeError(f"FakeCUDAAdapter: injected malloc failure on call {self._malloc_call_count}")
        ptr_int = self._alloc_ptr(size)
        self.allocations[ptr_int] = size
        return c_void_p(ptr_int)

    def free(self, dev_ptr: c_void_p) -> None:
        ptr_int = (dev_ptr.value if isinstance(dev_ptr, c_void_p) else int(dev_ptr)) or 0
        self.allocations.pop(ptr_int, None)
        self.freed.append(ptr_int)

    def memcpy_async(
        self,
        dst: c_void_p,
        src: c_void_p,
        count: int,
        kind: int,
        stream: Any,
    ) -> None:
        self._copies_started += 1
        if not self.hold_copies:
            self._copies_done = self._copies_started

    # --- float16 conversion --------------------------------------------------

    def load_float16_kernel(self, stream: Any) -> object:
        return None  # no-op in tests

    def float16_to_float32(self, dst: c_void_p, src: c_void_p, count: int, stream: Any) -> None:
        self.float16_conversions.append((dst.value, src.value, count, getattr(stream, "value", stream)))

    # --- Memory (host / pinned) --------------------------------------------

    def malloc_host_alloc(self, size: int, flags: int = 0x01) -> c_void_p:
        buf = (ctypes.c_ubyte * size)()
        ptr_int = ctypes.addressof(buf)
        self._host_allocs[ptr_int] = buf
        return c_void_p(ptr_int)

    def free_host(self, ptr: c_void_p) -> None:
        ptr_int = (ptr.value if isinstance(ptr, c_void_p) else int(ptr)) or 0
        self._host_allocs.pop(ptr_int, None)

    def host_register(self, ptr: int, size: int, flags: int = 0) -> None:
        pass  # no-op in tests

    def host_unregister(self, ptr: int) -> None:
        pass  # no-op in tests

    # --- Streams -----------------------------------------------------------

    @property
    def queued_copies(self) -> int:
        return self._copies_started - self._copies_done

    def finish_copy(self) -> None:
        """The oldest queued copy completes."""
        if not self.queued_copies:
            raise AssertionError("FakeCUDAAdapter: no copy is queued")
        self._copies_done += 1

    def fail_stream(self, code: int, calls: int | None = None) -> None:
        """record_event(), query_event() and stream_synchronize() latch *code* and raise.

        For the next *calls* calls, or for each call when None. A queued copy stays queued.
        fail_stream(0) ends the error, and so does a new stream: the error is on the old one.
        """
        self._stream_error = code
        self._stream_error_calls = calls

    def _raise_stream_error(self, call: str) -> None:
        if self._stream_error == 0 or self._stream_error_calls == 0:
            return
        if self._stream_error_calls is not None:
            self._stream_error_calls -= 1
        self._sticky_error = self._stream_error
        raise RuntimeError(f"FakeCUDAAdapter: injected CUDA error {self._stream_error} in {call}")

    def _new_stream(self, tag: str) -> _FakeHandle:
        if self.fail_on_stream_create:
            raise RuntimeError("FakeCUDAAdapter: injected stream creation failure")
        self.fail_stream(0)
        self._next_stream += 0x100
        return _FakeHandle(tag, value=self._next_stream)

    def create_stream(self, flags: int = 0x01) -> Any:
        return self._new_stream(f"stream:flags={flags:#x}")

    def create_stream_with_priority(self, flags: int = 0x01, priority: int | None = None) -> Any:
        return self._new_stream(f"stream:prio={priority}:flags={flags:#x}")

    def destroy_stream(self, stream: Any) -> None:
        pass

    def stream_wait_event(self, stream: Any, event: Any, flags: int = 0) -> None:
        pass

    def stream_synchronize(self, stream: Any) -> None:
        self.stream_waits += 1
        self._raise_stream_error("stream_synchronize")
        self._copies_done = self._copies_started

    def stream_query(self, stream: Any) -> bool:
        return not self.queued_copies

    def synchronize(self) -> None:
        pass

    # --- Events ------------------------------------------------------------

    def create_ipc_event(self) -> Any:
        if self.fail_on_event_create:
            raise RuntimeError("FakeCUDAAdapter: injected event creation failure")
        return _FakeHandle("ipc_event")

    def create_sync_event(self) -> Any:
        return _FakeHandle("sync_event")

    def ipc_get_event_handle(self, event: Any) -> Any:
        return _FakeIpcHandle("ipc_event_handle")

    def record_event(self, event: Any, stream: Any = None) -> None:
        self._raise_stream_error("record_event")
        if isinstance(event, _FakeHandle):
            event.done_after = self._copies_started
        event_tag = getattr(event, "_tag", str(event))
        stream_tag = getattr(stream, "_tag", str(stream)) if stream is not None else "default"
        self.recorded_events.append((event_tag, stream_tag))

    def record_event_external(self, event: Any, stream: Any) -> None:
        # Same tracking as record_event — the External flag is a CUDA graph-capture
        # detail that has no test-visible effect in the fake adapter.
        event_tag = getattr(event, "_tag", str(event))
        stream_tag = getattr(stream, "_tag", str(stream))
        self.recorded_events.append((event_tag, stream_tag))

    def destroy_event(self, event: Any) -> None:
        pass

    def query_event(self, event: Any) -> bool:
        self._raise_stream_error("query_event")
        return getattr(event, "done_after", 0) <= self._copies_done

    # --- IPC memory --------------------------------------------------------

    def ipc_get_mem_handle(self, dev_ptr: Any) -> Any:
        return _FakeIpcHandle("ipc_mem_handle")

    def ipc_open_mem_handle(self, handle: Any, flags: int = 1) -> c_void_p:
        ptr_int = self._alloc_ptr(4096)
        self.opened_mem_handles[ptr_int] = handle
        return c_void_p(ptr_int)

    def ipc_close_mem_handle(self, dev_ptr: c_void_p) -> None:
        ptr_int = (dev_ptr.value if isinstance(dev_ptr, c_void_p) else int(dev_ptr)) or 0
        self.opened_mem_handles.pop(ptr_int, None)

    def ipc_open_event_handle(self, handle: Any) -> Any:
        return _FakeHandle("ipc_event_from_handle")

    # --- Pointer attributes ------------------------------------------------

    def pointer_get_attributes(self, ptr: int) -> _FakePointerAttributes:
        return _FakePointerAttributes(type=2, device=self.device)

    # --- Error checking ----------------------------------------------------

    def check_sticky_error(self, context: str) -> None:
        if self._sticky_error != 0:
            raise RuntimeError(f"FakeCUDAAdapter: sticky error {self._sticky_error} after {context}")

    def check_ipc_capability(self, device: int | None = None) -> str | None:
        """Simulated IPC capability probe.

        Returns None (nothing to report) by default. Set
        ``fail_ipc_capability = True`` to simulate cudaDevAttrIpcEventSupport == 0
        (tests the Exporter.open() failure path without a real GPU).
        """
        if self.fail_ipc_capability:
            resolved_device = device if device is not None else self.device
            raise RuntimeError(f"FakeCUDAAdapter: simulated cudaDevAttrIpcEventSupport=0 for device {resolved_device}")
        return None

    # --- CUDA Graphs -------------------------------------------------------

    def get_runtime_version(self) -> int:
        return 12080  # simulate CUDA 12.8

    def stream_begin_capture(self, stream: Any, mode: int = 0) -> None:
        pass

    def stream_end_capture(self, stream: Any) -> Any:
        return _FakeHandle("graph_template")

    def graph_instantiate(self, graph: Any, flags: int = 0) -> Any:
        return _FakeHandle("graph_exec")

    def graph_launch(self, graph_exec: Any, stream: Any) -> None:
        pass

    def graph_destroy(self, graph: Any) -> None:
        pass

    def graph_exec_destroy(self, graph_exec: Any) -> None:
        pass

    def graph_get_nodes(self, graph: Any) -> list:
        return [_FakeHandle("memcpy_node")]

    def graph_exec_memcpy_node_set_params_1d(
        self,
        graph_exec: Any,
        node: Any,
        dst: Any,
        src: Any,
        count: int,
        kind: int,
    ) -> None:
        pass
