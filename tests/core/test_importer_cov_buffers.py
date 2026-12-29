"""Coverage tests for TorchBuffers.build(), CupyBuffers.build(), and NumpyBuffers.

Builds IPCConnection scaffolds directly via fakes.make_fake_ipc_connection() and
calls the buffer factories/close() paths directly -- no real GPU or SHM required.
CuPy-touching code is exercised via unittest.mock.patch("cuda_link.importer.cp", ...)
matching the established pattern in tests/core/test_importer.py.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from fakes import make_connected_importer, make_fake_ipc_connection

from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link._importer_port import ImportOutcome
from cuda_link.importer import CupyBuffers, Format, NumpyBuffers, TorchBuffers, _NumpyBackend

# ---------------------------------------------------------------------------
# TorchBuffers.build()
# ---------------------------------------------------------------------------


def test_torch_buffers_build_raises_on_unsupported_dtype() -> None:
    conn, _, _ = make_fake_ipc_connection(num_slots=1, dev_ptr_style="c_void_p")
    # Bypass Format.from_overrides (which itself KeyErrors on a truly unknown
    # dtype via _numpy_dtype_for) -- construct the Format dataclass directly
    # so only DtypeCodec.typestr() inside TorchBuffers.build() sees the
    # unsupported string.
    fmt = Format(
        width=4,
        height=2,
        num_comps=2,
        kind=0,
        bits=0,
        flags=0,
        dtype_str="not_a_real_dtype",
        shape=(2, 2, 4),
        numpy_dtype=None,
        frame_nbytes=2 * 2 * 4 * 4,
    )

    with pytest.raises(ValueError, match="Unsupported dtype for torch"):
        TorchBuffers.build(conn, fmt)


def test_torch_buffers_build_raises_when_dev_ptr_not_initialized() -> None:
    conn, _, _ = make_fake_ipc_connection(num_slots=1, dev_ptr_style="none")
    fmt = Format.from_overrides((2, 2, 4), "uint8")

    with pytest.raises(RuntimeError, match="Device pointer for slot 0 not initialized"):
        TorchBuffers.build(conn, fmt)


def test_torch_buffers_build_bfloat16_uses_uint16_view_and_reinterprets(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch.as_tensor() is mocked so the fake c_void_p pointer never touches real CUDA --
    this must stay deterministic on both this GPU-equipped dev machine and a genuinely
    GPU-less CI runner.
    """
    conn, _, _ = make_fake_ipc_connection(num_slots=1, dev_ptr_style="c_void_p")
    fmt = Format.from_overrides((2, 2, 4), "bfloat16")

    mock_tensor = MagicMock()
    mock_viewed = MagicMock()
    mock_tensor.view.return_value = mock_viewed
    monkeypatch.setattr(torch, "as_tensor", lambda wrapper, device: mock_tensor)  # noqa: ARG005

    buffers = TorchBuffers.build(conn, fmt)

    assert buffers.tensors == [mock_viewed]
    mock_tensor.view.assert_called_once_with(torch.bfloat16)


@pytest.mark.parametrize(("device", "expected"), [(0, "cuda:0"), (1, "cuda:1")], ids=["device0", "device1"])
def test_torch_buffers_build_pins_the_ipc_device(monkeypatch: pytest.MonkeyPatch, device: int, expected: str) -> None:
    """A bare device="cuda" is torch's *current* device: with ImportSpec.device=1 and
    current device 0, torch would copy each frame to cuda:0 instead of viewing it.
    The views must name the ordinal the IPC handles were opened on."""
    conn, _, _ = make_fake_ipc_connection(num_slots=2, dev_ptr_style="c_void_p")
    fmt = Format.from_overrides((2, 2, 4), "uint8")
    devices: list[object] = []

    def _as_tensor(wrapper: object, device: object) -> MagicMock:  # noqa: ARG001
        devices.append(device)
        return MagicMock()

    monkeypatch.setattr(torch, "as_tensor", _as_tensor)

    TorchBuffers.build(conn, fmt, device)

    assert devices == [expected, expected]


# ---------------------------------------------------------------------------
# CupyBuffers.build()
# ---------------------------------------------------------------------------


def test_cupy_buffers_build_raises_for_bfloat16() -> None:
    conn, _, _ = make_fake_ipc_connection(num_slots=1, dev_ptr_style="c_void_p")
    fmt = Format.from_overrides((2, 2, 4), "bfloat16")

    with (
        patch("cuda_link.importer.cp", MagicMock()),
        patch("cuda_link.importer.CUPY_AVAILABLE", True),
        pytest.raises(ValueError, match="not supported by the CuPy consumer"),
    ):
        CupyBuffers.build(conn, fmt)


def test_cupy_buffers_build_raises_on_unsupported_cp_dtype() -> None:
    conn, _, _ = make_fake_ipc_connection(num_slots=1, dev_ptr_style="c_void_p")
    fmt = Format.from_overrides((2, 2, 4), "uint8")

    mock_cp = MagicMock()
    mock_cp.dtype.side_effect = TypeError("bad dtype")
    with (
        patch("cuda_link.importer.cp", mock_cp),
        patch("cuda_link.importer.CUPY_AVAILABLE", True),
        pytest.raises(ValueError, match="Unsupported dtype for CuPy"),
    ):
        CupyBuffers.build(conn, fmt)


def test_cupy_buffers_build_raises_when_dev_ptr_not_initialized() -> None:
    conn, _, _ = make_fake_ipc_connection(num_slots=1, dev_ptr_style="none")
    fmt = Format.from_overrides((2, 2, 4), "uint8")

    mock_cp = MagicMock()
    with (
        patch("cuda_link.importer.cp", mock_cp),
        patch("cuda_link.importer.CUPY_AVAILABLE", True),
        pytest.raises(RuntimeError, match="Device pointer for slot 0 not initialized"),
    ):
        CupyBuffers.build(conn, fmt)


def test_cupy_buffers_build_success_builds_one_array_per_slot() -> None:
    conn, _, _ = make_fake_ipc_connection(num_slots=2, dev_ptr_style="c_void_p")
    fmt = Format.from_overrides((2, 2, 4), "uint8")

    mock_cp = MagicMock()
    mock_cp.dtype.return_value = "uint8"
    with patch("cuda_link.importer.cp", mock_cp), patch("cuda_link.importer.CUPY_AVAILABLE", True):
        buffers = CupyBuffers.build(conn, fmt)

    assert len(buffers.arrays) == 2
    assert mock_cp.cuda.UnownedMemory.call_count == 2
    assert mock_cp.ndarray.call_count == 2
    # Each slot's own dev_ptr must be threaded through individually -- not
    # slot 0's pointer reused for every slot. dev_ptr_style="c_void_p" gives
    # slot 0 -> 0x1000, slot 1 -> 0x2000 (see fakes.make_fake_ipc_connection).
    mock_cp.cuda.UnownedMemory.assert_any_call(0x1000, fmt.frame_nbytes, owner=conn)
    mock_cp.cuda.UnownedMemory.assert_any_call(0x2000, fmt.frame_nbytes, owner=conn)
    # Every ndarray view must use the resolved shape/dtype, regardless of slot.
    for args, kwargs in mock_cp.ndarray.call_args_list:
        assert args == (fmt.shape,)
        assert kwargs["dtype"] == "uint8"


# ---------------------------------------------------------------------------
# NumpyBuffers.build() -- allocation ladder
# ---------------------------------------------------------------------------


def _fmt(shape=(2, 2, 4), dtype="uint8") -> Format:
    return Format.from_overrides(shape, dtype)


def test_numpy_buffers_build_raises_for_dtype_with_no_numpy_representation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bfloat16 without ml_dtypes -> numpy_dtype is None -> explicit ValueError.

    ml_dtypes may or may not be installed in the ambient environment (it's an
    optional dependency), so force the "absent" branch of _numpy_dtype_for()'s
    inline `import ml_dtypes` by making that import raise ImportError -- this
    is the documented sys.modules[name] = None technique, not a real removal.
    """
    monkeypatch.setitem(sys.modules, "ml_dtypes", None)
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    fmt = _fmt(dtype="bfloat16")
    assert fmt.numpy_dtype is None

    with pytest.raises(ValueError, match="NumPy consumer cannot be used"):
        NumpyBuffers.build(conn, fmt, num_streams=1)


def test_numpy_buffers_build_pinned_alloc_success() -> None:
    cuda = FakeCUDAAdapter()
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1)

    assert nb.pinned_memory_available is True
    assert nb.front.pinned_ptr is not None
    assert nb.buffer.shape == fmt.shape
    nb.close()


def test_numpy_buffers_build_falls_back_to_host_register_when_malloc_host_fails() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1, allow_pageable=True)

    assert nb.front.pinned_ptr is None
    assert nb.front.registered is True
    assert nb.pinned_memory_available is True
    nb.close()


def test_numpy_buffers_build_falls_back_to_pageable_when_both_fail() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    cuda.host_register = MagicMock(side_effect=OSError("register failed"))
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1, allow_pageable=True)

    assert nb.front.pinned_ptr is None
    assert nb.front.registered is False
    assert nb.pinned_memory_available is False
    assert isinstance(nb.buffer, np.ndarray)
    nb.close()


def test_numpy_buffers_build_raises_when_pinned_fails_and_pageable_disallowed() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    with pytest.raises(RuntimeError, match="Pinned-memory allocation failed"):
        NumpyBuffers.build(conn, fmt, num_streams=1, allow_pageable=False)


def test_numpy_buffers_build_multi_stream_creates_chunk_plan() -> None:
    cuda = FakeCUDAAdapter()
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt(shape=(4, 4, 4))

    nb = NumpyBuffers.build(conn, fmt, num_streams=2)

    assert nb.num_streams == 2
    assert len(nb.chunk_plan) == 2
    assert len(nb.d2h_streams) == 2
    nb.close()


def test_numpy_buffers_build_high_priority_streams() -> None:
    fake_cuda = FakeCUDAAdapter()
    cuda = MagicMock(wraps=fake_cuda)
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1, high_priority=True)

    assert nb.primary_stream is not None
    # high_priority=True must route through create_stream_with_priority, not
    # the plain create_stream() path -- FakeCUDAAdapter returns a non-None
    # handle from both, so "primary_stream is not None" alone can't tell them
    # apart. Pin the actual call to catch a regression that silently ignores
    # the flag.
    cuda.create_stream_with_priority.assert_called_once_with(flags=0x01)
    cuda.create_stream.assert_not_called()
    nb.close()


# ---------------------------------------------------------------------------
# NumpyBuffers.build() -- pipelined back-buffer ladder
# ---------------------------------------------------------------------------


def test_numpy_buffers_build_pipelined_back_buffer_from_pinned() -> None:
    cuda = FakeCUDAAdapter()
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1, pipelined=True)

    assert nb.pipelined is True
    assert nb.priming is True
    assert nb.back.pinned_ptr is not None
    assert nb.back_buffer is not None
    nb.close()


def test_numpy_buffers_build_pipelined_back_buffer_from_host_register() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1, pipelined=True, allow_pageable=True)

    assert nb.front.pinned_ptr is None
    assert nb.front.registered is True
    assert nb.back.registered is True
    assert nb.back_buffer is not None
    nb.close()


def test_numpy_buffers_build_pipelined_back_buffer_pageable_fallback() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    cuda.host_register = MagicMock(side_effect=OSError("register failed"))
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()

    nb = NumpyBuffers.build(conn, fmt, num_streams=1, pipelined=True, allow_pageable=True)

    assert nb.front.pinned_ptr is None
    assert nb.front.registered is False
    assert isinstance(nb.back_buffer, np.ndarray)
    nb.close()


# ---------------------------------------------------------------------------
# NumpyBuffers.build() -- a failed step leaves nothing behind
# ---------------------------------------------------------------------------


class _HeldCUDA(FakeCUDAAdapter):
    """Knows which streams and host blocks are held, and fails the calls that a test names.

    ``fail_at`` maps a method name to the numbers of its calls (from 1) that raise. As in CUDA, the
    error code of a failed call stays until clear_last_error().
    """

    def __init__(self, fail_at: dict[str, set[int]] | None = None) -> None:
        super().__init__()
        self.fail_at = fail_at or {}
        self.calls: dict[str, int] = {}
        self.streams: list[object] = []
        self.registered: set[int] = set()

    @property
    def held(self) -> tuple[int, int, int]:
        """(streams, pinned blocks, registered arrays)"""
        return len(self.streams), len(self._host_allocs), len(self.registered)

    def _count(self, method: str) -> None:
        self.calls[method] = self.calls.get(method, 0) + 1
        if self.calls[method] in self.fail_at.get(method, ()):
            self._sticky_error = 2
            raise RuntimeError(f"injected {method} failure")

    def create_stream(self, flags: int = 0x01) -> object:
        self._count("create_stream")
        self.streams.append(super().create_stream(flags))
        return self.streams[-1]

    def create_stream_with_priority(self, flags: int = 0x01, priority: int | None = None) -> object:
        self._count("create_stream_with_priority")
        self.streams.append(super().create_stream_with_priority(flags, priority))
        return self.streams[-1]

    def destroy_stream(self, stream: object) -> None:
        self.streams.remove(stream)
        self._count("destroy_stream")

    def malloc_host_alloc(self, size: int, flags: int = 0x01) -> object:
        self._count("malloc_host_alloc")
        return super().malloc_host_alloc(size, flags)

    def free_host(self, ptr: object) -> None:
        assert ptr.value in self._host_allocs, "free_host() of a block that is not held"
        super().free_host(ptr)
        self._count("free_host")

    def host_register(self, ptr: int, size: int, flags: int = 0) -> None:
        self._count("host_register")
        self.registered.add(ptr)

    def host_unregister(self, ptr: int) -> None:
        self.registered.remove(ptr)
        self._count("host_unregister")

    def stream_synchronize(self, stream: object) -> None:
        super().stream_synchronize(stream)
        self._count("stream_synchronize")

    def ipc_close_mem_handle(self, dev_ptr: object) -> None:
        super().ipc_close_mem_handle(dev_ptr)
        self._count("ipc_close_mem_handle")

    def destroy_event(self, event: object) -> None:
        super().destroy_event(event)
        self._count("destroy_event")


@pytest.mark.parametrize(
    ("fail_at", "build_kwargs"),
    [
        pytest.param({"create_stream": {3}}, {}, id="stream"),
        pytest.param({"create_stream_with_priority": {2}}, {"high_priority": True}, id="priority-stream"),
        pytest.param({"malloc_host_alloc": {1}}, {}, id="front-pinned"),
        pytest.param({"malloc_host_alloc": {2}}, {"pipelined": True}, id="back-pinned"),
        pytest.param(
            {"malloc_host_alloc": {1}, "host_register": {2}},
            {"pipelined": True, "allow_pageable": True},
            id="back-registered",
        ),
        pytest.param({"malloc_host_alloc": {1}, "destroy_stream": {1}}, {}, id="front-pinned-and-the-cleanup"),
    ],
)
def test_numpy_buffers_build_failure_leaves_nothing_held(
    fail_at: dict[str, set[int]], build_kwargs: dict[str, bool]
) -> None:
    cuda = _HeldCUDA(fail_at)
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda

    with pytest.raises(RuntimeError, match="injected"):
        NumpyBuffers.build(conn, _fmt(), num_streams=3, **build_kwargs)

    assert cuda.held == (0, 0, 0)
    assert cuda.peek_last_error() == 0


@pytest.mark.parametrize(
    ("fail_at", "message"),
    [
        pytest.param({}, "Allocated portable pinned", id="front-pinned"),
        pytest.param({"malloc_host_alloc": {1}}, "cudaHostRegister succeeded", id="front-registered"),
        pytest.param({}, "Allocated pipelined", id="back-pinned"),
        pytest.param({"malloc_host_alloc": {1}}, "Allocated pipelined", id="back-registered"),
    ],
)
def test_numpy_buffers_build_ctrl_c_in_a_log_call_leaves_nothing_held(
    fail_at: dict[str, set[int]], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C comes while build() logs that a buffer exists: that buffer must go too."""
    cuda = _HeldCUDA(fail_at)
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda

    def log(text: str, *_args: object) -> None:
        if text.startswith(message):
            raise KeyboardInterrupt(text)

    monkeypatch.setattr("cuda_link.importer.logger", MagicMock(debug=log, info=log))

    with pytest.raises(KeyboardInterrupt, match=message):
        NumpyBuffers.build(conn, _fmt(), num_streams=2, pipelined=True, allow_pageable=True)

    assert cuda.held == (0, 0, 0)


def test_numpy_buffers_build_ctrl_c_in_the_last_step_leaves_nothing_held(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = _HeldCUDA()
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    monkeypatch.setattr(NumpyBuffers, "__init__", MagicMock(side_effect=KeyboardInterrupt("last step")))

    with pytest.raises(KeyboardInterrupt, match="last step"):
        NumpyBuffers.build(conn, _fmt(), num_streams=2, pipelined=True)

    assert cuda.held == (0, 0, 0)


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt], ids=["error", "ctrl-c"])
@pytest.mark.parametrize("failing_view", [1, 2], ids=["front", "back"])
def test_numpy_buffers_build_failure_after_the_allocation_leaves_nothing_held(
    failing_view: int, error: type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The array over a pinned block fails, or Ctrl+C comes, after the block exists: the block must go too."""
    cuda = _HeldCUDA()
    cuda._sticky_error = 719  # of an older copy: no call of build() failed, so it must stay
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    views: list[object] = []
    real_frombuffer = np.frombuffer

    def frombuffer(*args: object, **kwargs: object) -> np.ndarray:
        views.append(args)
        if len(views) == failing_view:
            raise error("injected view failure")
        return real_frombuffer(*args, **kwargs)

    monkeypatch.setattr("cuda_link.importer.np.frombuffer", frombuffer)

    with pytest.raises(error, match="injected view failure"):
        NumpyBuffers.build(conn, _fmt(), num_streams=2, pipelined=True)

    assert cuda.held == (0, 0, 0)
    assert cuda.peek_last_error() == 719


@pytest.mark.parametrize(
    ("fail_at", "held"),
    [
        pytest.param({}, (2, 2, 0), id="pinned"),
        pytest.param({"malloc_host_alloc": {1}}, (2, 0, 2), id="registered"),
        pytest.param({"malloc_host_alloc": {1}, "host_register": {1}}, (2, 0, 0), id="pageable"),
    ],
)
def test_numpy_buffers_close_releases_all_that_build_made(
    fail_at: dict[str, set[int]], held: tuple[int, int, int]
) -> None:
    """The back buffer takes the path of the front, and close() after rotate() releases each once."""
    cuda = _HeldCUDA(fail_at)
    nb = _built_numpy_buffers(cuda, num_streams=2, pipelined=True, allow_pageable=True)
    assert cuda.held == held
    assert cuda.peek_last_error() == 0, "the first frame would raise"
    assert nb.buffer_ptr.value != nb.back_buffer_ptr.value
    for _ in range(2):
        assert nb.buffer_ptr.value == nb.buffer.ctypes.data
        assert nb.back_buffer_ptr.value == nb.back_buffer.ctypes.data
        nb.rotate()

    nb.rotate()
    nb.close()

    assert cuda.held == (0, 0, 0)


def test_numpy_buffers_close_names_the_back_buffer_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    nb = _built_numpy_buffers(_HeldCUDA(), pipelined=True)

    with caplog.at_level("DEBUG", logger="cuda_link.importer"):
        nb.close()

    freed = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Freed")]
    assert freed == ["Freed pinned numpy buffer", "Freed pipelined back buffer"]


def test_numpy_buffers_build_with_zero_streams_makes_the_primary_stream() -> None:
    """ImportPolicy(d2h_num_streams=0) is not clamped as the environment variable is."""
    cuda = _HeldCUDA()
    nb = _built_numpy_buffers(cuda, num_streams=0)

    assert cuda.streams == [nb.primary_stream]
    nb.close()


# ---------------------------------------------------------------------------
# _NumpyBackend.prepare() -- a failed rebuild
# ---------------------------------------------------------------------------


def test_prepare_tries_a_failed_rebuild_again_at_the_next_call() -> None:
    cuda = _HeldCUDA({"malloc_host_alloc": {2, 3}})
    old = _built_numpy_buffers(cuda)  # of another format than the importer's: needs_rebuild() -> True
    imp = make_connected_importer(shape=(8, 8, 4), numpy=old, allow_pageable_fallback=False)
    imp._conn.cuda = cuda
    backend = _NumpyBackend(imp)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="Pinned-memory allocation failed"):
            backend.prepare(imp)

    backend.prepare(imp)
    assert imp._numpy.buffer.shape == (8, 8, 4)
    assert cuda.held == (1, 1, 0)
    imp._numpy.close()
    assert cuda.held == (0, 0, 0)


@pytest.mark.parametrize("allow_pageable", [pytest.param(False, id="next-call"), pytest.param(True, id="fallback")])
def test_get_frame_numpy_gives_a_frame_after_a_refused_allocation(allow_pageable: bool) -> None:
    cuda = _HeldCUDA({"malloc_host_alloc": {1}})
    imp = make_connected_importer(with_numpy=False, allow_pageable_fallback=allow_pageable)
    imp._conn.cuda = cuda
    cuda.memcpy_async = MagicMock()  # the slot of the fake connection has no memory
    if not allow_pageable:
        with pytest.raises(RuntimeError, match="Pinned-memory allocation failed"):
            imp.get_frame_numpy()

    assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
    imp._numpy.close()


class _BusyCUDA(_HeldCUDA):
    """Copies run until their stream is synchronized. Memory of a running copy must not go away.

    ``interrupt_at`` is the number of the wait (from 1) in which Ctrl+C comes.
    """

    def __init__(self, interrupt_at: int) -> None:
        super().__init__()
        self.interrupt_at = interrupt_at
        self.waits = 0
        self.busy: list[object] = []

    def memcpy_async(self, dst: object, src: object, count: int, kind: int, stream: object) -> None:  # noqa: ARG002
        self.busy.append(stream)

    def stream_synchronize(self, stream: object) -> None:
        self.waits += 1
        if self.waits == self.interrupt_at:
            raise KeyboardInterrupt
        self.busy = [s for s in self.busy if s is not stream]

    def free_host(self, ptr: object) -> None:
        assert not self.busy, "a copy still writes to the freed host buffer"
        super().free_host(ptr)

    def host_unregister(self, ptr: int) -> None:
        assert not self.busy, "a copy still writes to the unregistered host buffer"
        super().host_unregister(ptr)

    def ipc_close_mem_handle(self, dev_ptr: object) -> None:
        assert not self.busy, "a copy still reads from the closed IPC memory"
        super().ipc_close_mem_handle(dev_ptr)


@pytest.mark.parametrize("fail_at", [{}, {"malloc_host_alloc": {1}}], ids=["pinned", "registered"])
@pytest.mark.parametrize("interrupt_at", [1, 2, 3], ids=["first-wait", "second-wait", "last-wait"])
def test_close_after_ctrl_c_waits_for_the_copies_of_all_streams(
    interrupt_at: int, fail_at: dict[str, set[int]]
) -> None:
    cuda = _BusyCUDA(interrupt_at)
    cuda.fail_at = fail_at
    imp = make_connected_importer(shape=(8, 8, 4), with_numpy=False)
    imp._conn.cuda = cuda
    imp._numpy = NumpyBuffers.build(imp._conn, _fmt((8, 8, 4)), num_streams=3, allow_pageable=True)
    assert len(imp._numpy.chunk_plan) == 3

    with pytest.raises(KeyboardInterrupt):
        imp.get_frame_numpy()
    assert cuda.busy
    imp.close()

    assert cuda.held == (0, 0, 0)


@pytest.mark.parametrize(
    ("fail_at", "pipelined"),
    [
        pytest.param({"free_host": {1}}, False, id="pinned"),
        pytest.param({"free_host": {2}}, True, id="back-pinned"),
        pytest.param({"malloc_host_alloc": {1}, "host_unregister": {1}}, False, id="registered"),
        pytest.param({"destroy_stream": {1}}, False, id="second-stream"),
        pytest.param({"destroy_stream": {2}}, False, id="primary-stream"),
        pytest.param({"stream_synchronize": {1}}, False, id="wait"),
    ],
)
def test_get_frame_numpy_gives_a_frame_after_a_failed_release_of_the_old_buffers(
    fail_at: dict[str, set[int]], pipelined: bool
) -> None:
    cuda = _HeldCUDA(fail_at)
    old = _built_numpy_buffers(cuda, num_streams=2, pipelined=pipelined, allow_pageable=True)
    imp = make_connected_importer(shape=(8, 8, 4), numpy=old)  # needs_rebuild() -> True
    imp._conn.cuda = cuda
    cuda.memcpy_async = MagicMock()  # the slot of the fake connection has no memory

    assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
    assert imp._numpy.buffer.shape == (8, 8, 4)
    imp._numpy.close()


def test_a_frame_of_a_failed_pipelined_copy_does_not_go_out_later() -> None:
    """Another Importer on this thread can clear the error before the next call."""
    cuda = _HeldCUDA({"stream_synchronize": {1}})
    imp = make_connected_importer(shape=(8, 8, 4), with_numpy=False)
    imp._conn.cuda = cuda
    cuda.memcpy_async = MagicMock()
    imp._numpy = NumpyBuffers.build(imp._conn, _fmt((8, 8, 4)), num_streams=1, pipelined=True)
    backend = _NumpyBackend(imp)
    assert backend.materialize(imp._conn, 0) is None  # the first copy
    with pytest.raises(RuntimeError, match="injected"):
        backend.materialize(imp._conn, 0)

    cuda.clear_last_error()

    assert backend.materialize(imp._conn, 0) is None  # a new first copy
    assert backend.materialize(imp._conn, 0) is not None
    imp.close()


@pytest.mark.parametrize("interrupt_at", [1, 2, 3], ids=["third-stream", "second-stream", "primary-stream"])
def test_close_after_ctrl_c_in_close_uses_no_destroyed_stream(interrupt_at: int) -> None:
    cuda = _HeldCUDA()
    nb = _built_numpy_buffers(cuda, num_streams=3)
    destroyed: list[object] = []

    def destroy(stream: object) -> None:
        assert not any(stream is s for s in destroyed), "destroyed twice"
        destroyed.append(stream)
        if len(destroyed) == interrupt_at:
            raise KeyboardInterrupt

    def synchronize(stream: object) -> None:
        assert not any(stream is s for s in destroyed), "wait on a destroyed stream"

    cuda.destroy_stream = destroy
    cuda.stream_synchronize = synchronize
    with pytest.raises(KeyboardInterrupt):
        nb.close()

    nb.close()

    assert len(destroyed) == 3


@pytest.mark.parametrize("call", ["ipc_close_mem_handle", "destroy_event"], ids=["memory", "event"])
def test_a_failed_release_of_the_ipc_handles_leaves_no_error_latched(call: str) -> None:
    """At a restart of the sender: the next good frame must not raise."""
    cuda = _HeldCUDA({call: {1}})
    conn, _, _ = make_fake_ipc_connection(num_slots=2, with_events=True)
    conn.cuda = cuda

    conn.close_ipc_handles()

    assert cuda.calls[call] == 2
    assert conn.dev_ptrs == conn.ipc_events == [None, None]
    assert cuda.peek_last_error() == 0


# ---------------------------------------------------------------------------
# NumpyBuffers.close() -- error-swallowing branches
# ---------------------------------------------------------------------------


def _built_numpy_buffers(cuda: FakeCUDAAdapter, **build_kwargs: object) -> NumpyBuffers:
    conn, _, _ = make_fake_ipc_connection(num_slots=1)
    conn.cuda = cuda
    fmt = _fmt()
    return NumpyBuffers.build(conn, fmt, num_streams=build_kwargs.pop("num_streams", 1), **build_kwargs)


def test_numpy_buffers_close_swallows_free_host_error() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda)
    cuda.free_host = MagicMock(side_effect=RuntimeError("free failed"))

    nb.close()  # must not raise

    assert nb.front.pinned_ptr is None
    assert nb.buffer is None


def test_numpy_buffers_close_swallows_host_unregister_error() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    nb = _built_numpy_buffers(cuda, allow_pageable=True)
    assert nb.front.registered is True
    cuda.host_unregister = MagicMock(side_effect=OSError("unregister failed"))

    nb.close()  # must not raise

    assert nb.front.registered is False


def test_numpy_buffers_close_swallows_destroy_stream_error() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda)
    cuda.destroy_stream = MagicMock(side_effect=RuntimeError("destroy failed"))

    nb.close()  # must not raise

    assert nb.primary_stream is None


def test_numpy_buffers_close_swallows_secondary_stream_destroy_error() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda, num_streams=2)
    assert len(nb.d2h_streams) == 2
    cuda.destroy_stream = MagicMock(side_effect=OSError("destroy failed"))

    nb.close()  # must not raise -- secondary-stream loop swallows too

    assert nb.primary_stream is None


def test_numpy_buffers_close_skips_none_secondary_stream() -> None:
    """A None entry beyond index 0 in d2h_streams (already torn down, or never
    created) must be skipped rather than passed to destroy_stream()."""
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda, num_streams=2)
    nb.d2h_streams[1] = None
    primary = nb.primary_stream
    cuda.destroy_stream = MagicMock()

    nb.close()  # must not raise

    # Only the primary stream (index 0) is destroyed -- the None secondary
    # entry is skipped by the "if stream is not None" guard in the loop.
    cuda.destroy_stream.assert_called_once_with(primary)
    assert nb.primary_stream is None


def test_numpy_buffers_close_swallows_back_buffer_free_host_error() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda, pipelined=True)
    assert nb.back.pinned_ptr is not None
    cuda.free_host = MagicMock(side_effect=RuntimeError("free failed"))

    nb.close()  # must not raise

    assert nb.back.pinned_ptr is None
    assert nb.back_buffer is None


def test_numpy_buffers_close_swallows_back_host_unregister_error() -> None:
    cuda = FakeCUDAAdapter()
    cuda.malloc_host_alloc = MagicMock(side_effect=RuntimeError("no pinned pages"))
    nb = _built_numpy_buffers(cuda, pipelined=True, allow_pageable=True)
    assert nb.back.registered is True
    cuda.host_unregister = MagicMock(side_effect=OSError("unregister failed"))

    nb.close()  # must not raise

    assert nb.back.registered is False


def test_numpy_buffers_close_is_idempotent() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda)

    nb.close()
    nb.close()  # second call must be a no-op, not raise

    assert nb.front.pinned_ptr is None
    assert nb.primary_stream is None


# ---------------------------------------------------------------------------
# NumpyBuffers.needs_rebuild() / rotate()
# ---------------------------------------------------------------------------


def test_numpy_buffers_needs_rebuild_true_on_shape_change() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda)
    other_fmt = _fmt(shape=(8, 8, 4))

    assert nb.needs_rebuild(other_fmt) is True
    nb.close()


def test_numpy_buffers_needs_rebuild_false_when_unchanged() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda)

    assert nb.needs_rebuild(nb.fmt) is False
    nb.close()


def test_numpy_buffers_rotate_swaps_front_and_back() -> None:
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda, pipelined=True)
    front, back = nb.buffer, nb.back_buffer
    front_ptr, back_ptr = nb.buffer_ptr, nb.back_buffer_ptr

    nb.rotate()

    assert nb.buffer is back
    assert nb.back_buffer is front
    assert nb.buffer_ptr is back_ptr
    assert nb.back_buffer_ptr is front_ptr
    nb.close()


def test_numpy_buffers_drain_swallows_stream_synchronize_error() -> None:
    """A failed sync (context gone) must not stop close() from freeing the pinned buffer."""
    cuda = FakeCUDAAdapter()
    nb = _built_numpy_buffers(cuda)
    primary_stream = nb.primary_stream
    cuda.stream_synchronize = MagicMock(side_effect=RuntimeError("sync failed"))

    nb.drain()
    cuda.stream_synchronize.assert_called_once_with(primary_stream)

    nb.close()
    assert nb.front.pinned_ptr is None
    assert nb.buffer is None
