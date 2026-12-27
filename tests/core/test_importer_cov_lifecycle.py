"""Coverage tests for the reconnect/retry state machine, slot acquisition edge
cases, the doorbell wait primitive, get_frame*() dispatch, and the buffers
after a sender restart.

All GPU-free: uses fakes.make_connected_importer() (FakeCUDAAdapter-backed)
plus direct private-attribute injection, matching the pattern established in
tests/core/test_importer_cov_backends.py. Any real torch calls are
monkeypatched so results never depend on this dev machine's actual GPU.
"""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from fakes import FakeProcesses, make_connected_importer, make_fake_ipc_connection
from fakes.receiver_rig import FIRST_PID, SECOND_PID, FakeSender, RecordingCuda

import cuda_link.importer as _imp_mod
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link._importer_port import ImportOutcome, ImportPolicy, ImportSpec
from cuda_link.importer import CupyBuffers, Format, Importer, TorchBuffers
from cuda_link.shm_protocol import DtypeCodec, Metadata, bump_version

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_importer_with_policy(*, reconnect_enabled: bool, **conn_kwargs) -> Importer:
    """Build a connected Importer with full control over reconnect_enabled.

    fakes.make_connected_importer() always leaves reconnect_enabled at its
    dataclass default (True) and ImportPolicy is frozen, so exercising the
    reconnect_enabled=False paths needs this lower-level builder instead.
    """
    conn, _mock_cuda, _ = make_fake_ipc_connection(**conn_kwargs)
    fmt = Format.from_overrides((8, 8, 4), "uint8")
    spec = ImportSpec(shm_name="fake", device=0, timeout_ms=1000.0, shape=(8, 8, 4), dtype="uint8")
    policy = ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        reconnect_enabled=reconnect_enabled,
        wait_backend="python",
    )
    return Importer.from_connection(spec, policy, conn, fmt, cuda=FakeCUDAAdapter())


@pytest.fixture
def processes(monkeypatch: pytest.MonkeyPatch) -> FakeProcesses:
    """The processes of the senders. Without it, FIRST_PID is a process that has ended."""
    processes = FakeProcesses()
    monkeypatch.setattr(_imp_mod._doorbell, "ProcessWatch", processes.watch)
    return processes


# ---------------------------------------------------------------------------
# Reconnect helpers
# ---------------------------------------------------------------------------


def test_a_restart_that_fails_turns_the_reconnect_on() -> None:
    """With reconnect_enabled=False too: the segment is live, so its sender can still finish the start."""
    imp = _make_importer_with_policy(reconnect_enabled=False)
    assert imp._retry is None
    bump_version(imp._conn.shm_handle.buf)  # a restart, but this segment has no metadata

    assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING

    assert imp._retry is not None
    assert imp._initialized is False


@pytest.mark.usefixtures("processes")
def test_an_interrupted_restart_can_connect_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception that is not a failed connect goes to the caller, and the next call connects."""

    def interrupt(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    sender = FakeSender()
    sender.start()
    cuda = RecordingCuda()
    policy = ImportPolicy(reconnect_enabled=False, wait_backend="python", doorbell=False)
    imp = Importer.open(ImportSpec(shm_name=sender.name), policy=policy, cuda=cuda)
    try:
        sender.publish(1)
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
        sender.start(SECOND_PID, tag=2)
        with monkeypatch.context() as patch_open:
            patch_open.setattr(cuda, "ipc_open_mem_handle", interrupt)
            with pytest.raises(KeyboardInterrupt):
                imp.get_frame_numpy()
        assert cuda.open_slots == 0

        sender.publish(1)
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
    finally:
        imp.close()
        sender.close()


def test_request_immediate_reconnect_is_noop_when_retry_is_none() -> None:
    imp = _make_importer_with_policy(reconnect_enabled=False)
    assert imp._retry is None

    imp.request_immediate_reconnect()  # must not raise

    assert imp._retry is None


def test_request_immediate_reconnect_delegates_when_retry_present() -> None:
    imp = make_connected_importer()  # reconnect_enabled=True by default
    assert imp._retry is not None
    imp._retry.retry_interval_frames = 64

    imp.request_immediate_reconnect()

    assert imp._retry.frames_since_last_retry == imp._retry.retry_interval_frames


# ---------------------------------------------------------------------------
# What get_frame*() reads from the segment
# ---------------------------------------------------------------------------


def test_a_segment_that_cannot_be_read_gives_no_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "acquire_slot", MagicMock(side_effect=OSError("buffer gone")))

    assert imp.get_frame_numpy().outcome is ImportOutcome.NO_FRAME
    assert imp._initialized is True


def test_a_shutdown_closes_the_importer_when_reconnect_is_disabled() -> None:
    imp = _make_importer_with_policy(reconnect_enabled=False, write_idx=1)
    conn = imp._conn
    conn.shm_handle.buf[conn.shutdown_offset] = 1

    assert imp.get_frame_numpy().outcome is ImportOutcome.SHUTDOWN

    assert imp._conn is None
    assert imp._initialized is False
    assert imp._retry is None  # it does not look for the next sender


# ---------------------------------------------------------------------------
# wait_for_doorbell()
# ---------------------------------------------------------------------------


def test_wait_for_doorbell_delegates_to_doorbell_wait_when_no_frame_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer(write_idx=1, last_write_idx=1)  # cur == last_write_idx -- no early return
    imp._conn.doorbell_handle = 0xFEED
    imp._policy = dataclasses.replace(imp._policy, doorbell=True)
    calls: list = []
    monkeypatch.setattr(_imp_mod._doorbell, "wait", lambda h, ms: calls.append((h, ms)) or True)

    result = imp.wait_for_doorbell(250.0)

    # The wait runs in 1 ms slices (a signal another consumer takes costs one slice); the
    # first slice is signaled here, so one call.
    assert result is True
    assert calls == [(0xFEED, 1)]


# ---------------------------------------------------------------------------
# get_frame() / get_frame_numpy() / get_frame_cupy() dispatch
# ---------------------------------------------------------------------------


def test_get_frame_raises_when_torch_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="torch is required"):
        imp.get_frame()


def test_get_frame_builds_backend_lazily_then_reuses_and_updates_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    # Pin "torch with CUDA" so the caching contract holds on CPU-only torch hosts too.
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_TORCH_CUDA", (_imp_mod.torch, True))
    imp = make_connected_importer(with_events=False, dev_ptr_style="mock")
    imp._torch = SimpleNamespace(tensors=[object()])
    assert imp._torch_backend is None

    result = imp.get_frame()

    assert imp._torch_backend is not None
    assert result.outcome is ImportOutcome.NEW_FRAME
    backend = imp._torch_backend

    imp.get_frame(stream=999)  # second call: reuse cached backend, update its stream

    assert imp._torch_backend is backend
    assert backend._stream == 999


def test_get_frame_numpy_raises_when_numpy_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "NUMPY_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="numpy is required"):
        imp.get_frame_numpy()


def test_get_frame_numpy_builds_backend_lazily() -> None:
    imp = make_connected_importer(dev_ptr_style="c_void_p")
    imp._conn.cuda = FakeCUDAAdapter()
    assert imp._numpy_backend is None

    result = imp.get_frame_numpy()

    assert imp._numpy_backend is not None
    assert result.outcome is ImportOutcome.NEW_FRAME
    if imp._numpy is not None:
        imp._numpy.close()


def test_get_frame_cupy_raises_when_cupy_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="cupy is required"):
        imp.get_frame_cupy()


def test_get_frame_cupy_builds_backend_lazily_then_reuses_and_updates_stream() -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer(with_events=False, dev_ptr_style="mock")
    imp._cupy = SimpleNamespace(arrays=[object()])
    mock_cp = MagicMock()

    with patch.object(_imp_mod, "cp", mock_cp), patch.object(_imp_mod, "CUPY_AVAILABLE", True):
        assert imp._cupy_backend is None

        result = imp.get_frame_cupy()

        assert imp._cupy_backend is not None
        assert result.outcome is ImportOutcome.NEW_FRAME
        backend = imp._cupy_backend

        imp.get_frame_cupy(stream=555)  # second call: reuse cached backend, update its stream

        assert imp._cupy_backend is backend
        assert backend._stream == 555


# ---------------------------------------------------------------------------
# The buffers after a sender restart
# ---------------------------------------------------------------------------


def _restart_sender(imp: Importer, shape: tuple, dtype: str) -> None:
    """The sender of this Importer starts again with this format, and the Importer follows it."""
    imp._spec = dataclasses.replace(imp._spec, shape=None, dtype=None)  # follow the sender
    buf = imp._conn.shm_handle.buf
    layout = imp._conn.layout
    height, width, num_comps = shape
    kind, bits, flags = DtypeCodec.encode(dtype)
    size = height * width * num_comps * DtypeCodec.itemsize(dtype)
    Metadata(width, height, num_comps, kind, bits, flags, size).pack_into(buf, layout)
    for slot in range(layout.num_slots):
        buf[layout.mem_handle_offset(slot)] = 0x01  # a written memory handle
    bump_version(buf)
    assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING
    assert imp.is_ready()
    assert (imp._format.shape, imp._format.dtype_str) == (shape, dtype)


def _pin_cupy(monkeypatch: pytest.MonkeyPatch, build: object) -> None:
    monkeypatch.setattr(CupyBuffers, "build", build)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_CUPY_CUDA", (_imp_mod.cp, True))  # pin the device probe


def test_a_restart_rebuilds_the_torch_views(monkeypatch: pytest.MonkeyPatch) -> None:
    """The views wrap the pointers of the old ring, which is closed."""
    monkeypatch.setattr(_imp_mod, "_TORCH_CUDA", (torch, True))  # pin the device probe
    monkeypatch.setattr(torch, "as_tensor", lambda wrapper, device: MagicMock())  # noqa: ARG005
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", dev_ptr_style="c_void_p")
    old_torch = imp._torch = TorchBuffers.build(imp._conn, imp._format)

    _restart_sender(imp, (4, 4, 4), "int16")

    assert imp._torch is not None
    assert imp._torch is not old_torch


def test_a_restart_rebuilds_the_cupy_views(monkeypatch: pytest.MonkeyPatch) -> None:
    new_cupy = MagicMock(name="new_cupy")
    build = MagicMock(return_value=new_cupy)
    _pin_cupy(monkeypatch, build)
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", cupy=MagicMock(name="old_cupy"))

    _restart_sender(imp, (4, 4, 4), "int16")

    build.assert_called_once_with(imp._conn, imp._format)
    assert imp._cupy is new_cupy


def test_a_restart_with_bfloat16_drops_the_cupy_views_until_the_next_dtype(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """bfloat16 has no CuPy dtype: CupyBuffers.build raises ValueError. The views are dropped with
    a warning, and the next supported dtype gets new ones."""
    new_cupy = MagicMock(name="new_cupy")

    def build(conn, fmt):  # noqa: ANN001, ARG001
        if fmt.dtype_str == "bfloat16":
            raise ValueError("bfloat16 is not supported by the CuPy consumer")
        return new_cupy

    _pin_cupy(monkeypatch, build)
    imp = make_connected_importer(shape=(4, 4, 4), dtype="float32", cupy=MagicMock(name="old_cupy"))

    with caplog.at_level(logging.WARNING, logger="cuda_link.importer"):
        _restart_sender(imp, (4, 4, 4), "bfloat16")
    assert imp._cupy is None
    assert any("CuPy views dropped" in r.getMessage() for r in caplog.records)

    _restart_sender(imp, (4, 4, 4), "float32")
    assert imp._cupy is new_cupy


def test_a_restart_builds_no_cupy_views_without_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    build = MagicMock()
    _pin_cupy(monkeypatch, build)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", False)
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8")

    _restart_sender(imp, (8, 8, 4), "uint8")

    build.assert_not_called()
    assert imp._cupy is None


@pytest.mark.parametrize(("shape", "closes"), [((4, 4, 4), 0), ((8, 8, 4), 1)], ids=["same-layout", "another-shape"])
def test_a_restart_closes_the_numpy_buffer_only_for_another_layout(shape: tuple, closes: int) -> None:
    """The format of this Importer names no kind and no bits (from_overrides). That is no change of layout."""
    numpy_buffers = MagicMock()
    numpy_buffers.needs_rebuild.return_value = False
    imp = make_connected_importer(shape=(4, 4, 4), dtype="float32", numpy=numpy_buffers)
    assert (imp._format.kind, imp._format.bits) == (0, 0)

    _restart_sender(imp, shape, "float32")

    assert numpy_buffers.close.call_count == closes


# ---------------------------------------------------------------------------
# Log severity on the reconnect path
# ---------------------------------------------------------------------------


def _make_unconnected_importer(shm_name: str) -> Importer:
    """Fresh Importer (never connected) pointing at a segment that does not exist."""
    spec = ImportSpec(shm_name=shm_name, device=0, timeout_ms=1000.0)
    policy = ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        reconnect_enabled=True,
        wait_backend="python",
    )
    return Importer(spec, policy, FakeCUDAAdapter())


@pytest.mark.parametrize("end", ["close", "shutdown", "crash", "restart"], ids=str)
def test_a_copy_in_flight_ends_before_the_handles_close(
    monkeypatch: pytest.MonkeyPatch, processes: FakeProcesses, end: str
) -> None:
    """Ctrl+C can come after the D2H copy was queued and before the wait for it (CUDA error 719)."""
    sender = FakeSender()
    sender.start()
    cuda = RecordingCuda()
    policy = ImportPolicy(wait_backend="python", doorbell=False)
    imp = Importer.open(ImportSpec(shm_name=sender.name), policy=policy, cuda=cuda)
    try:
        sender.publish(1)
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
        order: list[str] = []
        close_mem_handle = cuda.ipc_close_mem_handle

        def interrupt(stream: object) -> None:  # noqa: ARG001
            raise KeyboardInterrupt

        sender.publish(2)
        with monkeypatch.context() as patch_sync:
            patch_sync.setattr(cuda, "stream_synchronize", interrupt)
            with pytest.raises(KeyboardInterrupt):
                imp.get_frame_numpy()
        monkeypatch.setattr(cuda, "stream_synchronize", lambda stream: order.append("wait"))  # noqa: ARG005
        monkeypatch.setattr(
            cuda, "ipc_close_mem_handle", lambda ptr: (order.append("close handle"), close_mem_handle(ptr))
        )

        if end == "close":
            imp.close()
        elif end == "shutdown":
            sender.shut_down()
        elif end == "crash":
            processes.dead.add(FIRST_PID)
        else:
            sender.start(SECOND_PID, tag=2)
        if end != "close":
            imp.get_frame_numpy()

        assert order[:3] == ["wait", "close handle", "close handle"]
    finally:
        imp.close()
        sender.close()


def test_retry_driver_logs_missing_shm_below_error(caplog: pytest.LogCaptureFixture) -> None:
    """While the retry driver is polling for a producer, a missing segment is the
    expected state for a few frames -- it must not paint ERROR lines. The
    "not found" message still surfaces at DEBUG so the attempt stays traceable."""
    import uuid

    imp = _make_unconnected_importer(f"cl_missing_{uuid.uuid4().hex[:8]}")
    imp.request_immediate_reconnect()

    with caplog.at_level(logging.DEBUG, logger="cuda_link.importer"):
        for _ in range(40):  # backoff 1,2,4,8,16 frames -> 5 attempts within 31 frames
            imp.get_frame_numpy()

    assert imp._retry.connect_attempts == 5
    records = [r for r in caplog.records if r.name == "cuda_link.importer"]
    assert [r for r in records if r.levelno >= logging.ERROR] == []
    not_found = [r for r in records if "not found" in r.getMessage()]
    assert not_found and all(r.levelno == logging.DEBUG for r in not_found)


def test_first_connect_still_logs_missing_shm_at_error(caplog: pytest.LogCaptureFixture) -> None:
    """An explicit Importer.open() against a missing producer (reconnect disabled)
    is a real error and keeps the ERROR line -- only the silent retry path is
    downgraded."""
    import uuid

    spec = ImportSpec(shm_name=f"cl_missing_{uuid.uuid4().hex[:8]}", device=0, timeout_ms=1000.0)
    policy = ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        reconnect_enabled=False,
        wait_backend="python",
    )

    with caplog.at_level(logging.DEBUG, logger="cuda_link.importer"), pytest.raises(FileNotFoundError):
        Importer.open(spec, policy=policy, cuda=FakeCUDAAdapter())

    errors = [r for r in caplog.records if r.name == "cuda_link.importer" and r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "not found" in errors[0].getMessage()
