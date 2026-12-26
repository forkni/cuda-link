# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""The .tox Sender does not wait on TouchDesigner's main thread when it closes a stream.

The GPU buffers of the old stream stay allocated for the grace period of the receivers, and a
later frame start frees them. The real Exporter runs here, on the fake CUDA adapter.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Generator
from ctypes import c_void_p

import Exporter
import pytest
from CUDAAdapters import FakeCUDAAdapter
from CUDAIPCExtension import CUDAIPCExtension
from fakes import FakeTDHost, FakeTOPHandle
from TDConfig import TDReceiverConfig, TDSenderConfig
from TDReceiver import TDReceiverEngine
from TDSender import TDSenderEngine

_SLOTS = 2
_GRACE = Exporter._IPC_CLOSE_GRACE_S


class _Time:
    """The time module of the exporter: only the test moves the clock; each sleep is counted."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps = 0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Generator[_Time, None, None]:
    fake = _Time()
    monkeypatch.setattr(Exporter, "time", fake)
    Exporter._RETIRED_RINGS.clear()
    yield fake
    Exporter._RETIRED_RINGS.clear()


class _Cuda(FakeCUDAAdapter):
    """The Sender reads the stream handle as the pointer that the real adapter returns."""

    def create_stream(self, flags: int = 0x01) -> c_void_p:
        return c_void_p(0x5000)

    def create_stream_with_priority(self, flags: int = 0x01, priority: int | None = None) -> c_void_p:
        return c_void_p(0x5000)


@pytest.fixture
def cuda(monkeypatch: pytest.MonkeyPatch) -> FakeCUDAAdapter:
    """The adapter of every Exporter that the engines open."""
    fake = _Cuda(device=0)
    monkeypatch.setattr(Exporter.CTypesCUDAAdapter, "for_device", lambda device: fake)
    return fake


def _top(size: int = 64) -> FakeTOPHandle:
    return FakeTOPHandle(
        pixel_format="8-bit fixed (RGBA)",
        pixel_format_name="rgba8fixed",
        width=size,
        height=size,
        channels=4,
        gpu_ptr=0x9000,
        cuda_size=size * size * 4,
    )


def _resize(top: FakeTOPHandle, size: int) -> None:
    top._width, top._height, top._cuda_size = size, size, size * size * 4


def _host(top: FakeTOPHandle, name: str) -> FakeTDHost:
    params = {"Active": True, "Debug": False, "Mode": "Sender", "Ipcmemname": name, "Numslots": _SLOTS}
    return FakeTDHost(params=params, tops={"ExportBuffer": top})


def _name() -> str:
    return f"test_tox_retired_{uuid.uuid4().hex[:8]}"


def _engine(top: FakeTOPHandle, name: str | None = None) -> TDSenderEngine:
    name = name or _name()
    return TDSenderEngine(
        host=_host(top, name),
        config=TDSenderConfig(activation_barrier=False),
        cuda=None,
        log_fn=lambda *a, **k: None,
        num_slots=_SLOTS,
        device=0,
        shm_name=name,
        verbose=False,
    )


def _streaming(top: FakeTOPHandle, name: str | None = None) -> TDSenderEngine:
    engine = _engine(top, name)
    assert engine.export_frame() is False  # opens the Exporter
    assert engine.export_frame() is True
    return engine


def test_a_size_change_publishes_in_the_same_cook(clock: _Time, cuda: FakeCUDAAdapter) -> None:
    top = _top()
    engine = _streaming(top)

    _resize(top, 128)
    assert engine.export_frame() is True

    assert engine._current_spec.width == 128
    assert (clock.sleeps, cuda.freed) == (0, [])

    clock.now += _GRACE
    engine._check_deferred_cleanup()
    assert len(cuda.freed) == _SLOTS
    engine.cleanup()


def test_a_size_change_inside_the_grace_period_keeps_the_live_stream(clock: _Time, cuda: FakeCUDAAdapter) -> None:
    top = _top()
    engine = _streaming(top)
    _resize(top, 128)
    assert engine.export_frame() is True
    live = engine._exporter

    _resize(top, 256)
    for _ in range(3):
        assert engine.export_frame() is False
    assert engine._exporter is live
    assert live.is_ready()  # the receivers keep its last frame

    _resize(top, 128)
    assert engine.export_frame() is True  # back at the live size: nothing to open

    _resize(top, 256)
    clock.now += _GRACE
    assert engine.export_frame() is True
    assert engine._current_spec.width == 256
    assert len(cuda.freed) == _SLOTS
    assert clock.sleeps == 0
    engine.cleanup()


def test_a_size_change_with_no_room_for_two_rings_starts_after_the_old_one(
    clock: _Time, cuda: FakeCUDAAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new size does not fit beside the old ring. It must fit when the old ring is freed."""
    malloc = cuda.malloc

    def _full_gpu(size: int) -> c_void_p:
        if len(cuda.allocations) >= 2 * _SLOTS - 1:
            raise RuntimeError("cudaMalloc failed: out of memory")
        return malloc(size)

    monkeypatch.setattr(cuda, "malloc", _full_gpu)
    top = _top()
    engine = _streaming(top)

    _resize(top, 128)
    assert engine.export_frame() is False
    assert len(cuda.allocations) == _SLOTS, "only the old ring is left"

    clock.now += _GRACE
    assert engine.export_frame() is False  # opens the Exporter
    assert engine.export_frame() is True
    assert engine._current_spec.width == 128
    assert len(cuda.allocations) == _SLOTS
    assert clock.sleeps == 0
    engine.cleanup()


def test_a_new_start_waits_for_the_old_ring(clock: _Time, cuda: FakeCUDAAdapter) -> None:
    """Active Off and On: the engine opens nothing until the ring of the last session is freed."""
    engine = _streaming(_top())
    engine.cleanup()
    assert (clock.sleeps, cuda.freed) == (0, [])

    for _ in range(3):
        assert engine.export_frame() is False
        assert engine._exporter is None

    clock.now += _GRACE
    assert engine.export_frame() is False  # opens the Exporter
    assert engine.export_frame() is True
    assert len(cuda.freed) == _SLOTS
    engine.cleanup()


def test_the_ring_of_one_sender_does_not_stop_another(clock: _Time, cuda: FakeCUDAAdapter) -> None:
    top = _top()
    other = _streaming(top)
    _streaming(_top()).cleanup()

    _resize(top, 128)
    assert other.export_frame() is True
    assert other._current_spec.width == 128
    other.cleanup()


def test_a_receiver_engine_frees_the_ring_of_the_sender_before_it(clock: _Time, cuda: FakeCUDAAdapter) -> None:
    """After a Mode change the COMP has a Receiver engine, and only that one runs per frame."""
    top = _top()
    _streaming(top).cleanup()
    receiver = TDReceiverEngine(
        host=_host(top, "unused"),
        config=TDReceiverConfig(),
        cuda=None,
        log_fn=lambda *a, **k: None,
        num_slots=_SLOTS,
        device=0,
        shm_name="unused",
        verbose=False,
    )

    receiver._check_deferred_cleanup()
    assert cuda.freed == []
    clock.now += _GRACE
    receiver._check_deferred_cleanup()
    assert len(cuda.freed) == _SLOTS


def _streaming_ext(top: FakeTOPHandle) -> CUDAIPCExtension:
    ext = CUDAIPCExtension(None, host=_host(top, _name()))
    ext._engine._config = TDSenderConfig(activation_barrier=False)
    ext.export_frame()
    assert ext.export_frame() is True
    return ext


def _deactivate(ext: CUDAIPCExtension) -> None:
    ext.on_par_change("Active", False, True)


def _rename(ext: CUDAIPCExtension) -> None:
    ext.on_par_change("Ipcmemname", _name(), ext.shm_name)


def _change_device(ext: CUDAIPCExtension) -> None:
    ext.on_par_change("Cudadevice", 1, 0)


def _to_receiver(ext: CUDAIPCExtension) -> None:
    ext.switch_mode("Receiver")


@pytest.mark.parametrize(
    "change",
    [_deactivate, _rename, _change_device, _to_receiver],
    ids=["active-off", "rename", "device", "mode"],
)
def test_a_parameter_change_does_not_wait(clock: _Time, cuda: FakeCUDAAdapter, change) -> None:  # noqa: ANN001
    ext = _streaming_ext(_top())

    change(ext)
    assert (clock.sleeps, cuda.freed) == (0, [])

    clock.now += _GRACE
    ext._check_deferred_cleanup()
    assert len(cuda.freed) == _SLOTS


@pytest.mark.parametrize("end", ["cleanup", "__delTD__"], ids=["exit", "delete"])
def test_the_end_of_the_comp_frees_the_ring_before_it_returns(clock: _Time, cuda: FakeCUDAAdapter, end: str) -> None:
    """No frame may come after a delete of the COMP or the exit of TouchDesigner."""
    ext = _streaming_ext(_top())

    getattr(ext, end)()

    assert clock.sleeps == 1
    assert len(cuda.freed) == _SLOTS
