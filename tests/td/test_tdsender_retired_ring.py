# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""The .tox Sender does not wait on TouchDesigner's main thread when it closes a stream.

The GPU buffers of the old stream stay allocated for the grace period of the receivers, and a
later frame start frees them. The real Exporter runs here, on the fake CUDA adapter.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from ctypes import c_void_p
from typing import Callable

import Exporter
import pytest
from CUDAAdapters import FakeCUDAAdapter
from CUDAIPCExtension import CUDAIPCExtension
from fakes import FakeTDHost
from fakes.sender_rig import Clock, SenderRig, Source, sender_clock, sender_rigs
from TDConfig import TDReceiverConfig, TDSenderConfig
from TDReceiver import TDReceiverEngine

_SLOTS = 2
_GRACE = Exporter._IPC_CLOSE_GRACE_S


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


def _streaming(make_rig: Callable[..., SenderRig]) -> SenderRig:
    rig = make_rig(num_slots=_SLOTS)
    rig.open()
    assert rig.cook() is True
    return rig


def test_a_size_change_publishes_in_the_same_cook(make_rig: Callable[..., SenderRig]) -> None:
    rig = _streaming(make_rig)

    rig.source.show(width=128, height=128)
    assert rig.cook() is True

    assert rig.header().width == 128
    assert (rig.clock.sleeps, rig.cuda.freed) == (0, [])

    rig.clock.advance(_GRACE)
    rig.engine._check_deferred_cleanup()
    assert len(rig.cuda.freed) == _SLOTS


def test_a_size_change_inside_the_grace_period_keeps_the_live_stream(make_rig: Callable[..., SenderRig]) -> None:
    rig = _streaming(make_rig)
    rig.source.show(width=128, height=128)
    assert rig.cook() is True

    rig.source.show(width=256, height=256)
    for _ in range(3):
        assert rig.cook() is False
    assert rig.header().width == 128  # the receivers keep its last frame
    assert rig.engine.is_ready()

    rig.source.show(width=128, height=128)
    assert rig.cook() is True  # back at the live size: nothing to open
    assert rig.rings_made == 2

    rig.source.show(width=256, height=256)
    rig.clock.advance(_GRACE)
    assert rig.cook() is True
    assert rig.header().width == 256
    assert len(rig.cuda.freed) == _SLOTS
    assert rig.clock.sleeps == 0


def test_a_size_change_with_no_room_for_two_rings_starts_after_the_old_one(
    make_rig: Callable[..., SenderRig], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new size does not fit beside the old ring. It must fit when the old ring is freed."""
    rig = _streaming(make_rig)
    malloc = rig.cuda.malloc

    def _full_gpu(size: int) -> c_void_p:
        if len(rig.cuda.allocations) >= 2 * _SLOTS - 1:
            raise RuntimeError("cudaMalloc failed: out of memory")
        return malloc(size)

    monkeypatch.setattr(rig.cuda, "malloc", _full_gpu)

    rig.source.show(width=128, height=128)
    assert rig.cook() is False
    assert len(rig.cuda.allocations) == _SLOTS, "only the old ring is left"

    rig.clock.advance(_GRACE)
    rig.open()
    assert rig.cook() is True
    assert rig.header().width == 128
    assert len(rig.cuda.allocations) == _SLOTS
    assert rig.clock.sleeps == 0


def test_a_new_start_waits_for_the_old_ring(make_rig: Callable[..., SenderRig]) -> None:
    """Active Off and On: the engine opens nothing until the ring of the last session is freed."""
    rig = _streaming(make_rig)
    rig.engine.cleanup()
    assert (rig.clock.sleeps, rig.cuda.freed) == (0, [])

    for _ in range(3):
        assert rig.cook() is False
        assert not rig.engine.is_ready()

    rig.clock.advance(_GRACE)
    rig.open()
    assert rig.cook() is True
    assert len(rig.cuda.freed) == _SLOTS


def test_the_ring_of_one_sender_does_not_stop_another(make_rig: Callable[..., SenderRig]) -> None:
    other = _streaming(make_rig)
    _streaming(make_rig).engine.cleanup()

    other.source.show(width=128, height=128)
    assert other.cook() is True
    assert other.header().width == 128


def test_a_receiver_engine_frees_the_ring_of_the_sender_before_it(make_rig: Callable[..., SenderRig]) -> None:
    """After a Mode change the COMP has a Receiver engine, and only that one runs per frame."""
    rig = _streaming(make_rig)
    rig.engine.cleanup()
    receiver = TDReceiverEngine(
        host=rig.host,
        config=TDReceiverConfig(),
        cuda=rig.cuda,
        log_fn=lambda *a, **k: None,
        num_slots=_SLOTS,
        device=0,
        shm_name="unused",
        verbose=False,
    )

    receiver._check_deferred_cleanup()
    assert rig.cuda.freed == []
    rig.clock.advance(_GRACE)
    receiver._check_deferred_cleanup()
    assert len(rig.cuda.freed) == _SLOTS


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Generator[Clock, None, None]:
    with sender_clock(monkeypatch) as fake:
        yield fake


@pytest.fixture
def cuda() -> FakeCUDAAdapter:
    return FakeCUDAAdapter()


def _name() -> str:
    return f"test_tox_retired_{uuid.uuid4().hex[:8]}"


def _streaming_ext(cuda: FakeCUDAAdapter) -> CUDAIPCExtension:
    params = {"Active": True, "Debug": False, "Mode": "Sender", "Ipcmemname": _name(), "Numslots": _SLOTS}
    host = FakeTDHost(params=params, tops={"ExportBuffer": Source()})
    ext = CUDAIPCExtension(None, host=host, config=TDSenderConfig(activation_barrier=False), cuda=cuda)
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
def test_a_parameter_change_does_not_wait(clock: Clock, cuda: FakeCUDAAdapter, change) -> None:  # noqa: ANN001
    ext = _streaming_ext(cuda)

    change(ext)
    assert (clock.sleeps, cuda.freed) == (0, [])

    clock.advance(_GRACE)
    ext._check_deferred_cleanup()
    assert len(cuda.freed) == _SLOTS


@pytest.mark.parametrize("end", ["cleanup", "__delTD__"], ids=["exit", "delete"])
def test_the_end_of_the_comp_frees_the_ring_before_it_returns(clock: Clock, cuda: FakeCUDAAdapter, end: str) -> None:
    """No frame may come after a delete of the COMP or the exit of TouchDesigner."""
    ext = _streaming_ext(cuda)

    getattr(ext, end)()

    assert clock.sleeps == 1
    assert len(cuda.freed) == _SLOTS
