"""
The copy of one frame to the Script TOP: ``TDReceiverEngine.import_frame()``.

test_receiver_rules.py holds which frame it is. Here is what the engine does with it: the wait for
the sender's event, the copy, the float16 conversion, the updates of the TOP and the Debug lines.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from fakes.receiver_rig import ToxRig, tox_rig

np = pytest.importorskip("numpy")


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


# ---------------------------------------------------------------------------
# The copy
# ---------------------------------------------------------------------------


def test_the_copy_waits_for_the_event_of_the_slot(rig: ToxRig) -> None:
    rig.connect(dtype="uint8", shape=(4, 8, 4))
    rig.sender.publish(2)  # slot 1

    assert rig.cook() is True

    assert rig.cuda.stream_calls == ["wait"]
    (copy,) = rig.top.copy_cuda_calls
    assert copy == (rig.engine.dev_ptrs[1].value, 4 * 8 * 4, rig.host.cuda_shapes[-1], 0x5000)
    assert rig.engine.frame_count == 1
    assert rig.host.status_calls[-1] == ("info", "8x4 rgba8fixed")


def test_a_slot_without_an_event_drains_the_stream(rig: ToxRig) -> None:
    rig.sender.start(commit=False)
    rig.sender.clear_event_handle(0)
    rig.sender.commit()
    assert rig.engine.initialize_receiver() is True
    rig.sender.publish(1)

    assert rig.cook() is True

    assert rig.cuda.stream_calls == ["synchronize"]
    assert len(rig.top.copy_cuda_calls) == 1


def test_an_inactive_receiver_does_nothing(rig: ToxRig) -> None:
    rig.connect()
    rig.sender.publish(1)
    rig.host.set_param_value("Active", False)

    assert rig.cook() is False

    assert rig.top.copy_cuda_calls == []
    assert rig.engine.write_idx == 0


# ---------------------------------------------------------------------------
# float16
# ---------------------------------------------------------------------------


def test_float16_without_cupy_converts_on_the_cpu(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    import TDReceiver

    monkeypatch.setattr(TDReceiver, "cp", object())
    monkeypatch.setattr(TDReceiver, "CUPY_AVAILABLE", False)

    def copy(dst: object, src: object, count: int, kind: int, stream: object) -> None:  # noqa: ARG001
        copied.append((src.value, count, kind))
        rig.engine._f16_cpu_buf[:] = np.arange(4 * 8 * 4, dtype=np.float16)

    copied: list[tuple] = []
    monkeypatch.setattr(rig.cuda, "memcpy_async", copy)
    rig.connect(dtype="float16", shape=(4, 8, 4))
    rig.sender.publish(1)

    assert rig.cook() is True

    assert copied == [(rig.engine.dev_ptrs[0].value, 4 * 8 * 4 * 2, 2)]
    assert rig.cuda.stream_calls == ["wait", "synchronize"]  # the CPU reads after the copy
    (frame,) = rig.top.copy_numpy_calls
    assert frame.dtype == np.float32
    assert np.array_equal(frame, np.arange(4 * 8 * 4, dtype=np.float32).reshape(4, 8, 4))


def test_float16_with_cupy_converts_on_the_gpu(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    import TDReceiver

    cupy = MagicMock()
    monkeypatch.setattr(TDReceiver, "cp", cupy)
    monkeypatch.setattr(TDReceiver, "CUPY_AVAILABLE", True)
    rig.connect(dtype="float16", shape=(4, 8, 4))
    rig.sender.publish(1)

    assert rig.cook() is True

    cupy.cuda.ExternalStream.assert_called_once_with(0x5000)
    (_, view), options = cupy.copyto.call_args
    assert view is rig.engine._cupy_f16_views[0]
    assert options == {"casting": "same_kind"}
    ((address, size, _, stream),) = rig.top.copy_cuda_calls
    assert address is rig.engine._cupy_f32_buf.data.ptr
    assert (size, stream) == (4 * 8 * 4 * 4, 0x5000)

    # An OutOfMemoryError of CuPy is not a RuntimeError. It must not reach the cook.
    cupy.copyto.side_effect = Exception("out of memory")
    rig.sender.publish(2)
    assert rig.cook() is False
    assert rig.logged("float16 GPU conversion failed (out of memory); dropping frame")


# ---------------------------------------------------------------------------
# The updates from an Execute DAT, and the Debug lines
# ---------------------------------------------------------------------------


def test_the_updates_go_to_the_top_once(rig: ToxRig) -> None:
    rig.connect(dtype="uint16", shape=(4, 8, 4))

    assert rig.engine.update_receiver_resolution(rig.top) is True
    assert rig.engine.update_receiver_format(rig.top) is True
    assert rig.engine.update_receiver_resolution(rig.top) is False
    assert rig.engine.update_receiver_format(rig.top) is False

    assert rig.top.resolution_set == [(8, 4)]
    assert rig.top.format_set == ["rgba16fixed"]


def test_an_update_that_fails_stays_pending(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("locked")

    rig.connect()
    with monkeypatch.context() as patch:
        patch.setattr(rig.top, "set_resolution", fail)
        patch.setattr(rig.top, "set_format", fail)
        assert rig.engine.update_receiver_resolution(rig.top) is False
        assert rig.engine.update_receiver_format(rig.top) is False
    assert rig.logged("Could not set ImportBuffer resolution: locked")
    assert rig.logged("Could not set ImportBuffer pixel format: locked")

    assert rig.engine.update_receiver_resolution(rig.top) is True
    assert rig.engine.update_receiver_format(rig.top) is True


def test_the_debug_lines(rig: ToxRig) -> None:
    rig.engine.verbose_performance = True
    rig.engine._rx_report_every = 6
    rig.connect(shape=(4, 8, 4))

    for write_idx in range(1, 7):
        rig.sender.publish(write_idx, host_timestamp=time.perf_counter())
        assert rig.cook() is True

    assert sum("[DIAG] import_frame #" in message for message in rig.logs) == 5  # the first ones
    (report,) = [message for message in rig.logs if message.startswith("Frame ")]
    assert "shape=(4, 8, 4) dtype=uint8" in report
    assert "(slot=1, write_idx=6)" in report


def test_no_debug_lines_with_debug_off(rig: ToxRig) -> None:
    rig.engine._rx_report_every = 1
    rig.connect()
    rig.sender.publish(1)

    assert rig.cook() is True

    assert not rig.logged("[DIAG]")
    assert not rig.logged("FPS")
