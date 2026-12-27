"""Unit tests for the `.tox` Receiver Framewaitms doorbell wait.

TDReceiverEngine.wait_for_new_frame() runs from onFrameStart after has_new_frame()
returned False. It waits on the sender's doorbell in 1 ms slices and polls write_idx after
each slice (same rules as the C++ In TOP's waitForFreshFrame()).

The Doorbell module of TDReceiver is a fake here, so no Win32 event and no real CUDA is needed.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import TDReceiver
from fakes.receiver_rig import ToxRig, tox_rig
from TDReceiver import FRAME_WAIT_DEFAULT_MS, FRAME_WAIT_MAX_MS, TDReceiverEngine, next_wait_slice_ms


class _FakeDoorbell:
    """Stand-in for the Doorbell module: counts calls and runs a hook on each wait."""

    def __init__(self, handle: object = 1234, on_wait=None) -> None:
        self.handle = handle
        self.on_wait = on_wait
        self.open_calls: list[str] = []
        self.wait_calls: list[int] = []
        self.closed: list[object] = []

    def doorbell_event_name(self, shm_name: str) -> str:
        return "Local\\cudalink_db_" + shm_name

    def open_doorbell(self, name: str) -> object:
        self.open_calls.append(name)
        return self.handle

    def wait(self, handle: object, timeout_ms: int) -> bool:
        self.wait_calls.append(timeout_ms)
        return bool(self.on_wait(len(self.wait_calls))) if self.on_wait else False

    def close(self, handle: object) -> None:
        self.closed.append(handle)


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


def _connected_engine(rig: ToxRig, monkeypatch: pytest.MonkeyPatch, fake: _FakeDoorbell) -> TDReceiverEngine:
    rig.connect()
    monkeypatch.setattr(TDReceiver, "_doorbell", fake)
    return rig.engine


def test_next_wait_slice_ms_rounds_up_and_stops() -> None:
    assert next_wait_slice_ms(0) == 0
    assert next_wait_slice_ms(-5) == 0
    assert next_wait_slice_ms(1) == 1  # a remainder under 1 ms still waits
    assert next_wait_slice_ms(999) == 1
    assert next_wait_slice_ms(3000) == 1  # never longer than one slice
    assert next_wait_slice_ms(3000, slice_ms=2) == 2
    assert next_wait_slice_ms(1500, slice_ms=4) == 2
    assert next_wait_slice_ms(1000, slice_ms=0) == 0


def test_frame_wait_ms_default_clamp_and_bad_value(rig: ToxRig) -> None:
    engine = rig.engine
    assert engine.frame_wait_ms() == FRAME_WAIT_DEFAULT_MS == 3  # par missing -> default

    for value, expected in ((0, 0), (5, 5), (99, FRAME_WAIT_MAX_MS), (-4, 0), ("x", 3)):
        engine._host.param_value = lambda name, v=value: v if name == "Framewaitms" else None
        assert engine.frame_wait_ms() == expected


def test_wait_off_or_not_connected_returns_at_once(
    rig: ToxRig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeDoorbell()
    engine = _connected_engine(rig, monkeypatch, fake)

    assert engine.wait_for_new_frame(0) is False
    engine.cleanup()
    assert engine.wait_for_new_frame(3) is False
    assert fake.open_calls == [] and fake.wait_calls == []


def test_no_doorbell_keeps_poll_once_and_retries_open(
    rig: ToxRig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeDoorbell(handle=None)
    engine = _connected_engine(rig, monkeypatch, fake)

    assert engine.wait_for_new_frame(3) is False
    assert engine.wait_for_new_frame(3) is False
    assert len(fake.open_calls) == 2  # the open is tried again on each waiting frame start
    assert fake.wait_calls == []


def test_wait_gets_frame_published_during_the_wait(
    rig: ToxRig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def publish_on_second_wait(n: int) -> bool:
        if n == 2:
            rig.sender.publish(1)
            return True
        return False  # first slice: timeout (or a signal another consumer took)

    fake = _FakeDoorbell(on_wait=publish_on_second_wait)
    engine = _connected_engine(rig, monkeypatch, fake)

    assert engine.has_new_frame() is False
    assert engine.wait_for_new_frame(8) is True
    assert fake.wait_calls == [1, 1]
    assert fake.open_calls == ["Local\\cudalink_db_" + rig.sender.name]
    assert engine.frame_wait_rescued_count == 1
    assert engine.get_stats()["rx_frame_wait_rescued"] == 1


def test_stale_wake_without_new_frame_waits_again_then_gives_up(
    rig: ToxRig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeDoorbell(on_wait=lambda n: True)  # every wake is stale: write_idx never moves
    engine = _connected_engine(rig, monkeypatch, fake)

    assert engine.wait_for_new_frame(2) is False
    # A fake wait returns at once, so the budget never runs out: the iteration cap ends it.
    assert len(fake.wait_calls) == 2 * 2 + 2
    assert engine.frame_wait_rescued_count == 0


def test_budget_end_stops_the_wait(
    rig: ToxRig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeDoorbell()
    engine = _connected_engine(rig, monkeypatch, fake)
    clock = iter([0.0, 0.0005, 0.0012, 0.0021, 0.0030, 0.0040, 0.0050])

    with monkeypatch.context() as patch:
        patch.setattr(TDReceiver.time, "perf_counter", lambda: next(clock))
        assert engine.wait_for_new_frame(2) is False  # deadline 2.0 ms; third check is at 2.1 ms
    assert fake.wait_calls == [1, 1]


def test_handle_is_reused_and_closed_on_cleanup(
    rig: ToxRig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeDoorbell()
    engine = _connected_engine(rig, monkeypatch, fake)

    engine.wait_for_new_frame(1)
    engine.wait_for_new_frame(1)
    assert len(fake.open_calls) == 1

    engine.cleanup()
    engine.cleanup()
    assert fake.closed == [1234]
    assert engine._doorbell_handle is None
