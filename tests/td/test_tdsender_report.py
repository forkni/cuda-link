"""The periodic Debug line of the .tox Sender: windowed FPS, and where the time of a frame goes.

The Sender logs one line every CUDALINK_SENDER_REPORT_EVERY published frames when Debug is on. It does
not depend on CUDALINK_EXPORT_PROFILE. The Sender runs on a fake clock here that moves only inside the
source TOP, the host and the fake CUDA, so each number in the line is exact.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Generator
from typing import Any, Callable

import pytest
import TDSender
from fakes.sender_rig import SenderRig, Source, sender_rigs
from TDConfig import TDSenderConfig

_EVERY = 5
_PERIOD_S = 0.02  # 50 FPS


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


class _TimedSender:
    """A Sender whose steps take the time (µs) that ``cost`` has for them."""

    def __init__(self, rig: SenderRig, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rig = rig
        # pre: until cuda_memory(). prep: from there to export(). post: from there to the status.
        self.cost = {"pre": 10, "cuda_memory": 300, "prep": 20, "export": 100, "post": 30}
        self.period_s = _PERIOD_S
        monkeypatch.setattr(TDSender, "time", types.SimpleNamespace(perf_counter=rig.clock.monotonic))
        for owner, call, step in (
            (rig.host, "is_active", "pre"),
            (rig.source, "cuda_memory", "cuda_memory"),
            (rig.host, "abs_frame", "prep"),
            (rig.cuda, "stream_synchronize", "export"),
            (rig.host, "set_info_status", "post"),
        ):
            monkeypatch.setattr(owner, call, self._timed(getattr(owner, call), step))
        rig.open()

    def _timed(self, call: Callable[..., Any], step: str) -> Callable[..., Any]:
        def _call(*args: Any, **kwargs: Any) -> Any:
            self.rig.clock.advance(self.cost[step] * 1e-6)
            return call(*args, **kwargs)

        return _call

    def frames(self, count: int) -> None:
        """Cook *count* frames, each one period after the start of the one before."""
        for _ in range(count):
            start = self.rig.clock.now
            assert self.rig.cook() is True
            self.rig.clock.now = start + self.period_s

    @property
    def lines(self) -> list[str]:
        return self.rig.logged(" FPS |")


def _config(report_every: int = _EVERY) -> TDSenderConfig:
    return TDSenderConfig(activation_barrier=False, report_every=report_every)


@pytest.fixture
def sender(make_rig: Callable[..., SenderRig], monkeypatch: pytest.MonkeyPatch) -> _TimedSender:
    return _TimedSender(make_rig(Source("rgba8fixed", 64, 48), config=_config(), verbose=True), monkeypatch)


def test_silent_when_debug_is_off(make_rig: Callable[..., SenderRig], monkeypatch: pytest.MonkeyPatch) -> None:
    sender = _TimedSender(make_rig(config=_config()), monkeypatch)

    sender.frames(2 * _EVERY)

    assert sender.lines == []


def test_one_line_for_each_window(sender: _TimedSender) -> None:
    sender.frames(_EVERY - 1)
    assert sender.lines == []

    sender.frames(1 + _EVERY + _EVERY - 1)
    assert [line.split("|")[0].strip() for line in sender.lines] == ["Frame     5", "Frame    10"]


def test_the_line_shows_where_the_time_of_a_frame_goes(sender: _TimedSender) -> None:
    sender.frames(2 * _EVERY)

    assert sender.lines[1] == (
        "Frame    10 |  50.0 FPS | shape=(48, 64, 4) dtype=uint8 | "
        "cuda_memory=300.0 µs avg | export=100.0 µs avg | pre=10.0 prep=20.0 post=30.0 µs avg (write_idx=10)"
    )


def test_each_line_has_the_numbers_of_its_own_window(sender: _TimedSender) -> None:
    """Not the average since the start: that hid a change of the export time."""
    sender.frames(2 * _EVERY)
    sender.cost = {"pre": 11, "cuda_memory": 600, "prep": 22, "export": 200, "post": 33}
    sender.period_s = 2 * _PERIOD_S
    sender.frames(_EVERY)

    line = sender.lines[2]
    assert "cuda_memory=600.0 µs avg | export=200.0 µs avg | pre=11.0 prep=22.0 post=33.0 µs avg" in line

    sender.frames(_EVERY)
    assert "|  25.0 FPS |" in sender.lines[3]


def test_a_frame_that_reopens_the_stream_is_no_sample_of_a_steady_frame(
    make_rig: Callable[..., SenderRig], monkeypatch: pytest.MonkeyPatch
) -> None:
    sender = _TimedSender(make_rig(config=_config(report_every=1), verbose=True), monkeypatch)
    sender.frames(2)

    sender.rig.source.show("rgba32float")
    sender.frames(1)
    assert sender.lines[-1] == (
        "Frame     1 |   0.0 FPS | shape=(64, 64, 4) dtype=float32 | export=100.0 µs avg (write_idx=1)"
    )

    sender.frames(1)
    assert "pre=10.0 prep=20.0 post=30.0 µs avg (write_idx=2)" in sender.lines[-1]


def _change_the_format(rig: SenderRig) -> None:
    rig.source.show("rgba32float")


def _toggle_active(rig: SenderRig) -> None:
    rig.engine.cleanup()
    rig.let_old_ring_go()
    rig.open()


@pytest.mark.parametrize("restart", [_change_the_format, _toggle_active], ids=["format-change", "active-toggle"])
def test_a_new_stream_starts_a_new_window(sender: _TimedSender, restart: Callable[[SenderRig], None]) -> None:
    """The frame count starts at 0 again. With the old window the line showed a negative FPS and
    the export time of the old stream (seen live after a uint8 -> float32 switch, v1.10.3)."""
    sender.cost["export"] = 1000
    sender.frames(3 * _EVERY - 1)
    sender.cost["export"] = 100

    restart(sender.rig)
    sender.frames(_EVERY)

    line = sender.lines[-1]
    assert line.startswith("Frame     5 |")
    assert float(line.split("|")[1].split()[0]) > 0, line
    assert "export=100.0 µs avg" in line


def test_the_environment_sets_the_window(make_rig: Callable[..., SenderRig], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDALINK_SENDER_REPORT_EVERY", "3")
    config = dataclasses.replace(TDSenderConfig.from_env(), activation_barrier=False)
    sender = _TimedSender(make_rig(config=config, verbose=True), monkeypatch)

    sender.frames(3)

    assert len(sender.lines) == 1
