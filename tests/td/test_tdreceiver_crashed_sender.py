"""
The .tox Receiver and a sender whose process ended without a shutdown flag.

The segment stays in memory while another process holds it, so the Receiver must not take "no new
frame" for "the sender is paused", and must not connect to a dead sender. The rules are in
test_receiver_rules.py; here is what the Textport says, and the frame start that finds the crash.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fakes.receiver_rig import FIRST_PID, SECOND_PID, ToxRig, tox_rig

_CRASH_LOG = "ended without a clean close"


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


def _crash_logs(rig: ToxRig) -> int:
    return sum(_CRASH_LOG in message for message in rig.logs)


def test_a_crash_is_logged_once(rig: ToxRig) -> None:
    rig.connect()
    rig.processes.dead.add(FIRST_PID)

    assert rig.engine.has_new_frame() is True  # import_frame() must run
    assert rig.cook() is False

    assert _crash_logs(rig) == 1
    rig.assert_nothing_open()


def test_the_dead_sender_is_not_connected_again(rig: ToxRig) -> None:
    rig.connect()
    rig.processes.dead.add(FIRST_PID)
    rig.cook()
    calls = len(rig.cuda.calls)

    for _ in range(20):
        assert rig.cook() is False
    assert len(rig.cuda.calls) == calls
    assert rig.processes.watched == []
    assert rig.logged(f"Sender process {FIRST_PID} has ended")
    assert rig.engine._retry.retry_interval_frames > 1  # it backs off, as without a segment

    rig.sender.start(SECOND_PID, tag=2)
    rig.engine.request_immediate_reconnect()
    rig.cook()
    assert rig.engine.is_ready() is True
    assert rig.processes.watched == [SECOND_PID]


def test_a_clean_close_just_before_the_exit_is_not_a_crash(rig: ToxRig) -> None:
    rig.connect()
    rig.processes.dead.add(FIRST_PID)
    rig.processes.at_exit = rig.sender.shut_down

    assert rig.cook() is False

    assert _crash_logs(rig) == 0
    assert rig.logged("Sender shutdown detected")
    assert rig.engine.is_ready() is False


def test_the_segment_of_a_sender_that_closed_and_ended_is_quiet(rig: ToxRig) -> None:
    """Another process can hold that segment for hours, and the Receiver looks at it again and again."""
    rig.connect()
    rig.sender.shut_down()
    rig.processes.dead.add(FIRST_PID)
    rig.cook()
    rig.forced_logs.clear()

    for _ in range(20):
        assert rig.cook() is False

    assert rig.logged(f"Sender process {FIRST_PID} has ended")
    assert rig.forced_logs == []


def test_a_frame_written_just_before_the_exit_is_shown(rig: ToxRig) -> None:
    rig.connect()
    rig.processes.dead.add(FIRST_PID)
    rig.processes.at_exit = lambda: rig.sender.publish(1)

    assert rig.cook() is True

    assert _crash_logs(rig) == 0
    assert rig.engine.write_idx == 1


def test_a_restarted_sender_that_died_too(rig: ToxRig) -> None:
    rig.connect()
    rig.sender.start(SECOND_PID, tag=2)
    rig.processes.dead.update({FIRST_PID, SECOND_PID})

    assert rig.cook() is False

    assert rig.logged(f"Sender process {SECOND_PID} has ended")
    assert _crash_logs(rig) == 0
    rig.assert_nothing_open()


def test_a_sender_that_dies_while_the_receiver_connects(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The watch of the connection says so on the next frame start."""
    real = rig.cuda.ipc_open_mem_handle

    def open_and_die(handle: object, flags: int = 1) -> object:
        rig.processes.dead.add(FIRST_PID)
        return real(handle, flags)

    monkeypatch.setattr(rig.cuda, "ipc_open_mem_handle", open_and_die)
    rig.connect()

    assert rig.engine.has_new_frame() is True
    assert rig.cook() is False
    assert _crash_logs(rig) == 1
