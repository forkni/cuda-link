"""
TDReceiverEngine.has_new_frame(): the cheap check on each frame start.

It returns False only when import_frame() would find nothing: then the cook of ImportBuffer is
skipped. A False in any other state would hide a frame, a restart, a shutdown or a crash.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from fakes.receiver_rig import FIRST_PID, SECOND_PID, ToxRig, tox_rig


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


def test_not_connected(rig: ToxRig) -> None:
    """The retry counts frames, so import_frame() must run."""
    assert rig.engine.has_new_frame() is True


def test_idle(rig: ToxRig) -> None:
    rig.connect()

    assert rig.engine.has_new_frame() is False


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(lambda rig: rig.sender.publish(1), id="new-frame"),
        pytest.param(lambda rig: rig.sender.start(SECOND_PID, tag=2), id="restart"),
        pytest.param(lambda rig: rig.sender.shut_down(), id="shutdown"),
        pytest.param(lambda rig: rig.processes.dead.add(FIRST_PID), id="crash"),
    ],
)
def test_each_thing_that_a_sender_can_do(rig: ToxRig, event: Callable[[ToxRig], None]) -> None:
    rig.connect()

    event(rig)

    assert rig.engine.has_new_frame() is True


def test_the_check_does_not_take_the_frame(rig: ToxRig) -> None:
    rig.connect()
    rig.sender.publish(1)

    assert rig.engine.has_new_frame() is True
    assert rig.engine.has_new_frame() is True
    assert rig.cook() is True
    assert rig.engine.has_new_frame() is False


def test_a_segment_that_cannot_be_read(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """import_frame() decides what to do with it."""
    import Importer
    import TDReceiver

    def fail(buf: object) -> None:
        raise ValueError("released memoryview")

    rig.connect()
    for module in (Importer, TDReceiver):
        monkeypatch.setattr(module, "read_write_idx", fail, raising=False)

    assert rig.engine.has_new_frame() is True
