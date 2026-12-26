"""
TDReceiverEngine: a sender whose process ended without a shutdown flag.

The segment stays in memory while another process holds it, so the Receiver must not take
"no new frame" for "the sender is paused", and must not connect to a dead sender.
"""

from __future__ import annotations

import pytest
from fakes import FakeProcesses

from cuda_link.shm_protocol import SHMLayout, publish_frame, set_shutdown, write_sender_pid

from .test_tdreceiver_initialize import _FakeCuda, _Rig, _rig, _segment

_FIRST = 4242
_SECOND = 4343
_CRASH_LOG = "ended without a clean close"


@pytest.fixture
def processes(monkeypatch: pytest.MonkeyPatch) -> FakeProcesses:
    import TDReceiver as TDReceiverMod

    processes = FakeProcesses()
    monkeypatch.setattr(TDReceiverMod._doorbell, "ProcessWatch", processes.watch)
    return processes


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch, processes: FakeProcesses) -> _Rig:
    """A Receiver that is connected to the sender with pid _FIRST and has seen no frame."""
    data = _segment()
    write_sender_pid(memoryview(data), _FIRST)
    rig = _rig(monkeypatch, data, _FakeCuda())
    assert rig.engine.initialize_receiver() is True
    assert processes.watched == [_FIRST]
    assert rig.engine.has_new_frame() is False
    return rig


def _crash_logs(rig: _Rig) -> int:
    return sum(_CRASH_LOG in message for message in rig.logs)


def test_a_crash_ends_the_connection(rig: _Rig, processes: FakeProcesses) -> None:
    processes.dead.add(_FIRST)

    assert rig.engine.has_new_frame() is True  # import_frame must run
    assert rig.engine.import_frame(None) is False

    assert _crash_logs(rig) == 1
    assert rig.engine._initialized is False
    assert rig.shm.closed is True
    assert len(rig.cuda.mem_closed) == 1
    assert processes.watched == []


def test_after_a_crash_the_dead_sender_is_not_connected_again(rig: _Rig, processes: FakeProcesses) -> None:
    processes.dead.add(_FIRST)
    rig.engine.import_frame(None)
    opened = len(rig.cuda.mem_opened)

    for _ in range(20):
        assert rig.engine.import_frame(None) is False
    assert len(rig.cuda.mem_opened) == opened
    assert processes.watched == []
    assert any("Sender process 4242 has ended" in message for message in rig.logs)
    assert rig.engine._retry.retry_interval_frames > 1  # it backs off, as without a segment

    write_sender_pid(rig.shm.buf, _SECOND)
    rig.engine.request_immediate_reconnect()
    rig.engine.import_frame(None)
    assert rig.engine._initialized is True
    assert processes.watched == [_SECOND]


def test_a_clean_close_just_before_the_exit_is_not_a_crash(rig: _Rig, processes: FakeProcesses) -> None:
    processes.dead.add(_FIRST)
    processes.at_exit = lambda: set_shutdown(rig.shm.buf, SHMLayout(1))

    assert rig.engine.import_frame(None) is False

    assert _crash_logs(rig) == 0
    assert any("Sender shutdown detected" in message for message in rig.logs)
    assert rig.engine._initialized is False


def test_a_frame_written_just_before_the_exit_is_read(rig: _Rig, processes: FakeProcesses) -> None:
    copied: list[object] = []
    rig.cuda.stream_synchronize = copied.append  # the slot has no event: this is its wait

    class _Top:
        def copy_cuda_memory(self, *args: object, **kwargs: object) -> None: ...

    processes.dead.add(_FIRST)
    processes.at_exit = lambda: publish_frame(rig.shm.buf, SHMLayout(1), 1, host_timestamp=0.0)

    rig.engine.import_frame(_Top())

    assert _crash_logs(rig) == 0
    assert rig.engine._connection.last_write_idx == 1
    assert len(copied) == 1


def test_a_restart_moves_the_watch_to_the_new_process(rig: _Rig, processes: FakeProcesses) -> None:
    restarted = _segment(version=8, mem_tags=[9])
    write_sender_pid(memoryview(restarted), _SECOND)
    rig.shm.buf[:] = restarted
    processes.dead.add(_FIRST)

    assert rig.engine.import_frame(None) is False  # refreshed in place, no frame yet

    assert rig.engine._initialized is True
    assert processes.watched == [_SECOND]
    assert rig.engine.has_new_frame() is False
    assert _crash_logs(rig) == 0


def test_a_restarted_sender_that_died_too_is_not_opened(rig: _Rig, processes: FakeProcesses) -> None:
    opened = len(rig.cuda.mem_opened)
    restarted = _segment(version=8, mem_tags=[9])
    write_sender_pid(memoryview(restarted), _SECOND)
    rig.shm.buf[:] = restarted
    processes.dead.update({_FIRST, _SECOND})

    assert rig.engine.import_frame(None) is False

    assert len(rig.cuda.mem_opened) == opened
    assert any("Sender process 4343 has ended" in message for message in rig.logs)
    assert rig.engine._initialized is False
    assert processes.watched == []


def test_the_watch_is_open_while_the_receiver_connects(rig: _Rig, processes: FakeProcesses) -> None:
    """The system may give the process id to another process when no handle is open."""
    rig.engine.cleanup()
    rig.shm.closed = False
    opened = rig.engine.cuda.ipc_open_mem_handle
    seen: list[list[int]] = []

    def open_and_look(handle: object, flags: int = 1) -> object:
        seen.append(list(processes.watched))
        return opened(handle, flags)

    rig.engine.cuda.ipc_open_mem_handle = open_and_look
    assert rig.engine.initialize_receiver() is True
    assert seen == [[_FIRST]]
    assert processes.watched == [_FIRST]


@pytest.mark.parametrize("step", ["ipc_open_mem_handle", "make_cuda_shape"], ids=["open-handle", "after-commit"])
def test_a_failed_connect_leaves_no_watch_open(
    rig: _Rig, processes: FakeProcesses, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """The first step fails before the connection owns the watch, the second one after."""

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("no")

    rig.engine.cleanup()
    rig.shm.closed = False
    monkeypatch.setattr(rig.engine.cuda if step == "ipc_open_mem_handle" else rig.engine._host, step, fail)

    assert rig.engine.initialize_receiver() is False
    assert processes.watched == []


def test_a_sender_that_dies_while_the_receiver_connects(rig: _Rig, processes: FakeProcesses) -> None:
    """The watch of the connection says so on the next frame start."""
    rig.engine.cleanup()
    rig.shm.closed = False
    opened = rig.engine.cuda.ipc_open_mem_handle

    def open_and_die(handle: object, flags: int = 1) -> object:
        processes.dead.add(_FIRST)
        return opened(handle, flags)

    rig.engine.cuda.ipc_open_mem_handle = open_and_die  # the adapter keeps the methods it used
    assert rig.engine.initialize_receiver() is True
    assert rig.engine.has_new_frame() is True
    assert rig.engine.import_frame(None) is False
    assert _crash_logs(rig) == 1
