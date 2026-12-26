"""
A receiver notices a sender whose process ended without a shutdown flag.

Before, the Importer reported NO_FRAME for good while another process held the segment open.

All tests use FakeCUDAAdapter: no GPU required.
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterator
from multiprocessing.shared_memory import SharedMemory

import pytest
from fakes import FakeProcesses

import cuda_link._doorbell as db
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link._importer_port import ImportOutcome, ImportPolicy, ImportSpec
from cuda_link.cuda_runtime_types import ProtocolError
from cuda_link.importer import Importer, _NumpyBackend
from cuda_link.shm_protocol import (
    FORMAT_KIND_UNSIGNED,
    Metadata,
    SHMLayout,
    bump_version,
    publish_frame,
    set_shutdown,
    write_header,
)

_CRASH_LOG = "Producer process ended without a clean close"
_FIRST = 4242
_SECOND = 4343
_THIRD = 4444
_NO_SUCH_PID = 0x7FFF_FFF0


# ---------------------------------------------------------------------------
# ProcessWatch
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _child() -> Iterator[subprocess.Popen]:
    """A process that runs until the test ends it."""
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)  # noqa: S603
    try:
        yield child
    finally:
        child.kill()
        child.communicate(timeout=60)


def test_a_watch_sees_the_end_of_a_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "_PROCESS_POLL_S", 0.0)
    with _child() as child:
        watch = db.ProcessWatch(child.pid)
        assert watch.exited() is False
        child.kill()
        child.wait(timeout=60)  # on Linux an unreaped child still has its id
        assert watch.exited() is True
        watch.close()
        watch.close()
        assert watch.exited() is True


def test_a_process_that_does_not_exist_has_ended() -> None:
    assert db.ProcessWatch(_NO_SUCH_PID).exited() is True


def test_no_process_id_means_no_watch() -> None:
    assert db.ProcessWatch(0).exited() is False


def test_a_closed_watch_reports_nothing_new() -> None:
    with _child() as child:
        watch = db.ProcessWatch(child.pid)
        watch.close()
        child.kill()
        child.wait(timeout=60)
        assert watch.exited() is False


@pytest.mark.skipif(os.name != "nt", reason="Win32 process handles")
def test_a_process_that_may_not_be_opened_is_not_watched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db._k32, "OpenProcess", lambda *a: None)
    monkeypatch.setattr(db.ctypes, "get_last_error", lambda: 5)  # ERROR_ACCESS_DENIED

    assert db.ProcessWatch(_FIRST).exited() is False


@pytest.mark.parametrize(
    ("answer", "exited"),
    [(None, False), (PermissionError(), False), (ProcessLookupError(), True), (OverflowError(), True)],
    ids=["runs", "another-user", "gone", "no-pid"],
)
def test_off_windows_the_watch_asks_for_the_id(
    monkeypatch: pytest.MonkeyPatch, answer: Exception | None, exited: bool
) -> None:
    def kill(pid: int, signal: int) -> None:
        assert (pid, signal) == (_FIRST, 0)
        if answer is not None:
            raise answer

    monkeypatch.setattr(db, "_k32", None)
    monkeypatch.setattr(db.os, "kill", kill)

    assert db.ProcessWatch(_FIRST).exited() is exited


def test_off_windows_the_watch_asks_at_most_every_250_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[int] = []
    now = [100.0]
    monkeypatch.setattr(db, "_k32", None)
    monkeypatch.setattr(db.os, "kill", lambda pid, signal: asked.append(pid))
    monkeypatch.setattr(db.time, "monotonic", lambda: now[0])
    watch = db.ProcessWatch(_FIRST)

    for now[0] in (100.0, 100.1, 100.24, 100.25, 100.3):
        assert watch.exited() is False

    assert len(asked) == 2


# ---------------------------------------------------------------------------
# Importer
# ---------------------------------------------------------------------------


class _Segment:
    """A segment that this test holds open, as a second receiver does."""

    def __init__(self) -> None:
        self.name = f"test_crashed_sender_{uuid.uuid4().hex[:8]}"
        self.layout = SHMLayout(2)
        self.shm = SharedMemory(name=self.name, create=True, size=self.layout.total_size)

    def start(self, pid: int) -> None:
        """A sender of process *pid* starts on the segment."""
        write_header(self.shm.buf, self.layout.num_slots, pid)
        for slot in range(self.layout.num_slots):
            offset = self.layout.mem_handle_offset(slot)
            self.shm.buf[offset : offset + 128] = bytes([slot + 1]) * 128
        Metadata(4, 4, 4, FORMAT_KIND_UNSIGNED, 8, 0, 64).pack_into(self.shm.buf, self.layout)
        self.shm.buf[self.layout.shutdown_offset] = 0
        bump_version(self.shm.buf)

    def publish(self, write_idx: int) -> None:
        publish_frame(self.shm.buf, self.layout, write_idx, host_timestamp=0.0)

    def close_sender(self) -> None:
        set_shutdown(self.shm.buf, self.layout)


@pytest.fixture
def segment() -> Iterator[_Segment]:
    segment = _Segment()
    yield segment
    segment.shm.close()
    with contextlib.suppress(FileNotFoundError):
        segment.shm.unlink()


@pytest.fixture
def processes(monkeypatch: pytest.MonkeyPatch) -> FakeProcesses:
    processes = FakeProcesses()
    monkeypatch.setattr(db, "ProcessWatch", processes.watch)
    return processes


@contextlib.contextmanager
def _importer(segment: _Segment, *, reconnect: bool = True, timeout_ms: float = 1000.0) -> Iterator[Importer]:
    importer = Importer.open(
        ImportSpec(shm_name=segment.name, device=0, timeout_ms=timeout_ms),
        policy=ImportPolicy(
            wait_spin_us=0, allow_pageable_fallback=True, reconnect_enabled=reconnect, wait_backend="python"
        ),
        cuda=FakeCUDAAdapter(),
    )
    try:
        yield importer
    finally:
        importer.close()


def _outcome(importer: Importer) -> ImportOutcome:
    return importer.get_frame_numpy().outcome


def _crash_logs(caplog: pytest.LogCaptureFixture) -> int:
    return sum(_CRASH_LOG in record.getMessage() for record in caplog.records)


def test_the_end_of_a_real_process_is_a_shutdown(segment: _Segment, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "_PROCESS_POLL_S", 0.0)
    with _child() as sender:
        segment.start(sender.pid)
        with _importer(segment) as importer:
            assert _outcome(importer) is ImportOutcome.NO_FRAME
            sender.kill()
            sender.wait(timeout=60)
            assert _outcome(importer) is ImportOutcome.SHUTDOWN


def test_after_a_crash_the_importer_waits_for_the_next_sender(
    segment: _Segment, processes: FakeProcesses, caplog: pytest.LogCaptureFixture
) -> None:
    segment.start(_FIRST)
    with _importer(segment) as importer:
        assert _outcome(importer) is ImportOutcome.NO_FRAME
        processes.dead.add(_FIRST)

        assert _outcome(importer) is ImportOutcome.SHUTDOWN
        assert _crash_logs(caplog) == 1
        assert processes.watched == []
        # The segment is still there, with a dead sender: not a reason to connect again.
        for _ in range(4):
            assert _outcome(importer) is ImportOutcome.RECONNECTING
        assert processes.watched == []
        assert _crash_logs(caplog) == 1

        segment.start(_SECOND)
        importer.request_immediate_reconnect()
        assert _outcome(importer) is ImportOutcome.NO_FRAME
        segment.publish(1)
        assert _outcome(importer) is ImportOutcome.NEW_FRAME
        assert processes.watched == [_SECOND]


def test_without_reconnect_a_crash_closes_the_importer(segment: _Segment, processes: FakeProcesses) -> None:
    segment.start(_FIRST)
    with _importer(segment, reconnect=False) as importer:
        processes.dead.add(_FIRST)

        assert _outcome(importer) is ImportOutcome.SHUTDOWN
        assert importer._conn is None
        assert importer._retry is None


def test_a_frame_that_waits_is_delivered_before_the_crash_is_reported(
    segment: _Segment, processes: FakeProcesses
) -> None:
    segment.start(_FIRST)
    with _importer(segment) as importer:
        segment.publish(1)
        processes.dead.add(_FIRST)

        assert _outcome(importer) is ImportOutcome.NEW_FRAME
        assert _outcome(importer) is ImportOutcome.SHUTDOWN


def test_a_frame_written_just_before_the_exit_is_delivered(segment: _Segment, processes: FakeProcesses) -> None:
    segment.start(_FIRST)
    with _importer(segment) as importer:
        processes.dead.add(_FIRST)
        processes.at_exit = lambda: segment.publish(1)

        assert _outcome(importer) is ImportOutcome.NEW_FRAME
        assert _outcome(importer) is ImportOutcome.SHUTDOWN


def test_a_clean_close_just_before_the_exit_is_not_a_crash(
    segment: _Segment, processes: FakeProcesses, caplog: pytest.LogCaptureFixture
) -> None:
    segment.start(_FIRST)
    with _importer(segment) as importer:
        processes.dead.add(_FIRST)
        processes.at_exit = segment.close_sender

        assert _outcome(importer) is ImportOutcome.SHUTDOWN
        assert _crash_logs(caplog) == 0


def test_a_restart_between_two_calls_keeps_the_connection(segment: _Segment, processes: FakeProcesses) -> None:
    segment.start(_FIRST)
    with _importer(segment) as importer:
        assert _outcome(importer) is ImportOutcome.NO_FRAME
        processes.dead.add(_FIRST)
        segment.start(_SECOND)

        assert _outcome(importer) is ImportOutcome.RECONNECTING
        assert processes.watched == [_SECOND]
        assert _outcome(importer) is ImportOutcome.NO_FRAME


def test_a_sender_that_dies_before_its_event_fires(
    segment: _Segment,
    processes: FakeProcesses,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """It announced the frame, so no call is a NO_FRAME read of the segment."""
    segment.start(_FIRST)
    with _importer(segment, timeout_ms=20.0) as importer:
        monkeypatch.setattr(importer._cuda, "query_event", lambda event: False)
        segment.publish(1)

        assert _outcome(importer) is ImportOutcome.TIMEOUT
        assert _outcome(importer) is ImportOutcome.NO_FRAME
        processes.dead.add(_FIRST)
        assert _outcome(importer) is ImportOutcome.SHUTDOWN
        assert _crash_logs(caplog) == 1

        # Frame 1 of the next sender gets a full wait of its own.
        segment.start(_SECOND)
        segment.publish(1)
        assert _outcome(importer) is ImportOutcome.TIMEOUT


@pytest.mark.parametrize("reconnect", [True, False], ids=["reconnect", "no-reconnect"])
@pytest.mark.parametrize(
    ("last_act", "outcome"),
    [
        (lambda segment: segment.start(_SECOND), ImportOutcome.RECONNECTING),
        (lambda segment: segment.close_sender(), ImportOutcome.SHUTDOWN),
        (lambda segment: segment.publish(2), ImportOutcome.NEW_FRAME),
    ],
    ids=["restart", "clean-close", "newer-frame"],
)
def test_what_happens_during_the_wait_is_not_a_crash(
    segment: _Segment,
    processes: FakeProcesses,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    last_act: Callable[[_Segment], None],
    outcome: ImportOutcome,
    reconnect: bool,
) -> None:
    """The event of frame 1 never fires, and the segment changes while the Importer waits for it."""
    segment.start(_FIRST)
    with _importer(segment, reconnect=reconnect, timeout_ms=20.0) as importer:

        def during_the_wait(event: object) -> bool:
            if _FIRST not in processes.dead:
                last_act(segment)
                processes.dead.add(_FIRST)
            return False

        monkeypatch.setattr(importer._cuda, "query_event", during_the_wait)
        segment.publish(1)

        assert _outcome(importer) is ImportOutcome.NO_FRAME
        monkeypatch.setattr(importer._cuda, "query_event", lambda event: True)
        assert _outcome(importer) is outcome
        assert _crash_logs(caplog) == 0


def test_a_frame_that_cannot_be_delivered_does_not_hide_the_crash(
    segment: _Segment,
    processes: FakeProcesses,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each call reads the same frame again, so no call is a NO_FRAME read of the segment."""

    def fail(*args: object) -> None:
        raise RuntimeError("cannot read the frame")

    segment.start(_FIRST)
    with _importer(segment) as importer:
        with monkeypatch.context() as broken:
            broken.setattr(_NumpyBackend, "materialize", fail)
            segment.publish(1)
            for _ in range(2):
                with pytest.raises(RuntimeError, match="cannot read the frame"):
                    _outcome(importer)

            processes.dead.add(_FIRST)
            processes.at_exit = lambda: segment.publish(2)  # a last frame gets its own try
            with pytest.raises(RuntimeError, match="cannot read the frame"):
                _outcome(importer)
            assert _crash_logs(caplog) == 0
            assert _outcome(importer) is ImportOutcome.SHUTDOWN
            assert _crash_logs(caplog) == 1

        # Frame 2 of the next sender is a new frame.
        processes.at_exit = lambda: None
        segment.start(_SECOND)
        segment.publish(2)
        importer.request_immediate_reconnect()
        assert _outcome(importer) is ImportOutcome.NEW_FRAME


def test_a_failed_restart_forgets_the_frame_that_failed(
    segment: _Segment, processes: FakeProcesses, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frame 1 of the next sender is a new frame, also when it is the last one before a crash."""

    def fail(*args: object) -> None:
        raise RuntimeError("cannot read the frame")

    segment.start(_FIRST)
    with _importer(segment) as importer:
        segment.publish(1)
        with monkeypatch.context() as broken:
            broken.setattr(_NumpyBackend, "materialize", fail)
            with pytest.raises(RuntimeError, match="cannot read the frame"):
                _outcome(importer)

        # The second sender dies before the importer can open its handles.
        segment.start(_SECOND)
        processes.dead.update({_FIRST, _SECOND})
        assert _outcome(importer) is ImportOutcome.RECONNECTING
        assert processes.watched == []

        segment.start(_THIRD)
        importer.request_immediate_reconnect()
        _outcome(importer)
        assert processes.watched == [_THIRD]
        segment.publish(1)
        processes.dead.add(_THIRD)
        assert _outcome(importer) is ImportOutcome.NEW_FRAME
        assert _outcome(importer) is ImportOutcome.SHUTDOWN


def test_open_refuses_a_segment_of_a_dead_sender(segment: _Segment, processes: FakeProcesses) -> None:
    segment.start(_FIRST)
    processes.dead.add(_FIRST)
    cuda = FakeCUDAAdapter()

    with pytest.raises(ProtocolError, match=f"process {_FIRST} has ended"):
        Importer.open(
            ImportSpec(shm_name=segment.name, device=0),
            policy=ImportPolicy(reconnect_enabled=False, wait_backend="python"),
            cuda=cuda,
        )

    assert cuda.opened_mem_handles == {}
    assert processes.watched == []


def test_a_sender_without_a_process_id_is_not_watched(segment: _Segment, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    segment.start(0)
    with _importer(segment) as importer:
        for _ in range(3):
            assert _outcome(importer) is ImportOutcome.NO_FRAME
    assert _crash_logs(caplog) == 0
