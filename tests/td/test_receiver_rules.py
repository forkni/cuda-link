"""
The receiver rules of the wire protocol, for the Importer and for the .tox Receiver.

Each test runs once for each receiver, through its interface: ``Importer.open()`` with
``get_frame_numpy()``, and ``TDReceiverEngine.import_frame()``. The sender is a real (small)
SharedMemory segment, and CUDA is a recording fake: no GPU.

Where the two receivers answer in different ways, the test has one expected value for each.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from ctypes import c_void_p
from multiprocessing.shared_memory import SharedMemory

import pytest
from fakes import FakeProcesses, FakeTDHost, FakeTOPHandle
from fakes.receiver_rig import FIRST_PID, SECOND_PID, FakeSender, RecordingCuda

import cuda_link._doorbell as package_doorbell
import cuda_link.importer as importer_module
from cuda_link._importer_port import ImportOutcome, ImportPolicy, ImportSpec
from cuda_link.importer import Importer
from cuda_link.shm_protocol import MAGIC_OFFSET, NUM_SLOTS_OFFSET

pytest.importorskip("numpy")

IMPORTER = "importer"
TOX = "tox"
_SLOTS = 2


# ---------------------------------------------------------------------------
# The two receivers behind one test interface
# ---------------------------------------------------------------------------


class _ImporterReceiver:
    kind = IMPORTER

    def __init__(self, name: str, cuda: RecordingCuda) -> None:
        self._importer = Importer.open(
            ImportSpec(shm_name=name, device=0),
            policy=ImportPolicy(
                wait_spin_us=0, allow_pageable_fallback=True, reconnect_enabled=True, wait_backend="python"
            ),
            cuda=cuda,
        )

    def poll(self) -> bool:
        """One frame of the receiver. True when it delivered a new sender frame."""
        return self._importer.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME

    @property
    def connected(self) -> bool:
        return self._importer.is_ready()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._importer._format.shape

    def connect_now(self) -> None:
        self._importer.request_immediate_reconnect()

    def close(self) -> None:
        self._importer.close()


class _ToxReceiver:
    kind = TOX

    def __init__(self, name: str, cuda: RecordingCuda) -> None:
        from TDConfig import TDReceiverConfig
        from TDReceiver import TDReceiverEngine

        self.host = FakeTDHost(params={"Active": True})
        self.top = FakeTOPHandle()
        self._engine = TDReceiverEngine(
            host=self.host,
            config=TDReceiverConfig(),
            cuda=cuda,
            log_fn=lambda *a, **k: None,
            num_slots=_SLOTS,
            device=0,
            shm_name=name,
            verbose=False,
        )
        self._engine.import_frame(self.top)  # the first cook connects, as Importer.open() does

    def poll(self) -> bool:
        return self._engine.import_frame(self.top)

    @property
    def connected(self) -> bool:
        return self._engine.is_ready()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._engine._format.shape

    def connect_now(self) -> None:
        self._engine.request_immediate_reconnect()

    def close(self) -> None:
        self._engine.cleanup()


_RECEIVERS = {IMPORTER: _ImporterReceiver, TOX: _ToxReceiver}


class _Rig:
    """One sender, one receiver, and the fake machine they run on."""

    def __init__(self, kind: str, processes: FakeProcesses) -> None:
        self.kind = kind
        self.processes = processes
        self.sender = FakeSender()
        self.cuda = RecordingCuda()
        self.receiver: _ImporterReceiver | _ToxReceiver | None = None

    def open(self) -> _ImporterReceiver | _ToxReceiver:
        self.receiver = _RECEIVERS[self.kind](self.sender.name, self.cuda)
        return self.receiver

    def polls_until_connect_attempt(self, limit: int = 200) -> int:
        """Polls up to and including the next one that asks for the segment."""
        before = self.attempts
        for count in range(1, limit + 1):
            self.receiver.poll()
            if self.attempts > before:
                return count
        raise AssertionError(f"no connect attempt in {limit} polls")

    attempts = 0

    def assert_nothing_open(self) -> None:
        assert self.receiver.connected is False
        assert self.cuda.open_slots == 0
        assert self.cuda.open_events == 0
        assert self.processes.watched == []
        self.sender.close()
        assert self.sender.segment_is_gone()


@pytest.fixture(params=[IMPORTER, TOX])
def rig(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Rig]:
    import Doorbell
    import Importer as MirrorImporter

    processes = FakeProcesses()
    monkeypatch.setattr(package_doorbell, "ProcessWatch", processes.watch)
    monkeypatch.setattr(Doorbell, "ProcessWatch", processes.watch)
    rig = _Rig(request.param, processes)

    class _CountedSharedMemory(SharedMemory):
        def __init__(self, name: str) -> None:
            rig.attempts += 1
            super().__init__(name=name)

    for module in (importer_module, MirrorImporter):
        monkeypatch.setattr(module, "SharedMemory", _CountedSharedMemory)
    yield rig
    if rig.receiver is not None:
        rig.receiver.close()
    rig.sender.close()


# ---------------------------------------------------------------------------
# Connect
# ---------------------------------------------------------------------------


def test_connect_opens_every_slot_and_follows_the_format(rig: _Rig) -> None:
    rig.sender.start(shape=(4, 8, 4))
    receiver = rig.open()

    assert receiver.connected is True
    assert receiver.shape == (4, 8, 4)
    assert rig.cuda.calls == [("open", 0x10), ("open", 0x11)]
    assert rig.cuda.open_events == _SLOTS
    assert rig.processes.watched == [FIRST_PID]


def test_a_receiver_that_starts_first_waits_for_the_sender(rig: _Rig) -> None:
    receiver = rig.open()
    assert receiver.connected is False

    rig.sender.start()
    receiver.connect_now()
    receiver.poll()

    assert receiver.connected is True


def _foreign_magic(rig: _Rig) -> None:
    rig.sender.buf[MAGIC_OFFSET] ^= 0xFF


def _no_slots(rig: _Rig) -> None:
    rig.sender.buf[NUM_SLOTS_OFFSET] = 0


def _too_many_slots(rig: _Rig) -> None:
    rig.sender.buf[NUM_SLOTS_OFFSET] = 11


def _shutdown_flag(rig: _Rig) -> None:
    rig.sender.shut_down()


def _dead_sender(rig: _Rig) -> None:
    rig.processes.dead.add(FIRST_PID)


@pytest.mark.parametrize(
    "spoil",
    [_foreign_magic, _no_slots, _too_many_slots, _shutdown_flag, _dead_sender],
    ids=["foreign magic", "no slots", "too many slots", "shutdown flag", "dead sender"],
)
def test_a_segment_that_cannot_be_used_is_refused_before_any_handle(rig: _Rig, spoil: object) -> None:
    rig.sender.start()
    spoil(rig)
    rig.open()

    assert rig.cuda.calls == []
    rig.assert_nothing_open()


@pytest.mark.same_process_check
def test_a_sender_in_this_process_is_refused(rig: _Rig) -> None:
    rig.sender.start(os.getpid())
    rig.open()

    assert rig.cuda.calls == []
    rig.assert_nothing_open()


@pytest.mark.parametrize("which", ["fail_mem_open_at", "fail_event_open_at"], ids=["memory", "event"])
@pytest.mark.parametrize("slot", [1, 2], ids=["first slot", "second slot"])
def test_a_slot_that_does_not_open_rolls_the_connect_back(rig: _Rig, which: str, slot: int) -> None:
    rig.sender.start()
    setattr(rig.cuda, which, slot)
    receiver = rig.open()
    assert receiver.connected is False
    assert (rig.cuda.open_slots, rig.cuda.open_events, rig.processes.watched) == (0, 0, [])

    receiver.connect_now()
    receiver.poll()
    assert receiver.connected is True
    assert rig.cuda.open_slots == _SLOTS

    receiver.close()
    rig.assert_nothing_open()


def test_an_os_error_on_a_later_slot(rig: _Rig) -> None:
    """A CUDA port can raise it in place of a RuntimeError. The slots before it must close too."""
    rig.sender.start()
    rig.cuda.error = OSError
    rig.cuda.fail_mem_open_at = 2
    receiver = rig.open()

    assert receiver.connected is False
    assert (rig.cuda.open_slots, rig.cuda.open_events, rig.processes.watched) == (0, 0, [])


def test_a_receiver_that_cannot_use_the_connection_rolls_it_back(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The slots are open, then the receiver's own part of the connect fails."""

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected")

    rig.sender.start()
    monkeypatch.setattr(importer_module, "_build_cupy_views", fail)
    monkeypatch.setattr(FakeTDHost, "make_cuda_shape", fail)
    rig.open()

    assert rig.cuda.calls.count(("close", 0)) == _SLOTS
    rig.assert_nothing_open()


# ---------------------------------------------------------------------------
# Connect: states in which the two receivers do not agree
# ---------------------------------------------------------------------------


def test_version_0_is_not_ready(rig: _Rig) -> None:
    """The first sender still writes its header."""
    rig.sender.start(commit=False)
    receiver = rig.open()
    assert receiver.connected is False
    assert rig.cuda.calls == []

    rig.sender.commit()
    receiver.connect_now()
    receiver.poll()
    assert receiver.connected is True


def test_no_metadata_is_not_ready(rig: _Rig) -> None:
    rig.sender.start(metadata=False)
    receiver = rig.open()
    assert receiver.connected is False
    assert rig.cuda.calls == []

    rig.sender.start(shape=(4, 8, 4))
    receiver.connect_now()
    receiver.poll()
    assert receiver.connected is True
    assert receiver.shape == (4, 8, 4)


def test_a_data_size_that_is_not_the_size_of_the_frame_is_refused(rig: _Rig) -> None:
    rig.sender.start(data_size=127)
    rig.open()

    assert rig.cuda.calls == []
    rig.assert_nothing_open()


def test_memory_handles_that_are_not_written_are_not_opened(rig: _Rig) -> None:
    rig.sender.start(handles=False)
    rig.open()

    assert rig.cuda.calls == []
    rig.assert_nothing_open()


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def test_each_frame_is_delivered_once(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    assert receiver.poll() is False

    rig.sender.publish(1)
    assert [receiver.poll(), receiver.poll()] == [True, False]
    rig.sender.publish(2)
    rig.sender.publish(3)  # the newest one wins
    assert [receiver.poll(), receiver.poll()] == [True, False]


def test_a_frame_published_before_the_connect_is_delivered(rig: _Rig) -> None:
    rig.sender.start()
    rig.sender.publish(5)
    receiver = rig.open()

    if rig.kind == TOX:  # the cook that connects also shows the frame
        assert len(receiver.top.copy_cuda_calls) == 1
    else:
        assert receiver.poll() is True
    assert receiver.poll() is False


def test_a_frame_whose_delivery_fails_once(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Importer gives the frame to the next call. The .tox Receiver drops it (decided 2026-12-26)."""
    rig.sender.start()
    receiver = rig.open()
    rig.sender.publish(1)

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected delivery failure")

    with monkeypatch.context() as broken:
        broken.setattr(importer_module._NumpyBackend, "materialize", fail)
        broken.setattr(FakeTOPHandle, "copy_cuda_memory", fail)
        if rig.kind == IMPORTER:
            with pytest.raises(RuntimeError, match="injected delivery failure"):
                receiver.poll()
        else:
            assert receiver.poll() is False

    assert receiver.connected is True
    assert receiver.poll() is {IMPORTER: True, TOX: False}[rig.kind]
    rig.sender.publish(2)
    assert receiver.poll() is True


# ---------------------------------------------------------------------------
# The end of a sender
# ---------------------------------------------------------------------------


def test_a_shutdown_releases_everything_and_the_next_sender_is_found(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.sender.publish(7)
    receiver.poll()

    rig.sender.shut_down()
    assert receiver.poll() is False
    assert receiver.connected is False
    assert (rig.cuda.open_slots, rig.cuda.open_events, rig.processes.watched) == (0, 0, [])

    rig.sender.start(SECOND_PID, tag=2)
    rig.sender.publish(7)  # the same write_idx as the last frame of the first sender
    receiver.connect_now()
    assert receiver.poll() is True
    assert rig.processes.watched == [SECOND_PID]


def test_a_crash_ends_the_connection(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.processes.dead.add(FIRST_PID)

    assert receiver.poll() is False
    rig.assert_nothing_open()


@pytest.mark.parametrize("before_the_exit", ["frame", "restart"], ids=str)
def test_what_a_sender_writes_just_before_its_exit_is_read(rig: _Rig, before_the_exit: str) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.processes.dead.add(FIRST_PID)
    if before_the_exit == "frame":
        rig.processes.at_exit = lambda: rig.sender.publish(1)
        assert receiver.poll() is True
    else:
        rig.processes.at_exit = lambda: rig.sender.start(SECOND_PID, tag=2)
        assert receiver.poll() is False
        assert receiver.connected is True
        assert rig.processes.watched == [SECOND_PID]


def test_the_wait_after_failed_connects_grows(rig: _Rig) -> None:
    rig.open()
    rig.receiver.connect_now()

    waits = [rig.polls_until_connect_attempt() for _ in range(6)]

    # Both start at the second value of (1, 2, 4, 8, ...): the attempt counts itself first. The
    # .tox Receiver has counted its first cook already; Importer.open() does not count.
    assert waits == {IMPORTER: [1, 2, 4, 8, 16, 32], TOX: [1, 4, 8, 16, 32, 64]}[rig.kind]


def test_the_end_of_a_connection_forgets_the_attempts_before_it(rig: _Rig) -> None:
    """After many failed attempts, one sender, and its shutdown."""
    rig.open()
    for _ in range(9):
        rig.receiver.connect_now()
        rig.receiver.poll()
    rig.sender.start()
    rig.receiver.connect_now()
    rig.receiver.poll()
    assert rig.receiver.connected is True
    rig.sender.shut_down()
    rig.receiver.poll()

    assert [rig.polls_until_connect_attempt() for _ in range(3)] == [1, 2, 4]


# ---------------------------------------------------------------------------
# A sender that restarts on the same segment
# ---------------------------------------------------------------------------


def test_a_restart_opens_the_new_ring_and_its_first_frame_is_new(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.sender.publish(1)
    assert receiver.poll() is True

    rig.sender.start(SECOND_PID, tag=2, shape=(8, 16, 4), dtype="float32")
    rig.sender.publish(1)
    assert receiver.poll() is False  # this call reopens
    assert receiver.connected is True
    assert receiver.shape == (8, 16, 4)
    assert (rig.cuda.open_slots, rig.cuda.open_events) == (_SLOTS, _SLOTS)
    assert rig.processes.watched == [SECOND_PID]
    assert receiver.poll() is True


def test_a_restart_closes_the_old_ring_before_it_opens_the_new_one(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.cuda.calls.clear()

    rig.sender.start(SECOND_PID, tag=2)
    receiver.poll()

    assert rig.cuda.calls == [("close", 0)] * _SLOTS + [("open", 0x20), ("open", 0x21)]


@pytest.mark.parametrize("which", ["fail_mem_open_at", "fail_event_open_at"], ids=["memory", "event"])
def test_a_restart_that_does_not_open_leaves_nothing_open(rig: _Rig, which: str) -> None:
    rig.sender.start()
    receiver = rig.open()

    rig.sender.start(SECOND_PID, tag=2)
    setattr(rig.cuda, which, 2)
    assert receiver.poll() is False
    assert receiver.connected is False
    assert (rig.cuda.open_slots, rig.cuda.open_events, rig.processes.watched) == (0, 0, [])

    assert receiver.poll() is False  # the next call connects at once: no frame yet
    assert receiver.connected is True
    receiver.close()
    rig.assert_nothing_open()


def test_a_restarted_sender_that_died_too_is_not_opened(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.cuda.calls.clear()

    rig.sender.start(SECOND_PID, tag=2)
    rig.processes.dead.update({FIRST_PID, SECOND_PID})
    receiver.poll()

    assert ("open", 0x20) not in rig.cuda.calls
    rig.assert_nothing_open()


# ---------------------------------------------------------------------------
# Close
# ---------------------------------------------------------------------------


def test_close_releases_everything_and_can_be_called_again(rig: _Rig) -> None:
    rig.sender.start()
    receiver = rig.open()
    rig.sender.publish(1)
    receiver.poll()

    receiver.close()
    receiver.close()

    assert rig.cuda.calls.count(("close", 0)) == _SLOTS
    rig.assert_nothing_open()


def test_the_sender_is_watched_during_the_whole_connect(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """An open watch keeps the process id of the sender from another process."""
    seen: list[list[int]] = []
    real = RecordingCuda.ipc_open_mem_handle

    def spy(self: RecordingCuda, handle: object, flags: int = 1) -> c_void_p:
        seen.append(list(rig.processes.watched))
        return real(self, handle, flags)

    monkeypatch.setattr(RecordingCuda, "ipc_open_mem_handle", spy)
    rig.sender.start()
    rig.open()

    assert seen == [[FIRST_PID]] * _SLOTS
