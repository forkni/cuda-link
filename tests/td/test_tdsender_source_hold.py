# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""The TD Sender keeps TD's CUDAMemory object until the copy that reads it has completed.

TD gives one new CUDAMemory block per top.cudaMemory() call, and the block lives only as long
as the Python object. A dropped object's address goes to the next cudaMemory() call (probe in
TD 2025.33230, 2026-11-23). So:

- Blocking export (the default): the CUDAMemoryRef of the frame holds the TD object for the
  whole export() call. Nothing is held after the call.
- Async export (CUDALINK_EXPORT_SYNC=0): the ref is held until Exporter.slot_copy_done() says
  the queued copy has completed, with one entry per ring slot as the cap.

The real Exporter runs here on the fake CUDA adapter, whose copies stay queued until a test
finishes them or something waits for the stream. rig.source.blocks() says which blocks are alive.
The retry of a stopped Sender runs on a fake clock: no test depends on how fast it runs.
"""

from __future__ import annotations

import sys
from collections.abc import Generator
from typing import Any, Callable

import Exporter
import pytest
import TDSender
from fakes.sender_rig import SenderRig, Source, sender_rigs
from TDConfig import TDSenderConfig

_NUM_SLOTS = 3
_RETRY_S = TDSender._HOLD_RETRY_S
_RESTART_AFTER = TDSender._HOLD_RESTART_AFTER


@pytest.fixture(autouse=True)
def _drop_kept_sources() -> Generator[None, None, None]:
    """The store of never-freed blocks lives in sys.modules: drop it between tests."""
    sys.modules.pop(TDSender._KEPT_SOURCES_KEY, None)
    yield
    sys.modules.pop(TDSender._KEPT_SOURCES_KEY, None)


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    # pytest keeps each log record. The one of a failed export() has the traceback, whose frames
    # hold the block of that frame.
    monkeypatch.setattr(Exporter.logger, "disabled", True)
    yield from sender_rigs(monkeypatch)


def _open(make_rig: Callable[..., SenderRig], export_sync: bool | None) -> SenderRig:
    """A Sender that is open and has published nothing. Its copies stay queued."""
    config = TDSenderConfig(activation_barrier=False, export_sync=export_sync)
    rig = make_rig(Source("rgba32float"), num_slots=_NUM_SLOTS, config=config)
    rig.cuda.hold_copies = True
    rig.open()
    return rig


@pytest.fixture
def blocking(make_rig: Callable[..., SenderRig]) -> SenderRig:
    return _open(make_rig, None)


@pytest.fixture
def queued(make_rig: Callable[..., SenderRig]) -> SenderRig:
    """Async export."""
    return _open(make_rig, False)


def _blocks_at_each_wait(rig: SenderRig, monkeypatch: pytest.MonkeyPatch) -> list[list[bool]]:
    """Records which blocks are alive when the Sender starts to wait for the stream."""
    seen: list[list[bool]] = []
    wait = rig.cuda.stream_synchronize

    def _wait(stream: Any) -> None:
        seen.append(rig.source.blocks())
        wait(stream)

    monkeypatch.setattr(rig.cuda, "stream_synchronize", _wait)
    return seen


def test_blocking_export_holds_nothing_after_the_call(blocking: SenderRig) -> None:
    assert blocking.cook() is True
    assert blocking.cook() is True

    assert blocking.source.blocks() == [False, False]
    assert blocking.cuda.stream_waits == 2, "One wait for each export, and no other."


def test_blocking_export_waits_for_the_copy_with_the_block_alive(
    blocking: SenderRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = _blocks_at_each_wait(blocking, monkeypatch)

    assert blocking.cook() is True

    assert waits == [[True]]


def test_async_export_holds_the_block_while_the_copy_is_queued(queued: SenderRig) -> None:
    assert queued.cook() is True

    assert queued.cuda.queued_copies == 1
    assert queued.source.blocks() == [True]


def test_async_export_releases_the_block_when_the_copy_is_done(queued: SenderRig) -> None:
    assert queued.cook() is True

    queued.cuda.finish_copy()
    assert queued.cook() is True

    assert queued.source.blocks() == [False, True]
    assert queued.cuda.stream_waits == 0


def test_async_release_stops_at_the_first_copy_that_is_not_done(queued: SenderRig) -> None:
    assert queued.cook() is True
    assert queued.cook() is True

    queued.cuda.finish_copy()
    assert queued.cook() is True

    assert queued.source.blocks() == [False, True, True]


def test_async_export_waits_for_the_stream_at_the_cap(queued: SenderRig) -> None:
    """With no copy ever done, the hold never grows past one block for each ring slot."""
    for _ in range(_NUM_SLOTS):
        assert queued.cook() is True
    assert queued.source.blocks() == [True] * _NUM_SLOTS
    assert queued.cuda.stream_waits == 0

    assert queued.cook() is True  # at the cap: wait for the stream, drop all, hold the new one

    assert queued.cuda.stream_waits == 1
    assert queued.source.blocks() == [False] * _NUM_SLOTS + [True]


def test_cleanup_waits_for_the_copies_before_it_drops_the_blocks(
    queued: SenderRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert queued.cook() is True
    waits = _blocks_at_each_wait(queued, monkeypatch)

    queued.engine.cleanup()

    assert waits and all(blocks == [True] for blocks in waits)
    assert queued.cuda.queued_copies == 0
    assert queued.source.blocks() == [False]


def test_reopen_drops_the_blocks_of_the_closed_exporter(queued: SenderRig) -> None:
    assert queued.cook() is True

    queued.source.show("rgba8fixed")
    assert queued.cook() is True  # opens again at uint8 and publishes

    assert queued.rings_made == 2
    # The second block came from the old stream, just before the format change was seen.
    assert queued.source.blocks() == [False, False, True], "Only the frame of the new Exporter is held."


def test_check_error_that_clears_costs_no_frame(queued: SenderRig) -> None:
    """The copy check raises, and recover() finds no error after its stream wait: that wait
    is the proof, so the blocks go and the same cook exports."""
    assert queued.cook() is True
    queued.cuda.fail_stream(2, calls=1)

    assert queued.cook() is True

    assert queued.cuda.stream_waits == 1
    assert queued.source.blocks() == [False, True]
    assert queued.errors() == []


def test_check_error_that_stays_stops_the_sender_with_the_blocks_held(queued: SenderRig) -> None:
    """export_frame() must not raise into the cook callback: it logs and sets the error
    status one time, keeps the blocks held and returns False."""
    assert queued.cook() is True
    queued.cuda.fail_stream(2)  # out of memory: not permanent

    assert queued.cook() is False
    queued.clock.advance(_RETRY_S * 0.99)
    assert queued.cook() is False  # inside the retry interval: no CUDA call

    assert queued.cuda.stream_waits == 1
    assert queued.source.blocks() == [True], "No new cudaMemory() call, and the held block stays."
    assert queued.logged("Async copy fault") == ["Async copy fault: CUDA error 2"]
    assert queued.errors() == ["Async copy fault: CUDA error 2 - recovery in progress"]


def test_stopped_sender_recovers_alone_when_the_error_clears(queued: SenderRig) -> None:
    assert queued.cook() is True
    queued.cuda.fail_stream(2)
    assert queued.cook() is False

    queued.clock.advance(_RETRY_S)
    assert queued.cook() is False, "The error is still there: stay stopped."
    assert queued.cuda.stream_waits == 2

    queued.cuda.fail_stream(0)  # memory is free again
    queued.clock.advance(_RETRY_S)
    assert queued.cook() is True

    assert queued.source.blocks() == [False, True]
    assert queued.host.status_calls[-2][0] == "clear", "The error status goes before the frame status."


def test_permanent_error_is_not_tried_again(queued: SenderRig) -> None:
    """719 is one of the codes that the CUDA header marks 'the process must be relaunched'."""
    assert queued.cook() is True
    queued.cuda.fail_stream(719)

    assert queued.cook() is False
    queued.clock.advance(1e9)  # any wait: a permanent error is not tried again
    assert [queued.cook() for _ in range(5)] == [False] * 5

    assert queued.cuda.stream_waits == 1
    assert queued.errors() == ["Async copy fault: CUDA error 719 - restart TouchDesigner"]


def test_cleanup_without_proof_keeps_the_blocks_for_the_process_life(queued: SenderRig) -> None:
    """Exporter.close() does not wait for the stream when a CUDA error is latched. An Active
    toggle must not free a block whose copy can still be queued."""
    assert queued.cook() is True
    queued.cuda.fail_stream(719)

    queued.engine.cleanup()

    assert queued.cuda.queued_copies == 1, "Precondition: the copy did not complete."
    assert queued.source.blocks() == [True]
    assert queued.logged("1 source block(s) kept")


def test_cleanup_with_proof_keeps_no_block(queued: SenderRig) -> None:
    assert queued.cook() is True

    queued.engine.cleanup()

    assert queued.source.blocks() == [False]
    assert not queued.logged("kept")


def test_reopen_without_proof_keeps_the_blocks(queued: SenderRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same rule on a format change. The error comes after the copy check of that cook."""
    assert queued.cook() is True
    cuda_memory = queued.source.cuda_memory

    def _cuda_memory(**kwargs: Any) -> object:
        monkeypatch.setattr(queued.source, "cuda_memory", cuda_memory)
        queued.cuda.fail_stream(400)
        return cuda_memory(**kwargs)

    monkeypatch.setattr(queued.source, "cuda_memory", _cuda_memory)
    queued.source.show("rgba8fixed")
    assert queued.cook() is True  # the new stream has no error

    assert queued.source.blocks() == [True, False, True]
    assert queued.logged("1 source block(s) kept")


def test_blocking_cleanup_makes_no_wait_of_its_own(blocking: SenderRig) -> None:
    assert blocking.cook() is True
    before = blocking.cuda.stream_waits

    blocking.engine.cleanup()

    assert blocking.cuda.stream_waits - before == 1, "Only the wait of Exporter.close()."


def test_async_failed_export_waits_before_the_release(queued: SenderRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """export() can return FAILED after it queued the copy and before it recorded the slot's
    event. The slot's old event then says done, so the Sender must wait for the stream. It
    must also consume the error that export() left latched."""
    for _ in range(_NUM_SLOTS):  # each slot has an event, and each one says done
        assert queued.cook() is True
        queued.cuda.finish_copy()
    waits = _blocks_at_each_wait(queued, monkeypatch)

    def _fail_the_record(**kwargs: Any) -> object:
        monkeypatch.setattr(queued.source, "cuda_memory", cuda_memory)
        queued.cuda.fail_stream(2, calls=1)  # the next call on the stream is record_event()
        return cuda_memory(**kwargs)

    cuda_memory = queued.source.cuda_memory
    monkeypatch.setattr(queued.source, "cuda_memory", _fail_the_record)
    assert queued.cook() is False

    assert [blocks[-1] for blocks in waits] == [True], "One wait, with the block of the failed frame alive."
    assert queued.source.blocks()[-1] is False
    assert queued.errors() == []
    assert queued.cook() is True, "The next cook exports: no stop after a recovered FAILED."


def test_async_failed_export_keeps_the_block_when_the_error_stays(queued: SenderRig) -> None:
    queued.cuda.fail_stream(719)

    assert queued.cook() is False
    queued.clock.advance(1e9)
    assert queued.cook() is False  # stopped: no new cudaMemory() call

    assert queued.cuda.queued_copies == 1
    assert queued.source.blocks() == [True], "The block stays held: its copy may still be queued."


def test_blocking_failed_export_consumes_the_latched_error(blocking: SenderRig) -> None:
    """export() only reads the latched CUDA error, so it fails on each later frame until the
    error is consumed. The Sender consumes it after a FAILED export in blocking mode too."""
    blocking.cuda.fail_stream(2, calls=1)

    assert blocking.cook() is False

    assert blocking.cuda.stream_waits == 1
    assert blocking.errors() == []
    assert blocking.cook() is True, "The next cook exports: no stop after a recovered FAILED."


def test_blocking_error_that_stays_stops_then_recovers_alone(blocking: SenderRig) -> None:
    blocking.cuda.fail_stream(2)

    assert blocking.cook() is False
    blocking.clock.advance(_RETRY_S * 0.99)
    assert blocking.cook() is False  # stopped, and the next attempt is not due

    assert blocking.source.blocks() == [False], "No second cudaMemory() call, and no block is held."
    assert blocking.cuda.stream_waits == 1
    assert blocking.errors() == ["Export fault: CUDA error 2 - recovery in progress"]

    blocking.cuda.fail_stream(0)
    blocking.clock.advance(_RETRY_S)
    assert blocking.cook() is True


def test_blocking_permanent_error_is_not_tried_again(blocking: SenderRig) -> None:
    blocking.cuda.fail_stream(719)

    assert blocking.cook() is False
    for _ in range(_RESTART_AFTER + 1):  # a permanent error does not count to the stream restart
        blocking.clock.advance(1e9)
        assert blocking.cook() is False

    assert blocking.cuda.stream_waits == 1
    assert blocking.rings_made == 1
    assert blocking.errors() == ["Export fault: CUDA error 719 - restart TouchDesigner"]


def _fail_until_restart(rig: SenderRig, code: int = 400) -> None:
    """Stop the Sender on an error that stays, then cook until it has closed the stream."""
    rig.cuda.fail_stream(code)
    for _ in range(_RESTART_AFTER):
        rig.clock.advance(_RETRY_S)
        assert rig.cook() is False
    assert rig.logged("stream restart")
    assert not rig.engine.is_ready()


def test_blocking_error_that_stays_restarts_the_stream(blocking: SenderRig) -> None:
    _fail_until_restart(blocking)

    assert blocking.cuda.stream_waits == _RESTART_AFTER, "No held block: the close needs no proof."
    assert not blocking.logged("kept")

    blocking.open()
    assert blocking.rings_made == 2
    assert blocking.cook() is True


def test_error_that_stays_restarts_the_stream_after_the_attempt_limit(queued: SenderRig) -> None:
    """400 (a handle that is not valid) never clears on the same stream. A new stream fixes it."""
    assert queued.cook() is True

    _fail_until_restart(queued)

    assert queued.cuda.stream_waits == _RESTART_AFTER + 1, "Each attempt, and one before the close."
    assert queued.source.blocks() == [True], "No proof: the old block is kept."

    queued.open()
    assert queued.rings_made == 2
    assert queued.cook() is True


@pytest.mark.parametrize(
    ("mode", "label"), [("blocking", "Export fault"), ("queued", "Async copy fault")], ids=["blocking", "async"]
)
def test_one_stream_restart_per_fault(request: pytest.FixtureRequest, mode: str, label: str) -> None:
    """The new stream gets the fault before it publishes a frame: no second restart."""
    rig: SenderRig = request.getfixturevalue(mode)
    assert rig.cook() is True
    _fail_until_restart(rig)
    rig.open()
    rig.cuda.fail_stream(400)

    for _ in range(_RESTART_AFTER + 3):
        rig.clock.advance(_RETRY_S)
        assert rig.cook() is False

    assert rig.rings_made == 2 and rig.engine.is_ready()
    assert rig.errors()[-1] == f"{label}: CUDA error 400 - toggle Active or restart TouchDesigner"


def test_a_published_frame_allows_the_next_stream_restart(blocking: SenderRig) -> None:
    for _ in range(2):
        _fail_until_restart(blocking)
        blocking.open()
        assert blocking.cook() is True

    assert blocking.rings_made == 3


def test_stream_restart_that_cannot_open_stops_until_cleanup(queued: SenderRig) -> None:
    assert queued.cook() is True
    _fail_until_restart(queued)
    queued.cuda.fail_on_stream_create = True

    assert [queued.cook() for _ in range(4)] == [False] * 4

    assert len(queued.logged("Initialization failed")) == 1, "One open attempt, not one per cook."
    assert queued.errors()[-1] == "Stream restart failed - toggle Active or restart TouchDesigner"

    queued.cuda.fail_on_stream_create = False
    assert queued.cook() is False
    assert not queued.engine.is_ready()
    queued.engine.cleanup()
    queued.open()
    assert queued.cook() is True
