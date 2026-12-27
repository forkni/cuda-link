# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""Sender admission: may a sender take this name now, and who keeps it off?

A name has at most one live sender. Three checks decide together: the senders of this process,
the segment, and the sender directory. These tests run all three on real segments, real claims
and real processes, through the two callers: Exporter.open() takes, sender_conflict() asks.
No GPU.
"""

from __future__ import annotations

import contextlib
import gc
import os
import sys
import uuid
from collections.abc import Iterator
from multiprocessing.shared_memory import SharedMemory

import pytest
from fakes.name_holders import claim_of, ended_process, running_process, segment_of, segment_without_access

from cuda_link import ExportPolicy, FrameSpec, SenderKind
from cuda_link import _doorbell as db
from cuda_link import sender_directory as sd
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.cuda_runtime_types import SenderConflictError
from cuda_link.exporter import Exporter, sender_conflict
from cuda_link.shm_protocol import MAGIC_OFFSET, SHMLayout, read_sender_pid, set_shutdown

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


def _name() -> str:
    return f"test_admission_{uuid.uuid4().hex[:8]}"


def _open(name: str, cuda: FakeCUDAAdapter | None = None) -> Exporter:
    return Exporter.open(
        FrameSpec(shm_name=name, height=4, width=4, num_slots=2),
        policy=ExportPolicy.for_testing(),
        cuda=cuda or FakeCUDAAdapter(device=0),
    )


@pytest.fixture(scope="module")
def running_pid() -> Iterator[int]:
    with running_process() as (pid, _child):
        yield pid


@pytest.fixture(scope="module")
def ended_pid() -> Iterator[int]:
    with ended_process() as pid:
        yield pid


@contextlib.contextmanager
def _holders(
    name: str, segment: str | None, claim: str | None, running_pid: int, ended_pid: int
) -> Iterator[SharedMemory | None]:
    shm = None
    with contextlib.ExitStack() as stack:
        if segment is not None:
            pid = {"crashed": ended_pid, "own": os.getpid()}.get(segment, running_pid)
            shm = stack.enter_context(segment_of(name, pid, closed=segment == "closed"))
        if claim == "out-top":
            stack.enter_context(claim_of(name, os.getpid(), kind=SenderKind.CPP))
        elif claim is not None:
            stack.enter_context(claim_of(name, running_pid, age_ms=sd.CLAIM_FRESH_MS if claim == "old" else 0))
        yield shm


@pytest.mark.parametrize(
    ("segment", "claim", "held_by"),
    [
        (None, None, None),
        ("publishes", None, "other"),
        ("closed", None, None),
        ("crashed", None, None),
        ("own", None, None),
        pytest.param(None, "new", "other", marks=windows_only),
        pytest.param(None, "old", None, marks=windows_only),
        pytest.param("closed", "new", "other", marks=windows_only),
        pytest.param("crashed", "new", "other", marks=windows_only),
        pytest.param("publishes", "old", "other", marks=windows_only),
        pytest.param("own", "out-top", "this", marks=windows_only),
    ],
    ids=[
        "free",
        "publishes",
        "closed",
        "crashed",
        "own-segment",
        "new-claim",
        "old-claim",
        "closed-then-claimed",
        "crashed-then-claimed",
        "publishes-with-old-claim",
        "out-top-of-this-process",
    ],
)
def test_who_keeps_a_sender_off_a_name(
    segment: str | None, claim: str | None, held_by: str | None, running_pid: int, ended_pid: int
) -> None:
    """Asked and taken, the answer is the same, with the same text."""
    name = _name()
    refusal = {
        None: None,
        "other": f"SharedMemory {name!r} already has a running sender (process {running_pid}); "
        "close that sender or use a different shm_name",
        "this": f"SharedMemory {name!r} already has a sender in this process; close it or use a different shm_name",
    }[held_by]
    cuda = FakeCUDAAdapter(device=0)

    with _holders(name, segment, claim, running_pid, ended_pid) as shm:
        before = shm and bytes(shm.buf)
        assert sender_conflict(name) == refusal
        assert shm is None or bytes(shm.buf) == before
        if refusal is None:
            exporter = _open(name, cuda)
            assert shm is None or read_sender_pid(shm.buf) == os.getpid()
            exporter.close()
        else:
            with pytest.raises(SenderConflictError) as refused:
                _open(name, cuda)
            assert str(refused.value) == refusal
            assert cuda.allocations == {}
            assert shm is None or bytes(shm.buf) == before

    _open(name).close()  # the holder is gone, and the refused open() kept nothing


@windows_only
def test_a_segment_that_may_not_be_opened_is_a_held_name() -> None:
    name = _name()
    cuda = FakeCUDAAdapter(device=0)
    with segment_without_access(name):
        with pytest.raises(SenderConflictError) as refused:
            _open(name, cuda)
        assert str(refused.value).startswith(f"SharedMemory {name!r} cannot be opened: ")
        assert sender_conflict(name) == str(refused.value)
        assert cuda.allocations == {}

    _open(name).close()


@windows_only
def test_a_name_that_is_no_name_is_not_free_and_not_a_conflict() -> None:
    """The question must not raise into a cook. The open tells the real error."""
    assert "cannot be opened: " in (sender_conflict("bad\0name") or "")
    with pytest.raises(ValueError, match="null"):
        _open("bad\0name")


def test_an_interrupted_open_does_not_block_the_name() -> None:
    """Ctrl+C in the allocation: open() cleans up after an Exception only, so the record must be weak."""

    class Interrupted(FakeCUDAAdapter):
        def malloc(self, size: int) -> None:
            raise KeyboardInterrupt

    name = _name()
    with pytest.raises(KeyboardInterrupt):
        _open(name, Interrupted(device=0))
    gc.collect()

    _open(name).close()


def test_a_claim_that_fails_gives_the_name_back(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _name()
    with monkeypatch.context() as broken:
        broken.setattr(sd.Claim, "_list", _raise_memory_error)
        with pytest.raises(MemoryError) as kept:  # a caller can keep the error, and with it the claim
            sd.take_name(name)

    assert sender_conflict(name) is None
    assert kept.type is MemoryError


def _raise_memory_error(claim: sd.Claim, name: str, kind: SenderKind) -> None:
    raise MemoryError


# ---------------------------------------------------------------------------
# The segment check on a buffer
# ---------------------------------------------------------------------------

OWN, OTHER = 1000, 2000


@pytest.mark.parametrize(
    ("state", "running", "asked", "holder"),
    [
        ("publishes", True, [OTHER], OTHER),
        ("publishes", False, [OTHER], None),
        ("closed", True, [], None),
        ("own", True, [], None),
        ("no-pid", True, [], None),
        ("other-protocol", True, [], None),
        ("unreadable", True, [], None),
    ],
    ids=["publishes", "crashed", "closed", "own", "no-pid", "other-protocol", "unreadable"],
)
def test_who_publishes_on_a_segment(state: str, running: bool, asked: list[int], holder: int | None) -> None:
    layout = SHMLayout(2)
    buf = memoryview(layout.build_buffer(sender_pid={"own": OWN, "no-pid": 0}.get(state, OTHER)))
    if state == "closed":
        set_shutdown(buf, layout)
    elif state == "other-protocol":
        buf[MAGIC_OFFSET] ^= 0xFF
    elif state == "unreadable":
        buf.release()
    questions: list[int] = []
    judge = sd._Judge(
        own_pid=OWN, now_ms=0, is_running=lambda pid: questions.append(pid) or running, is_live=lambda name, pid: False
    )

    assert sd._segment_holder(buf, judge) == holder
    assert questions == asked


# ---------------------------------------------------------------------------
# Does the process of the holder still run?
# ---------------------------------------------------------------------------


@windows_only
def test_a_sender_that_exited_with_code_259() -> None:
    """259 is also what Windows gives for a process that still runs (STILL_ACTIVE)."""
    name = _name()
    with ended_process(exit_code=259) as pid, segment_of(name, pid), claim_of(name, pid):
        assert sender_conflict(name) is None
        _open(name).close()


class _Process:
    """kernel32 for one process: *error* when it cannot be opened, else if it ended."""

    def __init__(self, *, error: int = 0, ended: bool = False) -> None:
        self.error = error
        self.ended = ended
        self.open_handles = 0

    def OpenProcess(self, access: int, inherit: bool, pid: int) -> int:
        if self.error:
            return 0
        self.open_handles += 1
        return 77

    def WaitForSingleObject(self, handle: int, wait_ms: int) -> int:
        return 0x0 if self.ended else 0x102

    def CloseHandle(self, handle: int) -> int:
        self.open_handles -= 1
        return 1


@windows_only
@pytest.mark.parametrize(
    ("process", "running"),
    [
        (_Process(), True),
        (_Process(ended=True), False),
        (_Process(error=5), True),
        (_Process(error=87), False),
        (_Process(error=8), True),
    ],
    ids=["runs", "ended", "no-access", "no-process", "other-error"],
)
def test_a_process_runs_until_windows_says_that_it_ended(
    monkeypatch: pytest.MonkeyPatch, process: _Process, running: bool
) -> None:
    """Not known is not ended: a sender that still runs must keep its name."""
    monkeypatch.setattr(db, "_k32", process)
    monkeypatch.setattr("ctypes.get_last_error", lambda: process.error)

    assert sd._is_running(4242) is running
    assert process.open_handles == 0  # a refused sender asks on each cook
