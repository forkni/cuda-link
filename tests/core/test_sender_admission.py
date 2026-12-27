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
import os
import sys
import uuid
from collections.abc import Iterator

import pytest
from fakes.name_holders import claim_of, ended_process, running_process, segment_of, segment_without_access

from cuda_link import ExportPolicy, FrameSpec, SenderKind
from cuda_link import _doorbell as db
from cuda_link import sender_directory as sd
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.cuda_runtime_types import SenderConflictError
from cuda_link.exporter import Exporter, _process_is_running, sender_conflict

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
def _holders(name: str, segment: str | None, claim: str | None, running_pid: int, ended_pid: int) -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        if segment is not None:
            pid = {"crashed": ended_pid, "own": os.getpid()}.get(segment, running_pid)
            stack.enter_context(segment_of(name, pid, closed=segment == "closed"))
        if claim == "out-top":
            stack.enter_context(claim_of(name, os.getpid(), kind=SenderKind.CPP))
        elif claim is not None:
            stack.enter_context(claim_of(name, running_pid, age_ms=sd.CLAIM_FRESH_MS if claim == "old" else 0))
        yield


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

    with _holders(name, segment, claim, running_pid, ended_pid):
        assert sender_conflict(name) == refusal
        if refusal is None:
            _open(name).close()
        else:
            with pytest.raises(SenderConflictError) as refused:
                _open(name, cuda)
            assert str(refused.value) == refusal
            assert cuda.allocations == {}

    _open(name).close()  # the holder is gone, and the refused open() kept nothing


@windows_only
def test_a_segment_that_may_not_be_opened() -> None:
    name = _name()
    cuda = FakeCUDAAdapter(device=0)
    with segment_without_access(name):
        with pytest.raises(PermissionError):
            sender_conflict(name)
        with pytest.raises(PermissionError):
            _open(name, cuda)
        assert cuda.allocations == {}

    _open(name).close()


# ---------------------------------------------------------------------------
# Does the process of the holder still run?
# ---------------------------------------------------------------------------


@windows_only
def test_a_sender_that_exited_with_code_259() -> None:
    """259 is also what Windows gives for a process that still runs (STILL_ACTIVE)."""
    name = _name()
    with ended_process(exit_code=259) as pid:
        with segment_of(name, pid):
            assert f"process {pid}" in (sender_conflict(name) or "")
        with claim_of(name, pid):
            assert sender_conflict(name) is None


class _Process:
    """kernel32 for one process: *error* when it cannot be opened, else its exit code and its end."""

    def __init__(self, *, error: int = 0, exit_code: int = 259, ended: bool = False) -> None:
        self.error = error
        # Functions, not methods: the caller sets argtypes and restype on them.
        self.OpenProcess = lambda access, inherit, pid: 0 if error else 77
        self.WaitForSingleObject = lambda handle, wait_ms: 0x0 if ended else 0x102
        self.CloseHandle = lambda handle: 1

        def exit_code_of(handle: int, result: object) -> int:
            result._obj.value = exit_code  # type: ignore[attr-defined]
            return 1

        self.GetExitCodeProcess = exit_code_of


@windows_only
@pytest.mark.parametrize(
    ("process", "segment_check", "directory_check"),
    [
        (_Process(), True, True),
        (_Process(error=5), True, True),
        (_Process(error=87), False, False),
        (_Process(exit_code=0, ended=True), False, False),
        # The three states with two answers:
        (_Process(error=8), False, True),
        (_Process(exit_code=259, ended=True), True, False),
        (_Process(exit_code=1), False, True),
    ],
    ids=["runs", "no-access", "no-process", "ended", "other-error", "ended-with-259", "still-ending"],
)
def test_the_two_checks_of_a_process(
    monkeypatch: pytest.MonkeyPatch, process: _Process, segment_check: bool, directory_check: bool
) -> None:
    monkeypatch.setattr(db, "_k32", process)
    monkeypatch.setattr("ctypes.WinDLL", lambda name, use_last_error: process)
    monkeypatch.setattr("ctypes.get_last_error", lambda: process.error)

    assert _process_is_running(4242) is segment_check
    assert sd._is_running(4242) is directory_check
