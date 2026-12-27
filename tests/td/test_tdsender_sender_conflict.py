# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""A Sender COMP whose name another sender holds: one log line, no traceback, and a retry.

A SenderConflictError at the first open is a setup mistake that can last for minutes. The
refused Sender then only asks for the name on each cook, logs one line for each different
message, and opens when the name was free for REFUSED_NAME_FREE_MS. Other failures keep
their traceback and are tried again on each cook.

Real senders hold the names here. test_tdsender_admission.py has the same rule for each kind of holder.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Generator, Iterator

import pytest
from CUDAAdapters import FakeCUDAAdapter
from Exporter import Exporter, ExportPolicy, FrameSpec
from fakes.name_holders import claim_of, running_process, segment_of
from fakes.sender_rig import SenderRig, sender_rigs
from SenderDirectory import REFUSED_NAME_FREE_MS, REFUSED_NAME_MAX_STEP_MS, SenderKind, list_senders

_FREE_S = REFUSED_NAME_FREE_MS / 1000
_STEP_S = 0.125  # exact in binary, and shorter than REFUSED_NAME_MAX_STEP_MS

needs_directory = pytest.mark.skipif(sys.platform != "win32", reason="the sender directory is on Windows only")


@pytest.fixture(scope="module")
def other_pid() -> Generator[int, None, None]:
    with running_process() as (pid, _child):
        yield pid


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Generator[SenderRig, None, None]:
    for make_rig in sender_rigs(monkeypatch):
        yield make_rig()


@pytest.fixture
def opens(rig: SenderRig, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry for each try to open an Exporter: it asks for the device before it takes the name."""
    tries: list[int] = []
    get_device = rig.cuda.get_device

    def _get_device() -> int:
        if not rig.cuda.allocations:
            tries.append(1)
        return get_device()

    monkeypatch.setattr(rig.cuda, "get_device", _get_device)
    return tries


@contextlib.contextmanager
def _held_by_this_process(rig: SenderRig) -> Iterator[None]:
    """Another Sender COMP of this TouchDesigner."""
    spec = FrameSpec(shm_name=rig.name, height=4, width=4, num_slots=2)
    holder = Exporter.open(spec, policy=ExportPolicy.for_testing(), cuda=FakeCUDAAdapter())
    try:
        yield
    finally:
        holder.close()


def _in_process(rig: SenderRig) -> str:
    return (
        f"Initialization failed: SharedMemory {rig.name!r} already has a sender in this process; "
        "close it or use a different shm_name"
    )


def _other_process(rig: SenderRig, pid: int) -> str:
    return (
        f"Initialization failed: SharedMemory {rig.name!r} already has a running sender (process {pid}); "
        "close that sender or use a different shm_name"
    )


def _cook_for(rig: SenderRig, seconds: float) -> None:
    for _ in range(int(seconds / _STEP_S)):
        rig.clock.advance(_STEP_S)
        assert rig.cook() is False


def _failure_lines(rig: SenderRig) -> list[str]:
    return rig.logged("Initialization failed")


def test_a_held_name_gives_one_log_line_for_many_cooks(
    rig: SenderRig, opens: list[int], capsys: pytest.CaptureFixture[str]
) -> None:
    with _held_by_this_process(rig):
        _cook_for(rig, 5.0)

    assert len(opens) == 1, "A refused engine must not try to open while the name is held."
    assert _failure_lines(rig) == [_in_process(rig)]
    assert len(rig.logged("Auto-init")) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert rig.host.status_calls[-1] == ("error", _in_process(rig))


def test_a_different_conflict_message_gives_a_new_log_line(rig: SenderRig, other_pid: int) -> None:
    with _held_by_this_process(rig):
        rig.cook()
        rig.cook()
    with segment_of(rig.name, other_pid):
        rig.cook()
        rig.cook()

    assert _failure_lines(rig) == [_in_process(rig), _other_process(rig, other_pid)]
    assert rig.host.status_calls[-1] == ("error", _other_process(rig, other_pid))


def test_a_first_open_on_a_free_name_has_no_delay(rig: SenderRig) -> None:
    rig.open()
    assert rig.cook() is True


def test_the_holder_keeps_its_name_when_it_closes_and_opens_again(
    rig: SenderRig, opens: list[int], other_pid: int
) -> None:
    """A size change of the holder leaves the name free for a moment: that must not hand it over."""
    with segment_of(rig.name, other_pid):
        rig.cook()

    for _ in range(3):  # three size changes, each just short of the limit
        rig.cook()
        _cook_for(rig, _FREE_S - _STEP_S)
        with segment_of(rig.name, other_pid):
            rig.cook()

    assert len(opens) == 1
    assert _failure_lines(rig) == [_other_process(rig, other_pid)]
    assert rig.host.status_calls[-1] == ("error", _other_process(rig, other_pid))


def test_the_engine_opens_when_the_name_stays_free(rig: SenderRig, opens: list[int]) -> None:
    with _held_by_this_process(rig):
        rig.cook()
        rig.cook()

    assert rig.cook() is False
    _cook_for(rig, _FREE_S - _STEP_S)
    assert len(opens) == 1
    _cook_for(rig, _STEP_S)  # the cook that opens the Exporter publishes nothing
    assert len(opens) == 2
    assert rig.cook() is True

    assert rig.host.status_calls[-2][0] == "clear", "The error status must go before the first frame status."
    assert rig.logged("Initialization complete")


def test_a_stall_of_the_cooks_does_not_count_as_free_time(rig: SenderRig, opens: list[int]) -> None:
    """The holder drags its size: the name is free at the cook before the stall and at the one after."""
    with _held_by_this_process(rig):
        rig.cook()

    rig.cook()
    rig.clock.advance(60.0)
    rig.cook()

    assert len(opens) == 1


def test_cooks_that_are_always_slow_still_get_the_name(rig: SenderRig, opens: list[int]) -> None:
    with _held_by_this_process(rig):
        rig.cook()

    rig.cook()
    for _ in range(REFUSED_NAME_FREE_MS // REFUSED_NAME_MAX_STEP_MS):
        assert len(opens) == 1
        rig.clock.advance(5.0)
        rig.cook()

    assert len(opens) == 2


def test_cleanup_ends_the_refused_state(rig: SenderRig) -> None:
    """An Active toggle or a new name starts over: no delay on a free name."""
    with _held_by_this_process(rig):
        rig.cook()
    rig.cook()  # the free time has started

    rig.engine.cleanup()

    rig.open()
    assert rig.cook() is True


@needs_directory
def test_a_cpp_out_top_of_this_touchdesigner_holds_the_name(rig: SenderRig, opens: list[int]) -> None:
    """The process id is the same: only the kind of the Sender tells it apart from the Out TOP."""
    with claim_of(rig.name, os.getpid(), kind=SenderKind.CPP):
        _cook_for(rig, 2 * _FREE_S)

    assert len(opens) == 1
    assert _failure_lines(rig) == [_in_process(rig)]


@needs_directory
def test_the_directory_lists_a_tox_sender(rig: SenderRig) -> None:
    """Also after a size change, which opens a new Exporter that claims the name again."""
    rig.open()
    assert rig.cook() is True
    assert [(info.name, info.kind, info.width) for info in list_senders()] == [(rig.name, SenderKind.TOX, 64)]

    rig.source.show(width=128)
    assert rig.cook() is True
    assert [(info.name, info.kind, info.width) for info in list_senders()] == [(rig.name, SenderKind.TOX, 128)]


def _fail_each_open(rig: SenderRig, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def _raise() -> int:
        raise error

    monkeypatch.setattr(rig.cuda, "get_device", _raise)


def test_an_access_error_that_is_not_about_the_name_keeps_its_traceback(
    rig: SenderRig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _fail_each_open(rig, monkeypatch, PermissionError("a DLL that may not be loaded"))

    rig.cook()

    assert _failure_lines(rig) == ["Initialization failed: a DLL that may not be loaded"]
    assert "Traceback" in capsys.readouterr().err


def test_another_failure_ends_the_refused_state(rig: SenderRig) -> None:
    """The name was free, the open failed for a different reason: a later conflict is a new one."""
    with _held_by_this_process(rig):
        rig.cook()

    rig.cuda.fail_on_stream_create = True
    rig.cook()
    _cook_for(rig, _FREE_S)
    with _held_by_this_process(rig):
        rig.cook()

    failure = "Initialization failed: FakeCUDAAdapter: injected stream creation failure"
    assert _failure_lines(rig) == [_in_process(rig), failure, _in_process(rig)]


def test_the_same_conflict_after_cleanup_is_logged_again(rig: SenderRig) -> None:
    with _held_by_this_process(rig):
        rig.cook()
        rig.engine.cleanup()
        rig.cook()

    assert _failure_lines(rig) == [_in_process(rig)] * 2


def test_another_failure_keeps_its_traceback_on_each_cook(rig: SenderRig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.cuda.fail_on_stream_create = True

    rig.cook()
    rig.cook()

    assert len(_failure_lines(rig)) == 2
    assert capsys.readouterr().err.count("Traceback") == 2
