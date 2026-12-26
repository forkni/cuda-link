# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""A Sender COMP whose name another sender holds: one log line, no traceback, and a retry.

A SenderConflictError at the first open is a setup mistake that can last for minutes. The
refused Sender then only asks for the name on each cook, logs one line for each different
message, and opens when the name was free for _REFUSED_NAME_FREE_S. Other failures keep
their traceback and are tried again on each cook.
"""

from __future__ import annotations

import types
import uuid

import pytest
from Exporter import Exporter, FrameOutcome, SenderConflictError
from fakes import FakeTDHost, FakeTOPHandle
from SenderDirectory import SenderKind
from SHMProtocol import DtypeCodec
from TDConfig import TDSenderConfig
from TDSender import _REFUSED_NAME_FREE_S, _REFUSED_NAME_MAX_STEP_S, TDSenderEngine

_IN_PROCESS = "SharedMemory 'x' already has a sender in this process"
_OTHER_PROCESS = "SharedMemory 'x' already has a running sender (process 4242)"


class _FakeExporter:
    """Minimal Exporter double -- see test_tdsender_grow_safety.py for rationale."""

    def __init__(self, spec) -> None:  # noqa: ANN001
        self.data_size = spec.width * spec.height * spec.channels * DtypeCodec.itemsize(spec.dtype)
        self.write_idx = 0
        self.frame_count = 0
        self.ipc_stream = types.SimpleNamespace(value=0)
        self.shm_handle = None

    def record_source_sync(self, stream_id: int) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    def export(self, frame) -> FrameOutcome:  # noqa: ANN001
        self.frame_count += 1
        self.write_idx += 1
        return FrameOutcome.PUBLISHED

    def close(self, *, wait: bool = True) -> None:
        pass


class _Name:
    """What Exporter.open and sender_conflict say about the name: *error*, or free when None."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, error: Exception | None) -> None:
        self.error = error
        self.opens = 0
        self.asked: list[str] = []
        self.kinds: set[object] = set()

        def _open(spec, *, policy=None, cuda=None, barrier=None, sender_kind=None):  # noqa: ANN001, ARG001
            self.opens += 1
            self.kinds.add(sender_kind)
            if self.error is not None:
                raise self.error
            return _FakeExporter(spec)

        def _conflict(shm_name: str, kind: object = None) -> str | None:
            self.asked.append(shm_name)
            self.kinds.add(kind)
            if isinstance(self.error, OSError):
                raise self.error
            return str(self.error) if isinstance(self.error, SenderConflictError) else None

        monkeypatch.setattr(Exporter, "open", _open)
        monkeypatch.setattr("TDSender.sender_conflict", _conflict)


class _Clock:
    """Seconds that only the test moves."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _engine(log: list[str], clock: _Clock | None = None) -> tuple[TDSenderEngine, FakeTDHost]:
    top = FakeTOPHandle(
        pixel_format="32-bit float (RGBA)",
        pixel_format_name="rgba32float",
        width=64,
        height=64,
        channels=4,
        gpu_ptr=0x9000,
    )
    host = FakeTDHost(params={"Active": True, "Debug": False}, tops={"ExportBuffer": top})
    engine = TDSenderEngine(
        host=host,
        config=TDSenderConfig(activation_barrier=False),
        cuda=None,
        log_fn=log.append,
        num_slots=1,
        device=0,
        shm_name=f"test_conflict_{uuid.uuid4().hex[:8]}",
        verbose=False,
        clock=clock or _Clock(),
    )
    return engine, host


def _cook_for(engine: TDSenderEngine, clock: _Clock, seconds: float) -> None:
    """Cook each 1/8 s (exact in binary, and shorter than _REFUSED_NAME_MAX_STEP_S)."""
    end = clock.now + seconds
    while clock.now < end:
        clock.now += 0.125
        assert engine.export_frame() is False


def _failure_lines(log: list[str]) -> list[str]:
    return [line for line in log if "Initialization failed" in line]


def test_a_held_name_gives_one_log_line_for_many_cooks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    name = _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    log: list[str] = []
    engine, host = _engine(log)

    for _ in range(5):
        assert engine.export_frame() is False

    assert name.opens == 1, "A refused engine must not try to open while the name is held."
    assert name.asked == [engine.shm_name] * 4, "It must ask for the name on each later cook."
    assert _failure_lines(log) == [f"Initialization failed: {_IN_PROCESS}"]
    assert len([line for line in log if "Auto-init" in line]) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert host.status_calls[-1] == ("error", f"Initialization failed: {_IN_PROCESS}")


def test_a_different_conflict_message_gives_a_new_log_line(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    log: list[str] = []
    engine, host = _engine(log)

    engine.export_frame()
    engine.export_frame()
    name.error = SenderConflictError(_OTHER_PROCESS)
    engine.export_frame()
    engine.export_frame()

    assert _failure_lines(log) == [
        f"Initialization failed: {_IN_PROCESS}",
        f"Initialization failed: {_OTHER_PROCESS}",
    ]
    assert host.status_calls[-1] == ("error", f"Initialization failed: {_OTHER_PROCESS}")


def test_a_first_open_on_a_free_name_has_no_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _Name(monkeypatch, None)
    engine, _host = _engine([])

    assert engine.export_frame() is False, "The cook that opens the Exporter publishes nothing."
    assert engine.export_frame() is True
    assert name.asked == []


def test_the_holder_keeps_its_name_when_it_closes_and_opens_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A size change of the holder leaves the name free for a moment: that must not hand it over."""
    name = _Name(monkeypatch, SenderConflictError(_OTHER_PROCESS))
    clock = _Clock()
    log: list[str] = []
    engine, host = _engine(log, clock)
    engine.export_frame()

    for _ in range(3):  # three size changes, each just short of the limit
        name.error = None
        engine.export_frame()
        _cook_for(engine, clock, _REFUSED_NAME_FREE_S - 0.125)
        name.error = SenderConflictError(_OTHER_PROCESS)
        engine.export_frame()

    assert name.opens == 1
    assert len(_failure_lines(log)) == 1
    assert host.status_calls[-1] == ("error", f"Initialization failed: {_OTHER_PROCESS}")


def test_the_engine_opens_when_the_name_stays_free(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    clock = _Clock()
    log: list[str] = []
    engine, host = _engine(log, clock)
    engine.export_frame()
    engine.export_frame()

    name.error = None
    assert engine.export_frame() is False
    _cook_for(engine, clock, _REFUSED_NAME_FREE_S - 0.125)
    assert name.opens == 1
    _cook_for(engine, clock, 0.125)  # the cook that opens the Exporter publishes nothing
    assert name.opens == 2
    assert engine.export_frame() is True

    kinds = [kind for kind, _ in host.status_calls]
    assert "clear" in kinds[len(kinds) - kinds[::-1].index("error") :], "The error status must be cleared."
    assert any("Initialization complete" in line for line in log)


def test_a_stall_of_the_cooks_does_not_count_as_free_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The holder drags its size: the name is free at the cook before the stall and at the one after."""
    name = _Name(monkeypatch, SenderConflictError(_OTHER_PROCESS))
    clock = _Clock()
    engine, _host = _engine([], clock)
    engine.export_frame()

    name.error = None
    engine.export_frame()
    clock.now += 60.0
    engine.export_frame()

    assert name.opens == 1


def test_cooks_that_are_always_slow_still_get_the_name(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _Name(monkeypatch, SenderConflictError(_OTHER_PROCESS))
    clock = _Clock()
    engine, _host = _engine([], clock)
    engine.export_frame()

    name.error = None
    engine.export_frame()
    for _ in range(int(_REFUSED_NAME_FREE_S / _REFUSED_NAME_MAX_STEP_S)):
        assert name.opens == 1
        clock.now += 5.0
        engine.export_frame()

    assert name.opens == 2


def test_cleanup_ends_the_refused_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Active toggle or a new name starts over: no delay on a free name."""
    name = _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    engine, _host = _engine([])
    engine.export_frame()
    name.error = None
    engine.export_frame()  # the free time has started

    engine.cleanup()

    # Through export_frame(), which holds a refused Sender back: initialize() does not.
    assert engine.export_frame() is False, "The cook that opens the Exporter publishes nothing."
    assert name.opens == 2
    assert engine.export_frame() is True


def test_a_name_that_may_not_be_opened_is_not_free(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The next holder can be a process whose segment this one may not open."""
    name = _Name(monkeypatch, SenderConflictError(_OTHER_PROCESS))
    clock = _Clock()
    log: list[str] = []
    engine, host = _engine(log, clock)
    engine.export_frame()

    name.error = PermissionError("access denied")
    for _ in range(3):
        assert engine.export_frame() is False
        clock.now += _REFUSED_NAME_FREE_S

    assert name.opens == 1
    message = f"Initialization failed: SharedMemory {engine.shm_name!r} cannot be opened: access denied"
    assert _failure_lines(log)[1:] == [message]
    assert host.status_calls[-1] == ("error", message)
    assert "Traceback" not in capsys.readouterr().err


def test_a_start_on_a_name_that_may_not_be_opened_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Not refused before: the first open itself gets the access error."""
    name = _Name(monkeypatch, PermissionError("access denied"))
    clock = _Clock()
    log: list[str] = []
    engine, host = _engine(log, clock)

    for _ in range(5):
        assert engine.export_frame() is False

    message = f"Initialization failed: SharedMemory {engine.shm_name!r} cannot be opened: access denied"
    assert name.opens == 1
    assert _failure_lines(log) == [message]
    assert host.status_calls[-1] == ("error", message)
    assert "Traceback" not in capsys.readouterr().err

    name.error = None
    engine.export_frame()
    _cook_for(engine, clock, _REFUSED_NAME_FREE_S)
    assert name.opens == 2
    assert engine.export_frame() is True


def test_the_sender_says_that_it_is_a_tox_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the kind, a C++ Out TOP of the same TouchDesigner could not be told apart from it."""
    name = _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    clock = _Clock()
    engine, _host = _engine([], clock)

    engine.export_frame()
    _cook_for(engine, clock, _REFUSED_NAME_FREE_S)

    assert name.asked, "the refused sender must ask for the name again"
    assert name.kinds == {SenderKind.TOX}


def test_the_sender_stays_a_tox_sender_after_a_size_change(monkeypatch: pytest.MonkeyPatch) -> None:
    """A size change opens a new Exporter, which claims the name again."""
    name = _Name(monkeypatch, None)
    engine, host = _engine([])
    engine.export_frame()
    assert engine.export_frame() is True

    top = host.find_top("ExportBuffer")
    top._width, top._height, top._cuda_size = 128, 128, 128 * 128 * 4 * 4
    assert engine.export_frame() is True

    assert name.opens == 2, "the size change must open a new Exporter"
    assert name.kinds == {SenderKind.TOX}


def test_an_access_error_that_is_not_about_the_name_keeps_its_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _Name(monkeypatch, PermissionError("a DLL that may not be loaded"))
    monkeypatch.setattr("TDSender.sender_conflict", lambda _shm_name, _kind: None)
    log: list[str] = []
    engine, _host = _engine(log)

    engine.export_frame()

    assert _failure_lines(log) == ["Initialization failed: a DLL that may not be loaded"]
    assert "Traceback" in capsys.readouterr().err


def test_another_failure_ends_the_refused_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """The name was free, the open failed for a different reason: a later conflict is a new one."""
    name = _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    clock = _Clock()
    log: list[str] = []
    engine, _host = _engine(log, clock)
    engine.export_frame()

    name.error = RuntimeError("segment too small")
    engine.export_frame()
    _cook_for(engine, clock, _REFUSED_NAME_FREE_S)
    name.error = SenderConflictError(_IN_PROCESS)
    engine.export_frame()

    conflict = f"Initialization failed: {_IN_PROCESS}"
    assert _failure_lines(log) == [conflict, "Initialization failed: segment too small", conflict]


def test_the_same_conflict_after_cleanup_is_logged_again(monkeypatch: pytest.MonkeyPatch) -> None:
    _Name(monkeypatch, SenderConflictError(_IN_PROCESS))
    log: list[str] = []
    engine, _host = _engine(log)
    engine.initialize(64, 64, 4, 64 * 64 * 16)

    engine.cleanup()
    assert engine.initialize(64, 64, 4, 64 * 64 * 16) is False

    assert len(_failure_lines(log)) == 2


def test_another_failure_keeps_its_traceback_on_each_cook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _Name(monkeypatch, OSError("simulated CUDA IPC failure"))
    log: list[str] = []
    engine, _host = _engine(log)

    engine.export_frame()
    engine.export_frame()

    assert len(_failure_lines(log)) == 2
    assert capsys.readouterr().err.count("Traceback") == 2
