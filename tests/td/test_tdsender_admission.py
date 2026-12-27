# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""A refused .tox Sender starts when the name stays free: the whole rule, with real holders.

The real Exporter and the real name check run here, on the fake CUDA adapter.
test_tdsender_sender_conflict.py has the log and the status, with a replaced name check.
"""

from __future__ import annotations

import contextlib
import sys
import uuid
from collections.abc import Iterator
from ctypes import c_void_p

import Exporter
import pytest
from CUDAAdapters import FakeCUDAAdapter
from fakes import FakeTDHost, FakeTOPHandle
from fakes.name_holders import running_process, segment_of, segment_without_access
from TDConfig import TDSenderConfig
from TDSender import TDSenderEngine


class _Cuda(FakeCUDAAdapter):
    """The Sender reads the stream handle as the pointer that the real adapter returns."""

    def create_stream(self, flags: int = 0x01) -> c_void_p:
        return c_void_p(0x5000)

    def create_stream_with_priority(self, flags: int = 0x01, priority: int | None = None) -> c_void_p:
        return c_void_p(0x5000)


@pytest.fixture
def cuda(monkeypatch: pytest.MonkeyPatch) -> FakeCUDAAdapter:
    fake = _Cuda(device=0)
    monkeypatch.setattr(Exporter.CTypesCUDAAdapter, "for_device", lambda device: fake)
    return fake


@contextlib.contextmanager
def _exporter_of_this_process(name: str) -> Iterator[None]:
    spec = Exporter.FrameSpec(shm_name=name, height=4, width=4, num_slots=2)
    exporter = Exporter.Exporter.open(spec, policy=Exporter.ExportPolicy.for_testing(), cuda=FakeCUDAAdapter(device=0))
    try:
        yield
    finally:
        exporter.close()


@contextlib.contextmanager
def _sender_of_another_process(name: str) -> Iterator[None]:
    with running_process() as (pid, _child), segment_of(name, pid):
        yield


@pytest.mark.parametrize(
    ("holder", "reason"),
    [
        (_exporter_of_this_process, "already has a sender in this process"),
        (_sender_of_another_process, "already has a running sender (process "),
        pytest.param(
            segment_without_access,
            "cannot be opened: ",
            marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists"),
        ),
    ],
    ids=["this-process", "another-process", "no-access"],
)
def test_a_refused_sender_starts_when_the_name_stays_free(
    holder: object, reason: str, cuda: FakeCUDAAdapter, capsys: pytest.CaptureFixture[str]
) -> None:
    name = f"test_tox_admission_{uuid.uuid4().hex[:8]}"
    now = [100.0]
    log: list[str] = []
    top = FakeTOPHandle(width=64, height=64, channels=4, gpu_ptr=0x9000)
    host = FakeTDHost(params={"Active": True, "Debug": False}, tops={"ExportBuffer": top})
    engine = TDSenderEngine(
        host=host,
        config=TDSenderConfig(activation_barrier=False),
        cuda=None,
        log_fn=lambda text, **_: log.append(text),
        num_slots=2,
        device=0,
        shm_name=name,
        verbose=False,
        clock=lambda: now[0],
    )

    with holder(name):  # type: ignore[operator]
        for _ in range(20):  # 2.5 s: a held name does not come free by waiting
            assert engine.export_frame() is False
            now[0] += 0.125
        assert cuda.allocations == {}
        failures = [line for line in log if "Initialization failed" in line]
        assert len(failures) == 1
        assert f"SharedMemory {name!r} {reason}" in failures[0]
        assert host.status_calls[-1] == ("error", failures[0])

    try:
        for _ in range(8):  # free from now on, and not taken for 1 s
            assert engine.export_frame() is False
            assert cuda.allocations == {}
            now[0] += 0.125
        assert engine.export_frame() is False  # opens the Exporter
        assert engine.export_frame() is True
        assert ("clear", None) in host.status_calls
        assert "Traceback" not in capsys.readouterr().err
    finally:
        engine.cleanup()
