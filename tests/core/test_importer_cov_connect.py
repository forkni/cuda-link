"""How ``Importer.open()`` connects: what it refuses, what it opens, what it closes again.

Each test makes a real (small) SharedMemory segment and opens an Importer on it with a fake
CUDA adapter: no GPU. The receive rules that the .tox Receiver shares are in
``tests/td/test_receiver_rules.py``; here are the exceptions, the log and the waits of the Importer.

On Windows a segment ends with its last open handle, so each test keeps the writer's handle
open until the Importer is done with it.
"""

from __future__ import annotations

import logging
import os
import struct
import uuid
from multiprocessing.shared_memory import SharedMemory
from unittest.mock import MagicMock

import pytest
from fakes import FakeProcesses

import cuda_link.importer as _imp_mod
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link._importer_port import ImportPolicy, ImportSpec
from cuda_link.cuda_runtime_types import CudaIpcError, IncompatiblePeerError, IPCEventOpenError, ProtocolError
from cuda_link.importer import Importer
from cuda_link.shm_protocol import (
    NUM_SLOTS_OFFSET,
    PROTOCOL_MAGIC_V05,
    SAME_PROCESS_MESSAGE,
    DtypeCodec,
    Metadata,
    SHMLayout,
    write_sender_pid,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open(shm_name: str, cuda: FakeCUDAAdapter | None = None, **policy: object) -> Importer:
    """Importer.open() that raises on a failed connect, and waits in Python without a doorbell."""
    policy = {"reconnect_enabled": False, "wait_backend": "python", "doorbell": False, **policy}
    return Importer.open(
        ImportSpec(shm_name=shm_name, device=0, timeout_ms=1000.0),
        policy=ImportPolicy(wait_spin_us=0, allow_pageable_fallback=True, **policy),
        cuda=FakeCUDAAdapter() if cuda is None else cuda,
    )


def _record_segments(monkeypatch: pytest.MonkeyPatch) -> list[SharedMemory]:
    """The segments that the Importer opens. A closed one has no ``buf``.

    The name says nothing about that on Linux: there it lives until a sender unlinks it.
    """
    opened: list[SharedMemory] = []

    def open_segment(name: str) -> SharedMemory:
        opened.append(SharedMemory(name=name))
        return opened[-1]

    monkeypatch.setattr(_imp_mod, "SharedMemory", open_segment)
    return opened


def _metadata(shape: tuple = (8, 8, 4), dtype: str = "uint8") -> Metadata:
    height, width, num_comps = shape
    kind, bits, flags = DtypeCodec.encode(dtype)
    size = width * height * num_comps * DtypeCodec.itemsize(dtype)
    return Metadata(width, height, num_comps, kind, bits, flags, size)


def _make_valid_shm(
    name: str,
    shared_memory_cleanup: list,
    *,
    num_slots: int = 1,
    version: int = 1,
    metadata: Metadata | None = None,
    nonzero_event_slots: tuple = (),
) -> tuple[SharedMemory, SHMLayout]:
    """Create and return an OPEN writer handle: the caller closes it after the Importer is done."""
    layout = SHMLayout(num_slots)
    shm = SharedMemory(name=name, create=True, size=layout.total_size)
    shared_memory_cleanup.append(name)
    buf = layout.build_buffer(version=version, write_idx=1)
    shm.buf[: len(buf)] = buf
    (metadata or _metadata()).pack_into(shm.buf, layout)
    for slot in range(num_slots):
        shm.buf[layout.mem_handle_offset(slot)] = 0x01  # a written memory handle
    for slot in nonzero_event_slots:
        shm.buf[layout.event_handle_offset(slot)] = 0xAB
    return shm, layout


def _extra_name() -> str:
    return f"test_cuda_ipc_{uuid.uuid4().hex[:8]}"


def _fake_segment(monkeypatch: pytest.MonkeyPatch, buf: bytearray) -> list[bool]:
    """Let the Importer open ``buf`` as its segment. Returns the list that each close adds to.

    Windows rounds a real segment up to one page, so a segment that is too short is a fake.
    """
    closed: list[bool] = []

    class _FakeShm:
        def __init__(self, name: str | None = None) -> None:
            self.buf = buf

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(_imp_mod, "SharedMemory", _FakeShm)
    return closed


def _fail_on_call(monkeypatch: pytest.MonkeyPatch, cuda: FakeCUDAAdapter, method: str, call: int) -> None:
    """Make the ``call``-th call of a CUDA method raise RuntimeError("boom"). 1 = the first."""
    real = getattr(cuda, method)
    count = {"n": 0}

    def flaky(*args: object, **kwargs: object) -> object:
        count["n"] += 1
        if count["n"] == call:
            raise RuntimeError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr(cuda, method, flaky)


# ---------------------------------------------------------------------------
# What open() refuses
# ---------------------------------------------------------------------------


def test_open_reads_the_ring_from_the_header(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, num_slots=2, version=3)
    try:
        with _open(temp_shm_name) as imp:
            assert imp.is_ready()
            assert imp._conn.num_slots == 2
            assert imp._conn.ipc_version == 3
    finally:
        writer.close()


def test_open_raises_file_not_found_when_missing() -> None:
    with pytest.raises(FileNotFoundError):
        _open(_extra_name())


def test_open_raises_on_an_unreadable_header(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = _fake_segment(monkeypatch, bytearray(2))  # shorter than the 4 bytes of the magic

    with pytest.raises(ProtocolError, match="Cannot read the SHM header") as raised:
        _open(_extra_name())

    assert closed == [True]
    assert isinstance(raised.value.__cause__, struct.error)


def test_an_unreadable_header_is_a_failed_attempt_for_the_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """With reconnect on, a segment that it cannot read gives no exception."""
    _fake_segment(monkeypatch, bytearray(2))

    imp = _open(_extra_name(), reconnect_enabled=True)
    imp.request_immediate_reconnect()
    imp.get_frame_numpy()

    assert imp.is_ready() is False


def test_open_raises_protocol_error_on_bad_magic(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        struct.pack_into("<I", writer.buf, 0, 0xBADF00D)
        with pytest.raises(ProtocolError, match="Protocol magic mismatch"):
            _open(temp_shm_name)
    finally:
        writer.close()


def test_open_names_a_v05_sender(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        struct.pack_into("<I", writer.buf, 0, PROTOCOL_MAGIC_V05)
        with pytest.raises(IncompatiblePeerError, match=r"sender uses protocol v0\.5 \(cuda-link 1\.x\)"):
            _open(temp_shm_name)
    finally:
        writer.close()


@pytest.mark.same_process_check
def test_open_rejects_a_same_process_sender(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        write_sender_pid(writer.buf, os.getpid())
        with pytest.raises(IncompatiblePeerError) as excinfo:
            _open(temp_shm_name)
        assert str(excinfo.value) == SAME_PROCESS_MESSAGE
    finally:
        writer.close()


@pytest.mark.same_process_check
def test_open_accepts_another_process_sender(
    temp_shm_name: str, shared_memory_cleanup: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cuda_link._doorbell.ProcessWatch", FakeProcesses().watch)  # every process runs
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        write_sender_pid(writer.buf, os.getpid() + 1)
        with _open(temp_shm_name) as imp:
            assert imp.is_ready()
    finally:
        writer.close()


@pytest.mark.parametrize("num_slots", [0, 11], ids=["zero", "too-many"])
def test_open_raises_protocol_error_on_a_bad_slot_count(
    temp_shm_name: str, shared_memory_cleanup: list, num_slots: int
) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        struct.pack_into("<I", writer.buf, NUM_SLOTS_OFFSET, num_slots)
        with pytest.raises(ProtocolError, match="Invalid num_slots"):
            _open(temp_shm_name)
    finally:
        writer.close()


def test_open_raises_cuda_ipc_error_when_segment_too_small_for_shutdown_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """The header names one slot, so the flag is at byte 148, but the segment has 30 bytes."""
    closed = _fake_segment(monkeypatch, bytearray(SHMLayout(1).build_buffer(version=1, write_idx=1)[:30]))

    with pytest.raises(CudaIpcError, match="Could not read shutdown flag"):
        _open(_extra_name())

    assert closed == [True]


def test_open_raises_protocol_error_when_shutdown_flag_set(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, layout = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        writer.buf[layout.shutdown_offset] = 1
        with pytest.raises(ProtocolError, match="shutdown flag set"):
            _open(temp_shm_name)
    finally:
        writer.close()


# ---------------------------------------------------------------------------
# What open() logs while the reconnect waits
# ---------------------------------------------------------------------------


def _warnings_of_two_attempts(imp: Importer, caplog: pytest.LogCaptureFixture) -> list[str]:
    with caplog.at_level(logging.DEBUG, logger="cuda_link.importer"):
        for _ in range(2):
            imp.request_immediate_reconnect()
            imp.get_frame_numpy()
    assert imp._retry.connect_attempts == 2
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_incompatible_peer_warns_once_per_retry_streak(
    temp_shm_name: str, shared_memory_cleanup: list, caplog: pytest.LogCaptureFixture
) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        struct.pack_into("<I", writer.buf, 0, PROTOCOL_MAGIC_V05)
        imp = _open(temp_shm_name, reconnect_enabled=True)  # the first attempt warns

        warnings = _warnings_of_two_attempts(imp, caplog)
    finally:
        writer.close()
    assert len(warnings) == 1
    assert "sender uses protocol v0.5" in warnings[0]


def test_event_open_failure_warns_once_per_streak(
    temp_shm_name: str, shared_memory_cleanup: list, caplog: pytest.LogCaptureFixture
) -> None:
    cuda = FakeCUDAAdapter()
    cuda.ipc_open_event_handle = MagicMock(side_effect=RuntimeError("boom"))
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, num_slots=2, nonzero_event_slots=(1,))
    try:
        imp = _open(temp_shm_name, cuda, reconnect_enabled=True)

        warnings = _warnings_of_two_attempts(imp, caplog)
    finally:
        writer.close()
    assert len(warnings) == 1
    assert "slot 1" in warnings[0]


def test_a_missing_sender_stays_quiet_while_the_reconnect_waits(caplog: pytest.LogCaptureFixture) -> None:
    imp = _open(_extra_name(), reconnect_enabled=True)
    caplog.clear()  # open() itself says that there is no sender

    assert _warnings_of_two_attempts(imp, caplog) == []


# ---------------------------------------------------------------------------
# What open() opens, and closes again on a failure
# ---------------------------------------------------------------------------


def test_open_takes_shape_and_dtype_from_the_sender(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, metadata=_metadata((4, 6, 1), "float32"))
    try:
        with _open(temp_shm_name) as imp:
            stats = imp.get_stats()
    finally:
        writer.close()
    assert stats["shape"] == (4, 6, 1)
    assert stats["dtype"] == "float32"


def test_open_opens_an_event_only_for_a_slot_that_has_one(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, num_slots=2, nonzero_event_slots=(0,))
    try:
        with _open(temp_shm_name) as imp:
            assert all(p is not None for p in imp._conn.dev_ptrs)
            assert [event is not None for event in imp._conn.ipc_events] == [True, False]
            assert imp._conn.doorbell_handle is None
    finally:
        writer.close()


def test_event_open_failure_fails_the_open(temp_shm_name: str, shared_memory_cleanup: list) -> None:
    """A published event that won't open must fail the connect, not degrade to unsynced reads."""
    cuda = FakeCUDAAdapter()
    cuda.ipc_open_event_handle = MagicMock(side_effect=RuntimeError("boom"))
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, nonzero_event_slots=(0,))
    try:
        with pytest.raises(IPCEventOpenError, match="Failed to open IPC event for slot 0: boom"):
            _open(temp_shm_name, cuda)
    finally:
        writer.close()
    assert cuda.opened_mem_handles == {}  # the slot's memory opened before its event failed


def test_a_failed_slot_closes_the_slots_before_it_and_the_segment(
    temp_shm_name: str, shared_memory_cleanup: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    cuda = FakeCUDAAdapter()
    _fail_on_call(monkeypatch, cuda, "ipc_open_mem_handle", 2)
    segments = _record_segments(monkeypatch)
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, num_slots=2)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            _open(temp_shm_name, cuda)
    finally:
        writer.close()
    assert cuda.opened_mem_handles == {}
    assert [segment.buf for segment in segments] == [None]  # opened once, and closed


@pytest.mark.parametrize("call", ["ipc_open_mem_handle", "ipc_open_event_handle"], ids=["memory", "event"])
def test_a_failed_connect_leaves_no_cuda_error_latched(
    temp_shm_name: str, shared_memory_cleanup: list, call: str
) -> None:
    """CUDA keeps the code of the failed call: the frames after a later good connect would raise."""
    cuda = FakeCUDAAdapter()

    def fail(*_args: object, **_kwargs: object) -> None:
        cuda._sticky_error = 201
        raise RuntimeError("boom")

    setattr(cuda, call, fail)
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, nonzero_event_slots=(0,))
    try:
        with pytest.raises(RuntimeError, match="boom"):
            _open(temp_shm_name, cuda)
    finally:
        writer.close()
    assert cuda.peek_last_error() == 0


def _with_cupy_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", False)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_CUPY_CUDA", (_imp_mod.cp, True))  # pin the device probe


def test_a_failed_view_build_closes_the_slots_and_the_segment(
    temp_shm_name: str, shared_memory_cleanup: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise every reconnect attempt leaks one full connection."""
    _with_cupy_only(monkeypatch)
    build = MagicMock(side_effect=RuntimeError("simulated cupy build failure"))
    monkeypatch.setattr(_imp_mod.CupyBuffers, "build", classmethod(build))
    cuda = FakeCUDAAdapter()
    segments = _record_segments(monkeypatch)
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, num_slots=2)
    try:
        with pytest.raises(RuntimeError, match="simulated cupy build failure"):
            _open(temp_shm_name, cuda)
    finally:
        writer.close()
    assert cuda.opened_mem_handles == {}
    assert [segment.buf for segment in segments] == [None]  # opened once, and closed


def test_bfloat16_with_cupy_installed_drops_only_the_cupy_views(
    temp_shm_name: str,
    shared_memory_cleanup: list,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """CuPy has no bfloat16 dtype. That must not block the connect: torch and numpy still get frames."""
    _with_cupy_only(monkeypatch)
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup, metadata=_metadata((4, 4, 4), "bfloat16"))
    try:
        with caplog.at_level("WARNING", logger="cuda_link.importer"), _open(temp_shm_name) as imp:
            assert imp.is_ready()
            assert imp._cupy is None
            assert imp.get_stats()["dtype"] == "bfloat16"
    finally:
        writer.close()
    assert "CuPy views dropped" in caplog.text


# ---------------------------------------------------------------------------
# The doorbell and the native wait backend
# ---------------------------------------------------------------------------


def test_a_missing_doorbell_gives_a_warning_and_the_poll_path(
    temp_shm_name: str, shared_memory_cleanup: list, caplog: pytest.LogCaptureFixture
) -> None:
    """The policy asks for the doorbell, but no sender made an event for this name."""
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        with caplog.at_level("WARNING", logger="cuda_link.importer"), _open(temp_shm_name, doorbell=True) as imp:
            assert imp._conn.doorbell_handle is None
    finally:
        writer.close()
    assert "Doorbell event not found" in caplog.text


@pytest.mark.parametrize("backend", [None, object()], ids=["no-native-backend", "native-backend"])
def test_the_native_wait_backend_decides_on_a_doorbell_that_the_policy_did_not_ask_for(
    temp_shm_name: str, shared_memory_cleanup: list, monkeypatch: pytest.MonkeyPatch, backend: object
) -> None:
    """The native backend needs the doorbell, so open() opens it. Without the backend it closes it."""
    closed: list = []
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(_imp_mod._doorbell, "open_doorbell", lambda name: 0xFEED)  # noqa: ARG005
    monkeypatch.setattr(_imp_mod._doorbell, "close", closed.append)
    monkeypatch.setattr(Importer, "_resolve_wait_backend", lambda self: backend)  # noqa: ARG005
    writer, _ = _make_valid_shm(temp_shm_name, shared_memory_cleanup)
    try:
        with _open(temp_shm_name, wait_backend="auto") as imp:
            assert imp._conn.doorbell_handle == (0xFEED if backend else None)
            assert closed == ([] if backend else [0xFEED])
            assert imp.wait_backend_name == ("native" if backend else "python")
    finally:
        writer.close()
    assert closed == [0xFEED]


# ---------------------------------------------------------------------------
# The policy of open()
# ---------------------------------------------------------------------------


def test_open_uses_policy_from_env_when_policy_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """policy=None -- open() must fall back to ImportPolicy.from_env(). The env
    var is explicitly deleted so the default (reconnect_enabled=True) is used
    deterministically, regardless of what's set in the ambient shell."""
    monkeypatch.delenv("CUDALINK_IMPORT_RECONNECT", raising=False)
    spec = ImportSpec(shm_name=_extra_name(), device=0, timeout_ms=1000.0)

    imp = Importer.open(spec, cuda=FakeCUDAAdapter())

    # Producer doesn't exist -- FileNotFoundError is swallowed because
    # reconnect_enabled defaulted to True; open() returns an unconnected Importer.
    assert imp._initialized is False
    assert imp._policy.reconnect_enabled is True
