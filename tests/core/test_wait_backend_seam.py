"""
Tests for the R5 native-wait-backend seam in Importer._wait_for_slot.

Deliberately does NOT import cuda_link._native_waiter — core tests must stay
independent of the compiled extension (it may not be built on this host or
platform at all). Instead, a tiny local duck-typed fake exercises the seam
structurally: anything with a matching `.wait_slot(...)` method and a result
carrying `.status.name` / `.waited_us` satisfies what `_wait_for_slot` needs.
"""

from __future__ import annotations

import ctypes
import dataclasses
import struct
import sys
from dataclasses import dataclass
from enum import Enum, auto

import pytest
from fakes import make_connected_importer

from cuda_link import importer as importer_mod
from cuda_link._importer_port import ImportOutcome, ImportPolicy
from cuda_link.shm_protocol import WRITE_IDX_OFFSET


class _FakeStatus(Enum):
    READY_SPIN = auto()
    READY_DOORBELL = auto()
    READY_LATE = auto()
    TIMEOUT = auto()


@dataclass(frozen=True)
class _FakeResult:
    status: _FakeStatus
    waited_us: float
    method: int = 0


class _LocalFakeWaitBackend:
    """Local stand-in for cuda_link._wait_backend.FakeWaitBackend — records calls, scripts results."""

    def __init__(self, status: _FakeStatus = _FakeStatus.READY_SPIN, waited_us: float = 1.5) -> None:
        self.calls: list[dict] = []
        self.status = status
        self.waited_us = waited_us

    def wait_slot(self, event_ptr, doorbell_handle, write_idx_addr, last_write_idx, spin_us, timeout_ms):
        self.calls.append(
            {
                "event_ptr": event_ptr,
                "doorbell_handle": doorbell_handle,
                "write_idx_addr": write_idx_addr,
                "last_write_idx": last_write_idx,
                "spin_us": spin_us,
                "timeout_ms": timeout_ms,
            }
        )
        return _FakeResult(status=self.status, waited_us=self.waited_us)


def _engage_native_seam(imp, backend, *, doorbell_handle: int = 0xDEAD_BEEF, event_value: int = 0x1234_5678):
    """Wire an Importer built via make_connected_importer() to take the native branch.

    make_connected_importer() uses Importer.from_connection(), which makes no
    connect — so _wait_backend/doorbell_handle must be set directly here,
    mirroring how existing tests inject imp._conn.ipc_events[0] = mock_event.
    """
    imp._wait_backend = backend
    imp._conn.ipc_events[0] = ctypes.c_uint64(event_value)
    imp._conn.doorbell_handle = doorbell_handle


@pytest.fixture
def managed_importer():
    """Fixture that tracks and tears down Importer instances cleanly.

    Ensures doorbell_handle is cleared and the importer is closed before
    test teardown, preventing leaked instances from invoking _doorbell.close()
    during subsequent tests when Python garbage collection runs.
    """
    importers: list = []

    def _factory(*args, **kwargs):
        imp = make_connected_importer(*args, **kwargs)
        importers.append(imp)
        return imp

    yield _factory
    for imp in importers:
        if getattr(imp, "_conn", None) is not None:
            imp._conn.doorbell_handle = None
        imp.close()


def test_ready_spin_updates_spin_counters_and_returns_waited_us(managed_importer) -> None:
    backend = _LocalFakeWaitBackend(status=_FakeStatus.READY_SPIN, waited_us=3.3)
    imp = managed_importer(write_idx=1)
    _engage_native_seam(imp, backend)

    result = imp.get_frame_numpy()

    assert result.outcome is ImportOutcome.NEW_FRAME
    assert len(backend.calls) == 1
    call = backend.calls[0]
    assert call["event_ptr"] == 0x1234_5678
    assert call["doorbell_handle"] == 0xDEAD_BEEF
    # The session sets last_write_idx to the just-acquired slot's
    # write_idx BEFORE _wait_for_slot runs, so the native call sees write_idx=1
    # (this frame's value), not the pre-acquire 0 — correct: the lost-wakeup
    # pre-check needs "value we've now seen" to detect a newer frame mid-wait.
    assert call["last_write_idx"] == 1
    assert imp.wait_spin_hits == 1
    assert imp.wait_sleep_hits == 0
    assert imp.total_wait_spin_us == pytest.approx(3.3)


def test_ready_doorbell_updates_sleep_counters(managed_importer) -> None:
    backend = _LocalFakeWaitBackend(status=_FakeStatus.READY_DOORBELL, waited_us=42.0)
    imp = managed_importer(write_idx=1)
    _engage_native_seam(imp, backend)

    result = imp.get_frame_numpy()

    assert result.outcome is ImportOutcome.NEW_FRAME
    assert imp.wait_spin_hits == 0
    assert imp.wait_sleep_hits == 1
    assert imp.total_wait_sleep_us == pytest.approx(42.0)


def test_ready_late_also_counts_as_sleep_bucket(managed_importer) -> None:
    backend = _LocalFakeWaitBackend(status=_FakeStatus.READY_LATE, waited_us=7.0)
    imp = managed_importer(write_idx=1)
    _engage_native_seam(imp, backend)

    result = imp.get_frame_numpy()

    assert result.outcome is ImportOutcome.NEW_FRAME
    assert imp.wait_sleep_hits == 1
    assert imp.total_wait_sleep_us == pytest.approx(7.0)


def test_timeout_status_raises_timeout_error_same_as_python_path(managed_importer) -> None:
    backend = _LocalFakeWaitBackend(status=_FakeStatus.TIMEOUT, waited_us=5000.0)
    imp = managed_importer(write_idx=1, timeout_ms=1.0)
    _engage_native_seam(imp, backend)

    result = imp.get_frame_numpy()

    # Importer.get_frame_numpy() catches TimeoutError internally and reports it
    # as an outcome, same contract as the pre-R5 python path (see
    # test_outcome_timeout_raises_no_exception_returns_result in test_importer.py).
    assert result.outcome is ImportOutcome.TIMEOUT
    assert result.frame is None


def test_timeout_leaves_frame_unconsumed_for_next_call(managed_importer) -> None:
    """A frame whose wait timed out was never delivered: the cursor must not advance past it."""
    backend = _LocalFakeWaitBackend(status=_FakeStatus.TIMEOUT, waited_us=5000.0)
    imp = managed_importer(write_idx=1, timeout_ms=1.0)
    _engage_native_seam(imp, backend)
    before = imp._last_write_idx

    result = imp.get_frame_numpy()
    assert result.outcome is ImportOutcome.TIMEOUT
    assert imp._last_write_idx == before

    # Same slot is still pending: the next call re-acquires it but only re-checks the
    # event once (still unsignaled), so it reports NO_FRAME without waiting again.
    imp._conn.cuda.query_event.return_value = False
    again = imp.get_frame_numpy()
    assert again.outcome is ImportOutcome.NO_FRAME
    assert len(backend.calls) == 1
    assert imp._last_write_idx == before


def test_recheck_after_timeout_delivers_frame_once_event_fires(managed_importer) -> None:
    backend = _LocalFakeWaitBackend(status=_FakeStatus.TIMEOUT, waited_us=5000.0)
    imp = managed_importer(write_idx=1, timeout_ms=1.0)
    _engage_native_seam(imp, backend)
    assert imp.get_frame_numpy().outcome is ImportOutcome.TIMEOUT

    imp._conn.cuda.query_event.return_value = True  # producer resumed: event signaled
    result = imp.get_frame_numpy()

    assert result.outcome is ImportOutcome.NEW_FRAME
    assert len(backend.calls) == 1  # the re-check never re-entered the blocking backend
    assert imp._timed_out_write_idx is None
    assert imp.frame_count == 1


def test_newer_frame_after_timeout_gets_a_full_wait(managed_importer) -> None:
    backend = _LocalFakeWaitBackend(status=_FakeStatus.TIMEOUT, waited_us=5000.0)
    imp = managed_importer(write_idx=1, timeout_ms=1.0)
    _engage_native_seam(imp, backend)
    assert imp.get_frame_numpy().outcome is ImportOutcome.TIMEOUT

    struct.pack_into("<I", imp._conn.shm_handle.buf, WRITE_IDX_OFFSET, 2)  # producer published again
    result = imp.get_frame_numpy()

    assert result.outcome is ImportOutcome.TIMEOUT  # a new frame is waited on in full, not re-checked
    assert len(backend.calls) == 2
    assert imp._timed_out_write_idx == 2


def test_failure_after_acquire_restores_cursor_and_balances_nvtx(managed_importer, monkeypatch) -> None:
    """An exception past the wait must not consume the frame or leak the NVTX range."""
    imp = managed_importer(write_idx=1)
    imp._conn.cuda.query_event.return_value = True
    imp._conn.ipc_events[0] = ctypes.c_uint64(0x1)
    depth = {"n": 0}
    real_push, real_pop = importer_mod._nvtx.push_range, importer_mod._nvtx.pop_range

    def push(*a, **kw):
        depth["n"] += 1
        return real_push(*a, **kw)

    def pop(*a, **kw):
        depth["n"] -= 1
        return real_pop(*a, **kw)

    def boom(self, conn, slot):
        raise RuntimeError("materialize failed")

    monkeypatch.setattr(importer_mod._nvtx, "push_range", push)
    monkeypatch.setattr(importer_mod._nvtx, "pop_range", pop)
    monkeypatch.setattr(importer_mod._NumpyBackend, "materialize", boom)
    before = imp._last_write_idx

    with pytest.raises(RuntimeError, match="materialize failed"):
        imp.get_frame_numpy()

    assert imp._last_write_idx == before
    assert imp.frame_count == 0
    assert depth["n"] == 0


def test_cuda_error_raises_runtime_error_not_timeout(managed_importer) -> None:
    """A hard cudaEventQuery error must surface as RuntimeError (like the python
    path's query_event), never be reported as a TIMEOUT outcome."""
    from cuda_link._wait_backend import FakeWaitBackend, WaitStatus  # noqa: PLC0415

    backend = FakeWaitBackend()
    backend.force_status = WaitStatus.CUDA_ERROR
    backend.force_method = 700
    imp = managed_importer(write_idx=1)
    _engage_native_seam(imp, backend)

    with pytest.raises(RuntimeError, match="cudaEventQuery failed: 700"):
        imp.get_frame_numpy()
    assert imp.wait_sleep_hits == 0
    assert imp.wait_spin_hits == 0


def test_backend_not_engaged_without_doorbell_handle(managed_importer) -> None:
    """Even with a resolved backend, no doorbell handle means the python path runs."""
    backend = _LocalFakeWaitBackend(status=_FakeStatus.READY_SPIN, waited_us=1.0)
    imp = managed_importer(write_idx=1)
    imp._wait_backend = backend
    imp._conn.ipc_events[0] = ctypes.c_uint64(0x1)
    imp._conn.doorbell_handle = None  # not opened

    imp._conn.cuda.query_event.return_value = True  # python path: event already ready
    result = imp.get_frame_numpy()

    assert result.outcome is ImportOutcome.NEW_FRAME
    assert backend.calls == []  # never called — python path took over


def test_wait_backend_defaults_to_none_and_python_path_is_unaffected(managed_importer) -> None:
    """Importer.from_connection() never resolves a backend — pre-R5 behavior exactly."""
    imp = managed_importer(write_idx=1)
    assert imp._wait_backend is None

    imp._conn.ipc_events[0] = None  # no-event path
    result = imp.get_frame_numpy()
    assert result.outcome is ImportOutcome.NEW_FRAME


def _importer_properties_read(imp, fn) -> list[str]:
    """The names of the properties of ``imp`` that fn() reads, one entry for each read.

    Only ``imp`` counts: the garbage collector can run ``__del__`` of another test's Importer
    inside fn(), and that reads ``_initialized``.
    """
    getters = {
        value.fget.__code__: name for name, value in vars(importer_mod.Importer).items() if isinstance(value, property)
    }
    read: list[str] = []

    def hook(frame, event, arg) -> None:  # noqa: ARG001
        if event == "call" and frame.f_code in getters and frame.f_locals["self"] is imp:
            read.append(getters[frame.f_code])

    before = sys.getprofile()
    sys.setprofile(hook)
    try:
        fn()
    finally:
        sys.setprofile(before)
    return read


def test_a_new_frame_reads_no_importer_property(managed_importer) -> None:
    """A property read is a Python call, and this path runs for each frame.

    2.6.0 read ``_conn`` and ``_last_write_idx`` twice each for a frame: about 0.7 us more in
    a 22 us get_frame() at 60 fps, where each call starts on a thread that just woke up.
    """
    imp = managed_importer(write_idx=1)
    _engage_native_seam(imp, _LocalFakeWaitBackend())
    outcomes: list[ImportOutcome] = []

    read = _importer_properties_read(imp, lambda: outcomes.append(imp.get_frame_numpy().outcome))

    assert outcomes == [ImportOutcome.NEW_FRAME]
    assert read == []


def test_the_wait_for_the_next_frame_reads_no_importer_property(
    managed_importer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of a receiver's loop: the call that finds no frame, then the doorbell wait."""
    imp = managed_importer(write_idx=1, last_write_idx=1)
    _engage_native_seam(imp, _LocalFakeWaitBackend())
    imp._policy = dataclasses.replace(imp._policy, doorbell=True)
    monkeypatch.setattr(importer_mod._doorbell, "wait", lambda handle, ms: False)  # noqa: ARG005
    results: list[object] = []

    read = _importer_properties_read(
        imp, lambda: results.extend((imp.get_frame_numpy().outcome, imp.wait_for_doorbell(0)))
    )

    assert results == [ImportOutcome.NO_FRAME, False]
    assert read == []


def test_for_testing_policy_forces_python_wait_backend() -> None:
    """ImportPolicy.for_testing() must not enable auto-resolution during unit tests."""
    policy = ImportPolicy.for_testing()
    assert policy.wait_backend == "python"


def test_default_policy_wait_backend_is_auto() -> None:
    """Production default stays 'auto' — only for_testing() overrides it."""
    assert ImportPolicy().wait_backend == "auto"


def test_from_env_reads_wait_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDALINK_WAIT_BACKEND", "native")
    assert ImportPolicy.from_env().wait_backend == "native"
