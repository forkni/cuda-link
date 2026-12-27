"""
Test fixture factories for building fake IPCConnection objects and connected Importers.

Shared across test_importer.py, test_wait_for_slot_busywait.py, and
test_cuda_ipc_importer.py — each of which builds a different Importer
but uses the same IPCConnection scaffold (bytearray SHM + MagicMock cuda).

Also re-exports shared test doubles:
  - FakeTDHost, FakeTOPHandle, FakeCUDAMemoryRef, FakeCUDAMemoryShape (from td_exporter/_td_fakes.py)
  - FakeShmAdapter  (in-process fake for BarrierShmPort / HolderShmPort)

Also provides the ``fake_exporter_open`` pytest fixture (patches ``Exporter.open`` for
TDSender-engine tests) — see its docstring below.

Import via ``from fakes import FakeShmAdapter, FakeTDHost, ...``
(importlib-mode-safe — never ``from conftest import``).
"""

from __future__ import annotations

import time as _time
from ctypes import c_void_p
from dataclasses import dataclass as _dataclass
from unittest.mock import MagicMock

import pytest

# Re-export TD fake doubles (available via pythonpath = ["td_exporter"] in pyproject.toml)
from _td_fakes import FakeCUDAMemoryRef, FakeCUDAMemoryShape, FakeTDHost, FakeTOPHandle  # noqa: F401
from Exporter import Exporter

from cuda_link.importer import IPCConnection
from cuda_link.shm_protocol import SHMLayout

# ---------------------------------------------------------------------------
# FakeShmAdapter — satisfies BarrierShmPort / HolderShmPort structurally
# ---------------------------------------------------------------------------


@_dataclass
class FakeShmAdapter:
    """In-process fake satisfying BarrierShmPort (structural).

    Tests construct the scenario they want and pass it as `shm=` to
    CheckerBarrier.  No real SharedMemory is touched.

    Use `raise_on_*` fields to simulate I/O failures at specific callpoints.
    `last_change_ns` defaults to None; `attach()` sets it to time.monotonic_ns()
    on first call, simulating a freshly-written segment.  Pass an explicit
    value to simulate a stale segment (e.g. ``last_change_ns=0``).
    """

    active_count: int = 0
    last_change_ns: int | None = None
    barrier_skips: int = 0
    attached: bool = False
    raise_on_attach: type[Exception] | None = None
    raise_on_read: type[Exception] | None = None
    raise_on_bump: type[Exception] | None = None

    @property
    def is_attached(self) -> bool:
        return self.attached

    def attach(self, *, create: bool) -> None:
        if self.raise_on_attach is not None:
            raise self.raise_on_attach("simulated")
        self.attached = True
        if self.last_change_ns is None:
            self.last_change_ns = _time.monotonic_ns()

    def read_state(self) -> tuple[int, int, int]:
        if self.raise_on_read is not None:
            raise self.raise_on_read("simulated")
        return (self.active_count, self.last_change_ns or 0, self.barrier_skips)

    def bump_skip(self) -> None:
        if self.raise_on_bump is not None:
            raise self.raise_on_bump("simulated")
        self.barrier_skips += 1

    def close(self) -> None:
        self.attached = False

    # --- HolderShmPort methods (satisfies HolderBarrier seam structurally) ---

    def open_and_increment(self, pid: int) -> int:
        self.attached = True
        if self.last_change_ns is None:
            self.last_change_ns = _time.monotonic_ns()
        self.active_count += 1
        return self.active_count

    def decrement(self, pid: int) -> int:
        self.active_count = max(0, self.active_count - 1)
        return self.active_count


# ---------------------------------------------------------------------------
# IPCConnection / Importer factory helpers
# ---------------------------------------------------------------------------


def make_fake_ipc_connection(
    *,
    num_slots: int = 1,
    ipc_version: int = 1,
    write_idx: int = 1,
    with_events: bool = False,
    with_shm_handle: bool = True,
    dev_ptr_style: str = "c_void_p",
) -> tuple[IPCConnection, MagicMock, MagicMock | None]:
    """Build a fake IPCConnection and companion mocks for Importer unit tests.

    Args:
        num_slots: Number of ring-buffer slots.
        ipc_version: SHM protocol version field.
        write_idx: SHM write_idx value (0 = no frames written yet).
        with_events: True → ipc_events=[MagicMock()]*N (GPU event path).
                     False → ipc_events=[None]*N (CPU poll / event-less path).
        with_shm_handle: True → mock_shm.buf = bytearray with packed header.
                         False → shm_handle=None (busywait tests that skip SHM reads).
        dev_ptr_style: "c_void_p" → c_void_p(0x1000*(i+1)) per slot.
                       "mock"     → MagicMock() per slot.
                       "none"     → None per slot.

    Returns:
        (conn, mock_cuda, mock_shm)
        - conn: IPCConnection with all fields populated.
        - mock_cuda: MagicMock with query_event.return_value=True pre-wired.
        - mock_shm: MagicMock with .buf set, or None if with_shm_handle=False.
    """
    layout = SHMLayout(num_slots)
    buf = layout.build_buffer(version=ipc_version, write_idx=write_idx)

    mock_cuda = MagicMock()
    mock_cuda.query_event.return_value = True

    if with_shm_handle:
        mock_shm: MagicMock | None = MagicMock()
        mock_shm.buf = buf
    else:
        mock_shm = None

    if dev_ptr_style == "c_void_p":
        dev_ptrs = [c_void_p(0x1000 * (i + 1)) for i in range(num_slots)]
    elif dev_ptr_style == "mock":
        dev_ptrs = [MagicMock() for _ in range(num_slots)]
    elif dev_ptr_style == "none":
        dev_ptrs = [None] * num_slots
    else:
        raise ValueError(f"Unknown dev_ptr_style: {dev_ptr_style!r}")

    ipc_events = [MagicMock() for _ in range(num_slots)] if with_events else [None] * num_slots

    conn = IPCConnection(
        cuda=mock_cuda,
        shm_handle=mock_shm,
        ipc_version=ipc_version,
        num_slots=num_slots,
        ipc_handles=[None] * num_slots,
        dev_ptrs=dev_ptrs,
        ipc_events=ipc_events,
        layout=layout,
        shutdown_offset=layout.shutdown_offset,
    )
    return conn, mock_cuda, mock_shm


def make_connected_importer(
    shape: tuple = (8, 8, 4),
    dtype: str = "uint8",
    *,
    num_slots: int = 1,
    write_idx: int = 1,
    ipc_version: int = 1,
    timeout_ms: float = 5000.0,
    spin_us: int = 0,
    allow_pageable_fallback: bool = True,
    debug: bool = False,
    dev_ptr_style: str = "c_void_p",
    with_shm_handle: bool = True,
    with_events: bool = False,
    with_numpy: bool = True,
    last_write_idx: int = 0,
    cupy: object | None = None,
    numpy: object | None = None,
) -> object:
    """Build a connected Importer via ``Importer.from_connection()`` — no GPU or SHM required.

    This is the canonical factory for obtaining a connected Importer in unit tests.
    It replaces the scattered ``_make_connected_importer`` / ``_make_importer_with_mock_state``
    helpers that hand-populated private attributes directly.

    Args:
        shape:                 Frame geometry (H, W, C).
        dtype:                 dtype string (e.g. "uint8", "float32").
        num_slots:             Ring-buffer slot count.
        write_idx:             Initial SHM write_idx (1 = one frame available).
        ipc_version:           SHM protocol version.
        timeout_ms:            ImportSpec timeout.
        spin_us:               ImportPolicy spin budget.
        allow_pageable_fallback: ImportPolicy flag for numpy D2H fallback.
        debug:                 ImportPolicy debug flag; enables per-frame stats logging.
        dev_ptr_style:         Passed to ``make_fake_ipc_connection`` — "c_void_p" for
                               most tests, "mock" for tests that patch cuda methods
                               on the connection (e.g. stream_wait_event).
        with_shm_handle:       False to omit the SHM handle (busywait tests).
        with_events:           True to populate ipc_events with MagicMocks.
        with_numpy:            True (default) to auto-build a NumpyBuffers from ``shape``
                               and ``dtype``. Ignored when ``numpy`` is given explicitly.
        last_write_idx:        Forwarded to ``Importer.from_connection`` — lets tests
                               simulate an Importer that has already consumed some frames
                               without touching ``imp._last_write_idx`` directly.
        cupy:                  Explicit CupyBuffers (or a MagicMock) to pass to
                               ``from_connection`` — skips the auto-build and avoids
                               ``imp._cupy = …`` injection in tests.
        numpy:                 Explicit NumpyBuffers (or a MagicMock) to pass to
                               ``from_connection`` — overrides ``with_numpy``.

    Returns:
        A connected ``Importer`` instance ready for ``get_frame*()`` calls.
    """
    import numpy as np

    from cuda_link._cuda_adapters import FakeCUDAAdapter
    from cuda_link._importer_port import ImportPolicy, ImportSpec
    from cuda_link.importer import Format, Importer, NumpyBuffers

    conn, mock_cuda, _ = make_fake_ipc_connection(
        num_slots=num_slots,
        ipc_version=ipc_version,
        write_idx=write_idx,
        dev_ptr_style=dev_ptr_style,
        with_shm_handle=with_shm_handle,
        with_events=with_events,
    )
    fmt = Format.from_overrides(shape, dtype)

    # Resolve the numpy backend: explicit arg wins, then with_numpy auto-build.
    if numpy is None and with_numpy:
        mock_stream = MagicMock()
        _buf = np.zeros(shape, dtype=np.dtype(dtype))
        numpy = NumpyBuffers(
            cuda=mock_cuda,
            fmt=fmt,
            buffer=_buf,
            pinned_ptr=None,
            host_registered_arr=None,
            pinned_memory_available=False,
            primary_stream=mock_stream,
            d2h_streams=[mock_stream],
            num_streams=1,
            chunk_plan=[],
            buffer_ptr=c_void_p(_buf.ctypes.data),
        )

    spec = ImportSpec(shm_name="fake", device=0, timeout_ms=timeout_ms, shape=shape, dtype=dtype)
    policy = ImportPolicy(
        wait_spin_us=spin_us, allow_pageable_fallback=allow_pageable_fallback, debug=debug, doorbell=False
    )
    # Pass FakeCUDAAdapter explicitly so that a restart of the sender opens its handles with a
    # proper fake rather than the MagicMock stored on conn.cuda.
    return Importer.from_connection(
        spec,
        policy,
        conn,
        fmt,
        cuda=FakeCUDAAdapter(),
        numpy=numpy,
        cupy=cupy,
        last_write_idx=last_write_idx,
    )


class FakeProcesses:
    """Stands for the processes of the system: ``watch`` replaces ``_doorbell.ProcessWatch``.

    A test ends the process of a sender with ``dead.add(pid)``. ``at_exit`` is called when a
    watch sees that a process ended, just before it says so: the place of a sender's last write.
    """

    def __init__(self) -> None:
        self.dead: set[int] = set()
        self.watched: list[int] = []  # the pid of each open watch
        self.at_exit = lambda: None

    def watch(self, pid: int) -> _FakeProcessWatch:
        return _FakeProcessWatch(self, pid)


class _FakeProcessWatch:
    def __init__(self, processes: FakeProcesses, pid: int) -> None:
        self._processes = processes
        self._pid = pid
        self._open = True
        processes.watched.append(pid)

    def exited(self) -> bool:
        if self._pid not in self._processes.dead:
            return False
        self._processes.at_exit()
        return True

    def close(self) -> None:
        if self._open:
            self._open = False
            self._processes.watched.remove(self._pid)


def make_bare_runtime_api(*, install_errcheck: bool = False, cudart: object | None = None) -> object:
    """Build a CUDARuntimeAPI without running __init__ (no GPU / DLL load).

    Allocates via __new__, injects a MagicMock cudart (or the supplied one), and
    disables sticky-error checking.  With install_errcheck=True it also runs
    _setup_function_signatures() + _install_errcheck() for errcheck-path tests.

    Args:
        install_errcheck: If True, run _setup_function_signatures() and
                          _install_errcheck() so that errcheck-coverage tests can
                          exercise the full binding path without a real GPU.
        cudart:           An explicit cudart mock to inject.  None (default) →
                          a fresh MagicMock() is created.

    Returns:
        A CUDARuntimeAPI instance whose __init__ was never called.
    """
    from cuda_link.cuda_ipc_wrapper import CUDARuntimeAPI

    api = CUDARuntimeAPI.__new__(CUDARuntimeAPI)
    api.cudart = cudart if cudart is not None else MagicMock()
    api._sticky_check_enabled = False
    api._float16_kernel = None
    if install_errcheck:
        api._setup_function_signatures()
        api._install_errcheck()
    return api


# ---------------------------------------------------------------------------
# fake_exporter_open — shared TDSender-engine fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_exporter_open(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch Exporter.open so every TDSender-internal open() returns a fake exporter.

    Each ``tests/td/*.py`` module that uses this fixture defines its own local
    ``_FakeExporter`` double (bodies are near-identical, but grow-safety tests need
    an extra ``export_calls`` tracking list the others don't) — this fixture looks
    that class up on the requesting test module via ``request.module._FakeExporter``
    rather than hardcoding one, so the patching mechanics stay in one place while
    each module keeps its own fake.
    """
    fake_exporter_cls = request.module._FakeExporter

    def _patched_open(spec, *, policy=None, cuda=None, barrier=None, sender_kind=None):  # noqa: ANN001, ARG001
        return fake_exporter_cls(spec)

    monkeypatch.setattr(Exporter, "open", _patched_open)
