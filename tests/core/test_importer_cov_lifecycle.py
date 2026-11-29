"""Coverage tests for the reconnect/retry state machine, slot acquisition edge
cases, the doorbell wait primitive, get_frame*() dispatch, format-change
propagation, and the _reinitialize() failure path.

All GPU-free: uses fakes.make_connected_importer() (FakeCUDAAdapter-backed)
plus direct private-attribute injection, matching the pattern established in
tests/core/test_importer_cov_backends.py. Any real torch calls are
monkeypatched so results never depend on this dev machine's actual GPU.
"""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from fakes import make_connected_importer, make_fake_ipc_connection

import cuda_link.importer as _imp_mod
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link._importer_port import ImportOutcome, ImportPolicy, ImportSpec
from cuda_link.importer import CupyBuffers, Format, Importer, TorchBuffers
from cuda_link.shm_protocol import DtypeCodec, Metadata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_importer_with_policy(*, reconnect_enabled: bool, **conn_kwargs) -> Importer:
    """Build a connected Importer with full control over reconnect_enabled.

    fakes.make_connected_importer() always leaves reconnect_enabled at its
    dataclass default (True) and ImportPolicy is frozen, so exercising the
    reconnect_enabled=False paths needs this lower-level builder instead.
    """
    conn, _mock_cuda, _ = make_fake_ipc_connection(**conn_kwargs)
    fmt = Format.from_overrides((8, 8, 4), "uint8")
    spec = ImportSpec(shm_name="fake", device=0, timeout_ms=1000.0, shape=(8, 8, 4), dtype="uint8")
    policy = ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        reconnect_enabled=reconnect_enabled,
        wait_backend="python",
    )
    return Importer.from_connection(spec, policy, conn, fmt, cuda=FakeCUDAAdapter())


# ---------------------------------------------------------------------------
# Reconnect helpers
# ---------------------------------------------------------------------------


def test_partial_cleanup_builds_retry_state_when_none() -> None:
    """_retry is None (reconnect_enabled=False at construction) -- the guard in
    _partial_cleanup_for_reconnect() must build a fresh _RetryState on demand."""
    imp = _make_importer_with_policy(reconnect_enabled=False)
    assert imp._retry is None

    imp._partial_cleanup_for_reconnect()

    assert imp._retry is not None
    assert imp._initialized is False


def test_request_immediate_reconnect_is_noop_when_retry_is_none() -> None:
    imp = _make_importer_with_policy(reconnect_enabled=False)
    assert imp._retry is None

    imp.request_immediate_reconnect()  # must not raise

    assert imp._retry is None


def test_request_immediate_reconnect_delegates_when_retry_present() -> None:
    imp = make_connected_importer()  # reconnect_enabled=True by default
    assert imp._retry is not None
    imp._retry.retry_interval_frames = 64

    imp.request_immediate_reconnect()

    assert imp._retry.frames_since_last_retry == imp._retry.retry_interval_frames


# ---------------------------------------------------------------------------
# _try_acquire()
# ---------------------------------------------------------------------------


def test_try_acquire_swallows_shm_buffer_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "acquire_slot", MagicMock(side_effect=OSError("buffer gone")))

    result, outcome = imp._try_acquire()

    assert result is None
    assert outcome is ImportOutcome.NO_FRAME


def test_try_acquire_closes_importer_on_shutdown_when_reconnect_disabled() -> None:
    imp = _make_importer_with_policy(reconnect_enabled=False, write_idx=1)
    conn = imp._conn
    conn.shm_handle.buf[conn.shutdown_offset] = 1

    result, outcome = imp._try_acquire()

    assert result is None
    assert outcome is ImportOutcome.SHUTDOWN
    assert imp._conn is None  # close() -> _release_connection_state() cleared it
    assert imp._initialized is False


def test_try_acquire_keeps_provisional_flag_when_metadata_still_absent() -> None:
    """SHM metadata block stays all-zero -- Format.from_shm() returns None, so the
    provisional flag must be left set for a retry on the next NEW_FRAME."""
    imp = make_connected_importer(write_idx=1, last_write_idx=0)
    imp._format_provisional = True

    result, outcome = imp._try_acquire()

    assert outcome is ImportOutcome.NEW_FRAME
    assert result is not None
    assert imp._format_provisional is True


def test_try_acquire_resolves_provisional_format_once_metadata_appears() -> None:
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", write_idx=1, last_write_idx=0)
    imp._format_provisional = True
    conn = imp._conn
    kind, bits, flags = DtypeCodec.encode("uint8")
    md = Metadata(
        width=4,
        height=4,
        num_comps=4,
        format_kind=kind,
        bits_per_comp=bits,
        flags=flags,
        data_size=4 * 4 * 4 * DtypeCodec.itemsize("uint8"),
    )
    md.pack_into(conn.shm_handle.buf, conn.layout)

    result, outcome = imp._try_acquire()

    assert outcome is ImportOutcome.NEW_FRAME
    assert result is not None
    assert imp._format_provisional is False
    assert imp._format.shape == (4, 4, 4)


# ---------------------------------------------------------------------------
# wait_for_doorbell()
# ---------------------------------------------------------------------------


def test_wait_for_doorbell_delegates_to_doorbell_wait_when_no_frame_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer(write_idx=1, last_write_idx=1)  # cur == last_write_idx -- no early return
    imp._conn.doorbell_handle = 0xFEED
    imp._policy = dataclasses.replace(imp._policy, doorbell=True)
    calls: list = []
    monkeypatch.setattr(_imp_mod._doorbell, "wait", lambda h, ms: calls.append((h, ms)) or True)

    result = imp.wait_for_doorbell(250.0)

    # The wait runs in 1 ms slices (a signal another consumer takes costs one slice); the
    # first slice is signaled here, so one call.
    assert result is True
    assert calls == [(0xFEED, 1)]


# ---------------------------------------------------------------------------
# get_frame() / get_frame_numpy() / get_frame_cupy() dispatch
# ---------------------------------------------------------------------------


def test_get_frame_raises_when_torch_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="torch is required"):
        imp.get_frame()


def test_get_frame_builds_backend_lazily_then_reuses_and_updates_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    # Pin "torch with CUDA" so the caching contract holds on CPU-only torch hosts too.
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_TORCH_CUDA", (_imp_mod.torch, True))
    imp = make_connected_importer(with_events=False, dev_ptr_style="mock")
    imp._torch = SimpleNamespace(tensors=[object()])
    assert imp._torch_backend is None

    result = imp.get_frame()

    assert imp._torch_backend is not None
    assert result.outcome is ImportOutcome.NEW_FRAME
    backend = imp._torch_backend

    imp.get_frame(stream=999)  # second call: reuse cached backend, update its stream

    assert imp._torch_backend is backend
    assert backend._stream == 999


def test_get_frame_numpy_raises_when_numpy_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "NUMPY_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="numpy is required"):
        imp.get_frame_numpy()


def test_get_frame_numpy_builds_backend_lazily() -> None:
    imp = make_connected_importer(dev_ptr_style="c_void_p")
    imp._conn.cuda = FakeCUDAAdapter()
    assert imp._numpy_backend is None

    result = imp.get_frame_numpy()

    assert imp._numpy_backend is not None
    assert result.outcome is ImportOutcome.NEW_FRAME
    if imp._numpy is not None:
        imp._numpy.close()


def test_get_frame_cupy_raises_when_cupy_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer()
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", False)

    with pytest.raises(RuntimeError, match="cupy is required"):
        imp.get_frame_cupy()


def test_get_frame_cupy_builds_backend_lazily_then_reuses_and_updates_stream() -> None:
    import cuda_link.importer as _imp_mod

    imp = make_connected_importer(with_events=False, dev_ptr_style="mock")
    imp._cupy = SimpleNamespace(arrays=[object()])
    mock_cp = MagicMock()

    with patch.object(_imp_mod, "cp", mock_cp), patch.object(_imp_mod, "CUPY_AVAILABLE", True):
        assert imp._cupy_backend is None

        result = imp.get_frame_cupy()

        assert imp._cupy_backend is not None
        assert result.outcome is ImportOutcome.NEW_FRAME
        backend = imp._cupy_backend

        imp.get_frame_cupy(stream=555)  # second call: reuse cached backend, update its stream

        assert imp._cupy_backend is backend
        assert backend._stream == 555


# ---------------------------------------------------------------------------
# _apply_format_change()
# ---------------------------------------------------------------------------


def test_apply_format_change_skips_numpy_close_when_numpy_already_none() -> None:
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", with_numpy=False)
    assert imp._numpy is None
    new_fmt = Format.from_overrides((8, 8, 4), "uint8")

    imp._apply_format_change(new_fmt)

    assert imp._format is new_fmt
    assert imp._numpy is None


def test_apply_format_change_rebuilds_torch_buffers_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", dev_ptr_style="c_void_p")
    mock_tensor = MagicMock()
    monkeypatch.setattr(torch, "as_tensor", lambda wrapper, device: mock_tensor)
    imp._torch = TorchBuffers.build(imp._conn, imp._format)
    old_torch = imp._torch
    new_fmt = Format.from_overrides((4, 4, 4), "int16")  # dtype differs -> layout_differs_from() True

    imp._apply_format_change(new_fmt)

    assert imp._format is new_fmt
    assert imp._torch is not None
    # TorchBuffers.build() always returns a fresh dataclass instance -- pin
    # identity against the pre-call object, not just non-None, so a bug that
    # skips the rebuild (leaving the stale pre-existing buffers in place)
    # is actually caught rather than passing vacuously.
    assert imp._torch is not old_torch


def test_apply_format_change_rebuilds_cupy_buffers_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """CuPy views wrap the connection's dev_ptrs and geometry just like the torch
    views -- after a format change (or a _reinitialize handle reopen) they must be
    rebuilt, not left pointing at unmapped memory."""
    old_cupy = MagicMock(name="old_cupy")
    new_cupy = MagicMock(name="new_cupy")
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", cupy=old_cupy)
    build = MagicMock(return_value=new_cupy)
    monkeypatch.setattr(CupyBuffers, "build", build)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_CUPY_CUDA", (_imp_mod.cp, True))  # pin the device probe
    new_fmt = Format.from_overrides((4, 4, 4), "int16")

    imp._apply_format_change(new_fmt)

    build.assert_called_once_with(imp._conn, new_fmt)
    assert imp._cupy is new_cupy


def test_apply_format_change_drops_cupy_buffers_for_unsupported_dtype(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """bfloat16 has no CuPy dtype: CupyBuffers.build raises ValueError, so the stale
    views are dropped (None) and the change is logged instead of propagating."""
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8", cupy=MagicMock(name="old_cupy"))
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_CUPY_CUDA", (_imp_mod.cp, True))  # pin the device probe
    new_fmt = Format.from_overrides((4, 4, 4), "bfloat16")

    with caplog.at_level(logging.WARNING, logger="cuda_link.importer"):
        imp._apply_format_change(new_fmt)

    assert imp._format is new_fmt
    assert imp._cupy is None
    assert any("CuPy views dropped" in r.getMessage() for r in caplog.records)


def test_apply_format_change_restores_cupy_after_unsupported_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """float32 -> bfloat16 drops the views; bfloat16 -> float32 must rebuild them,
    not leave get_frame_cupy() without views for the rest of the session."""
    imp = make_connected_importer(shape=(4, 4, 4), dtype="float32", cupy=MagicMock(name="old_cupy"))
    new_cupy = MagicMock(name="new_cupy")

    def build(conn, fmt):  # noqa: ANN001, ARG001
        if fmt.dtype_str == "bfloat16":
            raise ValueError("bfloat16 is not supported by the CuPy consumer")
        return new_cupy

    monkeypatch.setattr(CupyBuffers, "build", build)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_CUPY_CUDA", (_imp_mod.cp, True))  # pin the device probe

    imp._apply_format_change(Format.from_overrides((4, 4, 4), "bfloat16"))
    assert imp._cupy is None
    imp._apply_format_change(Format.from_overrides((4, 4, 4), "float32"))
    assert imp._cupy is new_cupy


def test_apply_format_change_leaves_cupy_none_when_cupy_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8")
    assert imp._cupy is None
    build = MagicMock()
    monkeypatch.setattr(CupyBuffers, "build", build)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", False)

    imp._apply_format_change(Format.from_overrides((8, 8, 4), "uint8"))

    build.assert_not_called()
    assert imp._cupy is None


# ---------------------------------------------------------------------------
# _reinitialize()
# ---------------------------------------------------------------------------


def test_reinitialize_falls_back_to_partial_cleanup_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    imp = make_connected_importer()
    monkeypatch.setattr(imp, "_open_ipc_slots", MagicMock(side_effect=RuntimeError("boom")))
    spy = MagicMock()
    monkeypatch.setattr(imp, "_partial_cleanup_for_reconnect", spy)

    imp._reinitialize()  # must not raise

    spy.assert_called_once_with()


def test_reinitialize_rearms_provisional_flag_when_metadata_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """A restarted producer that has not written metadata yet resolves provisionally:
    the old format is kept, and _try_acquire() must re-resolve on the next NEW_FRAME."""
    import dataclasses

    imp = make_connected_importer(shape=(4, 4, 4), dtype="uint8")
    imp._spec = dataclasses.replace(imp._spec, shape=None, dtype=None)  # auto-detect
    imp._format_provisional = False
    old_fmt = imp._format
    conn = imp._conn
    monkeypatch.setattr(imp, "_open_ipc_slots", lambda *_a: conn)
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", False)

    imp._reinitialize()

    assert imp._conn is conn
    assert imp._format is old_fmt
    assert imp._format_provisional is True


# ---------------------------------------------------------------------------
# Log severity on the reconnect path
# ---------------------------------------------------------------------------


def _make_unconnected_importer(shm_name: str) -> Importer:
    """Fresh Importer (never connected) pointing at a segment that does not exist."""
    spec = ImportSpec(shm_name=shm_name, device=0, timeout_ms=1000.0)
    policy = ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        reconnect_enabled=True,
        wait_backend="python",
    )
    return Importer(spec, policy, FakeCUDAAdapter())


def test_retry_driver_logs_missing_shm_below_error(caplog: pytest.LogCaptureFixture) -> None:
    """While the retry driver is polling for a producer, a missing segment is the
    expected state for a few frames -- it must not paint ERROR lines. The
    "not found" message still surfaces at DEBUG so the attempt stays traceable."""
    import uuid

    imp = _make_unconnected_importer(f"cl_missing_{uuid.uuid4().hex[:8]}")
    imp.request_immediate_reconnect()

    with caplog.at_level(logging.DEBUG, logger="cuda_link.importer"):
        for _ in range(40):  # backoff 1,2,4,8,16 frames -> 5 attempts within 31 frames
            imp._drive_retry()

    assert imp._retry.connect_attempts == 5
    records = [r for r in caplog.records if r.name == "cuda_link.importer"]
    assert [r for r in records if r.levelno >= logging.ERROR] == []
    not_found = [r for r in records if "not found" in r.getMessage()]
    assert not_found and all(r.levelno == logging.DEBUG for r in not_found)


def test_first_connect_still_logs_missing_shm_at_error(caplog: pytest.LogCaptureFixture) -> None:
    """An explicit Importer.open() against a missing producer (reconnect disabled)
    is a real error and keeps the ERROR line -- only the silent retry path is
    downgraded."""
    import uuid

    spec = ImportSpec(shm_name=f"cl_missing_{uuid.uuid4().hex[:8]}", device=0, timeout_ms=1000.0)
    policy = ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        reconnect_enabled=False,
        wait_backend="python",
    )

    with caplog.at_level(logging.DEBUG, logger="cuda_link.importer"), pytest.raises(FileNotFoundError):
        Importer.open(spec, policy=policy, cuda=FakeCUDAAdapter())

    errors = [r for r in caplog.records if r.name == "cuda_link.importer" and r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "not found" in errors[0].getMessage()
