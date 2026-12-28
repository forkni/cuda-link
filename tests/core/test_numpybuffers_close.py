"""
Tests for NumpyBuffers.close() — verifying the UAF guard (item 5 of ctypes sweep).

Background
----------
NumpyBuffers.buffer aliases CUDA-pinned host memory owned by its _HostBuffer.  After
close() frees that allocation via cuda.free_host(), any subsequent read of buffer
would silently touch freed GPU memory (use-after-free).  The guard

    self.buffer = None   # importer.py, NumpyBuffers.close()

makes such accesses fail loudly (AttributeError) instead.

These tests are GPU-free: NumpyBuffers is constructed directly (no build() call),
with a MagicMock cuda adapter and a real small numpy array as the buffer.
"""

from __future__ import annotations

import ctypes
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from cuda_link.importer import NumpyBuffers, _HostBuffer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_UINT8 = np.dtype("uint8")  # module-level singleton avoids B008 in defaults


def _make_fmt(shape=(4, 4, 4), dtype=_UINT8):
    """Minimal Format-like namespace for needs_rebuild comparisons."""
    return types.SimpleNamespace(shape=shape, numpy_dtype=dtype)


def _make_nb(
    *,
    pinned_ptr=None,
    buffer_shape=(4, 4, 4),
    buffer_dtype=_UINT8,
    host_registered_arr=None,
    primary_stream=None,
    d2h_streams=None,
    num_streams=1,
    chunk_plan=None,
) -> NumpyBuffers:
    """Build a NumpyBuffers with a MagicMock cuda adapter and real numpy buffer."""
    _buf = np.zeros(buffer_shape, dtype=buffer_dtype)
    cuda = MagicMock()
    return NumpyBuffers(
        cuda=cuda,
        fmt=_make_fmt(shape=buffer_shape, dtype=buffer_dtype),
        front=_HostBuffer(
            cuda,
            _buf if host_registered_arr is None else host_registered_arr,
            pinned_ptr=pinned_ptr,
            registered=host_registered_arr is not None,
        ),
        buffer=_buf,
        pinned_memory_available=(pinned_ptr is not None),
        primary_stream=primary_stream if primary_stream is not None else MagicMock(),
        d2h_streams=d2h_streams if d2h_streams is not None else [MagicMock()],
        num_streams=num_streams,
        chunk_plan=chunk_plan if chunk_plan is not None else [],
        buffer_ptr=ctypes.c_void_p(_buf.ctypes.data),
    )


# ---------------------------------------------------------------------------
# Test 1: pinned path — buffer and ptr are cleared, streams are destroyed
# ---------------------------------------------------------------------------


def test_close_nulls_buffer_and_ptr_on_pinned_path() -> None:
    """close() on the pinned path must null buffer (UAF guard) and pinned_ptr."""
    extra_stream = MagicMock()
    primary = MagicMock()
    sentinel_ptr = MagicMock()  # non-None pinned_ptr triggers the UAF guard branch

    nb = _make_nb(
        pinned_ptr=sentinel_ptr,
        primary_stream=primary,
        d2h_streams=[primary, extra_stream],  # index 0 skipped; index 1 destroyed
        num_streams=2,
    )
    original_buffer = nb.buffer
    assert original_buffer is not None

    nb.close()

    # Core UAF guard assertions
    assert nb.buffer is None, "buffer must be nulled after freeing pinned allocation"
    assert nb.buffer_ptr is None, "buffer_ptr must be cleared alongside buffer (stale pointer guard)"
    assert nb.front.pinned_ptr is None, "pinned_ptr must be cleared after free_host"

    # free_host called with the original ptr
    nb.cuda.free_host.assert_called_once_with(sentinel_ptr)

    # Streams torn down correctly
    assert nb.d2h_streams == [], "d2h_streams must be cleared"
    assert nb.primary_stream is None, "primary_stream must be cleared"

    # destroy_stream: once for extra_stream (index 1), once for primary
    assert nb.cuda.destroy_stream.call_count == 2
    nb.cuda.destroy_stream.assert_any_call(extra_stream)
    nb.cuda.destroy_stream.assert_any_call(primary)


# ---------------------------------------------------------------------------
# Test 2: needs_rebuild raises AttributeError after close (the "fails loudly" proof)
# ---------------------------------------------------------------------------


def test_needs_rebuild_raises_after_close() -> None:
    """needs_rebuild() after close() (pinned path) raises AttributeError.

    This is the core proof that the UAF guard works: instead of silently
    reading self.buffer.shape on freed memory, callers get AttributeError.
    """
    fmt = _make_fmt(shape=(4, 4, 4))
    nb = _make_nb(pinned_ptr=MagicMock())

    nb.close()

    # buffer is now None; .shape access raises AttributeError
    with pytest.raises(AttributeError):
        nb.needs_rebuild(fmt)


# ---------------------------------------------------------------------------
# Test 3: pageable fallback — buffer is NOT cleared (not a pinned alias)
# ---------------------------------------------------------------------------


def test_close_pageable_keeps_buffer() -> None:
    """close() with pinned_ptr=None (pageable fallback) must NOT null buffer.

    Pageable buffers are owned by Python (np.empty), not by CUDA pinned memory.
    Clearing them would be an over-broad future regression; this test guards it.
    """
    nb = _make_nb(pinned_ptr=None)  # pageable path
    original_buffer = nb.buffer

    nb.close()

    assert nb.buffer is original_buffer, "buffer must NOT be cleared on the pageable path (no UAF risk there)"
    # free_host must NOT have been called
    nb.cuda.free_host.assert_not_called()


# ---------------------------------------------------------------------------
# Test 4: idempotency — calling close() twice must not raise
# ---------------------------------------------------------------------------


def test_close_is_idempotent() -> None:
    """close() is safe to call multiple times (all branches are None-guarded)."""
    mock_ptr = MagicMock()
    nb = _make_nb(pinned_ptr=mock_ptr)

    nb.close()  # first call — frees everything
    nb.close()  # second call — all fields are None / lists are empty; must not raise

    assert nb.front.pinned_ptr is None
    assert nb.buffer is None
    assert nb.buffer_ptr is None
    nb.cuda.free_host.assert_called_once_with(mock_ptr)


# ---------------------------------------------------------------------------
# Test 5: registered path — host_unregister is called
# ---------------------------------------------------------------------------


def test_close_unregisters_host_array() -> None:
    """close() on the registered path calls host_unregister once."""
    # Use a real numpy array so .ctypes.data returns a valid integer address
    host_arr = np.zeros((4, 4, 4), dtype=np.uint8)
    expected_addr = host_arr.ctypes.data

    nb = _make_nb(
        pinned_ptr=None,  # no pinned alloc; buffer stays alive
        host_registered_arr=host_arr,
    )

    nb.close()

    nb.cuda.host_unregister.assert_called_once_with(expected_addr)
    assert nb.front.registered is False, "registered must be cleared after unregister"


# ---------------------------------------------------------------------------
# P5: pipelined D2H back-buffer cleanup
# ---------------------------------------------------------------------------


def test_close_frees_back_pinned_ptr() -> None:
    """close() frees the pinned back buffer and nulls back_buffer/back_buffer_ptr."""
    back_sentinel_ptr = MagicMock()
    back_buf = np.zeros((4, 4, 4), dtype=np.uint8)

    nb = _make_nb(pinned_ptr=None)
    nb.back_buffer = back_buf
    nb.back = _HostBuffer(nb.cuda, back_buf, pinned_ptr=back_sentinel_ptr, is_back=True)
    nb.back_buffer_ptr = ctypes.c_void_p(back_buf.ctypes.data)
    nb.pipelined = True
    nb.priming = False

    nb.close()

    nb.cuda.free_host.assert_called_once_with(back_sentinel_ptr)
    assert nb.back.pinned_ptr is None
    assert nb.back_buffer is None
    assert nb.back_buffer_ptr is None


def test_close_unregisters_back_host_array() -> None:
    """close() on the host_registered back-buffer path calls host_unregister."""
    back_arr = np.zeros((4, 4, 4), dtype=np.uint8)
    expected_addr = back_arr.ctypes.data

    nb = _make_nb(pinned_ptr=None)
    nb.back_buffer = back_arr
    nb.back = _HostBuffer(nb.cuda, back_arr, registered=True, is_back=True)
    nb.back_buffer_ptr = ctypes.c_void_p(expected_addr)
    nb.pipelined = True

    nb.close()

    nb.cuda.host_unregister.assert_called_once_with(expected_addr)
    assert nb.back.registered is False
    assert nb.back_buffer is None
    assert nb.back_buffer_ptr is None


def test_close_idempotent_with_pipelined_back_buffer() -> None:
    """close() is idempotent also with a pinned back buffer."""
    mock_pinned = MagicMock()
    mock_back_pinned = MagicMock()
    nb = _make_nb(pinned_ptr=mock_pinned)
    nb.back_buffer = np.zeros((4, 4, 4), dtype=np.uint8)
    nb.back = _HostBuffer(nb.cuda, nb.back_buffer, pinned_ptr=mock_back_pinned, is_back=True)
    nb.back_buffer_ptr = ctypes.c_void_p(nb.back_buffer.ctypes.data)
    nb.pipelined = True

    nb.close()
    nb.close()  # second call must not raise

    assert nb.front.pinned_ptr is None
    assert nb.back.pinned_ptr is None
    assert nb.back_buffer is None
    assert nb.back_buffer_ptr is None
    assert nb.cuda.free_host.call_count == 2
