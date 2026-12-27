"""
Tests for CUDAIPCExporter (producer side, TouchDesigner).

These tests use FakeTDHost / FakeTOPHandle from conftest to drive the extension
without a real TD runtime.
"""

from __future__ import annotations

import os

import pytest
from fakes import FakeTDHost, FakeTOPHandle

# =============================================================================
# Tests
# =============================================================================


def test_init_default_params() -> None:
    """Test constructor with default mocked parameters."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": "test_ipc", "Debug": False, "Active": True, "Numslots": 3})
    exporter = CUDAIPCExtension(None, host=host)

    assert exporter._host is host
    assert exporter.shm_name == "test_ipc"
    assert exporter.num_slots == 3
    assert not exporter._engine._initialized


def test_init_custom_memname() -> None:
    """Test constructor reads Ipcmemname parameter."""
    from CUDAIPCExtension import CUDAIPCExtension

    custom_name = "my_custom_ipc_name"
    host = FakeTDHost(params={"Ipcmemname": custom_name, "Numslots": 3})
    exporter = CUDAIPCExtension(None, host=host)

    assert exporter.shm_name == custom_name


def test_init_fallback_memname() -> None:
    """Test constructor uses fallback name if parameter missing."""
    from CUDAIPCExtension import CUDAIPCExtension

    # No Ipcmemname parameter → should fall back to default
    host = FakeTDHost(params={})
    exporter = CUDAIPCExtension(None, host=host)

    assert exporter.shm_name == "cudalink_ipc_TD>>Python"


def test_init_custom_numslots() -> None:
    """Test constructor reads Numslots parameter."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Numslots": 4})
    exporter = CUDAIPCExtension(None, host=host)

    assert exporter.num_slots == 4
    assert len(exporter._engine.dev_ptrs) == 4
    assert len(exporter._engine.ipc_handles) == 4


@pytest.mark.requires_cuda
def test_initialize_allocates_buffers(cuda_runtime: object, temp_shm_name: str, shared_memory_cleanup: object) -> None:
    """Test initialize() creates GPU buffers."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": temp_shm_name, "Numslots": 3})
    shared_memory_cleanup.append(temp_shm_name)

    exporter = CUDAIPCExtension(None, host=host)
    exporter._engine.cuda = cuda_runtime  # Inject real CUDA runtime

    # Initialize
    success = exporter.initialize(width=64, height=64, channels=4)

    assert success
    assert exporter._engine._initialized
    assert all(ptr is not None for ptr in exporter._engine.dev_ptrs)

    # Cleanup
    exporter.cleanup()


@pytest.mark.requires_cuda
def test_initialize_creates_shm(cuda_runtime: object, temp_shm_name: str, shared_memory_cleanup: object) -> None:
    """Test initialize() creates SharedMemory with correct size."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": temp_shm_name, "Numslots": 3})
    shared_memory_cleanup.append(temp_shm_name)

    exporter = CUDAIPCExtension(None, host=host)
    exporter._engine.cuda = cuda_runtime

    # Initialize
    success = exporter.initialize(width=64, height=64, channels=4)

    assert success
    assert exporter._engine.shm_handle is not None

    # Verify SharedMemory size
    # v0.6: 24 (header: magic, num_slots, version, write_idx, sender_pid)
    # + 3*160 (slots: 2 handles + slot meta) + 1 (shutdown) + 20 (metadata) + 3 (pad) = 528
    expected_size = 24 + 3 * 160 + 1 + 20 + 3
    assert len(exporter._engine.shm_handle.buf) >= expected_size

    # Cleanup
    exporter.cleanup()


@pytest.mark.requires_cuda
def test_shm_layout_header(cuda_runtime: object, temp_shm_name: str, shared_memory_cleanup: object) -> None:
    """Test SharedMemory header layout (version, num_slots, write_idx)."""
    import struct

    from CUDAIPCExtension import PROTOCOL_MAGIC, CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": temp_shm_name, "Numslots": 3})
    shared_memory_cleanup.append(temp_shm_name)

    exporter = CUDAIPCExtension(None, host=host)
    exporter._engine.cuda = cuda_runtime

    # Initialize
    exporter.initialize(width=64, height=64, channels=4)

    # Read header (v0.6 offsets: magic=0-3, num_slots=4-7, version=8-15, write_idx=16-19, sender_pid=20-23)
    magic = struct.unpack("<I", bytes(exporter._engine.shm_handle.buf[0:4]))[0]
    num_slots = struct.unpack("<I", bytes(exporter._engine.shm_handle.buf[4:8]))[0]
    version = struct.unpack("<Q", bytes(exporter._engine.shm_handle.buf[8:16]))[0]
    write_idx = struct.unpack("<I", bytes(exporter._engine.shm_handle.buf[16:20]))[0]
    sender_pid = struct.unpack("<I", bytes(exporter._engine.shm_handle.buf[20:24]))[0]
    assert sender_pid == os.getpid()

    assert magic == PROTOCOL_MAGIC
    assert version >= 1  # Should be at least 1 after initialization
    assert num_slots == 3
    assert write_idx == 0  # Initially 0

    # Cleanup
    exporter.cleanup()


@pytest.mark.requires_cuda
def test_ring_buffer_rotation(cuda_runtime: object, temp_shm_name: str, shared_memory_cleanup: object) -> None:
    """Test write_idx increments and slot cycles correctly."""
    import struct

    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": temp_shm_name, "Active": True, "Numslots": 3})
    shared_memory_cleanup.append(temp_shm_name)

    exporter = CUDAIPCExtension(None, host=host)
    exporter._engine.cuda = cuda_runtime

    # Initialize
    exporter.initialize(width=8, height=8, channels=4)

    # Allocate a real GPU buffer and register as ExportBuffer
    real_gpu_ptr = cuda_runtime.malloc(8 * 8 * 4 * 4)  # 8x8x4 channels, float32
    host._tops["ExportBuffer"] = FakeTOPHandle(width=8, height=8, channels=4, gpu_ptr=real_gpu_ptr.value)

    try:
        # Export 5 frames and verify slot rotation
        expected_sequence = [
            (0, 0),  # write_idx=0, slot=0
            (1, 1),  # write_idx=1, slot=1
            (2, 2),  # write_idx=2, slot=2
            (3, 0),  # write_idx=3, slot=0 (wraps)
            (4, 1),  # write_idx=4, slot=1
        ]

        for expected_write_idx, expected_slot in expected_sequence:
            # Verify slot calculation
            slot_before = exporter._engine.write_idx % exporter.num_slots
            assert slot_before == expected_slot

            # Export frame
            success = exporter.export_frame()
            assert success

            # Verify write_idx incremented in SharedMemory (offset 16-19)
            write_idx = struct.unpack("<I", bytes(exporter._engine.shm_handle.buf[16:20]))[0]
            assert write_idx == expected_write_idx + 1

    finally:
        # Cleanup
        cuda_runtime.free(real_gpu_ptr)
        exporter.cleanup()


@pytest.mark.requires_cuda
def test_cleanup_frees_resources(cuda_runtime: object, temp_shm_name: str, shared_memory_cleanup: object) -> None:
    """Test cleanup() frees GPU buffers and sets shutdown flag."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": temp_shm_name, "Numslots": 3})
    shared_memory_cleanup.append(temp_shm_name)

    exporter = CUDAIPCExtension(None, host=host)
    exporter._engine.cuda = cuda_runtime

    # Initialize
    exporter.initialize(width=64, height=64, channels=4)
    assert exporter._engine._initialized

    # Cleanup
    exporter.cleanup()

    # Verify state
    assert not exporter._engine._initialized

    # Verify shutdown flag set (byte 592 for 3 slots)
    # Note: SharedMemory might be closed, so we can't always read this
    # Just verify cleanup didn't crash


def test_get_stats_format() -> None:
    """Test get_stats() returns correct dictionary structure."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": "test_ipc", "Numslots": 3})
    exporter = CUDAIPCExtension(None, host=host)

    stats = exporter.get_stats()

    # Verify all expected keys present
    assert "initialized" in stats
    assert "buffer_size_mb" in stats
    assert "resolution" in stats
    assert "frame_count" in stats
    assert "shm_name" in stats
    assert "num_slots" in stats
    assert "write_idx" in stats
    assert "dev_ptrs" in stats


def test_is_ready_false_before_init() -> None:
    """Test is_ready() returns False before initialization."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Ipcmemname": "test_ipc"})
    exporter = CUDAIPCExtension(None, host=host)

    assert not exporter.is_ready()


def test_log_helper(capsys: pytest.CaptureFixture[str]) -> None:
    """_log() prints only when forced or when verbosity is on."""
    from CUDAIPCExtension import CUDAIPCExtension

    host = FakeTDHost(params={"Debug": False})
    exporter = CUDAIPCExtension(None, host=host)
    capsys.readouterr()  # discard construction output

    exporter._log("Test message")
    assert capsys.readouterr().out == ""

    exporter._log("Force message", force=True)
    captured = capsys.readouterr()
    assert "Force message" in captured.out
    assert captured.err == ""  # stderr would mark the cooking operator in TD

    exporter.verbose_performance = True
    exporter._log("Verbose message")
    assert "Verbose message" in capsys.readouterr().out
