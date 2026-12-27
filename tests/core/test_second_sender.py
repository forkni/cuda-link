"""
A second sender on a SharedMemory name that a running sender holds is refused.

Before, Exporter.open() attached to the existing segment and wrote its own header and IPC
handles over the first sender's, with no error on either side.

Here: what the segment says, and two senders of one process. test_sender_admission.py has the
whole rule, with senders of other processes.

All tests use FakeCUDAAdapter — no GPU required.
"""

from __future__ import annotations

import gc
import os
import uuid
from multiprocessing.shared_memory import SharedMemory

import pytest

from cuda_link import ExportPolicy, FrameSpec
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.cuda_runtime_types import CudaIpcError, SenderConflictError
from cuda_link.exporter import _OPEN_EXPORTERS, Exporter, sender_conflict
from cuda_link.shm_protocol import (
    MAGIC_OFFSET,
    NUM_SLOTS_OFFSET,
    SHM_HEADER_SIZE,
    SHMLayout,
    read_sender_pid,
    running_sender_pid,
    set_shutdown,
)


def _spec(*, num_slots: int = 2) -> FrameSpec:
    return FrameSpec(
        shm_name=f"test_second_sender_{uuid.uuid4().hex[:8]}",
        height=4,
        width=4,
        channels=4,
        dtype="uint8",
        num_slots=num_slots,
        device=0,
    )


def _open(spec: FrameSpec, cuda: FakeCUDAAdapter | None = None) -> Exporter:
    return Exporter.open(spec, policy=ExportPolicy.for_testing(), cuda=cuda or FakeCUDAAdapter(device=0))


# ---------------------------------------------------------------------------
# running_sender_pid: what the segment says
# ---------------------------------------------------------------------------


def _image(*, sender_pid: int = 4242, num_slots: int = 2) -> bytearray:
    return SHMLayout(num_slots).build_buffer(sender_pid=sender_pid)


def test_running_sender_pid_reads_the_pid_of_a_publishing_sender() -> None:
    assert running_sender_pid(memoryview(_image(sender_pid=4242))) == 4242


def test_running_sender_pid_is_zero_after_the_sender_set_the_shutdown_flag() -> None:
    image = _image()
    set_shutdown(memoryview(image), SHMLayout(2))

    assert running_sender_pid(memoryview(image)) == 0


def test_running_sender_pid_is_zero_when_the_segment_names_no_sender() -> None:
    assert running_sender_pid(memoryview(_image(sender_pid=0))) == 0


def test_running_sender_pid_is_zero_for_another_protocol() -> None:
    image = _image()
    image[MAGIC_OFFSET] ^= 0xFF

    assert running_sender_pid(memoryview(image)) == 0


@pytest.mark.parametrize("num_slots", [0, 0xFFFF], ids=["zero-slots", "too-many-slots"])
def test_running_sender_pid_is_zero_for_an_invalid_slot_count(num_slots: int) -> None:
    image = _image()
    image[NUM_SLOTS_OFFSET : NUM_SLOTS_OFFSET + 4] = num_slots.to_bytes(4, "little")

    assert running_sender_pid(memoryview(image)) == 0


@pytest.mark.parametrize(
    "size",
    [0, SHM_HEADER_SIZE - 1, SHMLayout(2).shutdown_offset],
    ids=["empty", "short-header", "no-shutdown-flag"],
)
def test_running_sender_pid_is_zero_for_a_segment_too_short_to_read(size: int) -> None:
    assert running_sender_pid(memoryview(_image())[:size]) == 0


def test_running_sender_pid_reads_a_segment_that_ends_at_the_shutdown_flag() -> None:
    size = SHMLayout(2).shutdown_offset + 1

    assert running_sender_pid(memoryview(_image(sender_pid=7))[:size]) == 7


# ---------------------------------------------------------------------------
# Exporter.open: two senders of one process
# ---------------------------------------------------------------------------


def test_a_second_sender_of_this_process_is_refused_before_any_gpu_allocation() -> None:
    spec = _spec()
    first = _open(spec)
    second_cuda = FakeCUDAAdapter(device=0)
    try:
        with pytest.raises(SenderConflictError, match="already has a sender in this process"):
            _open(spec, second_cuda)

        assert second_cuda.allocations == {}
        assert read_sender_pid(first.shm_handle.buf) == os.getpid()  # the first sender's header is intact
        assert first._initialized
    finally:
        first.close()


def test_the_conflict_is_a_cuda_ipc_error() -> None:
    """Callers that catch CudaIpcError or RuntimeError keep working."""
    assert issubclass(SenderConflictError, CudaIpcError)
    assert issubclass(SenderConflictError, RuntimeError)


def test_the_name_is_free_again_after_the_first_sender_closes() -> None:
    spec = _spec()
    _open(spec).close()

    second = _open(spec)
    try:
        assert spec.shm_name in _OPEN_EXPORTERS
    finally:
        second.close()
    assert spec.shm_name not in _OPEN_EXPORTERS


def test_a_sender_on_another_name_is_not_affected() -> None:
    first, second = _open(_spec()), _open(_spec())
    try:
        assert first._initialized
        assert second._initialized
    finally:
        first.close()
        second.close()


def test_a_sender_dropped_without_close_does_not_block_the_name() -> None:
    """The record of open senders is weak. The segment still names this process as its
    sender with the shutdown flag clear, and that alone is not a conflict."""
    spec = _spec()
    dropped = _open(spec)
    keep_segment = SharedMemory(name=spec.shm_name)  # a receiver that still holds it
    try:
        del dropped
        gc.collect()

        second = _open(spec)
        try:
            assert spec.shm_name in _OPEN_EXPORTERS
        finally:
            second.close()
    finally:
        keep_segment.close()


def test_a_sender_that_failed_to_open_does_not_block_the_name() -> None:
    spec = _spec()
    failing = FakeCUDAAdapter(device=1)  # device mismatch: open() raises
    with pytest.raises(CudaIpcError, match="Device mismatch"):
        _open(spec, failing)
    assert spec.shm_name not in _OPEN_EXPORTERS

    second = _open(spec)
    try:
        assert second._initialized
    finally:
        second.close()


# ---------------------------------------------------------------------------
# sender_conflict: the same answer, without an Exporter
# ---------------------------------------------------------------------------


def test_sender_conflict_is_none_for_a_free_name_and_creates_nothing() -> None:
    spec = _spec()

    assert sender_conflict(spec.shm_name) is None

    with pytest.raises(FileNotFoundError):
        SharedMemory(name=spec.shm_name)


def test_sender_conflict_gives_the_text_of_the_error_that_open_raises() -> None:
    spec = _spec()
    first = _open(spec)
    try:
        with pytest.raises(SenderConflictError) as refused:
            _open(spec)
        assert sender_conflict(spec.shm_name) == str(refused.value)
    finally:
        first.close()

    assert sender_conflict(spec.shm_name) is None
