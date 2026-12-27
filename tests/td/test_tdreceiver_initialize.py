"""
The connect of the .tox Receiver: ``TDReceiverEngine.initialize_receiver()``.

test_receiver_rules.py holds the rules that it shares with the Importer. Here is the work for
TouchDesigner: the Textport text of each reason, the stream, the ``Numslots`` par, the
CUDAMemoryShape, the float16 buffer and the Status text.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterator

import pytest
from fakes.receiver_rig import FIRST_PID, ToxRig, patch_segment, tox_rig

from cuda_link.shm_protocol import (
    FLAGS_MONO_ALPHA,
    MAGIC_OFFSET,
    METADATA_SIZE,
    NUM_SLOTS_OFFSET,
    PROTOCOL_MAGIC_V05,
    SAME_PROCESS_MESSAGE,
    SHMLayout,
)

np = pytest.importorskip("numpy")


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


# ---------------------------------------------------------------------------
# A connect that works
# ---------------------------------------------------------------------------


def test_a_connect_opens_each_slot_and_says_so(rig: ToxRig) -> None:
    rig.sender.start(shape=(4, 8, 4), commit=False)
    rig.sender.clear_event_handle(1)
    rig.sender.commit()

    assert rig.engine.initialize_receiver() is True

    assert rig.engine.is_ready() is True
    assert rig.engine.shm_handle is not None
    assert [ptr.value for ptr in rig.engine.dev_ptrs] == list(rig.cuda.opened_mem_handles)
    assert rig.cuda.calls == [("open", 0x10), ("open", 0x11)]
    assert rig.cuda.open_events == 1  # the second slot has none
    assert rig.engine.write_idx == 0
    assert rig.logged("Receiver initialized: 2 slots, 8x4x4")


def test_a_second_connect_does_nothing(rig: ToxRig) -> None:
    rig.connect()
    calls = list(rig.cuda.calls)

    assert rig.engine.initialize_receiver() is True

    assert rig.cuda.calls == calls
    assert rig.cuda.streams_created == 1


def test_the_slot_count_of_the_sender_shows_in_the_par(rig: ToxRig) -> None:
    rig.connect()

    assert rig.host.param_writes == [("Numslots", 2)]
    assert rig.host.enable_writes == []  # the extension owns the enable rule


def test_ten_slots_is_the_most(monkeypatch: pytest.MonkeyPatch) -> None:
    for rig in tox_rig(monkeypatch, num_slots=10):
        rig.connect()
        assert len(rig.engine.dev_ptrs) == 10


@pytest.mark.parametrize(
    ("start", "shape_dtype"),
    [
        pytest.param({"dtype": "float32", "shape": (16, 32, 4)}, np.float32, id="rgba32float"),
        pytest.param({"dtype": "float32", "shape": (16, 32, 2), "flags": FLAGS_MONO_ALPHA}, np.float32, id="ma32float"),
        pytest.param({"dtype": "uint8", "shape": (16, 32, 4)}, np.uint8, id="rgba8fixed"),
        pytest.param({"dtype": "uint16", "shape": (16, 32, 1)}, np.uint16, id="r16fixed"),
        # copyCUDAMemory() takes no float16: the engine converts to float32 before the copy.
        pytest.param({"dtype": "float16", "shape": (16, 32, 4)}, np.float32, id="rgba16float"),
    ],
)
def test_the_cuda_shape_follows_the_metadata(rig: ToxRig, start: dict, shape_dtype: type) -> None:
    rig.connect(**start)

    (shape,) = rig.host.cuda_shapes
    assert (shape.width, shape.height, shape.numComps) == (32, 16, start["shape"][2])
    assert shape.dataType is shape_dtype
    # Always both: the TOP keeps the format of the stream before this one.
    assert rig.engine.consume_pending_resolution() == (32, 16)
    assert rig.engine.consume_pending_format() is not None


def test_a_float16_sender_without_gpu_memory_to_convert(rig: ToxRig) -> None:
    """There is no CPU path to fall back to: the connect fails, and a later one tries again."""
    rig.cuda.fail_on_malloc_count = 1
    rig.sender.start(dtype="float16")

    assert rig.engine.initialize_receiver() is False

    assert rig.logged("Receiver initialization failed")
    assert rig.cuda.open_slots == 0

    rig.cuda.fail_on_malloc_count = None
    assert rig.engine.initialize_receiver() is True


def test_a_float16_sender_without_the_kernel(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The connect finds it, not each frame."""

    def fail(stream: object) -> None:  # noqa: ARG001
        raise RuntimeError("no kernel")

    monkeypatch.setattr(rig.cuda, "load_float16_kernel", fail)
    rig.sender.start(dtype="float16")

    assert rig.engine.initialize_receiver() is False

    assert rig.logged("Receiver initialization failed: no kernel")
    assert rig.cuda.allocations == {}
    rig.assert_nothing_open()


def test_without_a_cuda_port_the_engine_wraps_the_process_wide_runtime(
    rig: ToxRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import TDReceiver

    monkeypatch.setattr(TDReceiver, "get_cuda_runtime", lambda device: f"runtime {device}")
    monkeypatch.setattr(TDReceiver, "CTypesCUDAAdapter", lambda runtime: (rig.logs.append(runtime), rig.cuda)[1])
    rig.engine.cuda = None

    rig.connect()

    assert rig.logged("runtime 0")
    assert rig.engine.cuda is rig.cuda


def test_a_cleanup_clears_the_status(rig: ToxRig) -> None:
    """The Status text is the format of the stream: it must not stay after the stream ends."""
    rig.connect()
    assert ("clear", None) not in rig.host.status_calls

    rig.engine.cleanup()

    assert rig.host.status_calls[-1] == ("clear", None)


# ---------------------------------------------------------------------------
# A connect that fails: the text in the Textport, and nothing stays open
# ---------------------------------------------------------------------------


def test_no_segment(rig: ToxRig) -> None:
    assert rig.engine.initialize_receiver() is False

    assert rig.logged(f"SharedMemory '{rig.sender.name}' not found")
    rig.assert_nothing_open()


def _write_u32(offset: int, value: int) -> object:
    return lambda rig: struct.pack_into("<I", rig.sender.buf, offset, value)


@pytest.mark.parametrize(
    ("start", "spoil", "text"),
    [
        pytest.param({}, _write_u32(MAGIC_OFFSET, 0xDEADBEEF), "0xDEADBEEF", id="foreign-magic"),
        pytest.param(
            {},
            _write_u32(MAGIC_OFFSET, PROTOCOL_MAGIC_V05),
            "sender uses protocol v0.5 (cuda-link 1.x); this receiver needs v0.6",
            id="v05-sender",
        ),
        pytest.param({}, _write_u32(NUM_SLOTS_OFFSET, 0), "Invalid num_slots", id="no-slots"),
        pytest.param({}, _write_u32(NUM_SLOTS_OFFSET, 11), "Invalid num_slots", id="too-many-slots"),
        pytest.param({"commit": False}, None, "Sender has not published yet", id="version-0"),
        pytest.param({}, lambda rig: rig.sender.shut_down(), "Shutdown flag is set", id="shutdown-flag"),
        pytest.param(
            {}, lambda rig: rig.processes.dead.add(FIRST_PID), f"Sender process {FIRST_PID} has ended", id="dead-sender"
        ),
        pytest.param({"shape": (4, 0, 4)}, None, "sender may not have written frame yet", id="no-width"),
        pytest.param({"shape": (0, 8, 4)}, None, "sender may not have written frame yet", id="no-height"),
        pytest.param({"data_size": 4 * 8 * 4 - 1}, None, "size invariant failed", id="size-too-small"),
        pytest.param({"data_size": 4 * 8 * 4 + 1}, None, "size invariant failed", id="size-too-large"),
        pytest.param(
            {},
            lambda rig: rig.sender.clear_mem_handle(0),
            "Slot 0: IPC mem handle is all zeros",
            id="slot-0-not-written",
        ),
        pytest.param(
            {},
            lambda rig: rig.sender.clear_mem_handle(1),
            "Slot 1: IPC mem handle is all zeros",
            id="slot-1-not-written",
        ),
        pytest.param(
            {},
            lambda rig: setattr(rig.cuda, "fail_mem_open_at", 2),
            "Slot 1: cudaIpcOpenMemHandle failed: injected memory open failure",
            id="memory-open",
        ),
        pytest.param(
            {},
            lambda rig: setattr(rig.cuda, "fail_event_open_at", 2),
            "Slot 1: failed to open IPC event: injected event open failure",
            id="event-open",
        ),
        pytest.param(
            {},
            lambda rig: setattr(rig.cuda, "fail_on_stream_create", True),
            "Receiver initialization failed: injected stream create failure",
            id="stream-create",
        ),
    ],
)
def test_the_reason_of_a_failed_connect(rig: ToxRig, start: dict, spoil: object, text: str) -> None:
    rig.sender.start(**start)
    if spoil is not None:
        spoil(rig)

    assert rig.engine.initialize_receiver() is False

    assert rig.logged(text), rig.logs
    assert rig.host.cuda_shapes == []
    rig.assert_nothing_open()


@pytest.mark.same_process_check
def test_a_sender_in_this_process(rig: ToxRig) -> None:
    rig.sender.start(os.getpid())

    assert rig.engine.initialize_receiver() is False

    assert SAME_PROCESS_MESSAGE in rig.logs
    rig.assert_nothing_open()


@pytest.mark.parametrize(
    ("size", "text"),
    [(2, "Cannot read protocol magic"), (SHMLayout(1).metadata_offset + METADATA_SIZE - 1, "legacy sender")],
    ids=["no-magic", "no-metadata"],
)
def test_a_segment_that_is_too_short(rig: ToxRig, monkeypatch: pytest.MonkeyPatch, size: int, text: str) -> None:
    closed = patch_segment(monkeypatch, SHMLayout(1).build_buffer(version=7)[:size])

    assert rig.engine.initialize_receiver() is False

    assert rig.logged(text), rig.logs
    assert closed == [True]
    rig.assert_nothing_open()


def test_no_cuda_runtime(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    import TDReceiver

    def fail(device: int) -> None:
        raise RuntimeError("no cudart")

    monkeypatch.setattr(TDReceiver, "get_cuda_runtime", fail)
    rig.engine.cuda = None

    assert rig.engine.initialize_receiver() is False  # also without a sender

    assert rig.logged("Receiver initialization failed: no cudart")


def test_a_failure_after_the_handles_are_open(rig: ToxRig, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("shape factory failed")

    monkeypatch.setattr(rig.host, "make_cuda_shape", fail)
    rig.sender.start(dtype="float16")

    assert rig.cook() is False

    assert rig.logged("Receiver initialization failed: shape factory failed")
    assert rig.cuda.allocations == {}
    assert rig.engine._retry.retry_interval_frames > 1  # it still backs off
    rig.assert_nothing_open()
