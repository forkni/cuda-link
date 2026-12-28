"""
TDSender geometry-change reopen: failure handling and flags-only changes
(2026-10-19 block review, items 3 and 12 sender side).

- A failing ``Exporter.open`` during a geometry-change reopen must not raise out of
  the cook callback. The already-closed old Exporter is dropped so the next cook
  re-initializes through the lazy-init path.
- An ``extra_flags``-only change (rg8fixed <-> monoalpha8fixed: same shape and dtype,
  different FLAGS_MONO_ALPHA) must trigger a reopen so the receiver sees the new flag.
- An error in the last step of an open, the order of the source, is a failed open: the new
  Exporter closes, and the version of the stream still goes up at each later change.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Generator
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import pytest
from fakes.sender_rig import SenderRig, sender_rigs
from TDSender import _channel_flags

from cuda_link.shm_protocol import FLAGS_BGRA, FLAGS_MONO_ALPHA, read_version

held_segment_lives_on = pytest.mark.skipif(
    sys.platform != "win32", reason="POSIX unlinks a segment at the close, so the next stream gets another one"
)


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


@pytest.fixture
def rig(make_rig: Callable[..., SenderRig]) -> SenderRig:
    return make_rig()


def _fail_a_size_change(rig: SenderRig) -> None:
    """A Sender that published gets a new size, and the new Exporter does not open."""
    rig.open()
    assert rig.cook() is True
    rig.source.show(width=128, height=128)
    rig.cuda.fail_on_stream_create = True
    assert rig.cook() is False  # must not raise out of the cook
    rig.cuda.fail_on_stream_create = False


def test_reopen_failure_drops_exporter_and_reinitializes(rig: SenderRig) -> None:
    _fail_a_size_change(rig)

    assert not rig.engine.is_ready()
    assert rig.errors() == ["Reopen failed: FakeCUDAAdapter: injected stream creation failure"]
    assert ("clear", None) not in rig.host.status_calls
    assert rig.logged("reopen after geometry change failed: FakeCUDAAdapter: injected stream creation failure")

    # Open works again: the next cook re-initializes via lazy init, then exports.
    rig.let_old_ring_go()
    rig.open()
    assert (rig.header().width, rig.header().height) == (128, 128)
    assert rig.cook() is True
    # The recovered Sender clears its error: the engine status holds until cleared.
    assert rig.host.status_calls[-2:] == [("clear", None), ("info", "128x128 rgba8fixed")]


def test_cleanup_after_an_error_leaves_no_clear_for_the_next_session(rig: SenderRig) -> None:
    _fail_a_size_change(rig)
    assert rig.errors()

    # The COMP is turned off: cleanup clears the error.
    rig.engine.cleanup()
    assert rig.host.status_calls[-1] == ("clear", None)
    cleaned_at = len(rig.host.status_calls)

    # The next session inits cleanly: the error is gone already, so no second clear.
    rig.let_old_ring_go()
    rig.open()
    assert rig.cook() is True
    assert ("clear", None) not in rig.host.status_calls[cleaned_at:]


def test_a_healthy_sender_never_clears_a_status_it_did_not_set(rig: SenderRig) -> None:
    rig.open()
    assert rig.cook() is True
    assert ("clear", None) not in rig.host.status_calls


def test_each_new_stream_has_a_new_version_an_order_and_its_own_handle(rig: SenderRig) -> None:
    """A receiver follows the version, also when the new segment starts to count again. The source
    of each frame comes from the stream that copies it, and the copy waits for that stream."""
    rig.open()
    assert rig.cook() is True
    for count, width in enumerate((128, 256), start=2):
        rig.let_old_ring_go()
        rig.source.show(width=width)
        assert rig.cook() is True
        assert (rig.rings_made, rig.version()) == (count, count)

    source_orders = [stream for event, stream in rig.cuda.recorded_events if event == "sync_event"]
    assert len(set(source_orders)) == 3
    # The probe of the first cook, a frame, and for each size a call on the old and on the new stream.
    first, second, third = sorted({stream for stream, _ in rig.source.cuda_memory_calls if stream is not None})
    assert [stream for stream, _ in rig.source.cuda_memory_calls] == [None, first, first, second, second, third]


def _fail_the_next_source_order(rig: SenderRig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next event record gives a CUDA error, once, and latches it as the runtime does.

    fail_stream() cannot do this: a new stream ends its error, and this one comes after the
    Exporter has opened its stream.
    """
    record = rig.cuda.record_event

    def _fail_once(event: Any, stream: Any = None) -> None:
        monkeypatch.setattr(rig.cuda, "record_event", record)
        rig.cuda._sticky_error = 400  # cudaErrorInvalidResourceHandle
        raise RuntimeError("injected record failure")

    monkeypatch.setattr(rig.cuda, "record_event", _fail_once)


def test_a_failed_source_order_at_a_size_change_is_a_failed_open(
    rig: SenderRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.open()
    assert rig.cook() is True
    rig.source.show(width=128)
    _fail_the_next_source_order(rig, monkeypatch)

    assert rig.cook() is False  # must not raise out of the cook
    assert not rig.engine.is_ready()
    assert rig.errors() == ["Reopen failed: injected record failure"]

    rig.let_old_ring_go()
    rig.open()
    assert rig.cook() is True
    assert rig.header().width == 128
    source_orders = [stream for event, stream in rig.cuda.recorded_events if event == "sync_event"]
    assert len(set(source_orders)) == 2, "the stream that publishes must have its order"
    assert len(rig.cuda.allocations) == rig.num_slots, "only the live ring stays allocated"
    assert rig.host.status_calls[-2:] == [("clear", None), ("info", "128x64 rgba8fixed")]


def test_a_failed_source_order_at_the_first_open_leaves_nothing_open(
    rig: SenderRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_the_next_source_order(rig, monkeypatch)
    assert rig.cook() is False
    assert not rig.engine.is_ready()
    assert rig.errors() == ["Initialization failed: injected record failure"]
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=rig.name)

    rig.let_old_ring_go()
    rig.open()  # it must not meet its own name
    assert rig.cook() is True
    assert len(rig.errors()) == 1
    assert len(rig.cuda.allocations) == rig.num_slots, "only the live ring stays allocated"


@held_segment_lives_on
def test_an_attached_receiver_sees_a_new_version_after_a_failed_source_order(
    rig: SenderRig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The segment lives on while a receiver holds it, and an equal version says "same ring"."""
    rig.open()
    assert rig.cook() is True
    held = SharedMemory(name=rig.name)
    try:
        seen = [read_version(held.buf)]
        rig.source.show(width=128)
        _fail_the_next_source_order(rig, monkeypatch)
        with contextlib.suppress(RuntimeError):  # the test above says that it must not raise
            rig.cook()
        for width in (128, 256):
            rig.source.show(width=width)
            published = False
            for _ in range(3):  # a cook that waits for the old ring, one that opens, one that publishes
                rig.let_old_ring_go()
                published = published or rig.cook()
            assert published
            seen.append(read_version(held.buf))
    finally:
        held.close()
    assert seen == sorted(set(seen)), "each new ring needs a version that the receiver has not seen"


@held_segment_lives_on
def test_a_new_engine_counts_on_from_a_segment_that_a_receiver_holds(make_rig: Callable[..., SenderRig]) -> None:
    """A Numslots, device or name change makes a new engine, which knows no earlier version."""
    first = make_rig()
    first.open()
    assert first.cook() is True
    held = SharedMemory(name=first.name)
    try:
        seen = read_version(held.buf)
        first.engine.cleanup()
        first.let_old_ring_go()
        second = make_rig()
        second.name = second.engine.shm_name = first.name
        second.open()
        assert second.cook() is True
        assert read_version(held.buf) > seen
    finally:
        held.close()


def test_flags_only_change_triggers_reopen(rig: SenderRig) -> None:
    rig.source.show("rg8fixed")
    rig.open()
    assert rig.cook() is True
    assert rig.header().flags == 0

    # Same 64x64x2 uint8 shape, but now monoalpha: only FLAGS_MONO_ALPHA differs.
    rig.source.show("monoalpha8fixed")
    assert rig.cook() is True
    assert rig.rings_made == 2, "flags-only change must reopen the Exporter"
    assert (rig.header().flags, rig.header().num_comps) == (FLAGS_MONO_ALPHA, 2)

    rig.let_old_ring_go()
    rig.engine._check_deferred_cleanup()
    assert len(rig.cuda.freed) == rig.num_slots, "the old Exporter must be closed"


@pytest.mark.parametrize(
    ("before", "after", "comps_and_bits"),
    [("rgba16fixed", "rgba32float", (4, 32)), ("rgba32float", "rg32float", (2, 32))],
    ids=["dtype", "channels"],
)
def test_a_change_of_one_format_property_opens_a_new_stream(
    rig: SenderRig, before: str, after: str, comps_and_bits: tuple[int, int]
) -> None:
    """The size and the flags stay equal, so only this property can tell the Sender."""
    rig.source.show(before)
    rig.open()
    assert rig.cook() is True
    flags = rig.header().flags

    rig.source.show(after)
    assert rig.cook() is True
    header = rig.header()
    assert (header.num_comps, header.bits_per_comp) == comps_and_bits
    assert (header.width, header.height, header.flags) == (64, 64, flags)


@pytest.mark.parametrize(
    ("pixel_format_name", "channels", "dtype", "expected"),
    [
        ("rgba8fixed", 4, "uint8", FLAGS_BGRA),
        ("rgba16fixed", 4, "uint16", 0),
        ("rgba32float", 4, "float32", 0),
        ("rg8fixed", 2, "uint8", 0),
        ("monoalpha8fixed", 2, "uint8", FLAGS_MONO_ALPHA),
        ("mono8fixed", 1, "uint8", 0),
    ],
    ids=["rgba8-bgra", "rgba16", "rgba32f", "rg8", "monoalpha8", "mono8"],
)
def test_channel_flags(pixel_format_name: str, channels: int, dtype: str, expected: int) -> None:
    # TD cudaMemory() returns 8-bit RGBA as B,G,R,A; 16/32-bit RGBA stay R,G,B,A.
    assert _channel_flags(pixel_format_name, channels, dtype) == expected


def test_rgba8_source_publishes_bgra_flag(rig: SenderRig) -> None:
    rig.open()
    assert rig.cook() is True
    assert rig.header().flags == FLAGS_BGRA


def test_unmapped_rgba8_source_inits_with_bgra_flag(rig: SenderRig) -> None:
    # "useinput" skips the pixelFormatName init path; the flag must still be set at init,
    # or the first export frame reopens the Exporter over the flag mismatch.
    rig.source.show_unnamed("8-bit fixed", channels=4, block_size=64 * 64 * 4)
    rig.open()
    assert rig.header().flags == FLAGS_BGRA

    assert rig.cook() is True
    assert rig.rings_made == 1, "first export frame must not reopen the Exporter"
