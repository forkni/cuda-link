"""
Contract tests for shm_protocol — the canonical SHM layout module.

Tests assert protocol invariants (round-trips, ordering guarantees, offset contracts)
using the module's own types. No local constant duplication.
"""

from __future__ import annotations

import dataclasses
import time
from unittest import mock

import pytest

from cuda_link.shm_protocol import (
    FLAGS_BFLOAT16,
    FLAGS_BGRA,
    FLAGS_FLOAT16_SOURCE,
    FLAGS_MONO_ALPHA,
    FORMAT_KIND_FLOAT,
    FORMAT_KIND_SIGNED,
    FORMAT_KIND_UNSIGNED,
    IPC_HANDLE_SIZE,
    MAGIC_OFFSET,
    MAGIC_SIZE,
    METADATA_SIZE,
    NUM_SLOTS_OFFSET,
    NUM_SLOTS_SIZE,
    PROTOCOL_MAGIC,
    PROTOCOL_MAGIC_V05,
    SENDER_PID_OFFSET,
    SENDER_PID_SIZE,
    SHM_HEADER_SIZE,
    SHUTDOWN_FLAG_SIZE,
    SLOT_META_FLAGS_OFFSET,
    SLOT_META_HOST_TIMESTAMP_OFFSET,
    SLOT_META_OFFSET_IN_SLOT,
    SLOT_META_PRODUCER_FRAME_OFFSET,
    SLOT_META_SIZE,
    SLOT_META_SOURCE_TIMESTAMP_US_OFFSET,
    SLOT_META_STREAM_ID_OFFSET,
    SLOT_SIZE,
    TRAILER_PAD_SIZE,
    VERSION_OFFSET,
    VERSION_SIZE,
    WRITE_IDX_OFFSET,
    WRITE_IDX_SIZE,
    AcquireResult,
    DtypeCodec,
    Metadata,
    SHMLayout,
    SlotMeta,
    SlotState,
    acquire_slot,
    bump_version,
    clear_shutdown,
    is_same_process_sender,
    protocol_mismatch_message,
    publish_frame,
    read_magic,
    read_num_slots,
    read_sender_pid,
    read_slot_meta,
    read_version,
    read_write_idx,
    set_shutdown,
    set_version,
    write_sender_pid,
)

# ---------------------------------------------------------------------------
# SHMLayout — offset contract tests
# ---------------------------------------------------------------------------


def _make_buf(layout: SHMLayout) -> memoryview:
    return memoryview(bytearray(layout.total_size))


def test_layout_slot_offsets() -> None:
    layout = SHMLayout(num_slots=3)
    assert layout.slot_offset(0) == SHM_HEADER_SIZE
    assert layout.slot_offset(1) == SHM_HEADER_SIZE + SLOT_SIZE
    assert layout.slot_offset(2) == SHM_HEADER_SIZE + 2 * SLOT_SIZE


def test_layout_shutdown_offset() -> None:
    for n in [2, 3, 4, 5]:
        layout = SHMLayout(num_slots=n)
        assert layout.shutdown_offset == SHM_HEADER_SIZE + n * SLOT_SIZE


def test_layout_metadata_offset() -> None:
    for n in [2, 3, 4]:
        layout = SHMLayout(num_slots=n)
        assert layout.metadata_offset == layout.shutdown_offset + SHUTDOWN_FLAG_SIZE


def test_layout_slot_meta_offset() -> None:
    for n in [2, 3, 4]:
        layout = SHMLayout(num_slots=n)
        for slot in range(n):
            assert layout.slot_meta_offset(slot) == layout.slot_offset(slot) + SLOT_META_OFFSET_IN_SLOT
            assert layout.slot_meta_offset(slot) % 8 == 0  # f64/u64 fields are naturally aligned


def test_layout_total_size() -> None:
    # v0.6 total = 48 + N*160: 24 header + N*160 slots + 1 shutdown + 20 metadata + 3 pad
    assert SHMLayout(num_slots=2).total_size == 368
    assert SHMLayout(num_slots=3).total_size == 528
    assert SHMLayout(num_slots=4).total_size == 688
    for n in (1, 2, 3, 4, 10):
        layout = SHMLayout(num_slots=n)
        assert layout.total_size == layout.metadata_offset + METADATA_SIZE + TRAILER_PAD_SIZE
        assert layout.total_size % 8 == 0


# ---------------------------------------------------------------------------
# Header read/write contract
# ---------------------------------------------------------------------------


def test_bump_version_monotonic() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    for expected in range(1, 6):
        v = bump_version(buf)
        assert v == expected
        assert read_version(buf) == expected


def test_read_magic_initial_zero() -> None:
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    assert read_magic(buf) == 0  # all-zero buffer


def test_read_write_idx_initial_zero() -> None:
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    assert read_write_idx(buf) == 0


# ---------------------------------------------------------------------------
# Metadata round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "width,height,num_comps,dtype",
    [
        (1920, 1080, 4, "float32"),
        (512, 512, 4, "float16"),
        (256, 256, 4, "uint8"),
        (1280, 720, 4, "uint16"),
    ],
    ids=["1080p-float32", "512sq-float16", "256sq-uint8", "720p-uint16"],
)
def test_metadata_roundtrip(width: int, height: int, num_comps: int, dtype: str) -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)

    kind, bits, flags = DtypeCodec.encode(dtype)
    data_size = width * height * num_comps * (bits // 8)
    meta_in = Metadata(
        width=width,
        height=height,
        num_comps=num_comps,
        format_kind=kind,
        bits_per_comp=bits,
        flags=flags,
        data_size=data_size,
    )
    meta_in.pack_into(buf, layout)
    meta_out = Metadata.read_from(buf, layout)

    assert meta_out == meta_in
    # Size invariant
    assert meta_out.width * meta_out.height * meta_out.num_comps * (meta_out.bits_per_comp // 8) == data_size


def test_metadata_roundtrip_bgra_flag() -> None:
    """FLAGS_BGRA must survive pack_into/read_from — this is the wire bit that lets the
    receiver reconstruct BGRA8Fixed instead of assuming RGBA order for 4-channel uint8
    frames (fix for the R/B channel-swap bug on TD's default 8-bit pixel format)."""
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)

    kind, bits, flags = DtypeCodec.encode("uint8")
    flags |= FLAGS_BGRA
    data_size = 256 * 256 * 4 * (bits // 8)
    meta_in = Metadata(
        width=256,
        height=256,
        num_comps=4,
        format_kind=kind,
        bits_per_comp=bits,
        flags=flags,
        data_size=data_size,
    )
    meta_in.pack_into(buf, layout)
    meta_out = Metadata.read_from(buf, layout)

    assert meta_out == meta_in
    assert meta_out.flags & FLAGS_BGRA


# ---------------------------------------------------------------------------
# DtypeCodec round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", ["float32", "float16", "uint8", "uint16"], ids=["float32", "float16", "uint8", "uint16"]
)
def test_dtype_codec_roundtrip(dtype: str) -> None:
    kind, bits, flags = DtypeCodec.encode(dtype)
    decoded = DtypeCodec.decode(kind, bits, flags)
    assert decoded == dtype


def test_dtype_codec_unknown_decode_fallback() -> None:
    # Unknown (kind=0, bits=64, flags=0) should fallback to "float32"
    assert DtypeCodec.decode(0, 64, 0) == "float32"


def test_dtype_codec_unknown_encode_raises() -> None:
    # "float64" is not in the supported set (bfloat16 is now supported)
    with pytest.raises(KeyError):
        DtypeCodec.encode("float64")


# ---------------------------------------------------------------------------
# publish_frame / acquire_slot round-trip
# ---------------------------------------------------------------------------


def test_publish_then_acquire_new_frame() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)

    # Simulate a frame publication
    ts = time.perf_counter()
    publish_frame(buf, layout, write_idx=1, host_timestamp=ts)

    result = acquire_slot(buf, layout, last_write_idx=0, last_version=0)
    assert result.state == SlotState.NEW_FRAME
    assert result.slot == 0  # (1 - 1) % 3
    assert result.write_idx == 1
    assert abs(result.slot_meta.host_timestamp - ts) < 1e-6


def test_acquire_no_frame_when_write_idx_unchanged() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)

    publish_frame(buf, layout, write_idx=2, host_timestamp=time.perf_counter())
    result = acquire_slot(buf, layout, last_write_idx=2, last_version=0)
    assert result.state == SlotState.NO_FRAME


def test_acquire_no_frame_when_write_idx_zero() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=0)
    assert result.state == SlotState.NO_FRAME


def test_acquire_shutdown_when_flag_set() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    buf[layout.shutdown_offset] = 1
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=0)
    assert result.state == SlotState.SHUTDOWN


def test_acquire_version_changed() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    # Set version to 2 in the buffer; consumer thinks it's 1
    bump_version(buf)
    bump_version(buf)
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=1)
    assert result.state == SlotState.VERSION_CHANGED
    assert result.new_version == 2


def test_acquire_version_zero_skips_version_check() -> None:
    """last_version=0 means consumer hasn't initialized yet; version check is skipped."""
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    bump_version(buf)
    publish_frame(buf, layout, write_idx=1, host_timestamp=time.perf_counter())
    # last_version=0 should not trigger VERSION_CHANGED
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=0)
    assert result.state == SlotState.NEW_FRAME


def test_slot_wraps_correctly() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)

    expected_slots = [0, 1, 2, 0, 1, 2]
    last_write_idx = 0
    for i, expected_slot in enumerate(expected_slots, start=1):
        publish_frame(buf, layout, write_idx=i, host_timestamp=time.perf_counter())
        result = acquire_slot(buf, layout, last_write_idx=last_write_idx, last_version=0)
        assert result.state == SlotState.NEW_FRAME
        assert result.slot == expected_slot
        last_write_idx = result.write_idx


def test_publish_clears_shutdown_flag() -> None:
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    # Set shutdown, then publish a frame — flag should be cleared
    buf[layout.shutdown_offset] = 1
    publish_frame(buf, layout, write_idx=1, host_timestamp=time.perf_counter())
    assert buf[layout.shutdown_offset] == 0


# ---------------------------------------------------------------------------
# set_shutdown / clear_shutdown — new B1 helpers
# ---------------------------------------------------------------------------


def test_set_shutdown_writes_flag() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    assert buf[layout.shutdown_offset] == 0
    set_shutdown(buf, layout)
    assert buf[layout.shutdown_offset] == 1


def test_clear_shutdown_clears_flag() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    buf[layout.shutdown_offset] = 1
    clear_shutdown(buf, layout)
    assert buf[layout.shutdown_offset] == 0


def test_set_shutdown_triggers_acquire_shutdown() -> None:
    """Consumer sees SHUTDOWN after set_shutdown, not a stale raw write."""
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    set_shutdown(buf, layout)
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=0)
    assert result.state == SlotState.SHUTDOWN


def test_slot_offset_now_consumed_by_protocol() -> None:
    """slot_offset is the canonical slot-address accessor; verify it against raw formula."""
    for n in [2, 3, 4]:
        layout = SHMLayout(num_slots=n)
        for slot in range(n):
            expected = SHM_HEADER_SIZE + slot * SLOT_SIZE
            assert layout.slot_offset(slot) == expected


# ---------------------------------------------------------------------------
# DtypeCodec — extended 7-dtype coverage (C1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", "bfloat16", "uint8", "uint16", "int8", "int16"],
    ids=["float32", "float16", "bfloat16", "uint8", "uint16", "int8", "int16"],
)
def test_dtype_codec_roundtrip_all_dtypes(dtype: str) -> None:
    """encode then decode is identity for all 7 registered dtypes."""
    kind, bits, flags = DtypeCodec.encode(dtype)
    assert DtypeCodec.decode(kind, bits, flags) == dtype


def test_dtype_codec_bfloat16_vs_float16_distinct() -> None:
    """bfloat16 and float16 share (kind=Float, bits=16) but differ by FLAGS_BFLOAT16."""
    k16, b16, f16 = DtypeCodec.encode("float16")
    kbf, bbf, fbf = DtypeCodec.encode("bfloat16")
    assert (k16, b16) == (kbf, bbf)  # same kind+bits
    assert f16 == 0
    assert fbf == FLAGS_BFLOAT16
    # Codec distinguishes them
    assert DtypeCodec.decode(k16, b16, f16) == "float16"
    assert DtypeCodec.decode(kbf, bbf, fbf) == "bfloat16"


def test_dtype_codec_int_vs_uint_distinct() -> None:
    """int8 and uint8 have the same bits but different format_kind."""
    ki, bi, fi = DtypeCodec.encode("int8")
    ku, bu, fu = DtypeCodec.encode("uint8")
    assert bi == bu == 8
    assert ki == FORMAT_KIND_SIGNED
    assert ku == FORMAT_KIND_UNSIGNED
    assert DtypeCodec.decode(ki, bi, fi) == "int8"
    assert DtypeCodec.decode(ku, bu, fu) == "uint8"


@pytest.mark.parametrize(
    "dtype,expected_itemsize",
    [
        ("float32", 4),
        ("float16", 2),
        ("bfloat16", 2),
        ("uint8", 1),
        ("uint16", 2),
        ("int8", 1),
        ("int16", 2),
    ],
    ids=["float32", "float16", "bfloat16", "uint8", "uint16", "int8", "int16"],
)
def test_dtype_codec_itemsize(dtype: str, expected_itemsize: int) -> None:
    assert DtypeCodec.itemsize(dtype) == expected_itemsize


def test_dtype_codec_supported_contains_all_seven() -> None:
    supported = DtypeCodec.supported()
    assert set(supported) == {"float32", "float16", "bfloat16", "uint8", "uint16", "int8", "int16"}


def test_dtype_codec_itemsize_unknown_raises() -> None:
    with pytest.raises(KeyError):
        DtypeCodec.itemsize("float64")


# DtypeCodec — backend leg (typestr / numpy_name / cupy_name)

_EXPECTED_TYPESTR = {
    "float32": "<f4",
    "float16": "<f2",
    "bfloat16": "<u2",  # uint16 backing view for CAI; caller does tensor.view(bfloat16)
    "uint8": "|u1",
    "uint16": "<u2",
    "int8": "|i1",
    "int16": "<i2",
}


@pytest.mark.parametrize("dtype,expected", list(_EXPECTED_TYPESTR.items()))
def test_dtype_codec_typestr(dtype: str, expected: str) -> None:
    """DtypeCodec.typestr() returns the correct CAI typestr for every registered dtype."""
    assert DtypeCodec.typestr(dtype) == expected


def test_dtype_codec_typestr_unknown_raises() -> None:
    with pytest.raises(KeyError):
        DtypeCodec.typestr("float64")


@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", "uint8", "uint16", "int8", "int16"],
    ids=["float32", "float16", "uint8", "uint16", "int8", "int16"],
)
def test_dtype_codec_numpy_name_standard_dtypes(dtype: str) -> None:
    """numpy_name() returns the dtype string itself for all standard dtypes (np.dtype(name) works)."""
    assert DtypeCodec.numpy_name(dtype) == dtype


def test_dtype_codec_numpy_name_bfloat16_is_none() -> None:
    """numpy_name() returns None for bfloat16 — signals that ml_dtypes is needed."""
    assert DtypeCodec.numpy_name("bfloat16") is None


@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", "uint8", "uint16", "int8", "int16"],
    ids=["float32", "float16", "uint8", "uint16", "int8", "int16"],
)
def test_dtype_codec_cupy_name_standard_dtypes(dtype: str) -> None:
    """cupy_name() returns the dtype string itself for all standard dtypes (cp.dtype(name) works)."""
    assert DtypeCodec.cupy_name(dtype) == dtype


def test_dtype_codec_cupy_name_bfloat16_is_none() -> None:
    """cupy_name() returns None for bfloat16 — CuPy has no bfloat16 dtype."""
    assert DtypeCodec.cupy_name("bfloat16") is None


# ---------------------------------------------------------------------------
# read_version / read_num_slots — header helpers now consumed by protocol
# ---------------------------------------------------------------------------


def test_read_version_read_num_slots_helpers() -> None:
    """read_version and read_num_slots return correct values from a built buffer."""
    layout = SHMLayout(num_slots=3)
    buf = bytearray(layout.total_size)
    buf = layout.build_buffer(version=7, write_idx=0)
    mv = memoryview(buf)
    assert read_version(mv) == 7
    assert read_num_slots(mv) == 3


# ---------------------------------------------------------------------------
# Metadata.read_from now consumed for all 7 dtypes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype",
    ["float32", "float16", "bfloat16", "uint8", "uint16", "int8", "int16"],
    ids=["float32", "float16", "bfloat16", "uint8", "uint16", "int8", "int16"],
)
def test_metadata_roundtrip_all_dtypes(dtype: str) -> None:
    """Metadata.read_from correctly recovers every registered dtype."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    kind, bits, flags = DtypeCodec.encode(dtype)
    itemsize = DtypeCodec.itemsize(dtype)
    w, h, c = 64, 48, 4
    meta_in = Metadata(
        width=w,
        height=h,
        num_comps=c,
        format_kind=kind,
        bits_per_comp=bits,
        flags=flags,
        data_size=w * h * c * itemsize,
    )
    meta_in.pack_into(buf, layout)
    meta_out = Metadata.read_from(buf, layout)
    assert meta_out == meta_in
    # Verify round-trip through DtypeCodec
    assert DtypeCodec.decode(meta_out.format_kind, meta_out.bits_per_comp, meta_out.flags) == dtype


# ---------------------------------------------------------------------------
# set_version — monotonic seeding across sender reopen (Part 2 regression)
# ---------------------------------------------------------------------------


def test_set_version_writes_explicit_value() -> None:
    """set_version writes an arbitrary value that read_version reads back."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    set_version(buf, 7)
    assert read_version(buf) == 7


def test_set_version_overwrites_bump_version() -> None:
    """set_version replaces the counter set by bump_version."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    bump_version(buf)  # → 1
    bump_version(buf)  # → 2
    set_version(buf, 42)
    assert read_version(buf) == 42


def test_set_version_zero_allowed() -> None:
    """set_version(0) is allowed (used to reset; acquire_slot skips version check at 0)."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    bump_version(buf)
    set_version(buf, 0)
    assert read_version(buf) == 0


def test_version_collision_reproduces_old_bug() -> None:
    """Demonstrates the reopen-version-collision bug: if both opens produce version=1,
    acquire_slot with last_version=1 returns NEW_FRAME (not VERSION_CHANGED) even
    though the IPC handles changed. This is the bug set_version() fixes."""
    layout = SHMLayout(num_slots=1)
    buf = memoryview(bytearray(layout.total_size))

    # Simulate first open: bump_version → 1; receiver connects with last_version=1.
    bump_version(buf)  # version now 1
    last_version = read_version(buf)  # receiver caches 1

    # Publish a frame so write_idx advances
    publish_frame(buf, layout, write_idx=5, host_timestamp=time.perf_counter())

    # Simulate close() unlink + reopen: fresh zeroed segment, bump_version → 1 again.
    fresh_buf = memoryview(bytearray(layout.total_size))
    bump_version(fresh_buf)  # version = 1 — SAME as before!

    # Publish a frame on the new segment too
    publish_frame(fresh_buf, layout, write_idx=1, host_timestamp=time.perf_counter())

    # Without set_version: acquire returns NEW_FRAME (stale handles used → bug)
    result = acquire_slot(fresh_buf, layout, last_write_idx=0, last_version=last_version)
    assert result.state == SlotState.NEW_FRAME, "Collision confirmed: same version=1 → receiver missed the reopen"


def test_set_version_fixes_version_collision() -> None:
    """Verifies the fix: after set_version(engine_counter), acquire_slot fires
    VERSION_CHANGED even though the SHM segment is fresh and would normally reset to 1."""
    layout = SHMLayout(num_slots=1)

    # First open: version = 1; receiver caches last_version = 1.
    buf_open1 = memoryview(bytearray(layout.total_size))
    bump_version(buf_open1)
    last_version = read_version(buf_open1)  # 1
    engine_counter = last_version  # engine seeds from first open

    # Sender changes dtype → close() + open() → fresh segment.
    buf_open2 = memoryview(bytearray(layout.total_size))
    bump_version(buf_open2)  # would naturally be 1 — collision

    # FIX: engine increments its counter and injects it.
    engine_counter += 1  # 2
    set_version(buf_open2, engine_counter)
    assert read_version(buf_open2) == 2

    # Now acquire_slot must fire VERSION_CHANGED (not NEW_FRAME or NO_FRAME).
    # write_idx on fresh segment is 0 — no frame published yet, so without the
    # version change it would be NO_FRAME.  With version change it fires immediately.
    result = acquire_slot(buf_open2, layout, last_write_idx=0, last_version=last_version)
    assert result.state == SlotState.VERSION_CHANGED, (
        "set_version fix failed: receiver did not see VERSION_CHANGED after dtype-change reopen"
    )
    assert result.new_version == 2


# ---------------------------------------------------------------------------
# DtypeCodec.decode — FLAGS_MONO_ALPHA masking (fix: bit1 is channel-semantic,
# not dtype-relevant; decode must not fall back to "float32" for monoalpha frames)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,bits,flags,expected_dtype",
    [
        # Standard dtypes without any flags — unchanged by the fix
        (FORMAT_KIND_FLOAT, 32, 0, "float32"),
        (FORMAT_KIND_FLOAT, 16, 0, "float16"),
        (FORMAT_KIND_FLOAT, 16, FLAGS_BFLOAT16, "bfloat16"),
        (FORMAT_KIND_UNSIGNED, 8, 0, "uint8"),
        (FORMAT_KIND_UNSIGNED, 16, 0, "uint16"),
        (FORMAT_KIND_SIGNED, 8, 0, "int8"),
        (FORMAT_KIND_SIGNED, 16, 0, "int16"),
        # Mono+alpha variants — FLAGS_MONO_ALPHA must NOT change the dtype
        (FORMAT_KIND_FLOAT, 32, FLAGS_MONO_ALPHA, "float32"),
        (FORMAT_KIND_FLOAT, 16, FLAGS_MONO_ALPHA, "float16"),
        (FORMAT_KIND_UNSIGNED, 8, FLAGS_MONO_ALPHA, "uint8"),
        (FORMAT_KIND_UNSIGNED, 16, FLAGS_MONO_ALPHA, "uint16"),
        # bfloat16 + mono_alpha (both bits set) — bfloat16 still wins
        (FORMAT_KIND_FLOAT, 16, FLAGS_BFLOAT16 | FLAGS_MONO_ALPHA, "bfloat16"),
        # FLAGS_BGRA is channel-semantic (order), not dtype-relevant — must NOT change
        # the dtype or itemsize (fix for the R/B channel-swap bug)
        (FORMAT_KIND_UNSIGNED, 8, FLAGS_BGRA, "uint8"),
        # FLAGS_FLOAT16_SOURCE says what the source was; the data stays float32
        (FORMAT_KIND_FLOAT, 32, FLAGS_FLOAT16_SOURCE, "float32"),
        (FORMAT_KIND_FLOAT, 32, FLAGS_FLOAT16_SOURCE | FLAGS_MONO_ALPHA, "float32"),
    ],
    ids=[
        "float32",
        "float16",
        "bfloat16",
        "uint8",
        "uint16",
        "int8",
        "int16",
        "float32-mono-alpha",
        "float16-mono-alpha",
        "uint8-mono-alpha",
        "uint16-mono-alpha",
        "bfloat16-mono-alpha",
        "uint8-bgra",
        "float32-float16-source",
        "float32-float16-source-mono-alpha",
    ],
)
def test_dtype_codec_decode_mono_alpha_masked(kind: int, bits: int, flags: int, expected_dtype: str) -> None:
    """FLAGS_MONO_ALPHA, FLAGS_BGRA and FLAGS_FLOAT16_SOURCE describe the source; decode
    returns the correct dtype whichever of them is set.

    Before the fix, (UNSIGNED, 8, FLAGS_MONO_ALPHA) fell back to "float32"
    producing a 4× oversized itemsize for monoalpha8fixed frames.
    """
    assert DtypeCodec.decode(kind, bits, flags) == expected_dtype


def test_dtype_codec_decode_mono_alpha_preserves_itemsize() -> None:
    """monoalpha8fixed and monoalpha16fixed frames must decode to 1- and 2-byte
    dtypes respectively, not to the 4-byte float32 fallback."""
    # monoalpha8fixed: (UNSIGNED, 8, FLAGS_MONO_ALPHA) → uint8 → 1 byte
    dtype8 = DtypeCodec.decode(FORMAT_KIND_UNSIGNED, 8, FLAGS_MONO_ALPHA)
    assert DtypeCodec.itemsize(dtype8) == 1, f"monoalpha8fixed itemsize wrong: {dtype8}"

    # monoalpha16fixed: (UNSIGNED, 16, FLAGS_MONO_ALPHA) → uint16 → 2 bytes
    dtype16 = DtypeCodec.decode(FORMAT_KIND_UNSIGNED, 16, FLAGS_MONO_ALPHA)
    assert DtypeCodec.itemsize(dtype16) == 2, f"monoalpha16fixed itemsize wrong: {dtype16}"

    # monoalpha32float: (FLOAT, 32, FLAGS_MONO_ALPHA) → float32 → 4 bytes (was already correct)
    dtype32 = DtypeCodec.decode(FORMAT_KIND_FLOAT, 32, FLAGS_MONO_ALPHA)
    assert DtypeCodec.itemsize(dtype32) == 4, f"monoalpha32float itemsize wrong: {dtype32}"


def test_dtype_codec_decode_mono_alpha_round_trip() -> None:
    """encode/decode round-trip holds for all 7 dtypes regardless of
    FLAGS_MONO_ALPHA — the channel-semantic bit does not participate in encode."""
    for dtype in DtypeCodec.supported():
        kind, bits, flags = DtypeCodec.encode(dtype)
        # Without mono_alpha (standard path)
        assert DtypeCodec.decode(kind, bits, flags) == dtype, f"round-trip failed for {dtype}"
        # With mono_alpha added (as the sender would set for monoalpha* formats)
        assert DtypeCodec.decode(kind, bits, flags | FLAGS_MONO_ALPHA) == dtype, (
            f"round-trip with FLAGS_MONO_ALPHA failed for {dtype}"
        )


# ---------------------------------------------------------------------------
# Metadata.expected_size — computed size invariant
# ---------------------------------------------------------------------------


def test_metadata_expected_size_basic() -> None:
    """expected_size = width * height * num_comps * (bits_per_comp // 8)."""
    md = Metadata(
        width=640,
        height=480,
        num_comps=4,
        format_kind=FORMAT_KIND_FLOAT,
        bits_per_comp=32,
        flags=0,
        data_size=640 * 480 * 4 * 4,
    )
    assert md.expected_size == 640 * 480 * 4 * 4


@pytest.mark.parametrize(
    "width,height,num_comps,bits_per_comp,expected",
    [
        (4, 4, 4, 32, 4 * 4 * 4 * 4),  # rgba32float
        (4, 4, 4, 8, 4 * 4 * 4 * 1),  # rgba8fixed
        (4, 4, 2, 8, 4 * 4 * 2 * 1),  # monoalpha8fixed / rg8fixed
        (4, 4, 2, 16, 4 * 4 * 2 * 2),  # monoalpha16fixed
        (4, 4, 1, 8, 4 * 4 * 1 * 1),  # mono8fixed
        (4, 4, 4, 16, 4 * 4 * 4 * 2),  # rgba16fixed / float16 (same byte count)
    ],
    ids=["rgba32float", "rgba8fixed", "2ch-8bit", "monoalpha16fixed", "mono8fixed", "rgba16fixed"],
)
def test_metadata_expected_size_parametrized(
    width: int, height: int, num_comps: int, bits_per_comp: int, expected: int
) -> None:
    md = Metadata(
        width=width,
        height=height,
        num_comps=num_comps,
        format_kind=FORMAT_KIND_FLOAT,
        bits_per_comp=bits_per_comp,
        flags=0,
        data_size=expected,
    )
    assert md.expected_size == expected


def test_metadata_expected_size_mismatch_detection() -> None:
    """data_size != expected_size flags a corrupted / mismatched metadata block."""
    md_good = Metadata(
        width=4,
        height=4,
        num_comps=4,
        format_kind=FORMAT_KIND_FLOAT,
        bits_per_comp=32,
        flags=0,
        data_size=4 * 4 * 4 * 4,
    )
    assert md_good.data_size == md_good.expected_size

    md_bad = Metadata(
        width=4, height=4, num_comps=4, format_kind=FORMAT_KIND_FLOAT, bits_per_comp=32, flags=0, data_size=1
    )  # wrong size
    assert md_bad.data_size != md_bad.expected_size


# ---------------------------------------------------------------------------
# C3c — SHMLayout owns the 64/64 intra-slot split (mem+event handle offsets)
# ---------------------------------------------------------------------------


def test_ipc_handle_size_is_64() -> None:
    """IPC_HANDLE_SIZE must equal 64 — the size of both cudaIpcMemHandle_t and
    cudaIpcEventHandle_t as defined by the CUDA ABI."""
    assert IPC_HANDLE_SIZE == 64


def test_mem_handle_offset_equals_slot_offset() -> None:
    """mem_handle_offset(slot) is the start of the slot — no displacement."""
    for n in [1, 2, 3, 4]:
        layout = SHMLayout(num_slots=n)
        for slot in range(n):
            assert layout.mem_handle_offset(slot) == layout.slot_offset(slot)


def test_event_handle_offset_is_slot_offset_plus_handle_size() -> None:
    """event_handle_offset(slot) == slot_offset(slot) + IPC_HANDLE_SIZE."""
    for n in [1, 2, 3, 4]:
        layout = SHMLayout(num_slots=n)
        for slot in range(n):
            assert layout.event_handle_offset(slot) == layout.slot_offset(slot) + IPC_HANDLE_SIZE


def test_event_minus_mem_equals_handle_size() -> None:
    """The gap between event and mem offsets is always exactly IPC_HANDLE_SIZE bytes."""
    layout = SHMLayout(num_slots=3)
    for slot in range(3):
        gap = layout.event_handle_offset(slot) - layout.mem_handle_offset(slot)
        assert gap == IPC_HANDLE_SIZE


def test_handle_offsets_non_overlapping_across_slots() -> None:
    """The event handle of slot N must not overlap the mem handle of slot N+1."""
    layout = SHMLayout(num_slots=3)
    for slot in range(2):
        evt_end = layout.event_handle_offset(slot) + IPC_HANDLE_SIZE
        next_mem_start = layout.mem_handle_offset(slot + 1)
        assert evt_end <= next_mem_start, (
            f"Slot {slot} event handle [{layout.event_handle_offset(slot)}, {evt_end}) "
            f"overlaps slot {slot + 1} mem handle start {next_mem_start}"
        )


def test_mem_event_handle_roundtrip() -> None:
    """Write distinct 64-byte patterns to mem/event slots via the new helpers and read
    them back — confirms exporter and importer use the same layout arithmetic."""
    layout = SHMLayout(num_slots=2)
    buf = bytearray(layout.total_size)

    # Synthetic handle data: mem handle = 0xAA * 64, event handle = 0xBB * 64
    for slot in range(2):
        mem_payload = bytes([0xAA + slot]) * IPC_HANDLE_SIZE
        evt_payload = bytes([0xCC + slot]) * IPC_HANDLE_SIZE

        m = layout.mem_handle_offset(slot)
        e = layout.event_handle_offset(slot)
        buf[m : m + IPC_HANDLE_SIZE] = mem_payload
        buf[e : e + IPC_HANDLE_SIZE] = evt_payload

    # Read back and verify each slot independently
    for slot in range(2):
        m = layout.mem_handle_offset(slot)
        e = layout.event_handle_offset(slot)
        assert bytes(buf[m : m + IPC_HANDLE_SIZE]) == bytes([0xAA + slot]) * IPC_HANDLE_SIZE
        assert bytes(buf[e : e + IPC_HANDLE_SIZE]) == bytes([0xCC + slot]) * IPC_HANDLE_SIZE


def test_slot_size_is_two_handles_plus_slot_meta() -> None:
    """SLOT_SIZE = 2 * IPC_HANDLE_SIZE + SLOT_META_SIZE; the slot meta follows the handles."""
    assert SLOT_SIZE == 2 * IPC_HANDLE_SIZE + SLOT_META_SIZE
    assert SLOT_META_OFFSET_IN_SLOT == 2 * IPC_HANDLE_SIZE


# ---------------------------------------------------------------------------
# Mutation kill-tests (cosmic-ray survivor triage)
#
# Every test below targets one or more specific cosmic-ray survivor mutants
# for shm_protocol.py. shm_protocol is a wire-format module, so exact-value
# assertions on struct offsets/sizes/magic numbers/version constants below
# are golden contract tests, not tautologies — the wire format genuinely
# must not drift.
# ---------------------------------------------------------------------------


def test_header_constants_exact_wire_values() -> None:
    """Pin every header constant to its exact wire-format value. These are
    load-bearing byte offsets/sizes for the SHM binary layout — any drift
    silently corrupts the wire contract for every reader/writer of this
    module."""
    assert PROTOCOL_MAGIC == 0x43495036
    assert PROTOCOL_MAGIC_V05 == 0x43495044
    assert MAGIC_OFFSET == 0
    assert MAGIC_SIZE == 4
    assert NUM_SLOTS_OFFSET == 4
    assert NUM_SLOTS_SIZE == 4
    assert VERSION_OFFSET == 8
    assert VERSION_SIZE == 8
    assert WRITE_IDX_OFFSET == 16
    assert WRITE_IDX_SIZE == 4
    assert SENDER_PID_OFFSET == 20
    assert SENDER_PID_SIZE == 4
    assert SHM_HEADER_SIZE == 24
    assert SLOT_SIZE == 160
    assert SLOT_META_SIZE == 32
    assert SLOT_META_OFFSET_IN_SLOT == 128
    assert SLOT_META_HOST_TIMESTAMP_OFFSET == 0
    assert SLOT_META_PRODUCER_FRAME_OFFSET == 8
    assert SLOT_META_SOURCE_TIMESTAMP_US_OFFSET == 16
    assert SLOT_META_STREAM_ID_OFFSET == 24
    assert SLOT_META_FLAGS_OFFSET == 28
    assert TRAILER_PAD_SIZE == 3


def test_format_kind_float_exact_value() -> None:
    """FORMAT_KIND_FLOAT must equal cudaChannelFormatKindFloat (2) — used as a
    wire-format discriminant, not an arbitrary enum ordinal."""
    assert FORMAT_KIND_FLOAT == 2


def test_float32_registry_exact_wire_values() -> None:
    """DtypeCodec.encode('float32') must yield the exact registered
    (kind, bits, flags) triple. A round-trip test alone cannot catch drift
    here: encode() and decode() both derive from the same _DTYPE_TABLE row,
    so decode(encode(x)) == x holds trivially even if bits/flags are wrong."""
    assert DtypeCodec.encode("float32") == (FORMAT_KIND_FLOAT, 32, 0)


def test_shmlayout_is_frozen() -> None:
    """SHMLayout must be immutable (dataclass(frozen=True)) — offsets are
    derived once and must never be mutated out from under a consumer."""
    layout = SHMLayout(num_slots=2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        layout.num_slots = 5  # type: ignore[misc]


def test_metadata_is_frozen() -> None:
    """Metadata must be immutable (dataclass(frozen=True)) — same rationale
    as SHMLayout."""
    md = Metadata(width=1, height=1, num_comps=1, format_kind=0, bits_per_comp=8, flags=0, data_size=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        md.width = 99  # type: ignore[misc]


def test_build_buffer_version_write_idx_are_keyword_only() -> None:
    """version/write_idx are keyword-only (the bare '*' marker in the
    signature) — calling positionally must raise TypeError. Mutating '*' to
    '/' would silently make them positional-or-keyword instead."""
    layout = SHMLayout(num_slots=2)
    with pytest.raises(TypeError):
        layout.build_buffer(1, 0)  # type: ignore[misc]


def test_build_buffer_defaults() -> None:
    """build_buffer()'s defaults (version=1, write_idx=0) must be exact —
    test factories and out-of-process probes rely on them."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(layout.build_buffer())
    assert read_version(buf) == 1
    assert read_write_idx(buf) == 0


def test_expected_size_floor_division_by_8() -> None:
    """bits_per_comp=57 is not a multiple of 8 (never true for a real
    registered dtype, but the dataclass itself does not validate it) —
    floor-dividing by 8 vs. 7, or switching '//' for true division ('/'),
    each produce a different expected_size. 57 // 8 == 7 exactly."""
    md = Metadata(width=1, height=1, num_comps=1, format_kind=FORMAT_KIND_FLOAT, bits_per_comp=57, flags=0, data_size=0)
    assert md.expected_size == 7
    assert isinstance(md.expected_size, int)


@pytest.mark.parametrize("exc_type", [ValueError, IndexError], ids=["ValueError", "IndexError"])
def test_bump_version_catches_value_and_index_error(exc_type: type[Exception]) -> None:
    """read_version() in practice only ever raises struct.error/TypeError, so
    ValueError and IndexError in bump_version's except tuple are unreachable
    through normal wire I/O. Mock read_version to force each artificially and
    confirm both are caught with the documented current=0 fallback
    (new_version == current + 1 == 1)."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    with mock.patch("cuda_link.shm_protocol.read_version", side_effect=exc_type("forced")):
        new_version = bump_version(buf)
    assert new_version == 1
    assert read_version(buf) == 1


def test_acquire_result_defaults() -> None:
    """Pin every AcquireResult field default — these are the values a
    NO_FRAME/SHUTDOWN result carries when only `state` is supplied
    positionally (all real call sites rely on these defaults)."""
    r = AcquireResult(SlotState.NO_FRAME)
    assert r.slot == -1
    assert r.slot_meta == SlotMeta(0.0, 0, 0, 0, 0)
    assert r.new_version == 0
    assert r.write_idx == 0


def test_acquire_slot_last_version_negative_still_triggers_check() -> None:
    """last_version is a caller-supplied int with no non-negativity
    guarantee. -1 must still enable the version-change check
    (last_version != 0), not be treated as though it were <= 0 and skipped."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))  # version stays 0
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=-1)
    assert result.state == SlotState.VERSION_CHANGED
    assert result.new_version == 0


def test_acquire_slot_version_decrease_triggers_change() -> None:
    """version < last_version (e.g. a reopen whose counter rolled back) must
    still fire VERSION_CHANGED — the check is inequality ('!='), not
    'greater than'."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    bump_version(buf)  # version = 1
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=5)
    assert result.state == SlotState.VERSION_CHANGED
    assert result.new_version == 1


def test_acquire_slot_version_equal_value_unequal_identity() -> None:
    """Use a value outside CPython's small-int cache (-5..256) so the
    wire-read version and an independently-constructed last_version are
    equal but not the same object — 'is not' would wrongly treat them as
    changed even though '!=' correctly says they match."""
    layout = SHMLayout(num_slots=2)
    buf = memoryview(bytearray(layout.total_size))
    set_version(buf, 1000)
    last_version = int("1000")  # constructed independently; guaranteed distinct object
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=last_version)
    assert result.state == SlotState.NO_FRAME


def test_acquire_slot_write_idx_behind_last_still_new_frame() -> None:
    """write_idx < last_write_idx must not be treated as 'no new frame'
    merely because it's <= last_write_idx — only exact equality means
    'unchanged'."""
    layout = SHMLayout(num_slots=3)
    buf = memoryview(layout.build_buffer(write_idx=2))
    result = acquire_slot(buf, layout, last_write_idx=5, last_version=0)
    assert result.state == SlotState.NEW_FRAME


def test_acquire_slot_write_idx_equal_value_unequal_identity() -> None:
    """Same is/== distinction as the version check above, applied to
    write_idx vs. last_write_idx."""
    layout = SHMLayout(num_slots=3)
    buf = memoryview(layout.build_buffer(write_idx=1000))
    last_write_idx = int("1000")  # constructed independently; guaranteed distinct object
    result = acquire_slot(buf, layout, last_write_idx=last_write_idx, last_version=0)
    assert result.state == SlotState.NO_FRAME


def test_acquire_slot_write_idx_zero_with_nonzero_last_write_idx() -> None:
    """write_idx == 0 (never-published slot) must short-circuit to NO_FRAME
    regardless of last_write_idx — mutating '== 0' to '< 0' or '== -1' both
    fail to match the always-non-negative wire value 0."""
    layout = SHMLayout(num_slots=3)
    buf = memoryview(layout.build_buffer(write_idx=0))
    result = acquire_slot(buf, layout, last_write_idx=1000, last_version=0)
    assert result.state == SlotState.NO_FRAME


# ---------------------------------------------------------------------------
# v0.6: slot meta, sender_pid, receiver messages
# ---------------------------------------------------------------------------


def test_publish_writes_slot_meta_to_the_published_slot_only() -> None:
    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    before = bytes(buf)
    publish_frame(
        buf, layout, write_idx=5, host_timestamp=2.5, producer_frame=1234, source_timestamp_us=99, stream_id=7
    )
    slot = (5 - 1) % 3
    assert read_slot_meta(buf, layout, slot) == SlotMeta(2.5, 1234, 99, 7, 0)
    changed = [i for i, (a, b) in enumerate(zip(before, bytes(buf))) if a != b]
    meta = layout.slot_meta_offset(slot)
    for off in changed:
        in_meta = meta <= off < meta + SLOT_META_SIZE
        in_write_idx = WRITE_IDX_OFFSET <= off < WRITE_IDX_OFFSET + WRITE_IDX_SIZE
        assert in_meta or in_write_idx, f"publish_frame wrote byte {off}"


def test_acquire_returns_slot_meta_of_its_slot() -> None:
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    for w in range(1, 4):
        publish_frame(buf, layout, write_idx=w, host_timestamp=float(w), producer_frame=100 + w, stream_id=3)
    result = acquire_slot(buf, layout, last_write_idx=0, last_version=0)
    assert result.slot == 0  # (3 - 1) % 2
    assert result.slot_meta == SlotMeta(3.0, 103, 0, 3, 0)
    # The other slot still holds frame 2.
    assert read_slot_meta(buf, layout, 1).producer_frame == 102


def test_publish_wraps_out_of_range_meta_values() -> None:
    layout = SHMLayout(num_slots=1)
    buf = _make_buf(layout)
    publish_frame(buf, layout, write_idx=1, host_timestamp=0.0, producer_frame=-1, stream_id=-1)
    meta = read_slot_meta(buf, layout, 0)
    assert meta.producer_frame == 2**64 - 1
    assert meta.stream_id == 2**32 - 1


def test_publish_frame_without_slot_meta_writes_not_set() -> None:
    """Slot meta the sender does not pass reads back as 0, the protocol's "not set"."""
    layout = SHMLayout(num_slots=1)
    buf = _make_buf(layout)
    publish_frame(buf, layout, write_idx=1, host_timestamp=1.5)
    assert read_slot_meta(buf, layout, 0) == SlotMeta(1.5, 0, 0, 0, 0)


def test_publish_frame_keeps_slot_meta_at_its_range_limits() -> None:
    """The largest values each field holds (u64, u64, u32) are written unchanged."""
    u64_max, u32_max = 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF
    layout = SHMLayout(num_slots=1)
    buf = _make_buf(layout)
    publish_frame(
        buf,
        layout,
        write_idx=1,
        host_timestamp=0.0,
        producer_frame=u64_max,
        source_timestamp_us=u64_max,
        stream_id=u32_max,
    )
    assert read_slot_meta(buf, layout, 0) == SlotMeta(0.0, u64_max, u64_max, u32_max, 0)


def test_sender_pid_round_trip_and_build_buffer() -> None:
    layout = SHMLayout(num_slots=2)
    assert read_sender_pid(memoryview(layout.build_buffer())) == 0
    buf = memoryview(layout.build_buffer(sender_pid=4242))
    assert read_sender_pid(buf) == 4242
    write_sender_pid(buf, 0x1_0000_0007)  # wider than 32 bits: low word kept
    assert read_sender_pid(buf) == 7


def test_is_same_process_sender() -> None:
    assert is_same_process_sender(1234, 1234)
    assert not is_same_process_sender(1234, 99)
    assert not is_same_process_sender(0, 0)  # 0 = unknown sender: never "same"
    assert is_same_process_sender(7, 0x1_0000_0007)  # pid compared as u32


def test_is_same_process_sender_lower_sender_pid_is_another_process() -> None:
    assert not is_same_process_sender(99, 1234)


def test_protocol_mismatch_message_names_v05() -> None:
    assert protocol_mismatch_message(PROTOCOL_MAGIC_V05) == (
        "sender uses protocol v0.5 (cuda-link 1.x); this receiver needs v0.6"
    )
    other = protocol_mismatch_message(0xDEADBEEF)
    assert "0xDEADBEEF" in other
    assert "unrelated process" in other


def test_protocol_mismatch_message_zeroed_segment_is_not_v05() -> None:
    """A zeroed segment (magic 0, below both magics) is an unrelated process, not a v0.5 sender."""
    msg = protocol_mismatch_message(0)
    assert "0x00000000" in msg
    assert "unrelated process" in msg


def test_protocol_mismatch_message_names_v05_magic_read_from_the_segment() -> None:
    """The receiver passes the magic it read from SHM, an int equal to PROTOCOL_MAGIC_V05 but not the same object."""
    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    buf[0:4] = b"DPIC"  # "CIPD", the v0.5 magic, little-endian on the wire
    msg = protocol_mismatch_message(read_magic(buf))
    assert msg == "sender uses protocol v0.5 (cuda-link 1.x); this receiver needs v0.6"


# ---------------------------------------------------------------------------
# Header write helpers and the slot limit
# ---------------------------------------------------------------------------


def test_write_header_writes_magic_num_slots_zero_write_idx_and_pid() -> None:
    from cuda_link.shm_protocol import write_header

    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    buf[:SHM_HEADER_SIZE] = b"\xff" * SHM_HEADER_SIZE  # stale bytes from an earlier session

    write_header(buf, 3, 4321)

    assert read_magic(buf) == PROTOCOL_MAGIC
    assert read_num_slots(buf) == 3
    assert read_write_idx(buf) == 0
    assert read_sender_pid(buf) == 4321


def test_write_header_leaves_the_version_for_bump_version() -> None:
    """The sender bumps the version last; write_header must not move it."""
    from cuda_link.shm_protocol import VERSION_OFFSET, VERSION_SIZE, read_version, write_header

    layout = SHMLayout(num_slots=2)
    buf = _make_buf(layout)
    buf[VERSION_OFFSET : VERSION_OFFSET + VERSION_SIZE] = (7).to_bytes(VERSION_SIZE, "little")

    write_header(buf, 2, 1)

    assert read_version(buf) == 7


def test_clear_slot_zeroes_one_slot_only() -> None:
    from cuda_link.shm_protocol import clear_slot

    layout = SHMLayout(num_slots=3)
    buf = _make_buf(layout)
    buf[:] = b"\xaa" * len(buf)

    clear_slot(buf, layout, 1)

    base = layout.slot_offset(1)
    assert bytes(buf[base : base + SLOT_SIZE]) == bytes(SLOT_SIZE)
    assert bytes(buf[layout.slot_offset(0) : base]) == b"\xaa" * SLOT_SIZE
    assert bytes(buf[base + SLOT_SIZE : base + 2 * SLOT_SIZE]) == b"\xaa" * SLOT_SIZE


@pytest.mark.parametrize(
    ("num_slots", "valid"),
    [(0, False), (1, True), (10, True), (11, False), (-1, False)],
    ids=["zero", "lowest", "highest", "one-above", "negative"],
)
def test_is_valid_num_slots_bounds(num_slots: int, valid: bool) -> None:
    from cuda_link.shm_protocol import MAX_SLOTS, is_valid_num_slots

    assert MAX_SLOTS == 10
    assert is_valid_num_slots(num_slots) is valid
