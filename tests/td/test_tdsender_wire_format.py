"""The wire format that the .tox Sender takes for a source: one table for both cook paths.

The Sender takes the format at its first cook, when it opens the stream, and again at each frame,
when it looks for a change. Both must take the same one. If they do not, the first cook opens a
stream that the next frame closes again, and each receiver connects two times.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from types import SimpleNamespace

import pytest
from fakes.sender_rig import SenderRig, Source, sender_rigs
from SHMProtocol import FLAGS_BGRA, FLAGS_FLOAT16_SOURCE, FLAGS_MONO_ALPHA, DtypeCodec
from TDPixelFormat import F16_CONVERT_TARGET, NAME_TO_DTYPE

_PIXELS = 64 * 64

# A mapped name decides alone: (dtype, channels, flags).
_NAMED = {
    "rgba32float": ("float32", 4, 0),
    "rgba16fixed": ("uint16", 4, 0),
    "rgba8fixed": ("uint8", 4, FLAGS_BGRA),
    "rg32float": ("float32", 2, 0),
    "rg16fixed": ("uint16", 2, 0),
    "rg8fixed": ("uint8", 2, 0),
    "mono32float": ("float32", 1, 0),
    "mono16fixed": ("uint16", 1, 0),
    "mono8fixed": ("uint8", 1, 0),
    "a32float": ("float32", 1, 0),
    "a16fixed": ("uint16", 1, 0),
    "a8fixed": ("uint8", 1, 0),
    "monoalpha32float": ("float32", 2, FLAGS_MONO_ALPHA),
    "monoalpha16fixed": ("uint16", 2, FLAGS_MONO_ALPHA),
    "monoalpha8fixed": ("uint8", 2, FLAGS_MONO_ALPHA),
    "rgba16float": ("float32", 4, FLAGS_FLOAT16_SOURCE),
    "rg16float": ("float32", 2, FLAGS_FLOAT16_SOURCE),
    "mono16float": ("float32", 1, FLAGS_FLOAT16_SOURCE),
    "a16float": ("float32", 1, FLAGS_FLOAT16_SOURCE),
    "monoalpha16float": ("float32", 2, FLAGS_FLOAT16_SOURCE | FLAGS_MONO_ALPHA),
}

# For another name the CUDA memory decides:
# id: (name, channels, bytes for each pixel, data_type, (dtype, channels, flags)).
_UNNAMED = {
    "uint8": ("useinput", 4, 4, "uint8", ("uint8", 4, FLAGS_BGRA)),
    "uint16": ("useinput", 4, 8, "uint16", ("uint16", 4, 0)),
    "float32": ("useinput", 4, 16, "float32", ("float32", 4, 0)),
    "empty_name": ("", 4, 4, "uint8", ("uint8", 4, FLAGS_BGRA)),
    "two_channels": ("useinput", 2, 2, "uint8", ("uint8", 2, 0)),
    "one_channel": ("useinput", 1, 2, "uint16", ("uint16", 1, 0)),
    "monoalpha": ("monoalpha_new", 2, 8, "float32", ("float32", 2, FLAGS_MONO_ALPHA)),
    "no_data_type": ("useinput", 4, 16, None, ("float32", 4, 0)),
    "old_smaller_data_type": ("useinput", 4, 16, "uint8", ("float32", 4, 0)),
    "old_larger_data_type": ("useinput", 4, 4, "float32", ("uint8", 4, FLAGS_BGRA)),
    "unknown_data_type": ("useinput", 4, 4, "float64", ("uint8", 4, FLAGS_BGRA)),
    "same_size_float16": ("useinput", 4, 8, "float16", ("float16", 4, 0)),
    "same_size_int8": ("useinput", 4, 4, "int8", ("int8", 4, 0)),
    # The block has more channels than cudaMemory() reports, or fewer.
    "padded_mono_float32": ("useinput", 1, 16, "float32", ("float32", 4, 0)),
    "padded_mono_uint16": ("useinput", 1, 8, "uint16", ("uint16", 4, 0)),
    "padded_mono_uint8": ("useinput", 1, 4, "uint8", ("float32", 1, 0)),  # 4 bytes for one channel
    "padded_rg_float32": ("useinput", 2, 16, "float32", ("float32", 4, 0)),
    "fewer_channels": ("useinput", 4, 2, "uint8", ("uint8", 2, 0)),
}

# No dtype has this size with 1, 2 or 4 channels.
_NOT_SHARED = {"3_bytes": (1, 3), "7_bytes": (3, 7)}


def _show(source: Source, name: str, channels: int, block_size: int, data_type: str | None) -> None:
    source.show_memory(name, channels, block_size, SimpleNamespace(name=data_type) if data_type else None)


def _wire(rig: SenderRig) -> tuple[str, int, int]:
    """dtype, channels and flags, as a receiver reads them."""
    header = rig.header()
    return DtypeCodec.decode(header.format_kind, header.bits_per_comp, header.flags), header.num_comps, header.flags


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


@pytest.fixture
def running(make_rig: Callable[..., SenderRig]) -> SenderRig:
    """A stream of another size, so that each case is a change and opens a new one."""
    rig = make_rig(Source("rgba8fixed", width=32, height=32))
    rig.open()
    assert rig.cook() is True
    rig.source.show(width=64, height=64)
    return rig


def test_the_table_has_each_name() -> None:
    assert set(_NAMED) == set(NAME_TO_DTYPE)
    assert set(F16_CONVERT_TARGET) <= set(_NAMED)


@pytest.mark.parametrize("block", ["its_size", "old_small_block", "old_large_block"])
@pytest.mark.parametrize("name", _NAMED)
class TestNamedFormat:
    """The size of the block does not count: after a format change it can be the one before."""

    @staticmethod
    def _case(source: Source, name: str, block: str) -> tuple[str, int, int]:
        dtype, channels, _flags = want = _NAMED[name]
        size = {"its_size": channels * DtypeCodec.itemsize(dtype), "old_small_block": 1, "old_large_block": 16}[block]
        _show(source, name, channels, _PIXELS * size, None)
        return want

    def test_at_a_change(self, running: SenderRig, name: str, block: str) -> None:
        want = self._case(running.source, name, block)
        running.cook()
        assert _wire(running) == want

    def test_at_the_first_cook(self, make_rig: Callable[..., SenderRig], name: str, block: str) -> None:
        rig = make_rig()
        want = self._case(rig.source, name, block)
        rig.open()
        assert _wire(rig) == want
        rig.cook()
        assert rig.rings_made == 1


@pytest.mark.parametrize("case", _UNNAMED)
class TestFormatOfTheMemory:
    @staticmethod
    def _case(source: Source, case: str) -> tuple[str, int, int]:
        name, channels, pixel_bytes, data_type, want = _UNNAMED[case]
        _show(source, name, channels, _PIXELS * pixel_bytes, data_type)
        return want

    def test_at_a_change(self, running: SenderRig, case: str) -> None:
        want = self._case(running.source, case)
        assert running.cook() is True, running.logs
        assert _wire(running) == want

    def test_at_the_first_cook(self, make_rig: Callable[..., SenderRig], case: str) -> None:
        rig = make_rig()
        want = self._case(rig.source, case)
        rig.open()
        assert _wire(rig) == want
        assert rig.cook() is True
        assert rig.rings_made == 1


@pytest.mark.parametrize("case", _NOT_SHARED)
class TestMemoryWithNoFormat:
    def test_at_a_change(self, running: SenderRig, case: str) -> None:
        """The frame does not go out, and the stream stays as it was."""
        before = _wire(running)
        channels, pixel_bytes = _NOT_SHARED[case]
        _show(running.source, "useinput", channels, _PIXELS * pixel_bytes, None)
        for _ in range(3):  # also when the source stays as it is
            assert running.cook() is False
        assert running.rings_made == 1
        assert _wire(running) == before

    def test_at_the_first_cook(self, make_rig: Callable[..., SenderRig], case: str) -> None:
        """No stream opens before there is a frame that can go out."""
        rig = make_rig()
        channels, pixel_bytes = _NOT_SHARED[case]
        _show(rig.source, "useinput", channels, _PIXELS * pixel_bytes, None)
        for _ in range(3):
            assert rig.cook() is False
        assert rig.rings_made == 0
        assert len(rig.logged("Unsupported bytes-per-pixel")) == 1
        assert rig.errors()[-1] == "Source CUDA memory fits no pixel format"

        rig.source.show("rgba8fixed")
        rig.open()
        assert rig.host.status_calls[-1][0] == "clear", "the error goes when the stream opens"
        assert rig.cook() is True


@pytest.mark.parametrize(
    ("channels", "pixel_bytes", "data_type", "want"),
    [
        (4, 16, "uint8", ("float32", 4, 0)),
        (2, 4, "uint8", ("uint16", 2, 0)),
        (4, 4, "int8", ("int8", 4, 0)),
    ],
    ids=["size", "channels", "data_type"],
)
def test_one_change_of_the_memory_is_enough(
    make_rig: Callable[..., SenderRig], channels: int, pixel_bytes: int, data_type: str, want: tuple[str, int, int]
) -> None:
    """A running source with an unknown name changes only its block size, channels or data_type."""
    rig = make_rig()
    _show(rig.source, "useinput", 4, _PIXELS * 4, "uint8")
    rig.open()
    assert rig.cook() is True

    _show(rig.source, "useinput", channels, _PIXELS * pixel_bytes, data_type)
    assert rig.cook() is True
    assert _wire(rig) == want


def test_a_data_type_without_a_name(make_rig: Callable[..., SenderRig]) -> None:
    rig = make_rig()
    rig.source.show_memory("useinput", 4, _PIXELS * 8, object())
    rig.open()
    assert _wire(rig) == ("uint16", 4, 0)


@pytest.mark.parametrize(
    ("buffer_size", "dtype"),
    [(None, "uint8"), (_PIXELS * 4, "uint8"), (_PIXELS * 8, "uint16"), (_PIXELS * 16 + 256, "float32"), (100, "uint8")],
    ids=["no_size", "uint8", "uint16", "a_little_larger", "no_fit"],
)
def test_initialize_guesses_from_the_buffer_size(
    make_rig: Callable[..., SenderRig], buffer_size: int | None, dtype: str
) -> None:
    """CUDAIPCExtension and older callers open the stream before there is a frame."""
    rig = make_rig()
    assert rig.engine.initialize(64, 64, 4, buffer_size, extra_flags=FLAGS_FLOAT16_SOURCE) is True
    assert _wire(rig) == (dtype, 4, FLAGS_FLOAT16_SOURCE)


def test_the_log_tells_a_change_of_the_name_once(make_rig: Callable[..., SenderRig]) -> None:
    """Only while the CUDA memory still has the old format, and not at the first cook."""
    rig = make_rig()
    rig.source.show("rgba16fixed", reallocated=False)
    rig.open()
    rig.cook()
    assert not rig.logged("pixelFormatName changed")

    rig.source.show("rgba8fixed")
    assert rig.cook() is True
    assert not rig.logged("pixelFormatName changed"), "the memory has the new format already"

    rig.source.show("rgba16fixed", reallocated=False)
    rig.cook()
    rig.source.show(height=32)
    rig.cook()
    assert len(rig.logged("pixelFormatName changed")) == 1
