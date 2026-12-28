"""TDPixelFormat: TD pixel format names <-> the wire format, both directions in one table."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import TDPixelFormat
from Importer import Format
from SHMProtocol import FLAGS_BGRA, FLAGS_FLOAT16_SOURCE, FLAGS_MONO_ALPHA, DtypeCodec

# name -> (dtype, channels, flags on the wire, the name the receiver gives the Script TOP)
# The last column differs from the first for 1-channel names: the receiver cannot tell
# "mono" from "a" (no flag carries it) and labels both "r...".
_CASES: dict[str, tuple[str, int, int, str]] = {
    "rgba32float": ("float32", 4, 0, "rgba32float"),
    "rgba16fixed": ("uint16", 4, 0, "rgba16fixed"),
    "rgba8fixed": ("uint8", 4, FLAGS_BGRA, "rgba8fixed"),
    "rg32float": ("float32", 2, 0, "rg32float"),
    "rg16fixed": ("uint16", 2, 0, "rg16fixed"),
    "rg8fixed": ("uint8", 2, 0, "rg8fixed"),
    "mono32float": ("float32", 1, 0, "r32float"),
    "mono16fixed": ("uint16", 1, 0, "r16fixed"),
    "mono8fixed": ("uint8", 1, 0, "r8fixed"),
    "a32float": ("float32", 1, 0, "r32float"),
    "a16fixed": ("uint16", 1, 0, "r16fixed"),
    "a8fixed": ("uint8", 1, 0, "r8fixed"),
    "monoalpha32float": ("float32", 2, FLAGS_MONO_ALPHA, "monoalpha32float"),
    "monoalpha16fixed": ("uint16", 2, FLAGS_MONO_ALPHA, "monoalpha16fixed"),
    "monoalpha8fixed": ("uint8", 2, FLAGS_MONO_ALPHA, "monoalpha8fixed"),
}


def test_cases_cover_every_shareable_name() -> None:
    shareable = set(TDPixelFormat.NAME_TO_DTYPE) - set(TDPixelFormat.F16_CONVERT_TARGET)
    assert set(_CASES) == shareable


@pytest.mark.parametrize("name", sorted(_CASES), ids=sorted(_CASES))
def test_name_to_wire_and_back(name: str) -> None:
    dtype, channels, flags, receiver_name = _CASES[name]

    assert TDPixelFormat.to_wire(name) == (dtype, channels, flags)

    kind, bits, dtype_flags = DtypeCodec.encode(dtype)
    on_wire = replace(Format.from_overrides((2, 2, channels), dtype), kind=kind, bits=bits, flags=flags | dtype_flags)
    assert TDPixelFormat.to_name(on_wire) == receiver_name


@pytest.mark.parametrize(
    "name", ["", "useinput", "rgb10a2fixed", "rgba11float"], ids=["empty", "useinput", "10bit", "11bit"]
)
def test_unmapped_name_has_no_wire_format(name: str) -> None:
    assert TDPixelFormat.to_wire(name) is None
    # The Status text then shows what the CUDA memory says.
    assert TDPixelFormat.label(name, "uint8", 4) == "uint8 4ch"


def test_label_of_a_mapped_name_is_the_name() -> None:
    assert TDPixelFormat.label("rgba16fixed", "uint16", 4) == "rgba16fixed"


@pytest.mark.parametrize(
    "f16_name", sorted(TDPixelFormat.F16_CONVERT_TARGET), ids=sorted(TDPixelFormat.F16_CONVERT_TARGET)
)
def test_float16_share_target_is_the_float32_twin(f16_name: str) -> None:
    """The wire format of the target comes from the hand-written table, not from to_wire's helpers."""
    target = TDPixelFormat.F16_CONVERT_TARGET[f16_name]
    f16_dtype, f16_channels = TDPixelFormat.NAME_TO_DTYPE[f16_name]

    assert f16_dtype == "float16"
    assert target == f16_name.replace("16float", "32float")
    dtype, channels, flags, _ = _CASES[target]
    assert (dtype, channels) == ("float32", f16_channels)
    assert TDPixelFormat.to_wire(target) == (dtype, channels, flags)


@pytest.mark.parametrize(
    ("channels", "flags", "receiver_name"),
    [
        (4, 0, "rgba16float"),
        (2, 0, "rg16float"),
        (1, 0, "r16float"),
        (2, FLAGS_MONO_ALPHA, "monoalpha16float"),
    ],
    ids=["rgba", "rg", "mono", "monoalpha"],
)
def test_a_float16_source_gets_a_16_bit_name_on_the_receiver(channels: int, flags: int, receiver_name: str) -> None:
    """The stream is float32, and the flag says that the source TOP was float16."""
    kind, bits, _ = DtypeCodec.encode("float32")
    fmt = Format.from_overrides((2, 2, channels), "float32")

    on_wire = replace(fmt, kind=kind, bits=bits, flags=flags | FLAGS_FLOAT16_SOURCE)

    assert TDPixelFormat.to_name(on_wire) == receiver_name


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "float16"], ids=["uint8", "uint16", "float16"])
def test_the_float16_flag_changes_only_a_float32_stream(dtype: str) -> None:
    kind, bits, _ = DtypeCodec.encode(dtype)
    plain = replace(Format.from_overrides((2, 2, 4), dtype), kind=kind, bits=bits, flags=0)

    flagged = replace(plain, flags=FLAGS_FLOAT16_SOURCE)

    assert TDPixelFormat.to_name(flagged) == TDPixelFormat.to_name(plain)


def test_bgra_flag_follows_the_frame_not_the_name() -> None:
    """An unmapped name on a 4-channel uint8 frame still gets FLAGS_BGRA."""
    assert TDPixelFormat.channel_flags("useinput", 4, "uint8") == FLAGS_BGRA
    assert TDPixelFormat.channel_flags("useinput", 4, "uint16") == 0
    assert TDPixelFormat.channel_flags("useinput", 3, "uint8") == 0


@pytest.mark.parametrize(
    ("size", "dtype"),
    [(12, "uint8"), (24, "uint16"), (48, "float32"), (36, None), (25, None), (0, None), (None, None)],
    ids=["1_byte", "2_bytes", "4_bytes", "3_bytes", "not_exact", "empty", "no_size"],
)
def test_dtype_of_a_block_size(size: int | None, dtype: str | None) -> None:
    """2 bytes are uint16: cudaMemory() shares no float16."""
    assert TDPixelFormat.dtype_of_size(12, size) == dtype
    assert TDPixelFormat.dtype_of_size(0, size) is None


@pytest.mark.parametrize(
    ("width", "size"),
    [(0, 0), (0, 64), (4, 0), (4, None)],
    ids=["nothing", "no_width", "no_bytes", "no_size"],
)
def test_an_empty_block_has_no_wire_format(width: int, size: int | None) -> None:
    cm = SimpleNamespace(width=width, height=4, channels=4, size=size, data_type=SimpleNamespace(name="uint8"))
    assert TDPixelFormat.resolve("useinput", cm) is None


def test_the_format_says_where_it_comes_from() -> None:
    """The Sender chooses its log line with it."""

    def source(name: str, channels: int, size: int) -> str:
        fmt = TDPixelFormat.resolve(name, SimpleNamespace(width=4, height=4, channels=channels, size=size))
        assert fmt is not None
        return fmt.source

    assert source("rgba16float", 4, 16 * 16) == "name"
    assert source("useinput", 4, 16 * 4) == "memory"
    assert source("useinput", 1, 16 * 16) == "padding"


def test_engines_use_the_one_mapping() -> None:
    """The names in the two engines are the TDPixelFormat objects, not copies."""
    import TDReceiver
    import TDSender

    assert TDSender._F16_CONVERT_TARGET is TDPixelFormat.F16_CONVERT_TARGET
    assert TDSender._resolve_format is TDPixelFormat.resolve
    assert TDReceiver.td_format_string is TDPixelFormat.to_name
