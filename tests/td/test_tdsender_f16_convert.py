"""
TDSender float16 sources: shared as float32 via cudaMemory(pixelFormat=...).

TD's cudaMemory() rejects every float16 texture, but converts on the GPU when asked for
a 32-bit float target (pixel-format matrix probe, TD 2025.33230). The Sender requests
the matching *32float name on every cudaMemory() call and publishes a float32 stream with
FLAGS_FLOAT16_SOURCE, so a TouchDesigner receiver can make a 16-bit texture (ADR-0020).
A float16 source whose pixelFormatName is unmapped still takes the skip + warning path.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fakes.sender_rig import SenderRig, sender_rigs

from cuda_link.shm_protocol import FLAGS_FLOAT16_SOURCE, FLAGS_MONO_ALPHA, DtypeCodec


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Generator[SenderRig, None, None]:
    for make_rig in sender_rigs(monkeypatch):
        yield make_rig()


def _wire(rig: SenderRig) -> tuple[str, int, int]:
    """dtype, channels and flags, as a receiver reads them."""
    header = rig.header()
    return DtypeCodec.decode(header.format_kind, header.bits_per_comp, header.flags), header.num_comps, header.flags


@pytest.mark.parametrize(
    ("source", "target", "channels", "flags"),
    [
        ("rgba16float", "rgba32float", 4, FLAGS_FLOAT16_SOURCE),
        ("rg16float", "rg32float", 2, FLAGS_FLOAT16_SOURCE),
        ("mono16float", "mono32float", 1, FLAGS_FLOAT16_SOURCE),
        ("a16float", "a32float", 1, FLAGS_FLOAT16_SOURCE),
        ("monoalpha16float", "monoalpha32float", 2, FLAGS_FLOAT16_SOURCE | FLAGS_MONO_ALPHA),
    ],
    ids=["rgba", "rg", "mono", "a", "monoalpha"],
)
def test_float16_source_exports_as_float32(rig: SenderRig, source: str, target: str, channels: int, flags: int) -> None:
    rig.source.show(source)
    rig.open()
    assert rig.cook() is True

    assert rig.rings_made == 1, "the first open already has the right flags"
    assert _wire(rig) == ("float32", channels, flags)
    assert [pf for _, pf in rig.source.cuda_memory_calls] == [target, target]
    assert not any(kind == "warning" for kind, _ in rig.host.status_calls)


def test_unmapped_float16_name_is_still_rejected(rig: SenderRig) -> None:
    # "useinput" has no float32 target to request, so the display-string check rejects it.
    rig.source.show_unnamed("16-bit float (RGBA)", channels=4, block_size=64 * 64 * 4 * 4)

    assert rig.cook() is False
    assert rig.cook() is False
    assert rig.source.cuda_memory_calls == []
    assert any(kind == "warning" for kind, _ in rig.host.status_calls)


def test_supported_source_requests_no_conversion(rig: SenderRig) -> None:
    rig.source.show("rgba32float")
    rig.open()
    assert rig.cook() is True

    assert [pf for _, pf in rig.source.cuda_memory_calls] == [None, None]
    assert _wire(rig) == ("float32", 4, 0)


@pytest.mark.parametrize(
    ("before", "after", "flags"),
    [("rgba32float", "rgba16float", FLAGS_FLOAT16_SOURCE), ("rgba16float", "rgba32float", 0)],
    ids=["to_float16", "to_float32"],
)
def test_switch_between_float16_and_float32_tells_the_receivers(
    rig: SenderRig, before: str, after: str, flags: int
) -> None:
    """The data is float32 in both cases; only a new stream header carries the changed flag."""
    rig.source.show(before)
    rig.open()
    assert rig.cook() is True

    rig.source.show(after)
    assert rig.cook() is True

    assert rig.rings_made == 2
    assert _wire(rig) == ("float32", 4, flags)
