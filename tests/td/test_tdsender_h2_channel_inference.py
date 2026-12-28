"""TDSender's H2 physical-channel inference.

TD may report cm.channels=1 (logical mono) for a source TOP while the underlying CUDA
allocation is actually RGBA-padded (4-channel) -- e.g. a mono float32 TOP: cm.channels=1
but cm.size == W*H*4 comps*4 bytes. When the resolved dtype/channel byte count doesn't
match cm.size AND no pixelFormatName override is active (see
test_tdsender_pixelformat_override.py), TDPixelFormat.resolve() reinterprets the buffer as
4-channel then 2-channel before giving up. This block only fires as a *defensive*
fallback (H2) after the primary resolution path and the override both fail to explain
the byte count.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fakes.sender_rig import SenderRig, sender_rigs

from cuda_link.shm_protocol import DtypeCodec

_PIXELS = 64 * 64


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Generator[SenderRig, None, None]:
    for make_rig in sender_rigs(monkeypatch):
        yield make_rig()


def test_infers_rgba_padded_mono(rig: SenderRig) -> None:
    """One channel is reported, and the block has the size of four float32 channels."""
    rig.source.show_unnamed("32-bit float (R)", channels=1, block_size=_PIXELS * 4 * 4)
    rig.open()

    assert rig.cook() is True, "The block has the size of the inferred frame: nothing to skip."
    header = rig.header()
    assert DtypeCodec.decode(header.format_kind, header.bits_per_comp, header.flags) == "float32"
    assert header.num_comps == 4, "The 4 physical channels, not the logical one."
    assert len(rig.logged("inferring 4ch float32")) == 1

    assert rig.cook() is True
    assert len(rig.logged("inferring")) == 1, "The same geometry again must not log again."


def test_unsupported_bytes_per_pixel_skips_and_warns_once(rig: SenderRig) -> None:
    """3 bytes for each pixel is no dtype at 1, 2 or 4 channels."""
    rig.source.show_unnamed("32-bit float (R)", channels=1, block_size=_PIXELS * 3)
    for _ in range(3):
        assert rig.cook() is False, "Unsupported bytes-per-pixel must skip the frame."
    assert len(rig.logged("Unsupported bytes-per-pixel")) == 1

    rig.source.show("rgba8fixed")
    rig.open()
    assert rig.cook() is True
    rig.source.show_unnamed("32-bit float (R)", channels=1, block_size=_PIXELS * 3)
    assert rig.cook() is False
    assert len(rig.logged("Unsupported bytes-per-pixel")) == 2, "After a good frame it is a new fault."
