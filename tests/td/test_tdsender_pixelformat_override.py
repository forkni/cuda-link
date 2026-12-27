"""TDSender's pixelFormatName override.

TD's pixelFormatName is the immediate, authoritative format signal -- it updates the
instant the source format changes, whereas cm.size/cm.data_type can lag behind (most
notably on a dtype-SHRINK, where the old, larger CUDA allocation persists until TD
reallocates). When pixelFormatName maps to a known dtype/channel pair, export_frame
publishes that pair -- even when cm.size disagrees -- and the H2 physical-channel inference
(test_tdsender_h2_channel_inference.py) does not run, since H2 would wrongly derive a stale
dtype from the lagging cm.size.
"""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fakes.sender_rig import SenderRig, sender_rigs


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Generator[SenderRig, None, None]:
    for make_rig in sender_rigs(monkeypatch):
        yield make_rig()


def test_override_wins_over_stale_cm_size(rig: SenderRig) -> None:
    """The name says uint16 with 4 channels, and the block still has the size of the uint8 frame.
    From that size alone, H2 would derive 2 channels of uint16."""
    rig.open()
    assert rig.cook() is True

    rig.source.show("rgba16fixed", reallocated=False)
    rig.cook()

    assert (rig.header().bits_per_comp, rig.header().num_comps) == (16, 4)
    assert not rig.logged("inferring")


def test_unmapped_name_is_ignored(rig: SenderRig) -> None:
    """'useinput' (and any name that is not in the table) says nothing: the block size decides."""
    rig.source.show_unnamed("8-bit fixed (RGBA)", channels=4, block_size=64 * 64 * 4)
    rig.open()

    assert rig.cook() is True
    assert (rig.header().bits_per_comp, rig.header().num_comps) == (8, 4)


def test_transition_logged_once(rig: SenderRig) -> None:
    rig.open()
    assert rig.cook() is True
    assert not rig.logged("pixelFormatName changed")

    rig.source.show("rgba16fixed", reallocated=False)
    rig.cook()
    assert len(rig.logged("pixelFormatName changed")) == 1

    rig.source.show(reallocated=True)
    assert rig.cook() is True
    assert len(rig.logged("pixelFormatName changed")) == 1
