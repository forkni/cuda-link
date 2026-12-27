"""TDSender's grow-safety guard.

After a dtype-grow reopen (e.g. uint8 -> float32), TD may not have reallocated its
source texture yet, so top_op.cuda_memory() still gives a block of the OLD (smaller) size on
the very frame that follows the reopen. The guard compares the data size of the new stream with
the size of that block: if the block is too small, the frame is skipped and a force-cook is
issued to nudge TD into reallocating.

On a dtype-SHRINK (e.g. float32 -> uint8) the block is larger than the frame, so the guard never
fires -- the shrink path is always unblocked, and reads only the valid front region
of the still-oversized allocation.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Callable

import pytest
from fakes.sender_rig import SenderRig, Source, sender_rigs


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


def test_grow_reopen_then_skip_when_the_block_is_old(make_rig: Callable[..., SenderRig]) -> None:
    rig = make_rig(Source("rgba8fixed"))
    rig.open()
    assert rig.cook() is True

    rig.source.show("rgba32float", reallocated=False)
    assert rig.cook() is False, "The block is still the smaller uint8 one: the frame must be skipped."
    assert rig.source.cook_calls == [True], "Skipped frame must force-cook the source TOP to nudge reallocation."
    assert (rig.header().bits_per_comp, rig.header().data_size) == (32, 64 * 64 * 4 * 4), "The stream is reopened."

    rig.source.show(reallocated=True)
    assert rig.cook() is True, "Once the block has the new size, the frame must publish normally."
    assert rig.rings_made == 2


def test_shrink_reopen_never_skips(make_rig: Callable[..., SenderRig]) -> None:
    rig = make_rig(Source("rgba32float"))
    rig.open()
    assert rig.cook() is True

    rig.source.show("rgba8fixed", reallocated=False)
    assert rig.cook() is True, "A block that is too large is safe: only its valid front region is read."
    assert rig.source.cook_calls == [], "Shrink path must not force-cook."
    assert (rig.header().bits_per_comp, rig.header().data_size) == (8, 64 * 64 * 4)
