"""
The .tox Receiver after a restart of its sender: the format, the TOP updates and the conversion.

test_receiver_rules.py holds the rules of the restart itself (old ring first, first frame is new).
Here is what TouchDesigner gets: the CUDAMemoryShape and the pending updates of the Script TOP. A
texture that keeps the old pixel format is filled in part only (uint16 -> float32 fills half).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fakes.receiver_rig import SECOND_PID, ToxRig, tox_rig

from cuda_link.importer import Format
from cuda_link.shm_protocol import FLAGS_MONO_ALPHA, Metadata, SHMLayout

np = pytest.importorskip("numpy")


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


def _take_updates(rig: ToxRig) -> tuple[tuple | None, str | None]:
    return rig.engine.consume_pending_resolution(), rig.engine.consume_pending_format()


# ---------------------------------------------------------------------------
# The pending updates of the Script TOP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "resolution", "pixel_format"),
    [
        pytest.param({"dtype": "float32"}, {"dtype": "float32"}, None, None, id="same"),
        pytest.param({"dtype": "float32"}, {"dtype": "uint8"}, None, "rgba8fixed", id="float32-to-uint8"),
        pytest.param({"dtype": "float32"}, {"dtype": "uint16"}, None, "rgba16fixed", id="float32-to-uint16"),
        pytest.param({"dtype": "uint16"}, {"dtype": "uint16", "shape": (4, 8, 1)}, None, "r16fixed", id="rgba-to-mono"),
        pytest.param(
            {"dtype": "float32", "shape": (4, 8, 2)},
            {"dtype": "float32", "shape": (4, 8, 2), "flags": FLAGS_MONO_ALPHA},
            None,
            "monoalpha32float",
            id="rg-to-mono-alpha",
        ),
        pytest.param({"dtype": "uint8"}, {"dtype": "uint8", "shape": (16, 32, 4)}, (32, 16), None, id="size"),
    ],
)
def test_a_restart_updates_what_changed(
    rig: ToxRig, before: dict, after: dict, resolution: tuple | None, pixel_format: str | None
) -> None:
    rig.connect(**before)
    _take_updates(rig)

    rig.restart(pid=SECOND_PID, tag=2, **after)

    assert _take_updates(rig) == (resolution, pixel_format)
    assert _take_updates(rig) == (None, None)  # each update is given once


def test_no_update_is_pending_before_the_first_connect(rig: ToxRig) -> None:
    assert _take_updates(rig) == (None, None)


# ---------------------------------------------------------------------------
# What the next frames use
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "shape_dtype"), [("uint8", np.uint8), ("float16", np.float32)], ids=["uint8", "float16"]
)
def test_a_restart_makes_a_new_cuda_shape(rig: ToxRig, dtype: str, shape_dtype: type) -> None:
    rig.connect(dtype="float32")

    rig.restart(pid=SECOND_PID, tag=2, dtype=dtype, shape=(16, 32, 4))

    shape = rig.host.cuda_shapes[-1]
    assert len(rig.host.cuda_shapes) == 2
    assert (shape.width, shape.height, shape.numComps, shape.dataType) == (32, 16, 4, shape_dtype)
    assert rig.engine.get_stats()["rx_resolution"] == "32x16x4"


def test_a_restart_keeps_the_stream_and_the_segment(rig: ToxRig) -> None:
    rig.connect()
    segment = rig.engine.shm_handle

    rig.restart(pid=SECOND_PID, tag=2)

    assert rig.engine.shm_handle is segment
    assert (rig.cuda.streams_created, len(rig.cuda.streams)) == (1, 1)


def test_a_restart_with_another_slot_count(monkeypatch: pytest.MonkeyPatch) -> None:
    for rig in tox_rig(monkeypatch, num_slots=3):
        rig.connect()
        rig.sender.num_slots, rig.sender.layout = 2, SHMLayout(2)

        rig.restart(pid=SECOND_PID, tag=2)
        rig.sender.publish(1)

        assert rig.cook() is True
        assert (len(rig.engine.dev_ptrs), rig.cuda.open_slots) == (2, 2)
        assert rig.host.param_value("Numslots") == 2


def test_the_first_frame_after_a_restart_uses_the_new_ring(rig: ToxRig) -> None:
    rig.connect(dtype="uint8")
    rig.sender.publish(1)
    assert rig.cook() is True

    rig.restart(pid=SECOND_PID, tag=2, dtype="uint16")
    rig.sender.publish(1)

    assert rig.cook() is True
    address, size, shape, *_ = rig.top.copy_cuda_calls[-1]
    assert address == rig.engine.dev_ptrs[0].value
    assert size == 4 * 8 * 4 * 2
    assert shape is rig.host.cuda_shapes[-1]
    assert rig.host.status_calls[-1] == ("info", "8x4 rgba16fixed")


def test_a_restart_that_fails_falls_back_to_a_full_connect(rig: ToxRig) -> None:
    rig.connect()
    rig.sender.start(SECOND_PID, tag=2, data_size=1)

    assert rig.cook() is False

    assert rig.logged("falling back to full reinit")
    assert rig.host.status_calls[-1] == ("clear", None)
    rig.assert_nothing_open()


# ---------------------------------------------------------------------------
# float16
# ---------------------------------------------------------------------------


def test_a_restart_makes_the_float16_buffer_for_the_new_size(rig: ToxRig) -> None:
    rig.connect(dtype="float16", shape=(4, 8, 4))
    assert list(rig.cuda.allocations.values()) == [4 * 8 * 4 * 4]

    rig.restart(pid=SECOND_PID, tag=2, dtype="float16", shape=(16, 32, 4))

    assert list(rig.cuda.allocations.values()) == [16 * 32 * 4 * 4]


def test_a_restart_from_float16_frees_its_buffer(rig: ToxRig) -> None:
    rig.connect(dtype="float16")

    rig.restart(pid=SECOND_PID, tag=2, dtype="float32")

    assert rig.cuda.allocations == {}


# ---------------------------------------------------------------------------
# The par.format name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("format_kind", "bits", "num_comps", "expected"),
    [
        (2, 32, 4, "rgba32float"),
        (2, 32, 1, "r32float"),
        (1, 16, 4, "rgba16fixed"),  # "16-bit fixed (RGBA)" in TD
        (1, 16, 1, "r16fixed"),  # "16-bit fixed (R)" in TD
        (1, 8, 4, "rgba8fixed"),
        (1, 8, 1, "r8fixed"),
        (1, 16, 2, "rg16fixed"),
        (2, 32, 2, "rg32float"),
    ],
    ids=lambda value: str(value),
)
def test_to_td_pixel_format(format_kind: int, bits: int, num_comps: int, expected: str) -> None:
    """td_format_string must produce the correct par.format string for every dtype/channel combo."""
    from TDReceiver import td_format_string

    fmt = Format.from_metadata(Metadata(1, 1, num_comps, format_kind, bits, 0, num_comps * (bits // 8)))

    assert td_format_string(fmt) == expected
