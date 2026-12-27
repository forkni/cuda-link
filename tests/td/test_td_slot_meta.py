"""TD layer slot meta (Phase 4): sender stamping, receiver channels, slot_meta Script CHOP.

- TDSender stamps GpuFrame.producer_frame from host.abs_frame() and stream_id from Streamid.
- TDReceiver counts frame gaps / producer skips with the In TOP rules and exposes the
  slot_meta channels (producer_frame mod 2^24).
- script_chop_callbacks writes one sample per channel and never raises.
"""

from __future__ import annotations

import types
import uuid
from collections.abc import Generator
from typing import Callable

import pytest
from fakes import FakeTDHost
from fakes.sender_rig import SenderRig, sender_rigs
from SHMProtocol import INFO_CHOP_FRAME_MOD, SLOT_META_CHANNELS, SlotMeta
from TDConfig import TDSenderConfig
from TDReceiver import TDReceiverEngine


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


def test_sender_stamps_abs_frame_and_streamid(make_rig: Callable[..., SenderRig]) -> None:
    rig = make_rig(params={"Streamid": 4})
    rig.open()
    rig.host.abs_frame_value = INFO_CHOP_FRAME_MOD + 17  # one wrap of the Info CHOP channel
    assert rig.cook() is True

    assert (rig.slot_meta().producer_frame, rig.slot_meta().stream_id) == (INFO_CHOP_FRAME_MOD + 17, 4)
    channels = rig.engine.slot_meta_channels()
    assert tuple(channels) == SLOT_META_CHANNELS
    assert channels["producer_frame"] == 17.0  # mod 2^24
    assert channels["stream_id"] == 4.0
    assert channels["latency_us"] == 0.0


@pytest.mark.parametrize("streamid", [None, "x", -3, 1 << 32], ids=["unset", "non_numeric", "negative", "over_u32"])
def test_sender_invalid_streamid_is_zero(make_rig: Callable[..., SenderRig], streamid: object) -> None:
    rig = make_rig(params={"Streamid": streamid})
    rig.open()
    assert rig.cook() is True
    assert rig.slot_meta().stream_id == 0


def test_sender_without_abs_frame_publishes_write_idx(make_rig: Callable[..., SenderRig]) -> None:
    rig = make_rig()
    rig.open()
    for write_idx in (1, 2, 3):
        assert rig.cook() is True
        assert rig.slot_meta().producer_frame == write_idx


def test_sender_channels_before_init_are_zero(make_rig: Callable[..., SenderRig]) -> None:
    assert make_rig().engine.slot_meta_channels() == dict.fromkeys(SLOT_META_CHANNELS, 0.0)


# ---------------------------------------------------------------------------
# Receiver
# ---------------------------------------------------------------------------


def _receiver() -> TDReceiverEngine:
    return TDReceiverEngine(
        host=FakeTDHost(params={"Active": True, "Debug": False}),
        config=TDSenderConfig(),
        cuda=None,
        log_fn=lambda *a, **k: None,
        num_slots=1,
        device=0,
        shm_name=f"test_slot_meta_rx_{uuid.uuid4().hex[:8]}",
        verbose=False,
    )


def _meta(pf: int, sid: int = 2, ts: float = 0.0) -> SlotMeta:
    return SlotMeta(ts, pf, 0, sid, 0)


def test_receiver_counts_gaps_and_skips() -> None:
    rx = _receiver()
    rx._record_slot_meta(0, 1, _meta(100))  # first frame
    rx._record_slot_meta(1, 2, _meta(101))  # next
    rx._record_slot_meta(2, 4, _meta(103))  # ring gap
    rx._record_slot_meta(4, 5, _meta(106))  # sender skipped frames
    rx._record_slot_meta(0, 1, _meta(5))  # reconnect: first frame again
    assert rx.frame_gap_count == 1
    assert rx.producer_skip_count == 1
    assert rx.last_slot_meta.producer_frame == 5


def test_receiver_channels_match_in_top_names() -> None:
    rx = _receiver()
    wrapped_frame = 3 * INFO_CHOP_FRAME_MOD + 9  # three wraps of the Info CHOP channel
    rx._record_slot_meta(0, 1, _meta(wrapped_frame, sid=7))
    channels = rx.slot_meta_channels()
    assert tuple(channels) == SLOT_META_CHANNELS
    assert channels["producer_frame"] == 9.0
    assert channels["stream_id"] == 7.0
    assert channels["latency_us"] == 0.0  # sender wrote no host_timestamp
    assert rx.last_slot_meta.producer_frame == wrapped_frame


def test_receiver_latency_from_host_timestamp() -> None:
    import time

    rx = _receiver()
    rx._record_slot_meta(0, 1, _meta(1, ts=time.perf_counter() - 0.002))
    assert 1_500.0 < rx.last_latency_us < 1_000_000.0


def test_receiver_producer_frame_channel_is_exact_in_float32() -> None:
    import numpy as np

    rx = _receiver()
    rx._record_slot_meta(0, 1, _meta((1 << 40) + INFO_CHOP_FRAME_MOD - 1))
    value = rx.slot_meta_channels()["producer_frame"]
    assert float(np.float32(value)) == value == INFO_CHOP_FRAME_MOD - 1


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class _Chan(list):
    def __init__(self) -> None:
        super().__init__([0.0])


class _ScriptChop:
    def __init__(self) -> None:
        self.chans: dict[str, _Chan] = {}
        self.numSamples = 0
        self.cleared = 0

    def clear(self) -> None:
        self.cleared += 1
        self.chans.clear()

    def appendChan(self, name: str) -> _Chan:
        chan = _Chan()
        self.chans[name] = chan
        return chan


def test_script_chop_writes_one_sample_per_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    import script_chop_callbacks as cb

    ext = types.SimpleNamespace(slot_meta_channels=lambda: {"producer_frame": 12.0, "stream_id": 3.0})
    monkeypatch.setattr(cb, "_extension", lambda: ext)
    chop = _ScriptChop()
    cb.onCook(chop)
    assert chop.numSamples == 1
    assert {k: v[0] for k, v in chop.chans.items()} == {"producer_frame": 12.0, "stream_id": 3.0}


def test_script_chop_without_extension_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    import script_chop_callbacks as cb

    monkeypatch.setattr(cb, "_extension", lambda: None)
    chop = _ScriptChop()
    cb.onCook(chop)
    assert chop.cleared == 1
    assert chop.chans == {}


def test_receiver_dropped_frame_counts_as_gap_not_producer_skip() -> None:
    """A frame the copy drops never reaches the output: the next step is from the last shown frame."""
    rx = _receiver()
    rx._record_slot_meta(rx._shown_write_idx, 1, _meta(100))
    rx._shown_write_idx = 1
    # write_idx 2 (producer_frame 101) was acquired but its copy failed: import_frame
    # returned before _record_slot_meta, so _shown_write_idx is still 1.
    rx._record_slot_meta(rx._shown_write_idx, 3, _meta(102))
    assert rx.frame_gap_count == 1
    assert rx.producer_skip_count == 0
