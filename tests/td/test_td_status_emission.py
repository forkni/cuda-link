"""TDSender's host status/tint side-effects, verified through FakeTDHost.status_calls.

FakeTDHost records every status call as ("kind", msg). The contract:

  - an unsupported source format -> set_warning_status(...) on every skipped frame; once the
    format is supported again -> one clear_status() call.
  - an Exporter that does not open -> set_error_status("Initialization failed: ...").
  - a geometry/dtype-change reopen -> set_info_status(<reopen status>) immediately, before
    the first frame at the new geometry is even published.
  - every published frame -> set_info_status(<size and format>).
"""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fakes.sender_rig import SenderRig, sender_rigs


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Generator[SenderRig, None, None]:
    for make_rig in sender_rigs(monkeypatch):
        yield make_rig()


def test_unsupported_format_emits_warning_then_clear(rig: SenderRig) -> None:
    # Unmapped name: the five float16 menu names are converted to float32 and never warn.
    rig.source.show_unnamed("16-bit float (RGBA)", channels=4, block_size=64 * 64 * 4 * 4)

    # Each skipped frame must warn, and none may clear.
    for _ in range(2):
        assert rig.cook() is False, "Unsupported format must skip the frame."
    warning = ("warning", "unsupported pixel format '16-bit float (RGBA)'")
    assert rig.host.status_calls == [warning, warning]

    rig.source.show("rgba32float")
    rig.open()
    assert rig.host.status_calls == [warning, warning, ("clear", None)]


def test_initialization_failure_emits_error_status(rig: SenderRig) -> None:
    rig.cuda.fail_on_stream_create = True

    assert rig.cook() is False, "A failed initialize() must not raise out of export_frame."
    assert rig.host.status_calls == [
        ("error", "Initialization failed: FakeCUDAAdapter: injected stream creation failure")
    ]


def test_geometry_reopen_emits_info_status_before_publish(rig: SenderRig) -> None:
    rig.open()
    assert rig.cook() is True
    rig.host.status_calls.clear()

    # The block still has the old size: the grow-safety guard skips the publish of this frame,
    # and the status of the reopen must be there all the same.
    rig.source.show("rgba32float", reallocated=False)
    assert rig.cook() is False
    assert rig.host.status_calls == [("info", "64x64 rgba32float")]


def test_steady_state_publish_emits_info_status_every_frame(rig: SenderRig) -> None:
    rig.source.show("rgba32float")
    rig.open()
    rig.host.status_calls.clear()

    for _ in range(3):
        assert rig.cook() is True

    assert rig.host.status_calls == [("info", "64x64 rgba32float")] * 3
