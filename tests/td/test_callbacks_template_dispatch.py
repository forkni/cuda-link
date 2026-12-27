"""
Characterization tests for callbacks_template.py (Execute DAT: onFrameStart / onFrameEnd
/ onExit): each callback looks up the extension and forwards the event to it.

Like script_top_callbacks.py and parexecute_callbacks.py, this module references the
TD-injected global `parent()`, which doesn't exist when imported standalone; tests
monkeypatch the module's `parent` name (raising=False, since it isn't a normal module
attribute pre-patch).

Two failure modes are exercised for every callback, matching the reported bug:
  - `parent().ext.CUDAIPCExtension` evaluates to None (extension absent) -- the case the
    old `if ext is None` guard already handled.
  - `parent().ext.CUDAIPCExtension` RAISES td.tdAttributeError (extension failed to
    compile) -- the actual reported per-frame crash, which the dead `is None` guard could
    never catch. _extension()'s broad `except Exception` is what fixes this.
"""

from __future__ import annotations

import types
from collections.abc import Callable

import callbacks_template
import pytest


class _TDAttributeError(RuntimeError):
    """Stand-in for td.tdAttributeError (NOT an AttributeError subclass in real TD)."""


class _RaisingExt:
    """`.CUDAIPCExtension` raises instead of evaluating to None -- see module docstring."""

    @property
    def CUDAIPCExtension(self) -> object:
        raise _TDAttributeError("'td.Ext' object has no attribute 'CUDAIPCExtension'")


def _patch_parent(monkeypatch: pytest.MonkeyPatch, ext: object | None) -> None:
    monkeypatch.setattr(
        callbacks_template,
        "parent",
        lambda: types.SimpleNamespace(ext=types.SimpleNamespace(CUDAIPCExtension=ext)),
        raising=False,
    )


def _patch_parent_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        callbacks_template,
        "parent",
        lambda: types.SimpleNamespace(ext=_RaisingExt()),
        raising=False,
    )


# The two ways `parent().ext.CUDAIPCExtension` can be unavailable -- see module docstring.
_MISSING_EXTENSION_PATCHES = [
    pytest.param(lambda mp: _patch_parent(mp, None), id="ext-absent"),
    pytest.param(_patch_parent_raising, id="ext-raises"),
]


class _StubExt:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def on_frame_start(self) -> None:
        self.calls.append("on_frame_start")

    def on_frame_end(self) -> None:
        self.calls.append("on_frame_end")

    def cleanup(self) -> None:
        self.calls.append("cleanup")


# ---------------------------------------------------------------------------
# onFrameStart, onFrameEnd: the DAT decides nothing. What a frame does is in
# tests/td/test_frame_cycle.py.
# ---------------------------------------------------------------------------

_FRAME_EVENTS = pytest.mark.parametrize(
    ("callback", "event"), [("onFrameStart", "on_frame_start"), ("onFrameEnd", "on_frame_end")]
)


@_FRAME_EVENTS
def test_a_frame_callback_forwards_to_the_extension(monkeypatch: pytest.MonkeyPatch, callback: str, event: str) -> None:
    ext = _StubExt()
    _patch_parent(monkeypatch, ext)
    getattr(callbacks_template, callback)(1)
    assert ext.calls == [event]


@_FRAME_EVENTS
@pytest.mark.parametrize("patch_parent", _MISSING_EXTENSION_PATCHES)
def test_a_frame_callback_without_extension_returns_normally(
    monkeypatch: pytest.MonkeyPatch,
    patch_parent: Callable[[pytest.MonkeyPatch], None],
    callback: str,
    event: str,  # noqa: ARG001
) -> None:
    """ext-raises reproduces the reported bug: it fired every frame in production."""
    patch_parent(monkeypatch)
    assert getattr(callbacks_template, callback)(1) is None


@_FRAME_EVENTS
def test_a_frame_callback_with_an_older_extension_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], callback: str, event: str
) -> None:
    """The DAT was pasted into a component whose extension does not have the frame events."""
    monkeypatch.setattr(callbacks_template, "_old_extension_reported", False)
    _patch_parent(monkeypatch, types.SimpleNamespace(ownerComp="/project1/CUDAIPCLink"))

    for _ in range(3):
        getattr(callbacks_template, callback)(1)

    assert capsys.readouterr().out == (
        "[CUDA-Link] /project1/CUDAIPCLink: this callbacks DAT needs a newer CUDAIPCExtension "
        f"(it has no {event}). No frame is sent or received. Update the component.\n"
    )


# ---------------------------------------------------------------------------
# onExit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("patch_parent", _MISSING_EXTENSION_PATCHES)
def test_onexit_without_extension_returns_normally(
    monkeypatch: pytest.MonkeyPatch, patch_parent: Callable[[pytest.MonkeyPatch], None]
) -> None:
    """ext-raises reproduces the reported bug on TD shutdown / DAT destruction.
    Without the `ext is not None` guard, `ext.cleanup()` raises AttributeError here."""
    patch_parent(monkeypatch)
    assert callbacks_template.onExit() is None


def test_onexit_calls_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    ext = _StubExt()
    _patch_parent(monkeypatch, ext)
    callbacks_template.onExit()
    assert ext.calls == ["cleanup"]


# ---------------------------------------------------------------------------
# Required-but-unused TD callback stubs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["onStart", "onCreate"], ids=["onStart", "onCreate"])
def test_required_td_callback_stub_exists_and_returns_none(name: str) -> None:
    """TD looks these callbacks up by name; renaming or deleting one breaks the Execute DAT."""
    callback = getattr(callbacks_template, name)
    assert callable(callback)
    assert callback() is None
