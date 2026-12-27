# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
TDHost adapter — isolates all TouchDesigner runtime access behind a Protocol seam.

Every call that touches ownerComp, a TOP, or a Script TOP goes through this module.
Engine code imports nothing from the TD runtime; it calls TDHost / TOPHandle methods only.

textDAT name: TDHost  (must match the importable module name inside the COMP namespace)
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    # CUDAMemoryShape is a TD ambient global injected into the COMP namespace.
    # Declared here so pyrefly resolves the bare name used in make_cuda_shape().
    from _td_builtins import CUDAMemoryShape  # noqa: F401

# ---------------------------------------------------------------------------
# CUDAMemoryRef — TD-agnostic result of top.cudaMemory()
# ---------------------------------------------------------------------------


@dataclass
class CUDAMemoryRef:
    """Wraps the raw CUDAMemory object returned by TOP.cudaMemory().

    The geometry fields are plain Python types. ``owner`` is the one TD object kept: the
    CUDAMemory block lives only as long as that object, so whoever reads ``ptr`` must hold
    this ref (or ``owner``) until the read has completed. Never read attributes from it.
    """

    ptr: int  # GPU pointer as plain int
    width: int
    height: int
    channels: int  # shape.numComps
    size: int
    data_type: Any = field(default=None)  # shape.dataType (TD-specific; forwarded opaquely)
    owner: Any = field(default=None, repr=False, compare=False)  # TD CUDAMemory: keeps ptr valid


# ---------------------------------------------------------------------------
# TOPHandle protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class TOPHandle(Protocol):
    """Protocol for wrapping a single TouchDesigner TOP operator.

    Satisfied structurally — no inheritance required. Concrete adapters:
    RealTOPHandle (TD-connected) and FakeTOPHandle (in-process test double).
    """

    def cuda_memory(self, stream: Any = None, pixel_format: str | None = None) -> CUDAMemoryRef:
        """Call top.cudaMemory(stream=stream, pixelFormat=pixel_format) and return a CUDAMemoryRef.

        pixel_format: optional TD pixelFormatName string (e.g. 'rgba32float').  Passed as the
        pixelFormat keyword argument to cudaMemory() — TD may convert the texture to the requested
        format before returning the CUDA memory block.  Use 'rgba32float' for monoalpha sources
        to request a 4-channel RGBA expansion (R/G/B=mono, A=alpha) if TD supports it.
        """
        ...

    @property
    def pixel_format(self) -> str:
        """top.pixelFormat as a string (display-only, not for Python comparisons)."""
        ...

    @property
    def pixel_format_name(self) -> str:
        """top.pixelFormatName — the par.format menu name (e.g. 'rgba8fixed', 'rgba32float').
        Updates immediately on format change; use for dtype detection, not pixelFormat."""
        ...

    def set_format(self, fmt: str) -> bool:
        """Write top.par.format = fmt, then call sync_mono_alpha_fix(fmt). False: the par was not set."""
        ...

    def sync_mono_alpha_fix(self, fmt: str) -> None:
        """Enable the sibling MonoAlphaFix Reorder TOP for a monoalpha or 16-bit float ``fmt``.

        It is bypassed for every other format.

        The 'bg' Select TOP (node viewer image) reads MonoAlphaFix while it is enabled.
        """
        ...

    def copy_cuda_memory(self, ptr: int, size: int, shape: Any, *, stream: int) -> None:
        """Call script_top.copyCUDAMemory(ptr, size, shape, stream=stream)."""
        ...

    def copy_numpy_array(self, arr: Any) -> None:
        """Call script_top.copyNumpyArray(arr)."""
        ...

    def set_resolution(self, width: int, height: int) -> bool:
        """Set Script TOP to custom resolution: outputresolution=9, resolutionw, resolutionh.

        False: the TOP has no such par. A RuntimeError of the write goes to the caller.
        """
        ...

    def cook(self, force: bool = False) -> None:
        """Request a cook on this TOP. force=True marks it dirty unconditionally.

        Used to break stale-allocation deadlocks: after a format change, calling
        cook(force=True) ensures TD reallocates the TOP's texture to the new format
        so cuda_memory() returns the correct size on the next frame.
        """
        ...

    def is_valid(self) -> bool:
        """Return True if the underlying TD operator is still present in the network."""
        ...


# ---------------------------------------------------------------------------
# TDHost protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class TDHost(Protocol):
    """Protocol for wrapping ownerComp.

    Satisfied structurally — no inheritance required. Concrete adapters:
    RealTDHost (TD-connected) and FakeTDHost (in-process test double, see _td_fakes.py).

    All TD runtime access (op(), parent(), me.par.*) goes through this Protocol.
    Engine code holds a TDHost reference and never imports TD globals directly.
    """

    def param_value(self, name: str) -> Any:
        """Read ownerComp.par.<name>.eval()."""
        ...

    def set_param_value(self, name: str, value: Any) -> None:
        """Write ownerComp.par.<name> = value."""
        ...

    def set_param_enabled(self, name: str, enabled: bool) -> None:
        """Write ownerComp.par.<name>.enable = enabled."""
        ...

    def set_param_label(self, name: str, label: str) -> None:
        """Write ownerComp.par.<name>.label = label (no-op when the par does not exist)."""
        ...

    def show_custom_only(self, value: bool) -> None:
        """Write ownerComp.showCustomOnly = value."""
        ...

    def set_display_buffer(self, top_name: str) -> bool:
        """Point the COMP's `bg` Select TOP at the TOP *top_name*; False when there is no `bg`."""
        ...

    def is_active(self) -> bool:
        """Read ownerComp.par.Active.eval() via cached reference (hot-path safe)."""
        ...

    def find_top(self, name: str) -> TOPHandle | None:
        """Return ownerComp.op(name) wrapped as a TOPHandle, or None."""
        ...

    def cook_op(self, name: str) -> None:
        """Force-cook ownerComp.op(name), an operator of any family.

        Never raises. A COMP without the operator is left as it is.
        """
        ...

    def wrap_top(self, top: Any) -> TOPHandle:
        """Wrap a raw TD TOP operator as a TOPHandle.

        Use this factory instead of constructing RealTOPHandle directly —
        it keeps TD-runtime instantiation behind the seam so engine code
        and tests never import RealTOPHandle.
        """
        ...

    def make_cuda_shape(self, width: int, height: int, num_comps: int, data_type: Any) -> Any:
        """Construct a TD CUDAMemoryShape from plain Python values.

        Returns the shape object opaquely — engine code caches it and passes it back
        to TOPHandle.copy_cuda_memory(). Keeps the TD CUDAMemoryShape type behind the
        seam so engine code never touches a TD runtime global directly.
        """
        ...

    def set_condition(self, key: str, kind: str, msg: str) -> None:
        """Set the condition ``key`` to a "warning" or an "error" with ``msg``.

        Each key holds one condition until clear_condition(key). The COMP shows the most severe
        one (an error over a warning; of equal ones, the one set last): its tint, and
        "WARNING: msg" or "ERROR: msg" in the Status par. Keys: STATUS_ENGINE, STATUS_LIBRARY,
        STATUS_NATIVE_TOPS.
        """
        ...

    def clear_condition(self, key: str) -> None:
        """Remove the condition ``key``. The next one shows, or the info text and default color."""
        ...

    def set_warning_status(self, msg: str) -> None:
        """set_condition(STATUS_ENGINE, "warning", msg): a recoverable engine warning."""
        ...

    def set_error_status(self, msg: str) -> None:
        """set_condition(STATUS_ENGINE, "error", msg): an engine error, with a script-error badge."""
        ...

    def clear_status(self) -> None:
        """Clear the engine condition and reset the info text to "Idle".

        Conditions of other keys stay (for example C++ TOPs of another version).
        """
        ...

    def set_info_status(self, msg: str) -> None:
        """Set the info text: the Status par shows it while no condition is set. No tint."""
        ...

    def abs_frame(self) -> int | None:
        """TD absolute frame of the current cook (``int(absTime.frame)``), or None if unknown.

        The sender stamps it into the slot meta producer_frame (the cross-stream match key).
        """
        ...


# ---------------------------------------------------------------------------
# Production adapters
# ---------------------------------------------------------------------------


# Reorder TOP between ImportBuffer and out1. copyCUDAMemory makes an RG texture from every
# 2-channel CUDAMemoryShape (the shape has no Mono+Alpha layout), so for a Mono+Alpha stream
# this TOP moves G to alpha and copies R to RGB, on the GPU. copyCUDAMemory also makes a 32-bit
# texture from float32 data, whatever par.format of ImportBuffer says, and a Null or Out TOP
# passes it on (tested in TD 2025.33550), so for a 16-bit float format this TOP makes the 16-bit
# texture. For all other formats it is bypassed.
MONO_ALPHA_FIX_NAME = "MonoAlphaFix"
_REORDER_CHANNEL_PARS = ("outputredchan", "outputgreenchan", "outputbluechan", "outputalphachan")
_MONO_ALPHA_CHANNELS = ("red", "red", "red", "green")
_SAME_CHANNELS = ("red", "green", "blue", "alpha")
# Select TOP that the COMP uses as its node viewer image (ExportBuffer or ImportBuffer).
VIEWER_SELECT_NAME = "bg"


class RealTOPHandle(TOPHandle):
    """Wraps a real TD TOP operator."""

    def __init__(self, top: Any) -> None:
        self._top = top

    def cuda_memory(self, stream: Any = None, pixel_format: str | None = None) -> CUDAMemoryRef:
        kwargs: dict = {}
        if stream is not None:
            kwargs["stream"] = stream
        if pixel_format is not None:
            kwargs["pixelFormat"] = pixel_format
        cm = self._top.cudaMemory(**kwargs) if kwargs else self._top.cudaMemory()
        shape = cm.shape
        return CUDAMemoryRef(
            ptr=int(cm.ptr),
            width=int(shape.width),
            height=int(shape.height),
            channels=int(shape.numComps),
            size=int(cm.size),
            data_type=getattr(shape, "dataType", None),
            owner=cm,
        )

    @property
    def pixel_format(self) -> str:
        return str(getattr(self._top, "pixelFormat", ""))

    @property
    def pixel_format_name(self) -> str:
        return str(getattr(self._top, "pixelFormatName", ""))

    def cook(self, force: bool = False) -> None:
        with contextlib.suppress(AttributeError, RuntimeError):
            if force:
                self._top.cook(force=True)
            else:
                self._top.cook()

    def set_format(self, fmt: str) -> bool:
        done = False
        with contextlib.suppress(AttributeError, RuntimeError):
            self._top.par.format = fmt
            done = True
        self.sync_mono_alpha_fix(fmt)
        return done

    def sync_mono_alpha_fix(self, fmt: str) -> None:
        # Exception, not (AttributeError, RuntimeError): td.tdError derives from Exception only,
        # and an error here must not stop the frame path (set_format runs before the pending
        # flag is cleared, so it would repeat on every frame).
        with contextlib.suppress(Exception):
            fix = self._top.parent().op(MONO_ALPHA_FIX_NAME)
            if fix is None:
                return  # a COMP built before 2.0: the output stays RG
            mono_alpha = fmt.startswith("monoalpha")
            wanted = mono_alpha or fmt.endswith("16float")
            if wanted:
                fix.par.format = fmt
                channels = _MONO_ALPHA_CHANNELS if mono_alpha else _SAME_CHANNELS
                for par, channel in zip(_REORDER_CHANNEL_PARS, channels):
                    setattr(fix.par, par, channel)
            fix.bypass = not wanted
            # The node viewer image ('bg' Select TOP) follows: MonoAlphaFix while it is in use,
            # else ImportBuffer. In Sender mode it shows ExportBuffer and is left alone.
            bg = self._top.parent().op(VIEWER_SELECT_NAME)
            if bg is not None and bg.par.top.eval() in (self._top, fix):
                bg.par.top = MONO_ALPHA_FIX_NAME if wanted else self._top.name

    def copy_cuda_memory(self, ptr: int, size: int, shape: Any, *, stream: int) -> None:
        self._top.copyCUDAMemory(ptr, size, shape, stream=stream)

    def copy_numpy_array(self, arr: Any) -> None:
        self._top.copyNumpyArray(arr)

    def set_resolution(self, width: int, height: int) -> bool:
        try:
            self._top.par.outputresolution = 9  # Custom Resolution mode
            self._top.par.resolutionw = width
            self._top.par.resolutionh = height
        except AttributeError:
            return False
        return True

    def is_valid(self) -> bool:
        try:
            return bool(getattr(self._top, "valid", True))
        except (AttributeError, RuntimeError):
            return False


# Status condition keys (TDHost.set_condition). Each holds one warning or error.
STATUS_ENGINE = "engine"  # the Sender/Receiver engine: set_warning_status / set_error_status
STATUS_LIBRARY = "library"  # cuda_link not loaded (CUDAIPCExtension._notify_library_unavailable)
STATUS_NATIVE_TOPS = "native_tops"  # C++ TOPs of another version (the Info page)
_SEVERITY = {"warning": 1, "error": 2}

_WARNING_COLOR: tuple[float, float, float] = (0.9137, 1.0, 0.0)
_ERROR_COLOR: tuple[float, float, float] = (0.7, 0.0, 0.0)
_DEFAULT_NODE_COLOR: tuple[float, float, float] = (0.55, 0.55, 0.55)
_MANAGED_COLORS = (_WARNING_COLOR, _ERROR_COLOR)
# comp.color round-trips through TD's internal float32 storage, so a value we set as a
# float64 literal (e.g. 0.7) reads back as 0.699999988... -- an exact `in` membership
# check against _MANAGED_COLORS then never matches and the stale-tint reset silently
# no-ops. float32 rounding error is ~1e-7; 1e-3 is comfortably above that and well below
# the distance between any two colours we use here.
_COLOR_MATCH_TOL = 1e-3


def _is_managed_color(rgb: tuple[float, float, float]) -> bool:
    return any(
        all(math.isclose(a, b, abs_tol=_COLOR_MATCH_TOL) for a, b in zip(rgb, managed)) for managed in _MANAGED_COLORS
    )


class RealTDHost(TDHost):
    """Wraps a real TD ownerComp.

    Caches the Active parameter reference so is_active() avoids a 3-deep
    attribute chain on every frame.
    """

    def __init__(self, owner_comp: Any) -> None:
        self._comp = owner_comp
        try:
            self._active_par = owner_comp.par.Active
        except AttributeError:
            self._active_par = None
        # _default_color is captured lazily on the first set_warning_status /
        # set_error_status call so a tinted .tox save doesn't poison the cache.
        # _reset_stale_tint() clears any visible managed-colour tint immediately
        # so the COMP boots grey regardless of how it was saved.
        self._default_color: tuple[float, float, float] | None = None
        self._warning_emitter: Any = None  # lazily resolved; None = not found yet, look again
        self._status_msg: str | None = None  # the condition now shown ("WARNING: .."); drives cook-on-transition
        self._status_par_value: str | None = None  # last value written to Status par; drives dedup
        self._abs_time: Any = None  # td.absTime, resolved on the first abs_frame() call
        # key -> (kind, msg). Insertion order is set order: of equal severity, the last set shows.
        self._conditions: dict[str, tuple[str, str]] = {}
        self._info_msg = "Idle"  # shown in the Status par while no condition is set
        self._reset_stale_tint()
        self._reset_stale_status_par()

    def param_value(self, name: str) -> Any:
        try:
            return getattr(self._comp.par, name).eval()
        except (AttributeError, RuntimeError):
            return None

    def set_param_value(self, name: str, value: Any) -> None:
        with contextlib.suppress(AttributeError):
            setattr(self._comp.par, name, value)

    def set_param_enabled(self, name: str, enabled: bool) -> None:
        with contextlib.suppress(AttributeError):
            getattr(self._comp.par, name).enable = enabled

    def set_param_label(self, name: str, label: str) -> None:
        with contextlib.suppress(AttributeError, RuntimeError):
            par = getattr(self._comp.par, name)
            if par.label != label:
                par.label = label

    def show_custom_only(self, value: bool) -> None:
        with contextlib.suppress(AttributeError):
            self._comp.showCustomOnly = value

    def set_display_buffer(self, top_name: str) -> bool:
        bg_select = self._comp.op(VIEWER_SELECT_NAME)
        if not bg_select:
            return False
        bg_select.par.top = top_name
        return True

    def is_active(self) -> bool:
        if self._active_par is None:
            return True  # no Active par → always active (backward compat)
        try:
            return bool(self._active_par.eval())
        except (AttributeError, RuntimeError):
            return True

    def abs_frame(self) -> int | None:
        if self._abs_time is None:
            try:
                import td  # noqa: PLC0415 -- TD-only module; absent outside TouchDesigner

                self._abs_time = td.absTime
            except (ImportError, AttributeError):
                return None
        try:
            return int(self._abs_time.frame)
        except (AttributeError, TypeError, ValueError):
            return None

    def find_top(self, name: str) -> RealTOPHandle | None:
        try:
            top = self._comp.op(name)
            return RealTOPHandle(top) if top is not None else None
        except (AttributeError, RuntimeError):
            return None

    def cook_op(self, name: str) -> None:
        # Exception: td.tdError derives from Exception only, and a frame callback must never raise.
        with contextlib.suppress(Exception):
            target = self._comp.op(name)
            if target is not None:
                target.cook(force=True)

    def wrap_top(self, top: Any) -> RealTOPHandle:
        """Wrap a raw TD TOP operator as a RealTOPHandle."""
        return RealTOPHandle(top)

    def make_cuda_shape(self, width: int, height: int, num_comps: int, data_type: Any) -> Any:
        """Construct a TD CUDAMemoryShape from plain Python values.

        CUDAMemoryShape is a TD interpreter global injected into the COMP namespace —
        touching it here (in the adapter layer) is legitimate. Engine code receives
        the result opaquely and never imports or names the TD type.
        """
        shape = CUDAMemoryShape()  # noqa: F821 — TD interpreter global, present at runtime
        shape.width = width
        shape.height = height
        shape.numComps = num_comps
        shape.dataType = data_type
        return shape

    def _cook_warning_emitter(self) -> None:
        if self._warning_emitter is None:
            with contextlib.suppress(AttributeError, RuntimeError):
                # A miss is not cached: during a .toe load the child may not exist yet, and a
                # cached miss would drop every later badge on this COMP for the session.
                self._warning_emitter = self._comp.op("warning_emitter") or None
        if self._warning_emitter:
            with contextlib.suppress(AttributeError, RuntimeError):
                self._warning_emitter.cook(force=True)

    def _write_status_par(self, value: str) -> None:
        if self._status_par_value == value:
            return
        self._status_par_value = value
        self.set_param_value("Status", value)

    def _reset_stale_tint(self) -> None:
        with contextlib.suppress(AttributeError, RuntimeError):
            c = self._comp.color
            current = (float(c[0]), float(c[1]), float(c[2]))
            if _is_managed_color(current):
                self._comp.color = _DEFAULT_NODE_COLOR
                self._comp.clearScriptErrors(error="*")
                self._comp.unstore("cuda_link_status_msg")

    def _reset_stale_status_par(self) -> None:
        """Replace the Status text that the project file saved (a format, a WARNING, an ERROR).

        That text belongs to an earlier session. The engine writes the format again on the
        first frame, and the extension reports a condition that still holds again
        (CUDAIPCExtension.__init__ schedules the library notice on every init).
        """
        # Exception: td.tdError derives from Exception only, and __init__ must not fail here.
        with contextlib.suppress(Exception):
            if str(self._comp.par.Status.eval()) != "Idle":
                self._write_status_par("Idle")

    def _capture_default_color(self) -> None:
        if self._default_color is not None:
            return
        with contextlib.suppress(AttributeError, RuntimeError):
            c = self._comp.color
            current = (float(c[0]), float(c[1]), float(c[2]))
            if not _is_managed_color(current):
                self._default_color = current
                return
        # Fallback: current color is managed (stale tint from prior session) or
        # unreadable — use TD's default node grey so clear_status always restores
        # to a neutral colour rather than staying stuck at warning/error tint.
        if self._default_color is None:
            self._default_color = _DEFAULT_NODE_COLOR

    def set_condition(self, key: str, kind: str, msg: str) -> None:
        if kind not in _SEVERITY:
            raise ValueError(f"kind must be 'warning' or 'error', not {kind!r}")
        if self._conditions.get(key) != (kind, msg):
            self._conditions.pop(key, None)  # re-insert: it is now the latest set
            self._conditions[key] = (kind, msg)
        self._show()

    def clear_condition(self, key: str) -> None:
        self._conditions.pop(key, None)
        self._show()

    def set_warning_status(self, msg: str) -> None:
        self.set_condition(STATUS_ENGINE, "warning", msg)

    def set_error_status(self, msg: str) -> None:
        self.set_condition(STATUS_ENGINE, "error", msg)

    def clear_status(self) -> None:
        self._info_msg = "Idle"
        self.clear_condition(STATUS_ENGINE)

    def set_info_status(self, msg: str) -> None:
        self._info_msg = msg
        if not self._conditions:
            self._write_status_par(msg)

    def _top_condition(self) -> tuple[str, str] | None:
        """The condition to show: the most severe; of equal ones, the one set last."""
        top: tuple[str, str] | None = None
        for condition in self._conditions.values():
            if top is None or _SEVERITY[condition[0]] >= _SEVERITY[top[0]]:
                top = condition
        return top

    def _show(self) -> None:
        top = self._top_condition()
        if top is None:
            self._show_no_condition()
            return
        kind, msg = top
        full_msg = f"{kind.upper()}: {msg}"
        if self._status_msg == full_msg:
            # Set again every cook while the condition lasts. The COMP is already marked; only
            # the Status par can differ, and the write dedups when it does not.
            self._write_status_par(full_msg)
            return
        self._capture_default_color()
        with contextlib.suppress(AttributeError, RuntimeError):
            self._comp.color = _ERROR_COLOR if kind == "error" else _WARNING_COLOR
            if self._status_msg is not None and self._status_msg.startswith("ERROR:"):
                self._comp.clearScriptErrors(error="*")  # replace, don't stack, the earlier badge
            self._comp.store("cuda_link_status_msg", full_msg)
            if kind == "error":
                self._comp.addScriptError(msg)  # after store: a failure above leaves no badge to duplicate
            self._status_msg = full_msg  # last, so a failed write above is retried next cook
        self._write_status_par(full_msg)
        self._cook_warning_emitter()

    def _show_no_condition(self) -> None:
        needs_cook = self._status_msg is not None
        self._status_msg = None
        with contextlib.suppress(AttributeError, RuntimeError):
            if self._default_color is not None:
                self._comp.color = self._default_color
            self._comp.clearScriptErrors(error="*")
            self._comp.unstore("cuda_link_status_msg")
        self._write_status_par(self._info_msg)
        if needs_cook:
            self._cook_warning_emitter()
