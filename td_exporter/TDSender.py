# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
TDSender — Sender engine: thin TD-COMP adapter over the canonical Exporter.

Owns only the genuinely TD-specific concerns:
  - ExportBuffer TOP resolution and pixel-format rejection (TD 2025 interop quirks)
  - cuda_memory() → GpuFrame bridge (mapping TD's CUDAMemoryRef to GpuFrame)
  - Dynamic geometry / dtype change: close+reopen Exporter on resolution switch
  - HolderBarrier lifecycle (holder role: pauses the Python Exporter during TD init)
  - Host status side-effects (set_warning_status, clear_status)

All GPU ring-buffer allocation, IPC handle export, SHM writes,
event handling, publish, and 7-step cleanup delegate to the canonical Exporter
(td_exporter/Exporter.py — auto-derived from src/cuda_link/exporter.py).

textDAT name: TDSender  (must match the importable module name inside the COMP namespace)
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
import traceback
import types
from collections import deque
from typing import Any, Callable

from ActivationBarrier import HolderBarrier  # noqa: E402, I001
from Exporter import (  # noqa: E402
    Exporter,
    ExportPolicy,
    FrameOutcome,
    FrameSpec,
    GpuFrame,
    SenderConflictError,
    free_retired_rings,
    has_retired_ring,
    sender_conflict,
)
from FrameProfile import ReportWindow  # noqa: E402
from NVTXShim import pop_range as _nvtx_pop  # noqa: E402
from NVTXShim import push_range as _nvtx_push  # noqa: E402
from SenderDirectory import SenderKind  # noqa: E402
from SHMProtocol import (  # noqa: E402
    FLAGS_FLOAT16_SOURCE,
    INFO_CHOP_FRAME_MOD,
    SLOT_META_CHANNELS,
    DtypeCodec,
    read_version,
    set_version,
)
from TDConfig import TDSenderConfig  # noqa: E402
from TDHost import TDHost  # noqa: E402
from TDPixelFormat import F16_CONVERT_TARGET as _F16_CONVERT_TARGET  # noqa: E402
from TDPixelFormat import NAME_TO_DTYPE as _PIXEL_FMT_NAME_TO_DTYPE  # noqa: E402, F401  # tests import it from here
from TDPixelFormat import channel_flags as _channel_flags  # noqa: E402
from TDPixelFormat import label as _format_label  # noqa: E402
from TDPixelFormat import to_wire as _format_to_wire  # noqa: E402

# ---------------------------------------------------------------------------
# Module-level constants (TD 2025 pixel-format rejection table)
# ---------------------------------------------------------------------------

_CUDA_UNSUPPORTED_PIXEL_FORMATS = {
    # Rejected outright by cudaMemory(): "Texture is invalid pixel format to be shared with CUDA."
    # Sources whose pixelFormatName is in TDPixelFormat.F16_CONVERT_TARGET bypass this check and are
    # converted instead; these entries still catch float16 when the name is unmapped.
    "16-bit float",
    "16float",
    # Packed formats: rejected outright with "Source TOP has unsupported pixel format."
    # (TD 2025.33230). On 2025.32820 the 11-bit one instead "succeeded" with uint8x4 raw
    # bytes of the packed word, which would silently corrupt the receiver.
    "10-bit",
    "10bit",
    "11-bit",
    "11bit",
}
_EXPORT_BUFFER_NAME = "ExportBuffer"

# Pre-built NVTX range name strings per slot — eliminates f-string allocation on every export_frame call.
_NVTX_SENDER_SLOT_NAMES: tuple[str, ...] = tuple(f"cudalink.sender.export_frame.slot{i}" for i in range(10))

# cudaError_t values that driver_types.h (CUDA 12.8, 12.9, 13.3) marks with "any further CUDA
# work will return the same error ... the process must be terminated and relaunched".
_PERMANENT_CUDA_ERRORS = frozenset({700, 702, 710, 714, 715, 716, 717, 718, 719})
# Seconds between recovery attempts while a CUDA error that is not permanent stops the Sender.
_HOLD_RETRY_S = 1.0
# Failed recovery attempts before the Sender closes the Exporter and opens a new stream.
_HOLD_RESTART_AFTER = 3
# Seconds that a name must stay free before a refused Sender takes it. The holder can close and
# open again (a size change, an Active toggle), which leaves its name free for up to about
# 100 ms. The C++ Out TOP has the same rule (cpp_top/src/core/sender_liveness.h, kRefusedNameFreeMs).
_REFUSED_NAME_FREE_S = 1.0
# The most that one check adds to that time. The name is only seen at each cook: after a stall
# of the cooks, a holder that changes its size again and again can be in the next gap.
_REFUSED_NAME_MAX_STEP_S = 0.25
# sys.modules key of the store for source blocks that must never be freed. Not a module
# global: TD drops those when it recompiles this DAT.
_KEPT_SOURCES_KEY = "_cudalink_kept_sources"


def _keep_for_process_life(blocks: object) -> None:
    """Keep the given CUDAMemoryRef objects until the process exits."""
    store = sys.modules.setdefault(_KEPT_SOURCES_KEY, types.ModuleType(_KEPT_SOURCES_KEY))
    store.__dict__.setdefault("blocks", []).extend(blocks)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _cm_dtype_to_str(cm_data_type: object) -> str:
    """Map CUDAMemoryRef.data_type (numpy dtype) to a DtypeCodec dtype string.

    Falls back to "uint8" for unknown or missing dtype objects.
    """
    try:
        name = cm_data_type.name  # e.g. "float32", "uint8", "float16"
        if name in DtypeCodec.supported():
            return name
    except (AttributeError, TypeError):
        pass
    return "uint8"


def _guess_dtype_from_buffer_size(width: int, height: int, channels: int, buffer_size: int | None) -> str:
    """Estimate dtype from bytes-per-pixel ratio when data_type is not yet known.

    Used at initialize() time before the first cuda_memory() call reveals the actual dtype,
    and as a size-authoritative fallback when cm.data_type is stale or None.

    Maps to TD-shareable (non-rejected) dtypes only:
      1 byte/component → uint8   ("8-bit fixed")
      2 bytes/component → uint16  ("16-bit fixed") — NOT float16 (TD rejects float16)
      4 bytes/component → float32 ("32-bit float")
    """
    if buffer_size is None or width <= 0 or height <= 0 or channels <= 0:
        return "uint8"
    bpp = round(buffer_size / (width * height * channels), 1)
    return {1.0: "uint8", 2.0: "uint16", 4.0: "float32"}.get(bpp, "uint8")


def _resolve_frame_dtype(
    width: int,
    height: int,
    channels: int,
    cm_size: int | None,
    cm_data_type: object,
    fallback_dtype: str,
) -> str:
    """Return the authoritative dtype for an incoming frame.

    cm.size is the ground truth because it is exactly what Exporter.export validates.
    cm.data_type.name can be None or stale on the transition frame when TD switches
    texture format — so we cross-check name and size and fall back to the size-derived
    dtype when they disagree.

    Resolution order:
      1. If cm.data_type.name is in DtypeCodec.supported() AND its itemsize matches
         the real byte count → name is correct, return it.
      2. Else derive dtype from bytes-per-pixel via _guess_dtype_from_buffer_size and
         return that if it matches the size.
      3. Otherwise return fallback_dtype (typically the current spec's dtype).
    """
    name = _cm_dtype_to_str(cm_data_type)  # "uint8" on None/unknown
    px = width * height * channels
    if px > 0 and cm_size:
        # Path 1: explicit name is consistent with the byte count — trust it.
        if name in DtypeCodec.supported() and DtypeCodec.itemsize(name) * px == cm_size:
            return name
        # Path 2: name is stale/wrong — derive from bytes.
        guessed = _guess_dtype_from_buffer_size(width, height, channels, cm_size)
        if DtypeCodec.itemsize(guessed) * px == cm_size:
            return guessed
    return fallback_dtype


# ---------------------------------------------------------------------------
# TDSenderEngine
# ---------------------------------------------------------------------------


class TDSenderEngine:
    """Thin TD-COMP adapter over the canonical Exporter.

    Constructed by CUDAIPCExtension and replaced (not mutated) on mode switches —
    guaranteeing zero state leak between Sender and Receiver modes.
    """

    def __init__(
        self,
        host: TDHost,
        config: TDSenderConfig,
        cuda: Any,  # ignored — Exporter.open(cuda=None) creates its own CTypesCUDAAdapter
        log_fn: Callable,
        num_slots: int,
        device: int,
        shm_name: str,
        verbose: bool,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """clock: the monotonic seconds that time the retry of a stopped Sender (tests pass a fake)."""
        self._host = host
        self._clock = clock
        self._config = config
        self._log_fn = log_fn
        self.num_slots = num_slots
        self.device = device
        self.shm_name = shm_name
        self.verbose_performance = verbose

        self._initialized: bool = False
        self._closed: bool = False
        self._exporter: Exporter | None = None
        self._current_spec: FrameSpec | None = None
        self._policy: ExportPolicy | None = None

        # HolderBarrier — signals the Python Exporter (CheckerBarrier) to pause during TD init.
        # This is the HOLDER role; the Exporter's CheckerBarrier is disabled via barrier_enabled=False
        # in ExportPolicy so the canonical Exporter never creates a conflicting CheckerBarrier.
        self._barrier = HolderBarrier(
            enabled=config.activation_barrier,
            settle_frames=config.barrier_settle_frames,
        )

        # Engine-held monotonic version counter — used to seed set_version() after
        # close()+open() so the receiver always sees a strictly-greater version and
        # triggers _refresh_on_version_change. Without this, Exporter.close() unlinks
        # the SHM, the fresh segment starts at version 1 again, and the receiver's
        # `version != last_version` check silently passes (1 != 1 → False).
        self._ipc_version: int = 0

        # TD-specific per-frame state (not in canonical Exporter)
        self._warned_format: bool = False
        self._error_shown: bool = False  # an init or reopen error is the engine status; cleared on recovery
        # The sender-conflict message already in the log; not "" while this Sender is refused.
        self._conflict_logged: str = ""
        self._name_free_s: float = 0.0  # refused: how long the checks saw the name free
        self._name_free_checked: float | None = None  # refused: the last check, if it saw the name free
        self._f16_convert_to: str | None = None  # float32 target while the source is float16
        self._warned_dtype_size: bool = False  # one-shot: unresolvable bytes-per-pixel
        self._export_buffer: object = None
        self._last_pixel_fmt: str = ""
        self._last_fmt_needs_conv: bool = False
        self._last_pixel_fmt_name: str = ""  # last seen pixelFormatName; change → override dtype

        # Steady-state fast path: skip _resolve_frame_dtype + pixelFormatName override + H2 block
        # when all cm inputs are identical to the previous exported frame.
        # Cache is invalidated whenever the key tuple changes (format/geometry transition).
        self._last_geom_key: tuple = ()
        self._last_resolved_dtype: str = ""
        self._last_cm_channels: int = 0
        self._last_pub_status: str = ""

        # Windowed periodic stats report — shares ReportWindow with TDReceiverEngine.
        # All timing is engine-local; does not depend on export_profile being enabled.
        self._tx_report_every: int = config.report_every
        self._tx_window = ReportWindow()  # owns FPS window + per-frame export-time accumulator
        # Per-window top.cuda_memory() time, apart from export(): cuda_memory() waits for TD's
        # GPU work on the source texture, so a slow source pipeline shows here, not in export.
        self._cm_acc_s: float = 0.0
        self._cm_acc_n: int = 0
        # Per-window time of the rest of export_frame(), published steady-state frames only:
        # pre (entry -> cuda_memory()), prep (cuda_memory() -> export()), post (export() -> status set).
        self._pre_acc_s: float = 0.0
        self._prep_acc_s: float = 0.0
        self._post_acc_s: float = 0.0
        self._rest_acc_n: int = 0
        # Async export only (CUDALINK_EXPORT_SYNC=0): (slot, CUDAMemoryRef) of each frame whose
        # copy may still be queued. The ref holds TD's CUDAMemory object, so TD cannot give the
        # block to a later cudaMemory() call before the copy has read it.
        self._held_sources: deque = deque()
        # Both export modes. Not None: a CUDA error is latched, and in async mode the state
        # of the queued copies is unknown. The Sender is stopped, with the async blocks held;
        # it tries Exporter.recover() at _hold_next_try (never, for a permanent error).
        self._hold_fault_code: int | None = None
        self._hold_next_try: float = 0.0
        self._hold_attempts: int = 0  # failed recover() calls of this fault
        # After _HOLD_RESTART_AFTER failed attempts the Sender opens a new stream, one time.
        # True from that restart until a frame is published. _restart_init_failed: the new
        # Exporter did not open; stopped until cleanup().
        self._stream_restarted: bool = False
        self._restart_init_failed: bool = False

    # ------------------------------------------------------------------
    # Compatibility properties — delegate to Exporter when initialized,
    # else return empty-but-correctly-sized defaults.
    # Accessed by test_cuda_ipc_exporter.py and test_extension_characterization.py.
    # ------------------------------------------------------------------

    @property
    def dev_ptrs(self) -> list:
        if self._exporter is not None:
            return self._exporter.dev_ptrs
        # Pre-init: return correctly-sized null stubs so len() == num_slots.
        # Post-cleanup (_closed=True): return [] — no slots exist.
        return [] if self._closed else [None] * self.num_slots

    @property
    def ipc_handles(self) -> list:
        if self._exporter is not None:
            return self._exporter.ipc_handles
        return [] if self._closed else [None] * self.num_slots

    @property
    def frame_count(self) -> int:
        return self._exporter.frame_count if self._exporter is not None else 0

    @property
    def shm_handle(self) -> object:
        return self._exporter.shm_handle if self._exporter is not None else None

    @property
    def write_idx(self) -> int:
        return self._exporter.write_idx if self._exporter is not None else 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str, force: bool = False) -> None:
        if force or self.verbose_performance:
            self._log_fn(msg)

    # ------------------------------------------------------------------
    # Public API (called by CUDAIPCExtension)
    # ------------------------------------------------------------------

    def is_ready(self) -> bool:
        """True when Exporter is open and all ring-buffer slots are allocated."""
        return self._initialized and self._exporter is not None and self._exporter.is_ready()

    # --- Receiver verbs: no-ops here, so the facade calls the engine in either mode ---
    # (CUDAIPCExtension._Engine). Each returns what the facade returned in Sender mode.

    def initialize_receiver(self) -> bool:
        return False

    def import_frame(self, handle: object) -> bool:
        return False

    def has_new_frame(self) -> bool:
        return True  # the Sender cooks every frame

    def wait_for_new_frame(self, wait_ms: int | None = None) -> bool:
        return False

    def update_receiver_resolution(self, handle: object) -> None:
        return None

    def update_receiver_format(self, handle: object) -> None:
        return None

    def request_immediate_reconnect(self) -> None:
        return None

    def consume_pending_resolution(self) -> tuple | None:
        return None

    def consume_pending_format(self) -> str | None:
        return None

    def _show_error_status(self, msg: str) -> None:
        self._host.set_error_status(msg)
        self._error_shown = True

    def _clear_error_status(self) -> None:
        """After a successful init or reopen: clear the error an earlier failure set.

        The engine status holds until it is cleared, so a recovered Sender must clear it.
        """
        if self._error_shown:
            self._host.clear_status()
            self._error_shown = False

    def _stream_id(self) -> int:
        """Streamid par as a slot meta stream_id; 0 when the par is missing or invalid."""
        value = self._host.param_value("Streamid")
        try:
            sid = int(value)
        except (TypeError, ValueError):
            return 0
        return sid if 0 <= sid <= 0xFFFFFFFF else 0

    def slot_meta_channels(self) -> dict[str, float]:
        """Slot meta of the last published frame, as the `slot_meta` Script CHOP channels.

        Sender side: producer_frame (mod 2^24, exact in float32) and stream_id; the
        receive-only channels are 0.
        """
        channels = dict.fromkeys(SLOT_META_CHANNELS, 0.0)
        if self._exporter is not None:
            meta = self._exporter.last_slot_meta
            channels["producer_frame"] = float(meta.producer_frame % INFO_CHOP_FRAME_MOD)
            channels["stream_id"] = float(meta.stream_id)
        return channels

    def get_stats(self) -> dict:
        """Sender statistics dict.

        Delegates to Exporter.get_stats() which already returns all required keys
        (resolution, buffer_size_mb, write_idx, dev_ptrs, frame_count, etc.).
        Adds 'mode' = 'Sender' for the CUDAIPCExtension facade.
        """
        if self._exporter is None:
            return {
                "mode": "Sender",
                "initialized": False,
                "frame_count": 0,
                "shm_name": self.shm_name,
                "num_slots": self.num_slots,
                "buffer_size_mb": 0,
                "resolution": "N/A",
                "write_idx": 0,
                "dev_ptrs": [],
            }
        stats = self._exporter.get_stats()
        stats["mode"] = "Sender"
        return stats

    def _maybe_report_stats(self, write_idx: int, now: float | None = None) -> None:
        """Emit a windowed FPS / avg-export-µs line every CUDALINK_SENDER_REPORT_EVERY
        published frames when verbose_performance is on.

        Mirrors TDReceiverEngine's Debug summary format. FPS and avg export time come
        from engine-local timers (_tx_window / _export_total_s), independent of
        CUDALINK_EXPORT_PROFILE. The optional ``now`` parameter allows tests to inject a
        deterministic timestamp without patching time.perf_counter().
        """
        if not self.verbose_performance:
            return
        n = self.frame_count  # property → self._exporter.frame_count
        if n == 0 or n % self._tx_report_every != 0:
            return
        _now = now if now is not None else time.perf_counter()
        _fps = self._tx_window.fps(_now, n)
        _avg_export_us = self._tx_window.avg_and_reset() * 1e6
        _cm = f"cuda_memory={self._cm_acc_s / self._cm_acc_n * 1e6:.1f} µs avg | " if self._cm_acc_n else ""
        self._cm_acc_s, self._cm_acc_n = 0.0, 0
        _rest = ""
        if self._rest_acc_n:
            _k = 1e6 / self._rest_acc_n
            _rest = (
                f" | pre={self._pre_acc_s * _k:.1f} prep={self._prep_acc_s * _k:.1f} "
                f"post={self._post_acc_s * _k:.1f} µs avg"
            )
        self._reset_rest_acc()
        spec = self._current_spec
        self._log(
            f"Frame {n:5d} | {_fps:5.1f} FPS | "
            f"shape=({spec.height}, {spec.width}, {spec.channels}) dtype={spec.dtype} | "
            f"{_cm}export={_avg_export_us:.1f} µs avg{_rest} (write_idx={write_idx})"
        )

    def _reset_rest_acc(self) -> None:
        """Clear the pre/prep/post accumulators of the current report window."""
        self._pre_acc_s = self._prep_acc_s = self._post_acc_s = 0.0
        self._rest_acc_n = 0

    def _reset_report_window(self) -> None:
        """Clear windowed-FPS and export-time state so the next report starts a fresh window.

        Called on cleanup() and after a geometry/dtype-change Exporter reopen —
        the new Exporter restarts frame_count at 0, so a carried-over window
        baseline would yield a negative frame delta (negative FPS).  Resetting
        also clears the per-window export-time accumulator so the first windowed
        average after a format change reflects only the new session.
        (The receiver avoids the frame-count reset entirely via its
        lifetime-monotonic counter design.)
        """
        self._tx_window.reset()  # clears FPS window + _acc_sum / _acc_n
        self._cm_acc_s, self._cm_acc_n = 0.0, 0
        self._reset_rest_acc()

    def _release_done_sources(self) -> None:
        """Drop the held source blocks whose copy has completed, oldest first.

        The copies run in order on one stream, so the first slot that is not done ends the
        scan. At the cap (one entry per ring slot) wait for the stream and drop them all:
        the hold is bounded in memory, and a slot's event is never read after the ring
        has come back to that slot.
        """
        held = self._held_sources
        while held and self._exporter.slot_copy_done(held[0][0]):
            held.popleft()
        if len(held) >= self.num_slots:
            self._exporter.drain()
            held.clear()

    def _source_hold_ready(self) -> bool:
        """Before cudaMemory(): False while a CUDA error stops the Sender."""
        if self._hold_fault_code is not None and (
            self._clock() < self._hold_next_try or not self._recover_source_hold()
        ):
            return False
        if self._held_sources:
            try:
                self._release_done_sources()
            except (OSError, RuntimeError):
                return self._recover_source_hold()
        return True

    def _recover_source_hold(self) -> bool:
        """After a CUDA error: prove the queued copies are done, or stop.

        The state of the queued copies is not known after such an error, so no block may be
        released without proof. Exporter.recover() consumes the latched error and waits for
        the stream. 0 from it is the proof: drop the blocks and continue. Any other code
        stops the Sender with the blocks held. A permanent code (the process must restart)
        is not tried again; any other code is tried again each _HOLD_RETRY_S.

        Blocking mode holds no block, but export() fails on each frame while the error is
        latched, so the same steps apply there.
        """
        label = "Export fault" if self._policy.export_sync else "Async copy fault"
        code = self._exporter.recover()
        if code == 0:
            self._held_sources.clear()
            if self._hold_fault_code is not None:
                self._hold_fault_code = None
                self._hold_attempts = 0
                self._log(f"{label} cleared: export continues", force=True)
                self._clear_error_status()
            return True
        permanent = code in _PERMANENT_CUDA_ERRORS
        if code != self._hold_fault_code:
            action = "restart TouchDesigner" if permanent else "recovery in progress"
            self._log(f"{label}: CUDA error {code}", force=True)
            self._show_error_status(f"{label}: CUDA error {code} - {action}")
        self._hold_fault_code = code
        self._hold_next_try = float("inf") if permanent else self._clock() + _HOLD_RETRY_S
        if not permanent:
            self._hold_attempts += 1
            if self._hold_attempts == _HOLD_RESTART_AFTER:
                if self._stream_restarted:
                    # The new stream got the fault too, with no frame published between.
                    self._show_error_status(f"{label}: CUDA error {code} - toggle Active or restart TouchDesigner")
                else:
                    self._restart_stream(label, code)
        return False

    def _restart_stream(self, label: str, code: int) -> None:
        """The error stays on this stream (for example a handle that is not valid): open a new one.

        Closes the Exporter and lets the next cook open a new one through the lazy-init path,
        as an Active toggle does. The blocks of the old stream are kept if their copies are
        not proved done. One restart per fault: _stream_restarted is reset by the next
        published frame.
        """
        self._log(f"{label}: CUDA error {code} stays - stream restart", force=True)
        self._close_exporter()
        self._exporter = None
        self._initialized = False
        self._reset_report_window()
        self._stream_restarted = True

    def _close_exporter(self) -> None:
        """Close the Exporter. Free the held blocks only if their copies are proved done.

        Exporter.close() does not wait for the stream when a CUDA error is latched, and it
        does not report that. So the proof comes from Exporter.recover() before the close.
        With no proof the blocks are kept for the life of the process: a copy that is still
        queued must not read a block that TD has given to a later cudaMemory() call.
        """
        exporter = self._exporter
        proven = not self._held_sources
        if not proven:
            try:
                proven = exporter.recover() == 0
            except Exception:  # noqa: BLE001  # teardown path: no proof is the safe answer
                proven = False
        with contextlib.suppress(Exception):  # noqa: BLE001  # best-effort teardown; must not raise inside a cook callback
            exporter.close(wait=False)  # _check_deferred_cleanup() frees the GPU buffers
        if not proven:
            _keep_for_process_life(cm for _slot, cm in self._held_sources)
            self._log(
                f"{len(self._held_sources)} source block(s) kept: a CUDA error left their copies not proved done",
                force=True,
            )
        self._held_sources.clear()
        self._hold_fault_code = None
        self._hold_next_try = 0.0
        self._hold_attempts = 0

    def _arm_same_stream_ordering(self) -> None:
        """Declare same-stream producer ordering on the current Exporter's IPC stream.

        The TD sender fetches texture memory via ``cudaMemory(stream=ipc_stream.value)``
        (export_frame step 1), so TD enqueues its GL→CUDA interop work on the same stream
        as the subsequent D2D memcpy — FIFO-ordered by construction.  Recording the source
        sync event on the IPC stream itself is the canonical declaration of that invariant;
        the per-frame ``stream_wait_event`` on an already-completed event is a cheap
        CUDA no-op in steady state.

        Call once immediately after every ``Exporter.open(...)`` (both the initial open and
        any format-change reopen) before the first ``export_frame()`` on that instance.
        """
        self._exporter.record_source_sync(int(self._exporter.ipc_stream.value))

    @staticmethod
    def _resolve_export_sync(export_sync: bool | None) -> bool:
        """Map the tri-state CUDALINK_EXPORT_SYNC config to a strict bool for ExportPolicy.

        Default is **blocking** (not async) because the TD source is TD's transient
        cook-scoped TOP texture (``cm.ptr``): TD reclaims it the moment the cook returns,
        so the D2D source read must complete before that happens.  Async export returns
        immediately after enqueuing the copy, letting TD recycle the source while the IPC-
        stream memcpy is still queued — reads freed memory under a loaded consumer → CUDA 719.

        Mapping: ``None`` (unset) → True; ``True`` → True; ``False`` → False.
        Set ``CUDALINK_EXPORT_SYNC=0`` only when the source buffer is guaranteed to outlive
        the async copy (e.g. a persistent ring buffer with explicit lifetime management).

        Note: ``record_source_sync`` / producer-stream ordering only guarantees the source
        is fully *written* before the copy starts — it does NOT guarantee the source buffer
        outlives the queued read.  See CHANGELOG 1.10.1.
        """
        return export_sync is not False

    def _check_deferred_cleanup(self) -> None:
        """Free the GPU buffers of closed Exporters whose consumers had time to let go.

        _close_exporter() does not wait for them, because it runs on TD's main thread. Called
        by CUDAIPCExtension._check_deferred_cleanup() and by callbacks_template.py:onFrameStart
        at each frame, also while Active is Off.
        """
        free_retired_rings()

    def _old_ring_waits(self) -> bool:
        """True while the last ring of this name is still allocated: no new one starts then.

        So a slider drag through many sizes holds one old ring, and not one for each frame.
        """
        free_retired_rings()
        return has_retired_ring(self.shm_name)

    def _is_unsupported_format(self, top_op: object) -> bool:
        """Return True if TOP pixel format is unsupported by cudaMemory() in TD 2025.

        Pixel-format matrix probe (TD 2025.33230, see docs/ARCHITECTURE.md): cudaMemory()
        rejects all 5 float16 variants and both packed formats (10:10:10:2 fixed,
        11:11:10 float). On TD 2025.32820 the 11-bit format "succeeded" with raw uint8x4
        bytes instead, so it stays on the list either way. Float16 sources whose
        pixelFormatName maps in _F16_CONVERT_TARGET never reach this check: they are
        converted to float32 instead. On True: sender skips the
        frame and emits a component warning; on False: warning is cleared.

        top_op may be a RealTOPHandle, FakeTOPHandle, or raw TD TOP (backward compat).
        """
        if hasattr(top_op, "pixel_format"):
            pixel_fmt = str(top_op.pixel_format)
        else:
            pixel_fmt = str(getattr(top_op, "pixelFormat", ""))
        if pixel_fmt == self._last_pixel_fmt:
            return self._last_fmt_needs_conv
        self._last_pixel_fmt = pixel_fmt
        pixel_lower = pixel_fmt.lower()
        self._last_fmt_needs_conv = any(u in pixel_lower for u in _CUDA_UNSUPPORTED_PIXEL_FORMATS)
        return self._last_fmt_needs_conv

    def initialize(
        self, width: int, height: int, channels: int = 4, buffer_size: int | None = None, extra_flags: int = 0
    ) -> bool:
        """Open the Exporter with geometry from TD parameters.

        Called by CUDAIPCExtension.initialize() when the COMP first activates or
        after a mode switch. Geometry (width/height/channels) is known at this point;
        dtype is guessed from buffer_size ratio and corrected on the first export_frame()
        call when cuda_memory() reveals the actual data_type.

        Args:
            width: Texture width in pixels.
            height: Texture height in pixels.
            channels: Number of channels (default 4 for RGBA).
            buffer_size: Actual buffer size in bytes; used to infer dtype when set.

        Returns:
            True if Exporter opened successfully, False otherwise.
        """
        if self._initialized:
            self._log("Already initialized")
            return True

        try:
            # HolderBarrier: signal the Python Exporter (CheckerBarrier) to pause pushes
            # during this Sender's WDDM-saturating init burst.
            self._barrier.acquire(os.getpid(), log_fn=self._log)

            # Best-guess dtype — corrected on first export_frame() if wrong.
            dtype_guess = _guess_dtype_from_buffer_size(width, height, channels, buffer_size)

            spec = FrameSpec(
                shm_name=self.shm_name,
                height=height,
                width=width,
                channels=channels,
                dtype=dtype_guess,
                num_slots=self.num_slots,
                device=self.device,
                extra_flags=extra_flags,
            )
            # TD source is a transient cook-scoped TOP texture (cm.ptr): blocking export is
            # the default so the D2D read finishes before TD recycles it (CUDA 719 fix).
            # Set CUDALINK_EXPORT_SYNC=0 only with a guaranteed-stable source buffer.
            # record_source_sync orders the copy but does NOT keep the source alive past it.
            effective_sync = self._resolve_export_sync(self._config.export_sync)
            if self._config.export_sync is None:
                self._log(
                    "CUDALINK_EXPORT_SYNC not set — defaulting to blocking export "
                    "(TD source-lifetime safety; set =0 to opt into async)",
                    force=True,
                )

            policy = ExportPolicy(
                export_sync=effective_sync,
                flush_probe=self._config.export_flush_probe,
                # The .tox Sender keeps the plain stream path: graphs on vs off measured
                # +0.1 % at 1920x1080 on TD 2025.32820 (docs/BENCHMARKS.md, 2026-11-21),
                # so CUDALINK_TD_USE_GRAPHS was removed in 2.0.0.
                use_graphs=False,
                high_priority_stream=self._config.stream_high_prio,
                export_profile=self._config.export_profile,
                # HolderBarrier is managed by this adapter; disable Exporter's CheckerBarrier
                # so it does not create a conflicting parallel check on the same SHM segment.
                barrier_enabled=False,
                # R2: Win32 named-event doorbell (TDSenderConfig.doorbell, always on in the .tox).
                doorbell=self._config.doorbell,
            )

            # Exporter.open() with cuda=None creates CTypesCUDAAdapter.for_device(spec.device).
            # The kind keeps it apart from a C++ Out TOP of this TouchDesigner on the same name.
            self._exporter = Exporter.open(spec, policy=policy, cuda=None, sender_kind=SenderKind.TOX)
            self._current_spec = spec
            self._policy = policy

            self._arm_same_stream_ordering()

            # Seed the monotonic version counter from the freshly-opened SHM segment.
            # The receiver will cache this value (ipc_version) on first connect; any
            # subsequent reopen must produce a strictly-greater value so the receiver's
            # `version != last_version` check fires. See export_frame() for the bump.
            if self._exporter.shm_handle is not None:
                self._ipc_version = read_version(self._exporter.shm_handle.buf)

            # Cache ExportBuffer handle — eliminates per-frame ownerComp.op() lookup.
            self._export_buffer = self._host.find_top(_EXPORT_BUFFER_NAME)

            self._initialized = True
            self._conflict_logged = ""
            self._name_free_checked = None
            self._clear_error_status()
            self._barrier.arm_settle_countdown()
            self._log("Initialization complete — ready for zero-copy GPU transfer", force=True)
            return True

        except SenderConflictError as e:
            self._refuse(str(e))
            return False
        except (OSError, RuntimeError, ValueError) as e:
            if isinstance(e, PermissionError):
                # The segment of a sender that this process may not open is a held name too.
                conflict = self._name_conflict()
                if conflict is not None:
                    self._refuse(conflict)
                    return False
            self._conflict_logged = ""  # not refused now: the name was ours to take
            self._name_free_checked = None
            self._log(f"Initialization failed: {e}", force=True)
            self._show_error_status(f"Initialization failed: {e}")
            traceback.print_exc()
            return False
        finally:
            # A failed init never arms the settle countdown, so drop the hold now —
            # otherwise the producer stays paused until the 5 s stale timeout. In a
            # finally so an unexpected exception type releases it too.
            if not self._initialized:
                self._barrier.force_release(os.getpid(), log_fn=self._log)

    def _refuse(self, conflict: str) -> None:
        """Another sender holds the name: a setup mistake, not a fault in this code.

        export_frame() asks again on each cook until the name is free, so the log gets one
        line for each different message and no traceback.
        """
        self._name_free_checked = None
        message = f"Initialization failed: {conflict}"
        if message != self._conflict_logged:
            self._log(message, force=True)
            self._conflict_logged = message
        self._show_error_status(message)

    def _name_conflict(self) -> str | None:
        """Why this Sender may not take its name now; None when the name is free. Does not raise."""
        try:
            return sender_conflict(self.shm_name, SenderKind.TOX)
        except (OSError, ValueError) as e:
            # The segment exists, but this process may not open it (its sender runs as
            # administrator, for example). Not free, and it must not raise into the cook.
            return f"SharedMemory {self.shm_name!r} cannot be opened: {e}"

    def _refused_name_is_free(self) -> bool:
        """True when the name of this refused Sender was free for _REFUSED_NAME_FREE_S.

        A sender that closes and opens again at a size change keeps its name this way. The
        error status stays until the Exporter opens.
        """
        conflict = self._name_conflict()
        if conflict is not None:
            self._refuse(conflict)
            return False
        now = self._clock()
        if self._name_free_checked is None:
            self._name_free_s = 0.0
        else:
            self._name_free_s += min(now - self._name_free_checked, _REFUSED_NAME_MAX_STEP_S)
        self._name_free_checked = now
        return self._name_free_s >= _REFUSED_NAME_FREE_S

    def export_frame(self, top_op: object = None) -> bool:
        """Export the ExportBuffer TOP texture via CUDA IPC.

        top_op is deprecated and ignored; ExportBuffer is always resolved from
        ownerComp internally to guarantee the correct frame is exported.

        Returns:
            True if frame was published, False if skipped or failed.
        """
        _t_enter = time.perf_counter()
        _steady = True  # False on a frame that reopens the Exporter: not a steady-state sample
        # Resolve ExportBuffer TOP handle (cached; re-looked-up if invalid).
        top_op = self._export_buffer
        if top_op is None or not top_op.is_valid():
            self._export_buffer = None
            top_op = self._host.find_top(_EXPORT_BUFFER_NAME)
            if top_op is None:
                self._log(f"'{_EXPORT_BUFFER_NAME}' not found in component", force=True)
                return False
            self._export_buffer = top_op

        # is_active() gate — skip silently when Sender parameter is OFF.
        if not self._host.is_active():
            return False

        # Float16 sources are shared as float32 via cudaMemory(pixelFormat=...). From here on
        # _pf_name is the converted format, so dtype mapping, flags and status all see float32.
        _pf_name = str(getattr(top_op, "pixel_format_name", "") or "")
        _convert_to = _F16_CONVERT_TARGET.get(_pf_name)
        if _convert_to != self._f16_convert_to:
            if _convert_to is not None:
                self._log(f"Float16 source {_pf_name!r} — sharing as {_convert_to!r} via cudaMemory()", force=True)
            self._f16_convert_to = _convert_to
        _cm_kwargs = {"pixel_format": _convert_to} if _convert_to is not None else {}
        # Tells a TouchDesigner receiver to make a 16-bit texture again (ADR-0020).
        _f16_flag = FLAGS_FLOAT16_SOURCE if _convert_to is not None else 0
        if _convert_to is not None:
            _pf_name = _convert_to

        # Pixel-format rejection (TD 2025 CUDA interop quirks — see _is_unsupported_format).
        if _convert_to is None and self._is_unsupported_format(top_op):
            src_fmt = top_op.pixel_format if hasattr(top_op, "pixel_format") else getattr(top_op, "pixelFormat", "?")
            self._host.set_warning_status(f"unsupported pixel format {src_fmt!r}")
            if not self._warned_format:
                self._log(
                    f"Pixel format {src_fmt!r} unsupported by cudaMemory() — "
                    "transfer suspended; component tinted yellow",
                    force=True,
                )
                self._warned_format = True
            return False
        if self._warned_format:
            self._host.clear_status()
            self._log("Source pixel format now supported — transfer resumed", force=True)
            self._warned_format = False
            self._error_shown = False  # clear_status() cleared any engine error too

        if self._exporter is None or not self._initialized:
            # Lazy init: probe geometry from the first available frame, then skip this
            # cook.  The Exporter opens here; the actual export starts on the next cook.
            # A stream restart that did not open stays stopped until cleanup().
            if self._restart_init_failed or self._old_ring_waits():
                return False
            if self._conflict_logged and not self._refused_name_is_free():
                return False
            try:
                cm_probe = top_op.cuda_memory(**_cm_kwargs)  # stream=None → default stream, safe for probe
            except Exception as e:  # noqa: BLE001  # TD cuda_memory() error taxonomy is broad; cook callback must degrade, not crash
                self._log(f"Auto-init: cuda_memory() failed: {e}", force=True)
                return False
            # Use pixelFormatName as authoritative dtype/channel source at init time.
            # cm.size may still reflect a stale allocation from the previous session
            # (TD holds the old CUDA memory until ExportBuffer is explicitly re-cooked).
            # pixelFormatName updates immediately when the source format changes, so it
            # gives the correct dtype even before cm.size has caught up.
            _pf_init = _pf_name  # already the float32 target for a converted float16 source
            _pf_init_wire = _format_to_wire(_pf_init)
            if _pf_init_wire is not None:
                _init_dtype, _init_ch, _init_extra_flags = _pf_init_wire
                # Compute the buffer_size that should correspond to the declared format.
                # _guess_dtype_from_buffer_size will then derive the same dtype from it,
                # ensuring _current_spec uses the correct dtype from the start.
                _init_size = cm_probe.width * cm_probe.height * _init_ch * DtypeCodec.itemsize(_init_dtype)
                self._last_pixel_fmt_name = _pf_init  # seed cache — first export frame won't re-override
                if not self._conflict_logged:  # a refused sender logged this at its first try
                    self._log(
                        f"Auto-init dtype from pixelFormatName={_pf_init!r}: {_init_dtype}/{_init_ch}ch",
                        force=True,
                    )
                self.initialize(
                    cm_probe.width,
                    cm_probe.height,
                    _init_ch,
                    _init_size,
                    extra_flags=_init_extra_flags | _f16_flag,
                )
            else:
                # Unmapped name (e.g. "useinput"): derive flags from the same dtype guess
                # initialize() makes, so a 4ch uint8 source gets FLAGS_BGRA from the start
                # and the first export frame does not reopen the Exporter over a flag mismatch.
                _guess_dtype = _guess_dtype_from_buffer_size(
                    cm_probe.width, cm_probe.height, cm_probe.channels, cm_probe.size
                )
                _init_extra_flags = _channel_flags(_pf_init, cm_probe.channels, _guess_dtype)
                self.initialize(
                    cm_probe.width, cm_probe.height, cm_probe.channels, cm_probe.size, extra_flags=_init_extra_flags
                )
            if self._stream_restarted and not self._initialized and not self._conflict_logged:
                # No new attempt on each cook: a failed open logs a traceback each time.
                self._restart_init_failed = True
                self._show_error_status("Stream restart failed - toggle Active or restart TouchDesigner")
            return False  # skip this frame; next cook exports normally

        # Defense in depth: CUDAIPCExtension._on_numslots_change rejects Numslots > 10,
        # but self.num_slots can also arrive via direct TDSenderEngine construction (e.g. a
        # stale out-of-range value loaded from a .tox on first Activate, before any "change"
        # event fires). The extra `% len(...)` keeps this a label lookup, never an IndexError,
        # even if num_slots exceeds the fixed 10-entry NVTX name tuple.
        _nvtx_slot = (self._exporter.write_idx % self.num_slots) % len(_NVTX_SENDER_SLOT_NAMES)
        _nvtx_push(_NVTX_SENDER_SLOT_NAMES[_nvtx_slot], "green")
        try:
            # Bridge step 1: request TD texture memory on the Exporter's IPC stream so
            # that TD's CUDA work is enqueued on the same stream as the D2D copy — no
            # explicit event ordering needed.
            if (self._held_sources or self._hold_fault_code is not None) and not self._source_hold_ready():
                return False
            try:
                _t_cm = time.perf_counter()
                cm = top_op.cuda_memory(stream=int(self._exporter.ipc_stream.value), **_cm_kwargs)
                _t_cm_end = time.perf_counter()
                self._cm_acc_s += _t_cm_end - _t_cm
                self._cm_acc_n += 1
            except Exception as cuda_err:  # noqa: BLE001  # TD cuda_memory() error taxonomy is broad; cook callback must degrade, not crash
                self._log(f"cudaMemory() failed: {cuda_err}", force=True)
                return False

            # Steady-state fast path — skip dtype resolution when all cm inputs are identical
            # to the previous successfully exported frame.  On any change, the slow path
            # re-runs and updates the cache.  The geometry/reopen check below always runs.
            _geom_key = (
                _pf_name,
                cm.width,
                cm.height,
                cm.channels,
                cm.size,
                str(getattr(cm, "data_type", None)),
            )
            if _geom_key == self._last_geom_key:
                # Fast path: reuse cached resolution outputs (~5–15 µs/frame on TD main thread).
                cm_channels = self._last_cm_channels
                resolved_dtype = self._last_resolved_dtype
            else:
                # Slow path: full dtype resolution + pixelFormatName override + H2 inference.
                #
                # Dynamic geometry / dtype correction — close+reopen Exporter if needed.
                #
                # We use cm.size as the authoritative dtype signal because cm.data_type can be
                # None or stale on the transition frame when the TD source switches texture
                # format mid-stream.  Without this, a uint8→float32 flip produces 4× the
                # expected byte count but _cm_dtype_to_str still returns "uint8", the guard
                # sees "no change", and Exporter.export spams "Size mismatch" forever.
                #
                # cm.channels is the LIVE channel count from the CUDAMemoryRef — using the
                # cached spec value would cause stale `px` computation when the TD source
                # switches channel count (e.g. 4ch RGBA → 1ch mono), causing _resolve_frame_dtype
                # to compute the wrong bytes-per-pixel and misidentify the dtype.
                cm_channels = cm.channels
                resolved_dtype = _resolve_frame_dtype(
                    cm.width, cm.height, cm_channels, cm.size, cm.data_type, self._current_spec.dtype
                )

                # pixelFormatName override — TD's immediate, authoritative format signal.
                # Applied on every frame when the name maps to a known dtype so that
                # dtype-shrink transitions (e.g. float32→uint8) are detected before TD's CUDA
                # allocation has caught up: cm.size lags permanently on a shrink, but
                # pixelFormatName and cm.data_type both update immediately.
                #
                # GpuFrame then uses self._exporter.data_size (dtype-derived) as the copy
                # length, reading only the valid front region of the (still-oversized) GPU
                # allocation — the same approach v1.5.1 uses with its fixed slot size.
                #
                _pf_name_override = False
                if _pf_name:
                    _pf_wire = _format_to_wire(_pf_name)
                    if _pf_wire is not None:
                        _pf_dtype, _pf_ch, _ = _pf_wire
                        if _pf_name != self._last_pixel_fmt_name:
                            # Format name changed — log the transition once.
                            if _pf_dtype != resolved_dtype or _pf_ch != cm_channels:
                                self._log(
                                    f"pixelFormatName changed to {_pf_name!r} "
                                    f"({_pf_dtype}/{_pf_ch}ch); cm-derived dtype is "
                                    f"{resolved_dtype}/{cm_channels}ch (cm.size={cm.size})",
                                    force=True,
                                )
                            self._last_pixel_fmt_name = _pf_name
                        # Always apply — gives correct dtype even before cm.size/cm.data_type
                        # catch up to the new format (they lag on dtype-shrink transitions).
                        resolved_dtype = _pf_dtype
                        cm_channels = _pf_ch
                        _pf_name_override = True

                # Defensive: if the byte count doesn't correspond to the resolved dtype AND no
                # authoritative pixelFormatName override is active, try physical-channel
                # inference (H2: RGBA-padded mono source where cm.channels=1 but the GPU
                # allocation is 4-channel RGBA).  With _pf_name_override=True the size mismatch
                # is expected on a dtype-shrink (cm.size still holds the old allocation); H2
                # must not fire there or it would wrongly re-derive the old dtype.
                px = cm.width * cm.height * cm_channels
                _size_matches = px > 0 and bool(cm.size) and DtypeCodec.itemsize(resolved_dtype) * px == cm.size
                if not _size_matches and not _pf_name_override:
                    # H2: try to infer physical channel count from the buffer size.
                    # TD may report cm.channels=1 (logical) for a mono TOP while allocating
                    # RGBA-padded CUDA memory — e.g. mono float32 TOP: cm.channels=1 but
                    # cm.size = W×H×4 comps×4 bytes.
                    _wh = cm.width * cm.height
                    _phys_dtype_map = {1: "uint8", 2: "uint16", 4: "float32"}
                    _inferred = False
                    for phys_ch in (4, 2):
                        if _wh > 0 and phys_ch != cm_channels:
                            phys_bytes = cm.size // (phys_ch * _wh) if (_wh * phys_ch) > 0 else 0
                            phys_dtype = _phys_dtype_map.get(phys_bytes)
                            if phys_dtype and phys_bytes * phys_ch * _wh == cm.size:
                                if not self._warned_dtype_size:
                                    self._log(
                                        f"cm.channels={cm.channels} inconsistent with "
                                        f"cm.size={cm.size} (bpp={cm.size / px:.2f}); "
                                        f"inferring {phys_ch}ch {phys_dtype} from physical "
                                        "CUDA allocation (RGBA-padded mono source).",
                                        force=True,
                                    )
                                cm_channels = phys_ch
                                resolved_dtype = phys_dtype
                                px = _wh * phys_ch
                                _inferred = True
                                break
                    if not _inferred:
                        if not self._warned_dtype_size:
                            self._log(
                                f"Unsupported bytes-per-pixel "
                                f"({cm.size}/{px}={cm.size / px:.2f}); skipping frame. "
                                "Supported: 1 (uint8), 2 (uint16), 4 (float32).",
                                force=True,
                            )
                            self._warned_dtype_size = True
                        return False
                self._warned_dtype_size = False  # reset once a valid size is seen

                # Update resolution cache — only reached when slow path completes without
                # returning False, so cm geometry and resolution outputs are valid.
                self._last_geom_key = _geom_key
                self._last_resolved_dtype = resolved_dtype
                self._last_cm_channels = cm_channels
                self._last_pub_status = ""  # force status string rebuild after any change

            _extra_flags = _channel_flags(_pf_name, cm_channels, resolved_dtype) | _f16_flag
            if (
                (cm.height, cm.width) != (self._current_spec.height, self._current_spec.width)
                or cm_channels != self._current_spec.channels
                or resolved_dtype != self._current_spec.dtype
                or _extra_flags
                != self._current_spec.extra_flags  # e.g. rg <-> monoalpha: same shape+dtype, different flags
            ):
                if self._old_ring_waits():
                    return False  # the receivers keep the last frame of the live stream
                self._log(
                    f"Geometry/dtype change: "
                    f"{self._current_spec.width}x{self._current_spec.height}"
                    f"x{self._current_spec.channels} {self._current_spec.dtype}"
                    f" → {cm.width}x{cm.height}x{cm_channels} {resolved_dtype}",
                    force=True,
                )
                _steady = False
                self._close_exporter()
                new_spec = FrameSpec(
                    shm_name=self.shm_name,
                    height=cm.height,
                    width=cm.width,
                    channels=cm_channels,
                    dtype=resolved_dtype,
                    num_slots=self.num_slots,
                    device=self.device,
                    extra_flags=_extra_flags,
                )
                try:
                    self._exporter = Exporter.open(new_spec, policy=self._policy, cuda=None, sender_kind=SenderKind.TOX)
                except (OSError, RuntimeError, ValueError) as open_err:
                    # The old Exporter is already closed: drop it so the next cook takes
                    # the lazy-init path instead of exporting through a dead handle.
                    self._exporter = None
                    self._initialized = False
                    # initialize() doesn't reset the window, and the next Exporter restarts
                    # frame_count at 0 — reset here, as the successful reopen below does.
                    self._reset_report_window()
                    self._log(f"Exporter reopen after geometry change failed: {open_err}", force=True)
                    self._show_error_status(f"Reopen failed: {open_err}")
                    return False
                self._current_spec = new_spec
                self._clear_error_status()
                self._reset_report_window()  # new Exporter restarts frame_count at 0; stale window → negative FPS

                self._arm_same_stream_ordering()  # re-arm on the new Exporter's IPC stream

                # Force a monotonically-greater version in the SHM segment so the
                # receiver's `version != last_version` guard always fires.
                # On Windows the receiver's open handle keeps the old segment alive after
                # close()+unlink(), so Exporter.open() re-attaches to the same segment
                # (open-first logic, exporter.py:274-279).  set_version writes into that
                # shared mapping — the receiver will see VERSION_CHANGED on the next tick.
                self._ipc_version += 1
                with contextlib.suppress(Exception):  # noqa: BLE001  # best-effort SHM version write; must not raise inside a cook callback
                    if self._exporter.shm_handle is not None:
                        set_version(self._exporter.shm_handle.buf, self._ipc_version)

                # Emit Status immediately on reopen — don't wait for the first PUBLISHED
                # frame so the format change is visible in the UI right away.
                _reopen_status = (
                    f"{new_spec.width}x{new_spec.height} {_format_label(_pf_name, resolved_dtype, cm_channels)}"
                )
                self._host.set_info_status(_reopen_status)

                # Re-fetch texture memory on the new Exporter's stream.
                try:
                    cm = top_op.cuda_memory(stream=int(self._exporter.ipc_stream.value), **_cm_kwargs)
                except Exception as cuda_err:  # noqa: BLE001  # TD cuda_memory() error taxonomy is broad; cook callback must degrade, not crash
                    self._log(f"cudaMemory() after re-init failed: {cuda_err}", force=True)
                    return False

            # Grow-safety guard: after a dtype-grow reopen (e.g. uint8→float32 where the
            # new spec needs more bytes), TD may not have reallocated its texture yet and
            # cm.size is still the smaller value.  Skip this frame and force-cook to nudge
            # TD into reallocating; retry next cook.
            # On a dtype-shrink (e.g. float32→uint8) data_size < cm.size — guard never
            # fires, so the shrink path is always unblocked.
            if self._exporter.data_size > cm.size:
                top_op.cook(force=True)
                return False

            # Bridge step 2: wrap raw GPU pointer into GpuFrame and hand to Exporter.
            # Use self._exporter.data_size (dtype-derived) rather than cm.size so that on
            # a dtype-shrink we copy only the valid front region of the stale allocation.
            # In steady state and on grow (after TD reallocates) data_size == cm.size.
            # Slot meta: TD's absolute frame of this cook (the cross-stream match key; every
            # sender that cooks in one TD frame stamps the same value) and the Streamid par.
            frame = GpuFrame(
                ptr=cm.ptr,
                size=self._exporter.data_size,
                producer_frame=self._host.abs_frame(),
                stream_id=self._stream_id(),
            )
            if not self._policy.export_sync:
                # Hold before export(): if export() raises after it queued the copy, the block
                # is still held. export() writes this frame to slot write_idx % num_slots.
                self._held_sources.append((self._exporter.write_idx % self.num_slots, cm))
            _t_export = time.perf_counter()
            outcome = self._exporter.export(frame)

            if outcome is FrameOutcome.PUBLISHED:
                _now = time.perf_counter()
                self._tx_window.add_sample(_now - _t_export)
                if not self._tx_window.started:
                    # Seed the window at the first published frame so IPC-open latency
                    # (same startup-delay guard the receiver uses) doesn't dilute FPS.
                    self._tx_window.start(_now, self._exporter.frame_count - 1)
                self._barrier.tick_and_maybe_release(os.getpid(), log_fn=self._log)
                self._stream_restarted = False
                if not self._last_pub_status:
                    # Rebuild status string only when geometry changed (fast-path sets it "");
                    # avoids one f-string allocation per frame in steady state.
                    self._last_pub_status = (
                        f"{cm.width}x{cm.height} {_format_label(_pf_name, resolved_dtype, cm_channels)}"
                    )
                self._host.set_info_status(self._last_pub_status)
                if _steady:
                    self._pre_acc_s += _t_cm - _t_enter
                    self._prep_acc_s += _t_export - _t_cm_end
                    self._post_acc_s += time.perf_counter() - _now
                    self._rest_acc_n += 1
                self._maybe_report_stats(self._exporter.write_idx, now=_now)
                return True
            if outcome is FrameOutcome.FAILED:
                # export() can fail after it queued the copy and before it recorded the
                # slot's event. The next copy check would then read the slot's old event
                # and release this block too early. export() also leaves its CUDA error
                # latched, and fails on each later frame until the error is consumed.
                # recover() does both: it consumes the error and waits for the stream.
                # Blocking mode holds no block, but it has the same latched error.
                self._recover_source_hold()
            return False

        finally:
            _nvtx_pop()

    def cleanup(self) -> None:
        """Release all CUDA/SHM resources via Exporter.close().

        Idempotent — safe to call multiple times (e.g. Active toggle + __delTD__).
        """
        # Release activation barrier first (mid-settle cleanup path).
        self._barrier.force_release(os.getpid(), log_fn=self._log)
        self._barrier.close()

        if self._exporter is not None:
            self._close_exporter()
            self._exporter = None
        self._stream_restarted = False
        self._restart_init_failed = False

        self._initialized = False
        self._closed = True
        self._export_buffer = None

        # Reset per-session state so the next activation starts completely clean.
        # Without this, _last_pixel_fmt_name, _warned_* etc. carry over from the
        # previous session and cause wrong-dtype initialization or stale overrides.
        self._last_pixel_fmt_name = ""
        self._last_pixel_fmt = ""
        self._last_fmt_needs_conv = False
        self._warned_dtype_size = False
        self._warned_format = False
        self._error_shown = False  # the clear_status() below clears it
        self._conflict_logged = ""
        self._name_free_checked = None
        self._f16_convert_to = None

        # Reset windowed-report state so the next activation starts with a fresh window.
        self._reset_report_window()

        self._host.clear_status()
