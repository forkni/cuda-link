# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
TDReceiver - Receiver engine for CUDAIPCExtension.

The TouchDesigner side of a receiver: the copy of each frame to the Script TOP, the float16
conversion, the updates of the TOP, the Status text and the Framewaitms wait. ReceiverSession
(Importer) finds the sender, opens its ring and says which frame is next.

textDAT name: TDReceiver  (must match the importable module name inside the COMP namespace)
"""

from __future__ import annotations

import time
import traceback
from ctypes import c_void_p
from dataclasses import dataclass
from typing import Any, Callable

try:
    import numpy
except ImportError:
    numpy = None  # Will be imported at runtime in TD

import Doorbell as _doorbell  # noqa: E402
from CUDAAdapters import CTypesCUDAAdapter  # noqa: E402
from CUDAIPCWrapper import get_cuda_runtime  # noqa: E402
from Exporter import free_retired_rings  # noqa: E402
from NVTXShim import pop_range as _nvtx_pop  # noqa: E402
from NVTXShim import push_range as _nvtx_push
from NVTXShim import verbose_range as _nvtx_verbose
from FrameProfile import ReportWindow  # noqa: E402
from Importer import (  # noqa: E402
    BackoffNotice,
    ConnectFault,
    Format,
    IPCConnection,
    ReceiverSession,
    SessionConsumer,
    SessionState,
    SessionStep,
    _RetryState,
)
from SHMProtocol import (  # noqa: E402
    EMPTY_SLOT_META,
    INFO_CHOP_FRAME_MOD,
    SLOT_META_CHANNELS,
    FrameStep,
    SlotMeta,
    classify_frame_step,
    read_write_idx,
)
from TDConfig import TDReceiverConfig  # noqa: E402
from TDHost import TDHost  # noqa: E402
from TDPixelFormat import to_name as td_format_string  # noqa: E402

# What the Textport says about a connect that failed. The error itself has the words for a fault
# that is not here.
_CONNECT_FAULT_TEXTS = {
    ConnectFault.NO_SEGMENT: "SharedMemory '{shm_name}' not found. Sender not ready?",
    ConnectFault.UNREADABLE_HEADER: "Cannot read protocol magic. Sender may be using old protocol version.",
    ConnectFault.BAD_NUM_SLOTS: "Invalid num_slots: {num_slots}. Protocol error.",
    ConnectFault.SHUT_DOWN: (
        "Shutdown flag is set — producer has exited. SharedMemory contains stale IPC handles. Will retry."
    ),
    ConnectFault.NOT_PUBLISHED: "Sender has not published yet (version 0). Will retry with backoff.",
    ConnectFault.SENDER_ENDED: "Sender process {pid} has ended. SharedMemory '{shm_name}' is stale.",
    ConnectFault.NO_METADATA: "No extended metadata in SharedMemory (legacy sender)",
    ConnectFault.EMPTY_METADATA: "Metadata contains zeros - sender may not have written frame yet",
    ConnectFault.WRONG_SIZE: (
        "Metadata size invariant failed: W*H*C*(bits/8)={expected_size} but buf_size={data_size}. "
        "Sender/receiver protocol mismatch."
    ),
    ConnectFault.NO_MEM_HANDLE: (
        "Slot {slot}: IPC mem handle is all zeros - sender hasn't written handles yet. Will retry with backoff."
    ),
    ConnectFault.MEM_HANDLE_OPEN: (
        "Slot {slot}: cudaIpcOpenMemHandle failed: {cause}. Possible causes: sender process exited, "
        "GPU memory freed, or CUDA device mismatch. Will retry with backoff."
    ),
    ConnectFault.EVENT_HANDLE_OPEN: "Slot {slot}: failed to open IPC event: {cause}. Will retry with backoff.",
}
# What is normal while no sender runs shows with Debug only.
_QUIET_FAULTS = (ConnectFault.NO_SEGMENT, ConnectFault.SENDER_ENDED)

# Framewaitms: on a frame start with no new frame, wait this long for the sender's doorbell
# before the frame is a repeat. Same rules as the C++ In TOP (cpp_top/src/core/frame_wait.h):
# default 3 ms, range 0-8, 0 turns the wait off.
FRAME_WAIT_DEFAULT_MS = 3
FRAME_WAIT_MAX_MS = 8
# The doorbell is an auto-reset event that wakes ONE waiter, so a second consumer of the
# same name can take the signal. The wait runs in slices and polls write_idx after each:
# a lost signal costs one slice, not the budget.
_FRAME_WAIT_SLICE_MS = 1


def next_wait_slice_ms(remaining_us: float, slice_ms: int = _FRAME_WAIT_SLICE_MS) -> int:
    """Timeout (ms) of the next doorbell wait; 0 when the budget is spent.

    Rounds up, so a remainder under 1 ms still waits (port of next_wait_slice_ms in
    cpp_top/src/core/frame_wait.h).
    """
    if remaining_us <= 0 or slice_ms <= 0:
        return 0
    return min(slice_ms, -(-int(remaining_us) // 1000) or 1)


# Framewaitms guard: the sender's publish cadence, from the slot meta host_timestamp of each
# shown frame (perf_counter seconds; QueryPerformanceCounter, shared by all processes on a
# Windows machine). Skips a wait that cannot get a frame: a sender slower than this receiver
# (a 30 fps camera into a 60 fps project) or a paused sender. Port of PublishCadence /
# cadence_add / cadence_wait_useful in cpp_top/src/core/frame_wait.h: same rules, same numbers.
CADENCE_MIN_SAMPLES = 4  # samples before the guard trusts the period
CADENCE_MAX_OUTLIERS = 4  # consecutive samples over 3 periods: the rate changed, start over
CADENCE_MAX_PERIOD_S = 1.0  # a gap of 1 s or more is a pause, never a sample
CADENCE_SLACK_S = 0.001  # one wait slice of slack on "next publish within the budget"


@dataclass
class PublishCadence:
    """Smoothed seconds per published frame, and the timestamp of the newest frame shown."""

    last_ts: float = 0.0
    period_s: float = 0.0
    samples: int = 0
    outliers: int = 0


def cadence_add(c: PublishCadence, ts: float, idx_step: int) -> None:
    """Add the shown frame with host_timestamp ts, idx_step ring writes after the one before.

    ts <= 0 (a sender that writes no timestamp) leaves the cadence unknown.
    """
    if ts <= 0.0:
        return
    if c.last_ts > 0.0 and ts > c.last_ts and idx_step > 0:
        dt = (ts - c.last_ts) / idx_step
        if dt < CADENCE_MAX_PERIOD_S:
            if c.samples >= CADENCE_MIN_SAMPLES and dt > 3.0 * c.period_s:
                c.outliers += 1
                if c.outliers >= CADENCE_MAX_OUTLIERS:
                    c.samples = 0
                    c.outliers = 0
            else:
                c.period_s = dt if c.samples == 0 else c.period_s + (dt - c.period_s) / 8.0
                c.samples = min(c.samples + 1, CADENCE_MIN_SAMPLES)
                c.outliers = 0
    c.last_ts = ts


def cadence_wait_useful(c: PublishCadence, now_s: float, wait_ms: int) -> bool:
    """True when a wait of wait_ms can get a frame; an unknown cadence returns True.

    False when the next publish is not expected within the budget plus one slice, or the
    newest frame is older than two periods (a paused or stalled sender).
    """
    if c.samples < CADENCE_MIN_SAMPLES or c.period_s <= 0.0 or c.last_ts <= 0.0:
        return True
    since = now_s - c.last_ts
    if since > 2.0 * c.period_s:
        return False
    ahead = c.period_s - since  # time to the next expected publish
    return ahead <= wait_ms / 1000.0 + CADENCE_SLACK_S


# Pre-built NVTX range name strings — eliminates per-frame f-string allocation when NVTX is enabled.
_NVTX_RECEIVER_SLOT_NAMES: tuple[str, ...] = tuple(f"cudalink.receiver.import_frame.slot{i}" for i in range(10))


# CuPy import deferred (heavy; only needed for float16 receiver path)
CUPY_AVAILABLE: bool = False
cp = None


def _numpy() -> Any:
    """numpy, also when it came on sys.path after the import of this module."""
    if numpy is not None:
        return numpy
    import numpy as np_module

    return np_module


def _pixel_layout(fmt: Format) -> tuple[int, int, int, int]:
    """What the pixel format of the Script TOP depends on."""
    return (fmt.kind, fmt.bits, fmt.num_comps, fmt.flags)


@dataclass
class PendingUpdates:
    """Script TOP updates the engine owes after a connect or a format change.

    They are applied outside the cook that found them (update_receiver_resolution /
    update_receiver_format), or taken by script_top_callbacks through the consume methods.
    """

    resolution: bool = False
    format: bool = False  # set when bits_per_comp/format_kind/num_comps changes

    def consume_resolution(self) -> bool:
        """Return True and clear the flag if a resolution update is pending."""
        if self.resolution:
            self.resolution = False
            return True
        return False

    def consume_format(self) -> bool:
        """Return True and clear the flag if a pixel-format update is pending."""
        if self.format:
            self.format = False
            return True
        return False


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class TDReceiverEngine:
    """Receiver-mode engine: puts the frames of a ReceiverSession on the ImportBuffer Script TOP.

    Constructed by the CUDAIPCExtension facade and replaced (not mutated) on
    mode switches - guaranteeing zero state leak between Sender and Receiver.
    """

    def __init__(
        self,
        host: TDHost,
        config: TDReceiverConfig,
        cuda: Any,
        log_fn: Callable,
        num_slots: int,
        device: int,
        shm_name: str,
        verbose: bool,
    ) -> None:
        self._host = host
        self._config = config
        self.cuda = cuda
        self._log = log_fn
        self.num_slots = num_slots
        self.device = device
        self.shm_name = shm_name
        self.verbose_performance = verbose

        self._session = ReceiverSession(
            shm_name,
            self._load_cuda,
            SessionConsumer(accept=self._accept_format, attach=self._attach_ring, detach=self._detach_ring),
            _RetryState(),
        )
        self._runtime_load_logged = False
        # The stream of the event waits and the copies. It stays through a restart of the sender.
        self._stream: Any = None
        # The format of the current sender, or of the last one. Zeros before the first connect.
        self._format = Format.from_overrides((0, 0, 0), "float32")
        self._last_fmt_status: str = ""  # cached set_info_status string; rebuilt on format change
        self._pending = PendingUpdates()

        # Engine-private F16 conversion scratch (mutable per-format caches; not value objects)
        self._f16_cpu_buf = None
        self._f32_cpu_buf = None
        self._f16_pinned_ptr = None
        self._f16_host_registered = False  # True only when pageable fallback was page-locked via cudaHostRegister
        self._cupy_f32_buf = None
        self._cupy_f16_views: list = []
        self._cached_shape = None

        self._diag_frames_since_reinit: int = 0

        # frame_count mirrored from sender SHM - exposed for get_stats()
        self.frame_count = 0

        # Slot meta of the frame on the output (set after a successful copy), plus the
        # session-lifetime gap counters the In TOP shows as frame_gap_count /
        # producer_skip_count.
        self.last_slot_meta: SlotMeta = EMPTY_SLOT_META
        # write_idx of the last frame that reached the output; 0 = none from this ring.
        # Not the one of the session: that one also advances for a frame the copy drops.
        self._shown_write_idx: int = 0
        self.last_latency_us: float = 0.0
        self.frame_gap_count: int = 0
        self.producer_skip_count: int = 0

        # Framewaitms doorbell wait: handle opened on the first waiting frame start (None
        # until the sender has made the event), and the frames the wait got.
        self._doorbell_handle: object = None
        self.frame_wait_rescued_count: int = 0
        # Guard: publish cadence from _record_slot_meta(), and the no-frame frame starts
        # that skipped the wait because it could not get a frame.
        self.publish_cadence: PublishCadence = PublishCadence()
        self.frame_wait_skipped_count: int = 0

        # Per-frame performance tracking for Debug summary line — shares
        # ReportWindow with TDSenderEngine.
        self._rx_report_every: int = config.report_every
        self._rx_window = ReportWindow()

    # --- Read-only views of the session ---

    @property
    def _initialized(self) -> bool:
        return self._session.conn is not None

    @property
    def shm_handle(self) -> object:
        conn = self._session.conn
        return None if conn is None else conn.shm_handle

    @property
    def dev_ptrs(self) -> list:
        conn = self._session.conn
        return [] if conn is None else conn.dev_ptrs

    @property
    def write_idx(self) -> int:
        return self._session.last_write_idx

    @property
    def _retry(self) -> _RetryState:
        return self._session.retry

    # --- Engine verbs (replace facade-poke patterns) ---

    def request_immediate_reconnect(self) -> None:
        """Force next import_frame to attempt reconnection.

        Called from parexecute_callbacks after IPC name or slot-count changes.
        """
        self._retry.request_immediate_reconnect()

    def consume_pending_resolution(self) -> tuple | None:
        """Return (width, height) if resolution sync is pending, else None (and clear flag).

        For the cook of ImportBuffer, which sets the pars of the Script TOP.
        """
        if self._pending.consume_resolution():
            return (self._format.width, self._format.height)
        return None

    def consume_pending_format(self) -> str | None:
        """Return the TD par.format string if a pixel-format update is pending, else None.

        For the cook of ImportBuffer in the fallback path (modoutsidecook disabled), as
        consume_pending_resolution().

        Returns a string like 'rgba16fixed', 'r32float', 'rgba8fixed', etc., or None.
        """
        if self._pending.consume_format():
            return td_format_string(self._format)
        return None

    # --- Sender verbs: no-ops here, so the facade calls the engine in either mode ---
    # (CUDAIPCExtension._Engine). Each returns what the facade returned in Receiver mode.

    def initialize(
        self, width: int, height: int, channels: int = 4, buffer_size: int | None = None, extra_flags: int = 0
    ) -> bool:
        return False

    def export_frame(self, top_op: object = None) -> bool:
        return False

    def _check_deferred_cleanup(self) -> None:
        free_retired_rings()  # of the Sender that this COMP was before a Mode change

    # --- Core API ---

    def is_ready(self) -> bool:
        """True while connected: every GPU buffer slot is open."""
        return self._session.conn is not None

    def has_new_frame(self) -> bool:
        """False when import_frame() would find nothing, so that the cook of ImportBuffer can be skipped.

        A cheap read of the segment on each frame start. True for a new frame, and for all else
        that import_frame() must see: no connection yet, a restart, a shutdown, a crash.
        """
        return self._session.needs_poll()

    def frame_wait_ms(self) -> int:
        """Framewaitms par as a wait budget in ms, clamped to 0..FRAME_WAIT_MAX_MS.

        A COMP without the par (a .tox built before it existed) gets the default.
        """
        value = self._host.param_value("Framewaitms")
        if value is None:
            return FRAME_WAIT_DEFAULT_MS
        try:
            wait_ms = int(value)
        except (TypeError, ValueError):
            return FRAME_WAIT_DEFAULT_MS
        return min(max(wait_ms, 0), FRAME_WAIT_MAX_MS)

    def wait_for_new_frame(self, wait_ms: int | None = None) -> bool:
        """Wait up to wait_ms for the sender's doorbell; True when has_new_frame() turned True.

        For a frame start where has_new_frame() returned False. Sender and receiver
        cook at the same rate with a slowly drifting phase; when the publish lands just
        after this poll, jitter makes repeat/skip pairs. The wait turns those repeats into
        new frames that come a little later. It blocks TD's main thread for at most the
        budget plus one slice. Returns False at once when the wait is off, the receiver is
        not connected, or the sender made no doorbell (doorbell=False in its policy, a 1.x sender,
        non-Windows): the classic poll-once behaviour.
        """
        if wait_ms is None:
            wait_ms = self.frame_wait_ms()
        if wait_ms <= 0 or self._session.conn is None:
            return False
        if not cadence_wait_useful(self.publish_cadence, time.perf_counter(), wait_ms):
            # Next publish not due within the budget (slower sender) or sender paused.
            self.frame_wait_skipped_count += 1
            return False
        if self._doorbell_handle is None:
            # Retried on each waiting frame start until the sender has made the event.
            self._doorbell_handle = _doorbell.open_doorbell(_doorbell.doorbell_event_name(self.shm_name))
            if self._doorbell_handle is None:
                return False

        deadline = time.perf_counter() + wait_ms / 1000.0
        # Iteration cap: _doorbell.wait() returns False for a timeout and for a failed wait,
        # and a failed wait returns at once. Without the cap a dead handle would spin here.
        for _ in range(2 * wait_ms + 2):
            slice_ms = next_wait_slice_ms((deadline - time.perf_counter()) * 1e6)
            if slice_ms == 0:
                break
            # A wake can be a stale signal from a publish already read, and a timeout can
            # hide a signal another consumer took: poll after both.
            _doorbell.wait(self._doorbell_handle, slice_ms)
            if self.has_new_frame():
                self.frame_wait_rescued_count += 1
                return True
        return False

    def _close_doorbell(self) -> None:
        """Close the Framewaitms doorbell handle (idempotent)."""
        if self._doorbell_handle is not None:
            _doorbell.close(self._doorbell_handle)
            self._doorbell_handle = None

    def _record_slot_meta(self, prev_write_idx: int, write_idx: int, meta: SlotMeta) -> None:
        """Store the shown frame's slot meta and count gaps (same rules as the C++ In TOP)."""
        step = classify_frame_step(prev_write_idx, self.last_slot_meta.producer_frame, write_idx, meta.producer_frame)
        if step is FrameStep.FRAME_GAP:
            self.frame_gap_count += 1
        elif step is FrameStep.PRODUCER_SKIP:
            self.producer_skip_count += 1
        self.last_slot_meta = meta
        ts = meta.host_timestamp
        self.last_latency_us = (time.perf_counter() - ts) * 1e6 if ts > 0 else 0.0
        # The first frame of a ring (prev_write_idx 0) starts the cadence over.
        if prev_write_idx == 0:
            self.publish_cadence = PublishCadence()
        cadence_add(self.publish_cadence, ts, (write_idx - prev_write_idx) & 0xFFFFFFFF)

    def slot_meta_channels(self) -> dict[str, float]:
        """Slot meta of the frame on the output, as the `slot_meta` Script CHOP channels.

        Same names and meaning as the C++ In TOP Info CHOP: producer_frame is shown mod
        2^24 (exact in float32); ``last_slot_meta.producer_frame`` has the full value.
        """
        meta = self.last_slot_meta
        # No zip(strict=True): it needs Python 3.10 and this file runs on 3.9. The test
        # suite checks that the result has exactly SLOT_META_CHANNELS, in order.
        values = (
            float(meta.producer_frame % INFO_CHOP_FRAME_MOD),
            float(meta.stream_id),
            float(self.last_latency_us),
            float(self.frame_gap_count),
            float(self.producer_skip_count),
        )
        return dict(zip(SLOT_META_CHANNELS, values))

    def get_stats(self) -> dict:
        """Receiver statistics dict."""
        return {
            "mode": "Receiver",
            "initialized": self._initialized,
            "frame_count": self.frame_count,
            "shm_name": self.shm_name,
            "num_slots": self.num_slots,
            "rx_resolution": (
                f"{self._format.width}x{self._format.height}x{self._format.num_comps}"
                if self._format.width > 0
                else "N/A"
            ),
            "rx_buffer_size_mb": self._format.frame_nbytes / 1024 / 1024 if self._format.frame_nbytes > 0 else 0,
            "rx_last_write_idx": self._session.last_write_idx,
            "rx_frame_wait_rescued": self.frame_wait_rescued_count,
            "rx_frame_wait_skipped": self.frame_wait_skipped_count,
            "rx_dev_ptrs": [f"0x{ptr.value:016x}" if ptr else "NULL" for ptr in self.dev_ptrs],
        }

    def import_frame(self, handle: object) -> bool:
        """Put the next frame of the sender on ImportBuffer (Script TOP).

        Can be called from:
        - Inside the cook of ImportBuffer (TD 2023+ compatibility)
        - A frame start, with modoutsidecook enabled (TD 2025+)

        Args:
            handle: TOPHandle wrapping the ImportBuffer Script TOP (wrapped by facade)

        Returns:
            True when a new frame is on the TOP, False otherwise.
        """
        # Check Active parameter (hot path via TDHost.is_active())
        if not self._host.is_active():
            return False

        step = self._session.poll()
        if step.state is SessionState.NO_FRAME:
            return False
        if step.state is not SessionState.NEW_FRAME:
            self._on_sender_change(step)
            return False

        _nvtx_push(_NVTX_RECEIVER_SLOT_NAMES[step.slot], "blue")
        try:
            return self._show_frame(handle, step)
        except (RuntimeError, OSError) as e:
            self._log(f"Import failed: {e}", force=True)
            traceback.print_exc()
            return False
        finally:
            _nvtx_pop()

    def _show_frame(self, handle: object, step: SessionStep) -> bool:
        """Copy the frame of ``step`` to the TOP, then count and report it."""
        conn = self._session.conn
        slot, write_idx = step.slot, step.write_idx
        if not self._rx_window.started:
            # Session baseline for windowed FPS (frame_count is never reset).
            self._rx_window.start(time.perf_counter(), self.frame_count)

        diag = self.verbose_performance and self._diag_frames_since_reinit < 5
        if diag:
            self._diag_frames_since_reinit += 1
        t_event = time.perf_counter() if diag else 0.0

        # Wait on IPC event for this slot (stream-ordered, non-blocking to CPU)
        with _nvtx_verbose("cudalink.receiver.event_wait", "blue"):
            if conn.ipc_events[slot]:
                self.cuda.stream_wait_event(self._stream, conn.ipc_events[slot], 0)
            else:
                # Fallback when no IPC event: drain the stream now.
                self.cuda.stream_synchronize(self._stream)

        t_copy = time.perf_counter()
        address = conn.dev_ptrs[slot].value
        if not self._copy_to_top(handle, slot, address):
            return False
        copy_s = time.perf_counter() - t_copy
        self._rx_window.add_sample(copy_s)

        if diag:
            self._log(
                f"[DIAG] import_frame #{self._diag_frames_since_reinit}: "
                f"slot={slot} write_idx={write_idx} addr=0x{address:x} "
                f"stream_wait={(t_copy - t_event) * 1000.0:.2f}ms copyCUDAMemory={copy_s * 1000.0:.2f}ms",
            )

        self.frame_count += 1
        self._record_slot_meta(self._shown_write_idx, write_idx, step.meta)
        self._shown_write_idx = write_idx

        if not self._last_fmt_status:
            # Only the first frame of a ring builds it: _attach_ring() resets it to "".
            self._last_fmt_status = f"{self._format.width}x{self._format.height} {td_format_string(self._format)}"
        self._host.set_info_status(self._last_fmt_status)

        # Debug summary line — matches standalone Python receiver format
        if self.verbose_performance and self.frame_count % self._rx_report_every == 0:
            now = time.perf_counter()
            sent = step.meta.host_timestamp  # producer perf_counter() at publish
            latency_ms = (now - sent) * 1000.0 if sent > 0 else 0.0
            fps = self._rx_window.fps(now, self.frame_count)
            avg_copy_us = self._rx_window.avg_and_reset() * 1e6
            self._log(
                f"Frame {self.frame_count:5d} | {fps:5.1f} FPS | "
                f"shape={self._format.shape} dtype={self._format.dtype_str} | "
                f"latency={latency_ms:.2f} ms | copy={avg_copy_us:.1f} µs avg "
                f"(slot={slot}, write_idx={write_idx})"
            )
        return True

    def _copy_to_top(self, handle: object, slot: int, address: int) -> bool:
        """Copy one slot to the TOP, ordered after its event on the stream. False: the frame is dropped."""
        if self._format.dtype_str != "float16":
            handle.copy_cuda_memory(
                address, self._format.frame_nbytes, self._cached_shape, stream=int(self._stream.value)
            )
            return True
        if CUPY_AVAILABLE and self._cupy_f32_buf is not None:
            return self._copy_float16_on_gpu(handle, slot)
        return self._copy_float16_on_cpu(handle, address)

    def _copy_float16_on_gpu(self, handle: object, slot: int) -> bool:
        """Convert float16 to float32 on the GPU, then copy that. Nothing goes over PCIe."""
        stream = int(self._stream.value)
        try:
            # The cast runs on the stream of the copy, so the copy comes after it.
            with cp.cuda.ExternalStream(stream):
                cp.copyto(self._cupy_f32_buf, self._cupy_f16_views[slot], casting="same_kind")
            handle.copy_cuda_memory(
                self._cupy_f32_buf.data.ptr,
                self._format.frame_nbytes * 2,  # float32 has 2x the bytes
                self._cached_shape,
                stream=stream,
            )
        except Exception as e:  # noqa: BLE001  # CuPy OutOfMemoryError is not MemoryError/RuntimeError — keep broad so a GPU OOM here degrades this frame instead of escaping into onCook
            self._log(f"float16 GPU conversion failed ({e}); dropping frame", force=True)
            return False
        return True

    def _copy_float16_on_cpu(self, handle: object, address: int) -> bool:
        """D2H copy, numpy cast, copyNumpyArray: without CuPy, or after its GPU buffer did not fit."""
        if self._f16_cpu_buf is None or self._f32_cpu_buf is None:
            self._log("[CUDAIPCLink] float16 CPU buffers not allocated — skipping frame", force=True)
            return False
        cpu_ptr = self._f16_cpu_buf.ctypes.data_as(c_void_p)
        self.cuda.memcpy_async(cpu_ptr, c_void_p(address), self._format.frame_nbytes, 2, self._stream)
        self.cuda.stream_synchronize(self._stream)
        numpy.copyto(self._f32_cpu_buf, self._f16_cpu_buf.reshape(self._format.shape), casting="same_kind")
        handle.copy_numpy_array(self._f32_cpu_buf)
        return True

    def update_receiver_resolution(self, handle: object) -> bool:
        """Update ImportBuffer resolution from outside the cook cycle.

        For a frame start, with modoutsidecook enabled on the Script TOP (TD 2025+). Without it, the
        cook of ImportBuffer takes the update first (consume_pending_resolution), and this does nothing.

        Args:
            handle: TOPHandle wrapping the ImportBuffer Script TOP (wrapped by facade)

        Returns:
            True if resolution was updated, False if no update needed or not applicable
        """
        if not self._pending.resolution:
            return False

        try:
            handle.set_resolution(self._format.width, self._format.height)
            self._pending.resolution = False
            self._log(
                f"Set ImportBuffer resolution to {self._format.width}x{self._format.height} (from Execute DAT)",
                force=True,
            )
            return True
        except (AttributeError, RuntimeError) as e:
            self._log(f"Could not set ImportBuffer resolution: {e}", force=True)
            return False

    def update_receiver_format(self, handle: object) -> bool:
        """Update ImportBuffer pixel format from outside the cook cycle.

        For a frame start, beside update_receiver_resolution().
        Sets par.format on the Script TOP so copyCUDAMemory allocates an output
        texture of the correct pixel depth — preventing partial writes when dtype
        changes (e.g. float32→uint16 would only fill half a float32-sized texture).

        Args:
            handle: TOPHandle wrapping the ImportBuffer Script TOP.

        Returns:
            True if the format was updated, False if no update needed or not applicable.
        """
        if not self._pending.format:
            return False
        try:
            fmt = td_format_string(self._format)
            handle.set_format(fmt)
            self._pending.format = False
            self._log(f"Set ImportBuffer pixel format to {fmt!r}", force=True)
            return True
        except (AttributeError, RuntimeError) as e:
            self._log(f"Could not set ImportBuffer pixel format: {e}", force=True)
            return False

    def initialize_receiver(self) -> bool:
        """Connect to the sender now, without the wait of the retry.

        Returns:
            True when connected, False when the connect failed (the log says why).
        """
        try:
            self._session.connect()
        except (OSError, RuntimeError, ValueError) as e:
            self._on_connect_failure(e)
            return False
        return True

    # --- What the session found, other than a frame ---

    def _on_sender_change(self, step: SessionStep) -> None:
        """Log a failed connect, or the end or the restart of the sender."""
        if step.state is SessionState.WAITING:
            if step.error is not None:
                self._on_connect_failure(step.error)
                self._log_retry(step.notice)
            return
        if step.state is SessionState.SHUTDOWN:
            self._log("Sender shutdown detected. Cleaning up.", force=True)
        elif step.state is SessionState.CRASHED:
            self._log("Sender process ended without a clean close (crash or forced end). Cleaning up.", force=True)
        elif step.error is None:
            return  # a restart that the session followed: _attach_ring() logged it
        else:
            self._log_connect_error(step.error)
            self._log("In-place refresh failed — falling back to full reinit.", force=True)
        self._end_session()

    def _on_connect_failure(self, error: Exception) -> None:
        self._log_connect_error(error)
        self._destroy_stream()

    def _log_connect_error(self, error: Exception) -> None:
        fault = getattr(error, "fault", None)
        if fault is None:  # not about the segment, so the traceback helps
            self._log(f"Receiver initialization failed: {error}", force=True)
            traceback.print_exception(type(error), error, error.__traceback__)
            return
        text = _CONNECT_FAULT_TEXTS.get(fault)
        message = str(error) if text is None else text.format(shm_name=self.shm_name, **error.detail)
        self._log(message, force=fault not in _QUIET_FAULTS)

    def _log_retry(self, notice: BackoffNotice | None) -> None:
        if notice is BackoffNotice.WAITING:
            self._log(
                f"Waiting for sender... (attempt {self._retry.connect_attempts}, "
                f"next retry in {self._retry.retry_interval_frames} frames)"
            )
        elif notice is BackoffNotice.NOW_SILENT:
            self._log("Sender not found. Will keep retrying silently.", force=True)

    def _end_session(self) -> None:
        """Let go of what belongs to the sender that the session just left."""
        self._destroy_stream()
        self._close_doorbell()
        self.publish_cadence = PublishCadence()
        # The Status text was the format of this stream (set_info_status in _show_frame).
        self._host.clear_status()
        # The next sender gets a fresh window baseline.
        self._rx_window.reset()
        self._log("Receiver cleanup complete", force=True)

    def _destroy_stream(self) -> None:
        if self._stream is None:
            return
        try:
            self.cuda.destroy_stream(self._stream)
        except (RuntimeError, OSError) as e:
            self._log(f"Error destroying receiver stream: {e}", force=True)
        self._stream = None

    # --- What the session calls for each ring of the sender (SessionConsumer) ---

    def _load_cuda(self) -> Any:
        """The CUDA port of a connect."""
        # The `cuda` constructor argument wins (tests, and a caller that already holds a
        # port). Without one, wrap the process-wide runtime in the production adapter.
        if self.cuda is None:
            self.cuda = CTypesCUDAAdapter(get_cuda_runtime(device=self.device))
        if not self._runtime_load_logged:
            self._log(f"Loaded CUDA runtime on device {self.cuda.get_device()}", force=True)
            self._runtime_load_logged = True
        return self.cuda

    def _accept_format(self, fmt: Format) -> None:
        """Make the stream of this session: a CUDA context must exist before the first handle opens."""
        if self._stream is not None:
            return  # a restart keeps it
        self._log(
            f"Read metadata: {fmt.width}x{fmt.height}x{fmt.num_comps}, "
            f"kind={fmt.kind} bits={fmt.bits} flags=0x{fmt.flags:04x}, "
            f"buf_size={fmt.frame_nbytes}",
            force=True,
        )
        self._stream = self.cuda.create_stream_with_priority(flags=0x01)  # non-blocking
        self._log(f"Created receiver stream: 0x{int(self._stream.value):016x}", force=True)

    def _attach_ring(self, conn: IPCConnection, fmt: Format) -> None:
        """Build what the copies from this ring need, and note what the Script TOP must change."""
        old_conn = self._session.conn  # None at a connect, the ring before this one at a restart
        old_fmt, self._format = self._format, fmt
        self._last_fmt_status = ""
        self._shown_write_idx = 0
        # Informational: self.num_slots stays the value of the Sender mode.
        if old_conn is None or conn.num_slots != old_conn.num_slots:
            self._host.set_param_value("Numslots", conn.num_slots)
        if old_conn is None:
            self._log_new_ring(conn)
            self._diag_frames_since_reinit = 0

        # Always both on a connect. The Script TOP and the MonoAlphaFix Reorder TOP keep the format
        # of the last stream (or the one the project file saved), so "rgba32float is the default,
        # skip it" left MonoAlphaFix active after a change from Mono+Alpha back to RGBA. A write of
        # the same value costs nothing.
        if old_conn is None or (fmt.width, fmt.height) != (old_fmt.width, old_fmt.height):
            self._pending.resolution = True
        # par.format sets the bit depth and the channel layout of the output texture (flags: RG or
        # Mono+Alpha at the same channel count). With the old one, a copy fills it in part only.
        if old_conn is None or _pixel_layout(fmt) != _pixel_layout(old_fmt):
            self._pending.format = True

        if fmt.dtype_str == "float16":
            self._build_f16_staging(conn, fmt)
        # copyCUDAMemory() takes no float16: the engine converts it to float32 before the copy.
        # float32 also stands in for a dtype that numpy does not have (bfloat16).
        is_numpy_dtype = fmt.dtype_str != "float16" and fmt.numpy_dtype is not None
        shape_dtype = fmt.numpy_dtype.type if is_numpy_dtype else _numpy().float32
        self._cached_shape = self._host.make_cuda_shape(fmt.width, fmt.height, fmt.num_comps, shape_dtype)

        size = f"{fmt.width}x{fmt.height}x{fmt.num_comps}"
        if old_conn is None:
            self._log(f"Receiver initialized: {conn.num_slots} slots, {size}", force=True)
        else:
            self._log(
                f"Sender updated (v{old_conn.ipc_version} -> v{conn.ipc_version}). Format refreshed in-place: "
                f"{size}, kind={fmt.kind} bits={fmt.bits} (handles reopened)",
                force=True,
            )

    def _log_new_ring(self, conn: IPCConnection) -> None:
        write_idx = read_write_idx(conn.shm_handle.buf)
        self._log(f"Producer write_idx={write_idx} (0 = no frames sent yet)", force=True)
        for slot, dev_ptr in enumerate(conn.dev_ptrs):
            self._log(f"[IPC-HEX] slot{slot} read handle prefix: {bytes(conn.ipc_handles[slot])[:16].hex()}...")
            self._log(
                f"Opened slot {slot}: GPU at 0x{dev_ptr.value:016x}, event={'YES' if conn.ipc_events[slot] else 'NO'}",
                force=True,
            )

    def _detach_ring(self) -> None:
        """Free what _attach_ring() built, before the handles close (idempotent)."""
        self._release_f16_staging()
        self._cached_shape = None

    def _build_f16_staging(self, conn: IPCConnection, fmt: Format) -> None:
        """Allocate the float16 conversion scratch for this ring.

        copyCUDAMemory has no float16 input, so a float16 sender is converted either
        on the GPU (CuPy views over each slot's dev_ptr + a float32 staging buffer) or
        via a D2H copy into a pinned (or page-locked pageable) host buffer.
        """
        np_module = _numpy()
        n_elems = fmt.width * fmt.height * fmt.num_comps
        f16_bytes = n_elems * 2
        try:
            import ctypes as _ctypes

            self._f16_pinned_ptr = self.cuda.malloc_host_alloc(f16_bytes)
            _buf = (_ctypes.c_ubyte * f16_bytes).from_address(self._f16_pinned_ptr.value)
            self._f16_cpu_buf = np_module.frombuffer(_buf, dtype=np_module.float16)
            self._log("float16 receiver: allocated pinned CPU buffer for D2H (async path)", force=True)
        except (RuntimeError, OSError) as _e:
            self._f16_pinned_ptr = None
            self._f16_cpu_buf = np_module.empty(n_elems, dtype=np_module.float16)
            self._log(f"float16 receiver: pinned alloc failed ({_e}), using pageable buffer", force=True)
            # R3: page-lock the pageable fallback buffer so D2H runs at pinned bandwidth
            try:
                self.cuda.host_register(self._f16_cpu_buf.ctypes.data, self._f16_cpu_buf.nbytes)
                self._f16_host_registered = True
                self._log("float16 receiver: pageable buffer page-locked via cudaHostRegister", force=True)
            except (RuntimeError, OSError) as _re:
                self._f16_host_registered = False
                self._log(f"float16 receiver: host_register skipped ({_re})", force=True)
        self._f32_cpu_buf = np_module.empty(fmt.shape, dtype=np_module.float32)

        # GPU-side float32 staging buffer for CuPy conversion path
        global CUPY_AVAILABLE, cp
        if cp is None:
            try:
                import cupy as cp  # noqa: PLC0415

                CUPY_AVAILABLE = True
            except ImportError:
                CUPY_AVAILABLE = False

        if CUPY_AVAILABLE:
            try:
                self._cupy_f32_buf = cp.empty(fmt.shape, dtype=cp.float32)
                self._log(
                    "float16 receiver: CuPy GPU float32 buffer allocated (GPU-side conversion path)",
                    force=True,
                )
                self._cupy_f16_views = []
                for dev_ptr in conn.dev_ptrs:
                    mem = cp.cuda.UnownedMemory(dev_ptr.value, fmt.frame_nbytes, owner=self)
                    self._cupy_f16_views.append(
                        cp.ndarray(fmt.shape, dtype=cp.float16, memptr=cp.cuda.MemoryPointer(mem, 0))
                    )
            except Exception as _e:  # noqa: BLE001  # CuPy OutOfMemoryError is not MemoryError; keep broad so alloc failures always degrade to CPU fallback
                self._cupy_f32_buf = None
                self._cupy_f16_views = []
                self._log(
                    f"float16 receiver: CuPy GPU buffer alloc failed ({_e}), CPU fallback active",
                    force=True,
                )

    def _release_f16_staging(self) -> None:
        """Free the float16 conversion scratch built by _build_f16_staging() (idempotent)."""
        # Free pinned float16 D2H buffer if allocated
        if self._f16_pinned_ptr is not None:
            try:
                self.cuda.free_host(self._f16_pinned_ptr)
            except (RuntimeError, OSError) as e:
                self._log(f"free_host skipped (context gone): {e}")
            self._f16_pinned_ptr = None
        # R3: unregister the pageable fallback buffer if it was page-locked
        if self._f16_host_registered and self._f16_cpu_buf is not None:
            try:
                self.cuda.host_unregister(self._f16_cpu_buf.ctypes.data)
            except (RuntimeError, OSError) as e:
                self._log(f"host_unregister skipped (context gone): {e}")
            self._f16_host_registered = False
        self._f16_cpu_buf = None
        self._f32_cpu_buf = None
        self._cupy_f32_buf = None  # CuPy memory pool handles GPU free on GC
        self._cupy_f16_views = []

    def cleanup(self) -> None:
        """Let go of the sender. The next import_frame() looks for one again, at once."""
        if self._session.conn is None:
            return
        self._session.close()
        self._end_session()
