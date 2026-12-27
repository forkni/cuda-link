# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
Importer port — Protocol, value objects, and outcome type.

Contains everything a caller needs to express "what the Importer needs from CUDA"
as a structural type, plus the four value objects that form the public interface:

  ImportSpec        — immutable frame geometry + SHM routing + timeout
  ImportPolicy      — immutable behavioural knobs (env-readable, preset constructors)
  ImportResult      — result of Importer.get_frame*() (generic over frame type)
  ImportOutcome     — NEW_FRAME / NO_FRAME / SHUTDOWN / RECONNECTING / TIMEOUT
  ImporterCudaPort  — Protocol satisfied by CTypesCUDAAdapter and FakeCUDAAdapter
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Generic, TypeVar

from ._env import env_bool, env_int, env_str
from ._exporter_port import CudaPort as ImporterCudaPort  # noqa: F401 — re-exported for callers

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImportSpec:
    """Immutable description of one import channel — SHM routing + geometry hints.

    shm_name is the only required field. shape and dtype may be None to enable
    auto-detection from the SHM metadata block written by the producer. A segment
    without metadata is not ready: open() waits for the producer, or raises
    ProtocolError with reconnect_enabled=False.

    A fixed shape or dtype must be the sender's: if it is not, open() and get_frame*()
    raise FormatMismatchError.

    Both the Importer and any downstream consumer must agree on all fields.
    The SHM name is the only routing key.
    """

    shm_name: str
    device: int = 0
    shape: tuple[int, int, int] | None = None
    dtype: str | None = None
    timeout_ms: float = 5000.0


@dataclass(frozen=True)
class ImportPolicy:
    """Immutable set of behavioural knobs for the Importer.

    All CUDALINK_* env-var reads are concentrated in from_env(). Pass a frozen
    ImportPolicy into Importer.open() so the importer never touches os.environ
    on the per-frame hot path.
    """

    # Spin budget on cudaEventQuery before the wait falls back to a timer nap. The nap takes
    # about 0.5 ms on Windows (waitable-timer floor), so the budget must cover the normal
    # completion time of the sender's slot event. A C++ Out TOP publishes without a sync and
    # its event completes 0.11-0.28 ms after publish (measured 2026-11-18, 1280x1280, p95
    # 0.28 ms); the former 200 us sat inside that range, so get_frame() flipped between
    # 0.2 ms and 0.75 ms. The spin ends when the event is ready: a sender that syncs before
    # publish (the .tox Sender) costs nothing extra.
    wait_spin_us: int = 500
    d2h_num_streams: int = 1
    d2h_stream_high_priority: bool = False
    allow_pageable_fallback: bool = False
    # opt-in pipelined D2H — enqueue current slot's copy, return previous frame.
    # First call returns NO_FRAME; steady-state adds +1 frame latency in exchange for
    # overlapping D2H with consumer CPU work.  Only beneficial when consumer takes
    # longer than D2H copy time (~0.5–2 ms for 4K RGBA).
    d2h_pipelined: bool = False
    # R1: GPU-side wait for get_frame() (torch backend only).
    # When True and no explicit stream= is passed, issues cudaStreamWaitEvent on
    # torch.cuda.current_stream() instead of CPU-polling the IPC event.  The CPU
    # returns immediately; ordering is enforced by the GPU scheduler.  Consequence:
    # ImportOutcome.TIMEOUT is unreachable on this path (a hung producer stalls the
    # stream rather than raising TimeoutError).  Opt-in; default=False preserves the
    # existing CPU-spin/sleep behaviour and TIMEOUT detection.
    # Enable via CUDALINK_TORCH_GPU_WAIT=1.
    torch_gpu_wait: bool = False
    # R1-adaptive: auto-promote to gpu-wait once real sleep-blocking is detected (torch only).
    # Monitors the cpu-spin/sleep ratio over a sliding window; when the fraction of frames that
    # fell through to the 1ms sleep reaches gpu_wait_adaptive_sleep_pct% of the window, the
    # importer latches into GPU-side wait for the rest of the session (one-way — never reverts).
    # Carries the same TIMEOUT-unreachable consequence as torch_gpu_wait above.
    # Sensible at 30 fps (measured ~20% sleep) but NOT at 60 fps (0% sleep) — correctly stays
    # in cpu-spin mode at 60 fps.
    # Enable via CUDALINK_TORCH_GPU_WAIT_ADAPTIVE=1.
    torch_gpu_wait_adaptive: bool = False
    gpu_wait_adaptive_window: int = 120  # tumbling window size (frames)
    gpu_wait_adaptive_sleep_pct: int = 5  # latch threshold (% of window that slept)
    debug: bool = False
    reconnect_enabled: bool = True
    reconnect_max_attempts: int = 20
    reconnect_backoff_frames: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 120)
    # R2: Win32 named-event doorbell. When True the consumer opens the named
    # event the producer creates and wait_for_doorbell() blocks on it instead of
    # returning False. On since 2.0.0 (the producer signals too); there is no
    # environment variable, code can pass doorbell=False. Auto-reset wakes ONE waiter: with
    # several consumers on one name the wait runs in 1 ms slices and polls
    # write_idx after each, so a taken signal costs one slice. Windows-only; when
    # the event does not exist (a 1.x or doorbell-off producer) the consumer polls.
    doorbell: bool = True
    # R5: native notification-wait backend (compiled _native_waiter extension,
    # built into this wheel on Windows). "auto" (default) uses the native
    # backend when the extension is built, os.name=="nt", and a cudart instance
    # is already loaded in this process — with silent fallback to the Python
    # spin/sleep path on any resolution failure. "native" forces it (raises if
    # unavailable is NOT the behavior — same silent-fallback applies, "native"
    # only skips the "auto" environment gate). "python" always uses today's
    # path, matching pre-R5 behavior exactly. Activating the native backend forces the doorbell open
    # for that connection even if `doorbell` above is False — the native
    # backend's block phase cannot reach its <10us target without it (the
    # Windows sleep-loop floor is ~1ms, language-independent).
    # Enable/override via CUDALINK_WAIT_BACKEND=auto|native|python.
    wait_backend: str = "auto"

    @classmethod
    def from_env(cls) -> ImportPolicy:
        """Read all CUDALINK_* env vars and return a frozen policy."""
        return cls(
            wait_spin_us=env_int("CUDALINK_WAIT_SPIN_US", default=500),
            # default=1 vs 0 is equivalent: max(1, ...) clamps either to 1
            d2h_num_streams=max(1, env_int("CUDALINK_D2H_STREAMS", default=1)),  # pragma: no mutate
            d2h_stream_high_priority=env_str("CUDALINK_D2H_STREAM_PRIO", default="normal") == "high",
            allow_pageable_fallback=env_bool("CUDALINK_ALLOW_PAGEABLE_FALLBACK", default=False),
            d2h_pipelined=env_bool("CUDALINK_D2H_PIPELINED", default=False),
            torch_gpu_wait=env_bool("CUDALINK_TORCH_GPU_WAIT", default=False),
            torch_gpu_wait_adaptive=env_bool("CUDALINK_TORCH_GPU_WAIT_ADAPTIVE", default=False),
            gpu_wait_adaptive_window=env_int("CUDALINK_GPU_WAIT_ADAPTIVE_WINDOW", default=120),
            gpu_wait_adaptive_sleep_pct=env_int("CUDALINK_GPU_WAIT_ADAPTIVE_SLEEP_PCT", default=5),
            debug=False,
            reconnect_enabled=env_bool("CUDALINK_IMPORT_RECONNECT", default=True),
            reconnect_max_attempts=env_int("CUDALINK_IMPORT_RECONNECT_MAX_ATTEMPTS", default=20),
            wait_backend=env_str("CUDALINK_WAIT_BACKEND", default="auto"),
        )

    @classmethod
    def for_testing(cls) -> ImportPolicy:
        """Preset safe for unit tests without a real GPU.

        Disables spin-wait, multi-stream D2H, stream priority, and enables
        pageable fallback so tests can run with FakeCUDAAdapter without any GPU.
        reconnect_enabled=False so unit tests don't incur reconnect-wait delays.
        wait_backend="python" so tests never attempt to import the compiled
        _native_waiter extension (would silently fail-and-fallback anyway, but
        this keeps GPU-free test runs deterministic and avoids the extra
        import attempt entirely).
        """
        return cls(
            wait_spin_us=0,
            d2h_num_streams=1,
            d2h_stream_high_priority=False,
            allow_pageable_fallback=True,
            debug=False,
            reconnect_enabled=False,
            doorbell=False,
            wait_backend="python",
        )

    @classmethod
    def low_latency(cls) -> ImportPolicy:
        """Preset for minimum per-frame overhead.

        Maximises spin-wait time and enables two-stream D2H for large buffers.
        Suitable for tight consumer loops where CPU sleeps increase jitter.
        """
        return cls(
            wait_spin_us=2000,
            d2h_num_streams=2,
            d2h_stream_high_priority=True,
            allow_pageable_fallback=False,
            debug=False,
        )


class ImportOutcome(Enum):
    """Result classification for a single Importer.get_frame*() call."""

    NEW_FRAME = auto()  # new frame available; ImportResult.frame is populated
    NO_FRAME = auto()  # ring slot not yet updated by producer
    SHUTDOWN = auto()  # producer closed, or its process ended (the log says which).
    # The Importer waits for the next producer; with reconnect_enabled=False it is closed.
    RECONNECTING = auto()  # SHM version changed; IPC handles reopened (retry next tick)
    TIMEOUT = auto()  # producer event wait exceeded ImportSpec.timeout_ms


@dataclass(frozen=True)
class ImportResult(Generic[T]):
    """Result of a single Importer.get_frame*() call.

    outcome is always set. frame is the tensor/array only when
    outcome is ImportOutcome.NEW_FRAME, else None.

    Usage::

        result = importer.get_frame()
        if result.outcome is ImportOutcome.NEW_FRAME:
            process(result.frame)
        elif result.outcome is ImportOutcome.SHUTDOWN:
            break
    """

    outcome: ImportOutcome
    frame: T | None = None


# ---------------------------------------------------------------------------
# ImporterCudaPort — alias for CudaPort
# ---------------------------------------------------------------------------
# CudaPort (in _exporter_port.py) is the unified CUDA Protocol covering both
# exporter and importer operations.  ImporterCudaPort is kept as an explicit
# alias so existing callers (importer.py, __init__.py, tests) need no changes.
#
# The alias was imported above:
#   from ._exporter_port import CudaPort as ImporterCudaPort
#
# Both CTypesCUDAAdapter and FakeCUDAAdapter satisfy it structurally.
