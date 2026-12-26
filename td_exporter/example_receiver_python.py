# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
CUDA-Link Example — Python Receiver (subprocess target)

Receives RGBA frames from TouchDesigner via CUDA IPC.
Run as a subprocess launched by example_receiver_launcher.py (Execute DAT),
or directly from the command line:

    python td_exporter/example_receiver_python.py

Pipeline:  CUDAIPCLink_to_Python  (Sender mode, in TouchDesigner)
               ↓  CUDA IPC  (cudalink_ipc_TD>>Python)
           this script  (separate OS process)
               ↓
           Prints frame stats  →  shape, dtype, FPS, latency, get_frame µs

TD Setup (handled by example_receiver_launcher.py Execute DAT):
    CUDAIPCLink_to_Python → Mode=Sender, Ipcmemname=cudalink_ipc_TD>>Python, Active=ON

Environment variables (all optional):
    CUDALINK_RECEIVER_SHM_NAME     IPC channel name          (default: cudalink_ipc_TD>>Python)
    CUDALINK_RECEIVER_DEVICE       GPU device index           (default: 0)
    CUDALINK_RECEIVER_TIMEOUT_MS   Frame-wait timeout ms      (default: 5000)
    CUDALINK_RECEIVER_REPORT_EVERY Frames between status lines (default: 150)
    CUDALINK_RECEIVER_FRAME_MODE   numpy | torch | cupy       (default: torch; when it cannot be
                                   used: cupy, then numpy)
    CUDALINK_IMPORT_PROFILE        1 = enable lib debug logging
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import re
import sys
import time

if os.environ.get("CUDALINK_IMPORT_PROFILE", "0") == "1":
    logging.basicConfig(level=logging.DEBUG, format="[lib] %(message)s", stream=sys.stdout)

_probe_log_file = os.environ.get("CUDALINK_PROBE_LOG_FILE", "")
if _probe_log_file:
    _root_logger = logging.getLogger()
    if not any(isinstance(h, logging.FileHandler) for h in _root_logger.handlers):
        _fh = logging.FileHandler(_probe_log_file, mode="w", encoding="utf-8")
        _fh.setFormatter(logging.Formatter("[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s"))
        _root_logger.addHandler(_fh)
        if _root_logger.level == logging.NOTSET:
            _root_logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Ensure cuda_link is importable for the console helper (may need sys.path
# patch when run without a pip install, same pattern as main() below).
# ---------------------------------------------------------------------------


_VERSION_RE = r'^__version__\s*=\s*["\']([^"\']+)["\']'
_MAGIC_RE = r"^PROTOCOL_MAGIC\s*(?::\s*\w+)?\s*=\s*(0[xX][0-9A-Fa-f]+)"


def _first_match(path: str, pattern: str) -> str | None:
    """First group of ``pattern`` in the file at ``path``; None when not readable or not found."""
    try:
        with open(path, encoding="utf-8") as f:
            match = re.search(pattern, f.read(), re.MULTILINE)
    except OSError:
        return None
    return match.group(1) if match else None


def _same_build(package_a: str, package_b: str) -> bool:
    """True when two cuda_link package folders have one version and one SHM protocol magic."""
    for rel, pattern in (("__init__.py", _VERSION_RE), ("shm_protocol.py", _MAGIC_RE)):
        value = _first_match(os.path.join(package_a, rel), pattern)
        if value is None or value != _first_match(os.path.join(package_b, rel), pattern):
            return False
    return True


def _forget_cuda_link() -> None:
    for name in [m for m in sys.modules if m == "cuda_link" or m.startswith("cuda_link.")]:
        del sys.modules[name]


def _use_peer_library() -> None:
    """Load cuda_link from CUDALINK_PEER_LIB_PATH (set by the TD launcher) when it is set.

    A cuda-link installed in this Python can be another release with another SHM protocol
    version; it is replaced only then. An installed package with the same version and the same
    protocol magic stays in use (it has the native wait extension). The two are compared as
    files: the installed package is not imported for the comparison. The peer package is
    loaded by file path: sys.path does not change, so no other package in that folder hides
    the ones of this Python.
    """
    root = os.environ.get("CUDALINK_PEER_LIB_PATH", "")
    init = os.path.join(root, "cuda_link", "__init__.py")
    if not root or not os.path.isfile(init):
        return
    package = os.path.dirname(init)
    try:
        installed = importlib.util.find_spec("cuda_link")
    except (ImportError, ValueError):
        installed = None
    if installed is not None and installed.origin and _same_build(os.path.dirname(installed.origin), package):
        return
    spec = importlib.util.spec_from_file_location("cuda_link", init, submodule_search_locations=[package])
    if spec is None or spec.loader is None:
        return
    _forget_cuda_link()
    module = importlib.util.module_from_spec(spec)
    sys.modules["cuda_link"] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 -- fall back to the installed package
        # Also the submodules: one that stays would be mixed into the installed package.
        _forget_cuda_link()
        print(f"[receiver] WARNING: could not load cuda_link from {root}: {exc}", flush=True)


_use_peer_library()

try:
    from cuda_link._console import install_console_ctrl_handler
except ImportError:
    _src = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    if _src not in sys.path:
        sys.path.insert(0, _src)
    from cuda_link._console import install_console_ctrl_handler

# ---------------------------------------------------------------------------
# Windows console control handler — ensures CUDA IPC cleanup runs on
# console X-button close (CTRL_CLOSE_EVENT), which does NOT raise
# KeyboardInterrupt in Python by default.
# ---------------------------------------------------------------------------

# Module-level ref so _do_cleanup can access the importer regardless of call stack.
_importer_ref = None
_cleaned_up = False


def _do_cleanup() -> None:
    """Idempotent CUDA IPC cleanup — safe to call from handler thread and from finally:."""
    global _cleaned_up
    if _cleaned_up:
        return
    _cleaned_up = True
    try:
        if _importer_ref is not None:
            _importer_ref.close()
    except Exception as exc:
        print(f"[receiver] cleanup: importer.close error: {exc}")


# _shutdown.shutdown_via tracks which event triggered shutdown (controls the
# end-of-main "Press Enter" pause).
_shutdown = install_console_ctrl_handler("[receiver]", _do_cleanup)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SHM_NAME = os.environ.get("CUDALINK_RECEIVER_SHM_NAME", "cudalink_ipc_TD>>Python")
DEVICE = int(os.environ.get("CUDALINK_RECEIVER_DEVICE", "0"))
TIMEOUT_MS = float(os.environ.get("CUDALINK_RECEIVER_TIMEOUT_MS", "5000"))
REPORT_EVERY = int(os.environ.get("CUDALINK_RECEIVER_REPORT_EVERY", "150"))
FRAME_MODE = os.environ.get("CUDALINK_RECEIVER_FRAME_MODE", "torch").lower()


def _library_problem(name: str) -> str | None:
    """Why ``name`` (torch or cupy) cannot hold a frame on the GPU here; None when it can."""
    try:
        module = __import__(name)
        usable = module.cuda.is_available() if name == "torch" else module.cuda.runtime.getDeviceCount() > 0
    except Exception as exc:  # noqa: BLE001 -- not installed, a broken install, or no driver
        return str(exc) or type(exc).__name__
    return None if usable else "it has no CUDA device (a CPU-only build?)"


def _choose_frame_mode(requested: str) -> str:
    """``requested``, or the next library that this Python can use: torch, cupy, numpy.

    cupy comes before numpy because it keeps the frame on the GPU, as torch does.
    """
    if requested == "numpy":
        return requested
    problem = _library_problem(requested)
    if problem is None:
        return requested
    mode = "cupy" if requested == "torch" and _library_problem("cupy") is None else "numpy"
    cost = " (each frame is copied to the CPU)" if mode == "numpy" else ""
    print(f"[receiver] {requested!r} cannot be used in this Python: {problem}", flush=True)
    print(f"[receiver]   {sys.executable}", flush=True)
    print(
        f"[receiver]   using {mode}{cost}. Set CUDALINK_RECEIVER_FRAME_MODE={mode} to hide this message.",
        flush=True,
    )
    return mode


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    global _importer_ref

    try:
        from cuda_link import ImportOutcome, ImportSpec, Importer
    except ImportError:
        src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
        src_dir = os.path.normpath(src_dir)
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        try:
            from cuda_link import ImportOutcome, ImportSpec, Importer
        except ImportError:
            print(f"[receiver] ERROR: cuda_link not found. Searched: {src_dir}")
            print("[receiver]   Run: pip install cuda-link  (from the project root)")
            sys.exit(1)

    print("=" * 58)
    print("  CUDA-Link Example  --  TouchDesigner -> Python Receiver")
    print("=" * 58)
    print(f"  channel   : {SHM_NAME}")
    print(f"  device    : {DEVICE}")
    print(f"  timeout   : {TIMEOUT_MS:.0f} ms")
    print(f"  mode      : {FRAME_MODE}")
    print()
    print("  TD: CUDAIPCLink_to_Python  Mode=Sender  Active=ON")
    print()

    spec = ImportSpec(
        shm_name=SHM_NAME,
        device=DEVICE,
        shape=None,  # auto-detected from TD sender
        dtype=None,  # auto-detected from TD sender
        timeout_ms=TIMEOUT_MS,
    )

    print("[receiver] Opening CUDA IPC channel — waiting for TD sender to publish ...\n")
    try:
        importer = Importer.open(spec)
    except Exception as exc:
        print(f"[receiver] ERROR: Importer.open() failed: {exc}")
        sys.exit(1)
    _importer_ref = importer

    # Resolve frame-fetch callable once — avoids per-iteration dispatch overhead
    # and lets the timing wrapper cover all three modes uniformly.
    getters = {"torch": importer.get_frame, "cupy": importer.get_frame_cupy, "numpy": importer.get_frame_numpy}
    if FRAME_MODE not in getters:
        print(f"[receiver] ERROR: unknown CUDALINK_RECEIVER_FRAME_MODE={FRAME_MODE!r} (expected: numpy, torch, cupy)")
        sys.exit(1)
    effective_mode = _choose_frame_mode(FRAME_MODE)
    get_frame = getters[effective_mode]

    profile_on = os.environ.get("CUDALINK_IMPORT_PROFILE", "0") == "1"
    frame_count = 0
    no_frame_count = 0
    doorbell_wake_count = 0  # R2: incremented each time wait_for_doorbell() returns True
    start_time = time.perf_counter()
    last_report = start_time
    last_report_frame = 0  # frame_count at last status line — for windowed (instantaneous) FPS
    last_report_gf_s = 0.0  # get_frame_total_s at last status line — for windowed get_frame avg
    last_report_wait_s = 0.0  # total_wait_event_time at last status line — for windowed wait avg

    # Per-call timing accumulators — updated on NEW_FRAME only (excludes NO_FRAME sleeps).
    get_frame_total_s = 0.0
    get_frame_min_s = float("inf")
    get_frame_max_s = 0.0

    last_outcome = None  # tracks state transitions for RECONNECTING rate-limiting

    try:
        while True:
            gf_t0 = time.perf_counter()
            try:
                result = get_frame()
            except RuntimeError as exc:
                print(
                    f"[receiver] ERROR: get_frame() raised RuntimeError — is the {effective_mode!r} library installed?"
                )
                print(f"  {exc}")
                sys.exit(1)
            gf_dt = time.perf_counter() - gf_t0

            if result.outcome is ImportOutcome.NEW_FRAME:
                frame = result.frame
                assert frame is not None  # guaranteed when outcome is NEW_FRAME
                frame_count += 1
                no_frame_count = 0

                if frame_count == 1:
                    # Printed on the first frame (not after open()) because with
                    # reconnect enabled the connection — and hence the resolved
                    # wait backend — may not exist until get_frame*() succeeds.
                    # getattr: the installed cuda-link may predate wait_backend_name.
                    wb = getattr(importer, "wait_backend_name", "unknown (cuda-link < 1.12.1)")
                    print(f"[receiver] Wait backend: {wb}", flush=True)

                get_frame_total_s += gf_dt
                if gf_dt < get_frame_min_s:
                    get_frame_min_s = gf_dt
                if gf_dt > get_frame_max_s:
                    get_frame_max_s = gf_dt

                if last_outcome is ImportOutcome.RECONNECTING:
                    print("[receiver] Reconnected.", flush=True)

                now = time.perf_counter()
                if frame_count % REPORT_EVERY == 0 or (now - last_report) >= 5.0:
                    # Windowed FPS over the last report interval — reflects the CURRENT
                    # rate, not the lifetime cumulative average (which only climbs
                    # asymptotically and stays diluted by the pre-first-frame idle wait).
                    window_dt = now - last_report
                    window_frames = frame_count - last_report_frame
                    fps = window_frames / window_dt if window_dt > 0 else 0.0
                    latency_ms = importer.last_latency
                    # Windowed get_frame avg — reflects the CURRENT call cost over
                    # the last report interval, not the lifetime cumulative mean
                    # (which climbs asymptotically during warm-up and never resets).
                    window_gf_s = get_frame_total_s - last_report_gf_s
                    avg_gf_us = (window_gf_s / window_frames) * 1e6 if window_frames > 0 else 0.0
                    cur_wait = 0.0
                    if profile_on:
                        stats = importer.get_stats()
                        _w = stats.get("total_wait_event_time", 0.0)
                        cur_wait = _w if isinstance(_w, float) else 0.0
                        profile_suffix = f" | wait={(cur_wait - last_report_wait_s) / max(window_frames, 1):.1f} µs/f"
                    else:
                        profile_suffix = ""
                    db_suffix = f" | doorbell_wakes={doorbell_wake_count}" if doorbell_wake_count else ""
                    print(
                        f"  Frame {frame_count:5d} | {fps:5.1f} FPS | "
                        f"shape={frame.shape} dtype={frame.dtype} | "
                        f"latency={latency_ms:.2f} ms | "
                        f"get_frame={avg_gf_us:.1f} µs avg"
                        f"{profile_suffix}{db_suffix}"
                    )
                    last_report = now
                    last_report_frame = frame_count
                    last_report_gf_s = get_frame_total_s
                    last_report_wait_s = cur_wait

            elif result.outcome is ImportOutcome.NO_FRAME:
                no_frame_count += 1
                # R2 doorbell: block on the Win32 named event (on by default since
                # 2.0.0); returns False immediately with doorbell=False in the policy, a
                # producer without the event, or non-Windows: then poll-sleep.
                if importer.wait_for_doorbell(2.0):
                    doorbell_wake_count += 1
                else:
                    time.sleep(0.001)

            elif result.outcome is ImportOutcome.SHUTDOWN:
                print("[receiver] TD sender shut down — exiting.")
                break

            elif result.outcome is ImportOutcome.RECONNECTING:
                if last_outcome is not ImportOutcome.RECONNECTING:
                    print("[receiver] Producer restarted — reconnecting ...", flush=True)

            elif result.outcome is ImportOutcome.TIMEOUT:
                print(f"[receiver] Frame wait timed out after {TIMEOUT_MS:.0f} ms — TD sender may be paused.")
                time.sleep(0.1)

            last_outcome = result.outcome

    except KeyboardInterrupt:
        print(f"\n[receiver] Stopped after {frame_count} frames.")

    finally:
        _do_cleanup()
        total = time.perf_counter() - start_time
        avg_fps = frame_count / total if total > 0 else 0.0
        print(
            f"[receiver] Done — {frame_count} frames in {total:.1f}s  ({avg_fps:.1f} FPS avg)",
            flush=True,
        )
        if frame_count > 0:
            avg_us = (get_frame_total_s / frame_count) * 1e6
            min_us = get_frame_min_s * 1e6
            max_us = get_frame_max_s * 1e6
            print(
                f"[receiver] Perf: mode={effective_mode}  wait={getattr(importer, 'wait_backend_name', 'unknown')}  "
                f"get_frame avg={avg_us:.1f} µs  min={min_us:.1f} µs  max={max_us:.1f} µs  "
                f"(n={frame_count})",
                flush=True,
            )
        print("[receiver] TD Sender will detect consumer disconnect on next cook.", flush=True)

        if _shutdown.shutdown_via != "ctrl_break":
            with contextlib.suppress(EOFError, KeyboardInterrupt):
                input("\n[receiver] Press Enter to close this window ...")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback as _tb

        _err = _tb.format_exc()
        _log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "receiver_error.log")
        try:
            with open(_log, "w", encoding="utf-8") as _f:
                _f.write(_err)
        except OSError:
            pass
        print(f"\n[receiver] FATAL — unhandled exception (log: {_log})\n{_err}", flush=True)
        with contextlib.suppress(EOFError, KeyboardInterrupt):
            input("[receiver] Press Enter to close this window ...")
        sys.exit(1)
