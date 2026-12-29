<!-- markdownlint-disable-next-line MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo_w.png">
    <source media="(prefers-color-scheme: light)" srcset="logo_b.png">
    <img alt="cuda-link" src="logo_b.png" width="160">
  </picture>
</p>

# cuda-link

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-blue.svg)](https://www.microsoft.com/windows)
[![codecov](https://codecov.io/gh/forkni/cuda-link/graph/badge.svg)](https://codecov.io/gh/forkni/cuda-link)

Zero-copy GPU texture transfer between TouchDesigner and Python processes using CUDA IPC.

## Overview

This component enables **zero-copy GPU texture sharing** between TouchDesigner and Python processes using CUDA Inter-Process Communication (IPC). It eliminates CPU memory copies for real-time AI pipelines, video processing, and other GPU-accelerated workflows.

### Key Features

- **Zero-copy GPU transfer** - Textures stay on GPU, no CPU memory copies
- **Bidirectional IPC** - TD → Python (input capture) AND Python → TD (AI output display)
- **Low-overhead IPC** - Sub-100 µs GPU-side export at up to 1080p, microsecond-scale D2H when needed (see Performance below and [docs/BENCHMARKS.md](docs/BENCHMARKS.md))
- **Ring buffer architecture** - N-slot pipeline prevents producer/consumer blocking
- **GPU-side synchronization** - CUDA IPC events eliminate CPU polling
- **Triple output modes** - PyTorch tensors (GPU, zero-copy), CuPy arrays (GPU, zero-copy), or numpy arrays (CPU, D2H copy)
- **Production-ready** - Tested at 30+ FPS for hours, handles dynamic resolution changes

### Performance

Measured on RTX 4090 / PCIe 4.0 x16 / Windows 11 / driver 596.36. All Python-side.

| Operation | p50 | Notes |
|-----------|-----|-------|
| `export_frame()` — 512×512 RGBA float32 | 24 µs | Standalone, EXPORT_SYNC=1; GPU D2D + stream_synchronize |
| `export_frame()` — 1080p RGBA uint8, async+graphs (Python Exporter default) | 13.9 µs | −31.3 µs (69%) vs blocking baseline 45.2 µs; **TD Sender default = blocking (v1.10.1+)** ≈ 45 µs; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| `export_frame()` — 1080p RGBA float32 | 106 µs | Standalone, EXPORT_SYNC=1 |
| `export_frame()` — 4K RGBA float32 | 357 µs | Standalone, EXPORT_SYNC=1 |
| `get_frame_numpy()` D2H — 512×512 float32 | 0.18 ms | Standalone, ~22 GB/s |
| `get_frame_numpy()` D2H — 1080p float32 | 1.32 ms | Standalone, ~24 GB/s PCIe 4.0 |
| `get_frame_numpy()` D2H — 4K float32 | 5.7 ms | Standalone, ~21 GB/s PCIe 4.0 |
| `get_frame()` / `get_frame_cupy()` GPU | <5 µs | Zero-copy tensor/array view, no D2H |
| IPC notification latency | ~136–286 µs | Producer publish → consumer detect (cross-process) |
| Initialization | ~50–100 µs | One-time IPC handle opening |

## Requirements

- **OS**: Windows 10/11. NVIDIA documents the legacy `cudaIpc*` API as Linux-only, and on
  Windows as supported only under the TCC driver model — this project runs it on the
  default WDDM driver model instead, which works in practice (see
  [ADR-0004](docs/adr/0004-legacy-cuda-ipc-over-vmm.md)) but is outside NVIDIA's documented
  support envelope.
- **CUDA**: 11.x / 12.x / 13.x (the loader prefers 13.x, then 12.x; tested with 12.4 and 12.8)
- **GPU**: Any NVIDIA GPU supporting the CUDA runtime IPC and Graphs APIs used above
- **TouchDesigner**: 2025.32820 or later (for producer side). Tested on 2025.32820 and
  2025.33230; see [ADR-0017](docs/adr/0017-minimum-td-build-2025-32820.md).
- **Python**: 3.11+ recommended (for consumer side; matches TouchDesigner's bundled interpreter). The pure-Python fallback wheel also installs on 3.10+ — see [Distribution](#distribution).

### Python Dependencies

**Required**: None (pure ctypes CUDA wrapper)

**Optional**:

- `torch>=2.0` - For zero-copy GPU tensor output (recommended for AI pipelines)
- `cupy-cuda12x>=12.0` - For zero-copy GPU array output (CuPy/JAX workflows)
- `numpy>=1.21` - For CPU array output (for OpenCV, etc.)

## Quick Start

### 1. TouchDesigner Side (Exporter)

**Option A: Use the .tox component** (recommended)

1. Install `cuda_link` 2.2.0 where TouchDesigner can find it (see Option C). A release
   `.tox` (2.0.0 and later) holds no copy of the library, so it needs an installed
   `cuda_link` of the same version.
2. Drag `TOXES/CUDAIPCLink_v2.2.0.tox` into your TD network
3. Wire your source TOP to the `input` In TOP
4. Set `Ipcmemname` parameter (e.g., `"my_texture_ipc"`)
5. Enable `Active` toggle

The component displays its transfer state in the read-only **Status** custom parameter:
`"<W>x<H> <pixel format>"` during active transfer (for example `1920x1080 rgba8fixed`),
`"WARNING: ..."` or `"ERROR: ..."` on faults, and `"Idle"` when inactive. The COMP node
tints yellow on a warning and red on an error. A Sender that gets a CUDA error shows
`ERROR: Export fault: CUDA error <code> - ...` and recovers by itself when it can (see
[Troubleshooting](#export-fault-or-async-copy-fault-in-the-sender-status)). See
[`td_exporter/HELP_DOC.md`](td_exporter/HELP_DOC.md) for per-parameter documentation.

#### Option B: Build from source

See [`docs/TOX_BUILD_GUIDE.md`](docs/TOX_BUILD_GUIDE.md) for step-by-step assembly.

#### Option C: Library mode (cleaner .tox — fewer Text DATs)

The package is installed once into a Python environment that TD can see, and the `.tox`
holds no mirror Text DATs. The release `.tox` works only in this mode. See
[Distribution → For TouchDesigner Integration](#for-touchdesigner-integration).

### 2. Python Side (Importer)

#### Install the package

cuda-link ships **prebuilt wheels** — no compiler needed on your machine (see
[ADR-0013](docs/adr/0013-prebuilt-wheel-distribution.md)). Two supported targets: a
system Python 3.11 install, or a dedicated venv (e.g. StreamDiffusionTD's pinned
3.11.9). Never pip-install directly into TouchDesigner's own bundled Python.

```bash
# Guided installer (recommended) — auto-downloads the wheel matching your
# target interpreter's version from GitHub Releases:
cd C:\path\to\cuda-link
python scripts\install_td_library.py --mode 2 --venv D:\path\to\your\venv
# or: python scripts\install_td_library.py   (interactive menu — pick your target)
```

> Manual wheel download, editable source installs, and PyPI: see
> [Distribution → For Python Consumers](#for-python-consumers-streamdiffusion-aiml-pipelines).

#### Use in your Python script

```python
from cuda_link import Importer, ImportSpec, ImportOutcome

importer = Importer.open(
    ImportSpec(
        shm_name="my_texture_ipc",
        # shape and dtype follow the sender. Fix them, for example shape=(1080, 1920, 4)
        # (height, width, channels) and dtype="uint8", only to refuse any other format:
        # open() and get_frame*() then raise FormatMismatchError.
        timeout_ms=5000.0,  # Wait up to 5s for producer to appear (default)
    )
)

# Option 1: Get torch.Tensor (GPU, zero-copy)
result = importer.get_frame()
if result.outcome is ImportOutcome.NEW_FRAME:
    tensor = result.frame  # torch.Tensor on GPU, shape (1080, 1920, 4)
    # Use directly in AI model:
    # output = model(tensor)

# Option 2: Get numpy array (CPU, involves D2H copy)
result = importer.get_frame_numpy()
if result.outcome is ImportOutcome.NEW_FRAME:
    array = result.frame  # numpy.ndarray on CPU
    # Use in OpenCV, PIL, etc.:
    # cv2.imwrite("frame.png", array)

# Option 3: Get CuPy array (GPU, zero-copy)
result = importer.get_frame_cupy()
if result.outcome is ImportOutcome.NEW_FRAME:
    cupy_arr = result.frame  # cupy.ndarray on GPU
    # Use in CuPy/JAX workflows

# Context manager (recommended — ensures cleanup on exit)
with Importer.open(ImportSpec(shm_name="my_texture_ipc")) as importer:
    for _ in range(100):
        result = importer.get_frame()
        if result.outcome is ImportOutcome.NEW_FRAME:
            tensor = result.frame
            meta = importer.last_slot_meta  # SlotMeta of this frame
            # meta.producer_frame, meta.stream_id, meta.host_timestamp, meta.source_timestamp_us

# Explicit cleanup
importer.close()
```

> ▶ Runnable version: [examples/03_td_to_pytorch_pipeline.py](examples/03_td_to_pytorch_pipeline.py) — spawns its own demo producer, so no TouchDesigner is needed to try it.

**How long a zero-copy frame stays valid.** `get_frame()` and `get_frame_cupy()` return a
view of one slot of the producer's ring buffer, not a copy. The producer starts to write that
slot again during its `num_slots`-th next export. The default is 3 slots, so at 60 fps a frame
is valid for less than 50 ms after its publish; with 2 slots, less than 33 ms. The TD
Senders (`.tox` and C++ Out TOP) offer 2, 3 or 4 slots. Read the frame before then, or copy
it (`tensor.clone()`, `arr.copy()`) to keep it longer. A read that takes longer gets a mix of
two frames. The first read after `Importer.open()` can be slow, because torch and CuPy build
their kernels on first use (CuPy compiles them per dtype). `close()` (also the end of a
`with` block) and a reconnect (`RECONNECTING`) unmap all slots at once. A GPU read of an
uncopied view after them can raise an illegal-address error, which stops all later CUDA work
in the process. The producer sets a limit too: when it closes, or when its frame size or format
changes, it can free the old buffers after 100 ms. In CUDA, a read of an uncopied view after that is
undefined behavior.
`get_frame_numpy()` copies into a host buffer that the importer uses again on each call, so
its array is valid until the next `get_frame_numpy()` call. `close()` and a format change
free that buffer, and reading the array after them can crash the process. Use
`array.copy()` to keep it. [examples/03_td_to_pytorch_pipeline.py](examples/03_td_to_pytorch_pipeline.py)
shows the zero-copy rule in a real loop.

**What a TD source arrives as.** 8-bit RGBA TOPs arrive in **B, G, R, A** channel order
(that is how TD's `cudaMemory()` returns them; the Sender sets `FLAGS_BGRA` in the SHM
header). 16-bit and 32-bit RGBA arrive as R, G, B, A. **Float16 TOPs arrive as `float32`**:
TD converts them on the GPU, losslessly, and a TouchDesigner receiver makes them 16-bit again.
10-bit and 11-bit packed formats can't be shared, and the COMP tints yellow until you change the
source TOP's pixel format. Full matrix:
[ARCHITECTURE.md → pixel format compatibility](docs/ARCHITECTURE.md).

### 3. Python → TouchDesigner (AI Output)

Send AI-generated frames **back to TD** for display:

```python
from cuda_link import Exporter, FrameSpec, GpuFrame

with Exporter.open(
    FrameSpec(
        shm_name="ai_output_ipc",  # Must match TD Receiver's Ipcmemname parameter
        height=512,
        width=512,
        channels=4,
        dtype="uint8",
        num_slots=2,  # Ring buffer slots (double-buffering)
    )
) as exporter:
    # Export each AI-generated frame (~10-20μs overhead at 512x512).
    # producer_stream arms cross-stream ordering so the D2D copy on the
    # non-blocking IPC stream is ordered after your kernel writes.
    # PyTorch: torch.cuda.current_stream().cuda_stream
    # CuPy:    cupy.cuda.get_current_stream().ptr
    stream_handle = torch.cuda.current_stream().cuda_stream
    exporter.export(
        GpuFrame(
            ptr=output_tensor.data_ptr(),
            size=output_tensor.nbytes,
            producer_stream=stream_handle,
        )
    )
```

`GpuFrame` also takes three optional slot meta fields: `producer_frame` (your frame number;
`None`, the default, sends the Exporter's `write_idx`; `0` means "not set"),
`source_timestamp_us` (your own time in µs, not interpreted) and `stream_id` (a number that
names the stream). An out-of-range value raises `ValueError`. `exporter.last_slot_meta`
and `importer.last_slot_meta` hold the `SlotMeta` of the last published or acquired frame.

On the TD side, set `CUDAIPCExtension` **Mode** to `Receiver` with matching `Ipcmemname`.

`list_senders()` gives the senders that run now on this machine (Windows). A receiver can offer
them, as the C++ In TOP and the `.tox` Receiver do in a menu:

```python
from cuda_link import list_senders

for sender in list_senders():
    print(f"{sender.name}: {sender.program} {sender.pid}, {sender.width}x{sender.height} {sender.dtype}")
```

> ▶ Runnable version: [examples/07_python_to_td_exporter_and_benchmark.py](examples/07_python_to_td_exporter_and_benchmark.py) — includes a per-frame `export()` cost benchmark (p50/p95/p99).

## Architecture

```text
Direction A: TD (Producer) → Python (Consumer)
──────────────────────────────────────────────
CUDAIPCExtension facade
  └── TDSenderEngine (thin TD adapter)   Importer
        │ cuda_memory() → GpuFrame         │ get_frame() / get_frame_numpy()
        │ delegates to Exporter            │ Waits on IPC event
        └─→ SharedMemory ←─────────────────┘

Direction B: Python (Producer) → TD (Consumer)
───────────────────────────────────────────────
Exporter                           CUDAIPCExtension facade
  │ export(GpuFrame(ptr, size))      └── TDReceiverEngine
  │ cudaMemcpy D2D → ring buf             │ import_frame(script_top)
  └─→ SharedMemory ←──────────────────────┘ copyCUDAMemory()

Both directions share the same v0.6 binary protocol.
```

The TD extension uses a **facade-with-delegation** pattern: `CUDAIPCExtension` holds either a `TDSenderEngine` or `TDReceiverEngine` and delegates all work to it. `TDSenderEngine` is a thin TD-only adapter over the canonical `Exporter` — it owns pixel-format bridging (including the float16 → float32 request), the `cuda_memory()`→`GpuFrame` translation, dynamic geometry reopen, and `HolderBarrier` lifecycle; all GPU ring-buffer logic delegates to `Exporter`. Mode switches replace the engine entirely — zero cross-mode state leak. All TouchDesigner runtime access (`ownerComp.par.*`, `top.cudaMemory()`, `copyCUDAMemory()`) goes through the `TDHost`/`TOPHandle` adapter seam, making the engine logic testable without a TD runtime.

### Ring Buffer (3 Slots)

The system uses a 3-slot ring buffer to allow producer and consumer to work in parallel:

- **Slot 0**: Producer writes frame N
- **Slot 1**: Producer writes frame N+1 while consumer reads frame N
- **Slot 2**: Producer writes frame N+2 while consumer reads frame N+1
- Wraps back to Slot 0 for frame N+3

This prevents blocking - producer never waits for consumer, consumer is always 1 frame behind.

### SharedMemory Protocol v0.6 (528 bytes for 3 slots)

```text
[0-3]     magic "CIP6" (4B)        - Protocol validation (0x43495036)
[4-7]     num_slots (4B)           - Number of ring buffer slots (3)
[8-15]    version (8B, 8-aligned)  - Increments on sender re-initialization
[16-19]   write_idx (4B)           - Current write index (atomic counter)
[20-23]   sender_pid (4B)          - Sender process id (0 = unknown)

Per slot (160 bytes each, slot base = 24 + slot*160):
[base+0   : base+64]   cudaIpcMemHandle_t (64B)   - GPU memory handle
[base+64  : base+128]  cudaIpcEventHandle_t (64B) - GPU event handle
[base+128 : base+160]  slot meta (32B):
    +128 host_timestamp (f64)       - Sender perf_counter() / QPC at publish (latency)
    +136 producer_frame (u64)       - Sender frame number (cross-stream match key)
    +144 source_timestamp_us (u64)  - Optional producer time, not interpreted
    +152 stream_id (u32)            - User-set stream name
    +156 meta_flags (u32)           - Reserved, 0

[24+NUM_SLOTS*160]        shutdown_flag (1B)   - Reasserted to 0 every frame; set to 1 on exit
[25+NUM_SLOTS*160]        metadata (20B)       - width/height/num_comps/kind/bits/flags/data_size
[45+NUM_SLOTS*160]        pad (3B)             - Total is a multiple of 8
```

Total: `48 + NUM_SLOTS × 160` bytes (368 / 528 / 688 for 2 / 3 / 4 slots).
The TD senders (the .tox and the C++ Out TOP) write TD's absolute frame as
`producer_frame` and the `Streamid` parameter as `stream_id`. The Python `Exporter`
writes `write_idx` as `producer_frame` unless `GpuFrame` sets it.

Protocol v0.6 is a wire break from v0.5 (cuda-link 1.x, magic "CIPD", 433 bytes for 3 slots).
A v0.6 receiver reports a v0.5 sender by name, and the reverse direction fails with a
bad-magic error. Upgrade both ends together. Receivers also refuse a segment whose
`sender_pid` is their own process id: CUDA IPC cannot loop back within one process.
See [ADR-0015](docs/adr/0015-shm-protocol-v0-6-slot-meta.md).

## Documentation

- **[TOX Build Guide](docs/TOX_BUILD_GUIDE.md)** - Step-by-step .tox assembly in TouchDesigner
- **[Architecture](docs/ARCHITECTURE.md)** - Protocol spec, ring buffer design, GPU sync
- **[Integration Examples](docs/INTEGRATION_EXAMPLES.md)** - TD→PyTorch, TD→OpenCV, multi-stream
- **[Runnable Examples](examples/README.md)** - 8 standalone, heavily-commented scripts (`examples/`) — each spawns its own demo producer, so they run without TouchDesigner
- **[Branching & Promotion](docs/BRANCHING.md)** - development-first PR rule, how the master promotion workflow runs
- **[Releasing](docs/RELEASING.md)** - steps and checks for a release, before and after the tag

## Testing

The suite lives in `tests/` split into five purpose-named packages:

```text
tests/
  core/         protocol layer — SHM layout, format negotiation, ports, activation barriers
  cuda/         CUDA runtime seam — IPC wrapper, errcheck, handle guards, NVML, probe scripts
  td/           TouchDesigner integration — TDHost, Sender, Receiver, bootstrap, config
  integration/  end-to-end pipeline, round-trip data integrity, deprecation shims
  support/      tooling — env checks, console shutdown, wrapper-sync drift guard
```

Run the full test suite:

```bash
cd C:\path\to\cuda-link

# Run a whole category (no CUDA needed)
pytest tests/core/ -v

# Single-file examples
pytest tests/core/test_shm_protocol.py -v      # protocol tests (no CUDA needed)
pytest tests/cuda/test_cuda_ipc_wrapper.py -v  # CUDA unit tests (requires GPU)

# All tests
pytest tests/ -v

# Skip slow multi-process tests
pytest tests/ -v -m "not slow"
```

CI runs no GPU tests. On the RTX 4090 box, `scripts/gpu_gate.ps1` runs every `requires_cuda` and
`requires_native` test plus the resize/convert kernel, then marks the commit with a `gpu/4090`
status. See [TESTING_GUIDE.md](TESTING_GUIDE.md#gpu-gate-scriptsgpu_gateps1).

### Randomized ordering

[pytest-randomly](https://github.com/pytest-dev/pytest-randomly) is active via `addopts` — every
run uses a fresh seed and tests must be order-independent. To reproduce a specific failure:

```bash
# --randomly-seed prints at the top of each run (e.g. "Using --randomly-seed=12345")
pytest tests/ -m "not requires_cuda and not requires_native" -p randomly --randomly-seed=12345
```

Disable for a single run: add `-p no:randomly`.

### Coverage gate

```bash
pytest tests/ -m "not requires_cuda and not requires_native" --cov=cuda_link --cov-report=term-missing
```

The gate is `fail_under = 91`, set against the combined bare-`--cov` run (93.39% measured
2026-10-22, includes `td_exporter`); the `--cov=cuda_link` invocation above measures ~99%.
See `[tool.coverage.report]` in `pyproject.toml`. For line-level inspection add
`--cov-report=html` and open `htmlcov/index.html`.

### Suite rules

- Warnings are errors (`filterwarnings = ["error"]`) and `xfail` is strict.
- `scripts/check_skipped_tests.py` caps the skipped/xfail ratio at 2%, not counting
  deliberate `requires_cuda` / `requires_native` deselection.
- `scripts/scan_test_smells.py tests/ --baseline .smell-baseline.json` fails when any
  test-smell category grows. It runs in pre-commit and CI.

The current baseline and the history of the hardening phases are in
[TESTING_GUIDE.md](TESTING_GUIDE.md).

### Test doubles

Shared fakes are consolidated in `tests/fakes/` and resolved automatically via `pythonpath`
in `pyproject.toml`. Import them directly:

```python
from fakes import FakeShmAdapter, FakeTDHost, FakeTOPHandle, make_connected_importer
```

## Benchmarks

All results on RTX 4090 / PCIe 4.0 x16 / Windows 11 / driver 596.36. RGBA (4-channel) frames.

Key highlights:

- **`export_frame()` Python Exporter async+graphs** — **13.9 µs p50** at 1080p uint8 (RTX 4090 / PCIe 4.0); −27.3 µs (60%) vs blocking baseline from eliminating `cudaStreamSynchronize`; −4.0 µs (22%) more from CUDA graph collapsing 3 WDDM submissions → 1; full A→D = −31.3 µs (69%). **TD Sender default = blocking since v1.10.1** (Cell A ≈ 45 µs / Cell C ≈ 29 µs @ 1080p uint8; prevents source-buffer lifetime race → CUDA 719). Blocking baseline range: 24–357 µs p50 (512×512 → 4K float32, EXPORT_SYNC=1).
- **`get_frame_numpy()` D2H** — 0.18 ms p50 (512×512) → 5.7 ms (4K) at ~22–24 GB/s PCIe 4.0. With opt-in `CUDALINK_D2H_PIPELINED=1` and 5 ms consumer work: 1080p −6% / −309 µs, 4K −20% / −1276 µs.
- **Full IPC roundtrip** — IPC notification latency ~136–286 µs cross-process (resolution-independent signaling).
- **vs CPU SharedMemory** — ~3.4× faster E2E at 1080p, ~2.1× at 512×512. Producer write 4–19× faster (no CPU transit). With `get_frame()` / `get_frame_cupy()` (zero-copy), the consumer read collapses to <5 µs.
- **Receiver hot-path optimizations (v1.10.2)** — receiver skips idle Script-TOP cooks when no new frame is queued (P11, reduces observable cook counts); import-hot-path `_TorchBackend`/`_CupyBackend` allocations cached across calls (P8, reduces per-frame GC pressure).

Full tables, per-resolution breakdowns, and CUDA Graphs A/B comparison: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

### Performance Tuning (env vars)

The six variables most consumers reach for:

| Variable | Default | Effect |
|---|---|---|
| `CUDALINK_EXPORT_SYNC` | `0` (Python API) / `1` (TD Sender) | Block CPU on the IPC stream after each `export_frame()`. **Python `Exporter` API default: `0` (async)** — the CUDA IPC event provides correct cross-process GPU ordering. **TD Sender default: `1` (blocking)**. TD gives a new `CUDAMemory` block per `top.cudaMemory()` call, and the block lives only as long as the Python object. From 2.2.0 the Sender holds that object until the copy has read the block, in both modes. `0` is opt-in for the TD Sender and is not yet validated with a loaded consumer (the CUDA 719 of 1.10.0; see `docs/ARCHITECTURE.md`). |
| `CUDALINK_DOORBELL` | (removed) | Removed in 2.0.0. The doorbell is always on: the producer signals a Win32 named event after each publish and a consumer waits on it. Measured 2026-11-20 (1280x720, Python `Exporter`): off saved under 1 µs per publish, inside the run spread, and raised the consumer notify latency from 0.03 ms to 0.93 ms. A value left in the environment has no effect. In code, `ExportPolicy(doorbell=False)` and `ImportPolicy(doorbell=False)` still turn it off. |
| `CUDALINK_WAIT_BACKEND` | `auto` | R5 native notification-wait backend (compiled into the core wheel on Windows, [ADR-0012](docs/adr/0012-native-extension-in-core-wheel.md)). `auto` uses it when available with silent fallback; `python` forces the pre-R5 path; `native` skips the `auto` gate. Target: p50 < 10 µs vs 136–286 µs poll-sleep baseline. |
| `CUDALINK_D2H_PIPELINED` | `0` | Opt-in pipelined D2H for `get_frame_numpy()` — overlaps the copy with consumer CPU work at the cost of +1 frame latency. Gain: 1080p −6% / 4K −20% with 5 ms consumer work. |
| `CUDALINK_IMPORT_RECONNECT` | `1` | Enable automatic reconnect in the importer when the SHM segment disappears (e.g., producer restart). Set to `0` to raise immediately on a missing segment. |
| `CUDALINK_TD_USE_GRAPHS` | (removed) | Removed in 2.0.0. The `.tox` Sender always uses the plain stream export path. Measured 2026-11-21 at 1920x1080 on TD 2025.32820: graphs on against off gave `export` p50 +0.1 %, inside the run noise. A value left in the environment has no effect. |

> Full reference (~40 variables, including TD-internal, profiling, and adaptive-barrier
> knobs): [docs/ENV_VARS.md](docs/ENV_VARS.md).

For GPU-timeline profiling (Nsight Systems / Nsight Compute / compute-sanitizer) see [docs/PROFILING.md](docs/PROFILING.md).

## Troubleshooting

### "SharedMemory not found"

**Cause**: Python importer started before TD exporter initialized.

**Solution**: Ensure the TD component is active before starting the Python process. If starting both together, use `timeout_ms` to give the producer time to initialize:

```python
from cuda_link import Importer, ImportSpec

importer = Importer.open(ImportSpec(shm_name="my_project_ipc", timeout_ms=10000.0))  # Wait up to 10s
```

### "CUDA IPC overhead unexpectedly high"

**Cause**: In standalone Python processes (WDDM), `export_frame()` with EXPORT_SYNC=1 typically measures 24–357 µs p50 (512×512 → 4K float32 RGBA, RTX 4090 / PCIe 4.0). Values 2–5× higher than these baselines may indicate GPU driver overhead, context contention, or PCIe bandwidth sharing with other D2H workloads.

**Solution**: Compare against the baseline numbers in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), which documents exact reproduction commands using the tracked `scripts/profiling/` tooling (e.g. `python scripts/profiling/profile_export.py --frames 2000 --export-profile`).

### "Version mismatch" or stale frames

**Cause**: TD re-exported IPC handles (network reset, resolution change).

**Solution**: The importer automatically detects version changes and re-opens handles. No action needed.

### "Export fault" or "Async copy fault" in the Sender Status

**Cause**: a CUDA error in the `.tox` Sender. The text is `Export fault: CUDA error <code>`
with blocking export (the default) and `Async copy fault: CUDA error <code>` with
`CUDALINK_EXPORT_SYNC=0`.

**Solution**: read the end of the Status text. From 2.2.0 the Sender recovers by itself
when it can.

| Status ends with | What the Sender does | What to do |
|---|---|---|
| `recovery in progress` | It publishes no frames and tries again one time per second. After 3 failed attempts it opens a new stream, one time for each fault. A receiver sees no frames for about 2 seconds, then reconnects. | Nothing. Look for the cause if it comes back (for example GPU memory that is full: error 2). |
| `toggle Active or restart TouchDesigner` | The new stream got the fault too. The Sender stays stopped. | Toggle `Active` Off → On. If the fault stays, restart TouchDesigner. |
| `restart TouchDesigner` | The error code is one that CUDA documents as permanent for the process (700, 702, 710, 714 to 719). There are no more attempts. | Restart TouchDesigner. |

One fault that clears at once costs one frame and shows no Status text.

### Red and blue swapped

**Cause**: the source TOP is 8-bit RGBA, which TD shares in B, G, R, A order.

**Solution**: swap channels on the consumer (`tensor[..., [2, 1, 0, 3]]`), or set the source
TOP to 16-bit fixed or 32-bit float, which arrive as R, G, B, A.

### GPU memory leak

**Cause**: Importer not cleaned up properly.

**Solution**: Use the context manager pattern for automatic cleanup:

```python
from cuda_link import Importer, ImportSpec, ImportOutcome

with Importer.open(ImportSpec(shm_name="my_project_ipc")) as importer:
    # importer.close() is called automatically on exit
    result = importer.get_frame()
    if result.outcome is ImportOutcome.NEW_FRAME:
        tensor = result.frame
```

Or call `importer.close()` explicitly in a `finally` block.

## Distribution

cuda-link uses a **dual distribution model** to support both use cases:

### For Python Consumers (StreamDiffusion, AI/ML pipelines)

cuda-link is **Windows-only** and ships as **prebuilt wheels** — see
[ADR-0013](docs/adr/0013-prebuilt-wheel-distribution.md). Every tagged release publishes
two wheel assets:

- `cuda_link-<version>-cp311-cp311-win_amd64.whl` — Python 3.11 (covers both
  StreamDiffusionTD's pinned 3.11.9 and TouchDesigner's bundled 3.11.10), carrying the
  compiled `_native_waiter` wait-backend accelerator.
- `cuda_link-<version>-py3-none-any.whl` — every other Python version. Pure Python; the
  native accelerator's benefit is marginal (<1–5%), so this loses almost nothing.

No local compiler is required for either. Two supported install scenarios in practice: a
system Python 3.11 install, or a dedicated venv (e.g. StreamDiffusionTD's).

#### Method 1: Guided installer (recommended)

```bash
git clone https://github.com/forkni/cuda-link.git
cd cuda-link

# Auto-downloads the wheel matching your target interpreter's version from
# GitHub Releases — no --wheel or --build flag needed for the common case:
python scripts\install_td_library.py --mode 2 --venv D:\path\to\your\venv    # dedicated venv
python scripts\install_td_library.py --mode 4 --python C:\Python311\python.exe  # system Python
python scripts\install_td_library.py   # interactive menu

# Force reinstall to update:
python scripts\install_td_library.py --mode 2 --venv D:\path\to\your\venv
```

#### Method 2: Manual download from GitHub Releases

```bash
# Download the wheel matching your interpreter from
# https://github.com/forkni/cuda-link/releases, then:
pip install "cuda_link-2.2.0-cp311-cp311-win_amd64.whl[torch]"   # PyTorch GPU tensors
pip install "cuda_link-2.2.0-cp311-cp311-win_amd64.whl[cupy]"    # CuPy GPU arrays
pip install "cuda_link-2.2.0-cp311-cp311-win_amd64.whl[numpy]"   # NumPy CPU arrays
pip install "cuda_link-2.2.0-cp311-cp311-win_amd64.whl[all]"     # All output modes

# Force reinstall to update:
pip install --force-reinstall "cuda_link-2.2.0-cp311-cp311-win_amd64.whl[torch]"
```

#### Method 3: Editable install from source (for development)

```bash
git clone https://github.com/forkni/cuda-link.git
cd cuda-link
pip install -e ".[torch]"   # Changes to src/cuda_link/ apply immediately, no rebuild needed
pip install -e ".[all]"     # All output modes
```

#### Method 4: Build from source (dev-only, requires MSVC)

```bash
git clone https://github.com/forkni/cuda-link.git
cd cuda-link
utils\build_wheel.cmd            # Native wheel — requires an MSVC C++17 toolchain
utils\build_wheel.cmd nowaiter   # Fallback wheel — no compiler needed
# Then: python scripts\install_td_library.py --build --mode 2 --venv D:\path\to\your\venv
```

End users should not need this method — see Method 1 and 2 above.

#### Method 5: From PyPI (coming soon)

```bash
# pip install cuda-link[torch]
```

**Usage**:

```python
from cuda_link import Importer, ImportSpec, ImportOutcome

importer = Importer.open(ImportSpec(shm_name="my_project_ipc"))
result = importer.get_frame()
if result.outcome is ImportOutcome.NEW_FRAME:
    tensor = result.frame  # torch.Tensor, GPU zero-copy
```

The `cuda-link` package contains only the **consumer-side** Python code (`src/cuda_link/`). The TouchDesigner extension is distributed separately.

### For TouchDesigner Integration

**Option A: Use the .tox component** (recommended)

Drag `TOXES/CUDAIPCLink_v2.2.0.tox` into your TouchDesigner network. A release `.tox`
(2.0.0 and later) is Library mode only: install `cuda_link` 2.2.0 first (Option C).

> **Older versions:** Previous `.tox` releases are available as downloadable assets on the
> [GitHub Releases page](https://github.com/forkni/cuda-link/releases) — pick the tag
> matching the TouchDesigner build you target.

#### Option B: Build from source

Follow the manual build guide at [`docs/TOX_BUILD_GUIDE.md`](docs/TOX_BUILD_GUIDE.md) to assemble the `.tox` from `td_exporter/` source files.

#### Option C: Library mode (cleaner .tox — fewer Text DATs)

Install `cuda_link` into a Python environment TouchDesigner can see. The `CUDALinkBootstrap`
DAT then loads the package automatically — the 16 mirror Text DATs (Env, SHMProtocol,
Exporter, Importer, …) are not in the release `.tox`, and are needed only in a `.tox` that
you build from source for classic mode. Run the multi-target installer
(one-time):

```bat
install_td_library.cmd             REM interactive menu — auto-downloads the matching
                                    REM prebuilt wheel; no build step needed (see ADR-0013)
```

**Install modes** (`python scripts/install_td_library.py --help`):

| Mode | Flag | Description |
|------|------|-------------|
| 1 | `--target DIR` | Install into a custom folder; put it in the `.toe`'s project folder (`cuda_link/` or the folder itself), or set `CUDALINK_LIB_PATH=DIR` before launching TD |
| 2 | `--venv DIR` | Install into an existing venv that TD is configured to use |
| 3 | `--conda ENV` | Install into a conda environment |
| 4 | `--python EXE` | Install into a system / parallel Python 3.11; prints the site-packages path to add in TD Preferences |
| 5 | `--td-python EXE` | Deprecated: install directly into TD's bundled Python (`app.pythonExecutable`). Prefer mode 2 or 4 |

**Mode 4 (recommended for most setups):** installs into a system Python 3.11. Without
`--python`, the interactive menu lists the Python installs it finds. The installer does not
edit TD Preferences: it prints the site-packages path, and you add that path under
Edit → Preferences → Python 64-bit Module Path. Library mode activates on the next TD launch.

```bat
REM Non-interactive mode 4 (--python is required):
install_td_library.cmd --mode 4 --python C:\Python311\python.exe --non-interactive

REM Dry-run to preview what would be written:
install_td_library.cmd --mode 4 --dry-run
```

The `TDHost`/`TDConfig`/`TDSender`/`TDReceiver` glue DATs remain in the COMP unchanged.
The bootstrap looks for the install in a fixed order — the `.toe`'s project folder
(`cuda_link/`, `StreamDiffusion/`, `src/`, or the folder itself, each probed as a venv or a
`pip --target` folder), `CUDALINK_LIB_PATH`, then TouchDesigner's own Python paths including
TD Preferences — and imports the first candidate whose version matches the mirrors shipped in
the `.tox`. There is no per-COMP parameter to set: an install placed next to the `.toe` is
found automatically. A mismatching install is skipped without being imported, and a second
`cuda_link` that is already loaded in the process is refused rather than mixed in, so several
installs can coexist on one machine (a project venv next to a system copy) and each `.toe`
still gets its own. If nothing resolves, the bootstrap falls back to the classic mirror DATs;
only when none of the 16 mirrors are present does the COMP's Status additionally name the
specific cause and where to install a fix, with the full per-layer reason in the Textport. When
the mirrors are present, the fallback is silent — classic mode is working as intended. See
[`docs/TOX_BUILD_GUIDE.md`](docs/TOX_BUILD_GUIDE.md) for full instructions and
[ADR-0014](docs/adr/0014-project-anchored-install-resolution.md) for the rationale.

The TouchDesigner extension (`td_exporter/`) is **not included in the pip package** because it uses TD-specific APIs (`parent()`, `op()`, `me`, COMP-scoped imports) that cannot run outside TouchDesigner.

### Use Cases

| Use Case | TD Side | Python Side |
|----------|---------|-------------|
| **TD → Python** (StreamDiffusion, AI pipelines) | `.tox` Sender mode | `install_td_library.py --mode 2/4` (see above) |
| **Python → TD** (AI output display) | `.tox` Receiver mode | `install_td_library.py --mode 2/4` (see above) |
| **TD → TD** (two instances communicating) | `.tox` on both sides | Not needed |

Both sides communicate through the 528-byte (3-slot) SharedMemory protocol — zero import dependencies between TD and Python code.

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the full history.

---

## Contributing

1. Fork the repo and branch off **`development`** (`master` is release-only, promoted via
   [`.github/workflows/merge-development-to-master.yml`](.github/workflows/merge-development-to-master.yml)).
2. `pip install -e ".[all]"` for an editable install with every output backend.
3. Run the checks CI enforces before opening a PR: `pytest tests/ -v` (see
   [Testing](#testing) for the coverage gate and suite rules), `ruff check`,
   `ruff format --check` and `pyrefly check`. `pre-commit install` runs the same lint and
   smell checks on every commit.
4. Use [conventional-commit](https://www.conventionalcommits.org/) messages
   (`feat:`, `fix:`, `docs:`, …).
5. Open the PR against `development`. The `ci.yml` gates run lint, type-check, workflow
   lint and the smell ratchet, build the wheel once, and test that wheel on Ubuntu and
   Windows (Python 3.11 and 3.12, plus 3.10 on Ubuntu). Docs validation and the native wheel build run alongside.
   Claude and CodeRabbit leave automated review comments.

Use plain `git`/`gh` for your fork — the `scripts/git/*` wrappers in this repo are the
maintainer's local automation, not a contributor requirement.

---

## License, provenance and trademarks

**License.** cuda-link is released under the [MIT License](LICENSE).
Copyright (c) 2026 Alexander Korneev.

**AI-assisted authorship.** Parts of this project's code and documentation were drafted
with the help of Claude, an AI assistant. The author reviewed, edited, tested, selected
and arranged that material and is responsible for it. No copyright is claimed over raw,
unedited AI output.

**Contributions.** Under
[GitHub's Terms of Service, section D.6](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license),
anything you contribute to this repository is licensed to the project and its users
under the repository's MIT License ("inbound = outbound"). No separate contributor
agreement or sign-off is required.

**Trademarks.** NVIDIA and CUDA are trademarks or registered trademarks of NVIDIA
Corporation. TouchDesigner is a trademark of Derivative Inc. These names are used only
to identify the software cuda-link works with. cuda-link is an independent project and
is not affiliated with, sponsored by or endorsed by NVIDIA Corporation or Derivative Inc.

## Credits

Original implementation by Forkni (<forkni@gmail.com>).
Extracted and refactored from the StreamDiffusionTD project.
