# Profiling Guide

Operational guide for the `compute-sanitizer → nsys → ncu` workflow in cuda-link.

---

## 0. Tool Selection

| Tool | Purpose | When to use |
|---|---|---|
| `compute-sanitizer` | Correctness gate: memory errors, race conditions, synchronization | Always first — before any perf work |
| `nsys` | System timeline: which streams collide and when, cross-process boundary | After correctness is confirmed |
| `ncu` | Kernel deep dive: Speed-of-Light, memory bandwidth, warp stalls | After `nsys` narrows to specific kernels |
| `scripts/profiling/bench_copy_ceiling.py` | Raw copy speed of the PC and its PCIe link, with no IPC | To compare a cuda-link number with the hardware, or when copies are slow on one PC. For a deeper check of a PC, use NVIDIA's [`nvbandwidth`](https://github.com/NVIDIA/nvbandwidth) |

cuda-link's multi-stream topology (Sender `ipc_stream`, TD Receiver `TDReceiverEngine._stream`, Importer
NumPy `primary_stream`, optional extra `d2h_streams[1..n-1]`, cudart graph stream) means
timeline-level visibility is required to diagnose interaction between streams. CPU-side `CUDALINK_EXPORT_PROFILE`
timers capture aggregate latency but cannot show GPU-side serialisation. nsys shows both.

---

## 0.5. Step 0: Napkin Math (Mandatory Pre-work)

Before opening any profiler, calculate expected GPU time and compare to measured API call latency.
This prevents misinterpreting WDDM enqueue overhead as a kernel performance problem.

### cuda-link IPC D2D copy: worked example

Payload: 1 MB (typical HD frame slice). GPU: RTX-class with ~600 GB/s device bandwidth.

```text
Expected GPU kernel time = 1 MB / 600 GB/s ≈ 1.7 µs
Expected GPU kernel time = 1 MB / 3,350 GB/s (H100 HBM3) ≈ 0.3 µs
```

**Measured v3 nsys results (producer-side CUDA API trace) — historical baseline; see §8 for current v5 measurements:**

| CUDA API call | Median | Interpretation |
|---|---:|---|
| `cudaGraphLaunch` | ~30 µs | CPU-side WDDM API enqueue — **not GPU execution time** |
| (D2D copy on GPU) | ~0.3 µs (calculated) | Actual kernel at 3.35 TB/s — healthy |
| `cudaStreamSynchronize` | **~444 µs** | **WDDM batch-flush wait** — dominant cost |
| Sender slot p50 | 562 µs | Sum of above + Python overhead |

**Key conclusion:** The 30 µs `cudaGraphLaunch` is the Windows kernel transition to submit the
GPU work item via WDDM. The GPU kernel itself completes in under 2 µs. The 444 µs
`cudaStreamSynchronize` is the CPU blocking on the WDDM batch being submitted and acknowledged
by the GPU driver — this is a WDDM scheduling artifact, not a kernel efficiency problem.

`ncu` profiles GPU kernel execution. It will correctly show the D2D copy is memory-bandwidth
bound at ~80–95% SOL. That is a healthy result. It does **not** explain the 444 µs sync.
To investigate that, use nsys WDDM lane analysis (see §4 and §6).

---

## 1. Setup

### Install the `nvtx` package

```bash
pip install nvtx
```

Without this package the `CUDALINK_NVTX` env var is a no-op (the shim degrades silently).

### Nsight tool locations on Windows

Default after CUDA 12 install:

```text
C:/Program Files/NVIDIA Corporation/Nsight Systems <version>/target-windows-x64/nsys.exe
C:/Program Files/NVIDIA Corporation/Nsight Compute <version>/ncu.exe
```

Ensure both are on `PATH` before running the scripts:

```powershell
# In PowerShell
$env:PATH += ";C:/Program Files/NVIDIA Corporation/Nsight Systems 2024.6.1/target-windows-x64"
$env:PATH += ";C:/Program Files/NVIDIA Corporation/Nsight Compute 2024.3.2"
```

### Clock control on WDDM

WDDM (Windows Display Driver Model) does **not** support `nvidia-smi -pm 1` persistent mode.
All runner scripts use `--clock-control base` instead, which tells ncu to lock the GPU clock
to its base frequency. Results are comparable across runs on the same machine but may vary more
than on bare-metal Linux. Do not attempt `nvidia-smi -ac` on WDDM — it has no effect and
masks the issue.

---

## 2. Workflow

> **Workload:** `run_compute_sanitizer.ps1`, `run_ncu.ps1`, `run_ncu_receiver.ps1` and the
> default `run_nsys.ps1` target launch `python benchmarks/bench_sweep.py --quick`. That script is
> not in the repository (see §3). Supply your own `benchmarks/bench_sweep.py`, or edit the
> command in the runner. `run_nsys.ps1 -Target profile_export` runs
> `scripts/profiling/profile_export.py`, which is in the repository.

### Step 1 — Correctness gate

```powershell
./scripts/profiling/run_compute_sanitizer.ps1
# expect: exit 0, no memcheck violations
# output: benchmarks/results/sanitizer/<timestamp>/memcheck.log (copied to _latest/)
```

Fix any violations before proceeding. CUDA IPC uses cross-process device pointers; a single
out-of-bounds write can corrupt another process's GPU allocation without triggering a page fault.

### Field debugging: `CUDA_LAUNCH_BLOCKING=1`

When an async CUDA error surfaces far from its origin — the classic symptom is a `cudaMemcpy`
or `cudaEventRecord` reporting `invalid argument`/`illegal address` that was actually raised by
an earlier asynchronous call — set the switch in the shell that launches TouchDesigner or
Python **before** starting the process:

```bat
:: cmd.exe
SET CUDA_LAUNCH_BLOCKING=1
```

Every launch and async call becomes synchronous, so the **first** failing call is the one that
reports the error — turning "an error somewhere in the last N frames" into an exact call site.

Two warnings (PLAN-005 §2.5):

- The switch is **process-wide**: every submission round-trips to the GPU, and TD cook times
  explode while it is set. Expect the app to be barely interactive.
- **Never ship or benchmark with it enabled.** Unset it as soon as the call site is found; any
  timing captured under it is meaningless.

### Step 2 — System timeline

```powershell
$env:CUDALINK_NVTX = "1"
$env:CUDALINK_NVTX_VERBOSE = "1"
./scripts/profiling/run_nsys.ps1 -Target profile_export
# producer only: the receiver ranges need a consumer process (bench_sweep target)
# output: run.nsys-rep in your local results directory
#         analyze.txt (anti-pattern report)
```

Run the automatic diagnostic report before opening the GUI:

```powershell
nsys analyze run.nsys-rep
# writes analyze.txt — scan for anti-patterns first
```

Open the report:

```powershell
nsys-ui run.nsys-rep
```

**What to look for:**

- NVTX ranges aligned with CUDA kernel activity on the correct stream
- No unexpected serialisation between `ipc_stream` and the Receiver `TDReceiverEngine._stream` in the
  steady state
- `cudalink.sender.export_frame.*` and `cudalink.receiver.import_frame.*` do not overlap when
  `CUDALINK_TD_STREAM_PRIO=normal` (see §4 below)

### Step 3 — Kernel deep dive

```powershell
./scripts/profiling/run_ncu.ps1          # Sender export path
./scripts/profiling/run_ncu_receiver.ps1 # Receiver import path
# output: sender.ncu-rep, receiver.ncu-rep in your local results directory
```

Open in the Nsight Compute GUI:

```powershell
ncu-ui sender.ncu-rep
```

**SOL classification — use this table before drawing conclusions:**

| SM% | DRAM% | Classification | Primary next step |
|---|---|---|---|
| ≥60% | any | Compute-bound | ComputeWorkloadAnalysis + warp stalls |
| any | ≥60% | Memory-bandwidth bound | MemoryWorkloadAnalysis → Sectors/Request |
| <30% | <30% but Memory %SOL ≥60% | Internal congestion (shared/L1) | L1/shared hit rate, bank conflicts |
| <40% | <40% | Latency-bound | WarpStateStats, instruction-level stalls |

**For the IPC D2D copy specifically:** expect DRAM ≥80% (memory-bandwidth bound). A healthy
kernel will show near-peak bandwidth at very short duration. See §0.5 for why this does not
explain the dominant `cudaStreamSynchronize` latency.

Check the **Speed-of-Light** roofline: the IPC D2D `memcpy_async` should be memory-bandwidth
bound (~90%+ of HBM/GDDR bandwidth on typical payloads). If SOL is unexpectedly low, check
for coalescing issues in **Memory Workload Analysis → Sectors/Request**.

**Two-pass ncu workflow (reduces WDDM TDR risk):**

Run two separate invocations rather than `--set full` in a single session:

- **HW pass (default, safe):** `SpeedOfLight` + `MemoryWorkloadAnalysis` — collects hardware
  counters only. Runs in seconds. Use this first to classify the bottleneck. This is what
  `run_ncu.ps1` does with no arguments.

- **SW pass (higher TDR risk):** `--set full` or explicit `SourceCounters,InstructionStats,
  WarpStateStats` — requires SW-patched replay, significantly more replay passes per kernel.
  Keep `--launch-count 1` to limit exposure. Run as a second invocation only when the HW pass
  identifies a kernel worth drilling into:

  ```powershell
  ./scripts/profiling/run_ncu.ps1 -Set full   # SW pass, sender path
  ```

The `--import-source yes` flag (already in both runners) is required for the Source/SASS
correlation tab in ncu-ui and for the `ncu_report` Python API.

---

## 3. NVTX Annotation Taxonomy

All ranges are emitted at the **Python process** level (shim: `src/cuda_link/_nvtx.py`) and
at the **TouchDesigner COMP** level (shim: `td_exporter/NVTXShim.py`). Both shims read
`CUDALINK_NVTX` and `CUDALINK_NVTX_VERBOSE` once at import; zero overhead when unset.

| Phase | Top-level range | Sub-ranges (verbose only) | Color |
|---|---|---|---|
| TD Sender export | `cudalink.sender.export_frame.slot<N>` | none of its own; the `cudalink.exporter.*` ranges of the next row nest inside it | green |
| Python Exporter | `cudalink.exporter.slot<N>` | `cudalink.exporter.memcpy`, `cudalink.exporter.record_event`, `cudalink.exporter.flush_probe`, `cudalink.exporter.shm_write` | green |
| TD Receiver import | `cudalink.receiver.import_frame.slot<N>` | `cudalink.receiver.event_wait` | blue |
| Python Importer GPU | `cudalink.importer.get_frame.slot<N>` | `cudalink.importer.event_wait` | purple |
| Python Importer numpy | `cudalink.importer.get_frame_numpy.slot<N>` | `cudalink.importer.event_wait`, `cudalink.importer.d2h_copy` | orange |
| Python Importer CuPy | `cudalink.importer.get_frame_cupy.slot<N>` | `cudalink.importer.event_wait` | green |

**Slot identity, not frame number** — slot count is bounded (1–10), frame count is unbounded.
This keeps the `nsys stats` symbol table compact and timeline labels readable.

**Sub-ranges** appear only when `CUDALINK_NVTX_VERBOSE=1`. They nest inside the top-level range
for the same phase and are safe to enable in profiling sessions but add Python overhead per
context manager; disable for production.

### Cross-process timeline

When the producer and consumer run as separate processes (the historical `bench_sweep.py`
used for [BENCHMARKS.md](BENCHMARKS.md) did this, and is not included in the repository), nsys
produces one `.nsys-rep` per process (they share wall-clock). In nsys-ui tile the two reports
to align their timelines:

```text
File → Open → run.nsys-rep        (producer/TD process)
File → Open in Same Window → run_1.nsys-rep  (consumer process)
```

The four NVTX phases (sender, exporter, receiver, importer) should interleave on alternating
stream lanes, not stack vertically (which would indicate stream priority contention).

---

## 4. Multi-Stream Topology and Load-Bearing Flags

One env flag, `CUDALINK_TD_STREAM_PRIO`, is required for stable concurrent topology. The v4
captures needed two. They were discovered by subtractive probing (see `SESSION_LOG.md` Phase 3.6
for the full timeline).

> **Historical:** `CUDALINK_TD_PERSIST_STREAM` is no longer read. The ADR-0001 step 7 collapse
> (`8eebda5c`) moved the Sender onto the canonical `Exporter`, and the TD config dropped the flag.
> Only `CUDALINK_TD_STREAM_PRIO` is still honoured. The `PERSIST_STREAM` steps below describe the
> v4 captures and cannot be reproduced on current builds.

### Correct topology (flag set)

```cmd
SET CUDALINK_TD_STREAM_PRIO=normal
```

On the nsys timeline, the Sender export stream (`ipc_stream`) and Receiver import stream
(`TDReceiverEngine._stream`) run concurrently on separate GPU SM lanes. `cudalink.sender.export_frame.*`
and `cudalink.receiver.import_frame.*` NVTX ranges run in parallel without head-of-line
blocking. Post-settle latency stabilises within 3 frames.

> **P11 idle-cook gaps (v1.10.2+):** When the producer is idle (no new frame ready), the
> TD Receiver's Script-TOP cook is skipped entirely. On the nsys CPU timeline this appears
> as expected gaps between `cudalink.receiver.import_frame.*` ranges — **this is correct
> behaviour, not a stall.** Observable TD cook counts will be lower than in pre-v1.10.2
> captures when the producer sends below the TD frame rate. Do not interpret these gaps as
> stream serialisation or blocking. If `CUDALINK_D2H_PIPELINED=1` is set, the pipeline
> re-primes after each reconnect, producing one additional `NO_FRAME` gap on the consumer
> CPU timeline.

### Regression signature (flags wrong)

```cmd
SET CUDALINK_TD_STREAM_PRIO=high
SET CUDALINK_TD_PERSIST_STREAM=0
```

On the nsys timeline you will see:

1. `ipc_stream` and `_rx_stream` CUDA kernels stacking vertically (single SM lane, serialised)
   — symptom of high-priority contention accumulation across WDDM scheduling epochs.
2. A multi-second gap after Receiver reactivation before `cudalink.receiver.import_frame.*`
   resumes — symptom of cold submission queue stalls from `PERSIST_STREAM=0` (stream
   destroyed/recreated on each deactivate/activate cycle while Sender is in flight).
3. CPU-side `CUDALINK_EXPORT_PROFILE` shows `post=` latency growing monotonically across
   reactivation cycles (non-recovering). This is the same pattern as the Phase 3.6
   Step-C cycle-3 shutdown.

This deliberate regression is useful for validating that the NVTX instrumentation can see
the failure mode that motivated this work.

> **Note (historical):** the v4 capture scripts (`scripts\probes\v4_capture_*.cmd`) are not
> shipped in the repository. They isolated the `PERSIST_STREAM=0` flag only
> (`STREAM_PRIO` is left at the correct value `normal`). A separate v4b run with both
> `STREAM_PRIO=high` and `PERSIST_STREAM=0` is needed to observe symptom #1 (stream stacking).
> v4 data is sufficient for NVTX coverage validation of symptoms #2 and #3.

---

## 5. WDDM-Specific Caveats

### TDR risk during ncu sessions

Nsight Compute replays kernels multiple times for counter collection. On WDDM, long replay
sessions can starve the display driver and trigger a TDR (Timeout Detection and Recovery)
reset. Mitigations already baked into the runner scripts:

- `--launch-count 5` — bounds the number of kernels replayed per invocation
- `--launch-skip 5` — skips warmup kernels
- `--replay-mode kernel` — **required** for CUDA Graph workloads: replays one kernel at a time.
  Range/application replay re-executes the entire CUDA Graph per pass (NVIDIA Nsight Compute
  Kernel Profiling Guide §2.2.4). On the IPC export path this re-launches the producer→consumer
  handoff graph, invalidating the cross-process IPC handle and producing corrupt or missing
  counter data. Kernel replay avoids re-launching the graph entirely.

If ncu still TDRs, reduce `--launch-count` to 2 or 3 in the script.

### `cudart64_12.dll` preference

cuda-link auto-detects the CUDA runtime DLL. Never hard-code a DLL path or force a version via
`PATH` reordering — this broke compatibility with CUDA 11.x in a prior incident. Trust the
detection logic in `CUDAIPCWrapper.py`.

### CUPTI single-subscriber rule

CUPTI (the profiling API used by both nsys and ncu) allows only **one subscriber per process**.
If a downstream consumer script imports `torch.profiler` and leaves it active, running nsys or
ncu against that process will produce incomplete traces or CUPTI errors. Stop `torch.profiler`
before attaching Nsight tools. This applies even though cuda-link itself does not use PyTorch —
the constraint is per-process, not per-library.

### Output file already exists — silent redirect to `%TEMP%`

When the target `.nsys-rep` path already exists, nsys on Windows silently redirects output to
`%TEMP%\nsys-Inter\` with no warning or error. The capture appears to complete successfully but
the file at the expected path is unchanged; the new report is in a temp location that gets wiped
on reboot.

**Symptom**: timestamp on `run.nsys-rep` not updated after a re-run; new report found under
`C:\Users\<user>\AppData\Local\Temp\nsys-<user>\`.

**Fix**: always pass `--force-overwrite=true` to `nsys profile`:

```powershell
nsys profile --force-overwrite=true --trace=cuda,nvtx,wddm --output "$out/run" ...
```

`run_nsys.ps1` and `run_nsys.sh` both include this flag. For the TD-pipeline cross-process
capture (where nsys attaches to a process you don't control via a wrapper script), pass it
explicitly on the command line, e.g.:

```powershell
nsys profile --force-overwrite=true --output td_pipeline_producer/producer ...
```

### Parallel IPC consumers under nsys profiling

**Symptom:** A second TD receiver (or any second process calling
`cudaIpcOpenMemHandle`) that connects while the producer or first consumer is
being profiled by nsys with `--trace=cuda` sees:

```text
[CUDAIPCExtension:Receiver] Slot N: cudaIpcOpenMemHandle failed:
    invalid resource handle (error 400: UNKNOWN_ERROR_400)
```

The producer's `write_idx` is actively incrementing — the IPC memory is live.
In normal (non-nsys) runs the same topology works without error.

**Root cause (status: triage-level, not fully attributed):**

nsys with `--trace=cuda` installs a CUDA driver-level interception hook in the
profiled process. This hook alters the driver-context metadata associated with
IPC export handles. A second process opening the same handle may receive an
invalid or stale handle descriptor because the driver-context tag used by the
first process has been remapped by the nsys hook.

Three hypotheses (probe matrix, in priority order):

| Probe | Action | If passes → | If fails → |
|---|---|---|---|
| P1 | Use `--trace=nvtx` only on the first process (drop `cuda,wddm`) | nsys `cuda` hook is the cause; file nsys bug report | P2 |
| P2 | Run both processes under nsys (`--output` different dirs for each) | Shared nsys hook context resolves it; workaround is dual-nsys | H2/H3 |
| P3 | HWS off + nsys on (requires reboot) | HWS=2 + nsys combination is the cause | Multi-factor |

**Known workaround:**

- Do **not** attach a second consumer while any process in the IPC topology is
  under `nsys --trace=cuda`.
- For topology testing with multiple consumers, run without nsys. Alternatively,
  profile all consumers simultaneously (each with its own `--output` path) rather
  than attaching one at a time.

**Status:** Known nsys instrumentation interaction. Not a cuda-link bug. No fix
in `TDConfig.py` or `CUDAIPCWrapper.py` — the IPC export handle is conformant;
the issue is in nsys's CUDA hook affecting cross-process handle visibility.

---

## 6. `CUDALINK_EXPORT_PROFILE` ↔ NVTX: What Each Measures

Both instruments coexist. They are complementary, not duplicates.

| Dimension | `CUDALINK_EXPORT_PROFILE` (CPU timers) | NVTX (GPU timeline) |
|---|---|---|
| **Enable** | `SET CUDALINK_EXPORT_PROFILE=1` | `SET CUDALINK_NVTX=1` |
| **What it measures** | CPU-side elapsed time per `export_frame()` sub-operation (enqueue cost only — async ops record enqueue latency, not GPU execution time) | GPU kernel launch and completion on the nsys/ncu timeline (actual GPU work duration) |
| **Granularity** | Rolling average logged every 97 frames to Python logger (`CUDALINK_EXPORT_PROFILE=1`) | Per-call range visible in nsys-ui |
| **Cross-process** | Per-process only | Both processes visible in tiled nsys-ui |
| **When to trust** | `memcpy=`, `record=`, `shm=` for diagnosing CPU scheduling jitter and SHM write latency | GPU-side for diagnosing stream contention, PCIe saturation, kernel occupancy |

**Key bridging rule**: if `EXPORT_PROFILE` shows `memcpy=40µs` but the nsys GPU timeline shows
the D2D copy taking 200µs, the gap is CPU-GPU enqueue latency (WDDM batch submission delay).
This is normal on WDDM. The nsys timeline is ground truth for actual GPU execution time.

If `EXPORT_PROFILE` shows `flush_probe=` growing across frames, it means `cudaStreamQuery`
is blocking on an unsubmitted WDDM batch — the deferred-submission accumulation that F8
(`PERSIST_STREAM=1`) was designed to prevent during reactivation. Correlate with the nsys
timeline: if the Sender stream shows no GPU activity during that window, the batch was buffered
by WDDM and `flush_probe` is flushing it.

> **Windowed Debug telemetry (v1.10.3):** Separate from `CUDALINK_EXPORT_PROFILE`, the
> Debug **summary line** emitted every N frames (default 150, see
> `CUDALINK_SENDER_REPORT_EVERY` / `CUDALINK_RECEIVER_REPORT_EVERY`) reports `export=` and
> `copy=` as **windowed (~150-frame) averages** via the shared `ReportWindow`
> helper (`_profile.py` / `FrameProfile.py`). These reset with each window — they are not
> lifetime means and will not match a manual average across the full session. Use
> `CUDALINK_EXPORT_PROFILE=1` for the per-97-frame CPU sub-timer breakdown.

---

## 7. WDDM Hardware-Accelerated GPU Scheduling (GPU-P)

### What it is

Hardware-Accelerated GPU Scheduling (HWS, also called GPU-P) moves GPU work scheduling from
the CPU-side WDDM kernel driver into the GPU hardware scheduler. On standard WDDM, the CPU
driver batches GPU submissions and delivers completion notifications on a ~600–700 µs heartbeat.
With HWS enabled, the GPU hardware processes the queue directly, reducing batch latency to
~50–100 µs.

**Effect on cuda-link:**

| Metric | WDDM software scheduling | WDDM GPU-P (HWS on) |
|---|---|---|
| Producer `cudaStreamSynchronize` p50 | ~617 µs (v4 baseline; current blocking p50 = 24–357 µs, see [BENCHMARKS.md](BENCHMARKS.md)) | Expected ~50–100 µs |
| Consumer `import_frame` outlier max | ~36.5 ms (WDDM queue gap) | Expected < 5 ms |
| WDDM Copy engine max queue entry | 116 ms (v4 baseline) | Expected < 20 ms |

### How to toggle

1. Open **Settings → System → Display → Graphics → Default graphics settings**.
2. Toggle **"Hardware-accelerated GPU scheduling"** on or off.
3. **Reboot required** — the change does not take effect until restart.

Or via registry (requires reboot):

```text
HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers
  HwSchMode  REG_DWORD  0 = disabled, 2 = enabled
```

### Runbook: v4 HWS comparison

Run the same protocol as v4 twice — once with HWS off (verify `HwSchMode=0`) and once with
HWS on (`HwSchMode=2`).

> **Historical:** the v4 capture and analysis scripts
> (`scripts\probes\run_v4_regression_capture.cmd`, `v4_analyze.cmd`) are not shipped in the
> repository, and the file names below come from them.
> Capture the producer and the TD consumer with `nsys profile --trace=cuda,nvtx,wddm` (see §5).
> `scripts/profiling/analyze_td_pipeline.py` computes cross-process latency from the two exports.

After each capture, compare:

1. `producer_cuda_api_sum.csv` — `cudaStreamSynchronize` avg should drop from ~630 µs to < 100 µs.
2. `td_consumer_wddm_queue_sum.csv` — engine 6 (Copy) max queue entry should drop from > 100 ms to < 20 ms.
3. `td_pipeline_v4_findings.md` — consumer `import_frame` max outlier should drop from ~36 ms to < 5 ms.

### Self-documenting captures

The exporter emits the current HWS state as an NVTX startup range at initialization:

```text
cudalink.startup.hws_mode=<value>
```

where `<value>` is `0` (software scheduling), `2` (hardware scheduling), or `unknown`
(non-Windows or registry key absent). This range appears in the nsys timeline and in
`nsys stats --report nvtx_sum`, so every archived `.nsys-rep` is self-documenting about
the WDDM scheduling mode in effect during that capture.

---

## 8. Async Export Path for Python-Sender Topologies

> **⚠️ TD Sender users — stop here.** The TD Sender (`CUDAIPCExtension` Sender COMP)
> **stays blocking by default** (`CUDALINK_EXPORT_SYNC=1`, the default since v1.10.1).
> In 1.10.0, async export with the TD Sender gave a **CUDA 719** under a loaded consumer.
> From 2.2.0 the Sender holds TD's `CUDAMemory` object until the copy has read the block,
> which removes the known cause. `CUDALINK_EXPORT_SYNC=0` with the TD Sender is still not
> validated with a loaded consumer, and it gave no speed gain at 1280x720. It is not a
> recommended configuration. See CHANGELOG 2.2.0 and `docs/ARCHITECTURE.md`. **This section (§8)
> applies only to standalone Python `Exporter` callers with a persistent, caller-owned
> source buffer.**

### When this applies

Standalone Python-sender deployments where no TD-Sender process shares the CUDA
context. Validated in the v5 nsys capture (findings documented in `td_pipeline_v5_findings_extended.md` in contributor archives).

> **Note — TD Sender users:** The **TD Sender** (TouchDesigner `CUDAIPCExtension` Sender
> COMP) defaults to **blocking** export as of v1.10.1. Its source is a `CUDAMemory` block
> that lives as long as the Python object; from 2.2.0 the Sender holds that object until the
> copy has read the block. Async export with the TD Sender is not yet validated with a
> loaded consumer (CUDA 719 in 1.10.0).  This section applies only to standalone Python `Exporter` callers
> with a **persistent, caller-owned** source buffer.  See CHANGELOG 1.10.1 and ADR-0001.

### Flags

```cmd
SET CUDALINK_EXPORT_SYNC=0
SET CUDALINK_EXPORT_FLUSH_PROBE=1
```

Both values are already the library `Exporter` defaults (`CUDALINK_EXPORT_FLUSH_PROBE` defaults
to `1`). Set them to make the configuration explicit. They complement the standard topology flag
from §4 and work best after enabling HWS=2 (§7).

### Measured trade-off (v4 blocking → v5 async, same HWS=2 machine)

| Side | v4 baseline (`EXPORT_SYNC=1`) | v5 async (`EXPORT_SYNC=0 + FLUSH_PROBE=1`) | Δ |
|---|---|---|---|
| Producer `cudaStreamSynchronize` avg | 629.8 µs | **absent** | −629.8 µs (−100%) |
| Producer `flush_probe` NVTX avg | absent | 6.1 µs | +6.1 µs (replacement cost) |
| Producer slot p50 (`export_frame`) | 693.7 µs | **90.6 µs** | −603 µs (−87%) |
| Producer slot p99 | 2,997 µs | 225.5 µs | −2,771 µs (−92%) |
| Consumer `event_wait` p50 | 19.6 µs | 38.8 µs | +19.2 µs (redistributed wait) |
| Consumer `import_frame` p50 | 182.7 µs | 157.7 µs | −25 µs |
| Effective producer FPS | 58.7 | ~60 | +1.3 FPS |
| Net per-frame savings (producer − consumer overhead) | — | — | **~−584 µs** |

**How it works:** `EXPORT_SYNC=0` replaces `cudaStreamSynchronize` (~630 µs blocking
GPU fence) with a `cudaStreamQuery` poll loop (`cudalink.exporter.flush_probe`, avg
6.1 µs). The producer updates the SHM header as soon as `cudaStreamQuery` returns
success — before the D2D event fires on the GPU timeline. The consumer receives the
update earlier and calls `cudaStreamWaitEvent` to wait for the event itself, which
increases consumer `event_wait` by ~19 µs on average. The wait is redistributed,
not eliminated.

### `EXPORT_SYNC` defaults by deployment path

The default differs between the two producer implementations:

| Producer | Default | Rationale |
|---|---|---|
| **Library exporter** (`cuda_link.Exporter`) | `EXPORT_SYNC=0` (async) | Python senders are standalone with a caller-owned persistent source buffer; IPC events provide correct cross-process ordering. Falls back to blocking sync automatically when no IPC event exists for a slot. |
| **TD Sender** (`TDConfig.py`, `TDSender`) | `EXPORT_SYNC=1` (blocking, **default since v1.10.1**) | The TD source is a `CUDAMemory` block that lives as long as the Python object. From v2.2.0 the Sender holds that object until the copy has read the block, in both modes. Blocking stays the default: async export with the TD Sender gave a CUDA 719 under a loaded consumer in 1.10.0 and is not validated again yet. See CHANGELOG 2.2.0. |

> **This section (§8) applies only to the standalone Python `Exporter` callers described above.**
> For TD Sender deployments, note that `CUDALINK_EXPORT_SYNC=0` is an explicit opt-out from
> the safety-blocking default — not a recommended production configuration unless the source
> buffer lifetime is guaranteed by the caller.

**Coexistence safety — two distinct stream hazards, each fixed by the correct mechanism:**

1. **Receiver-side teardown TDR** (fixed since v1.4.1, `0918914`/F8 `0556197`): WDDM
   held stale CUDA↔D3D11 interop registrations when the receiver stream and IPC handles
   were torn down across deactivate→reactivate cycles → `DXGI_ERROR_DEVICE_REMOVED` → TDR.
   Fixed by **dedicated, persistent per-engine streams** (`b7d51c1`, F7/F8
   `3f6d1c2`/`0556197`). Until ADR-0001 step 7 this was the `CUDALINK_TD_PERSIST_STREAM=1`
   default; that flag is no longer read. A blunt per-frame
   `cudaStreamSynchronize` on the sender never addressed this teardown-lifecycle hazard.

2. **Producer-side cross-stream race** (fixed since v1.9.0, `d2d4674` / SD `346a59f`):
   cuda-link's high-priority non-blocking IPC stream can race the producer's default-stream
   pack kernels → half-written BGRA buffer → torn gray frame. Fixed by **producer-stream
   ordering** (`record_source_sync` / `require_source_sync`; see "Producer-Stream Ordering"
   in `ARCHITECTURE.md`).

3. **TD Sender source-buffer lifetime race** (CUDA 719): the source block lives as long as
   TD's `CUDAMemory` object, and before v2.2.0 the Sender dropped that object before the
   copy. v1.10.1 made the **TD Sender block by default** (`_resolve_export_sync(None) → True`).
   v2.2.0 holds the object until the copy has read the block. The `record_source_sync`
   ordering primitive guarantees the copy starts after the source is fully written but does
   NOT keep the source live past the D2D read. See CHANGELOG 2.2.0 and ADR-0001.

### Prerequisites

1. **HWS=2 (§7).** The async path moves the WDDM flush wait from the producer
   to the consumer's `event_wait`. With HWS=0 the consumer's event_wait tail
   still sees WDDM epoch gaps (~116 ms in v4). Enable HWS=2 and reboot before
   evaluating this config.
2. **NVTX enabled.** Use `SET CUDALINK_NVTX=1` and confirm
   `cudalink.exporter.flush_probe` ranges appear in nsys (target avg ~6 µs).
3. **Capture ≥ 60 s.** Producer slot p50 should stabilise in the 80–100 µs
   range. If it doesn't drop below 200 µs, check that both env vars are set
   in the process that launched the Python sender.

### Verification

After a capture, check the producer report (the v5 `v5_analyze.cmd` script is not shipped in
the repository):

```cmd
nsys stats --report cuda_api_sum producer.nsys-rep | findstr cudaStreamSynchronize
```

Should return **no rows** — `cudaStreamSynchronize` must be absent from the
producer when async mode is active.
