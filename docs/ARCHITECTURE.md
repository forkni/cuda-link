# CUDA IPC Architecture

Technical specification of the SharedMemory protocol, ring buffer design, and GPU synchronization strategy.

---

## System Overview

The library supports **bidirectional** zero-copy GPU transfer: TD → Python (input capture) and Python → TD (AI output display).

### Direction A: TouchDesigner → Python (TD is Producer)

```text
┌─────────────────────────────────────────┐
│   TouchDesigner Process (Producer)     │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │ CUDAIPCExtension (Sender mode)    │ │
│  │                                   │ │
│  │  export_frame(top_op) every frame│ │
│  │    ↓                              │ │
│  │  top_op.cudaMemory() → GPU ptr   │ │
│  │    ↓                              │ │
│  │  cudaMemcpy D2D to ring buffer   │ │
│  │    ↓                              │ │
│  │  cudaEventRecord (GPU signal)    │ │
│  │    ↓                              │ │
│  │  Update write_idx in SharedMemory│ │
│  └───────────────────────────────────┘ │
│                 ↓                       │
└─────────────────┼───────────────────────┘
                  │
                  │ SharedMemory (v0.6 protocol)
                  │ [header + handles + slot meta + metadata]
                  │
┌─────────────────┼───────────────────────┐
│                 ↓                       │
│   Python Process (Consumer)            │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │ Importer                          │ │
│  │                                   │ │
│  │  get_frame() or get_frame_numpy()│ │
│  │    ↓                              │ │
│  │  Read write_idx from SharedMemory│ │
│  │    ↓                              │ │
│  │  read_slot = (write_idx-1) % N   │ │
│  │    ↓                              │ │
│  │  Wait on IPC event (GPU-side)    │ │
│  │    ↓                              │ │
│  │  Return tensor/array (zero-copy) │ │
│  └───────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

### Direction B: Python → TouchDesigner (Python is Producer)

```text
┌─────────────────────────────────────────┐
│   Python Process (Producer)            │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │ Exporter                          │ │
│  │                                   │ │
│  │  export(GpuFrame(ptr, size))     │ │
│  │    ↓                              │ │
│  │  cudaMemcpy D2D to ring buffer   │ │
│  │    ↓                              │ │
│  │  cudaEventRecord (GPU signal)    │ │
│  │    ↓                              │ │
│  │  Update write_idx in SharedMemory│ │
│  └───────────────────────────────────┘ │
│                 ↓                       │
└─────────────────┼───────────────────────┘
                  │
                  │ SharedMemory (v0.6 protocol, same layout)
                  │
┌─────────────────┼───────────────────────┐
│                 ↓                       │
│   TouchDesigner Process (Consumer)     │
│                                         │
│  ┌───────────────────────────────────┐ │
│  │ CUDAIPCExtension (Receiver mode)  │ │
│  │                                   │ │
│  │  import_frame(script_top)        │ │
│  │    ↓                              │ │
│  │  Wait on IPC event (GPU-side)    │ │
│  │    ↓                              │ │
│  │  scriptTOP.copyCUDAMemory()      │ │
│  └───────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

Both directions share the **same v0.6 binary protocol** — the consumer is symmetric regardless of whether the producer is TD or Python.

---

## TD-Side Extension Architecture

The TouchDesigner extension (`CUDAIPCExtension`) uses a **facade-with-delegation** pattern to keep Sender and Receiver concerns in separate engine classes.

```text
CUDAIPCExtension  (facade)
├── TDHost / RealTDHost         ← adapter: isolates all ownerComp.par.*, op(), cudaMemory() calls
├── TDSenderConfig              ← frozen dataclass: the TD Sender's CUDALINK_* env-var reads
└── _engine: TDSenderEngine | TDReceiverEngine
      ├── TDSenderEngine (thin adapter) ← TD pixel-format bridging + GpuFrame bridge;
      │     delegates GPU alloc / SHM write / IPC export to Exporter (CUDA graphs off in the .tox)
      └── TDReceiverEngine ← copyCUDAMemory, float16 conversion, Script TOP updates, Status text;
            delegates the link to the sender to ReceiverSession
```

**Mode switching** tears down the current engine and constructs a fresh one — guaranteeing zero cross-mode state leak. The old engine's `cleanup()` is called first, which frees all CUDA resources before the new engine is constructed.

**TDHost seam**: all `ownerComp.par.*`, `ownerComp.op("ExportBuffer")`, `top.cudaMemory()`, and `scriptTOP.copyCUDAMemory()` calls go through `TDHost`/`TOPHandle` protocols. Tests inject `FakeTDHost`/`FakeTOPHandle` — no TD runtime required.

**Receiver session**: `ReceiverSession` in `src/cuda_link/importer.py` is the receiver side of the
wire protocol, for the Python `Importer` and for the `.tox` Receiver. It connects with a growing wait
between the attempts, says on each `poll()` what the segment holds (a new frame, no frame, a restart,
a shutdown, a crash), opens the new ring after a restart, and closes everything at the end. Each
receiver gives it a `SessionConsumer` with three functions: `accept` looks at the format before any
GPU handle opens, `attach` builds what the frames need, and `detach` lets go of it before the handles
close. The C++ In TOP has its own copy of these rules. `tests/td/test_receiver_rules.py` runs each rule on
both Python receivers.

**textDAT binding**: every `.py` file in `td_exporter/` corresponds to a Text DAT inside the `CUDAIPCLink` Base COMP. Imports between them resolve within the COMP namespace (e.g., `from TDSender import TDSenderEngine` finds the `TDSender` sibling DAT). See `docs/TOX_BUILD_GUIDE.md` for the full assembly sequence.

**Two deployment modes** — `CUDALinkBootstrap` (a new Text DAT, the first import in `CUDAIPCExtension.py`) enables a choice at COMP init:

- **Library mode** (recommended): install `cuda_link` once with `install_td_library.cmd`. The bootstrap resolves the install through a layered lookup — an explicit `basefolder` argument, then `<project.folder>` (`/cuda_link`, `/StreamDiffusion`, `/src`, or the folder itself), then `CUDALINK_LIB_PATH`, then whatever `sys.path` already provides (TD Preferences → Python 64-bit Module Path). Each root is probed as a venv (`venv/`, `.venv/`) or a `pip --target` folder; there is no per-COMP parameter to set. Only a candidate of the same major at or above the `MIRROR_VERSION` stamp written by `sync_td_wrapper.py` is imported, and only when the stamp is not below the install's `__td_glue_min__` (ADR-0018); an incompatible install is skipped without being imported, and a different `cuda_link` that is already loaded in the process aborts resolution with a "restart TouchDesigner" message. On success all 16 mirror module names are registered as `sys.modules` aliases to the installed `cuda_link.*` submodules — so the 16 mirror Text DATs can be removed from the `.tox` entirely.
- **Fallback / classic mode**: if no layer resolves, the bootstrap records why in `last_error` and falls back to the sibling Text DAT mirrors. All 16 mirror Text DATs must be present in the COMP (the original deployment story, unchanged); when they are, the fallback is silent. Only when none of the 16 mirrors are present as COMP siblings does the extension additionally print a cause-specific line to the Textport and tint the COMP's Status yellow. See ADR-0003 and ADR-0014 for rationale.

---

## SharedMemory Protocol

### Binary Layout (protocol v0.6, 528 bytes for 3 slots)

The canonical definition is the module docstring and the constants in
`src/cuda_link/shm_protocol.py`. All fields are little-endian.

```text
┌─────────────────────────────────────────────────────────────┐
│ HEADER (24 bytes)                                           │
├─────────────────────────────────────────────────────────────┤
│ [0-3]     magic (uint32)                                    │
│           Protocol validation: 0x43495036 ("CIP6")          │
│ [4-7]     num_slots (uint32)                                │
│           Number of ring buffer slots (typically 3)         │
│ [8-15]    version (uint64, 8-aligned)                       │
│           Increments on producer re-initialization          │
│ [16-19]   write_idx (uint32)                                │
│           Atomic counter, increments every frame            │
│ [20-23]   sender_pid (uint32)                               │
│           Sender process id (0 = unknown)                   │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ SLOT 0 (160 bytes)                                          │
├─────────────────────────────────────────────────────────────┤
│ [24-87]     cudaIpcMemHandle_t (64 bytes)                   │
│             GPU memory handle for IPC transfer              │
│ [88-151]    cudaIpcEventHandle_t (64 bytes)                 │
│             GPU event handle for synchronization            │
│ [152-183]   slot meta (32 bytes, offsets from slot base)    │
│             +128  host_timestamp (float64)                  │
│                   Sender perf_counter / QPC s at publish    │
│             +136  producer_frame (uint64)                   │
│                   Sender frame number (cross-stream key)    │
│             +144  source_timestamp_us (uint64)              │
│                   Optional producer time, not interpreted   │
│             +152  stream_id (uint32)                        │
│             +156  meta_flags (uint32, reserved = 0)         │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ SLOT 1 (160 bytes)                                          │
├─────────────────────────────────────────────────────────────┤
│ [184-247]   cudaIpcMemHandle_t (64 bytes)                   │
│ [248-311]   cudaIpcEventHandle_t (64 bytes)                 │
│ [312-343]   slot meta (32 bytes)                            │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ SLOT 2 (160 bytes)                                          │
├─────────────────────────────────────────────────────────────┤
│ [344-407]   cudaIpcMemHandle_t (64 bytes)                   │
│ [408-471]   cudaIpcEventHandle_t (64 bytes)                 │
│ [472-503]   slot meta (32 bytes)                            │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ FOOTER (24 bytes)                                           │
├─────────────────────────────────────────────────────────────┤
│ [504]       shutdown_flag (uint8)                           │
│             Producer sets to 1 on exit                      │
│ [505-524]   metadata (20 bytes)                             │
│             [505-508]   width (uint32)                      │
│             [509-512]   height (uint32)                     │
│             [513-516]   num_comps (uint32)                  │
│             [517]       format_kind (uint8)                 │
│                         cudaChannelFormatKind:              │
│                         0=Signed, 1=Unsigned, 2=Float       │
│             [518]       bits_per_comp (uint8) — 8/16/32/64  │
│             [519-520]   flags (uint16 LE)                   │
│                         bit 0: bfloat16 (kind=Float,bits=16)│
│                         bit 1: mono+alpha (2ch, not RG)     │
│                         bit 2: BGRA order (4ch uint8)       │
│                         bit 3: float16 source (float32 data)│
│                         bits 4-15: reserved=0               │
│             [521-524]   data_size (uint32)                  │
│                         Actual buffer size in bytes         │
│ [525-527]   pad (3 bytes; total is a multiple of 8)         │
└─────────────────────────────────────────────────────────────┘

Total: 24 + 3*160 + 1 + 20 + 3 = 528 bytes
```

Protocol v0.5 (cuda-link 1.x) had a global `timestamp` field after the metadata. Protocol
v0.6 removes it: the per-slot `host_timestamp` does its job. The sender writes the slot meta
of slot `(write_idx - 1) % N` before the release fence, and writes `write_idx` last
(`publish_frame(buf, layout, write_idx, *, host_timestamp, producer_frame=0,
source_timestamp_us=0, stream_id=0)`). Consumers read it as `AcquireResult.slot_meta`
(a `SlotMeta` NamedTuple). The C++ Out TOP and the .tox write TD's absolute frame and `Streamid`; the Python `Exporter` takes them from `GpuFrame` (`producer_frame=None` sends `write_idx`).

The sender writes `sender_pid` together with `magic` and `num_slots`, before the version commit
(Python `os.getpid()`, C++ Out TOP `GetCurrentProcessId()`). Receivers refuse a segment whose
`sender_pid` equals their own process id, because CUDA IPC cannot loop back within one process.
A receiver that finds the v0.5 magic `0x43495044` ("CIPD") reports "sender uses protocol v0.5
(cuda-link 1.x); this receiver needs v0.6". See
[ADR-0015](adr/0015-shm-protocol-v0-6-slot-meta.md).

### Variable Slot Count Formula

For `N` slots:

```text
Total Size = 24 + (N × 160) + 1 + 20 + 3 = 48 + (N × 160) bytes

slot_offset(i)  = 24 + (i × 160)
slot_meta(i)    = 24 + (i × 160) + 128
shutdown_offset = 24 + (N × 160)
metadata_offset = 24 + (N × 160) + 1
```

**Examples**:

- 2 slots: 48 + 2×160 = 368 bytes, shutdown at [344]
- 3 slots: 48 + 3×160 = 528 bytes, shutdown at [504]
- 4 slots: 48 + 4×160 = 688 bytes, shutdown at [664]

---

## Ring Buffer Design

### Motivation

A single-buffer approach would require producer and consumer to synchronize on every frame, blocking each other. The ring buffer allows **pipelining**: producer writes to slot N while consumer reads from slot N-1.

### 3-Slot Pipeline Flow

```text
Time →

Frame 0:
  Producer writes → Slot 0
  Consumer idle (no frames yet)

Frame 1:
  Producer writes → Slot 1
  Consumer reads ← Slot 0  (parallel)

Frame 2:
  Producer writes → Slot 2
  Consumer reads ← Slot 1  (parallel)

Frame 3:
  Producer writes → Slot 0  (wraps)
  Consumer reads ← Slot 2  (parallel)

Frame 4:
  Producer writes → Slot 1  (wraps)
  Consumer reads ← Slot 0  (parallel)
```

**Key insight**: Consumer is always **1 frame behind** producer, but this latency is negligible (~16ms at 60 FPS) and enables **zero blocking**.

### Slot Selection Logic

#### Producer (writes to current slot)

```python
write_idx += 1  # Increment before writing
slot = (write_idx - 1) % NUM_SLOTS  # same rule as publish_frame / acquire_slot
# Write frame data to gpu_buffer[slot] and the slot meta of slot
# Update write_idx in SharedMemory (last)
```

#### Consumer (reads from previous slot)

```python
write_idx = read_from_shm()  # Current write_idx
if write_idx == 0 or write_idx == last_write_idx:
    return NO_FRAME  # no frames written yet, or no new frame
read_slot = (write_idx - 1) % NUM_SLOTS
# Read frame data from gpu_buffer[read_slot]
```

**Example sequence (3 slots)**:

| write_idx | Producer Slot | Consumer Slot |
|-----------|---------------|---------------|
| 0         | (init)        | NO_FRAME      |
| 1         | 0             | 0             |
| 2         | 1             | 1             |
| 3         | 2             | 2             |
| 4         | 0 (wraps)     | 0             |
| 5         | 1             | 1             |

---

## GPU Synchronization

### Strategy: CUDA IPC Events

CUDA IPC events provide **GPU-side synchronization** without CPU involvement. This is critical for low-microsecond overhead.

#### Producer Side (Record Event)

```python
cuda.memcpy(dst=gpu_buffer[slot], src=top_cuda_ptr, count=size, kind=D2D)
cuda.record_event(ipc_event[slot])  # ← GPU-side signal, ~1-2μs
write_idx += 1
# write the slot meta of `slot` (= (write_idx - 1) % N), then the release fence
shm.buf[16:20] = struct.pack("<I", write_idx)  # write_idx last
```

**Performance**: `cudaEventRecord` takes ~0.5-2μs, does NOT block CPU.

#### Consumer Side (Wait on Event)

```python
read_slot = (write_idx - 1) % NUM_SLOTS
cuda.wait_event(ipc_event[read_slot])  # ← GPU-side wait, ~0.5-2μs
tensor = tensors[read_slot]  # Zero-copy access, already valid
```

**Performance**: `cudaEventQuery` + `cudaStreamWaitEvent` take ~0.5-2μs combined.

### Producer-Stream Ordering (Cross-Stream Sync)

The IPC stream is created as **non-blocking** (`StreamFlags.NON_BLOCKING`).  This means the IPC
stream has no implicit FIFO ordering relationship with any other stream, including the producer's
default or compute stream.  Its high priority (`CUDALINK_LIB_STREAM_PRIO=high`) gives no order
either: a stream priority is only a hint to the GPU scheduler.

#### The Race — What Happens Without Ordering

```text
Producer stream:   [kernel writes to src_buffer] ...
IPC stream:                                        [D2D memcpy src→ring_slot]  ← reads before write!
```

If `export()` is called without arming ordering, the D2D memcpy on the IPC stream may execute
concurrently with (or before) the producer kernel writes, producing torn or gray frames — silently.
`CUDALINK_EXPORT_SYNC=1` does **not** fix this: it inserts a CPU-blocking sync *after* the memcpy,
not before it.

#### Two Equivalent APIs to Arm Ordering

**Option A — GpuFrame.producer_stream (per-frame):**

```python
stream_handle = torch.cuda.current_stream().cuda_stream  # PyTorch
# stream_handle = cupy.cuda.get_current_stream().ptr       # CuPy
exporter.export(GpuFrame(ptr=..., size=..., producer_stream=stream_handle))
```

**Option B — record_source_sync() (explicit, or one-time for same-stream callers):**

```python
exporter.record_source_sync(stream_handle)  # records event on producer stream
exporter.export(GpuFrame(ptr=..., size=...))
```

Both cause `stream_wait_event(ipc_stream, source_sync_event)` before the D2D memcpy, ordering
the copy after all previously enqueued work on `producer_stream`.  The CPU is never blocked.

#### Synchronous Writers

If you fill the source buffer via a *synchronous* H2D copy (e.g., `cudaMemcpy` with
`cudaMemcpyHostToDevice`), the write is complete before the Python call returns.  You may pass
`producer_stream=0` (the CUDA legacy default stream) to declare ordering without a real kernel
stream:

```python
cuda.memcpy(dst=staging_ptr, src=host_buf, count=nbytes, kind=1)  # H2D, synchronous
exporter.export(GpuFrame(ptr=staging_ptr, size=nbytes, producer_stream=0))
```

#### Enforcement

| Mode | Behaviour |
|------|-----------|
| Default (`CUDALINK_REQUIRE_SOURCE_SYNC=0`) | `logger.warning` once per exporter instance |
| Strict (`CUDALINK_REQUIRE_SOURCE_SYNC=1`) | `ValueError` raised immediately |

Set `require_source_sync=True` in `ExportPolicy` or `CUDALINK_REQUIRE_SOURCE_SYNC=1` to enforce
ordering at call sites during development.

#### Export-Sync Default and Coexistence Safety

**Python `Exporter` API:** `export_frame()` defaults to **async** (`CUDALINK_EXPORT_SYNC`
unset or `0`). The CUDA IPC event provides correct cross-process GPU ordering; coexistence
safety relies on explicit per-engine streams + producer-stream ordering, not blocking export.

**TD Sender (v1.10.1+):** defaults to **blocking** (`CUDALINK_EXPORT_SYNC` unset → `1`).
The TD source is a `CUDAMemory` block. TD gives a new block per `top.cudaMemory()` call,
and the block lives only as long as the Python object (probe in TD 2025.33230: the
address of a dropped object goes to the next `cudaMemory()` call in the same cook).

**Correction in 2.2.0.** Before 2.2.0 the Sender kept only `int(cm.ptr)` and dropped the
object, so the block was released before the copy was queued, in blocking mode too. The
text of 1.10.1 gave the cause of the CUDA 719 as a cook-scoped texture that TD reclaims at
the end of the cook. That is not what the probe shows. From 2.2.0 the Sender holds the
object until the copy has read the block:

- With blocking export, for the whole `export()` call.
- With `CUDALINK_EXPORT_SYNC=0`, until `Exporter.slot_copy_done(slot)` reports that the
  copy of that slot has completed. The cap is one held block per ring slot; at the cap the
  Sender calls `Exporter.drain()`.

Blocking stays the default. Async export with the TD Sender is opt-in and is not yet
validated with a loaded consumer: the control run for the CUDA 719 is still open.

**Fault recovery (2.2.0).** `export()` only reads a latched CUDA error, so one error made
each later export fail. After a failed export, or a failed copy check, the Sender calls
`Exporter.recover()`. That call consumes the latched error, waits for the IPC stream and
returns the code that is latched after the wait; `0` proves that each queued copy has
completed. With another code the Sender publishes no frames and tries again one time per
second. It stops for a code that CUDA documents as permanent (700, 702, 710, 714 to 719),
and after 3 failed attempts it opens a new stream, one time for each fault. A held block
is released only after a stream wait that succeeded. With no such proof the blocks are
kept for the life of the TD process. `Exporter.close()` consumes a latched error after a
close that skipped the GPU cleanup, so the next `Exporter` on the thread does not get it.
A producer of its own that exports with `export_sync=False` can use the same three
methods (`slot_copy_done`, `drain`, `recover`) to keep its source buffer alive.

**Critical distinction — ordering vs. lifetime:**

- `record_source_sync` / `producer_stream` / `_arm_same_stream_ordering` are *pre-copy
  ordering* primitives: ensure the source is fully written before the copy starts.
  They do **not** guarantee the source outlives the queued read.
- `CUDALINK_EXPORT_SYNC=1` is the **source-lifetime guard**: CPU-blocks until the D2D
  finishes, so the source is provably safe to release when `export()` returns.

Three distinct stream hazards are each addressed by the correct mechanism:

- **Receiver teardown TDR** (fixed v1.4.1) — eliminated by dedicated, persistent per-engine
  streams (the former `CUDALINK_TD_PERSIST_STREAM=1`, no longer a switch). No sender-side sync needed.
- **Producer-side cross-stream race** (fixed v1.9.0) — eliminated by `record_source_sync` /
  `require_source_sync` (see above). These ordering primitives guarantee the source is fully
  written before the copy *starts* — they do not keep the source alive past the queued D2D read.
- **TD Sender source-buffer lifetime race** (CUDA 719; blocking default since v1.10.1, owner
  held since v2.2.0) — the source block lives as long as TD's `CUDAMemory` object, and the
  Sender dropped that object before the copy. v1.10.1 made the TD Sender block by default
  (post-copy `stream_synchronize`). v2.2.0 holds the object until the copy has read the
  block, in both modes (see above).

See `docs/PROFILING.md §8 EXPORT_SYNC defaults` for the full hazard analysis and timeline.

---

### No Fallback Without IPC Events

The senders of cuda-link always make one IPC event per slot. If CUDA cannot make one, the open fails
and no stream starts. If a receiver cannot open the event of a slot, it does not connect, and it
reads no frame.

A CPU sync in the consumer cannot replace the event. `torch.cuda.synchronize()` and
`cudaDeviceSynchronize()` wait only for the GPU work of the process that calls them, not for the copy
that the producer has queued. A consumer that relies on them can read a frame that is not complete.

The Python `Importer` and the `.tox` Receiver also accept a slot without an event handle (64 zero
bytes), for a sender of your own. The C++ In TOP does not. Such a sender must wait for its copy
before it publishes `write_idx`, for each frame:

```python
cuda.stream_synchronize(ipc_stream)  # the copy into the slot is complete
# only now publish write_idx
```

---

### CUDA Graphs (v1.10.0+)

In the Python `Exporter` (always, since 2.0.0; `ExportPolicy(use_graphs=False)` turns it off in code),
the per-frame export path captures a CUDA graph once and replays
it on every subsequent frame.  The graph folds `stream_wait_event` + `cudaMemcpyAsync` +
`cudaEventRecord` into a **single WDDM submission** (`cudaGraphLaunch`) instead of three separate
kernel dispatches.

**Effect**: 3 WDDM submissions/frame → 1.  Measured gain at 1080p uint8 standalone:
−4.0 µs p50 (22%) from 17.9 µs (async, no graphs) to 13.9 µs (async+graphs).  See
[docs/BENCHMARKS.md](BENCHMARKS.md) for the full 2×2 matrix.

Graph replay is transparent: on the first frame after a geometry or dtype change the graph is
automatically re-captured, then replayed for subsequent frames.  Auto-fallback to
`cudaMemcpyAsync` occurs on capture or launch failure.

---

### R1: torch GPU-side wait opt-in (v1.11.0)

When `CUDALINK_TORCH_GPU_WAIT=1`, the torch consumer path replaces the host-side
`cudaEventQuery` spin/sleep wait (or the native wait backend) on the IPC producer event with a
GPU-resident dependency edge via `cudaStreamWaitEvent` on the consumer stream.  This eliminates the CPU round-trip that WDDM
batches into a multi-hundred-microsecond stall.

```text
Default (CUDALINK_TORCH_GPU_WAIT=0):
  cudaEventQuery(ipc_event[slot]) spin, then sleep   <- CPU waits for GPU signal, ~50-200 us WDDM-batched
  (or the R5 native wait backend when it is active)

R1 GPU-side wait (CUDALINK_TORCH_GPU_WAIT=1):
  cudaStreamWaitEvent(consumer_stream, ipc_event[slot])  <- GPU dependency, ~0.5-2 us CPU overhead
  <tensor copy enqueued after the event on consumer_stream>
```

Gain: ~50–200 µs/frame depending on WDDM batch timing; safe alongside CUDA Graphs.

**Adaptive latch** (`CUDALINK_TORCH_GPU_WAIT_ADAPTIVE=1`): counts the event waits that slept and
permanently enables GPU-side wait when that count reaches ceil(window × pct / 100) inside a
tumbling window (`CUDALINK_GPU_WAIT_ADAPTIVE_WINDOW`, `CUDALINK_GPU_WAIT_ADAPTIVE_SLEEP_PCT`) —
no manual `CUDALINK_TORCH_GPU_WAIT=1` required.  One-way: once latched it stays enabled for the
session lifetime.

> **Scope**: torch frame path only (`get_frame()` → `torch.Tensor`).  CuPy and numpy paths are
> unaffected.

---

### R2: Win32 Named-Event Doorbell (v1.11.0)

Consumer-idle signaling primitive. Since 2.0.0 the producer signals it by default
and a Python consumer waits on it by default (no environment variable since 2.0.0; code can
pass `doorbell=False` in a policy; the consumer waits in 1 ms slices).  Replaces the consumer's poll-sleep idle loop with a blocking `WaitForSingleObject`
call on a Win32 auto-reset named event, eliminating busy-wait CPU usage between frames.

**Flow**:

```text
Producer (after advancing write_idx):
  SetEvent(doorbell_handle)                      <- ~0.02-0.10 ms, cook-thread safe, no FPS dip

Consumer (idle -- get_frame() returned NO_FRAME):
  importer.wait_for_doorbell(timeout_ms=2000)    <- blocks on WaitForSingleObject, wakes on SetEvent
```

**Lost-wakeup guard**: before blocking, `wait_for_doorbell` re-checks `write_idx`.  If the
producer advanced `write_idx` between the `get_frame()` poll and the `WaitForSingleObject` call,
the function returns immediately — preventing a stall of up to `timeout_ms`.

**Measured gains** (TD Sender → Python subprocess, 60 FPS):

- CPU: ~3-4% → ~0.3-1%
- Notify latency p95: ~10× tighter (0.02–0.10 ms vs 0.04–1.80 ms poll baseline)
- Teardown: IPC handles close in ~0.6 ms (no 2 s hang, no orphaned handles)

**Scope and limitations**:

- Windows-only (`CreateEventW` / `WaitForSingleObject`).
- One `SetEvent` releases exactly one waiter. A second consumer of the same event can take the
  signal; the wait polls `write_idx` after each 1 ms slice, so a taken signal costs one slice.
- `TDReceiver.py` (in-TD COMP on the cook thread) waits up to `Framewaitms` (default 3 ms,
  range 0-8, 0 = off) on the doorbell in 1 ms slices when no new frame is ready, then repeats
  the frame.

---

## Lifecycle

### Phase 1: Initialization

**Producer**:

1. Allocate N GPU buffers (`cuda.malloc()`)
2. Create IPC handles for each buffer (`cuda.ipc_get_mem_handle()`)
3. Create IPC events for each slot (`cuda.create_ipc_event()`)
4. Create SharedMemory (size = 48 + N*160)
5. Write magic, num_slots=N, sender_pid, write_idx=0 and all handles to SharedMemory, then commit version

**Consumer**:

1. Open SharedMemory (retry with backoff if not ready)
2. Read magic, num_slots, sender_pid and version from the header; refuse a v0.5 magic or a `sender_pid` equal to its own process id
3. Wait for the next attempt when the segment is not ready or is stale: the version is 0, the shutdown flag is set, the sender's process has ended, the metadata is missing or its `data_size` is not one frame, or a memory handle is all zeros
4. For each slot:
   - Read IPC memory handle (64 bytes)
   - Open handle with `cuda.ipc_open_mem_handle()` → GPU pointer
   - Read IPC event handle (64 bytes)
   - Open event with `cuda.ipc_open_event_handle()` → event
5. Create zero-copy tensor views (if torch available)

**Note on pixel format compatibility.** These results come from a full matrix probe on TD 2025.33230 (2026-10-19). Each of the 22 Noise TOP `format` menu entries was a source, at 1280×720 with values roughly −0.24 to 1.24. Each source was tried with default `cudaMemory()` and with `cudaMemory(pixelFormat=<each of the 22 names>)`, 506 calls in all. Every buffer that came back was copied D2H and compared with `numpyArray()`.

| Category | Formats | `cudaMemory()` behaviour |
|---|---|---|
| **Supported** (no conversion) | 8/16-bit fixed and 32-bit float in RGBA/RG/Mono/A/Mono+Alpha variants (14 formats) | Returns a `uint8` / `uint16` / `float32` buffer that matches `numpyArray()` exactly. Row order is the same, with no vertical flip. 8-bit RGBA is the exception: it comes back **BGRA** (see below). |
| **Rejected: float16** | All 5 float16 variants (RGBA/RG/Mono/A/Mono+Alpha) | `tdError: Texture is invalid pixel format to be shared with CUDA.` The Sender avoids it by requesting the matching `*32float` target (see "Float16 sources are converted" below). |
| **Rejected: packed** | 10-bit RGB / 2-bit Alpha fixed; 11-bit float (RGB) | `Source TOP has unsupported pixel format.` They are also refused as `pixelFormat=` targets ("no native dtype"). Same skip + yellow-tint policy. |

On TD 2025.32820 (2026-05-10 probe), the 11-bit float format did not raise an error. It returned `dataType=uint8, numComps=4`, which is the raw bytes of the packed 32-bit word, not the 11:11:10 floats. The Sender still treats it as unsupported.

**The `pixelFormat` kwarg (format conversion).** `cudaMemory(pixelFormat=<menu name>)` takes the same string `.pixelFormatName` returns. The live docstring documents it, but the bundled offline docs do not. TD converts on the GPU before sharing. In the matrix it behaved as follows:

- **Every supported source converts to every one of the 14 supported targets.** Each converted channel matched `numpyArray()` within the target's quantization: exact for `float32`, ≤ 2e-5 for 16-bit fixed, ≤ 4e-3 for 8-bit fixed. Fixed targets clamp to [0, 1], and float targets keep out-of-range values.
- Narrowing follows the layout. Mono widens to RGB = R and A = 1. A widens to RGB = 0 and A = A. Mono+Alpha maps to R and A.
- **Float16 sources convert too, and it is the only way to share them.** `pixelFormat='rgba32float'` (or `mono32float`, `rg32float`, `a32float`, `monoalpha32float`) returns `float32` that matches `numpyArray()` bit-exactly and keeps the full range, so it is lossless. `pixelFormat='rgba16fixed'` keeps 8 bytes per pixel but clamps to [0, 1]. Requesting a float16 target, including the source's own format, raises the same "invalid pixel format" error.

**`cm.size` can be the allocation, not the payload.** Every buffer in the matrix reported `size = 14,745,600`, i.e. W×H×16, whatever the source or target format. The probe's TOP started as `rgba32float` (16 B/px), and TD keeps the larger CUDA allocation after a dtype shrink. So this shows that `cm.size` lags on a shrink. It does not show that `cm.size` is always W×H×16. The bytes past `shape` (H×W×numComps×itemsize) hold stale data, 11 MB of non-zero bytes in the 8-bit RGBA case. Size host buffers by `cm.size`, or copy only the `shape` byte count. Copying `cm.size` bytes into a buffer sized from `shape` overruns it. A first version of this probe did exactly that and crashed TouchDesigner. The Sender already handles this in `export_frame`. It resolves the dtype from `pixelFormatName` before it trusts `cm.size`. It also copies only `Exporter.data_size` bytes, the front region of a stale allocation.

**8-bit RGBA is BGRA.** For an `rgba8fixed` source with default `cudaMemory()`, and for any source converted with `pixelFormat='rgba8fixed'`, the four channels come back in **B, G, R, A** order. 16-bit and 32-bit RGBA come back in R, G, B, A order. The Sender sets `FLAGS_BGRA` (bit 2) in the SHM header for `rgba8fixed` sources, on both the init and reopen paths, so Python consumers can tell BGRA bytes from RGBA. A TD→TD round trip is unaffected.

`RealTOPHandle.cuda_memory(stream, pixel_format)` forwards `pixelFormat`; TDSender uses it for float16 sources (see "Float16 sources are converted" below).

The Sender extension (`_is_unsupported_format`) detects all seven problematic formats (five float16, 10-bit, 11-bit) by substring match on the pixel-format string. On detection each bad frame:

1. Calls `set_warning_status(msg)` (sets `parent().color` to amber-yellow — visible on the COMP node body, idempotent).

The frame is skipped, and `clear_status()` is called as soon as the upstream format is corrected (restoring the original COMP color). Engine-fatal errors (init failure, IPC handle failure, GPU alloc failure) instead call `set_error_status(msg)`, which tints the COMP red and emits a red `addScriptError` badge. Supported formats: `uint8`, `uint16` (fixed), `float32` in R/RG/RGBA/A channel configurations.

**Float16 sources are converted, not rejected.** When `pixelFormatName` is one of the five float16 names (`rgba16float`, `rg16float`, `mono16float`, `a16float`, `monoalpha16float`), the Sender calls `cudaMemory(pixelFormat=<matching *32float name>)` on every frame. TD converts the texture on the GPU before sharing it, and the result matches `numpyArray()` bit-exactly with the full range kept (pixel-format matrix probe, TD 2025.33230). The published spec is `float32` with `FLAGS_FLOAT16_SOURCE` set. A Python receiver sees an ordinary float32 stream. The C++ In TOP and the `.tox` Receiver make a 16-bit float texture again ([ADR-0020](adr/0020-float16-source-flag.md)). Switching the upstream TOP between float16 and float32 changes the flag, so it reopens the Exporter. Measured cost (1280×720 RGBA, TD 2025.33230, 55 forced-cook samples each): `cudaMemory()` takes a median 0.89 ms with conversion against 0.86 ms for a native `rgba32float` source, while a `numpyArray()` CPU readback of the same TOP takes 3.4 ms. The conversion therefore stays on the GPU and adds no measurable CPU-side time; the remaining cost is twice the bytes of a float16 frame (14.7 MB vs 7.4 MB at 720p) in the D2D copy and on the receiver. These are CPU wall-clock timings of the call, so GPU-side work queued asynchronously is not included. A float16 source with an unmapped name (e.g. `useinput`) still takes the skip + yellow-tint path above.

**Float16 streams into the `.tox` Receiver are converted too.** `copyCUDAMemory()` takes `uint8`, `uint16` and `float32` only (2025.32820 and 2025.33550), and the C++ Out TOP and Python senders can send float16. The Receiver converts each such frame to float32 on the GPU with `CUDARuntimeAPI.float16_to_float32()`. The kernel is PTX text in `cuda_ipc_wrapper.py` that the NVIDIA driver compiles at the connect, so it needs no CUDA Toolkit and no CuPy. There is no CPU path: without GPU memory for it, the connect fails and is tried again.

> **Why tint-only (empirically confirmed):** TD has no anytime-yellow-badge API — `addScriptWarning` does not exist; `addWarning` raises `tdError: Cannot set warning outside of cook` when called from `onFrameEnd` (a post-cook lifecycle callback, confirmed via `verification/results/probe_addwarning_*`); `addScriptError` is always red. A child Script TOP's `onCook` IS a valid cook context where `addWarning` succeeds, but TD does not propagate the child warning to the parent COMP boundary tile — neither via `comp.warnings()` nor as a visual badge (confirmed via `verification/results/probe_cook_context_*`). The COMP body tint is therefore the only COMP-local warning surface available.

### Phase 2: Steady State (Per-Frame)

**Producer** (~2-5µs IPC overhead, plus GPU D2D copy):

```text
get TOP's cudaMemory() → src_ptr
slot = write_idx % NUM_SLOTS
cudaMemcpy D2D (src_ptr → gpu_buffer[slot])  ← GPU work, scales with frame size
cudaEventRecord(ipc_event[slot])             ← ~0.5-2µs
write_idx += 1
shm.buf[16:20] = struct.pack("<I", write_idx) ← ~0.5µs
```

**Consumer** (~1-3µs overhead):

```text
write_idx = struct.unpack("<I", shm.buf[16:20])  ← ~0.5µs
read_slot = (write_idx - 1) % NUM_SLOTS
cudaStreamWaitEvent(ipc_event[read_slot])       ← ~0.5-2µs (GPU-side)
return tensors[read_slot]                        ← Zero-copy, 0µs
```

**Total IPC primitive overhead**: ~3-8µs per frame (producer + consumer). Full `export_frame()` with EXPORT_SYNC=1 (TD Sender default, v1.10.1+; Python `Exporter` defaults to async) includes GPU D2D completion: p50 24 µs (512×512) → 106 µs (1080p) → 357 µs (4K) float32 RGBA on RTX 4090 / PCIe 4.0. Python `Exporter` async+graphs p50: 13.9 µs (1080p uint8). See [docs/BENCHMARKS.md](BENCHMARKS.md) for the full breakdown.

### Phase 3: Re-initialization

**Trigger**: Producer detects resolution change (e.g., TOP resolution changed).

**Producer**:

1. Free old GPU buffers
2. Re-allocate with new size
3. Create new IPC handles
4. Increment version in SharedMemory (e.g., 1 → 2)
5. Write new handles

**Consumer**:

1. Detect version change: `new_version != stored_version`
2. Close old IPC handles
3. Re-read num_slots (may have changed)
4. Open new IPC handles
5. Re-create tensor views
6. Update stored_version

**Performance**: Re-initialization takes ~50-100μs (one-time cost), does NOT disrupt frame flow.

**The TouchDesigner senders do not wait at a resize.** The C++ Out
TOP's `reallocate()` makes a new slot ring and publishes it. The old ring must stay allocated for
100 ms more (`kIpcCloseGracePeriodMs`), so that receivers can drop their IPC mappings. The Out TOP
does not sleep for that time: it puts the old ring in a queue (`cpp_top/src/core/retire_queue.h`),
and a later cook frees it. A second resize inside the 100 ms skips the cook, so at most two old
rings exist at one time. Only the destructor waits, because no cook comes after it. Before this
queue, a live resolution/format change stalled TD's entire render pipeline for ~100–140 ms (measured
2026-07-06 at 1080p→4K).

The `.tox` Sender follows the same rules in Python. It closes its `Exporter` with
`close(wait=False)`, which puts the old ring in a list of the process, and opens a new one in the
same cook. `free_retired_rings()` frees the due rings at each frame start. While the old ring of
its name waits, the Sender starts no new one: at a second size change it skips the cook, and after
`Active` Off and On it starts up to 100 ms later. A delete of the COMP and the exit of TD wait.
TD calls no frame start while the timeline is paused, so an old ring stays until it plays again.
A standalone Python producer that calls `Exporter.close()` waits for the 100 ms, as before.

What stays is `cudaMalloc`/`cudaFree`: both perform an implicit **device-wide synchronization**. In
TouchDesigner a resize to 4K RGBA8 took about 7 ms (`reallocate: complete, elapsed=...`) and the
later free less than 1 ms (`retired rings freed: ...`), on an RTX 4090, 2026-12-26. The modern fix — stream-ordered pools (`cudaMemPoolCreate` + shareable Win32 handles

- `cudaMemPoolExportPointer`) — is incompatible with the 64-byte `cudaIpcMemHandle_t` wire
protocol: adopting it is a protocol revision, not a tweak. Accepted as-is; revisit only if
users report resize hitches in practice.

### Phase 4: Shutdown

**Producer**:

1. Set `shm.buf[shutdown_offset] = 1`
2. Close SharedMemory (but don't unlink - consumer may still need it)
3. After 100 ms: destroy the IPC events and free the GPU buffers

**Consumer**:

1. Detect shutdown flag: `shm.buf[shutdown_offset] == 1`
2. Close IPC handles
3. Close SharedMemory
4. Clean up resources

---

## Error Handling

### Producer Crashes Mid-Frame

**Scenario**: TD crashes after `cudaMemcpy` but before `cudaEventRecord`.

**Impact**: On the default CPU-side wait paths, the consumer waits until
`ImportSpec.timeout_ms` (5 seconds by default), sees that the producer's process
ended, and returns `ImportOutcome.SHUTDOWN` (see "Producer Crashes" below).

A producer that hangs but still runs gives `ImportOutcome.TIMEOUT` instead. The
timed-out frame is not consumed: the next `get_frame*()` call sees it pending again, but only
re-checks its event once instead of blocking for another `timeout_ms`. It returns
`ImportOutcome.NEW_FRAME` if the event has fired by then, otherwise
`ImportOutcome.NO_FRAME`, until the event fires or a newer frame is published
(which gets a full wait of its own).

**Mitigation**: Handle `ImportOutcome.TIMEOUT` and inspect the producer's logs.
The opt-in torch GPU-side wait (`CUDALINK_TORCH_GPU_WAIT=1`, or an explicit
consumer stream) and the CuPy path enqueue the event wait on the GPU instead;
those paths intentionally do not report `TIMEOUT`, so a hung producer can
stall the consumer stream. Exception: if a ring slot carries no IPC event at
all, both GPU-side paths fall back to the CPU wait so the read stays ordered —
in that case `TIMEOUT` is still reachable.

`TIMEOUT` means the event stayed "not ready". A hard `cudaEventQuery` error (for
example a sticky fault in the consumer's context) raises `RuntimeError` instead,
on both the native waiter (status `CUDA_ERROR`, 5) and the pure-Python wait path.

### Producer Crashes

**Scenario**: The producer's process ends without `close()`: a crash, or an end in Task Manager.

**Impact**: Nobody sets the shutdown flag. The SHM segment and the doorbell event stay for as long
as one consumer holds them, with a `write_idx` that no longer changes. That state looks the same
as a paused producer.

**Detection**: Each receiver (`Importer`, `.tox` Receiver, C++ In TOP) opens a handle to the
process that the header names in `sender_pid`, when it opens the slot handles. When no new frame is there, it
asks the handle whether the process ended (`WaitForSingleObject` with a timeout of 0). Windows
does not give the process id to another process while the handle is open, so the answer is exact.
Before a receiver reports the crash, it reads the segment once more: the producer may have written
a last frame or the shutdown flag just before its exit.

**Result**: The receiver releases its handles and waits for the next producer. The `Importer`
returns `ImportOutcome.SHUTDOWN` and logs a warning that names the crash; with
`reconnect_enabled=False` it closes. While another process holds the dead segment, no receiver
connects to it.

**Limits**: A producer that this process may not open, for example one that runs as administrator,
is not watched. The receiver then waits without an end, as it did before 2.4.0. After a restart of the
receiver, the check can no longer tell a dead producer from a new process with the same id.

### Consumer Crashes

**Scenario**: Python process terminates without calling `cleanup()`.

**Impact**: IPC handles remain open, GPU memory not released by consumer.

**Mitigation**: OS cleans up IPC handles automatically on process exit. Producer can detect stale consumer via SharedMemory timestamps (future enhancement).

### Version Mismatch

**Scenario**: Consumer opens handles for version 1, producer re-initializes to version 2.

**Impact**: Consumer reads from stale GPU buffers.

**Detection**: Consumer checks `shm.buf[8:16]` (version) every frame. If changed, triggers re-initialization.

### SharedMemory Corruption

**Scenario**: Manual editing or concurrent access corrupts SharedMemory.

**Impact**: Undefined behavior, likely crashes.

**Prevention**: Use dedicated `Ipcmemname` per exporter instance, avoid manual access.

### Cross-Process Error Attribution

**Important**: `cudaPeekAtLastError` / `cudaGetLastError` only inspect the CUDA context of the **calling process**. A GPU memory fault or async kernel error in the **producer** process will **not** propagate to the consumer process via the IPC event mechanism.

**What the consumer observes**: a delayed or absent IPC event (timeout in `_wait_for_slot`), not a CUDA error code.

**Where the error surfaces**: the producer's own per-frame sticky-error check (`check_sticky_error`, controlled by `CUDALINK_STICKY_ERROR_CHECK`, default ON) will catch the fault on the next producer frame and raise there.

**Debugging guideline**: when the consumer reports a timeout or stall, check the **producer process logs first** — the root fault is almost always on the producer side.

---

## Security / trust model

- **Any local process can attach.** The named SharedMemory segment and the CUDA IPC handles
  in it are open to every process on the machine that knows the segment name. There is no
  authentication.
- **The receiver checks structure, not allocation size.** It validates the header (magic,
  `num_slots`, metadata) before it opens any handle. No CUDA API reports the true size of
  the allocation behind an imported IPC pointer, so the receiver must trust the sender's
  declared width, height and format. A sender that over-declares them can cause an
  out-of-bounds device read in the copy.
- **Rule:** point a receiver's segment name only at producers you trust.

---

## Performance Characteristics

### Overhead Breakdown (1080p RGBA float32, 3 slots)

| Operation | Time | Location | Blocking |
|-----------|------|----------|----------|
| `cudaMemcpy D2D` | 60-80μs | Producer | GPU-async |
| `cudaEventRecord` | 0.5-2μs | Producer | CPU-non-blocking |
| `write_idx update` | 0.5μs | Producer | CPU |
| `read write_idx` | 0.5μs | Consumer | CPU |
| `cudaStreamWaitEvent` | 0.5-2μs | Consumer | GPU-async |
| **Total CPU overhead** | **~3-8μs** | Both | - |

### Measured Benchmarks

RTX 4090 / PCIe 4.0 x16 / Windows 11 / driver 596.36. Full tables and per-resolution breakdowns: **[docs/BENCHMARKS.md](BENCHMARKS.md)**.

**`export_frame()` standalone p50 (isolated — no consumer process, EXPORT_SYNC=1):** 24 µs (512×512) → 106 µs (1080p f32) → 357 µs (4K f32).
**Python `Exporter` async+graphs (default):** 13.9 µs p50 at 1080p uint8 (−31.3 µs / −69% vs 45.2 µs blocking baseline). CUDA graphs collapse 3 WDDM submissions/frame to 1. See [docs/BENCHMARKS.md](BENCHMARKS.md) for the full 2×2 async/sync × graphs/no-graphs matrix.

**IPC roundtrip p50 (two separate processes, graphs=off):** export 662–1483 µs; `get_frame_numpy()` 0.38–5.03 ms; IPC notify ~136–286 µs (resolution-independent signaling latency).

### Throughput Limits

**Theoretical max FPS** (ignoring application logic; isolated export, EXPORT_SYNC=1):

```text
FPS_max = 1 / export_frame_p50
        = 1 / 106 us   (1080p f32)  ~= 9,400 FPS
        = 1 / 357 us   (4K f32)     ~= 2,800 FPS
```

**Practical limit** (with 60 FPS TD cook + 16ms AI model inference):

```text
FPS_actual = min(TD_FPS, 1 / inference_time)
           = min(60, 1 / 0.016)
           = 60 FPS
```

**Latency** (producer write -> consumer read, bench_sweep + bench_d2h_streams, 1080p f32):

```text
Latency ~= IPC_notify + D2H_copy
        ~= 136 us + 1,320 us
        ~= 1.5 ms
```

This latency is **imperceptible** for real-time applications.

---

## Comparison: CUDA IPC vs CPU SharedMemory

CUDA IPC zero-copies GPU memory across processes; CPU SharedMemory adds two memcpys (GPU->CPU on the producer, CPU->GPU on the consumer). Numerical impact at typical resolutions:

**1920x1080 float32 RGBA (31.6 MB/frame):**

| Metric | CPU SharedMemory | CUDA-Link | Speed-up |
|--------|------------------|-----------|----------|
| Producer write | 2.60 ms | 117 us (bench_graphs) / 1483 us (bench_sweep) | 1.8x – 22.2x |
| Consumer read (D2H) | 2.48 ms | 1.32 ms (bench_d2h_streams) / ~5.0 ms (bench_sweep) | 0.5x – 1.9x |
| End-to-end | 5.37 ms | ~1.5 ms (IPC notify 136 us + D2H 1.32 ms) | ~3.6x |

**512x512 float32 RGBA (4 MB/frame):**

| Metric | CPU SharedMemory | CUDA-Link | Speed-up |
|--------|------------------|-----------|----------|
| Producer write | 361 us | 22 us (bench_graphs) | 16.4x |
| Consumer read (D2H) | 350 us | 0.18 ms (bench_d2h_streams) | 1.9x |
| End-to-end | 1.02 ms | ~0.35 ms (IPC notify 172 us + D2H 0.18 ms) | ~2.9x |

**Methodology notes:**

- CPU SharedMemory numbers are from prior measurements on an unspecified earlier RTX-class system, PCIe 4.0. CUDA-Link numbers are from RTX 4090 / driver 596.36 / PCIe 4.0 x16. PCIe generation matches; D2H bandwidth comparison is meaningful. Producer-side write is GPU-independent (CPU->SHM is CPU-bound).
- `bench_graphs` measures pure isolated `export_frame()` (single producer, no consumer). `bench_sweep` measures `export_frame()` under concurrent consumer load — cross-process WDDM contention inflates the wall-clock sample. Use the bench_graphs figure for "what does CUDA-Link cost in the integrated path"; use the bench_sweep figure for "what does the spawn-process Python-only roundtrip look like."
- For zero-copy GPU consumers (`get_frame()` -> torch tensor, `get_frame_cupy()`), the read column collapses to <5 us and the gap widens further. The D2H comparison only applies when the consumer needs CPU data.

**Architectural differences:**

| Property | CUDA-Link | CPU SharedMemory |
|---|---|---|
| Memory copies | 0 (GPU D2D only) | 2 (GPU->CPU, CPU->GPU) |
| Sync primitive cost | 3-8 us | N/A |
| Platform support | Windows only | Cross-platform |
| Zero-copy read mode | `get_frame()` / `get_frame_cupy()` | not available |

**TouchOUT / Spout**: not measured. The original project README referenced TD-side loggers for these baselines but no scripts were ever committed. A comparison would require building those loggers from scratch against a live TD instance.

**TD->Python note**: When a live TouchDesigner sender is the producer, `cudaIpcOpenMemHandle` requires TD's CUDA runtime instance. Loading a second CUDA runtime (e.g. `cudart64_12.dll`) in TD's process causes error 400 — see `td_exporter/CUDAIPCWrapper.py` `_load_cuda_runtime()` for details.

**Conclusion**: CUDA-Link is 2x – 3.4x faster end-to-end than CPU SharedMemory at typical resolutions and 4x – 19x faster on the producer side. Use CPU SharedMemory for cross-platform or non-CUDA workflows.

---

## Architectural Decisions

### Why Legacy IPC Over VMM API

> This decision is recorded canonically in
> [`docs/adr/0004-legacy-cuda-ipc-over-vmm.md`](adr/0004-legacy-cuda-ipc-over-vmm.md).
> The summary below is retained for inline reference.

This project uses CUDA Runtime API IPC (`cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle`)
rather than the Driver API Virtual Memory Management (VMM) approach
(`cuMemCreate` / `cuMemExportToShareableHandle`).

**Rationale**: We share **linear memory** (`cudaMalloc`), not **textures** (`cudaArray`).
TouchDesigner's `top_op.cudaMemory()` returns linearized pixel data. The VMM API's
advantages — texture layout preservation, SECURITY_ATTRIBUTES, virtual address
manipulation — solve problems this project does not have.

| Factor | Legacy IPC (Chosen) | VMM API (Rejected) |
|--------|--------------------|--------------------|
| Code complexity | ~600 lines | ~1,500+ lines |
| Allocation | 1 step (`cudaMalloc`) | 4 steps (create + reserve + map + access) |
| API level | Runtime API (automatic context) | Driver API (manual context) |
| Performance | ~3-8μs IPC overhead | Same for linear D2D |
| TD compatibility | Proven | Unvalidated |

**Validation**: The IPC roundtrip sweep confirms legacy IPC works on Windows WDDM with CUDA 12.x. CuPy and dora-rs also use this approach.

**When VMM would be needed**: If sharing `cudaArray` objects directly (opaque
texture memory with swizzled layout) without linearization.

See [`docs/adr/0004-legacy-cuda-ipc-over-vmm.md`](adr/0004-legacy-cuda-ipc-over-vmm.md) for
the full decision record, including the rejected VMM alternative and the one condition that
would reopen the decision. The VMM path has never been probed or built.
`scripts/probe/driver_api_ipc_probe.py` is not a VMM probe: it tests legacy IPC handles
allocated after `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent` (primary context).

---

## Recent Optimizations (v1.10.x)

### Pipelined Device-to-Host Copy (P5, v1.10.0)

`CUDALINK_D2H_PIPELINED=1` (default off) enables a double-buffer pipeline that enqueues the
**next** D2H copy asynchronously while the consumer processes the **current** frame.  The copy
for frame *N+1* overlaps with consumer CPU work on frame *N*, hiding transfer latency.

- First `get_frame_numpy()` returns `ImportOutcome.NO_FRAME` (priming).
- Steady-state adds +1 frame of latency; the gain is `≈ d2h_copy_time` when
  `consumer_work > d2h_copy_time` (1080p break-even ~0.38 ms; 4K ~1.3 ms).
- On teardown and reconnect, the pipeline drains the in-flight copy (`NumpyBuffers.drain()`)
  and re-primes — the first frame after `RECONNECTING` always returns `NO_FRAME`, matching
  fresh-session behavior (v1.10.3).

### Windowed Telemetry (v1.10.3)

Both the TD Sender's `export=… µs avg` and the TD Receiver's `copy=… µs avg` summary lines
now report a **windowed (~150-frame) average** rather than a lifetime cumulative mean.  This
is implemented via `ReportWindow.add_sample()` / `avg_and_reset()` in `_profile.py`
(`FrameProfile.py` in TD), shared by both engines.

The windowed figure reflects current-session performance rather than converging monotonically
from first-frame startup; it resets each time the format changes.

### Hot-Path Allocation Reduction (P8, v1.10.2)

`get_frame()` (`_TorchBackend`) and `get_frame_cupy()` (`_CupyBackend`) cache their backend
instance and update `_stream` in-place instead of constructing a new object per call.
`AcquireResult` (returned by `acquire_slot`) is now a `NamedTuple` instead of a `@dataclass`,
eliminating the per-call `__dict__` allocation on the consumer hot path.

### Receiver Idle-Cook Skip (P11, v1.10.2)

In `CUDAIPCExtension.on_frame_start()`, `TDReceiverEngine.has_new_frame()` reads the SHM
`write_idx`, `version`, and `shutdown` fields before `import_buffer.cook(force=True)`.  When the producer has not written a new frame, the
cook is skipped entirely — saving one Script-TOP cook and all its Python overhead per idle TD
frame.  Effect is zero when producer ≥ TD frame rate; significant for slow producers (e.g. 30 FPS
AI inference into a 60 FPS TD project).

### v1.11.0: R1 GPU-side wait + R2 Doorbell + R3/R4 hygiene

See the dedicated subsections in **GPU Synchronization → R1** and **GPU Synchronization → R2** above for full architecture detail.  Summary:

- **R1** (`CUDALINK_TORCH_GPU_WAIT=1`): ~50–200 µs/frame gain on torch path by replacing the host-side `cudaEventQuery` spin/sleep wait with a GPU-resident `cudaStreamWaitEvent`.  Adaptive auto-enable latch available via `CUDALINK_TORCH_GPU_WAIT_ADAPTIVE=1`.
- **R2** (always on since 2.0.0): Win32 named-event replaces poll-sleep on the consumer idle path; CPU ~3-4% → ~0.3-1%, notify latency p95 ~10× tighter.  Single-consumer, Windows-only.
- **R3**: pinned-memory f16 fallback in CuPy wait path — prevents dtype mismatch on f16 producers.

---

## Design Decisions

See `docs/adr/` for the full Architecture Decision Record index:

- **ADR-0001** — Port-adapter deepening (testable seams without real GPU)
- **ADR-0002** — Byte-identical TD mirror files
- **ADR-0003** — Library-mode bootstrap via `sys.path` injection
- **ADR-0004** — Legacy CUDA IPC over VMM driver API
- **ADR-0005** — Static typing hardening (per-file suppression policy, no category blankets)
- **ADR-0006** — Stay pure-Python (Rust `cuda-oxide`/`cudarc` evaluated and deferred; packaging conclusion superseded by ADR-0012)
- **ADR-0007** — Spout as a sidecar-launcher COMP, not an embedded transport
- **ADR-0008** — No native work on the D2H readback path
- **ADR-0009** — Accept in-process native code inside TD as a C++ Custom TOP (Proposed)
- **ADR-0010** — Park the Out TOP CUDA-Graphs path (array-source node update rejected)
- **ADR-0011** — Port CUDA Graphs to the In TOP via a keyed graph-exec cache
- **ADR-0012** — Fold the native extension into the core wheel (supersedes ADR-0006's packaging conclusion)
- **ADR-0013** — Prebuilt wheel distribution: Windows-only, cp311 native + py3-none-any fallback; end-user machines never compile
- **ADR-0014** — Project-anchored install resolution: layered lookup (explicit folder → project folder → `CUDALINK_LIB_PATH` → `sys.path`), `MIRROR_VERSION` stamp checked before import, rival install refused (amends ADR-0003)
- **ADR-0015** — SHM protocol v0.6: 32 B per-slot meta (`host_timestamp`, `producer_frame`, `stream_id`), 8-aligned `version`, `sender_pid` loop-back check; one wire break from v0.5 (Proposed)
- **ADR-0016** — Install record of the C++ TOPs system install: `cuda_link.td_plugin` writes `VERSION.txt` (version, build sha, protocol, hashes) for both installers; the `.tox` keeps its own reader, held to it by a contract test
- **ADR-0017** — Minimum TD build 2025.32820: release `.tox` and `.toe` saved in 32820, C++ DLLs built against the vendored 32820 plugin API (`OP_CommonAPIVersion` 1)
- **ADR-0018** — Same-major minimum version for the TD glue: an install of the same major at or above `MIRROR_VERSION` activates; `__td_glue_min__` refuses glue that is too old (`glue_too_old`); a frozen-glue differential test is the guarantee (amends ADR-0014)
- **ADR-0019** — Sender directory: the live senders of a Windows session share a list (`cudalink_senders_v1`); a sender claims its name there before it allocates, and the In TOP offers the names; the SHM protocol does not change
- **ADR-0020** — Float16 source flag: `FLAGS_FLOAT16_SOURCE` marks float32 data that was converted from a float16 TOP; the In TOP and the `.tox` Receiver then make a 16-bit float texture

---

## Future Enhancements

1. **Adaptive slot count**: Automatically increase slots under high load.
2. **Multi-consumer support**: Multiple Python processes reading from one producer.

---

**Last Updated**: 2026-11-23
**Version**: 2.2.0
