# TouchDesigner .tox Build Guide

Step-by-step instructions for building the `CUDAIPCLink_v2.2.0.tox` component in TouchDesigner.

> **Older releases**: retired `.tox` builds (`v1.7.2` through `v2.0.0`) are attached to their GitHub Release tags; `TOXES/RELEASES.tsv` lists the sha256 of the current release only.

**⚠️ Important**: `.tox` files are TouchDesigner's binary component format and cannot be generated from code. This guide provides manual assembly instructions.

---

## Component Structure

There are two assembly modes. Choose one:

> **Names in the shipped `.tox`**: the trees and steps below use the build names
> `CUDAIPCExporter` (extension Text DAT), `callbacks`, `parexecute` and `script_top_callbacks`.
> In the shipped `.tox` these DATs are `CUDAIPCExtension`, `execute1`, `parexec1` and
> `script1_callbacks`. Both sets work. If you use `CUDAIPCExtension` as the DAT name, set the
> Step 4 Object to `op('CUDAIPCExtension').module.CUDAIPCExtension`.

### Library mode (recommended — fewer DATs)

Requires `cuda_link` installed externally (for example, via `install_td_library.cmd`) where the
bootstrap can discover it. It first checks project-relative locations next to the `.toe` (including
a venv, a `pip install --target` folder, or a repository `src` layout), then
`CUDALINK_LIB_PATH`, and finally TouchDesigner Preferences → Python 32/64 bit Module Path. No
per-COMP path is required. The bootstrap module loads the package and registers the 16 mirror names
in `sys.modules` — so those mirror Text DATs are not needed.

```text
CUDAIPCExporter (Base COMP)
├── CUDALinkBootstrap (Text DAT)     ← NEW — must be FIRST; copy from td_exporter/CUDALinkBootstrap.py
├── TDHost            (Text DAT)     ← Copy from td_exporter/TDHost.py
├── TDConfig          (Text DAT)     ← Copy from td_exporter/TDConfig.py
├── TDPixelFormat     (Text DAT)     ← Copy from td_exporter/TDPixelFormat.py
├── TDSender          (Text DAT)     ← Copy from td_exporter/TDSender.py
├── TDReceiver        (Text DAT)     ← Copy from td_exporter/TDReceiver.py
├── CUDAIPCExporter   (Text DAT)     ← Copy from td_exporter/CUDAIPCExtension.py  (facade)
├── callbacks         (Execute DAT)  ← Copy from td_exporter/callbacks_template.py
├── parexecute        (Par Execute DAT) ← Copy from td_exporter/parexecute_callbacks.py
├── input             (In TOP)       ← User wires their source TOP here
├── ExportBuffer      (Null TOP)     ← Receives input directly; cudaMemory() reads from here
├── ImportBuffer      (Script TOP)   ← Receiver mode only; set Callbacks DAT → op('script_top_callbacks')
├── MonoAlphaFix      (Reorder TOP)  ← Between ImportBuffer and the output; see "MonoAlphaFix" below
├── warning_emitter   (Script TOP)   ← Status badge; set Callbacks DAT → op('script_top_callbacks')
├── script_top_callbacks (Text DAT)  ← Copy from td_exporter/script_top_callbacks.py (ImportBuffer + warning_emitter)
├── script_chop_callbacks (Text DAT) ← Copy from td_exporter/script_chop_callbacks.py
├── slot_meta         (Script CHOP)  ← Slot meta channels; set Callbacks DAT → op('script_chop_callbacks')
├── out_slot_meta     (Out CHOP)     ← slot_meta → out_slot_meta (COMP CHOP output)
├── LICENSE           (Text DAT)     ← Embedded MIT text + credits + trademarks (Step 7)
├── Help/HELP_DOC     (Text DAT)     ← Copy from td_exporter/HELP_DOC.md (Help page text)
└── info              (Text DAT)     ← Optional version/author info
```

### Classic / fallback mode (no install required — all mirror DATs included)

All 16 mirror Text DATs must be present. If `cuda_link` is not importable, the bootstrap
no-ops — sibling import resolution works as before, silently: with all 16 mirrors present,
the extension does not print a Textport notice or set the yellow status, since classic mode
is working as intended.

```text
CUDAIPCExporter (Base COMP)
├── CUDALinkBootstrap (Text DAT)     ← NEW — must be FIRST; copy from td_exporter/CUDALinkBootstrap.py
├── Env               (Text DAT)     ← Copy from td_exporter/Env.py  (mirror: src/cuda_link/_env.py)
├── FrameProfile      (Text DAT)     ← Copy from td_exporter/FrameProfile.py
├── CUDAIPCWrapper    (Text DAT)     ← Copy from td_exporter/CUDAIPCWrapper.py
├── CUDARuntimeTypes  (Text DAT)     ← Copy from td_exporter/CUDARuntimeTypes.py
├── CUDAGraphs        (Text DAT)     ← Copy from td_exporter/CUDAGraphs.py
├── NVMLObserver      (Text DAT)     ← Copy from td_exporter/NVMLObserver.py
├── SHMProtocol       (Text DAT)     ← Copy from td_exporter/SHMProtocol.py
├── ActivationBarrier (Text DAT)     ← Copy from td_exporter/ActivationBarrier.py
├── Doorbell          (Text DAT)     ← Copy from td_exporter/Doorbell.py
├── NVTXShim          (Text DAT)     ← Copy from td_exporter/NVTXShim.py
├── ExporterPort      (Text DAT)     ← Copy from td_exporter/ExporterPort.py
├── ImporterPort      (Text DAT)     ← Copy from td_exporter/ImporterPort.py
├── CUDAAdapters      (Text DAT)     ← Copy from td_exporter/CUDAAdapters.py
├── SenderDirectory   (Text DAT)     ← Copy from td_exporter/SenderDirectory.py
├── Exporter          (Text DAT)     ← Copy from td_exporter/Exporter.py
├── Importer          (Text DAT)     ← Copy from td_exporter/Importer.py
├── TDHost            (Text DAT)     ← Copy from td_exporter/TDHost.py
├── TDConfig          (Text DAT)     ← Copy from td_exporter/TDConfig.py
├── TDPixelFormat     (Text DAT)     ← Copy from td_exporter/TDPixelFormat.py
├── TDSender          (Text DAT)     ← Copy from td_exporter/TDSender.py
├── TDReceiver        (Text DAT)     ← Copy from td_exporter/TDReceiver.py
├── CUDAIPCExporter   (Text DAT)     ← Copy from td_exporter/CUDAIPCExtension.py  (facade)
├── callbacks         (Execute DAT)  ← Copy from td_exporter/callbacks_template.py
├── parexecute        (Par Execute DAT) ← Copy from td_exporter/parexecute_callbacks.py
├── input             (In TOP)       ← User wires their source TOP here
├── ExportBuffer      (Null TOP)     ← Receives input directly; cudaMemory() reads from here
├── ImportBuffer      (Script TOP)   ← Receiver mode only; set Callbacks DAT → op('script_top_callbacks')
├── MonoAlphaFix      (Reorder TOP)  ← Between ImportBuffer and the output; see "MonoAlphaFix" below
├── warning_emitter   (Script TOP)   ← Status badge; set Callbacks DAT → op('script_top_callbacks')
├── script_top_callbacks (Text DAT)  ← Copy from td_exporter/script_top_callbacks.py (ImportBuffer + warning_emitter)
├── script_chop_callbacks (Text DAT) ← Copy from td_exporter/script_chop_callbacks.py
├── slot_meta         (Script CHOP)  ← Slot meta channels; set Callbacks DAT → op('script_chop_callbacks')
├── out_slot_meta     (Out CHOP)     ← slot_meta → out_slot_meta (COMP CHOP output)
├── LICENSE           (Text DAT)     ← Embedded MIT text + credits + trademarks (Step 7)
├── Help/HELP_DOC     (Text DAT)     ← Copy from td_exporter/HELP_DOC.md (Help page text)
└── info              (Text DAT)     ← Optional version/author info
```

---

## Step-by-Step Assembly

### Step 1: Create Base COMP

1. In TouchDesigner, right-click in the Network Editor
2. Select **COMP → Base**
3. Rename the component to `CUDAIPCExporter`

### Step 2: Add Custom Parameters

Right-click the `CUDAIPCExporter` COMP and select **Customize Component** to open the Component Editor.

#### Create the "Settings" Parameter Page

Click the **+** button to add a new parameter page, name it `"Settings"`. The pars in the
table below go on this page. The second custom page, Info, is shared with the embedded
Semantic Version Control COMP (see [Info page](#info-page)).

#### Add Parameters

| Name | Label | Type | Default | Help Text |
|------|-------|------|---------|-----------|
| `Status` | Status | String (read-only) | `Idle` | Live status text. The extension writes it; users cannot edit it. |
| `Mode` | Mode | String (Menu) | `Sender` | Operation mode: Sender exports TD textures to Python; Receiver imports frames from Python back into TD. |
| `Ipcmemname` | IPC Memory Name | String (Menu) | `cudalink_ipc_TD>>Python` (Sender) / `cudalink_ipc_Python>>TD` (Receiver) | SharedMemory name for IPC handle transfer. Must match Python's `shm_name`. In Receiver mode, its menu lists the senders that run. |
| `Active` | Active | Toggle | `False` (0) | Enable/disable IPC export. When off, export_frame() returns immediately. |
| `Numslots` | Ring Buffer Slots | Int (Menu) | `3` | Number of ring buffer slots for pipelining. Menu: 2, 3 or 4, as in the shipped 1.14.1 and 2.0.0 `.tox` |
| `Streamid` | Stream ID | Int | `0` | Sender mode: written as `stream_id` into the slot meta of each frame. Range 0 to 2^32 − 1; a value outside it is sent as 0. The extension greys it out in Receiver mode. |
| `Framewaitms` | Frame Wait (ms) | Int | `3` | Receiver mode: on a frame start with no new frame, wait up to this time for the sender's doorbell. Range 0 to 8, clamped; 0 turns the wait off. The extension greys it out in Sender mode. |
| `Debug` | Debug | Toggle | `False` (0) | Enable verbose performance logging (prints a summary line every 150 published frames). |
| `Cudalinkheader` | (any) | Header | — | Last par of the Settings page. |

The Help Text column is a summary. The text that the `.tox` shows on Alt+hover comes from
the `PARS` table in `td_exporter/CUDAIPCExtension.py` (`par_help()`), which also makes the
"greyed out" sentence from the enable rule. To write it into the `.tox`, update the
`CUDAIPCExtension` DAT, then run `apply()` of `scripts/tox_par_help.py` on the COMP in
TouchDesigner (the file's docstring gives the commands) and check that `missing()` returns
an empty list.

**For `Ipcmemname`**: this is a `StrMenu` parameter: a text field with a menu beside it. Its menu
source is `me.ext.CUDAIPCExtension.sender_menu()`
([ADR-0019](adr/0019-sender-directory.md)). In a `.tox` older than 2.5.0 it is a plain string
parameter. To convert it, update the `CUDAIPCExtension` DAT, then run `apply()` of
`scripts/tox_sender_menu.py` on the COMP in TouchDesigner. The value, an expression, the help and
the place on the page stay. Run it before `scripts/tox_par_help.py`.

**For `Numslots` menu parameter**:

- Menu Source: **Constant**
- Menu Names: `2 3 4`
- Menu Labels: `2 Slots 3 Slots 4 Slots`

**For `Mode` menu parameter**:

- Menu Source: **Constant**
- Menu Names: `Sender Receiver`
- Menu Labels: `Sender Receiver`

**For `Streamid` parameter**: add it directly after `Numslots`, on the same page. Set
Minimum `0` and turn on Clamp Minimum. Optional: Slider Range `0`–`15`, like the C++ Out
TOP. The Sender reads it with `param_value("Streamid")`; a .tox without the parameter
sends `stream_id = 0`.

**Appearance tip**: Use Page Order to arrange parameters in a logical flow (Status → Mode → Ipcmemname → Active → Numslots → Streamid → Framewaitms → Debug →
Cudalinkheader), as in the shipped `.tox`.

#### Info page

The `Semver*` pars and `Hidebuiltin` on the Info page belong to the embedded Semantic Version
Control COMP. Two pars on that page belong to cuda-link:

| Name | Label | Type | Read Only | Notes |
|------|-------|------|-----------|-------|
| `Cudalinkheader2` | (any) | Header | — | First par of the Info page. On each init the extension sets its label to `CUDA-Link <version> (<library mode \| classic mode \| not loaded>) \| Zero-copy GPU texture sharing via CUDA IPC`. TD saves the label, but each init writes it again, so it cannot go stale. |
| `Nativetops` | C++ TOPs | String | On | Add it after `Semvertoxsavebuild`. On each init the extension writes the installed C++ TOPs from `<Documents>/Derivative/Plugins/CudaLink/VERSION.txt`: `<version> (build <sha>)` when the record has a `build` line, else `<version> (CUDA <x.y>)` or `<version>`; also `not installed`, `installed, version unknown` or `unreadable: <error>`. A version that differs adds `- differs from <.tox version>` and, 5 frames after init, tints the COMP yellow; the Status par then shows that warning instead of the per-frame text. |

A `.tox` without these pars still works: the extension skips the writes.

### Step 3: Create Text DATs

**Library mode** (with `cuda_link` installed via `install_td_library.cmd`): create the 6 DATs
in section 3a–3f only — the 16 mirror DATs (3g+) are resolved from the installed package.

**Classic/fallback mode** (no install): create ALL DATs in sections 3a–3i.

Inside the `CUDAIPCExporter` COMP, create Text DATs in the order shown below. Imports between
them resolve automatically because all Text DATs in the same COMP share a module namespace.

**Tip**: If pasting, use **Text Port** mode (Alt+T) for easier editing. Alternatively, set
**File** on the DAT page to the source path and enable **Load on Start**.

#### 3a. CUDALinkBootstrap Text DAT ← FIRST — required in both modes

1. Create a **Text DAT**, rename to `CUDALinkBootstrap`
2. Paste the entire contents of `td_exporter/CUDALinkBootstrap.py`

This DAT **must load before all other Text DATs** (TouchDesigner loads them in the order they
appear in the COMP editor). It looks for an installed `cuda_link` in this order — an explicit
folder argument (host integrations only), `<project.folder>` (`/cuda_link`, `/StreamDiffusion`,
`/src`, or the folder itself), `CUDALINK_LIB_PATH`, then the paths already visible to
TouchDesigner — and imports the first candidate of the same major at or above the
`MIRROR_VERSION` stamp at the top of the DAT (ADR-0018) (written by `scripts/sync_td_wrapper.py`; never
edit it by hand). There is no per-COMP parameter to set: install `cuda_link` next to the
`.toe` (a venv, or a `pip install --target` folder — see Step 3 Library mode above) and the
project-folder layer finds it on its own. An incompatible install is skipped without being
imported; a different `cuda_link` already loaded in the process stops resolution with a
"Restart TouchDesigner" message. If nothing resolves, it no-ops (printing the reason to the
Textport — see below) and fallback mode takes effect automatically. See ADR-0014.

> **Library mode verify**: After loading, you should see in the Textport:
> `[CUDALinkBootstrap] Library mode active — cuda_link 2.2.0 from <folder>`
>
> **Library mode unavailable**: only when none of the 16 mirror Text DATs are present as COMP
> siblings does the extension additionally print a cause-specific line, e.g.
> `[CUDAIPCExtension] cuda_link 2.2.0 not found - install it next to this .toe or set
> CUDALINK_LIB_PATH, then restart TD`, followed by the full per-layer reason (one clause per
> layer that was tried, e.g. `CUDA-Link could not be resolved -- project folder: not set;
> CUDALINK_LIB_PATH: not set; sys.path: cuda_link 1.12.1 under C:\... does not match
> the component's 2.2.0`). The short line names the specific cause — not found, wrong
> version, a rival install already loaded, or this extension's own glue import failing — and
> the COMP's Status par mirrors that same short line; the full per-layer reason is
> Textport-only. When the mirrors ARE present, none of this prints — classic mode falls
> back silently.

#### 3b. TDHost Text DAT

1. Create a **Text DAT**, rename to `TDHost`
2. Paste the entire contents of `td_exporter/TDHost.py`

This module provides the `RealTDHost` and `RealTOPHandle` adapters that isolate all `ownerComp.par.*` and `top.cudaMemory()` calls from the engine logic.

#### 3c. TDConfig Text DAT

1. Create a **Text DAT**, rename to `TDConfig`
2. Paste the entire contents of `td_exporter/TDConfig.py`

This module provides the `TDSenderConfig` frozen dataclass that centralises all `CUDALINK_*` environment-variable reads.

#### 3c-2. TDPixelFormat Text DAT

1. Create a **Text DAT**, rename to `TDPixelFormat`
2. Paste the entire contents of `td_exporter/TDPixelFormat.py`

This module holds the mapping between TouchDesigner pixel format names and the wire format. `TDSender` and `TDReceiver` both import it, so it must exist in both build modes.

#### 3d. TDSender Text DAT

1. Create a **Text DAT**, rename to `TDSender`
2. Paste the entire contents of `td_exporter/TDSender.py`

This module provides `TDSenderEngine` — the Sender-mode engine that owns GPU ring-buffer allocation, IPC handle export, SHM write-back, and CUDA graph capture.

#### 3e. TDReceiver Text DAT

1. Create a **Text DAT**, rename to `TDReceiver`
2. Paste the entire contents of `td_exporter/TDReceiver.py`

This module provides `TDReceiverEngine` — the Receiver-mode engine that owns SHM attachment, IPC handle opening, and Script TOP copyCUDAMemory calls.

#### 3f. CUDAIPCExporter Text DAT

1. Create a **Text DAT**, rename to `CUDAIPCExporter`
2. Paste contents from `td_exporter/CUDAIPCExtension.py`
3. Confirm the import block reads:

   ```python
   with contextlib.suppress(Exception):
       import CUDALinkBootstrap  # noqa: F401
   ```

   The broad `contextlib.suppress` guard ensures the extension still loads when the
   bootstrap DAT is absent or cannot resolve a library candidate; inspect the bootstrap's
   Textport message and yellow status for the resolution reason.

---

**Classic/fallback mode only — add these 16 mirror DATs (Steps 3g–3i):**

#### 3g. Env / FrameProfile / CUDAIPCWrapper / CUDARuntimeTypes / CUDAGraphs Text DATs

For each, create a **Text DAT** with the name shown and paste the matching file:

| DAT name | Source file |
|---|---|
| `Env` | `td_exporter/Env.py` |
| `FrameProfile` | `td_exporter/FrameProfile.py` |
| `CUDAIPCWrapper` | `td_exporter/CUDAIPCWrapper.py` |
| `CUDARuntimeTypes` | `td_exporter/CUDARuntimeTypes.py` |
| `CUDAGraphs` | `td_exporter/CUDAGraphs.py` |

#### 3h. NVMLObserver / SHMProtocol / ActivationBarrier / Doorbell / NVTXShim Text DATs

| DAT name | Source file |
|---|---|
| `NVMLObserver` | `td_exporter/NVMLObserver.py` |
| `SHMProtocol` | `td_exporter/SHMProtocol.py` |
| `ActivationBarrier` | `td_exporter/ActivationBarrier.py` |
| `Doorbell` | `td_exporter/Doorbell.py` |
| `NVTXShim` | `td_exporter/NVTXShim.py` |

#### 3i. ExporterPort / ImporterPort / CUDAAdapters / SenderDirectory / Exporter / Importer Text DATs

| DAT name | Source file |
|---|---|
| `ExporterPort` | `td_exporter/ExporterPort.py` |
| `ImporterPort` | `td_exporter/ImporterPort.py` |
| `CUDAAdapters` | `td_exporter/CUDAAdapters.py` |
| `SenderDirectory` | `td_exporter/SenderDirectory.py` |
| `Exporter` | `td_exporter/Exporter.py` |
| `Importer` | `td_exporter/Importer.py` |

### Step 4: Register Extension

1. Select the `CUDAIPCExporter` Base COMP (parent component, not the Text DAT inside)
2. Open the **Extensions** parameter page
3. Set **Extension 1**:
   - **Object**: `op('CUDAIPCExporter').module.CUDAIPCExtension`
   - **Promote**: Toggle ON (this creates `me.ext.CUDAIPCExtension` accessor)

**Verification**: Open the **Textport** (Alt+T) and type:

```python
op("/project1/CUDAIPCExporter").ext.CUDAIPCExtension
```

You should see: `<CUDAIPCExporter.CUDAIPCExtension object at 0x...>`

### Step 5: Create Execute DAT Callback

1. Inside the `CUDAIPCExporter` COMP, create an **Execute DAT**, rename to `callbacks`
2. Paste the contents from `td_exporter/callbacks_template.py`
3. Enable the following toggles on the **Execute DAT → Callbacks** page:
   - **Frame Start**: ON
   - **Frame End**: ON (REQUIRED for sender optimization)
   - **On Exit**: ON

**Important**: The callbacks only forward to the extension (`ext.on_frame_start()`, `ext.on_frame_end()`). The extension resolves `ExportBuffer`, `ImportBuffer` and `slot_meta` in its own COMP, by name. The data flow through the component is: `input → ExportBuffer → export_frame()`.

### Step 6: Create In TOP

1. Inside the `CUDAIPCExporter` COMP, create an **In TOP**, rename to `input`
2. This is a pass-through input that users will wire their source TOP to
3. Wire output: `input` → `ExportBuffer` (Null TOP that feeds `cudaMemory()`)

**Note**: The In TOP has no parameters to configure - it's purely a connection point.

**Status indicators**: The component gives three visual signals when something is wrong:

| State | Visual | Cause |
|---|---|---|
| **Warning** | COMP node body tints **yellow** + `warning_emitter` yellow badge (inside COMP) | Unsupported pixel format — 10-bit RGB / 2-bit Alpha, 11-bit float RGB, or a float16 source with an unmapped format name |
| **Error** | COMP node body tints **red** + red `addScriptError` badge + `warning_emitter` badge (inside COMP) | Engine-fatal error (IPC/GPU init failure) |
| **Healthy** | Original node color restored, badges cleared | Condition cleared automatically |

On warnings: change the source TOP's Pixel Format to 8/16-bit fixed or 32-bit float and the COMP recovers within one frame. Float16 sources whose format name is one of the five float16 menu entries do not warn: the Sender asks `cudaMemory(pixelFormat=...)` for the matching 32-bit float format and shares that (see ARCHITECTURE.md, pixel format compatibility). The COMP body tint is the primary visual; opening the COMP shows the `warning_emitter` Script TOP with the warning message attached as a local badge. Note that TD does not propagate child-operator warnings to the parent COMP boundary tile (H5b — see ARCHITECTURE.md).

### Step 6a: Add MonoAlphaFix (Reorder TOP)

`copyCUDAMemory` makes an RG texture from every 2-channel frame, because `CUDAMemoryShape` has
no Mono+Alpha layout. For a Mono+Alpha stream the Receiver uses this TOP to put the channels
back, on the GPU. `copyCUDAMemory` also makes a 32-bit texture from the frames of a 16-bit float
source, and this TOP makes it 16-bit again ([ADR-0020](adr/0020-float16-source-flag.md)). For all
other formats the component sets its Bypass flag, so it costs nothing.

1. Add a **Reorder TOP** inside the component and name it `MonoAlphaFix`.
2. Connect `ImportBuffer` to its first input, and connect its output to the Out TOP (in place
   of the direct wire from `ImportBuffer`).
3. Set Output Red, Output Green and Output Blue to `Input 1` / `Red`, and Output Alpha to
   `Input 1` / `Green`.
4. Turn its Bypass flag on. The component sets the flag, the Pixel Format and the channels of this
   TOP when the stream format changes.
5. The `bg` Select TOP (the node viewer image) needs no change. In Receiver mode the component
   points it at `MonoAlphaFix` while that TOP is in use and at `ImportBuffer` for all others.

A component without this TOP still works: a Mono+Alpha stream then arrives as RG (mono in R,
alpha in G), and a 16-bit float source as 32-bit float.

### Step 6b: Configure ImportBuffer for TD 2025+ (Optional Optimization)

If using TouchDesigner 2025 or later, enable the `modoutsidecook` toggle on the ImportBuffer Script TOP for improved receiver performance:

1. Select the `ImportBuffer` Script TOP inside the component
2. Open the **Script TOP** parameter page
3. Enable **Modify Outside of Cook** toggle (ON)

**Benefits**:

- Eliminates force-cook overhead (~0.03ms per frame)
- Removes 1-frame resolution change delay
- Simplifies data flow (Execute DAT drives import directly)

**Note**: If `modoutsidecook` is OFF, the component automatically falls back to the force-cook path via Script TOP onCook. No code changes needed for backward compatibility.

### Step 6c: Create warning_emitter Script TOP

1. Inside the `CUDAIPCExporter` COMP, create a **Script TOP**, rename to `warning_emitter`.
2. Open the Script TOP parameter page, locate **Callbacks DAT** and set it to
   `op('script_top_callbacks')` — the same DAT already used by `ImportBuffer`.
   The shared `onCook` dispatches by `scriptOp.name`; no extra DAT is needed.
3. Set **Cook Type** → **Off (Pulse to Cook)**.
   The operator cooks only when `RealTDHost` force-cooks it on status transitions — there
   is no need for continuous cooking.
4. Leave it unwired: `warning_emitter` has no inputs and no outputs connected to the
   rendering chain. It exists solely as a status badge host.

**What it does**: `onCook` reads `ownerComp.fetch("cuda_link_status_msg", None)` and calls
`scriptOp.addWarning(msg)` when a status message is present. The badge clears automatically
when the next cook finds no message (after `clear_status` unstores the key and
force-cooks the TOP). The badge is visible inside the COMP alongside the COMP-body tint.

### Step 6d: Create the slot_meta Script CHOP

1. Inside the `CUDAIPCExporter` COMP, create a **Text DAT**, rename to
   `script_chop_callbacks`, and paste the contents of `td_exporter/script_chop_callbacks.py`.
2. Create a **Script CHOP**, rename to `slot_meta`. Set its **Callbacks DAT** to
   `op('script_chop_callbacks')`.
3. Create an **Out CHOP**, rename to `out_slot_meta`, and wire `slot_meta` → `out_slot_meta`.
   The Out CHOP makes the channels available on the COMP's CHOP output.

**What it does**: `onCook` calls `ext.slot_meta_channels()` and writes one sample per
channel: `producer_frame` (mod 2^24), `stream_id`, `latency_us`, `frame_gap_count`,
`producer_skip_count`. These are the same names as the C++ In TOP Info CHOP channels.
The names must stay `slot_meta` and `out_slot_meta`: the extension finds the CHOP by name
and force-cooks it (Sender: `on_frame_end`, after each export; Receiver:
`on_import_buffer_cook`, after each import). A .tox without the CHOP still works; it only has no slot
meta channels.

### Step 7: Optional Info DAT

Create a **Text DAT** named `info` with version/author information:

```text
CUDA IPC Exporter v2.2.0
Zero-copy GPU texture export via CUDA IPC

Author: StreamDiffusion Performance Team
Date: 2026-11-23
License: MIT
```

### Step 7b: LICENSE DAT (required for releases)

Create a **Text DAT** named `LICENSE`. Its text is embedded in the DAT, with no `file` or
`syncfile`, because a file path would not exist on a user's machine. It holds:

- the repo `LICENSE` file, word for word (MIT, Copyright (c) 2026 Alexander Korneev)
- the Credits from `README.md` (original implementation by Forkni, extracted from StreamDiffusionTD)
- a note that no third-party code is bundled; the optional packages (torch, numpy, cupy,
  nvidia-ml-py) are installed separately under their own licenses
- the Trademarks paragraph from `README.md`

No code reads this DAT. It only travels with the .tox so the license ships with the binary.

---

## Step 8: Save as .tox

**Release checklist** (before saving a release build):

- [x] Embed a `LICENSE` Text DAT (MIT text + third-party credits) inside the .tox before export (Step 7b).

1. Right-click the `CUDAIPCExporter` Base COMP
2. Select **Save Component .tox...**
3. Save to: `TOXES\CUDAIPCLink_v2.2.0.tox` inside the project root. A release is saved by
   Semantic Version Control's Release (it writes the file read-only and appends the
   `RELEASES.tsv` row; it never overwrites a file).

**Naming convention**: Use `CUDAIPCLink_v2.2.0.tox` (matches version) for clarity. The `TOXES\` subfolder keeps versioned binaries separate from source files.

**Development builds**: save a dev build (for example `CUDAIPCLink_v2.2.0.dev0.tox`) to
`local\` in the project root. `local\` is gitignored. Never save a dev build over the
released `TOXES\CUDAIPCLink_v2.2.0.tox`. A release `.tox` (2.0.0 and later) is Library mode
only: it holds the TD glue DATs and no mirror DATs, so it needs an installed `cuda_link` of
the same version.

**Release manifest**: `TOXES/RELEASES.tsv` has the row of the current release (Semantic Version Control appends it; the row of a retired `.tox` is removed with its file, so Verify Releases stays clean), with `component`, `version`, `file`, `sha256`, `date`, and the TouchDesigner `td_build` it was
saved from. To verify a download matches the manifest:

```bash
sha256sum TOXES/CUDAIPCLink_v2.2.0.tox   # compare with the sha256 column
```

---

## Usage in Projects

### Load the .tox

1. Drag `CUDAIPCLink_v2.2.0.tox` from Windows Explorer into your TD network
2. Or use **File → Import Component .tox**

### Wire a Source TOP

1. Create or select your source TOP (e.g., Movie File In TOP, Render TOP, etc.)
2. Wire it to the `CUDAIPCExporter` COMP's `input` In TOP:
   - Click the source TOP's output connector
   - Drag to the `CUDAIPCExporter` COMP
   - Select `input` from the viewer list

### Configure Parameters

1. **Mode**: Set to `Sender` (exporting TD textures to Python) or `Receiver` (importing Python frames into TD)
2. **Ipcmemname**: Set to a unique name (e.g., `"my_project_ipc"`)
   - This MUST match the `shm_name` in your Python `Importer`/`Exporter` code
3. **Active**: Toggle ON to start exporting/importing
4. **Numslots**: Leave at 3 (optimal for most cases; ignored in Receiver mode)
5. **Debug**: Toggle ON to see a performance summary line every 150 published frames

### Verify Operation (Sender Mode)

Open the **Textport** (Alt+T) and look for:

```text
[CUDAIPCExtension:Sender] Extension initialized on <COMP path> [Mode: Sender]
[CUDAIPCExtension:Sender] CUDALINK_EXPORT_SYNC not set — defaulting to blocking export (TD source-lifetime safety; set =0 to opt into async)
[CUDAIPCExtension:Sender] Initialization complete — ready for zero-copy GPU transfer
```

### Receiver Mode

When **Mode** = `Receiver`, the component imports GPU frames from a Python `Exporter`:

1. Set **Mode** to `Receiver`
2. Set **Ipcmemname** to match your Python `Exporter`'s `shm_name`
3. Use the built-in `ImportBuffer` Script TOP: the component already holds it, wired
   `ImportBuffer` → `MonoAlphaFix` → `out1`, with its Callbacks DAT set. Wire the COMP's TOP
   output to your chain.
4. The extension uses `copyCUDAMemory()` to import each frame into the Script TOP

The extension handles Receiver mode automatically: `on_frame_start()` force-cooks `ImportBuffer` when there is a new frame, and the `onCook()` in `script_top_callbacks.py` forwards to `on_import_buffer_cook()`, which writes the latest frame from Python into the Script TOP. The Script TOP's resolution auto-updates to match the incoming frame size.

If you see errors, check:

- CUDA 12.x is installed
- GPU is NVIDIA with CUDA support
- No other process is using the same `Ipcmemname`

---

## Python Side Setup

Once the TD exporter is running, connect from Python:

```python
from cuda_link import Importer, ImportSpec, ImportOutcome

# Use SAME name as TD's Ipcmemname parameter
importer = Importer.open(
    ImportSpec(
        shm_name="my_project_ipc",  # ← MUST MATCH TD parameter
        shape=(1080, 1920, 4),  # height, width, channels (match your source TOP resolution)
        dtype="float32",  # or "float16", "uint8"
        timeout_ms=5000.0,
    )
)

print("✓ Connected to TouchDesigner CUDA IPC")
result = importer.get_frame()  # returns ImportResult
if result.outcome is ImportOutcome.NEW_FRAME:
    tensor = result.frame  # torch.Tensor on GPU
    print(f"Received frame: {tensor.shape}")
```

---

## Troubleshooting

### Extension not found

**Error**: `AttributeError: 'NoneType' object has no attribute 'ext'`

**Solution**: Verify Step 4 (Register Extension) was completed correctly. The **Object** field must reference the extension class in the Text DAT: `op('CUDAIPCExporter').module.CUDAIPCExtension`

This error means the extension registration itself is missing. A missing or unresolved
`cuda_link` library is handled differently:

### cuda_link not ready

**Symptom**: The extension accessor exists, but no frames are transferred, and — only when
none of the 16 mirror Text DATs are present as COMP siblings — the COMP's Status reports a
cause-specific line, e.g. `cuda_link 2.2.0 not found - install it next to this .toe or set
CUDALINK_LIB_PATH, then restart TD`. The same short line has its own wording for a version
mismatch, a rival install already loaded, or this extension's own glue import failing after
a successful bootstrap.

`CUDAIPCExtension` is designed to compile even when its `cuda_link` imports cannot be resolved.
In that degraded state, `library_ready` is `False`, `initialize()`, `export_frame()`, and
`import_frame()` return `False`, and the callback templates return without raising. This keeps
an unavailable library from failing once per frame while TouchDesigner is starting up.

The Status line is deliberately short — it only names the specific cause and, where relevant,
where to install a fix. The full reason goes to the Textport instead, in two places, both
printed on every COMP load regardless of whether the mirrors are present:

- The `[CUDALinkBootstrap]` line: `Library mode active — cuda_link <ver> from <folder>` on
  success, or `Library mode off — COMP uses its mirror Text DATs if present (reason in
  CUDALinkBootstrap.last_error)` on failure. Check `CUDALinkBootstrap.last_error` in the
  Textport for the full per-layer reason — a version that is not compatible with the component's
  `MIRROR_VERSION` (another major, or older), a folder with no `cuda_link` in it, a different `cuda_link` already loaded
  (see 3a under [Step 3](#step-3-create-text-dats)).
- Only when none of the 16 mirrors are present: a one-time `cuda_link.td.extension` WARNING
  record with the same cause-specific short text followed by the full detail, logged once per TD process
  across all sibling COMPs (not once per COMP, and not suppressed across a later relaunch).
  When the mirrors ARE present, this second line never prints — classic mode falls back
  silently.

Then check the state of the registered extension in the Textport:

```python
ext = op("/project1/CUDAIPCExporter").ext.CUDAIPCExtension
print(ext.library_ready)
```

If it prints `False`:

1. In **Library mode**, verify that an installed `cuda_link` whose `__version__` matches the
   component sits in one of the places the resolver probes, in order: `<project.folder>`
   (`/cuda_link`, `/StreamDiffusion`, `/src`, or the folder itself), `CUDALINK_LIB_PATH`, then
   TouchDesigner's Python Module Path (see 3a under [Step 3](#step-3-create-text-dats) and
   ADR-0014). There is no per-COMP parameter to set — put the install next to the `.toe` (a
   venv, or a `pip install --target` folder), or point `CUDALINK_LIB_PATH` at it.
2. In **Classic/fallback mode**, verify that the required mirror Text DATs are present; see
   the mirror DAT sections under [Step 3](#step-3-create-text-dats).

After the component compiles with the library available, `ext.library_ready` should be `True`.

### CUDA runtime DLL not found

**Error**: `[CUDAIPCExtension:Sender] Initialization failed: ... cudart64_110.dll not found`

**Solution**: The extension probes full CUDA Toolkit 13.x and 12.x install paths first, then falls back to bare DLL names already loaded in the process, including legacy 11.x names. If TD is installed correctly this error should not occur. Verify your CUDA Toolkit installation or reinstall from [NVIDIA's website](https://developer.nvidia.com/cuda-downloads).

### SharedMemory already exists

**Error**: `FileExistsError: Cannot create SharedMemory '...' (already exists)`

**Solution**: Another TD instance or Python process is using the same `Ipcmemname`. Either:

1. Use a different name (append a suffix like `"_2"`)
2. Restart TouchDesigner to clean up stale SharedMemory

### Frame export not working

**Symptom**: No error messages, but Python importer receives zero frames or stale data.

**Diagnosis**:

1. Check TD's **Active** parameter is ON
2. Verify the source TOP is actually cooking (check its **Cook** performance monitor)
3. Enable **Debug** in TD and look for
   `Frame  150 | ... FPS | ... cuda_memory=... µs avg | export=... µs avg | pre=... prep=... post=... µs avg (write_idx=...)`
   lines every 150 published frames

---

## Advanced: Custom Integration

### Multiple IPC Exporters

You can use multiple `CUDAIPCExporter` components in one project:

```text
/project1
  ├─ MainExporter      (Ipcmemname="main_camera")
  │    └─ input  ←─  Camera TOP
  └─ ControlNetExporter (Ipcmemname="controlnet")
       └─ input  ←─  Edge Detection TOP
```

Python side:

```python
from cuda_link import Importer, ImportSpec, ImportOutcome

main_importer = Importer.open(ImportSpec(shm_name="main_camera"))
cn_importer = Importer.open(ImportSpec(shm_name="controlnet"))

main_result = main_importer.get_frame()
cn_result = cn_importer.get_frame()
if main_result.outcome is ImportOutcome.NEW_FRAME:
    main_frame = main_result.frame
if cn_result.outcome is ImportOutcome.NEW_FRAME:
    cn_frame = cn_result.frame
```

### Dynamic Resolution Handling

The exporter **automatically re-initializes** when the source TOP resolution changes. No manual intervention needed.

**Note**: The Python importer detects the version change and re-opens IPC handles automatically.

---

## Appendix: File Reference

**Core glue (both modes):**

| File | Location | Purpose |
|------|----------|---------|
| `CUDALinkBootstrap.py` | `td_exporter/` | **NEW** — sys.path injector + sys.modules alias registry; must be first DAT |
| `TDHost.py` | `td_exporter/` | `RealTDHost`/`RealTOPHandle` adapters isolating TD runtime access |
| `TDConfig.py` | `td_exporter/` | `TDSenderConfig` frozen dataclass for all `CUDALINK_*` env-var reads |
| `TDPixelFormat.py` | `td_exporter/` | TD pixel format name ↔ wire format (dtype, channels, flags); float16 share targets |
| `TDSender.py` | `td_exporter/` | `TDSenderEngine` — Sender-mode engine (GPU alloc, IPC export, SHM write) |
| `TDReceiver.py` | `td_exporter/` | `TDReceiverEngine` — Receiver-mode engine (SHM attach, IPC open, copyCUDAMemory) |
| `CUDAIPCExtension.py` | `td_exporter/` | Thin facade — delegates to `TDSenderEngine` or `TDReceiverEngine` |
| `callbacks_template.py` | `td_exporter/` | Execute DAT callback template |
| `parexecute_callbacks.py` | `td_exporter/` | Parameter Execute DAT callbacks (Active, Mode, Debug, etc.) |
| `script_top_callbacks.py` | `td_exporter/` | Shared Script TOP onCook — ImportBuffer frame import (Receiver mode) **and** warning_emitter status badge (both Script TOPs point their Callbacks DAT here) |
| `script_chop_callbacks.py` | `td_exporter/` | `slot_meta` Script CHOP onCook — slot meta channels (`producer_frame`, `stream_id`, `latency_us`, `frame_gap_count`, `producer_skip_count`) |
| `benchmark_timestamp.py` | `td_exporter/` | Benchmark helper: SharedMemory timestamp channel |

**Classic/fallback mode only — mirror DATs (auto-generated by `scripts/sync_td_wrapper.py`):**

| File | Location | Canonical source |
|------|----------|-----------------|
| `Env.py` | `td_exporter/` | `src/cuda_link/_env.py` |
| `FrameProfile.py` | `td_exporter/` | `src/cuda_link/_profile.py` |
| `CUDAIPCWrapper.py` | `td_exporter/` | `src/cuda_link/cuda_ipc_wrapper.py` |
| `CUDARuntimeTypes.py` | `td_exporter/` | `src/cuda_link/cuda_runtime_types.py` |
| `CUDAGraphs.py` | `td_exporter/` | `src/cuda_link/cuda_graphs.py` |
| `NVMLObserver.py` | `td_exporter/` | `src/cuda_link/nvml_observer.py` |
| `SHMProtocol.py` | `td_exporter/` | `src/cuda_link/shm_protocol.py` |
| `ActivationBarrier.py` | `td_exporter/` | `src/cuda_link/activation_barrier.py` |
| `Doorbell.py` | `td_exporter/` | `src/cuda_link/_doorbell.py` |
| `NVTXShim.py` | `td_exporter/` | `src/cuda_link/_nvtx.py` |
| `ExporterPort.py` | `td_exporter/` | `src/cuda_link/_exporter_port.py` |
| `ImporterPort.py` | `td_exporter/` | `src/cuda_link/_importer_port.py` |
| `CUDAAdapters.py` | `td_exporter/` | `src/cuda_link/_cuda_adapters.py` |
| `SenderDirectory.py` | `td_exporter/` | `src/cuda_link/sender_directory.py` |
| `Exporter.py` | `td_exporter/` | `src/cuda_link/exporter.py` |
| `Importer.py` | `td_exporter/` | `src/cuda_link/importer.py` |

**Build output:**

| File | Location | Purpose |
|------|----------|---------|
| `CUDAIPCLink_v2.2.0.tox` | `TOXES/` | Final built .tox component |
| `RELEASES.tsv` | `TOXES/` | Release manifest (version, sha256, TD build) for the current `.tox` |
| `install_td_library.cmd` | repo root | Library-mode installer launcher (runs `scripts/install_td_library.py`) |
| `scripts/install_td_library.py` | `scripts/` | Multi-target installer — 5 modes: 1 `pip --target` folder, 2 venv, 3 conda, 4 system/parallel Python (TD Preferences), 5 TD's own Python (deprecated) |

---

## Next Steps

- Read **[Architecture](ARCHITECTURE.md)** to understand the SharedMemory protocol
- See **[Integration Examples](INTEGRATION_EXAMPLES.md)** for complete workflows
- See **[Benchmarks](BENCHMARKS.md)** for measured performance numbers

---

**Build Date**: 2026-11-23
**Component Version**: 2.2.0
**TouchDesigner Version**: 2025.32820 or later, for 2.0.0 and later. Save the release
`.tox` in TD 2025.32820, so the `td_build` column of `TOXES/RELEASES.tsv` names the minimum
build ([ADR-0017](adr/0017-minimum-td-build-2025-32820.md)).
