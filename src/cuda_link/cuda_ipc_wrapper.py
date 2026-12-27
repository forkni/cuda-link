# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
CUDA IPC Wrapper for Windows
Based on vLLM cuda_wrapper.py pattern

Provides ctypes interface to CUDA Runtime API for inter-process communication.
Compatible with both TouchDesigner and Python processes.

Requirements:
- CUDA 11.x, 12.x, or 13.x runtime (cudart64_13.dll / cudart64_12.dll preferred;
  cudart64_11.dll / cudart64_110.dll accepted as fallback)
- Windows operating system
- Same GPU visible to both processes
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p

# Relative imports only (ADR-0002): scripts/sync_td_wrapper.py rewrites them to the bare
# TD names (Env, CUDARuntimeTypes, CUDAGraphs) in td_exporter/CUDAIPCWrapper.py, so each
# deployment resolves every dependency against ONE installation -- never a mix of this
# package and whichever cuda_link happens to be importable.  ctypes argtypes compare the
# handle classes by identity, so two copies of cuda_runtime_types break every IPC call.
from ._env import env_bool
from .cuda_graphs import CUDAGraphsMixin
from .cuda_runtime_types import (
    CUDA_DEV_ATTR_IPC_EVENT_SUPPORT,
    CUDART_IPC_EVENT_SUPPORT_MIN_VERSION,
    HOST_ALLOC_PORTABLE,
    IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
    CUDAError,
    CUDAEvent_t,
    CUDAGraph_t,
    CUDAGraphExec_t,
    CUDAGraphNode_t,
    CudaIpcError,
    CudaLinkError,
    CUDAStream_t,
    StreamFlags,
    cudaIpcEventHandle_t,
    cudaIpcMemHandle_t,
    cudaMemcpy3DParms,
    cudaPointerAttributes,
)

_logger = logging.getLogger(__name__)

# cudaEventRecordExternal — flag for cudaEventRecordWithFlags that allows recording
# an IPC/interprocess event as an *external* node during stream capture (CUDA 11.0+).
# Plain cudaEventRecord is rejected with code 900 (cudaErrorStreamCaptureUnsupported)
# inside a capture region; this flag is what makes the in-graph record legal.
CUDA_EVENT_RECORD_EXTERNAL: int = 0x01

# cudaEventWaitExternal — flag for cudaStreamWaitEvent that captures a wait on an
# event recorded OUTSIDE the capture (e.g. the producer-stream source-sync event)
# as an external event-wait node, rather than failing the capture.
CUDA_EVENT_WAIT_EXTERNAL: int = 0x01

if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    _kernel32.GetModuleFileNameW.restype = ctypes.c_uint32
else:
    _kernel32 = None


# Every cudart function the wrapper calls: (name, argtypes, restype, strict).
# argtypes None leaves the ctypes default. strict: a non-zero return raises CudaIpcError
# through the ctypes errcheck hook. Not strict: cudaGetErrorString (returns a string),
# cudaEventQuery / cudaStreamQuery (cudaErrorNotReady is a normal answer) and
# cudaGetLastError / cudaPeekAtLastError (they read the sticky error).
_CUDART_SIGNATURES: tuple[tuple[str, tuple[object, ...] | None, object, bool], ...] = (
    # cudaMalloc(void** devPtr, size_t size)
    ("cudaMalloc", (POINTER(c_void_p), c_size_t), c_int, True),
    # cudaFree(void* devPtr)
    ("cudaFree", (c_void_p,), c_int, True),
    # cudaMallocHost(void** ptr, size_t size) — allocate pinned (page-locked) host memory
    ("cudaMallocHost", (POINTER(c_void_p), c_size_t), c_int, True),
    # cudaFreeHost(void* ptr) — free pinned host memory
    ("cudaFreeHost", (c_void_p,), c_int, True),
    # cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)
    ("cudaMemcpy", (c_void_p, c_void_p, c_size_t, c_int), c_int, True),
    # cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr)
    ("cudaIpcGetMemHandle", (POINTER(cudaIpcMemHandle_t), c_void_p), c_int, True),
    # cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags)
    ("cudaIpcOpenMemHandle", (POINTER(c_void_p), cudaIpcMemHandle_t, c_uint), c_int, True),
    # cudaIpcCloseMemHandle(void* devPtr)
    ("cudaIpcCloseMemHandle", (c_void_p,), c_int, True),
    # cudaIpcGetEventHandle(cudaIpcEventHandle_t* handle, cudaEvent_t event)
    ("cudaIpcGetEventHandle", (POINTER(cudaIpcEventHandle_t), CUDAEvent_t), c_int, True),
    # cudaIpcOpenEventHandle(cudaEvent_t* event, cudaIpcEventHandle_t handle)
    ("cudaIpcOpenEventHandle", (POINTER(CUDAEvent_t), cudaIpcEventHandle_t), c_int, True),
    # cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags)
    ("cudaEventCreateWithFlags", (POINTER(CUDAEvent_t), c_uint), c_int, True),
    # cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
    ("cudaEventRecord", (CUDAEvent_t, CUDAStream_t), c_int, True),
    # cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream, unsigned int flags)
    # Requires CUDA 11.0+. Used with CUDA_EVENT_RECORD_EXTERNAL to record an event
    # as an external node during stream capture (plain cudaEventRecord fails with 900).
    ("cudaEventRecordWithFlags", (CUDAEvent_t, CUDAStream_t, c_uint), c_int, True),
    # cudaEventQuery(cudaEvent_t event)
    ("cudaEventQuery", (CUDAEvent_t,), c_int, False),
    # cudaEventSynchronize(cudaEvent_t event)
    ("cudaEventSynchronize", (CUDAEvent_t,), c_int, True),
    # cudaEventDestroy(cudaEvent_t event)
    ("cudaEventDestroy", (CUDAEvent_t,), c_int, True),
    # cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end)
    ("cudaEventElapsedTime", (POINTER(c_float), CUDAEvent_t, CUDAEvent_t), c_int, True),
    # cudaDeviceSynchronize()
    ("cudaDeviceSynchronize", (), c_int, True),
    # cudaPeekAtLastError() — non-destructive sticky-error read (does NOT clear the error)
    ("cudaPeekAtLastError", (), c_int, False),
    # cudaGetLastError() — destructive read: returns AND clears the latched error.
    # Only for one-shot recovery after a caught failure (clear_last_error); never call it
    # in poll paths, where it would swallow errors meant for check_sticky_error.
    ("cudaGetLastError", (), c_int, False),
    # cudaHostRegister(void* ptr, size_t size, unsigned int flags) — page-lock existing host memory
    ("cudaHostRegister", (c_void_p, c_size_t, c_uint), c_int, True),
    # cudaHostUnregister(void* ptr) — unregister page-locked host memory
    ("cudaHostUnregister", (c_void_p,), c_int, True),
    # cudaGetErrorString(cudaError_t error)
    ("cudaGetErrorString", (c_int,), ctypes.c_char_p, False),
    # cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags)
    ("cudaStreamCreateWithFlags", (POINTER(CUDAStream_t), c_uint), c_int, True),
    # cudaStreamDestroy(cudaStream_t stream)
    ("cudaStreamDestroy", (CUDAStream_t,), c_int, True),
    # cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags)
    ("cudaStreamWaitEvent", (CUDAStream_t, CUDAEvent_t, c_uint), c_int, True),
    # cudaStreamSynchronize(cudaStream_t stream)
    ("cudaStreamSynchronize", (CUDAStream_t,), c_int, True),
    # cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream)
    ("cudaMemcpyAsync", (c_void_p, c_void_p, c_size_t, c_int, CUDAStream_t), c_int, True),
    # cudaMemGetInfo(size_t* free, size_t* total)
    ("cudaMemGetInfo", (POINTER(c_size_t), POINTER(c_size_t)), c_int, True),
    # cudaSetDevice(int device)
    ("cudaSetDevice", (c_int,), c_int, True),
    # cudaGetDevice(int* device)
    ("cudaGetDevice", (POINTER(c_int),), c_int, True),
    # cudaStreamQuery(cudaStream_t stream)
    ("cudaStreamQuery", (CUDAStream_t,), c_int, False),
    # cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice)
    ("cudaDeviceCanAccessPeer", (POINTER(c_int), c_int, c_int), c_int, True),
    # cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority)
    ("cudaDeviceGetStreamPriorityRange", (POINTER(c_int), POINTER(c_int)), c_int, True),
    # cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority)
    ("cudaStreamCreateWithPriority", (POINTER(CUDAStream_t), c_uint, c_int), c_int, True),
    # cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr)
    ("cudaPointerGetAttributes", (POINTER(cudaPointerAttributes), c_void_p), c_int, True),
    # === G1: non-graph helpers ===
    # cudaHostAlloc(void** ptr, size_t size, unsigned int flags)
    # Replaces cudaMallocHost with explicit flag control.
    # cudaHostAllocPortable  = 0x01 — accessible from any CUDA context in process
    # cudaHostAllocMapped    = 0x02 — map into device address space
    # cudaHostAllocWriteCombined = 0x04 — write-combined (fast CPU writes, slow CPU reads)
    ("cudaHostAlloc", (POINTER(c_void_p), c_size_t, c_uint), c_int, True),
    # cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device)
    # Used to query e.g. cudaDevAttrAsyncEngineCount (attr=40, CUDA_DEV_ATTR_ASYNC_ENGINE_COUNT)
    # — how many DMA copy engines exist — and cudaDevAttrIpcEventSupport (attr=125,
    # CUDA_DEV_ATTR_IPC_EVENT_SUPPORT) — see check_ipc_capability() below.
    ("cudaDeviceGetAttribute", (POINTER(c_int), c_int, c_int), c_int, True),
    # === G2: graph lifecycle ===
    # CUDA 10.0+ graph capture/build/launch/teardown + runtime-version gate.
    # cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode)
    # mode: 0=global, 1=thread_local, 2=relaxed
    ("cudaStreamBeginCapture", (CUDAStream_t, c_int), c_int, True),
    # cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph)
    ("cudaStreamEndCapture", (CUDAStream_t, POINTER(CUDAGraph_t)), c_int, True),
    # cudaGraphInstantiateWithFlags(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
    #                               unsigned long long flags)   [CUDA 11.4+ stable 3-arg form]
    # Prefer this over cudaGraphInstantiate on any cudart 11.x: the latter changed
    # from 5-arg (CUDA 10.0–11.8) to 3-arg (CUDA 12.0+) — calling the 12.0 3-arg
    # binding against an 11.x DLL mismatches the ABI and crashes (WDDM access
    # violation). cudaGraphInstantiateWithFlags has had a stable 3-arg signature
    # since 11.4 and is available in all 12.x releases as well.
    ("cudaGraphInstantiateWithFlags", (POINTER(CUDAGraphExec_t), CUDAGraph_t, c_uint64), c_int, True),
    # cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream)
    ("cudaGraphLaunch", (CUDAGraphExec_t, CUDAStream_t), c_int, True),
    # cudaGraphDestroy(cudaGraph_t graph)
    ("cudaGraphDestroy", (CUDAGraph_t,), c_int, True),
    # cudaGraphExecDestroy(cudaGraphExec_t graphExec)
    ("cudaGraphExecDestroy", (CUDAGraphExec_t,), c_int, True),
    # cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes)
    # Pass nodes=NULL to query count; then call again with allocated array.
    ("cudaGraphGetNodes", (CUDAGraph_t, POINTER(CUDAGraphNode_t), POINTER(c_size_t)), c_int, True),
    # cudaRuntimeGetVersion(int* runtimeVersion)
    # Returns the version as int (e.g., 11040 = CUDA 11.4, 12080 = CUDA 12.8).
    # Used to gate optional API calls (e.g., cudaGraphExecMemcpyNodeSetParams1D
    # requires 11.3+) when the loaded cudart DLL may be a 11.0.x patch.
    ("cudaRuntimeGetVersion", (POINTER(c_int),), c_int, True),
    # === G3: graph node setters ===
    # Per-frame in-place node update for ring-slot remap. Most CUDA-12-flavoured
    # of the 14 (NodeSetParams1D 11.3+; event-node setters 11.4+).
    # cudaGraphExecMemcpyNodeSetParams(cudaGraphExec_t, cudaGraphNode_t,
    #                                  const cudaMemcpy3DParms*)
    # Updates a 3D-captured memcpy node. For nodes captured from cudaMemcpyAsync
    # (1D form) use cudaGraphExecMemcpyNodeSetParams1D instead.
    ("cudaGraphExecMemcpyNodeSetParams", (CUDAGraphExec_t, CUDAGraphNode_t, POINTER(cudaMemcpy3DParms)), c_int, True),
    # cudaGraphExecMemcpyNodeSetParams1D(cudaGraphExec_t, cudaGraphNode_t,
    #                                    void* dst, const void* src,
    #                                    size_t count, cudaMemcpyKind kind)
    # Updates a 1D memcpy node (captured from cudaMemcpyAsync). CUDA 11.3+.
    (
        "cudaGraphExecMemcpyNodeSetParams1D",
        (CUDAGraphExec_t, CUDAGraphNode_t, c_void_p, c_void_p, c_size_t, c_int),
        c_int,
        True,
    ),
    # cudaGraphExecEventRecordNodeSetEvent(cudaGraphExec_t, cudaGraphNode_t,
    #                                      cudaEvent_t event)
    # Updates the event recorded by an event-record node. CUDA 11.4+.
    ("cudaGraphExecEventRecordNodeSetEvent", (CUDAGraphExec_t, CUDAGraphNode_t, CUDAEvent_t), c_int, True),
    # cudaGraphExecEventWaitNodeSetEvent(cudaGraphExec_t, cudaGraphNode_t,
    #                                    cudaEvent_t event)
    # Updates the event waited on by an event-wait node. CUDA 11.4+.
    ("cudaGraphExecEventWaitNodeSetEvent", (CUDAGraphExec_t, CUDAGraphNode_t, CUDAEvent_t), c_int, True),
)


# float16 -> float32 for ``count`` values, one thread each, in blocks of _KERNEL_BLOCK. PTX text,
# because the driver compiles it (and caches the result): no CUDA Toolkit, CuPy or DLL of ours is
# needed. sm_50 code runs on every later GPU.
_KERNEL_BLOCK = 256
_FLOAT16_KERNEL_PTX = b"""
.version 6.0
.target sm_50
.address_size 64
.visible .entry float16_to_float32(.param .u64 p_dst, .param .u64 p_src, .param .u64 p_count)
{
    .reg .pred %past_end;
    .reg .b16 %half;
    .reg .f32 %value;
    .reg .u32 %block, %block_size, %thread;
    .reg .u64 %dst, %src, %count, %index, %offset;
    ld.param.u64 %dst, [p_dst];
    ld.param.u64 %src, [p_src];
    ld.param.u64 %count, [p_count];
    mov.u32 %block, %ctaid.x;
    mov.u32 %block_size, %ntid.x;
    mov.u32 %thread, %tid.x;
    mul.wide.u32 %index, %block, %block_size;
    cvt.u64.u32 %offset, %thread;
    add.u64 %index, %index, %offset;
    setp.ge.u64 %past_end, %index, %count;
    @%past_end bra done;
    shl.b64 %offset, %index, 1;
    add.u64 %src, %src, %offset;
    shl.b64 %offset, %index, 2;
    add.u64 %dst, %dst, %offset;
    ld.global.b16 %half, [%src];
    cvt.f32.f16 %value, %half;
    st.global.f32 [%dst], %value;
done:
    ret;
}
"""


class CUDARuntimeAPI(CUDAGraphsMixin):
    """CUDA Runtime API wrapper using ctypes.

    Provides access to CUDA IPC functions for zero-copy GPU memory
    sharing between processes.

    Usage:
        cuda = CUDARuntimeAPI()

        # Allocate GPU memory
        dev_ptr = cuda.malloc(buffer_size)

        # Export IPC handle (sender process)
        handle = cuda.ipc_get_mem_handle(dev_ptr)

        # Import IPC handle (receiver process)
        imported_ptr = cuda.ipc_open_mem_handle(handle)

        # Use memory...

        # Close handle (receiver)
        cuda.ipc_close_mem_handle(imported_ptr)

        # Free memory (sender)
        cuda.free(dev_ptr)
    """

    def __init__(self, device: int = 0) -> None:
        """Initialize CUDA runtime library.

        Args:
            device: CUDA device index to bind. Defaults to 0.
                    IPC handles are device-scoped; sender and receiver must
                    use the same device or peer-access must be enabled.
        """
        self.device = device
        # Stack of devices with an outstanding cuDevicePrimaryCtxRetain() from set_device(),
        # each released by the matching restore_context() — see both methods below. A stack
        # (not a single scalar) is required because set_device()/restore_context() can nest
        # (e.g. re-entrant calls on one thread); a scalar would let an inner
        # set_device→set_device→restore→restore sequence overwrite the outer call's device,
        # leaking one retain per nesting level.
        self._retained_ctx_stack: list[int] = []
        self.cudart = self._load_cuda_runtime()
        self._setup_function_signatures()
        self._check_pointer_attributes_abi()
        # Load the driver API (nvcuda.dll) for primary-context save/restore in set_device().
        # Must follow _setup_function_signatures() so cudart argtypes are already wired.
        self._drv: ctypes.CDLL | None = self._load_driver_api()
        self._float16_kernels: dict[int | None, c_void_p] = {}  # by CUDA context: load_float16_kernel()
        # Establish CUDA primary context on the requested device.
        # Must run AFTER _setup_function_signatures() (argtypes needed) but as the
        # very next statement — ensures context exists before any IPC handle operation.
        # Prevents cudaIpcOpenMemHandle error 400 when a second cudart DLL is loaded
        # alongside torch (which has its own bundled cudart). Each DLL instance needs
        # its own context initialized before IPC handle operations can succeed.
        self.cudart.cudaSetDevice(c_int(device))

        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            _logger.warning(
                "CUDA_LAUNCH_BLOCKING=1 is set — all CUDA operations are serialized. "
                "This causes ~30x slower frame rates and should only be used for debugging."
            )

        # Default ON; set CUDALINK_STICKY_ERROR_CHECK=0 to skip the cudaPeekAtLastError call.
        self._sticky_check_enabled: bool = env_bool("CUDALINK_STICKY_ERROR_CHECK", default=True)

    def _load_cuda_runtime(self) -> ctypes.CDLL:
        """Load CUDA runtime DLL.

        Returns:
            ctypes.CDLL: Loaded CUDA runtime library

        Raises:
            RuntimeError: If CUDA runtime cannot be loaded
        """
        # Try full CUDA Toolkit paths FIRST: these are deterministic and immune to
        # DLL search-order side-effects (e.g. os.add_dll_directory calls from torch
        # or other venvs added to sys.path via sitecustomize.py).  If the Toolkit is
        # installed, we always prefer its cudart over a bundled copy.
        #
        # Ordered newest-major-first (CUDA 13 → 12): on a machine with multiple
        # toolkits we prefer the highest available, matching the "prefer newest"
        # convention already used in the bare-name fallback tier below.  CUDA 13 ships
        # cudart64_13.dll (in ...\CUDA\v13.x\bin); CUDA 12 ships cudart64_12.dll.
        # The per-instance cudaSetDevice() in __init__ establishes a context for
        # whichever cudart is loaded, so a dedicated Toolkit cudart coexists safely
        # with any cudart torch has already loaded (see error-400 note in __init__).
        dll_paths = [
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\cudart64_13.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\cudart64_13.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\cudart64_13.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\cudart64_13.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cudart64_12.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\cudart64_12.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin\cudart64_12.dll",
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\cudart64_12.dll",
        ]
        last_path_err: OSError | None = None
        for dll_path in dll_paths:
            if os.path.exists(dll_path):
                try:
                    dll = ctypes.CDLL(dll_path, winmode=0)
                    self._log_dll_path(dll, dll_path)
                    return dll
                except OSError as e:
                    _logger.debug("Skipped %s: %s (winerror=%s)", dll_path, e, getattr(e, "winerror", None))
                    last_path_err = e
                    continue

        # Fallback: try by bare name — if cudart is already loaded in this process
        # (e.g., by torch), Windows returns the cached handle, sharing the same runtime
        # instance and CUDA context.  Probed in this order: prefer CUDA 13.x, then 12.x;
        # fall back to 11.x for systems that haven't migrated (TouchDesigner ships
        # cudart64_110.dll).  Probing 13 before 12 means a torch built against CUDA 13
        # (cudart64_13 already resident) is matched first, sharing its runtime instance.
        # Note: winmode is intentionally omitted here (unlike the absolute-path tier above
        # which uses winmode=0).  For bare-name loads we rely on Windows returning the
        # already-loaded handle from the process DLL cache — not a new DLL search — so
        # the winmode DLL-search-path flags are irrelevant.
        dll_names = ["cudart64_13.dll", "cudart64_12.dll", "cudart64_11.dll", "cudart64_110.dll"]
        last_name_err: OSError | None = None
        for name in dll_names:
            try:
                dll = ctypes.CDLL(name)
                self._log_dll_path(dll, name)
                return dll
            except OSError as e:
                _logger.debug("Skipped %s: %s (winerror=%s)", name, e, getattr(e, "winerror", None))
                last_name_err = e
                continue

        # Build a diagnostic message that includes the last OS error from each tier.
        # The ctypes reference notes that WinError 126 ("The specified module could not
        # be found") does NOT identify the *missing dependent DLL* — only the entry
        # point that failed to load.  Surface the winerror code so the user can run a
        # dependency tracer (e.g. Dependencies.exe or dumpbin /dependents).
        last_err = last_name_err or last_path_err
        winerror = getattr(last_err, "winerror", None)
        err_detail = f"\nLast OS error: {last_err} (winerror={winerror})" if last_err else ""
        hint_126 = (
            (
                "\nHint: winerror 126 means a *dependent* DLL of cudart was not found, "
                f"not cudart itself.  Run 'dumpbin /dependents {dll_names[0]}' (or whichever "
                "cudart64_*.dll your CUDA install ships) or open the DLL in Dependencies.exe "
                "to identify the missing dependency."
            )
            if winerror == 126
            else ""
        )
        raise CudaLinkError(
            "Could not load CUDA runtime. Please ensure CUDA 11.x, 12.x, or 13.x is installed.\n"
            f"Tried paths: {dll_paths}\n"
            f"Tried names: {dll_names}"
            f"{err_detail}{hint_126}"
        )

    @staticmethod
    def _log_dll_path(dll: ctypes.CDLL, hint: str) -> None:
        """Print the resolved filesystem path of a loaded DLL (Windows only).

        Always prints (not gated on debug level) so each TD process textport
        shows which cudart DLL it loaded — critical for diagnosing cross-process
        IPC handle mismatches when two TD instances pick different DLL versions.
        """
        if _kernel32 is None:
            print(f"[CUDAIPC] cudart loaded: {hint} (path resolution unavailable)", flush=True)
            return
        # dll._handle is an undocumented ctypes internal — guard it defensively so a
        # future ctypes change degrades the log line gracefully instead of raising.
        handle = getattr(dll, "_handle", None)
        if not isinstance(handle, int):
            print(f"[CUDAIPC] cudart loaded: {hint} (handle not available)", flush=True)
            return
        try:
            buf = ctypes.create_unicode_buffer(260)
            n = _kernel32.GetModuleFileNameW(ctypes.c_void_p(handle), buf, 260)
            if n == 0:
                # use_last_error=True on the WinDLL means ctypes captured the thread-local
                # error code before restoring it — surface it via WinError for diagnosis.
                err = ctypes.WinError(ctypes.get_last_error())
                print(f"[CUDAIPC] cudart loaded: {hint} (GetModuleFileNameW failed: {err})", flush=True)
            else:
                print(f"[CUDAIPC] cudart loaded: {buf.value}", flush=True)
        except OSError as e:
            print(f"[CUDAIPC] cudart loaded: {hint} (could not resolve path: {e})", flush=True)

    def _check_pointer_attributes_abi(self) -> None:
        """Log which cudaPointerAttributes layout the loaded runtime implies.

        cudaPointerAttributes changed shape between CUDA 12.x (24 bytes) and CUDA 13.x
        (56 bytes — added ``long reserved[8]``); see the ABI note on the struct
        definition in cuda_runtime_types.py. This binding's ctypes struct is sized to
        the newest layout known at the time this code was written (13.x). The
        `_abi_guard()` checks in that module only validate the ctypes definition
        against itself — they cannot detect a future runtime introducing yet another
        layout change. This method closes that blind spot by comparing the *actual
        loaded runtime's* version against the newest layout this binding knows about,
        and warns instead of silently risking a truncated/misaligned read.

        Must run after _setup_function_signatures() (cudaRuntimeGetVersion argtypes).
        """
        version = self.get_runtime_version()
        major = version // 1000
        if major >= 14:
            _logger.warning(
                "Loaded CUDA runtime version %d (major %d.x) is newer than any "
                "cudaPointerAttributes layout this binding has verified (checked "
                "through CUDA 13.x: 56-byte struct with reserved[8]). If NVIDIA changed "
                "the struct again in CUDA %d.x, pointer_get_attributes() may read a "
                "stale/misaligned result. Check driver_types.h for this runtime and "
                "update cuda_runtime_types.cudaPointerAttributes if the layout changed.",
                version,
                major,
                major,
            )
        else:
            _logger.debug(
                "Loaded CUDA runtime version %d implies cudaPointerAttributes layout: %s",
                version,
                "56 bytes (reserved[8], CUDA 13.x+)" if major >= 13 else "24 bytes (legacy, pre-13.x)",
            )

    def _load_driver_api(self) -> ctypes.CDLL | None:
        """Load nvcuda.dll (CUDA Driver API) and bind the symbols for contexts and the float16 kernel.

        Returns the loaded DLL, or None if unavailable (Linux, driver not installed).
        Failure is non-fatal: set_device() falls back to the runtime-API path.
        """
        try:
            drv = ctypes.CDLL("nvcuda.dll")
        except OSError:
            _logger.debug("nvcuda.dll unavailable; driver-API context switch will not be used")
            return None

        drv.cuInit.argtypes = [c_uint]
        drv.cuInit.restype = c_int
        drv.cuDeviceGet.argtypes = [POINTER(c_int), c_int]
        drv.cuDeviceGet.restype = c_int
        drv.cuDevicePrimaryCtxRetain.argtypes = [POINTER(c_void_p), c_int]
        drv.cuDevicePrimaryCtxRetain.restype = c_int
        drv.cuDevicePrimaryCtxRelease.argtypes = [c_int]
        drv.cuDevicePrimaryCtxRelease.restype = c_int
        drv.cuCtxGetCurrent.argtypes = [POINTER(c_void_p)]
        drv.cuCtxGetCurrent.restype = c_int
        drv.cuCtxSetCurrent.argtypes = [c_void_p]
        drv.cuCtxSetCurrent.restype = c_int
        drv.cuGetErrorString.argtypes = [c_int, POINTER(c_char_p)]
        drv.cuGetErrorString.restype = c_int
        drv.cuModuleLoadData.argtypes = [POINTER(c_void_p), c_char_p]
        drv.cuModuleLoadData.restype = c_int
        drv.cuModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
        drv.cuModuleGetFunction.restype = c_int
        drv.cuStreamGetCtx.argtypes = [CUDAStream_t, POINTER(c_void_p)]
        drv.cuStreamGetCtx.restype = c_int
        # function, grid x/y/z, block x/y/z, shared memory bytes, stream, parameters, extra
        drv.cuLaunchKernel.argtypes = [c_void_p, *[c_uint] * 7, CUDAStream_t, POINTER(c_void_p), POINTER(c_void_p)]
        drv.cuLaunchKernel.restype = c_int

        r = drv.cuInit(0)
        if r != 0:
            _logger.warning("cuInit returned %d; driver-API context switch will not be used", r)
            return None

        return drv

    def _setup_function_signatures(self) -> None:
        """Set argtypes and restype on each cudart function in _CUDART_SIGNATURES."""
        for name, argtypes, restype, _strict in _CUDART_SIGNATURES:
            fn = getattr(self.cudart, name)
            if argtypes is not None:
                fn.argtypes = list(argtypes)
            fn.restype = restype

        self._install_errcheck()

    def _install_errcheck(self) -> None:
        """Install ctypes errcheck on the cudart functions marked strict in _CUDART_SIGNATURES."""
        cudart = self.cudart

        def _strict_errcheck(result, func, _args):
            if result != 0:
                cstr = cudart.cudaGetErrorString(result)
                error_str = cstr.decode("utf-8") if cstr is not None else f"unknown error {result}"
                raise CudaIpcError(f"CUDA {func.__name__} failed: {error_str} (code {result})", code=result)
            return result

        for name, _argtypes, _restype, strict in _CUDART_SIGNATURES:
            if strict:
                getattr(cudart, name).errcheck = _strict_errcheck

    def check_error(self, result: int, operation: str) -> None:
        """Check CUDA error code and raise exception if failed.

        Args:
            result: CUDA error code
            operation: Description of the operation that failed

        Raises:
            RuntimeError: If result indicates an error
        """
        if result != CUDAError.SUCCESS:
            cstr = self.cudart.cudaGetErrorString(result)
            error_str = cstr.decode("utf-8") if cstr is not None else f"unknown error {result}"
            error_name = CUDAError.get_name(result)
            raise CudaIpcError(f"CUDA {operation} failed: {error_str} (error {result}: {error_name})", code=result)

    def peek_last_error(self) -> int:
        """Non-destructively read the thread-local sticky CUDA error.

        Returns SUCCESS (0) normally. A non-zero value means a prior async
        operation (memcpy, kernel) failed and the error was not yet consumed.
        Unlike cudaGetLastError this does NOT clear the latched error state.
        """
        return int(self.cudart.cudaPeekAtLastError())

    def clear_last_error(self) -> int:
        """Consume the thread-local latched CUDA error via cudaGetLastError.

        Returns the code that was cleared (0 if none). Call only after a caught,
        recovered failure so a non-sticky error does not trip check_sticky_error()
        on every later call; a truly sticky error (poisoned context) re-latches on
        the next CUDA call and is still reported there.
        """
        return int(self.cudart.cudaGetLastError())

    def check_sticky_error(self, context: str) -> None:
        """Warn and raise if a sticky CUDA error is latched from a prior async op.

        No-op when CUDALINK_STICKY_ERROR_CHECK=0. Enabled by default.
        Use peek_last_error() directly for the raw value without raising.
        """
        if not self._sticky_check_enabled:
            return
        code = int(self.cudart.cudaPeekAtLastError())
        if code != CUDAError.SUCCESS:
            cstr = self.cudart.cudaGetErrorString(code)
            error_str = cstr.decode("utf-8") if cstr is not None else f"unknown error {code}"
            _logger.warning(
                "Sticky CUDA error detected after %s: %s (code %d). "
                "The CUDA context is poisoned — restart the process. "
                "Set CUDALINK_STICKY_ERROR_CHECK=0 to disable this check.",
                context,
                error_str,
                code,
            )
            raise CudaIpcError(
                f"Sticky CUDA error after {context}: {error_str} (code {code}). "
                "The CUDA context is poisoned. Restart the process or set "
                "CUDALINK_STICKY_ERROR_CHECK=0 to disable this check.",
                code=code,
            )

    def host_register(self, ptr: int, size: int, flags: int = 0) -> None:
        """Page-lock an existing host allocation via cudaHostRegister.

        Args:
            ptr: Host pointer as integer (e.g., arr.ctypes.data)
            size: Number of bytes to register
            flags: Registration flags (0=default, 1=portable, 2=mapped, 4=write-combined)

        Raises:
            RuntimeError: If registration fails
        """
        self.cudart.cudaHostRegister(c_void_p(ptr), c_size_t(size), c_uint(flags))

    def host_unregister(self, ptr: int) -> None:
        """Unregister a page-locked host allocation registered with host_register().

        Args:
            ptr: Host pointer as integer (same value passed to host_register())

        Raises:
            RuntimeError: If unregistration fails
        """
        self.cudart.cudaHostUnregister(c_void_p(ptr))

    # High-level API

    def malloc(self, size: int) -> c_void_p:
        """Allocate GPU memory.

        Args:
            size: Number of bytes to allocate

        Returns:
            Device pointer to allocated memory

        Raises:
            RuntimeError: If allocation fails
        """
        dev_ptr = c_void_p()
        self.cudart.cudaMalloc(byref(dev_ptr), size)
        return dev_ptr

    def free(self, dev_ptr: c_void_p) -> None:
        """Free GPU memory.

        Args:
            dev_ptr: Device pointer to free

        Raises:
            RuntimeError: If free fails
        """
        self.cudart.cudaFree(dev_ptr)

    def _check_drv(self, result: int, operation: str) -> None:
        """Check a driver-API (CUresult) return code and raise if non-zero.

        Driver-API errors are a different code space than cudart's cudaError_t, so
        they're decoded via the driver's own cuGetErrorString — cudart's errcheck
        (installed only on cudart symbols; see _install_errcheck) never covers
        these calls, and previously their return values were silently discarded.
        """
        if result == 0:  # CUDA_SUCCESS
            return
        assert self._drv is not None  # noqa: S101  # only called from branches already gated on _drv
        pstr = c_char_p()
        rc = self._drv.cuGetErrorString(c_int(result), byref(pstr))
        error_str = pstr.value.decode("utf-8") if rc == 0 and pstr.value is not None else f"unknown error {result}"
        raise CudaIpcError(f"CUDA driver {operation} failed: {error_str} (code {result})", code=result)

    def set_device(self, device: int) -> int:
        """Switch the calling thread to the device's CUDA primary context.

        Uses the driver API (nvcuda.dll) to save the current context and install
        the primary context, ensuring cudaMalloc allocates in a context whose IPC
        handles are portable to other processes.

        On systems where nvcuda.dll is unavailable, falls back to the runtime-API
        cudaSetDevice (handles the empty-driver-stack case only).

        Returns an opaque integer token for restore_context(). The caller must
        call restore_context() after the allocation block is complete.
        """
        if self._drv is not None:
            cu_dev = c_int()
            self._check_drv(self._drv.cuDeviceGet(byref(cu_dev), device), "cuDeviceGet")
            saved_ctx = c_void_p()
            self._check_drv(self._drv.cuCtxGetCurrent(byref(saved_ctx)), "cuCtxGetCurrent")
            primary_ctx = c_void_p()
            self._check_drv(self._drv.cuDevicePrimaryCtxRetain(byref(primary_ctx), cu_dev), "cuDevicePrimaryCtxRetain")
            # Only push once the retain has actually succeeded — a failed retain must never
            # be released later, and a stack (rather than a scalar) lets nested
            # set_device()/restore_context() pairs unwind in the correct LIFO order.
            self._retained_ctx_stack.append(device)
            try:
                self._check_drv(self._drv.cuCtxSetCurrent(primary_ctx), "cuCtxSetCurrent")
            except RuntimeError:
                # Context install failed after a successful retain — release it now since
                # restore_context() will never be called for this failed attempt.
                self._retained_ctx_stack.pop()
                with contextlib.suppress(RuntimeError, OSError):
                    self._drv.cuDevicePrimaryCtxRelease(cu_dev)
                raise
            return saved_ctx.value or 0
        # Fallback: runtime API only — effective when driver-API stack is empty
        self.cudart.cudaSetDevice(c_int(device))
        return 0

    def restore_context(self, token: int) -> None:
        """Restore the driver-API context saved by the preceding set_device() call.

        token is the value returned by set_device(). No-op if the driver API was
        unavailable (token will be 0 and self._drv will be None).
        """
        if self._drv is not None:
            self._check_drv(self._drv.cuCtxSetCurrent(c_void_p(token if token else None)), "cuCtxSetCurrent")
            if self._retained_ctx_stack:
                # LIFO: release the device retained by the most recent unmatched set_device().
                device = self._retained_ctx_stack.pop()
                self._check_drv(self._drv.cuDevicePrimaryCtxRelease(c_int(device)), "cuDevicePrimaryCtxRelease")

    def load_float16_kernel(self, stream: CUDAStream_t) -> c_void_p:
        """Return the kernel of float16_to_float32() for the CUDA context of ``stream``.

        A kernel works only with streams of the context that it was loaded in, and other code in the
        process (TouchDesigner, a plugin) can make another context current between two connects. So
        there is one kernel per context. The first load in a context compiles it, which takes some ms:
        a receiver calls this at the connect and not at the first frame.

        Raises:
            CudaIpcError: without the driver API (nvcuda.dll), or if the driver cannot compile it.
        """
        if self._drv is None:
            raise CudaIpcError("The float16 conversion needs the CUDA driver API (nvcuda.dll)")
        context = c_void_p()
        self._check_drv(self._drv.cuStreamGetCtx(stream, byref(context)), "cuStreamGetCtx")
        kernel = self._float16_kernels.get(context.value)
        if kernel is not None:
            return kernel
        module, kernel, before = c_void_p(), c_void_p(), c_void_p()
        self._check_drv(self._drv.cuCtxGetCurrent(byref(before)), "cuCtxGetCurrent")
        self._check_drv(self._drv.cuCtxSetCurrent(context), "cuCtxSetCurrent")
        try:
            self._check_drv(self._drv.cuModuleLoadData(byref(module), _FLOAT16_KERNEL_PTX), "cuModuleLoadData")
            self._check_drv(
                self._drv.cuModuleGetFunction(byref(kernel), module, b"float16_to_float32"), "cuModuleGetFunction"
            )
        finally:
            self._drv.cuCtxSetCurrent(before)
        self._float16_kernels[context.value] = kernel
        return kernel

    def float16_to_float32(self, dst: c_void_p, src: c_void_p, count: int, stream: CUDAStream_t) -> None:
        """Enqueue the conversion of ``count`` float16 values at src to float32 at dst, on the GPU.

        Args:
            dst: Device pointer to count * 4 bytes
            src: Device pointer to count * 2 bytes
            count: Number of values, at least 1 (not bytes)
            stream: The conversion is ordered with the other work of this stream

        Raises:
            CudaIpcError: if the kernel cannot load or start
        """
        kernel = self.load_float16_kernel(stream)
        assert self._drv is not None  # noqa: S101  # load_float16_kernel() raised otherwise
        values = (c_uint64(dst.value or 0), c_uint64(src.value or 0), c_uint64(count))
        params = (c_void_p * len(values))(*(ctypes.addressof(value) for value in values))
        blocks = (count + _KERNEL_BLOCK - 1) // _KERNEL_BLOCK
        self._check_drv(
            self._drv.cuLaunchKernel(kernel, blocks, 1, 1, _KERNEL_BLOCK, 1, 1, 0, stream, params, None),
            "cuLaunchKernel",
        )

    def malloc_host(self, size: int) -> c_void_p:
        """Allocate pinned (page-locked) host memory via cudaMallocHost.

        Pinned memory enables direct DMA for D2H transfers, eliminating the
        CUDA driver's internal staging copy that pageable memory requires.

        Note: this project is single-GPU by construction (get_cuda_runtime rejects
        a second device). Multi-GPU would require cudaHostAlloc with
        cudaHostAllocPortable for cross-device visibility (Handbook §5.1).

        Args:
            size: Number of bytes to allocate

        Returns:
            Host pointer to pinned memory

        Raises:
            RuntimeError: If allocation fails
        """
        ptr = c_void_p()
        self.cudart.cudaMallocHost(byref(ptr), size)
        return ptr

    def free_host(self, ptr: c_void_p) -> None:
        """Free pinned host memory allocated with malloc_host().

        Args:
            ptr: Host pointer to free

        Raises:
            RuntimeError: If free fails
        """
        self.cudart.cudaFreeHost(ptr)

    def memcpy(self, dst: c_void_p, src: c_void_p, count: int, kind: int) -> None:
        """Copy memory (device-to-device, host-to-device, or device-to-host).

        Args:
            dst: Destination pointer
            src: Source pointer
            count: Number of bytes to copy
            kind: MemcpyKind value (e.g. MemcpyKind.DEVICE_TO_DEVICE)

        Raises:
            RuntimeError: If copy fails
        """
        self.cudart.cudaMemcpy(dst, src, count, kind)

    def ipc_get_mem_handle(self, dev_ptr: c_void_p) -> cudaIpcMemHandle_t:
        """Get IPC handle for GPU memory.

        This handle can be transferred to another process via SharedMemory
        or other IPC mechanism.

        Args:
            dev_ptr: Device pointer to export

        Returns:
            IPC handle (64 bytes)

        Raises:
            RuntimeError: If export fails
        """
        handle = cudaIpcMemHandle_t()
        self.cudart.cudaIpcGetMemHandle(byref(handle), dev_ptr)
        return handle

    def ipc_open_mem_handle(self, handle: cudaIpcMemHandle_t, flags: int = IPC_MEM_LAZY_ENABLE_PEER_ACCESS) -> c_void_p:
        """Open IPC handle to access GPU memory from another process.

        Args:
            handle: IPC handle received from another process
            flags: IPC flags (IPC_MEM_LAZY_ENABLE_PEER_ACCESS = cudaIpcMemLazyEnablePeerAccess)

        Returns:
            Device pointer to shared memory

        Raises:
            RuntimeError: If opening fails
        """
        # Guard against ctypes class-identity mismatch: in TD's bare-name import namespace
        # the caller's cudaIpcMemHandle_t may be a *different* class object than the one bound
        # into argtypes (two independent imports of cuda_link.cuda_runtime_types, e.g. a
        # CUDARuntimeTypes mirror Text DAT loaded alongside the library-mode package).
        # ctypes validates by class identity, not structural equivalence, so the call would
        # raise ArgumentError. Rebuild from raw bytes into THIS module's class — POD, 64 bytes.
        if not isinstance(handle, cudaIpcMemHandle_t):
            handle = cudaIpcMemHandle_t.from_buffer_copy(bytes(handle))
        dev_ptr = c_void_p()
        self.cudart.cudaIpcOpenMemHandle(byref(dev_ptr), handle, flags)
        return dev_ptr

    def ipc_close_mem_handle(self, dev_ptr: c_void_p) -> None:
        """Close IPC memory handle.

        Args:
            dev_ptr: Device pointer obtained from ipc_open_mem_handle()

        Raises:
            RuntimeError: If closing fails
        """
        self.cudart.cudaIpcCloseMemHandle(dev_ptr)

    def synchronize(self) -> None:
        """Synchronize all CUDA operations on current device.

        Raises:
            RuntimeError: If synchronization fails
        """
        self.cudart.cudaDeviceSynchronize()

    # CUDA Event API (for async synchronization)

    def create_ipc_event(self) -> CUDAEvent_t:
        """Create CUDA event suitable for IPC (interprocess communication).

        Returns:
            Event handle for cross-process synchronization

        Raises:
            RuntimeError: If event creation fails
        """
        event = CUDAEvent_t()
        # cudaEventInterprocess (4) | cudaEventDisableTiming (2) = 6
        # NVIDIA requires cudaEventDisableTiming when using cudaEventInterprocess
        self.cudart.cudaEventCreateWithFlags(byref(event), 6)
        return event

    def record_event(self, event: CUDAEvent_t, stream: CUDAStream_t | None = None) -> None:
        """Record event on specified stream (or default stream).

        Args:
            event: Event handle to record
            stream: CUDA stream (None = default stream)

        Raises:
            RuntimeError: If event recording fails
        """
        # Convert None to CUDA default stream (0) for ctypes compatibility
        if stream is None:
            stream = CUDAStream_t(0)
        self.cudart.cudaEventRecord(event, stream)

    def record_event_external(self, event: CUDAEvent_t, stream: CUDAStream_t) -> None:
        """Record event on stream using CUDA_EVENT_RECORD_EXTERNAL flag.

        Required when recording an IPC/interprocess event inside a stream-capture
        region — plain record_event() fails with cudaErrorStreamCaptureUnsupported
        (code 900).  The External flag causes the record to be captured as an
        external event-record graph node rather than an in-graph synchronisation
        node, allowing the resulting IPC event to fire when the graph is launched.

        Args:
            event: Event handle to record (typically an IPC event from create_ipc_event).
            stream: CUDA stream.  Must not be None when capturing.

        Raises:
            RuntimeError: If event recording fails.
        """
        self.cudart.cudaEventRecordWithFlags(event, stream, CUDA_EVENT_RECORD_EXTERNAL)

    def query_event(self, event: CUDAEvent_t) -> bool:
        """Query if event has completed (non-blocking).

        Args:
            event: Event handle to query

        Returns:
            True if event completed, False if still pending

        Raises:
            RuntimeError: If query fails with unexpected error
        """
        result = self.cudart.cudaEventQuery(event)
        if result == CUDAError.SUCCESS:
            return True
        elif result == CUDAError.NOT_READY:
            return False
        self.check_error(result, "cudaEventQuery")
        return False

    def cudart_event_query_fn_ptr(self) -> int:
        """Raw address of the cudaEventQuery symbol this wrapper resolved, as an int.

        Lets other in-process code (e.g. the native wait-backend extension, R5) call the SAME
        loaded cudart instance directly, instead of independently rediscovering
        it via a bare-name GetModuleHandle. That rediscovery is unsafe: this
        process can have more than one same-named cudart DLL loaded from
        different directories (e.g. one pulled in transitively by torch, one
        loaded here via an explicit full path — see _load_cuda_runtime()), and
        Windows does not guarantee which instance a bare-name GetModuleHandle
        lookup returns. Diagnosed 2026-07-04 (PLAN-002 R5): a native module
        that resolved the wrong instance queried a foreign runtime's internal
        state and silently misreported a pending event as complete.
        """
        return ctypes.cast(self.cudart.cudaEventQuery, ctypes.c_void_p).value or 0

    def wait_event(self, event: CUDAEvent_t) -> None:
        """Wait for event to complete (blocking).

        Args:
            event: Event handle to wait on

        Raises:
            RuntimeError: If wait fails
        """
        self.cudart.cudaEventSynchronize(event)

    def ipc_get_event_handle(self, event: CUDAEvent_t) -> cudaIpcEventHandle_t:
        """Get IPC handle for event (for cross-process signaling).

        Args:
            event: Event created with create_ipc_event()

        Returns:
            IPC event handle (64 bytes)

        Raises:
            RuntimeError: If export fails
        """
        handle = cudaIpcEventHandle_t()
        self.cudart.cudaIpcGetEventHandle(byref(handle), event)
        return handle

    def ipc_open_event_handle(self, handle: cudaIpcEventHandle_t) -> CUDAEvent_t:
        """Open IPC event handle from another process.

        Args:
            handle: IPC event handle received from another process

        Returns:
            Event handle for this process

        Raises:
            RuntimeError: If opening fails
        """
        # Same class-identity guard as ipc_open_mem_handle — see note there.
        if not isinstance(handle, cudaIpcEventHandle_t):
            handle = cudaIpcEventHandle_t.from_buffer_copy(bytes(handle))
        event = CUDAEvent_t()
        self.cudart.cudaIpcOpenEventHandle(byref(event), handle)
        return event

    def destroy_event(self, event: CUDAEvent_t) -> None:
        """Destroy CUDA event.

        Args:
            event: Event handle to destroy

        Raises:
            RuntimeError: If destruction fails
        """
        self.cudart.cudaEventDestroy(event)

    def create_timing_event(self) -> CUDAEvent_t:
        """Create CUDA event suitable for GPU timing (NOT for IPC).

        Returns:
            Event handle for GPU-accurate timing measurements

        Raises:
            RuntimeError: If event creation fails

        Note:
            This creates an event with timing enabled (flags=0).
            Use this for benchmarking, NOT for IPC synchronization.
            IPC events require cudaEventDisableTiming flag.
        """
        event = CUDAEvent_t()
        # flags=0 enables timing (no cudaEventDisableTiming, no cudaEventInterprocess)
        self.cudart.cudaEventCreateWithFlags(byref(event), 0)
        return event

    def create_sync_event(self) -> CUDAEvent_t:
        """Create CUDA event optimized for stream ordering (NOT timing, NOT IPC).

        Returns:
            Event handle for use with stream_wait_event() ordering

        Raises:
            RuntimeError: If event creation fails

        Note:
            Uses cudaEventDisableTiming (0x02). Per NVIDIA docs this provides
            best performance when used with cudaStreamWaitEvent() and
            cudaEventQuery() — removes per-record timing instrumentation overhead.
            Do not use with event_elapsed_time(); use create_timing_event() for that.
        """
        event = CUDAEvent_t()
        # cudaEventDisableTiming = 0x02 — optimal for ordering-only events
        self.cudart.cudaEventCreateWithFlags(byref(event), 0x02)
        return event

    def event_elapsed_time(self, start: CUDAEvent_t, end: CUDAEvent_t) -> float:
        """Get elapsed GPU time between two events.

        Args:
            start: Starting event (must be recorded before end event)
            end: Ending event

        Returns:
            Elapsed time in milliseconds (GPU-measured)

        Raises:
            RuntimeError: If elapsed time query fails

        Note:
            Both events must have timing enabled (created with create_timing_event).
            Events with cudaEventDisableTiming flag cannot be used for timing.
        """
        elapsed_ms = c_float()
        self.cudart.cudaEventElapsedTime(byref(elapsed_ms), start, end)
        return elapsed_ms.value

    def get_device(self) -> int:
        """Return the CUDA device index currently bound to this context.

        Returns:
            Integer device index (matches self.device if context is healthy)

        Raises:
            RuntimeError: If query fails
        """
        device = c_int()
        self.cudart.cudaGetDevice(byref(device))
        return device.value

    def create_stream(self, flags: int = StreamFlags.NON_BLOCKING) -> CUDAStream_t:
        """Create CUDA stream with specified flags.

        Args:
            flags: Stream creation flags. Default StreamFlags.NON_BLOCKING (cudaStreamNonBlocking)

        Returns:
            CUDAStream_t: Opaque stream handle

        Raises:
            RuntimeError: If stream creation fails
        """
        stream = CUDAStream_t()
        self.cudart.cudaStreamCreateWithFlags(byref(stream), flags)
        return stream

    def create_stream_with_priority(
        self, flags: int = StreamFlags.NON_BLOCKING, priority: int | None = None
    ) -> CUDAStream_t:
        """Create CUDA stream at the specified (or highest available) priority.

        On CUDA, stream priority is an integer where a smaller value means
        higher priority. cudaDeviceGetStreamPriorityRange returns [least, greatest]
        where greatest is the most-negative value — i.e., the highest priority.

        Args:
            flags: Stream flags. Default StreamFlags.NON_BLOCKING (cudaStreamNonBlocking).
            priority: Stream priority. None means use highest available (greatest).

        Returns:
            CUDAStream_t: Opaque stream handle

        Raises:
            RuntimeError: If stream creation fails
        """
        if priority is None:
            least = c_int()
            greatest = c_int()
            self.cudart.cudaDeviceGetStreamPriorityRange(byref(least), byref(greatest))
            priority = greatest.value
        stream = CUDAStream_t()
        self.cudart.cudaStreamCreateWithPriority(byref(stream), flags, priority)
        return stream

    def destroy_stream(self, stream: CUDAStream_t) -> None:
        """Destroy CUDA stream.

        Args:
            stream: Stream handle to destroy

        Raises:
            RuntimeError: If destruction fails
        """
        self.cudart.cudaStreamDestroy(stream)

    def stream_wait_event(self, stream: CUDAStream_t, event: CUDAEvent_t, flags: int = 0) -> None:
        """Make stream wait on event (GPU-side, non-blocking to CPU).

        Args:
            stream: Stream to wait
            event: Event to wait for
            flags: Wait flags (default 0)

        Raises:
            RuntimeError: If wait enqueue fails
        """
        self.cudart.cudaStreamWaitEvent(stream, event, flags)

    def stream_synchronize(self, stream: CUDAStream_t) -> None:
        """Wait for all operations on stream to complete (CPU-blocking).

        Args:
            stream: Stream to synchronize

        Raises:
            RuntimeError: If synchronization fails
        """
        self.cudart.cudaStreamSynchronize(stream)

    def memcpy_async(self, dst: c_void_p, src: c_void_p, count: int, kind: int, stream: CUDAStream_t) -> None:
        """Asynchronous memory copy on a stream.

        Args:
            dst: Destination pointer
            src: Source pointer
            count: Number of bytes to copy
            kind: MemcpyKind value (e.g. MemcpyKind.DEVICE_TO_DEVICE)
            stream: CUDA stream for async operation

        Raises:
            RuntimeError: If async copy enqueue fails
        """
        self.cudart.cudaMemcpyAsync(dst, src, count, kind, stream)

    def mem_get_info(self) -> tuple[int, int]:
        """Get free and total device memory in bytes.

        Returns:
            Tuple of (free_bytes, total_bytes)

        Raises:
            RuntimeError: If query fails
        """
        free = c_size_t()
        total = c_size_t()
        self.cudart.cudaMemGetInfo(byref(free), byref(total))
        return free.value, total.value

    def stream_query(self, stream: CUDAStream_t) -> bool:
        """Non-blocking check if all operations on stream have completed.

        Args:
            stream: CUDA stream to query

        Returns:
            True if all stream operations have completed, False if still executing

        Raises:
            RuntimeError: If query fails with an error other than cudaErrorNotReady
        """
        result = self.cudart.cudaStreamQuery(stream)
        if result == CUDAError.SUCCESS:
            return True
        if result == CUDAError.NOT_READY:
            return False
        self.check_error(result, "cudaStreamQuery")
        return False  # unreachable

    def pointer_get_attributes(self, ptr: int) -> cudaPointerAttributes:
        """Query memory type and owning device for a GPU pointer.

        Args:
            ptr: GPU pointer as integer (e.g., tensor.data_ptr())

        Returns:
            cudaPointerAttributes with .type (2=device, 3=managed) and .device (GPU index)

        Raises:
            RuntimeError: If query fails (e.g., unregistered host pointer passed)

        Note:
            The out-param buffer is deliberately sized to the largest known
            cudaPointerAttributes layout (CUDA 13.x's 56-byte struct — see the
            ABI note on the class) rather than the loaded cudart's actual layout,
            since this wrapper does not branch on runtime version here. An older
            cudart simply writes fewer bytes into a larger buffer, which is safe.
        """
        attrs = cudaPointerAttributes()
        self.cudart.cudaPointerGetAttributes(byref(attrs), c_void_p(ptr))
        return attrs

    def device_can_access_peer(self, device: int, peer_device: int) -> bool:
        """Check if device can directly access peer_device memory via IPC/NVLink.

        Useful for validating multi-GPU setups before attempting IPC handle operations.
        On single-GPU systems or systems without peer access, cudaIpcOpenMemHandle
        may fall back to slower paths without warning.

        Args:
            device: Source device ID
            peer_device: Target peer device ID

        Returns:
            True if direct peer access is available, False otherwise

        Raises:
            RuntimeError: If query fails
        """
        can_access = c_int(0)
        self.cudart.cudaDeviceCanAccessPeer(byref(can_access), device, peer_device)
        return bool(can_access.value)

    # --- cudaHostAlloc (explicit-flags alternative to cudaMallocHost) ---

    def malloc_host_alloc(self, size: int, flags: int = HOST_ALLOC_PORTABLE) -> c_void_p:
        """Allocate pinned host memory via cudaHostAlloc with explicit flags.

        Unlike malloc_host() which calls cudaMallocHost (no flags), this lets
        callers pass HOST_ALLOC_PORTABLE (cudaHostAllocPortable) to make the
        allocation visible from any CUDA context in the process — useful when
        PyTorch and CuPy share the same process.

        Args:
            size:  Number of bytes to allocate.
            flags: OR-combination of:
                   HOST_ALLOC_PORTABLE (cudaHostAllocPortable = 0x01, cross-context visibility)
                   cudaHostAllocMapped      = 0x02 (map into device address space)
                   cudaHostAllocWriteCombined = 0x04 (WC; fast write, slow CPU read)

        Returns:
            Host pointer to allocated pinned memory.

        Raises:
            RuntimeError: If allocation fails.
        """
        ptr = c_void_p()
        self.cudart.cudaHostAlloc(byref(ptr), c_size_t(size), c_uint(flags))
        return ptr

    # --- Phase 0: device attribute query ---

    def get_device_attribute(self, attr: int, device: int | None = None) -> int:
        """Query a cudaDeviceAttr value for a given device.

        Common attrs (see cuda_runtime_types.py):
            CUDA_DEV_ATTR_ASYNC_ENGINE_COUNT (40) — number of DMA copy engines
            CUDA_DEV_ATTR_IPC_EVENT_SUPPORT (125) — 0 if CUDA IPC events are unsupported

        Args:
            attr:   cudaDeviceAttr integer constant.
            device: GPU device index. Defaults to self.device.

        Returns:
            Integer attribute value.

        Raises:
            RuntimeError: If query fails.
        """
        if device is None:
            device = self.device
        value = c_int()
        self.cudart.cudaDeviceGetAttribute(byref(value), c_int(attr), c_int(device))
        return value.value

    def check_ipc_capability(self, device: int | None = None) -> str | None:
        """Probe whether this device/driver combination supports CUDA IPC.

        NVIDIA documents the legacy ``cudaIpc*`` API as Linux-only, and on Windows
        as supported only under the TCC driver model (see the ``simpleIPC`` sample,
        which gates on ``prop.tccDriver``). cuda-link runs it on Windows WDDM, which
        works in practice — see docs/adr/0004-legacy-cuda-ipc-over-vmm.md — but is
        outside NVIDIA's documented support envelope. This method does NOT fail on
        WDDM; that is this project's normal, supported-by-evidence configuration.

        It raises only when the driver reports CUDA IPC events as flatly
        unsupported for this device (cudaDevAttrIpcEventSupport == 0) — an
        unambiguous "this cannot work here" signal, as opposed to the
        undocumented-but-working WDDM configuration.

        This probe is purely diagnostic and must never abort exporter initialization
        on its own: cudaDevAttrIpcEventSupport (125) is a CUDA 12.0+ attribute (the
        loader also accepts an 11.x cudart — see _load_cuda_runtime(), and TouchDesigner
        ships cudart64_110.dll), so the query is version-gated, and any unexpected query
        failure degrades to a logged note rather than propagating.

        Args:
            device: GPU device index. Defaults to self.device.

        Returns:
            A one-line diagnostic to log (present on Windows, or when the query was
            skipped/failed, to give context if a later cudaIpc* call fails with error
            400/801), or None if there is nothing noteworthy to report (e.g. non-Windows
            with a successful query).

        Raises:
            CudaIpcError: If cudaDevAttrIpcEventSupport reports 0 for this device.
        """
        if device is None:
            device = self.device

        try:
            runtime_version = self.get_runtime_version()
        except (RuntimeError, OSError) as exc:
            _logger.debug("check_ipc_capability: get_runtime_version() failed: %s", exc)
            runtime_version = 0

        if runtime_version < CUDART_IPC_EVENT_SUPPORT_MIN_VERSION:
            return (
                f"CUDA IPC capability probe skipped: runtime version {runtime_version} predates "
                f"cudaDevAttrIpcEventSupport (added in CUDA {CUDART_IPC_EVENT_SUPPORT_MIN_VERSION}). "
                "If IPC calls fail with error 400 (cudaErrorInvalidResourceHandle) or 801 "
                "(cudaErrorNotSupported), this older runtime is a plausible cause."
            )

        try:
            support = self.get_device_attribute(CUDA_DEV_ATTR_IPC_EVENT_SUPPORT, device)
        except CudaIpcError as exc:
            _logger.debug("check_ipc_capability: cudaDevAttrIpcEventSupport query failed: %s", exc)
            return (
                f"CUDA IPC capability probe: could not query cudaDevAttrIpcEventSupport for "
                f"device {device} on runtime {runtime_version} ({exc}). Continuing without this "
                "diagnostic; if IPC calls fail with error 400 or 801, this is a plausible cause."
            )

        if support == 0:
            raise CudaIpcError(
                f"CUDA device {device} reports cudaDevAttrIpcEventSupport=0 — this GPU/driver "
                "combination does not support CUDA IPC events, so cuda-link cannot function on "
                "it. NVIDIA documents legacy CUDA IPC as Linux-only, or Windows-TCC-only; this "
                "project's Windows-WDDM support is an undocumented-but-validated configuration "
                "(see docs/adr/0004-legacy-cuda-ipc-over-vmm.md) — if you are on WDDM and still "
                "see this, the failure is specific to this device/driver, not the OS mode."
            )
        if os.name == "nt":
            return (
                f"CUDA IPC capability probe: device {device} reports IPC event support. Running "
                "on Windows — NVIDIA documents legacy CUDA IPC as Linux-only / Windows-TCC-only; "
                "cuda-link relies on Windows-WDDM behaviour that works in practice but is outside "
                "NVIDIA's documented support envelope (see docs/adr/0004-legacy-cuda-ipc-over-vmm.md). "
                "If IPC calls fail with error 400 (cudaErrorInvalidResourceHandle) or 801 "
                "(cudaErrorNotSupported), this undocumented-support gap is the most likely cause."
            )
        return None


# Global singleton instance (lazy initialization)
_cuda_runtime: CUDARuntimeAPI | None = None


def get_cuda_runtime(device: int = 0) -> CUDARuntimeAPI:
    """Get global CUDA runtime instance (singleton).

    The singleton is created on first call. Subsequent calls with a *different*
    device index will raise RuntimeError — a single process context can only
    be bound to one device via this shared-cudart pattern.

    Args:
        device: CUDA device index (default 0). Must match across all callers
                within the same process.

    Returns:
        CUDARuntimeAPI: Global CUDA runtime wrapper

    Raises:
        RuntimeError: If called with a device index that conflicts with the
                      already-initialized singleton.
    """
    global _cuda_runtime
    if _cuda_runtime is None:
        _cuda_runtime = CUDARuntimeAPI(device=device)
    elif _cuda_runtime.device != device:
        raise CudaLinkError(
            f"CUDA runtime singleton was initialized for device {_cuda_runtime.device}, "
            f"but caller requested device {device}. A single process can only bind to "
            "one device via the shared-cudart singleton. Create a separate "
            "CUDARuntimeAPI(device=...) instance for multi-device use."
        )
    return _cuda_runtime
