# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
cuda-link - Zero-copy GPU texture sharing between processes via CUDA IPC.

This package links TouchDesigner and Python processes using CUDA Inter-Process
Communication for zero-copy GPU texture transfer. Supports PyTorch (GPU tensors),
CuPy (GPU arrays), and NumPy (CPU arrays) output modes.
"""

from ._cuda_adapters import CTypesCUDAAdapter, FakeCUDAAdapter
from ._exporter_port import CudaPort, ExportPolicy, FrameOutcome, FrameSpec, GpuFrame
from ._importer_port import ImporterCudaPort, ImportOutcome, ImportPolicy, ImportResult, ImportSpec
from .cuda_ipc_importer import CUPY_AVAILABLE, NUMPY_AVAILABLE, TORCH_AVAILABLE, CUDAIPCImporter
from .cuda_ipc_wrapper import CUDARuntimeAPI, get_cuda_runtime
from .exporter import Exporter
from .importer import Format, Importer, IPCConnection
from .nvml_observer import NVML_AVAILABLE, NVMLObserver
from .sender_directory import SenderInfo, SenderKind, list_senders
from .shm_protocol import (
    AcquireResult,
    DtypeCodec,
    Metadata,
    SHMLayout,
    SlotState,
    acquire_slot,
    publish_frame,
)

__version__ = "2.6.1"
# The lowest CUDALinkBootstrap.MIRROR_VERSION (TD glue version) this package still supports
# (ADR-0018). Raise it only when a release breaks older TD glue; a protocol break bumps the
# major instead. CUDALinkBootstrap reads this line from disk without importing the package.
__td_glue_min__ = "2.0.0"
__all__ = [
    # Exporter API (v1.5.0+)
    "Exporter",
    "FrameSpec",
    "ExportPolicy",
    "GpuFrame",
    "FrameOutcome",
    "CudaPort",
    # Sender directory (v2.5.0+)
    "list_senders",
    "SenderInfo",
    "SenderKind",
    # Importer API (v1.5.x)
    "Importer",
    "IPCConnection",
    "Format",
    "ImportSpec",
    "ImportPolicy",
    "ImportResult",
    "ImportOutcome",
    "ImporterCudaPort",
    # Adapters (satisfies both CudaPort and ImporterCudaPort)
    "CTypesCUDAAdapter",
    "FakeCUDAAdapter",
    # deprecated — CUDAIPCImporter removed in v1.8.0; migrate to Importer.open(ImportSpec(...))
    "CUDAIPCImporter",
    # infrastructure / low-level symbols
    "CUDARuntimeAPI",
    "get_cuda_runtime",
    "CUPY_AVAILABLE",
    "NUMPY_AVAILABLE",
    "TORCH_AVAILABLE",
    "NVML_AVAILABLE",
    "NVMLObserver",
    "AcquireResult",
    "DtypeCodec",
    "Metadata",
    "SHMLayout",
    "SlotState",
    "acquire_slot",
    "publish_frame",
]
