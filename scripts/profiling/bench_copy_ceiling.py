"""
bench_copy_ceiling.py — raw copy speed of this PC (the hardware ceiling).

Copies GPU to host (pinned), host to GPU and GPU to GPU (same GPU) in one process,
with no IPC and no cuda-link protocol, so that cuda-link's numbers can be compared
with what the PC can do. One 256 MiB copy per direction gives the peak.

Two times per copy:
  gpu   between two CUDA events around the copy, on the GPU's clock
  wall  from the enqueue to the end of the wait, on the CPU's clock
wall minus gpu is the cost of the submission and the wait (WDDM on Windows).
GB/s (1 GB = 1e9 bytes) comes from the gpu median, "best" from the fastest copy.
Other load on the PC only makes a copy slower, and GPU to host suffers most: compare
"best" between runs, and read the median as the speed under the load of the moment.

A small untimed copy runs before each sample, because an idle GPU adds about 100 us
("Hot vs cold L2" in docs/BENCHMARKS.md).

With the optional "nvml" extra, the script also reads the PCIe link during a copy
(an idle link slows down). For a deeper check of a PC, use NVIDIA's nvbandwidth.

Usage:
    # All sizes, uint8 and float32, and the 256 MiB peak:
    python scripts/profiling/bench_copy_ceiling.py

    # One size:
    python scripts/profiling/bench_copy_ceiling.py --resolution 1080p --dtype float32

    # Only the 256 MiB peak:
    python scripts/profiling/bench_copy_ceiling.py --resolution peak
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from statistics import median, quantiles

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from cuda_link.cuda_ipc_wrapper import CUDARuntimeAPI, get_cuda_runtime  # noqa: E402
from cuda_link.cuda_runtime_types import MemcpyKind  # noqa: E402

WARMUP_COPIES = 30
WAKE_BYTES = 4096
PEAK_BYTES = 256 * 1024 * 1024
# About 170 ms of copies at 25 GB/s: enough time for the link to leave its idle speed.
LINK_PROBE_COPIES = 16

RESOLUTIONS = {
    "512": (512, 512, 4),
    "1080p": (1080, 1920, 4),
    "4k": (2160, 3840, 4),
}
DTYPE_BYTES = {"uint8": 1, "float32": 4}

# cudaDeviceAttr values
_ATTR_PCI_BUS_ID = 33
_ATTR_PCI_DEVICE_ID = 34
_ATTR_PCI_DOMAIN_ID = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _percentile(values: list[float], p: int) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return quantiles(values, n=100)[p - 1]


def _gb_per_s(nbytes: int, us: float) -> float:
    return nbytes / us / 1e3 if us > 0 else 0.0


class _Resources:
    """Every CUDA object of the run. close() frees all of them, also after an error."""

    def __init__(self, cuda: CUDARuntimeAPI) -> None:
        self.cuda = cuda
        self._cleanup: list[tuple[str, Callable[[], None]]] = []

    def __enter__(self) -> _Resources:
        try:
            self._allocate()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _allocate(self) -> None:
        cuda = self.cuda
        self.host = cuda.malloc_host_alloc(PEAK_BYTES)
        self._cleanup.append(("host buffer", lambda: cuda.free_host(self.host)))
        ctypes.memset(self.host, 42, PEAK_BYTES)
        self.dev_a = cuda.malloc(PEAK_BYTES)
        self._cleanup.append(("device buffer A", lambda: cuda.free(self.dev_a)))
        self.dev_b = cuda.malloc(PEAK_BYTES)
        self._cleanup.append(("device buffer B", lambda: cuda.free(self.dev_b)))
        self.start = cuda.create_timing_event()
        self._cleanup.append(("start event", lambda: cuda.destroy_event(self.start)))
        self.end = cuda.create_timing_event()
        self._cleanup.append(("end event", lambda: cuda.destroy_event(self.end)))
        self.stream = cuda.create_stream()
        self._cleanup.append(("stream", lambda: cuda.destroy_stream(self.stream)))
        # Last in, first out: no buffer is freed while a copy still uses it.
        self._cleanup.append(("pending copies", lambda: cuda.stream_synchronize(self.stream)))

    def close(self) -> None:
        while self._cleanup:
            name, free = self._cleanup.pop()
            try:
                free()
            except (RuntimeError, OSError) as e:
                print(f"  cleanup of {name} failed: {e}", file=sys.stderr, flush=True)

    def directions(self) -> dict[str, tuple[ctypes.c_void_p, ctypes.c_void_p, int]]:
        """Name -> (dst, src, kind)."""
        return {
            "gpu_to_host": (self.host, self.dev_a, MemcpyKind.DEVICE_TO_HOST),
            "host_to_gpu": (self.dev_a, self.host, MemcpyKind.HOST_TO_DEVICE),
            "gpu_to_gpu": (self.dev_b, self.dev_a, MemcpyKind.DEVICE_TO_DEVICE),
        }


# ---------------------------------------------------------------------------
# PCIe link (optional: "nvml" extra)
# ---------------------------------------------------------------------------


def _read_pcie_link(res: _Resources) -> dict:
    """PCIe generation and width, read while copies run. {"known": False, ...} without NVML."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import pynvml
    except ImportError:
        return {"known": False, "reason": 'install the "nvml" extra'}

    cuda = res.cuda
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as e:
        return {"known": False, "reason": str(e)}
    try:
        # By PCI address: NVML and CUDA can number the GPUs in a different order.
        domain, bus, dev = (
            cuda.get_device_attribute(attr) for attr in (_ATTR_PCI_DOMAIN_ID, _ATTR_PCI_BUS_ID, _ATTR_PCI_DEVICE_ID)
        )
        handle = pynvml.nvmlDeviceGetHandleByPciBusId(f"{domain:08x}:{bus:02x}:{dev:02x}.0".encode())

        samples = []
        dst, src, kind = res.directions()["gpu_to_host"]
        for _ in range(LINK_PROBE_COPIES):
            cuda.memcpy_async(dst, src, PEAK_BYTES, kind, res.stream)
        while not cuda.stream_query(res.stream):
            samples.append(
                (pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle), pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle))
            )
        if not samples:
            return {"known": False, "reason": "the copies ended before the link was read"}
        gen, width = max(samples)
        return {
            "known": True,
            "gpu": pynvml.nvmlDeviceGetName(handle),
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "gen": gen,
            "width": width,
            "max_gen": pynvml.nvmlDeviceGetMaxPcieLinkGeneration(handle),
            "max_width": pynvml.nvmlDeviceGetMaxPcieLinkWidth(handle),
        }
    except pynvml.NVMLError as e:
        return {"known": False, "reason": str(e)}
    finally:
        pynvml.nvmlShutdown()


def _print_pcie_link(link: dict) -> None:
    if not link["known"]:
        print(f"PCIe link: not known ({link['reason']})")
        return
    print(f"{link['gpu']}, driver {link['driver']}")
    print(
        f"PCIe link during a copy: gen {link['gen']} x{link['width']}  (maximum: gen {link['max_gen']} x{link['max_width']})"
    )
    if link["gen"] < link["max_gen"]:
        print(
            f"WARNING: the link runs at gen {link['gen']}, below its maximum of gen {link['max_gen']}. "
            "Check the PCIe speed setting in the BIOS and the riser cable."
        )
    if link["width"] < link["max_width"]:
        print(
            f"WARNING: the link uses {link['width']} of {link['max_width']} lanes. "
            "Check the slot of the GPU and the lane sharing in the BIOS."
        )


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _measure(res: _Resources, direction: str, nbytes: int, copies: int) -> dict:
    cuda, stream, start, end = res.cuda, res.stream, res.start, res.end
    dst, src, kind = res.directions()[direction]
    gpu_us: list[float] = []
    wall_us: list[float] = []

    for i in range(WARMUP_COPIES + copies):
        # Untimed: keeps the GPU awake
        cuda.memcpy_async(res.dev_b, res.dev_a, WAKE_BYTES, MemcpyKind.DEVICE_TO_DEVICE, stream)
        cuda.stream_synchronize(stream)

        t0 = time.perf_counter()
        cuda.record_event(start, stream)
        cuda.memcpy_async(dst, src, nbytes, kind, stream)
        cuda.record_event(end, stream)
        cuda.stream_synchronize(stream)
        t1 = time.perf_counter()

        if i >= WARMUP_COPIES:
            gpu_us.append(cuda.event_elapsed_time(start, end) * 1e3)
            wall_us.append((t1 - t0) * 1e6)

    gpu_min, gpu_median = min(gpu_us), median(gpu_us)
    return {
        "bytes": nbytes,
        "n": copies,
        "gpu_min_us": gpu_min,
        "gpu_median_us": gpu_median,
        "gpu_p95_us": _percentile(gpu_us, 95),
        "wall_median_us": median(wall_us),
        "wall_p95_us": _percentile(wall_us, 95),
        "gb_per_s": _gb_per_s(nbytes, gpu_median),
        "best_gb_per_s": _gb_per_s(nbytes, gpu_min),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Raw copy speed of this PC: GPU to host, host to GPU, GPU to GPU.")
    parser.add_argument(
        "--resolution",
        choices=[*RESOLUTIONS, "peak", "all"],
        default="all",
        help='Frame resolution to benchmark. "peak" is one 256 MiB copy, with no dtype; "all" includes it (default: all)',
    )
    parser.add_argument("--dtype", choices=[*DTYPE_BYTES, "all"], default="all", help="Frame dtype (default: all)")
    parser.add_argument(
        "--frames", type=_positive_int, default=300, help="Measured copies per cell, after warmup (default: 300)"
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0)")
    parser.add_argument("--outfile", default=".profiling/copy_ceiling.json", help="Output JSON path")
    args = parser.parse_args()

    resolutions = [name for name in RESOLUTIONS if args.resolution in (name, "all")]
    dtypes = list(DTYPE_BYTES) if args.dtype == "all" else [args.dtype]
    cells = {}
    for res_name in resolutions:
        height, width, channels = RESOLUTIONS[res_name]
        for dtype in dtypes:
            cells[f"{res_name}/{dtype}"] = height * width * channels * DTYPE_BYTES[dtype]
    if args.resolution in ("peak", "all"):
        cells["peak/256MiB"] = PEAK_BYTES

    print(f"Copy ceiling benchmark — frames={args.frames}  device={args.device}")

    results: dict[str, dict[str, dict]] = {}
    with _Resources(get_cuda_runtime(args.device)) as res:
        link = _read_pcie_link(res)
        _print_pcie_link(link)
        for direction in res.directions():
            print(f"\n{direction}:")
            print(
                f"  {'cell':<14}{'MB':>8}{'gpu p50 µs':>13}{'gpu p95 µs':>13}"
                f"{'wall p50 µs':>13}{'wall p95 µs':>13}{'GB/s':>9}{'best':>9}"
            )
            results[direction] = {}
            for cell, nbytes in cells.items():
                stats = _measure(res, direction, nbytes, args.frames)
                results[direction][cell] = stats
                print(
                    f"  {cell:<14}{nbytes / 1e6:>8.1f}{stats['gpu_median_us']:>13.1f}{stats['gpu_p95_us']:>13.1f}"
                    f"{stats['wall_median_us']:>13.1f}{stats['wall_p95_us']:>13.1f}"
                    f"{stats['gb_per_s']:>9.1f}{stats['best_gb_per_s']:>9.1f}",
                    flush=True,
                )

    out = Path(args.outfile)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1",
        "config": {"frames": args.frames, "warmup_copies": WARMUP_COPIES, "device": args.device},
        "pcie_link": link,
        "results": results,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nResults written to: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
