"""A .tox Sender on the real Exporter and the fake CUDA adapter, with a source TOP and a clock.

The Sender tests use it to go through the interface of the Sender: the source TOP and the state of
the CUDA stream go in. The frames that a receiver reads from the segment, the log, the status and
the calls to CUDA come out. No GPU.
"""

from __future__ import annotations

import contextlib
import time
import uuid
import weakref
from collections.abc import Generator
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Callable

import Exporter
import pytest
from _td_fakes import FakeCUDAMemoryRef, FakeTDHost, FakeTOPHandle
from CUDAAdapters import FakeCUDAAdapter
from TDConfig import TDSenderConfig
from TDSender import TDSenderEngine

from cuda_link.shm_protocol import Metadata, SHMLayout, SlotMeta, read_slot_meta, read_version, read_write_idx

# pixelFormatName: (pixelFormat, channels, bytes for each channel in the block of cudaMemory()).
# A float16 source has 4 bytes: the Sender asks cudaMemory() for float32.
_FORMATS = {
    "rgba8fixed": ("8-bit fixed (RGBA)", 4, 1),
    "rgba16fixed": ("16-bit fixed (RGBA)", 4, 2),
    "rgba32float": ("32-bit float (RGBA)", 4, 4),
    "rgba16float": ("16-bit float (RGBA)", 4, 4),
    "rg8fixed": ("8-bit fixed (RG)", 2, 1),
    "rg32float": ("32-bit float (RG)", 2, 4),
    "rg16float": ("16-bit float (RG)", 2, 4),
    "mono16float": ("16-bit float (R)", 1, 4),
    "a16float": ("16-bit float (A)", 1, 4),
    "monoalpha8fixed": ("8-bit fixed (R+A)", 2, 1),
    "monoalpha16float": ("16-bit float (R+A)", 2, 4),
}


class Clock:
    """The time module of the Exporter and the clock of the engine: only a test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps = 0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


@contextlib.contextmanager
def sender_clock(monkeypatch: pytest.MonkeyPatch) -> Generator[Clock, None, None]:
    """Put a Clock in place of the time module of the Exporter, with no retired ring before or after."""
    clock = Clock()
    monkeypatch.setattr(Exporter, "time", clock)
    Exporter._RETIRED_RINGS.clear()
    yield clock
    Exporter._RETIRED_RINGS.clear()


class _Block:
    """Stands for TouchDesigner's CUDAMemory object: the block lives as long as this object."""


class Source(FakeTOPHandle):
    """The ExportBuffer TOP. As in TouchDesigner, each cuda_memory() call gives a new block."""

    def __init__(self, name: str = "rgba8fixed", width: int = 64, height: int = 64) -> None:
        super().__init__(gpu_ptr=0x9000)
        self._frame_blocks: list[weakref.ref[_Block]] = []
        self.show(name, width, height)

    def show(
        self, name: str | None = None, width: int | None = None, height: int | None = None, *, reallocated: bool = True
    ) -> None:
        """Change the format or the size.

        reallocated=False: TouchDesigner reports the new format, and cudaMemory() still gives a
        block of the old size.
        """
        self._pixel_format_name = name or self._pixel_format_name
        self._width = width or self._width
        self._height = height or self._height
        self._pixel_format, self._channels, itemsize = _FORMATS[self._pixel_format_name]
        if reallocated:
            self._cuda_size = self._width * self._height * self._channels * itemsize

    def show_unnamed(self, pixel_format: str, channels: int, block_size: int) -> None:
        """A source whose pixelFormatName says nothing ("useinput")."""
        self._pixel_format_name = "useinput"
        self._pixel_format, self._channels, self._cuda_size = pixel_format, channels, block_size

    def show_memory(self, name: str, channels: int, block_size: int, data_type: Any = None) -> None:
        """A source with exactly this pixelFormatName and this block of cudaMemory()."""
        self._pixel_format_name, self._pixel_format = name, "8-bit fixed (RGBA)"  # a format that can be shared
        self._channels, self._cuda_size, self._cuda_data_type = channels, block_size, data_type

    def cuda_memory(self, stream: Any = None, pixel_format: str | None = None) -> FakeCUDAMemoryRef:
        ref = super().cuda_memory(stream=stream, pixel_format=pixel_format)
        ref.owner = _Block()
        if stream is not None:  # not the probe of the first cook
            self._frame_blocks.append(weakref.ref(ref.owner))
        return ref

    def blocks(self) -> list[bool]:
        """One entry for each block that the Sender got for a frame: True while it is alive."""
        return [block() is not None for block in self._frame_blocks]


class SenderRig:
    """A .tox Sender, with everything that it wrote to TouchDesigner and to its segment."""

    def __init__(
        self,
        clock: Clock,
        source: Source | None = None,
        *,
        num_slots: int = 2,
        params: dict[str, object] | None = None,
        config: TDSenderConfig | None = None,
        verbose: bool = False,
    ) -> None:
        self.clock = clock
        self.source = source or Source()
        self.cuda = FakeCUDAAdapter()
        self.host = FakeTDHost(
            params={"Active": True, "Debug": False, **(params or {})}, tops={"ExportBuffer": self.source}
        )
        self.logs: list[str] = []
        self.name = f"test_sender_{uuid.uuid4().hex[:8]}"
        self.num_slots = num_slots
        self.engine = TDSenderEngine(
            host=self.host,
            config=config or TDSenderConfig(activation_barrier=False),
            cuda=self.cuda,
            log_fn=self.logs.append,
            num_slots=num_slots,
            device=0,
            shm_name=self.name,
            verbose=verbose,
            clock=clock.monotonic,
        )

    def cook(self) -> bool:
        """One frame of the Sender. True when it published."""
        return self.engine.export_frame()

    def open(self) -> None:
        """The first cook: it opens the Exporter and publishes nothing."""
        assert self.cook() is False
        assert self.engine.is_ready(), self.logs

    def let_old_ring_go(self) -> None:
        """The grace period of the receivers ends: a new Exporter can open on this name."""
        self.clock.advance(Exporter._IPC_CLOSE_GRACE_S)

    @property
    def rings_made(self) -> int:
        """The number of GPU rings: one for each Exporter that opened."""
        return (len(self.cuda.allocations) + len(self.cuda.freed)) // self.num_slots

    def errors(self) -> list[str | None]:
        return [msg for kind, msg in self.host.status_calls if kind == "error"]

    def logged(self, text: str) -> list[str]:
        return [line for line in self.logs if text in line]

    def _read(self, read: Callable[[memoryview, SHMLayout], Any]) -> Any:
        segment = SharedMemory(name=self.name)
        try:
            return read(segment.buf, SHMLayout(self.num_slots))
        finally:
            segment.close()

    def header(self) -> Metadata:
        """The format that a receiver reads."""
        return self._read(Metadata.read_from)

    def version(self) -> int:
        """The version of the stream: a receiver opens the GPU handles again when it changes."""
        return self._read(lambda buf, _layout: read_version(buf))

    def slot_meta(self) -> SlotMeta:
        """The slot meta of the newest frame, as a receiver reads it."""
        return self._read(lambda buf, layout: read_slot_meta(buf, layout, (read_write_idx(buf) - 1) % self.num_slots))

    def close(self) -> None:
        self.cuda.fail_stream(0)
        self.engine.cleanup()
        Exporter.free_retired_rings(wait=True)


def sender_rigs(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    """The body of a ``make_rig`` fixture: ``yield from sender_rigs(monkeypatch)``."""
    rigs: list[SenderRig] = []
    with sender_clock(monkeypatch) as clock:

        def _make(source: Source | None = None, **kwargs: Any) -> SenderRig:
            rigs.append(SenderRig(clock, source, **kwargs))
            return rigs[-1]

        yield _make
        for rig in rigs:
            rig.close()
