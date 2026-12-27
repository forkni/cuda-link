"""A fake sender on a real segment, a recording CUDA fake, and a .tox Receiver on both.

The receiver tests use these to go through the interface of a receiver: what the sender wrote to
its segment goes in, and the frames, the log and the open handles come out. No GPU.
"""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Iterator
from ctypes import c_void_p
from multiprocessing.shared_memory import SharedMemory

import pytest
from _td_fakes import FakeTDHost, FakeTOPHandle

from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.shm_protocol import (
    DtypeCodec,
    Metadata,
    SHMLayout,
    bump_version,
    publish_frame,
    set_shutdown,
    write_header,
)

from . import FakeProcesses

FIRST_PID = 4242
SECOND_PID = 4343


class FakeSender:
    """What a sender writes to its segment. Each step of a start can be left out."""

    def __init__(self, num_slots: int = 2) -> None:
        self.name = f"test_receiver_{uuid.uuid4().hex[:8]}"
        self.num_slots = num_slots
        self.layout = SHMLayout(num_slots)
        self.shm: SharedMemory | None = None

    @property
    def buf(self) -> memoryview:
        return self.shm.buf

    def start(
        self,
        pid: int = FIRST_PID,
        *,
        tag: int = 1,
        shape: tuple[int, int, int] = (4, 8, 4),
        dtype: str = "uint8",
        flags: int | None = None,
        data_size: int | None = None,
        metadata: bool = True,
        handles: bool = True,
        commit: bool = True,
    ) -> None:
        """Start, or start again on the same segment. ``shape`` is (height, width, channels)."""
        if self.shm is None:
            self.shm = SharedMemory(name=self.name, create=True, size=self.layout.total_size)
        height, width, num_comps = shape
        kind, bits, dtype_flags = DtypeCodec.encode(dtype)
        size = height * width * num_comps * bits // 8 if data_size is None else data_size
        if metadata:
            flags = dtype_flags if flags is None else flags
            Metadata(width, height, num_comps, kind, bits, flags, size).pack_into(self.buf, self.layout)
        write_header(self.buf, self.num_slots, pid)
        if handles:
            self.write_handles(tag)
        self.buf[self.layout.shutdown_offset] = 0
        if commit:
            self.commit()

    def write_handles(self, tag: int) -> None:
        """The memory handle of slot n is all ``tag * 16 + n``, its event handle too."""
        for slot in range(self.num_slots):
            offset = self.layout.mem_handle_offset(slot)
            self.buf[offset : offset + 128] = bytes([tag * 16 + slot]) * 128

    def clear_mem_handle(self, slot: int) -> None:
        offset = self.layout.mem_handle_offset(slot)
        self.buf[offset : offset + 64] = bytes(64)

    def clear_event_handle(self, slot: int) -> None:
        offset = self.layout.event_handle_offset(slot)
        self.buf[offset : offset + 64] = bytes(64)

    def commit(self) -> None:
        bump_version(self.buf)

    def publish(self, write_idx: int, host_timestamp: float = 0.0) -> None:
        publish_frame(self.buf, self.layout, write_idx, host_timestamp=host_timestamp)

    def shut_down(self) -> None:
        set_shutdown(self.buf, self.layout)

    def close(self) -> None:
        if self.shm is not None:
            self.shm.close()
            with contextlib.suppress(FileNotFoundError):
                self.shm.unlink()
            self.shm = None

    def segment_is_gone(self) -> bool:
        """True when no receiver holds the segment. Call it after close().

        On Windows a segment lives as long as one process has it open.
        """
        try:
            SharedMemory(name=self.name).close()
        except FileNotFoundError:
            return True
        return False


class RecordingCuda(FakeCUDAAdapter):
    """Records opens and closes in order, and can fail one open."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, int]] = []  # ("open", first handle byte) / ("close", pointer)
        self.open_events = 0
        self.streams: list[int] = []  # the flags of each open stream
        self.streams_created = 0
        self.stream_calls: list[str] = []  # "wait" (for an event) / "synchronize"
        self.host_registered: list[tuple[int, int]] = []
        self.pinned_memory = True  # False: malloc_host_alloc() fails, as on a full pinned pool
        self.fail_mem_open_at: int | None = None  # 1 = the next open
        self.fail_event_open_at: int | None = None
        self.error: type[Exception] = RuntimeError

    def create_stream_with_priority(self, flags: int = 0x01, priority: int | None = None) -> c_void_p:
        if self.fail_on_stream_create:
            raise RuntimeError("injected stream create failure")
        self.streams.append(flags)
        self.streams_created += 1
        return c_void_p(0x5000)

    def destroy_stream(self, stream: object) -> None:
        if isinstance(stream, c_void_p) and self.streams:  # not the D2H streams of the Importer
            self.streams.pop()

    def stream_wait_event(self, stream: object, event: object, flags: int = 0) -> None:
        self.stream_calls.append("wait")
        super().stream_wait_event(stream, event, flags)

    def stream_synchronize(self, stream: object) -> None:
        self.stream_calls.append("synchronize")
        super().stream_synchronize(stream)

    def ipc_open_mem_handle(self, handle: object, flags: int = 1) -> c_void_p:
        if self.fail_mem_open_at is not None:
            self.fail_mem_open_at -= 1
            if self.fail_mem_open_at == 0:
                self.fail_mem_open_at = None
                raise self.error("injected memory open failure")
        self.calls.append(("open", bytes(handle)[0]))
        return super().ipc_open_mem_handle(handle, flags=flags)

    def ipc_close_mem_handle(self, dev_ptr: c_void_p) -> None:
        self.calls.append(("close", 0))
        super().ipc_close_mem_handle(dev_ptr)

    def ipc_open_event_handle(self, handle: object) -> object:
        if self.fail_event_open_at is not None:
            self.fail_event_open_at -= 1
            if self.fail_event_open_at == 0:
                self.fail_event_open_at = None
                raise self.error("injected event open failure")
        self.open_events += 1
        return super().ipc_open_event_handle(handle)

    def destroy_event(self, event: object) -> None:
        self.open_events -= 1
        super().destroy_event(event)

    def malloc_host_alloc(self, size: int, flags: int = 0x01) -> c_void_p:
        if not self.pinned_memory:
            raise RuntimeError("injected pinned memory failure")
        return super().malloc_host_alloc(size, flags)

    def host_register(self, ptr: int, size: int, flags: int = 0) -> None:
        self.host_registered.append((ptr, size))

    @property
    def open_slots(self) -> int:
        return len(self.opened_mem_handles)


class ToxRig:
    """A .tox Receiver on a fake sender, with everything that it wrote to TouchDesigner."""

    def __init__(self, processes: FakeProcesses, *, num_slots: int = 2) -> None:
        from TDConfig import TDReceiverConfig
        from TDReceiver import TDReceiverEngine

        self.processes = processes
        self.sender = FakeSender(num_slots)
        self.cuda = RecordingCuda()
        self.host = FakeTDHost(params={"Active": True})
        self.top = FakeTOPHandle()
        self.logs: list[str] = []
        self.forced_logs: list[str] = []  # those that show with Debug off
        self.engine = TDReceiverEngine(
            host=self.host,
            config=TDReceiverConfig(),
            cuda=self.cuda,
            log_fn=self._log,
            num_slots=1,
            device=0,
            shm_name=self.sender.name,
            verbose=False,
        )

    def _log(self, msg: str, force: bool = False) -> None:
        self.logs.append(msg)
        if force:
            self.forced_logs.append(msg)

    def cook(self) -> bool:
        """One frame of the receiver. True when it put a new sender frame on the TOP."""
        return self.engine.import_frame(self.top)

    def connect(self, **start: object) -> None:
        """Start the sender (FakeSender.start()) and connect to it."""
        self.sender.start(**start)
        assert self.engine.initialize_receiver() is True, self.logs
        assert self.engine.is_ready()

    def restart(self, **start: object) -> None:
        """The sender starts again on the same segment, and the receiver follows it."""
        self.sender.start(**start)
        assert self.cook() is False  # the frame that finds the restart has no sender frame
        assert self.engine.is_ready(), self.logs

    def logged(self, text: str) -> bool:
        return any(text in message for message in self.logs)

    def assert_nothing_open(self) -> None:
        assert self.engine.is_ready() is False
        assert self.engine.shm_handle is None
        assert self.cuda.open_slots == 0
        assert self.cuda.open_events == 0
        assert self.cuda.streams == []
        assert self.processes.watched == []
        self.sender.close()
        assert self.sender.segment_is_gone()

    def close(self) -> None:
        self.engine.cleanup()
        self.sender.close()


def tox_rig(monkeypatch: pytest.MonkeyPatch, **kwargs: int) -> Iterator[ToxRig]:
    """The body of a ``rig`` fixture: ``yield from tox_rig(monkeypatch)``."""
    import Doorbell

    processes = FakeProcesses()
    monkeypatch.setattr(Doorbell, "ProcessWatch", processes.watch)
    rig = ToxRig(processes, **kwargs)
    yield rig
    rig.close()


def patch_segment(monkeypatch: pytest.MonkeyPatch, buf: bytearray) -> list[bool]:
    """Let a .tox Receiver open ``buf`` as its segment. Returns the list that each close adds to.

    Windows rounds a real segment up to one page, so a segment that is too short is a fake.
    """
    import Importer

    closed: list[bool] = []

    class _FakeShm:
        def __init__(self, name: str) -> None:  # noqa: ARG002
            self.buf = memoryview(buf)

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(Importer, "SharedMemory", _FakeShm)
    return closed
