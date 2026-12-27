"""An ImportSpec with a fixed shape or dtype that is not the sender's.

A view with the requested geometry over a smaller ring slot reads past the sender's memory, so
the Importer must refuse it: at open(), after a resize of the sender, and when the metadata
appears late. Real (small) SharedMemory segments, FakeCUDAAdapter, no GPU.
"""

from __future__ import annotations

from collections.abc import Iterator
from multiprocessing.shared_memory import SharedMemory

import pytest
from fakes import FakeProcesses

import cuda_link._cuda_adapters as adapters_module
import cuda_link._doorbell as doorbell_module
import cuda_link.importer as importer_module
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link._importer_port import ImportOutcome, ImportPolicy, ImportSpec
from cuda_link.cuda_runtime_types import FormatMismatchError, ProtocolError
from cuda_link.importer import Importer
from cuda_link.shm_protocol import DtypeCodec, Metadata, SHMLayout, publish_frame, set_version, write_sender_pid

pytest.importorskip("numpy")

BIG = (8, 16, 4)
SMALL = (4, 8, 4)


class _Sender:
    """The SharedMemory side of a sender: metadata, version and write index, no GPU."""

    def __init__(self, name: str, shape: tuple[int, int, int] | None, dtype: str = "uint8") -> None:
        self.layout = SHMLayout(1)
        self.version = 1
        self.write_idx = 1
        self.shm = SharedMemory(name=name, create=True, size=self.layout.total_size)
        buf = self.layout.build_buffer(version=self.version, write_idx=self.write_idx)
        self.shm.buf[: len(buf)] = buf
        self.shm.buf[self.layout.mem_handle_offset(0)] = 0x01  # a written memory handle
        if shape is not None:
            self.write_metadata(shape, dtype)

    def write_metadata(self, shape: tuple[int, int, int], dtype: str = "uint8") -> None:
        height, width, num_comps = shape
        kind, bits, flags = DtypeCodec.encode(dtype)
        Metadata(
            width=width,
            height=height,
            num_comps=num_comps,
            format_kind=kind,
            bits_per_comp=bits,
            flags=flags,
            data_size=width * height * num_comps * DtypeCodec.itemsize(dtype),
        ).pack_into(self.shm.buf, self.layout)

    def resize(self, shape: tuple[int, int, int], dtype: str = "uint8") -> None:
        self.write_metadata(shape, dtype)
        self.version += 1
        set_version(self.shm.buf, self.version)

    def publish(self) -> None:
        self.write_idx += 1
        publish_frame(self.shm.buf, self.layout, self.write_idx, host_timestamp=0.0)


@pytest.fixture(autouse=True)
def _numpy_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pointers of FakeCUDAAdapter are not GPU memory: build no torch or CuPy views on them."""
    monkeypatch.setattr(importer_module, "_torch_cuda_usable", lambda: False)
    monkeypatch.setattr(importer_module, "CUPY_AVAILABLE", False)


@pytest.fixture
def senders(temp_shm_name: str, shared_memory_cleanup: list) -> Iterator[list[_Sender]]:
    shared_memory_cleanup.append(temp_shm_name)
    created: list[_Sender] = []
    yield created
    for sender in created:
        sender.shm.close()


@pytest.fixture
def processes(monkeypatch: pytest.MonkeyPatch) -> FakeProcesses:
    fake = FakeProcesses()
    monkeypatch.setattr(doorbell_module, "ProcessWatch", fake.watch)
    return fake


def _policy(*, reconnect: bool = True, backoff: tuple[int, ...] = (1,)) -> ImportPolicy:
    return ImportPolicy(
        wait_spin_us=0,
        allow_pageable_fallback=True,
        doorbell=False,
        wait_backend="python",
        reconnect_enabled=reconnect,
        reconnect_backoff_frames=backoff,
    )


def _open(name: str, shape: object, dtype: str | None, *, reconnect: bool = True) -> Importer:
    spec = ImportSpec(shm_name=name, shape=shape, dtype=dtype, timeout_ms=1000.0)
    return Importer.open(spec, policy=_policy(reconnect=reconnect), cuda=FakeCUDAAdapter())


@pytest.mark.parametrize("reconnect", [True, False], ids=["reconnect", "no-reconnect"])
@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        (BIG, "uint8"),
        (BIG, None),
        ((8, 4, 4), "uint8"),  # as many bytes as SMALL, but a scrambled picture
        ((4, 8, 1), "uint8"),
        (SMALL, "float32"),
        (None, "float32"),
    ],
    ids=["larger", "larger-auto-dtype", "rotated", "fewer-channels", "dtype", "dtype-auto-shape"],
)
def test_open_refuses_another_format(
    temp_shm_name: str, senders: list, shape: object, dtype: str | None, reconnect: bool
) -> None:
    senders.append(_Sender(temp_shm_name, SMALL))

    with pytest.raises(FormatMismatchError):
        _open(temp_shm_name, shape, dtype, reconnect=reconnect)


def test_the_error_names_both_formats(temp_shm_name: str, senders: list) -> None:
    senders.append(_Sender(temp_shm_name, SMALL))

    with pytest.raises(FormatMismatchError) as excinfo:
        _open(temp_shm_name, BIG, "float32")

    text = str(excinfo.value)
    assert repr(temp_shm_name) in text
    assert "(4, 8, 4) uint8" in text
    assert "(8, 16, 4) float32" in text
    assert isinstance(excinfo.value, ProtocolError)  # callers that catch ValueError keep working


@pytest.mark.parametrize("shape", [SMALL, list(SMALL)], ids=["tuple", "list"])
def test_open_accepts_the_format_of_the_sender(temp_shm_name: str, senders: list, shape: object) -> None:
    senders.append(_Sender(temp_shm_name, SMALL))

    imp = _open(temp_shm_name, shape, "uint8")
    try:
        result = imp.get_frame_numpy()
        assert result.outcome is ImportOutcome.NEW_FRAME
        assert result.frame.shape == SMALL
    finally:
        imp.close()


def test_a_resize_of_the_sender_raises_and_the_old_size_recovers(temp_shm_name: str, senders: list) -> None:
    sender = _Sender(temp_shm_name, BIG)
    senders.append(sender)
    imp = _open(temp_shm_name, BIG, "uint8")
    try:
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME

        sender.resize(SMALL)
        sender.publish()
        for _ in range(3):  # never a frame, however often the caller asks
            with pytest.raises(FormatMismatchError):
                imp.get_frame_numpy()
        assert not imp.is_ready()

        sender.resize(BIG)
        sender.publish()
        result = imp.get_frame_numpy()
        assert result.outcome is ImportOutcome.NEW_FRAME
        assert result.frame.shape == BIG
    finally:
        imp.close()


def test_the_retries_after_a_mismatch_back_off(temp_shm_name: str, senders: list) -> None:
    sender = _Sender(temp_shm_name, BIG)
    senders.append(sender)
    spec = ImportSpec(shm_name=temp_shm_name, shape=BIG, dtype="uint8", timeout_ms=1000.0)
    imp = Importer.open(spec, policy=_policy(backoff=(3,)), cuda=FakeCUDAAdapter())
    try:
        sender.resize(SMALL)
        raised = []
        for _ in range(8):
            try:
                assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING
                raised.append(False)
            except FormatMismatchError:
                raised.append(True)
        # The resize, an immediate retry, then one attempt every third call.
        assert raised == [True, True, False, False, True, False, False, True]
    finally:
        imp.close()


def test_a_resize_is_followed_without_a_fixed_shape(temp_shm_name: str, senders: list) -> None:
    sender = _Sender(temp_shm_name, BIG)
    senders.append(sender)
    imp = _open(temp_shm_name, None, None)
    try:
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME

        sender.resize(SMALL)
        sender.publish()
        assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING
        result = imp.get_frame_numpy()
        assert result.outcome is ImportOutcome.NEW_FRAME
        assert result.frame.shape == SMALL
    finally:
        imp.close()


def test_metadata_that_appears_late_is_checked_too(temp_shm_name: str, senders: list) -> None:
    sender = _Sender(temp_shm_name, None)
    senders.append(sender)
    imp = _open(temp_shm_name, BIG, "uint8")
    try:
        sender.write_metadata(SMALL)
        sender.publish()
        with pytest.raises(FormatMismatchError):
            imp.get_frame_numpy()
        assert not imp.is_ready()
    finally:
        imp.close()


def test_the_segment_of_a_crashed_sender_is_no_mismatch(
    temp_shm_name: str, senders: list, processes: FakeProcesses
) -> None:
    """The format of a sender that is gone says nothing about the next one: wait for that one."""
    sender = _Sender(temp_shm_name, SMALL)
    senders.append(sender)
    write_sender_pid(sender.shm.buf, 4711)
    processes.dead.add(4711)

    with pytest.raises(ProtocolError, match="Producer process 4711 has ended"):
        _open(temp_shm_name, BIG, "uint8", reconnect=False)

    imp = _open(temp_shm_name, BIG, "uint8")
    try:
        assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING

        write_sender_pid(sender.shm.buf, 4712)  # the next sender takes the segment
        sender.resize(BIG)
        sender.publish()
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
    finally:
        imp.close()
    assert processes.watched == []


def test_a_sender_that_crashed_after_a_resize_is_no_mismatch(
    temp_shm_name: str, senders: list, processes: FakeProcesses
) -> None:
    sender = _Sender(temp_shm_name, BIG)
    senders.append(sender)
    write_sender_pid(sender.shm.buf, 4711)
    imp = _open(temp_shm_name, BIG, "uint8")
    try:
        sender.resize(SMALL)
        processes.dead.add(4711)
        for _ in range(3):
            assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING
    finally:
        imp.close()
    assert processes.watched == []


def test_a_sender_that_still_writes_its_first_header_is_no_mismatch(temp_shm_name: str, senders: list) -> None:
    """Version 0: the metadata can be half written. Here the element type is still missing."""
    sender = _Sender(temp_shm_name, BIG)
    senders.append(sender)
    set_version(sender.shm.buf, 0)
    height, width, num_comps = BIG
    Metadata(
        width=width, height=height, num_comps=num_comps, format_kind=0, bits_per_comp=0, flags=0, data_size=0
    ).pack_into(sender.shm.buf, sender.layout)

    with pytest.raises(ProtocolError, match="not published yet") as excinfo:
        _open(temp_shm_name, BIG, "uint8", reconnect=False)
    assert not isinstance(excinfo.value, FormatMismatchError)

    imp = _open(temp_shm_name, BIG, "uint8")
    try:
        assert imp.get_frame_numpy().outcome is ImportOutcome.RECONNECTING

        sender.write_metadata(BIG)
        set_version(sender.shm.buf, 1)
        assert imp.get_frame_numpy().outcome is ImportOutcome.NEW_FRAME
    finally:
        imp.close()


@pytest.mark.parametrize("fixed", [False, True], ids=["auto", "fixed"])
def test_the_deprecated_wrapper_fixes_only_what_its_caller_gave(
    temp_shm_name: str, senders: list, monkeypatch: pytest.MonkeyPatch, fixed: bool
) -> None:
    from cuda_link.cuda_ipc_importer import CUDAIPCImporter

    monkeypatch.setattr(adapters_module.CTypesCUDAAdapter, "for_device", lambda device=0: FakeCUDAAdapter())
    sender = _Sender(temp_shm_name, BIG)
    senders.append(sender)
    imp = CUDAIPCImporter(temp_shm_name, shape=BIG if fixed else None)
    try:
        imp.connect()
        assert (imp.shape, imp.dtype) == (BIG, "uint8")
        imp.cleanup()

        sender.resize(SMALL, "float32")
        if fixed:
            with pytest.raises(FormatMismatchError):
                imp.connect()
        else:
            imp.connect()
            assert (imp.shape, imp.dtype) == (SMALL, "float32")
    finally:
        imp.cleanup()
