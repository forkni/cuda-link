# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""One TouchDesigner frame through the callback DATs, the real extension and the real engines.

The rig is a stub COMP: the Execute DAT callbacks (callbacks_template) and the ImportBuffer
callbacks (script_top_callbacks) run against a real CUDAIPCExtension with TDSenderEngine or
TDReceiverEngine. Only TouchDesigner, the segment and CUDA are fakes. ImportBuffer is a stub
operator behind the real RealTOPHandle, so the tests see the parameter writes themselves and
not the way they are made. Each test pins the order of the steps as a list of events.

Each test runs with the current callbacks, with the frozen ones of 2.5.0
(tests/td/fixtures/glue_v2.5.0), and with one of each. A COMP can hold a copy of an older
callback, so the extension must give all of them the same frame.

GPU-free: the Sender opens a fake Exporter, the Receiver reads an in-memory segment.
"""

from __future__ import annotations

import importlib.util
import types
from ctypes import c_void_p
from pathlib import Path
from typing import Any, Callable

import callbacks_template
import Importer
import pytest
import script_top_callbacks
import TDReceiver
import TDSender
from CUDAAdapters import FakeCUDAAdapter
from CUDAIPCExtension import CUDAIPCExtension
from Exporter import FrameOutcome
from fakes import FakeTDHost, FakeTOPHandle, fake_exporter_open  # noqa: F401  # fixture, used via usefixtures
from TDConfig import TDSenderConfig
from TDHost import RealTDHost, RealTOPHandle

from cuda_link.shm_protocol import (
    EMPTY_SLOT_META,
    FLAGS_MONO_ALPHA,
    FORMAT_KIND_FLOAT,
    FORMAT_KIND_UNSIGNED,
    SHM_HEADER_SIZE,
    SLOT_SIZE,
    Metadata,
    SHMLayout,
    SlotMeta,
    publish_frame,
    set_version,
)

_FROZEN = Path(__file__).parent / "fixtures" / "glue_v2.5.0"
_LAYOUT = SHMLayout(2)
_RGBA8_64X48 = Metadata(
    width=64,
    height=48,
    num_comps=4,
    format_kind=FORMAT_KIND_UNSIGNED,
    bits_per_comp=8,
    flags=0,
    data_size=64 * 48 * 4,
)
_MONO_ALPHA_32F_32X16 = Metadata(
    width=32,
    height=16,
    num_comps=2,
    format_kind=FORMAT_KIND_FLOAT,
    bits_per_comp=32,
    flags=FLAGS_MONO_ALPHA,
    data_size=32 * 16 * 2 * 4,
)


# ---------------------------------------------------------------------------
# The rig
# ---------------------------------------------------------------------------


class _Par:
    """Operator parameters: each write is an event. ``fail`` has the error of a par that cannot be set."""

    def __init__(self, events: list[str], prefix: str) -> None:
        self.__dict__.update(events=events, prefix=prefix, fail={})

    def __setattr__(self, name: str, value: object) -> None:
        if name in self.fail:
            raise self.fail[name]
        self.events.append(f"{self.prefix}.{name}={value}")


class _Op:
    """A stub operator of the COMP; a cook is an event."""

    def __init__(self, comp: _Comp, name: str) -> None:
        self.name = name
        self.valid = True
        self.par = _Par(comp.events, name)
        self._comp = comp
        self.on_cook: Callable[[], None] = lambda: None

    def parent(self) -> _Comp:
        return self._comp

    def cook(self, force: bool = False) -> None:
        self._comp.events.append(f"cook {self.name}" + ("" if force else " (not forced)"))
        self.on_cook()

    def copyCUDAMemory(self, ptr: int, size: int, shape: object, *, stream: int) -> None:  # noqa: ARG002
        self._comp.events.append(f"copy {size}")


class _MonoAlphaFix(_Op):
    @property
    def bypass(self) -> bool:
        return True

    @bypass.setter
    def bypass(self, value: bool) -> None:
        self._comp.events.append(f"MonoAlphaFix.bypass={value}")


class _Comp:
    """The COMP: its operators by name, and ``ext`` as TouchDesigner gives it."""

    path = "/frame_cycle"

    def __init__(self) -> None:
        self.events: list[str] = []
        self.ops: dict[str, _Op] = {}
        self.ext = types.SimpleNamespace(CUDAIPCExtension=None)

    def op(self, name: str) -> _Op | None:
        return self.ops.get(name)


class _CompHost(FakeTDHost):
    """FakeTDHost, with the operators of the stub COMP behind the production adapters."""

    def __init__(self, comp: _Comp, params: dict[str, Any], tops: dict[str, FakeTOPHandle]) -> None:
        super().__init__(params=params, tops=tops)
        self._comp = comp

    def find_top(self, name: str) -> Any:
        top = self._comp.op(name)
        return RealTOPHandle(top) if top is not None else super().find_top(name)

    def wrap_top(self, top: Any) -> Any:
        return RealTOPHandle(top)

    def cook_op(self, name: str) -> None:
        RealTDHost.cook_op(self, name)


class _FakeExporter:
    """Exporter double (fake_exporter_open builds it): an export is an event."""

    events: list[str] = []  # the list of the rig's COMP; _Rig sets it

    def __init__(self, spec: Any) -> None:
        self.spec = spec
        self.data_size = spec.width * spec.height * spec.channels * 4
        self.write_idx = 0
        self.frame_count = 0
        self.ipc_stream = types.SimpleNamespace(value=0)
        self.shm_handle = None
        self.last_slot_meta = EMPTY_SLOT_META

    def record_source_sync(self, stream_id: int) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    def export(self, frame: Any) -> FrameOutcome:
        self.events.append("export")
        self.frame_count += 1
        self.write_idx += 1
        self.last_slot_meta = SlotMeta(1.0, self.write_idx, frame.source_timestamp_us, frame.stream_id, 0)
        return FrameOutcome.PUBLISHED

    def close(self, *, wait: bool = True) -> None:
        pass


class _Cuda(FakeCUDAAdapter):
    """The Receiver reads the stream handle as the pointer that the real adapter returns."""

    def create_stream_with_priority(self, flags: int = 0x01, priority: int | None = None) -> c_void_p:  # noqa: ARG002
        return c_void_p(0x5000)


class _Shm:
    def __init__(self, data: bytearray) -> None:
        self.buf = memoryview(data)

    def close(self) -> None:
        pass


class _Segment:
    """The segment of a running Python sender, in memory."""

    def __init__(self) -> None:
        self.data = _LAYOUT.build_buffer(version=1)
        for slot in range(_LAYOUT.num_slots):
            base = SHM_HEADER_SIZE + slot * SLOT_SIZE
            self.data[base : base + 64] = bytes([slot + 1]) * 64
        self.write_idx = 0
        self.version = 1
        self.set_format(_RGBA8_64X48)

    def set_format(self, metadata: Metadata) -> None:
        metadata.pack_into(memoryview(self.data), _LAYOUT)

    def restart(self, metadata: Metadata) -> None:
        self.set_format(metadata)
        self.version += 1
        set_version(memoryview(self.data), self.version)

    def publish(self) -> None:
        self.write_idx += 1
        publish_frame(memoryview(self.data), _LAYOUT, self.write_idx, host_timestamp=1.0, producer_frame=self.write_idx)


class _Rig:
    """The COMP of the .tox with its callbacks. ``take()`` returns the events since the last call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, execute_dat: Any, script_top_dat: Any, mode: str) -> None:
        self.comp = _Comp()
        self.events = self.comp.events
        self.execute_dat = execute_dat
        for module in (execute_dat, script_top_dat):
            monkeypatch.setattr(module, "parent", lambda: self.comp, raising=False)
        monkeypatch.setattr(execute_dat, "op", self.comp.op, raising=False)
        monkeypatch.setattr(_FakeExporter, "events", self.events)

        self.comp.ops = {name: _Op(self.comp, name) for name in ("ImportBuffer", "slot_meta")}
        self.comp.ops["MonoAlphaFix"] = _MonoAlphaFix(self.comp, "MonoAlphaFix")
        self.import_buffer = self.comp.ops["ImportBuffer"]
        self.import_buffer.on_cook = lambda: script_top_dat.onCook(self.import_buffer)

        self.segment = _Segment()
        self.cuda = _Cuda()
        for module in (Importer, TDReceiver):  # the one that opens the segment
            monkeypatch.setattr(module, "SharedMemory", lambda name: _Shm(self.segment.data), raising=False)
        monkeypatch.setattr(TDReceiver, "get_cuda_runtime", lambda device: None)
        monkeypatch.setattr(TDReceiver, "CTypesCUDAAdapter", lambda runtime: self.cuda)
        for engine_module in (TDReceiver, TDSender):
            monkeypatch.setattr(engine_module, "free_retired_rings", lambda **_: self.events.append("free rings"))

        params = {"Mode": mode, "Ipcmemname": "frame_cycle", "Numslots": 2, "Active": True, "Debug": False}
        source = FakeTOPHandle(width=8, height=8, gpu_ptr=0x1000)
        self.host = _CompHost(self.comp, params, {"ExportBuffer": source})
        self.ext = self.new_extension()

    def new_extension(self) -> CUDAIPCExtension:
        """(Re-)initialize the extension, as TouchDesigner does when the COMP loads."""
        ext = CUDAIPCExtension(self.comp, host=self.host, config=TDSenderConfig(activation_barrier=False))
        resync = ext.resync_pars

        def _resync() -> bool:
            self.events.append("resync")
            return resync()

        ext.resync_pars = _resync
        self.comp.ext.CUDAIPCExtension = ext
        return ext

    def take(self) -> list[str]:
        out = list(self.events)
        self.events.clear()
        return out

    def frame_start(self) -> list[str]:
        self.execute_dat.onFrameStart(1)
        return self.take()

    def frame_end(self) -> list[str]:
        self.execute_dat.onFrameEnd(1)
        return self.take()


def _load_frozen(name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_v2_5_0", _FROZEN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["current", "v2.5.0", "old_execute_dat", "old_script_top_dat"])
def make_rig(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, fake_exporter_open: None):  # noqa: F811
    dats = [callbacks_template, script_top_callbacks]
    if request.param in ("v2.5.0", "old_execute_dat"):
        dats[0] = _load_frozen("callbacks_template")
    if request.param in ("v2.5.0", "old_script_top_dat"):
        dats[1] = _load_frozen("script_top_callbacks")
    return lambda mode: _Rig(monkeypatch, *dats, mode)


@pytest.fixture
def receiver(make_rig) -> _Rig:
    return make_rig("Receiver")


@pytest.fixture
def sender(make_rig) -> _Rig:
    return make_rig("Sender")


_SET_64X48 = ["ImportBuffer.outputresolution=9", "ImportBuffer.resolutionw=64", "ImportBuffer.resolutionh=48"]
_COPY_64X48 = ["copy 12288", "cook slot_meta"]  # 64 * 48 * 4 bytes, then the CHOP of that frame


def _streaming(rig: _Rig) -> _Rig:
    """Two frames: the connect frame, and the one that applies the resolution."""
    for _ in range(2):
        rig.segment.publish()
        rig.frame_start()
    return rig


# ---------------------------------------------------------------------------
# Receiver
# ---------------------------------------------------------------------------


def test_receiver_connect_frame_imports_then_sets_the_format(receiver: _Rig) -> None:
    receiver.segment.publish()

    assert receiver.frame_start() == [
        "resync",
        "free rings",
        "cook ImportBuffer",
        *_COPY_64X48,
        "ImportBuffer.format=rgba8fixed",
        "MonoAlphaFix.bypass=True",
    ]
    assert receiver.frame_end() == []


def test_receiver_second_frame_sets_the_resolution_before_the_import(receiver: _Rig) -> None:
    receiver.segment.publish()
    receiver.frame_start()
    receiver.segment.publish()

    assert receiver.frame_start() == ["free rings", "cook ImportBuffer", *_SET_64X48, *_COPY_64X48]


def test_receiver_steady_frame_only_imports(receiver: _Rig) -> None:
    _streaming(receiver).segment.publish()

    assert receiver.frame_start() == ["free rings", "cook ImportBuffer", *_COPY_64X48]


def test_receiver_without_a_new_frame_does_not_cook(receiver: _Rig) -> None:
    _streaming(receiver)

    assert receiver.frame_start() == ["free rings"]


@pytest.mark.parametrize("arrives", [True, False], ids=["in_time", "too_late"])
def test_receiver_waits_for_the_doorbell_before_it_repeats(
    receiver: _Rig, monkeypatch: pytest.MonkeyPatch, arrives: bool
) -> None:
    """The wait of the Framewaitms par (3 ms when the COMP has no such par) decides the cook."""
    _streaming(receiver)
    waits: list[int] = []

    def _wait(handle: object, timeout_ms: int) -> bool:  # noqa: ARG001
        waits.append(timeout_ms)
        if arrives:
            receiver.segment.publish()
        return arrives

    monkeypatch.setattr(TDReceiver, "cadence_wait_useful", lambda *_: True)
    monkeypatch.setattr(
        TDReceiver,
        "_doorbell",
        types.SimpleNamespace(
            wait=_wait, open_doorbell=lambda name: 1, doorbell_event_name=lambda name: name, close=lambda handle: None
        ),
    )

    cooked = ["cook ImportBuffer", *_COPY_64X48] if arrives else []
    assert receiver.frame_start() == ["free rings", *cooked]
    assert waits


def test_receiver_format_change_sets_the_format_then_the_resolution(receiver: _Rig) -> None:
    """The sender restarts with another size and format. The frame of the change imports nothing."""
    _streaming(receiver)
    receiver.segment.restart(_MONO_ALPHA_32F_32X16)

    assert receiver.frame_start() == [
        "free rings",
        "cook ImportBuffer",
        "ImportBuffer.format=monoalpha32float",
        "MonoAlphaFix.format=monoalpha32float",
        "MonoAlphaFix.outputredchan=red",
        "MonoAlphaFix.outputgreenchan=red",
        "MonoAlphaFix.outputbluechan=red",
        "MonoAlphaFix.outputalphachan=green",
        "MonoAlphaFix.bypass=False",
    ]
    assert receiver.frame_start() == [
        "free rings",
        "cook ImportBuffer",
        "ImportBuffer.outputresolution=9",
        "ImportBuffer.resolutionw=32",
        "ImportBuffer.resolutionh=16",
        "copy 4096",
        "cook slot_meta",
    ]


def test_receiver_logs_the_resolution_and_the_format(receiver: _Rig, capsys: pytest.CaptureFixture[str]) -> None:
    _streaming(receiver)

    lines = [line for line in capsys.readouterr().out.splitlines() if "ImportBuffer" in line]
    assert lines == [
        "[CUDAIPCExtension:Receiver] Set ImportBuffer pixel format to 'rgba8fixed'",
        "[CUDAIPCExtension:Receiver] Set ImportBuffer resolution to 64x48",
    ]


def test_receiver_that_is_off_cooks_and_imports_nothing(receiver: _Rig) -> None:
    receiver.host._params["Active"] = False

    receiver.segment.publish()
    assert receiver.frame_start() == ["resync", "free rings", "cook ImportBuffer"]


def test_receiver_without_an_import_buffer_frees_the_rings_only(receiver: _Rig) -> None:
    del receiver.comp.ops["ImportBuffer"]

    assert receiver.frame_start() == ["resync", "free rings"]


@pytest.mark.parametrize("error", [AttributeError, RuntimeError], ids=["attribute_error", "runtime_error"])
@pytest.mark.parametrize("par", ["resolutionw", "format"], ids=["resolution", "format"])
def test_receiver_that_cannot_set_a_par_logs_it_and_imports(
    receiver: _Rig, capsys: pytest.CaptureFixture[str], par: str, error: type[Exception]
) -> None:
    receiver.import_buffer.par.fail[par] = error("cannot set the par")
    receiver.segment.publish()
    first = receiver.frame_start()
    receiver.segment.publish()
    second = receiver.frame_start()

    assert "copy 12288" in first
    assert "copy 12288" in second
    failed = {"resolutionw": "resolution", "format": "pixel format"}[par]
    out = capsys.readouterr().out
    assert out.count(f"Could not set ImportBuffer {failed}") == 1  # reported once, not on each frame
    assert f"Set ImportBuffer {failed}" not in out


# ---------------------------------------------------------------------------
# Sender
# ---------------------------------------------------------------------------


def test_sender_exports_at_frame_end_then_cooks_the_slot_meta(sender: _Rig) -> None:
    assert sender.frame_start() == ["resync", "free rings"]
    assert sender.frame_end() == ["free rings"]  # opens the Exporter
    assert sender.frame_start() == ["free rings"]
    assert sender.frame_end() == ["export", "cook slot_meta"]


def test_sender_that_is_off_does_not_cook_the_slot_meta(sender: _Rig) -> None:
    sender.host._params["Active"] = False

    for _ in range(2):
        sender.frame_start()
        assert sender.frame_end() == []


def test_a_cook_of_the_import_buffer_in_sender_mode_does_nothing(sender: _Rig) -> None:
    """TouchDesigner cooks ImportBuffer itself, for example when its viewer is open."""
    sender.segment.publish()

    sender.import_buffer.cook()
    assert sender.take() == ["cook ImportBuffer (not forced)"]


# ---------------------------------------------------------------------------
# slot_meta: a frame never raises because of the CHOP
# ---------------------------------------------------------------------------


def _no_chop(rig: _Rig) -> None:
    del rig.comp.ops["slot_meta"]


def _raising_cook(rig: _Rig) -> None:
    def _raise() -> None:
        raise Exception("simulated td.tdError")  # td.tdError derives from Exception only  # noqa: TRY002

    rig.comp.ops["slot_meta"].on_cook = _raise


def _raising_lookup(rig: _Rig) -> None:
    op = rig.comp.op

    def _op(name: str) -> _Op | None:
        if name == "slot_meta":
            raise RuntimeError("no such op")
        return op(name)

    rig.comp.op = _op


_CHOP_FAULTS = pytest.mark.parametrize(
    "fault", [_no_chop, _raising_cook, _raising_lookup], ids=["absent", "cook_raises", "lookup_raises"]
)


@_CHOP_FAULTS
def test_receiver_imports_without_a_working_slot_meta_chop(receiver: _Rig, fault: Callable[[_Rig], None]) -> None:
    fault(receiver)
    receiver.segment.publish()

    events = receiver.frame_start()
    assert "copy 12288" in events
    assert "ImportBuffer.format=rgba8fixed" in events  # the step after the CHOP ran


@_CHOP_FAULTS
def test_sender_exports_without_a_working_slot_meta_chop(sender: _Rig, fault: Callable[[_Rig], None]) -> None:
    fault(sender)
    sender.frame_end()

    assert "export" in sender.frame_end()


# ---------------------------------------------------------------------------
# The resync of the pars runs first, until it is done
# ---------------------------------------------------------------------------


def test_a_missed_mode_change_takes_effect_in_the_same_frame_start(sender: _Rig) -> None:
    """A script wrote Mode in the call that loaded the .tox: no callback reported it."""
    sender.host._params["Mode"] = "Receiver"
    sender.segment.publish()

    events = sender.frame_start()
    assert events[0] == "resync"
    assert events[-4:] == [*_COPY_64X48, "ImportBuffer.format=rgba8fixed", "MonoAlphaFix.bypass=True"]


def test_a_missed_mode_change_stops_the_export_of_the_same_frame_end(sender: _Rig) -> None:
    """A loadTox() in mid-frame reaches Frame End before Frame Start."""
    sender.frame_start()
    sender.frame_end()
    sender.new_extension()
    sender.host._params["Mode"] = "Receiver"
    sender.take()

    events = sender.frame_end()
    assert events[0] == "resync"
    assert "export" not in events


def test_the_resync_repeats_until_the_frame_after_the_load(sender: _Rig) -> None:
    sender.host.abs_frame_value = 100
    assert sender.frame_start() == ["resync", "free rings"]
    assert sender.frame_end() == ["resync", "free rings"]  # opens the Exporter
    sender.host.abs_frame_value = 101
    assert sender.frame_start() == ["resync", "free rings"]
    assert sender.frame_end() == ["export", "cook slot_meta"]
    assert sender.frame_start() == ["free rings"]


def test_a_new_extension_instance_resyncs_again(sender: _Rig) -> None:
    sender.frame_start()
    sender.new_extension()
    sender.take()

    assert sender.frame_start() == ["resync", "free rings"]
    assert sender.frame_start() == ["free rings"]


def test_a_resync_that_raises_runs_once_and_the_frame_continues(sender: _Rig) -> None:
    def _raise() -> bool:
        sender.events.append("resync")
        raise RuntimeError("resync failed")

    sender.ext.resync_pars = _raise

    assert sender.frame_start() == ["resync", "free rings"]
    assert sender.frame_start() == ["free rings"]
