"""
The sender directory (ADR-0019): the shared list of the live senders of a Windows session.

The first part tests the records on a plain buffer and runs on every platform. The second part
uses the real named mapping and mutex, with a name of its own (see conftest.py). No GPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import signal
import struct
import subprocess
import sys
import textwrap
import threading
import uuid
from collections.abc import Callable, Iterator
from multiprocessing.shared_memory import SharedMemory

import pytest

from cuda_link import ExportPolicy, FrameSpec, SenderInfo, SenderKind, list_senders
from cuda_link import sender_directory as sd
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.cuda_runtime_types import SenderConflictError
from cuda_link.exporter import _OPEN_EXPORTERS, Exporter, sender_conflict
from cuda_link.shm_protocol import SHMLayout, set_shutdown

OWN = 1000
OTHER = 2000
NOW = 1_000_000

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the directory exists on Windows only")


# ---------------------------------------------------------------------------
# The records on a buffer
# ---------------------------------------------------------------------------


def _table() -> memoryview:
    buf = memoryview(bytearray(sd.TOTAL_SIZE))
    assert sd._init_header(buf)
    return buf


def _put(
    buf: memoryview,
    index: int,
    name: str,
    *,
    pid: int = OTHER,
    kind: SenderKind = SenderKind.PYTHON,
    claimed_at: int = NOW,
) -> None:
    sd._write_record(buf, index, pid, kind, claimed_at, name.encode(), b"prog.exe")


def _judge(*, running: Callable[[int], bool] = lambda pid: True, live: bool = False) -> sd._Judge:
    return sd._Judge(own_pid=OWN, now_ms=NOW, is_running=running, is_live=lambda name, pid: live)


def test_a_record_reads_back_as_it_was_written() -> None:
    buf = _table()
    _put(buf, 5, "Kämera 左", pid=0xFFFF_FFFC, kind=SenderKind.CPP, claimed_at=2**63)

    assert sd._read_records(buf) == [
        sd._Record(5, 0xFFFF_FFFC, SenderKind.CPP, 2**63, "Kämera 左", "prog.exe"),
    ]


def test_a_cleared_record_leaves_no_byte_behind() -> None:
    buf = _table()
    empty = bytes(buf)
    _put(buf, 63, "cam")

    sd._clear_record(buf, 63)

    assert bytes(buf) == empty


def test_a_half_written_record_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pid goes in last, so a process that is killed before that leaves no record."""
    buf = _table()

    class _KilledError(Exception):
        pass

    class _Pid:
        def pack_into(self, target: memoryview, offset: int, pid: int) -> None:
            if pid != 0:
                raise _KilledError
            struct.pack_into("<I", target, offset, pid)

    monkeypatch.setattr(sd, "_PID", _Pid())
    with pytest.raises(_KilledError):
        _put(buf, 0, "cam")

    assert b"cam" in bytes(buf)  # the other fields are there
    assert sd._read_records(buf) == []


def test_a_mapping_with_another_layout_is_not_used() -> None:
    buf = memoryview(bytearray(sd.TOTAL_SIZE))
    buf[4] = 2  # layout version 2

    assert sd._init_header(buf) is False
    assert buf[0] == 0  # and not written to


@pytest.mark.parametrize(
    ("offset", "raw"),
    [
        (0, b"\0\0\0\0"),
        (4, b"\0"),
        (4, b"\x04"),
        (16, b"\0"),
        (16, b"\xff"),
        (16, b"x" * sd.NAME_SIZE),
    ],
    ids=["no-pid", "kind-zero", "kind-unknown", "no-name", "name-not-utf8", "name-without-end"],
)
def test_a_bad_record_is_not_read_and_its_place_is_free(offset: int, raw: bytes) -> None:
    buf = _table()
    _put(buf, 0, "cam")
    at = sd._offset(0) + offset
    buf[at : at + len(raw)] = raw

    assert sd._read_records(buf) == []
    assert sd._slot_for(buf, "cam", SenderKind.PYTHON, _judge()) == 0


def test_a_program_name_without_end_does_not_hide_the_sender() -> None:
    buf = _table()
    _put(buf, 0, "cam")
    at = sd._offset(0) + 16 + sd.NAME_SIZE
    buf[at : at + sd.PROGRAM_SIZE] = b"x" * sd.PROGRAM_SIZE

    assert [(r.name, r.program) for r in sd._read_records(buf)] == [("cam", "")]


@pytest.mark.parametrize(
    ("text", "fitted"),
    [("abc", b"abc"), ("abcdefgh", b"abcdefg"), ("abcdef左", b"abcdef")],
    ids=["short", "cut", "cut-at-a-character"],
)
def test_a_long_program_name_is_cut_at_a_character(text: str, fitted: bytes) -> None:
    assert sd._fit(text, 8) == fitted


@pytest.mark.parametrize(
    ("age_ms", "live", "running", "held"),
    [
        (0, False, True, True),
        (sd.CLAIM_FRESH_MS - 1, False, True, True),
        (sd.CLAIM_FRESH_MS, False, True, False),
        (sd.CLAIM_FRESH_MS, True, True, True),
        (-15, False, True, True),
        (-sd.CLAIM_FRESH_MS, False, True, False),
        (0, True, False, False),
    ],
    ids=[
        "new-claim",
        "claim-at-the-limit",
        "old-claim",
        "publishing",
        "a-tick-ahead",
        "far-in-the-future",
        "process-ended",
    ],
)
def test_who_holds_a_name(age_ms: int, live: bool, running: bool, held: bool) -> None:
    buf = _table()
    _put(buf, 0, "cam", claimed_at=NOW - age_ms)

    holder = sd._holder(buf, "cam", SenderKind.PYTHON, _judge(running=lambda pid: running, live=live))

    assert holder == (OTHER if held else None)


def test_another_name_is_free() -> None:
    buf = _table()
    _put(buf, 0, "cam")

    assert sd._holder(buf, "cam2", SenderKind.PYTHON, _judge()) is None


@pytest.mark.parametrize(
    ("listed", "asking", "held"),
    [
        (SenderKind.CPP, SenderKind.PYTHON, True),
        (SenderKind.CPP, SenderKind.TOX, True),
        (SenderKind.TOX, SenderKind.CPP, True),
        (SenderKind.PYTHON, SenderKind.CPP, True),
        (SenderKind.PYTHON, SenderKind.TOX, False),
        (SenderKind.TOX, SenderKind.TOX, False),
        (SenderKind.CPP, SenderKind.CPP, False),
    ],
    ids=lambda v: v.name.lower() if isinstance(v, SenderKind) else ("held" if v else "own-check"),
)
def test_two_senders_of_one_process(listed: SenderKind, asking: SenderKind, held: bool) -> None:
    """The directory decides between the two sides; inside one side its own check does."""
    buf = _table()
    _put(buf, 0, "cam", pid=OWN, kind=listed)

    assert sd._holder(buf, "cam", asking, _judge()) == (OWN if held else None)


def test_a_sender_that_opens_again_takes_its_own_record() -> None:
    buf = _table()
    _put(buf, 0, "other")
    _put(buf, 1, "cam", pid=OWN)

    assert sd._slot_for(buf, "cam", SenderKind.PYTHON, _judge()) == 1


def test_a_new_name_goes_to_the_first_empty_place() -> None:
    buf = _table()
    _put(buf, 0, "a")
    _put(buf, 2, "b")

    assert sd._slot_for(buf, "cam", SenderKind.PYTHON, _judge()) == 1


def test_a_full_table_gives_the_place_of_an_ended_process() -> None:
    buf = _table()
    for i in range(sd.MAX_RECORDS):
        _put(buf, i, f"cam{i}", pid=OTHER + i)

    assert sd._slot_for(buf, "new", SenderKind.PYTHON, _judge()) is None
    assert sd._slot_for(buf, "new", SenderKind.PYTHON, _judge(running=lambda pid: pid != OTHER + 40)) == 40


# ---------------------------------------------------------------------------
# The real mapping and mutex
# ---------------------------------------------------------------------------


def _name() -> str:
    return f"test_directory_{uuid.uuid4().hex[:8]}"


def _open(name: str, cuda: FakeCUDAAdapter | None = None, kind: SenderKind = SenderKind.PYTHON) -> Exporter:
    return Exporter.open(
        FrameSpec(shm_name=name, height=4, width=6, channels=2, dtype="float16", num_slots=2),
        policy=ExportPolicy.for_testing(),
        cuda=cuda or FakeCUDAAdapter(device=0),
        sender_kind=kind,
    )


@contextlib.contextmanager
def _writer() -> Iterator[memoryview]:
    """The real table, held open as a sender does, to put records in by hand."""
    directory = sd._Directory(create=True)
    assert directory.buf is not None
    sd._init_header(directory.buf)
    try:
        yield directory.buf
    finally:
        directory.close()


@contextlib.contextmanager
def _live_segment(name: str, pid: int) -> Iterator[SharedMemory]:
    layout = SHMLayout(2)
    segment = SharedMemory(name=name, create=True, size=layout.total_size)
    try:
        image = layout.build_buffer(sender_pid=pid)
        segment.buf[: len(image)] = image
        yield segment
    finally:
        segment.close()
        with contextlib.suppress(FileNotFoundError):
            segment.unlink()


@contextlib.contextmanager
def _busy_mutex() -> Iterator[None]:
    """Another thread holds the mutex of the directory."""
    held, free = threading.Event(), threading.Event()

    def hold() -> None:
        directory = sd._Directory(create=True)
        with directory.locked(1000):
            held.set()
            free.wait(30)
        directory.close()

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(30)
    try:
        yield
    finally:
        free.set()
        thread.join()


def _now() -> int:
    return ctypes.WinDLL("kernel32").GetTickCount64() if sys.platform == "win32" else 0


@pytest.mark.skipif(sys.platform == "win32", reason="the other systems have no directory")
def test_other_systems_have_no_list_and_no_refusal() -> None:
    name = _name()

    assert list_senders() == []
    assert sd.name_holder(name) is None
    claim = sd.take_name(name)
    assert claim.listed is False
    claim.release()


@windows_only
def test_no_sender_no_list() -> None:
    assert list_senders() == []


@windows_only
def test_an_open_sender_is_in_the_list_until_it_closes() -> None:
    name = _name()
    exporter = _open(name, kind=SenderKind.TOX)
    try:
        (info,) = list_senders()
        assert info == SenderInfo(
            name=name,
            pid=os.getpid(),
            kind=SenderKind.TOX,
            program=info.program,
            width=6,
            height=4,
            channels=2,
            dtype="float16",
        )
        assert info.program.lower().endswith(".exe")
        assert "\\" not in info.program
    finally:
        exporter.close()

    assert list_senders() == []


@windows_only
def test_a_closed_sender_leaves_no_record() -> None:
    with _writer() as buf:  # keeps the mapping alive, as another sender does
        exporter = _open(_name())
        assert len(sd._read_records(buf)) == 1

        exporter.close()

        assert sd._read_records(buf) == []


@windows_only
def test_the_list_is_sorted_by_name() -> None:
    base = _name()
    exporters = [_open(base + suffix) for suffix in "cab"]
    try:
        assert [s.name for s in list_senders()] == [base + "a", base + "b", base + "c"]
    finally:
        for exporter in exporters:
            exporter.close()


@windows_only
@pytest.mark.parametrize("step", ["malloc", "stream"], ids=["during-the-allocation", "before-it"])
def test_a_sender_that_fails_to_open_gives_its_claim_back(step: str) -> None:
    name = _name()
    cuda = FakeCUDAAdapter(device=0)
    if step == "malloc":
        cuda.fail_on_malloc_count = 2
    else:
        cuda.fail_on_stream_create = True

    with pytest.raises(RuntimeError):
        _open(name, cuda)

    assert name not in _OPEN_EXPORTERS
    assert sd.name_holder(name, SenderKind.CPP) is None  # CPP: also sees a record of this process


@windows_only
def test_the_name_is_claimed_before_the_first_allocation() -> None:
    name = _name()
    seen: list[int | None] = []

    class Watching(FakeCUDAAdapter):
        def malloc(self, size: int) -> ctypes.c_void_p:
            seen.append(sd.name_holder(name, SenderKind.CPP))
            assert list_senders() == []  # claimed, but it does not publish yet
            return super().malloc(size)

    _open(name, Watching(device=0)).close()

    assert seen[0] == os.getpid()


@windows_only
def test_a_thread_that_opens_the_name_during_the_allocation_is_refused() -> None:
    name = _name()
    refused: list[str] = []

    class Racing(FakeCUDAAdapter):
        def malloc(self, size: int) -> ctypes.c_void_p:
            with pytest.raises(SenderConflictError) as error:
                _open(name)
            refused.append(str(error.value))
            return super().malloc(size)

    _open(name, Racing(device=0)).close()

    assert all("already has a sender in this process" in text for text in refused)
    assert refused


@windows_only
def test_the_flag_is_set_before_the_claim_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other order lets a new sender take the name while the segment still looks live."""
    name = _name()
    exporter = _open(name)
    flags: list[bool] = []
    release = sd.Claim.release

    def watched(self: sd.Claim) -> None:
        flags.append(sd._is_live(name, os.getpid()))
        release(self)

    monkeypatch.setattr(sd.Claim, "release", watched)
    exporter.close()

    assert flags == [False]


@windows_only
@pytest.mark.parametrize("kind", [SenderKind.PYTHON, SenderKind.TOX], ids=["python", "tox"])
def test_an_out_top_of_this_process_keeps_an_exporter_off_its_name(kind: SenderKind) -> None:
    """Before, the segment named this process, and the Exporter took the name over."""
    name = _name()
    cuda = FakeCUDAAdapter(device=0)
    with _live_segment(name, os.getpid()), _writer() as buf:
        sd._write_record(buf, 0, os.getpid(), SenderKind.CPP, 1, name.encode(), b"td.exe")

        assert "already has a sender in this process" in (sender_conflict(name, kind) or "")
        with pytest.raises(SenderConflictError, match="already has a sender in this process"):
            _open(name, cuda, kind)
        assert cuda.allocations == {}
        assert name not in _OPEN_EXPORTERS


@windows_only
def test_the_claim_of_another_process_is_refused_with_its_process_id(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _name()
    monkeypatch.setattr(sd, "_is_running", lambda pid: pid == OTHER)
    with _writer() as buf:
        sd._write_record(buf, 0, OTHER, SenderKind.CPP, _now(), name.encode(), b"td.exe")

        assert f"running sender (process {OTHER})" in (sender_conflict(name) or "")
        with pytest.raises(SenderConflictError, match=rf"running sender \(process {OTHER}\)"):
            _open(name)


@windows_only
@pytest.mark.parametrize("name", ["n" * 127, "ü" * 63], ids=["ascii", "two-byte"])
def test_the_longest_name_is_listed(name: str) -> None:
    claim = sd.take_name(name)
    try:
        assert claim.listed
        assert sd.name_holder(name, SenderKind.CPP) == os.getpid()
    finally:
        claim.release()


@windows_only
@pytest.mark.parametrize("name", ["n" * 128, "ü" * 64, "bad\ud800"], ids=["ascii", "two-byte", "not-utf8"])
def test_a_name_with_no_place_in_the_record_is_not_listed(name: str) -> None:
    claim = sd.take_name(name)

    assert claim.listed is False
    claim.release()


@windows_only
def test_a_sender_starts_unlisted_when_the_table_is_full(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _name()
    monkeypatch.setattr(sd, "_is_running", lambda pid: True)
    with _writer() as buf:
        for i in range(sd.MAX_RECORDS):
            sd._write_record(buf, i, OTHER, SenderKind.PYTHON, _now(), f"full{i}".encode(), b"p")
        full = bytes(buf)
        exporter = _open(name)
        try:
            assert exporter.is_ready()
            assert list_senders() == []
        finally:
            exporter.close()
        assert bytes(buf) == full


@windows_only
def test_a_sender_starts_unlisted_when_the_directory_is_busy(caplog: pytest.LogCaptureFixture) -> None:
    name = _name()
    with _busy_mutex(), caplog.at_level(logging.DEBUG, logger=sd.logger.name):
        exporter = _open(name)
        try:
            assert exporter.is_ready()
        finally:
            exporter.close()

    assert "is not in the sender directory" in caplog.text


@windows_only
def test_the_list_can_be_read_while_the_directory_is_busy() -> None:
    name = _name()
    exporter = _open(name)
    try:
        with _busy_mutex():
            assert [s.name for s in list_senders()] == [name]
    finally:
        exporter.close()


@windows_only
def test_a_refused_sender_does_not_wait_for_a_busy_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """It asks on each cook, so each ms of waiting is lost from the frame."""
    name = _name()
    claim = sd.take_name(name)
    waits: list[int] = []
    locked = sd._Directory.locked

    def _recorded(directory: sd._Directory, wait_ms: int) -> contextlib.AbstractContextManager[bool]:
        waits.append(wait_ms)
        return locked(directory, wait_ms)

    try:
        with _busy_mutex():
            monkeypatch.setattr(sd._Directory, "locked", _recorded)
            assert sd.name_holder(name, SenderKind.CPP) is None
        assert sd.name_holder(name, SenderKind.CPP) == os.getpid()
        assert waits == [0, 0]
    finally:
        claim.release()


@windows_only
def test_a_claim_that_could_not_be_removed_ends_by_its_age(monkeypatch: pytest.MonkeyPatch) -> None:
    name = _name()
    claim = sd.take_name(name)
    with _writer():  # another sender keeps the mapping alive
        with _busy_mutex():
            claim.release()
        assert sd.name_holder(name, SenderKind.CPP) == os.getpid()

        monkeypatch.setattr(sd, "CLAIM_FRESH_MS", 0)
        assert sd.name_holder(name, SenderKind.CPP) is None


@windows_only
def test_an_old_claim_does_not_remove_the_one_that_replaced_it() -> None:
    """An Exporter that was dropped is closed by the garbage collector, after its successor opened."""
    name = _name()
    old = sd.take_name(name)
    _OPEN_EXPORTERS.pop(name)  # the record of this process is weak: it is gone with the Exporter
    new = sd.take_name(name)
    try:
        old.release()
        assert sd.name_holder(name, SenderKind.CPP) == os.getpid()
        assert _OPEN_EXPORTERS.get(name) is new
    finally:
        new.release()


@windows_only
def test_release_can_be_called_again() -> None:
    claim = sd.take_name(_name())
    claim.release()
    claim.release()

    assert claim.listed is False


@windows_only
def test_a_mapping_of_another_program_is_left_alone() -> None:
    with _writer() as buf:
        buf[0:4] = b"ABCD"
        before = bytes(buf)
        claim = sd.take_name(_name())

        assert claim.listed is False
        assert sd.name_holder("x") is None
        assert list_senders() == []
        assert bytes(buf) == before


@windows_only
def test_a_mapping_that_is_too_small_is_not_used() -> None:
    small = sd._k32.CreateFileMappingW(sd._INVALID_HANDLE_VALUE, None, sd._PAGE_READWRITE, 0, 4096, sd.MAP_NAME)
    try:
        assert sd.take_name(_name()).listed is False
        assert list_senders() == []
    finally:
        sd._k32.CloseHandle(small)


_UNCONFIRMED = ["other-pid", "closed", "crashed", "short"]


@windows_only
def test_a_claim_without_a_segment_is_not_listed() -> None:
    with _writer() as buf:
        sd._write_record(buf, 0, OTHER, SenderKind.PYTHON, _now(), _name().encode(), b"p")
        assert list_senders() == []


@windows_only
@pytest.mark.parametrize("state", _UNCONFIRMED, ids=_UNCONFIRMED)
def test_a_record_that_its_segment_does_not_confirm_is_not_listed(state: str, monkeypatch: pytest.MonkeyPatch) -> None:
    name = _name()
    monkeypatch.setattr(sd, "_is_running", lambda pid: state != "crashed")
    with _writer() as buf:
        sd._write_record(buf, 0, OTHER, SenderKind.PYTHON, _now(), name.encode(), b"p")
        with _live_segment(name, OTHER) as segment:
            assert len(list_senders()) == (0 if state == "crashed" else 1)
            if state == "other-pid":
                sd._write_record(buf, 0, OTHER + 4, SenderKind.PYTHON, _now(), name.encode(), b"p")
            elif state == "closed":
                set_shutdown(segment.buf, SHMLayout(2))
            elif state == "short":
                monkeypatch.setattr(SHMLayout, "total_size", property(lambda self: 1 << 20))
            assert list_senders() == []


@windows_only
def test_one_name_is_listed_once() -> None:
    name = _name()
    with _live_segment(name, os.getpid()), _writer() as buf:
        for index, kind in enumerate((SenderKind.TOX, SenderKind.CPP)):
            sd._write_record(buf, index, os.getpid(), kind, _now(), name.encode(), b"p")

        assert [(s.name, s.kind) for s in list_senders()] == [(name, SenderKind.TOX)]


# ---------------------------------------------------------------------------
# Several processes
# ---------------------------------------------------------------------------

_CHILD = """
    import os, sys, time
    from cuda_link import ExportPolicy, Exporter, FrameSpec
    from cuda_link import sender_directory as sd
    from cuda_link._cuda_adapters import FakeCUDAAdapter
    from cuda_link.cuda_runtime_types import SenderConflictError

    sd.MAP_NAME, name, slow = sys.argv[1], sys.argv[2], float(sys.argv[3])

    class Slow(FakeCUDAAdapter):
        def malloc(self, size):
            print("allocating", flush=True)
            time.sleep(slow)
            return super().malloc(size)

    print("ready", os.getpid(), flush=True)
    sys.stdin.readline()
    try:
        exporter = Exporter.open(
            FrameSpec(shm_name=name, height=4, width=4, num_slots=2),
            policy=ExportPolicy.for_testing(),
            cuda=Slow(device=0),
        )
    except SenderConflictError:
        print("refused", flush=True)
    else:
        print("open", flush=True)
        sys.stdin.readline()
        exporter.close()
"""


def _child(name: str, slow: float = 0.0) -> tuple[subprocess.Popen[str], int]:
    return _start(_CHILD, name, str(slow))


def _start(code: str, *args: str) -> tuple[subprocess.Popen[str], int]:
    """A child that said "ready", and its process id. Popen.pid is not enough: the python.exe of a
    venv on Windows is a launcher, and the interpreter is a child of it."""
    child = subprocess.Popen(  # noqa: S603 -- our own interpreter
        [sys.executable, "-c", textwrap.dedent(code), sd.MAP_NAME, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    return child, int(_wait_for(child, "ready").split()[1])


def _wait_for(child: subprocess.Popen[str], *words: str) -> str:
    """The next line of the child that starts with one of *words*."""
    assert child.stdout is not None
    for line in child.stdout:
        if line.split()[:1] and line.split()[0] in words:
            return line.strip()
    pytest.fail(f"the child ended before {words}")


def _go(child: subprocess.Popen[str]) -> None:
    assert child.stdin is not None
    child.stdin.write("\n")
    child.stdin.flush()


@windows_only
def test_a_sender_that_still_allocates_keeps_its_name_in_another_process() -> None:
    """Before, the name looked free here until the first sender had written its segment."""
    name = _name()
    child, pid = _child(name, slow=1.0)
    try:
        _go(child)
        _wait_for(child, "allocating")

        with pytest.raises(SenderConflictError, match=rf"process {pid}\)"):
            _open(name)

        assert _wait_for(child, "open", "refused") == "open"
        assert [(s.name, s.pid) for s in list_senders()] == [(name, pid)]
    finally:
        child.communicate("\n", timeout=60)


@windows_only
def test_of_two_processes_that_start_at_once_one_gets_the_name() -> None:
    name = _name()
    children = [_child(name, slow=0.2)[0] for _ in range(2)]
    try:
        for child in children:
            _go(child)
        assert sorted(_wait_for(child, "open", "refused") for child in children) == ["open", "refused"]
    finally:
        for child in children:
            child.communicate("\n", timeout=60)


@windows_only
def test_a_killed_sender_leaves_the_list_and_its_name_is_free() -> None:
    kept, killed = _name(), _name()
    children = {name: _child(name) for name in (kept, killed)}
    try:
        for child, _ in children.values():
            _go(child)
            _wait_for(child, "open")
        assert {s.name for s in list_senders()} == {kept, killed}
        receiver = SharedMemory(name=killed)  # its segment outlives the crash

        child, pid = children[killed]
        os.kill(pid, signal.SIGTERM)  # TerminateProcess on Windows: no cleanup runs
        child.wait(timeout=60)

        assert [s.name for s in list_senders()] == [kept]
        _open(killed).close()
        receiver.close()
    finally:
        for child, _ in children.values():
            child.communicate("\n" if child.poll() is None else None, timeout=60)


@windows_only
def test_a_process_killed_with_the_mutex_does_not_block_the_directory() -> None:
    code = """
        import os, sys
        from cuda_link import sender_directory as sd
        sd.MAP_NAME = sys.argv[1]
        directory = sd._Directory(create=True)
        lock = directory.locked(1000)  # without the name, the lock is released at once
        assert lock.__enter__()
        print("ready", os.getpid(), flush=True)
        sys.stdin.readline()
    """
    with _writer():  # keeps the mapping and the mutex alive
        child, pid = _start(code)
        os.kill(pid, signal.SIGTERM)
        child.communicate(timeout=60)

        claim = sd.take_name(_name())
        assert claim.listed
        claim.release()
