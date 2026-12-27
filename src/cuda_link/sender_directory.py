# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
Sender directory: who holds a segment name, and the list of the live senders (ADR-0019).

Public surface:
  list_senders() -> list[SenderInfo]      the names a receiver can connect to now

For senders (Exporter uses these; an application does not need them):
  take_name(name, kind) -> Claim          take the name before the first GPU allocation, or raise
  claim.release()                         give it back
  name_conflict(name, kind) -> str | None why take_name() would refuse now; takes nothing
  RefusedName                             when a refused sender may take the name

A name has at most one live sender. Three checks decide together who holds it:
  1. the claims of this process (two sender COMPs in one TouchDesigner have one process id);
  2. the segment: its header names a process that still runs, with the shutdown flag clear;
  3. the directory: a claim on a segment that does not exist yet, and a C++ Out TOP of this process.

The senders keep the directory themselves in a named mapping, guarded by a named mutex. The mapping
lives while a process holds it, so a claim keeps its handle open. The segment of a sender decides
if that sender is live; the directory adds the names, and the time before the segment exists.

The directory is on Windows only. Elsewhere list_senders() returns [], a claim is not listed, and
the first two checks decide.

The layout is also in cpp_top/src/core/sender_directory.h. tests/fixtures of the C++ TOPs hold
the two together (scripts/gen_golden_shm.py, sender_directory.bin).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import struct
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import IntEnum
from multiprocessing.shared_memory import SharedMemory

from ._doorbell import ProcessWatch
from .cuda_runtime_types import SenderConflictError
from .shm_protocol import DtypeCodec, Metadata, SHMLayout, read_num_slots, running_sender_pid

logger = logging.getLogger(__name__)

# A changed layout gets a new mapping name (_v2), so two layouts never share one mapping.
MAP_NAME = "cudalink_senders_v1"

MAGIC = 0x44534C43  # "CLSD" in memory
LAYOUT_VERSION = 1
MAX_RECORDS = 64
HEADER_SIZE = 32
RECORD_SIZE = 224
TOTAL_SIZE = HEADER_SIZE + MAX_RECORDS * RECORD_SIZE
NAME_SIZE = 128  # with the terminating zero
PROGRAM_SIZE = 64  # with the terminating zero

_HEADER = struct.Struct("<IIII16x")  # magic, layout version, record count, record size
_RECORD = struct.Struct(f"<IIQ{NAME_SIZE}s{PROGRAM_SIZE}s16x")  # pid, kind, claimed_at, name, program
_PID = struct.Struct("<I")

# A claim blocks its name for this long while its segment does not exist yet. The sender allocates
# its GPU buffers in that time. An older claim with no live segment is one whose removal failed.
CLAIM_FRESH_MS = 5000

# How long a name must stay free before a refused sender takes it. A sender that closes and opens
# again (a size change, an Active toggle) leaves its name free for up to about 100 ms; this keeps
# the name for it. The C++ Out TOP has the same two values (cpp_top/src/core/sender_liveness.h,
# kRefusedNameFreeMs and kRefusedNameMaxStepMs).
REFUSED_NAME_FREE_MS = 1000
# The most that one check adds to that time. The name is only seen at each check: after a stall of
# the checks, a holder that changes its size again and again can be in the next gap.
REFUSED_NAME_MAX_STEP_MS = 250

_READ_WAIT_MS = 10
_WRITE_WAIT_MS = 100

_FILE_MAP_READ = 0x0004
_FILE_MAP_ALL_ACCESS = 0xF001F
_PAGE_READWRITE = 0x04
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0x0
_WAIT_ABANDONED = 0x80
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

if os.name == "nt":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileMappingW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_wchar_p,
    ]
    _k32.CreateFileMappingW.restype = ctypes.c_void_p
    _k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    _k32.OpenFileMappingW.restype = ctypes.c_void_p
    _k32.MapViewOfFile.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_size_t,
    ]
    _k32.MapViewOfFile.restype = ctypes.c_void_p
    _k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    _k32.UnmapViewOfFile.restype = ctypes.c_int
    _k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    _k32.CreateMutexW.restype = ctypes.c_void_p
    _k32.OpenMutexW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    _k32.OpenMutexW.restype = ctypes.c_void_p
    _k32.ReleaseMutex.argtypes = [ctypes.c_void_p]
    _k32.ReleaseMutex.restype = ctypes.c_int
    _k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _k32.WaitForSingleObject.restype = ctypes.c_uint32
    _k32.CloseHandle.argtypes = [ctypes.c_void_p]
    _k32.CloseHandle.restype = ctypes.c_int
    _k32.GetTickCount64.argtypes = []
    _k32.GetTickCount64.restype = ctypes.c_uint64
    _k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    _k32.GetModuleFileNameW.restype = ctypes.c_uint32
else:
    _k32 = None


class SenderKind(IntEnum):
    """Which code publishes. It tells two senders of one TouchDesigner process apart."""

    PYTHON = 1
    TOX = 2
    CPP = 3


@dataclass(frozen=True)
class SenderInfo:
    """One live sender. Size and format are the ones its segment has now."""

    name: str
    pid: int
    kind: SenderKind
    program: str
    width: int
    height: int
    channels: int
    dtype: str


class NameHeldError(Exception):
    """Another sender has the name in the directory."""

    def __init__(self, pid: int) -> None:
        super().__init__(f"process {pid} holds the name")
        self.pid = pid


# ---------------------------------------------------------------------------
# The records: pure code on a buffer, no system call. The caller holds the mutex.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Record:
    index: int
    pid: int
    kind: SenderKind
    claimed_at: int
    name: str
    program: str


def _text(raw: bytes) -> str | None:
    """The zero-terminated UTF-8 text of a field; None when it is empty or not valid."""
    head, zero, _ = raw.partition(b"\0")
    if not zero or not head:
        return None
    try:
        return head.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _fit(text: str, size: int) -> bytes:
    """*text* as UTF-8, cut at a character so that a zero still fits in *size* bytes."""
    return text.encode("utf-8", "replace")[: size - 1].decode("utf-8", "ignore").encode("utf-8")


def _offset(index: int) -> int:
    return HEADER_SIZE + index * RECORD_SIZE


def _header_is_ours(buf: memoryview) -> bool:
    return _HEADER.unpack_from(buf, 0) == (MAGIC, LAYOUT_VERSION, MAX_RECORDS, RECORD_SIZE)


def _init_header(buf: memoryview) -> bool:
    """Write the header of a new mapping (all zero). False for a mapping with another layout."""
    if not any(buf[:HEADER_SIZE]):
        _HEADER.pack_into(buf, 0, MAGIC, LAYOUT_VERSION, MAX_RECORDS, RECORD_SIZE)
    return _header_is_ours(buf)


def _read_record(buf: memoryview, index: int) -> _Record | None:
    """The record at *index*; None when it is empty or a field is not valid."""
    pid, kind, claimed_at, raw_name, raw_program = _RECORD.unpack_from(buf, _offset(index))
    name = _text(raw_name)
    if pid == 0 or name is None or kind not in SenderKind._value2member_map_:
        return None
    return _Record(index, pid, SenderKind(kind), claimed_at, name, _text(raw_program) or "")


def _read_records(buf: memoryview) -> list[_Record]:
    return [record for i in range(MAX_RECORDS) if (record := _read_record(buf, i)) is not None]


def _write_record(
    buf: memoryview, index: int, pid: int, kind: SenderKind, claimed_at: int, name: bytes, program: bytes
) -> None:
    """The pid goes in last: a process that is killed in between leaves an empty record."""
    _clear_record(buf, index)
    _RECORD.pack_into(buf, _offset(index), 0, kind, claimed_at, name, program)
    _PID.pack_into(buf, _offset(index), pid)


def _clear_record(buf: memoryview, index: int) -> None:
    _PID.pack_into(buf, _offset(index), 0)
    buf[_offset(index) : _offset(index) + RECORD_SIZE] = bytes(RECORD_SIZE)


def _same_side(a: SenderKind, b: SenderKind) -> bool:
    """Two senders whose own code tells them apart in one process (Exporter knows all Exporters)."""
    return (a is SenderKind.CPP) == (b is SenderKind.CPP)


@dataclass(frozen=True)
class _Judge:
    """What the rules ask about a holder, so that the rules themselves are pure."""

    own_pid: int
    now_ms: int
    is_running: Callable[[int], bool]
    is_live: Callable[[str, int], bool]

    def holds_its_name(self, record: _Record) -> bool:
        """True while the sender of the record runs and publishes, or is about to."""
        if not self.is_running(record.pid):
            return False
        # abs(): _take() can write a claim that is a few ms ahead of the clock.
        fresh = abs(self.now_ms - record.claimed_at) < CLAIM_FRESH_MS
        return fresh or self.is_live(record.name, record.pid)


def _segment_holder(segment: memoryview, judge: _Judge) -> int | None:
    """The pid of the sender of another process that publishes on *segment*; None when it is free.

    A sender that closed set the shutdown flag; one that crashed left a pid that no longer runs.
    A segment that names this process does not say which sender: the other two checks do.
    """
    try:
        pid = running_sender_pid(segment)
    except (OSError, BufferError, IndexError, ValueError):
        return None  # an unreadable header names no sender
    return pid if pid not in (0, judge.own_pid) and judge.is_running(pid) else None


def _holder(buf: memoryview, name: str, kind: SenderKind, judge: _Judge) -> int | None:
    """The pid of the sender that keeps a sender of *kind* in this process off *name*."""
    for record in _read_records(buf):
        if record.name != name:
            continue
        if record.pid == judge.own_pid and _same_side(record.kind, kind):
            continue
        if judge.holds_its_name(record):
            return record.pid
    return None


def _slot_for(buf: memoryview, name: str, kind: SenderKind, judge: _Judge) -> int | None:
    """Where a sender that may take *name* writes its record; None when the table is full.

    The caller checked _holder(), so a record that has this name is ours or an old one.
    """
    records = {record.index: record for record in _read_records(buf)}
    for record in records.values():
        if record.name == name:
            return record.index
    for index in range(MAX_RECORDS):
        if index not in records:
            return index
    for record in records.values():
        if not judge.holds_its_name(record):
            return record.index
    return None


# ---------------------------------------------------------------------------
# The mapping and the mutex (Windows)
# ---------------------------------------------------------------------------


class _Directory:
    """An open view of the mapping. create=True makes the mapping when no sender runs yet."""

    def __init__(self, *, create: bool) -> None:
        self._mapping: object = None
        self._mutex: object = None
        self._address: int | None = None
        self.buf: memoryview | None = None
        mutex_name = MAP_NAME + "_mutex"
        if create:
            self._mapping = _k32.CreateFileMappingW(
                _INVALID_HANDLE_VALUE, None, _PAGE_READWRITE, 0, TOTAL_SIZE, MAP_NAME
            )
            self._mutex = _k32.CreateMutexW(None, False, mutex_name)
        else:
            self._mapping = _k32.OpenFileMappingW(_FILE_MAP_READ, False, MAP_NAME)
            self._mutex = _k32.OpenMutexW(_SYNCHRONIZE, False, mutex_name)
        if not self._mapping or (create and not self._mutex):
            self.close()
            return
        # Fails for a mapping that is smaller than TOTAL_SIZE, so each read stays inside the view.
        access = _FILE_MAP_ALL_ACCESS if create else _FILE_MAP_READ
        self._address = _k32.MapViewOfFile(self._mapping, access, 0, 0, TOTAL_SIZE)
        if not self._address:
            self.close()
            return
        self.buf = memoryview((ctypes.c_ubyte * TOTAL_SIZE).from_address(self._address)).cast("B")

    @contextlib.contextmanager
    def locked(self, wait_ms: int) -> Iterator[bool]:
        """Hold the mutex. Gives False when it did not come in time; nothing is held then.

        A mutex that a killed process held counts as taken: each record is checked when it is read.
        """
        got = bool(self._mutex) and _k32.WaitForSingleObject(self._mutex, wait_ms) in (_WAIT_OBJECT_0, _WAIT_ABANDONED)
        try:
            yield got
        finally:
            if got:
                _k32.ReleaseMutex(self._mutex)

    def close(self) -> None:
        self.buf = None
        if self._address:
            _k32.UnmapViewOfFile(self._address)
            self._address = None
        for handle in (self._mapping, self._mutex):
            if handle:
                _k32.CloseHandle(handle)
        self._mapping = self._mutex = None


def _is_running(pid: int) -> bool:
    """True until the process with this id has ended. The one answer for every check of a name.

    A process that is still shutting down counts as running, and so does one that this process
    may not open. The system can give the id of an ended process to a new one.
    """
    watch = ProcessWatch(pid)
    try:
        return not watch.exited()
    finally:
        watch.close()


@contextlib.contextmanager
def _segment(name: str) -> Iterator[memoryview | None]:
    """The bytes of the segment *name*; None when it does not exist or may not be opened."""
    try:
        segment = SharedMemory(name=name)
    except (OSError, ValueError):
        segment = None
    try:
        yield segment.buf if segment else None
    finally:
        if segment:
            segment.close()


def _is_live(name: str, pid: int) -> bool:
    """True when the segment *name* says that process *pid* publishes now."""
    with _segment(name) as buf:
        return buf is not None and running_sender_pid(buf) == pid


def _judge() -> _Judge:
    return _Judge(os.getpid(), _k32.GetTickCount64() if _k32 else 0, _is_running, _is_live)


def _program() -> str:
    """File name of this program, for example TouchDesigner.exe."""
    path = ctypes.create_unicode_buffer(1024)
    _k32.GetModuleFileNameW(None, path, len(path))
    return path.value.rpartition("\\")[2]


# ---------------------------------------------------------------------------
# For senders
# ---------------------------------------------------------------------------


class Claim:
    """What one sender holds on its name: a record in this process, and one in the directory.

    Without a place in the directory (listed is False) only the record of this process and the
    segment protect the name.
    """

    def __init__(self) -> None:
        self._directory: _Directory | None = None
        self._record: tuple[int, int, str] | None = None  # index, claimed_at, name
        self._name: str | None = None  # the key in _OPEN_EXPORTERS

    @property
    def listed(self) -> bool:
        return self._record is not None

    def _hold(self, name: str) -> bool:
        """Record the name in this process, in one step. False when another claim has it."""
        if _OPEN_EXPORTERS.setdefault(name, self) is not self:
            return False
        self._name = name
        return True

    def _list(self, name: str, kind: SenderKind) -> None:
        """Record the name in the directory, for the other processes.

        Raises NameHeldError when another sender publishes on the name, or claimed it a moment ago.
        When the directory cannot be used (not Windows, busy, full, a name over 127 bytes) the
        claim stays unlisted and the sender starts.
        """
        if _k32 is None:
            return
        directory = _Directory(create=True)
        try:
            if directory.buf is not None:
                self._take(directory, name, kind)
        finally:
            if not self.listed:
                directory.close()
        if not self.listed:
            logger.debug("Sender %r is not in the sender directory", name)

    def _take(self, directory: _Directory, name: str, kind: SenderKind) -> None:
        try:
            raw_name = name.encode("utf-8")
        except UnicodeEncodeError:
            return
        if not raw_name or len(raw_name) >= NAME_SIZE or 0 in raw_name:
            return
        with directory.locked(_WRITE_WAIT_MS) as got:
            if not got or directory.buf is None or not _init_header(directory.buf):
                return
            judge = _judge()
            holder = _holder(directory.buf, name, kind, judge)
            if holder is not None:
                raise NameHeldError(holder)
            index = _slot_for(directory.buf, name, kind, judge)
            if index is None:
                return
            # Later than the record that it replaces: release() of an older claim of this process
            # must not find this one (GetTickCount64 has steps of about 16 ms).
            old = _read_record(directory.buf, index)
            claimed_at = max(judge.now_ms, old.claimed_at + 1) if old and old.pid == judge.own_pid else judge.now_ms
            _write_record(
                directory.buf, index, judge.own_pid, kind, claimed_at, raw_name, _fit(_program(), PROGRAM_SIZE)
            )
            self._directory = directory
            self._record = (index, claimed_at, name)

    def release(self) -> None:
        """Give the name back. Safe to call more than once. Never raises."""
        held, self._name = self._name, None
        if held is not None and _OPEN_EXPORTERS.get(held) is self:
            del _OPEN_EXPORTERS[held]
        directory, self._directory = self._directory, None
        record, self._record = self._record, None
        if directory is None or record is None:
            return
        index, claimed_at, name = record
        with directory.locked(_WRITE_WAIT_MS) as got:
            if got and directory.buf is not None:
                now = _read_record(directory.buf, index)
                if now and (now.pid, now.claimed_at, now.name) == (os.getpid(), claimed_at, name):
                    _clear_record(directory.buf, index)
            else:
                logger.debug("Sender directory is busy; the claim of %r ends by its age", name)
        directory.close()


# The claim of each open Exporter of this process, by name. Weak: an Exporter that was dropped
# without close() does not block its name.
_OPEN_EXPORTERS: weakref.WeakValueDictionary[str, Claim] = weakref.WeakValueDictionary()


def _held_in_this_process(name: str) -> str:
    return f"SharedMemory {name!r} already has a sender in this process; close it or use a different shm_name"


def _held_by(name: str, pid: int) -> str:
    """The refusal for a name that process *pid* holds; this process for a C++ Out TOP in it."""
    if pid == os.getpid():
        return _held_in_this_process(name)
    return (
        f"SharedMemory {name!r} already has a running sender (process {pid}); "
        "close that sender or use a different shm_name"
    )


def _cannot_open(name: str, error: Exception) -> str:
    return f"SharedMemory {name!r} cannot be opened: {error}"


def _conflict_before_the_directory(name: str) -> str | None:
    """The first two checks: the claims of this process, then the segment.

    Raises OSError or ValueError when the segment cannot be opened.
    """
    if _OPEN_EXPORTERS.get(name) is not None:
        return _held_in_this_process(name)
    try:
        segment = SharedMemory(name=name)
    except FileNotFoundError:
        return None
    try:
        buf = segment.buf  # None only after close()
        holder = None if buf is None else _segment_holder(buf, _judge())
    finally:
        segment.close()
    return None if holder is None else _held_by(name, holder)


def name_conflict(name: str, kind: SenderKind = SenderKind.PYTHON) -> str | None:
    """Why take_name() would refuse *name* now, with the same text; None when the name is free.

    Takes nothing, never waits and never raises for a name, so a refused sender can ask on each
    cook. A segment that cannot be opened is not a free name. The caller must not hold the name
    itself.
    """
    try:
        conflict = _conflict_before_the_directory(name)
    except (OSError, ValueError) as e:
        return _cannot_open(name, e)
    if conflict is not None:
        return conflict
    holder = name_holder(name, kind)
    return None if holder is None else _held_by(name, holder)


def take_name(name: str, kind: SenderKind = SenderKind.PYTHON) -> Claim:
    """Take *name* for a sender, before it allocates or writes anything.

    Raises:
        SenderConflictError: a live sender holds the name, or its segment is there but this
            process may not open it (its sender runs as administrator, for example). Nothing is
            taken then.
    """
    try:
        conflict = _conflict_before_the_directory(name)
    except PermissionError as e:
        raise SenderConflictError(_cannot_open(name, e)) from e
    if conflict is not None:
        raise SenderConflictError(conflict)
    taken = Claim()
    # A thread of this process can have taken the name since the check.
    if not taken._hold(name):
        raise SenderConflictError(_held_in_this_process(name))
    try:
        taken._list(name, kind)
    except BaseException as e:
        taken.release()
        if isinstance(e, NameHeldError):
            raise SenderConflictError(_held_by(name, e.pid)) from None
        raise
    return taken


def name_holder(name: str, kind: SenderKind = SenderKind.PYTHON) -> int | None:
    """The process whose record in the directory keeps a sender of *kind* off *name*; None when
    there is none. The third check of name_conflict().

    Never waits: a refused sender asks on each cook. None also when the directory is busy, so
    take_name() still decides.
    """
    if _k32 is None:
        return None
    directory = _Directory(create=False)
    try:
        if directory.buf is None:
            return None
        with directory.locked(0) as got:
            if not got or not _header_is_ours(directory.buf):
                return None
            return _holder(directory.buf, name, kind, _judge())
    finally:
        directory.close()


class RefusedName:
    """The wait of a refused sender: it takes the name when the name stays free, not at the first gap.

    Pure: the caller asks name_conflict() and brings the time. Twin of RefusedName in
    cpp_top/src/core/sender_liveness.h, with one difference: this one stays refused after
    may_take() said yes, until reset(), because the start that follows can still fail.
    """

    def __init__(self) -> None:
        self._refused = False
        self._free_ms = 0.0
        self._last_free_check_ms: float | None = None  # None: the last check saw the name held

    @property
    def refused(self) -> bool:
        return self._refused

    def may_take(self, *, held: bool, now_ms: float) -> bool:
        """True when the sender may take the name now. A sender that was never refused has no delay.

        *held*: another sender has the name now. *now_ms*: any clock that does not go back.
        """
        if held:
            self._refused = True
            self._last_free_check_ms = None
            return False
        if not self._refused:
            return True
        if self._last_free_check_ms is None:
            self._free_ms = 0.0
        else:
            self._free_ms += min(now_ms - self._last_free_check_ms, REFUSED_NAME_MAX_STEP_MS)
        self._last_free_check_ms = now_ms
        return self._free_ms >= REFUSED_NAME_FREE_MS

    def reset(self) -> None:
        """Not refused now: the sender started, failed for another reason, or starts over."""
        self._refused = False
        self._last_free_check_ms = None


# ---------------------------------------------------------------------------
# For receivers
# ---------------------------------------------------------------------------


def _describe(record: _Record) -> SenderInfo | None:
    """The live sender of a record; None when its segment does not confirm it."""
    with _segment(record.name) as buf:
        if buf is None or running_sender_pid(buf) != record.pid:
            return None
        layout = SHMLayout(read_num_slots(buf))
        if len(buf) < layout.total_size:
            return None
        meta = Metadata.read_from(buf, layout)
    if not _is_running(record.pid):
        return None  # it crashed, and a receiver still holds its segment
    return SenderInfo(
        name=record.name,
        pid=record.pid,
        kind=record.kind,
        program=record.program,
        width=meta.width,
        height=meta.height,
        channels=meta.num_comps,
        dtype=DtypeCodec.decode(meta.format_kind, meta.bits_per_comp, meta.flags),
    )


def list_senders() -> list[SenderInfo]:
    """The senders that publish now in this Windows session, by name. [] on other systems.

    A sender is in the list only while its own segment confirms it, so a sender that crashed is
    gone at the next call. Not listed: a sender older than cuda-link 2.5.0, and one that found no
    place in the directory (see Claim).
    """
    if _k32 is None:
        return []
    directory = _Directory(create=False)
    try:
        if directory.buf is None:
            return []
        # Without the mutex the copy can hold a half-written record. Each one is checked below.
        with directory.locked(_READ_WAIT_MS):
            image = memoryview(bytes(directory.buf))
    finally:
        directory.close()
    if not _header_is_ours(image):
        return []
    found: dict[str, SenderInfo] = {}
    for record in _read_records(image):
        info = _describe(record)
        if info is not None:
            found.setdefault(info.name, info)
    return [found[name] for name in sorted(found)]
