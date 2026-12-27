# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""Real holders of a segment name: other processes, their segments and their claims.

For the tests of sender admission, which must run the whole rule and not a replaced half of it.
The claims go into the sender directory of the test (tests/conftest.py gives it a name of its own).
"""

from __future__ import annotations

import contextlib
import ctypes
import subprocess
import sys
from collections.abc import Iterator
from multiprocessing.shared_memory import SharedMemory

from cuda_link import SenderKind
from cuda_link import sender_directory as sd
from cuda_link._doorbell import ProcessWatch
from cuda_link.shm_protocol import SHMLayout, set_shutdown

_CHILD = "import os, sys; print(os.getpid(), flush=True); os._exit(int(sys.stdin.readline() or 0))"


@contextlib.contextmanager
def running_process(*, exit_code: int = 0) -> Iterator[tuple[int, subprocess.Popen[str]]]:
    """A process that runs until the block ends, or until ``end_process()``.

    The id is the one that the process gives. Popen.pid is not enough: the python.exe of a venv
    on Windows is a launcher, and the interpreter is a child of it.
    """
    child = subprocess.Popen(  # noqa: S603 -- our own interpreter
        [sys.executable, "-c", _CHILD], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert child.stdout is not None
    try:
        yield int(child.stdout.readline()), child
    finally:
        if child.poll() is None:
            child.communicate(f"{exit_code}\n", timeout=60)


@contextlib.contextmanager
def ended_process(*, exit_code: int = 0) -> Iterator[int]:
    """The id of a process that ended with *exit_code*. No new process gets the id in the block:
    on Windows an open handle keeps it."""
    with running_process() as (pid, child):
        watch = ProcessWatch(pid)
        child.communicate(f"{exit_code}\n", timeout=60)
        try:
            yield pid
        finally:
            watch.close()


@contextlib.contextmanager
def segment_of(name: str, pid: int, *, num_slots: int = 2, closed: bool = False) -> Iterator[SharedMemory]:
    """The segment that a sender of process *pid* leaves: it publishes, or it closed."""
    layout = SHMLayout(num_slots)
    segment = SharedMemory(name=name, create=True, size=layout.total_size)
    try:
        image = layout.build_buffer(sender_pid=pid)
        segment.buf[: len(image)] = image
        if closed:
            set_shutdown(segment.buf, layout)
        yield segment
    finally:
        segment.close()
        with contextlib.suppress(FileNotFoundError):
            segment.unlink()


@contextlib.contextmanager
def claim_of(name: str, pid: int, *, age_ms: int = 0, kind: SenderKind = SenderKind.PYTHON) -> Iterator[None]:
    """The record of a sender of process *pid* in the sender directory (Windows)."""
    directory = sd._Directory(create=True)
    assert directory.buf is not None
    try:
        assert sd._init_header(directory.buf)
        claimed_at = ctypes.WinDLL("kernel32").GetTickCount64() - age_ms
        sd._write_record(directory.buf, 0, pid, kind, claimed_at, name.encode(), b"other.exe")
        yield
    finally:
        directory.close()


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [  # noqa: RUF012 -- ctypes reads it from the class
        ("length", ctypes.c_uint32),
        ("descriptor", ctypes.c_void_p),
        ("inherit", ctypes.c_int),
    ]


@contextlib.contextmanager
def segment_without_access(name: str) -> Iterator[None]:
    """A segment that nobody may open, as the one of a sender that runs as administrator (Windows)."""
    kernel32, advapi32 = ctypes.WinDLL("kernel32"), ctypes.WinDLL("advapi32")
    kernel32.CreateFileMappingW.restype = ctypes.c_void_p
    descriptor = ctypes.c_void_p()
    nobody = "D:P"  # an access list with no entry
    assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(nobody, 1, ctypes.byref(descriptor), None)
    attributes = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), descriptor, 0)
    no_file, read_write = ctypes.c_void_p(-1), 0x04
    mapping = kernel32.CreateFileMappingW(no_file, ctypes.byref(attributes), read_write, 0, 4096, name)
    kernel32.LocalFree(descriptor)
    assert mapping
    try:
        yield
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(mapping))
