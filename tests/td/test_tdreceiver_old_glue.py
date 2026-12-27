"""The .tox Receiver of each supported release still receives with the current package (ADR-0018).

``test_glue_differential.py`` proves that the frozen glue builds its engines. This test runs its
Receiver: connect, a frame, a restart of the sender, a shutdown. The frozen ``TDReceiver.py``
calls the connect helpers of ``Importer`` (``check_header``, ``open_slot``, ``_RetryState``, ...),
so a changed argument or result of one of them fails here.

Fake CUDA, one small SharedMemory segment, and the ``python -I`` subprocess of the differential test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from .test_glue_differential import _PROBE, REPO_ROOT, SNAPSHOTS, _package_floor, _version_key

pytest.importorskip("numpy")

_RECEIVE = r"""
from ctypes import c_void_p
from multiprocessing.shared_memory import SharedMemory

from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.shm_protocol import (
    FORMAT_KIND_UNSIGNED, Metadata, SHMLayout, bump_version, publish_frame, set_shutdown, write_header,
)

class Cuda(FakeCUDAAdapter):
    def create_stream_with_priority(self, flags=1, priority=None):
        return c_void_p(0x5000)

name = sys.argv[6]
layout = SHMLayout(2)
shm = SharedMemory(name=name, create=True, size=layout.total_size)

def start(tag, height):
    Metadata(8, height, 4, FORMAT_KIND_UNSIGNED, 8, 0, 8 * height * 4).pack_into(shm.buf, layout)
    write_header(shm.buf, 2, 0)
    for slot in range(2):
        offset = layout.mem_handle_offset(slot)
        shm.buf[offset : offset + 128] = bytes([tag * 16 + slot]) * 128
    shm.buf[layout.shutdown_offset] = 0
    bump_version(shm.buf)

engine = ext_module.CUDAIPCExtension(
    SimpleNamespace(path="/old_glue"),
    host=fakes.FakeTDHost(params={"Mode": "Receiver", "Ipcmemname": name, "Numslots": 2, "Active": True}),
)._engine
engine.cuda = Cuda()
top = fakes.FakeTOPHandle()
steps = {}
try:
    steps["no segment content"] = engine.import_frame(top)
    start(1, 4)
    engine.request_immediate_reconnect()
    steps["connected"] = [engine.import_frame(top), engine.is_ready(), len(engine.cuda.opened_mem_handles)]
    publish_frame(shm.buf, layout, 1, host_timestamp=0.0)
    steps["frame"] = [engine.import_frame(top), engine.import_frame(top)]
    start(2, 6)
    publish_frame(shm.buf, layout, 1, host_timestamp=0.0)
    steps["restart"] = [engine.import_frame(top), engine.import_frame(top), len(engine.cuda.opened_mem_handles)]
    steps["sizes"] = [call[1] for call in top.copy_cuda_calls]
    set_shutdown(shm.buf, layout)
    steps["shutdown"] = [engine.import_frame(top), engine.is_ready(), len(engine.cuda.opened_mem_handles)]
finally:
    engine.cleanup()
    shm.close()
    shm.unlink()
print("STEPS " + json.dumps(steps))
"""


def _stamp(snapshot: Path) -> str:
    return snapshot.name.removeprefix("glue_v")


# The releases at or above the glue floor. The differential test checks that older ones are refused.
_SUPPORTED = [s for s in SNAPSHOTS if _version_key(_stamp(s)) >= _version_key(_package_floor())]


@pytest.mark.parametrize("snapshot", _SUPPORTED, ids=[s.name for s in _SUPPORTED])
def test_the_frozen_receiver_receives_with_the_current_package(snapshot: Path) -> None:
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-I",
            "-X",
            "utf8",
            "-c",
            _PROBE + _RECEIVE,
            str(snapshot),
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "td_exporter" / "CUDALinkBootstrap.py"),
            str(REPO_ROOT / "td_exporter" / "_td_fakes.py"),
            _stamp(snapshot),
            f"test_old_glue_{uuid.uuid4().hex[:8]}",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        cwd=str(snapshot),
        env={k: v for k, v in os.environ.items() if k != "CUDALINK_LIB_PATH"},
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("STEPS ")]
    assert proc.returncode == 0 and lines, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    assert json.loads(lines[-1][len("STEPS ") :]) == {
        "no segment content": False,
        "connected": [False, True, 2],
        "frame": [True, False],
        "restart": [False, True, 2],
        "sizes": [8 * 4 * 4, 8 * 6 * 4],
        "shutdown": [False, False, 0],
    }
