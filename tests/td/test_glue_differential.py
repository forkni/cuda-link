"""ADR-0018 guarantee: an older release's TD glue still runs on the current package.

The bootstrap accepts any install of the same major at or above a COMP's MIRROR_VERSION. That
is safe only while the TD glue (TDSender, TDReceiver, TDConfig, TDPixelFormat, TDHost,
CUDAIPCExtension) of every supported release still imports from, and builds its engines on,
the current package. This test proves it for each frozen glue snapshot under
``tests/td/fixtures/glue_v<X.Y.Z>/`` (CI checkouts are shallow and carry no tags, so the
snapshots are committed; add one per release).

Each snapshot runs in a ``python -I`` subprocess whose ``sys.path`` is only the snapshot folder
and ``src``. pytest's own ``pythonpath`` puts ``td_exporter`` first, and its mirror DAT files
would shadow the package -- the subprocess makes every bare name resolve to the package
through the current bootstrap's aliases, as library mode does inside TouchDesigner.

A snapshot below the package's ``__td_glue_min__`` is not supported: the bootstrap must refuse
it as ``glue_too_old`` instead.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "td" / "fixtures"
SNAPSHOTS = sorted(FIXTURES.glob("glue_v*"))
_GLUE_MIN_RE = re.compile(r'^__td_glue_min__\s*=\s*"([^"]+)"', re.MULTILINE)

_PROBE = r"""
import importlib.util, json, sys
from types import SimpleNamespace

snapshot, src, bootstrap_path, fakes_path, stamp = sys.argv[1:6]
sys.path[:0] = [snapshot, src]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

boot = load("CUDALinkBootstrap", bootstrap_path)
boot.MIRROR_VERSION = stamp                     # the snapshot release's own stamp
ok = boot._bootstrap(basefolder=src)
result = {"active": ok, "kind": boot.failure_kind, "error": boot.last_error}
if ok:
    fakes = load("_td_fakes", fakes_path)
    ext_module = __import__("CUDAIPCExtension")
    result["library_ready"] = ext_module.LIBRARY_READY
    result["library_error"] = ext_module.LIBRARY_ERROR
    engines = {}
    for mode in ("Sender", "Receiver"):
        host = fakes.FakeTDHost(params={"Mode": mode, "Ipcmemname": "glue_diff", "Numslots": 3, "Active": False})
        ext = ext_module.CUDAIPCExtension(SimpleNamespace(path="/glue_diff"), host=host)
        engines[mode] = type(ext._engine).__name__
    result["engines"] = engines
print("RESULT " + json.dumps(result))
"""


def _package_floor() -> str:
    match = _GLUE_MIN_RE.search((REPO_ROOT / "src" / "cuda_link" / "__init__.py").read_text(encoding="utf-8"))
    return match.group(1) if match else ""


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _run(snapshot: Path, stamp: str) -> dict[str, object]:
    proc = subprocess.run(
        [
            sys.executable,
            "-I",  # no user site, no PYTHON* env, no script dir: only the paths below
            "-X",
            "utf8",  # the bootstrap prints non-ASCII; -I ignores PYTHONIOENCODING
            "-c",
            _PROBE,
            str(snapshot),
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "td_exporter" / "CUDALinkBootstrap.py"),
            str(REPO_ROOT / "td_exporter" / "_td_fakes.py"),
            stamp,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        cwd=str(snapshot),
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, f"probe failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return json.loads(lines[-1][len("RESULT ") :])


def test_there_is_at_least_one_glue_snapshot() -> None:
    assert SNAPSHOTS, f"no glue snapshots under {FIXTURES}"


@pytest.mark.parametrize("snapshot", SNAPSHOTS, ids=[s.name for s in SNAPSHOTS])
def test_snapshot_glue_runs_on_the_current_package(snapshot: Path) -> None:
    stamp = snapshot.name.removeprefix("glue_v")
    floor = _package_floor()
    result = _run(snapshot, stamp)
    if floor and _version_key(stamp) < _version_key(floor):
        assert result["active"] is False and result["kind"] == "glue_too_old", result
    else:
        assert result["active"] is True, result
        assert result["library_ready"] is True, result
        assert result["engines"] == {"Sender": "TDSenderEngine", "Receiver": "TDReceiverEngine"}, result
