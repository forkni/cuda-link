# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
The example receiver keeps frames on the GPU when its Python has no usable torch.

Problem: the launcher starts the system Python, which often has cupy but no torch. The example
then went straight to numpy, which copies each frame to the CPU. A torch or cupy that imports
but has no CUDA device stopped the example at the start.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "td_exporter" / "example_receiver_python.py"

_MISSING = "None"
_TORCH_CUDA = "NS(cuda=NS(is_available=lambda: True))"
_TORCH_CPU = "NS(cuda=NS(is_available=lambda: False))"
_CUPY_CUDA = "NS(cuda=NS(runtime=NS(getDeviceCount=lambda: 1)))"
_CUPY_NO_DEVICE = "NS(cuda=NS(runtime=NS(getDeviceCount=lambda: 1 // 0)))"


def _choose(requested: str, torch: str, cupy: str, tmp_path: Path) -> tuple[str, str]:
    """(chosen mode, printed text) of the example, in a new Python with these two libraries."""
    package = tmp_path / "peer" / "cuda_link"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("__version__ = 'peer-build'\n")
    (package / "_console.py").write_text("def install_console_ctrl_handler(*args, **kwargs):\n    return None\n")
    code = (
        "import runpy, sys\n"
        "from types import SimpleNamespace as NS\n"
        f"sys.modules['torch'] = {torch}\n"
        f"sys.modules['cupy'] = {cupy}\n"
        f"script = runpy.run_path({str(_SCRIPT)!r}, run_name='loaded_by_test')\n"
        f"print('CHOSEN', script['_choose_frame_mode']({requested!r}))\n"
    )
    env = dict(os.environ, CUDALINK_PEER_LIB_PATH=str(tmp_path / "peer"), PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60
    )
    assert result.returncode == 0, result.stderr
    text, _, chosen = result.stdout.rpartition("CHOSEN ")
    return chosen.strip(), text


@pytest.mark.parametrize(
    ("requested", "torch", "cupy", "expected"),
    [
        pytest.param("torch", _MISSING, _CUPY_CUDA, "cupy", id="no-torch"),
        pytest.param("torch", _TORCH_CPU, _CUPY_CUDA, "cupy", id="cpu-only-torch"),
        pytest.param("torch", _MISSING, _MISSING, "numpy", id="no-torch-no-cupy"),
        pytest.param("torch", _MISSING, _CUPY_NO_DEVICE, "numpy", id="no-torch-cupy-without-device"),
        pytest.param("cupy", _TORCH_CUDA, _MISSING, "numpy", id="cupy-requested-but-missing"),
    ],
)
def test_unusable_library_falls_back_and_says_so(
    requested: str, torch: str, cupy: str, expected: str, tmp_path: Path
) -> None:
    chosen, text = _choose(requested, torch, cupy, tmp_path)

    assert chosen == expected
    assert f"{requested!r} cannot be used" in text
    assert f"using {expected}" in text
    assert sys.executable in text, "the user must see which Python lacks the library"
    assert ("to the CPU" in text) == (expected == "numpy")


@pytest.mark.parametrize("requested", ["torch", "cupy", "numpy"], ids=str)
def test_usable_library_is_kept_without_a_message(requested: str, tmp_path: Path) -> None:
    assert _choose(requested, _TORCH_CUDA, _CUPY_CUDA, tmp_path) == (requested, "")
