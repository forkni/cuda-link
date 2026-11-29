"""Unit tests for the importer's cached CUDA device probes.

The eager zero-copy view builds in Importer._connect() are gated on these probes,
so a torch or cupy that imports but has no usable CUDA does not stop connect().
No GPU needed: the probed module is replaced by a fake for each test.
"""

from __future__ import annotations

import logging
import types

import pytest

import cuda_link.importer as _imp_mod


def _fake_torch(is_available: object) -> types.SimpleNamespace:
    """A torch stand-in whose cuda.is_available is the given callable."""
    return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=is_available))


@pytest.fixture
def _torch_probe(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Torch importable, empty probe cache."""
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_TORCH_CUDA", None)
    return monkeypatch


def test_torch_probe_false_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_imp_mod, "TORCH_AVAILABLE", False)
    assert _imp_mod._torch_cuda_usable() is False


@pytest.mark.parametrize(("available", "expected"), [(True, True), (False, False)], ids=["cuda", "cpu_only"])
def test_torch_probe_follows_is_available(_torch_probe: pytest.MonkeyPatch, available: bool, expected: bool) -> None:
    _torch_probe.setattr(_imp_mod, "torch", _fake_torch(lambda: available))
    assert _imp_mod._torch_cuda_usable() is expected


def test_torch_probe_raising_is_false_and_logged(
    _torch_probe: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A broken torch install must not stop connect(), and must not be silent."""

    def _raise() -> bool:
        raise RuntimeError("CUDA driver initialization failed")

    _torch_probe.setattr(_imp_mod, "torch", _fake_torch(_raise))
    with caplog.at_level(logging.WARNING, logger="cuda_link.importer"):
        assert _imp_mod._torch_cuda_usable() is False
    assert any("CUDA driver initialization failed" in r.getMessage() for r in caplog.records)


def test_torch_probe_is_cached_per_module(_torch_probe: pytest.MonkeyPatch) -> None:
    """One probe per torch module; a swapped-in torch is probed again, no manual reset."""
    calls: list[str] = []

    def _probe(name: str, result: bool) -> object:
        def _is_available() -> bool:
            calls.append(name)
            return result

        return _is_available

    _torch_probe.setattr(_imp_mod, "torch", _fake_torch(_probe("a", True)))
    assert _imp_mod._torch_cuda_usable() is True
    assert _imp_mod._torch_cuda_usable() is True
    assert calls == ["a"]

    _torch_probe.setattr(_imp_mod, "torch", _fake_torch(_probe("b", False)))
    assert _imp_mod._torch_cuda_usable() is False
    assert calls == ["a", "b"]


# ---------------------------------------------------------------------------
# CuPy probe
# ---------------------------------------------------------------------------


def _fake_cupy(get_device_count: object) -> types.SimpleNamespace:
    """A cupy stand-in whose cuda.runtime.getDeviceCount is the given callable."""
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDeviceCount=get_device_count))
    )


@pytest.fixture
def _cupy_probe(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """CuPy importable, empty probe cache."""
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(_imp_mod, "_CUPY_CUDA", None)
    return monkeypatch


def test_cupy_probe_false_without_cupy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_imp_mod, "CUPY_AVAILABLE", False)
    assert _imp_mod._cupy_cuda_usable() is False


@pytest.mark.parametrize(("count", "expected"), [(0, False), (1, True), (2, True)], ids=["none", "one", "two"])
def test_cupy_probe_needs_at_least_one_device(_cupy_probe: pytest.MonkeyPatch, count: int, expected: bool) -> None:
    _cupy_probe.setattr(_imp_mod, "cp", _fake_cupy(lambda: count))
    assert _imp_mod._cupy_cuda_usable() is expected


def test_cupy_probe_raising_is_false_and_logged(
    _cupy_probe: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No driver, or a driver too old for the wheel: getDeviceCount raises."""

    def _raise() -> int:
        raise RuntimeError("cudaErrorInsufficientDriver: CUDA driver version is insufficient")

    _cupy_probe.setattr(_imp_mod, "cp", _fake_cupy(_raise))
    with caplog.at_level(logging.WARNING, logger="cuda_link.importer"):
        assert _imp_mod._cupy_cuda_usable() is False
    assert any("cudaErrorInsufficientDriver" in r.getMessage() for r in caplog.records)


def test_cupy_probe_is_cached_per_module(_cupy_probe: pytest.MonkeyPatch) -> None:
    """One probe per cupy module; a swapped-in cupy is probed again, no manual reset."""
    calls: list[str] = []

    def _probe(name: str, count: int) -> object:
        def _get_device_count() -> int:
            calls.append(name)
            return count

        return _get_device_count

    _cupy_probe.setattr(_imp_mod, "cp", _fake_cupy(_probe("a", 1)))
    assert _imp_mod._cupy_cuda_usable() is True
    assert _imp_mod._cupy_cuda_usable() is True
    assert calls == ["a"]

    _cupy_probe.setattr(_imp_mod, "cp", _fake_cupy(_probe("b", 0)))
    assert _imp_mod._cupy_cuda_usable() is False
    assert calls == ["a", "b"]
