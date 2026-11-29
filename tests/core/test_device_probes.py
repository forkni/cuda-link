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
