# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""CUDAIPCExtension.sender_menu: the running senders that a .tox Receiver offers (ADR-0019)."""

from __future__ import annotations

import os

import CUDAIPCExtension as ext_module  # noqa: N813 -- the module, not the class
import pytest
from fakes import FakeTDHost
from SenderDirectory import SenderInfo, SenderKind


def _sender(name: str, pid: int = 4242) -> SenderInfo:
    return SenderInfo(
        name=name,
        pid=pid,
        kind=SenderKind.PYTHON,
        program="python.exe",
        width=640,
        height=360,
        channels=4,
        dtype="uint8",
    )


class _Running:
    """The senders that run, and how often the menu asked for them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *senders: SenderInfo) -> None:
        self.senders = list(senders)
        self.reads = 0
        self.now = 50.0
        monkeypatch.setattr(ext_module, "list_senders", self._list)
        monkeypatch.setattr(ext_module.time, "monotonic", lambda: self.now)

    def _list(self) -> list[SenderInfo]:
        self.reads += 1
        return list(self.senders)


def _extension(mode: str) -> ext_module.CUDAIPCExtension:
    params = {"Mode": mode, "Ipcmemname": "typed", "Numslots": 3, "Active": False}
    return ext_module.CUDAIPCExtension(None, host=FakeTDHost(params=params))


def test_a_receiver_offers_the_running_senders(monkeypatch: pytest.MonkeyPatch) -> None:
    _Running(monkeypatch, _sender("cam_a"), _sender("cam_b", pid=77))

    menu = _extension("Receiver").sender_menu()

    assert menu.menuNames == ("cam_a", "cam_b")
    assert menu.menuLabels == ("cam_a (python.exe 4242, 640x360)", "cam_b (python.exe 77, 640x360)")


def test_a_receiver_does_not_offer_a_sender_of_its_own_process(monkeypatch: pytest.MonkeyPatch) -> None:
    _Running(monkeypatch, _sender("own", pid=os.getpid()), _sender("other"))

    assert _extension("Receiver").sender_menu().menuNames == ("other",)


def test_a_sender_offers_no_name(monkeypatch: pytest.MonkeyPatch) -> None:
    running = _Running(monkeypatch, _sender("cam_a"))

    menu = _extension("Sender").sender_menu()

    assert (menu.menuNames, menu.menuLabels, running.reads) == ((), (), 0)


def test_the_menu_reads_the_list_at_most_four_times_a_second(monkeypatch: pytest.MonkeyPatch) -> None:
    """TouchDesigner evaluates menuSource on each frame while a parameter window is open."""
    running = _Running(monkeypatch, _sender("cam_a"))
    ext = _extension("Receiver")
    ext.sender_menu()
    running.senders.clear()

    running.now += 0.2
    assert ext.sender_menu().menuNames == ("cam_a",)
    assert running.reads == 1

    running.now += 0.05
    assert ext.sender_menu().menuNames == ()
    assert running.reads == 2


class _Dependency:
    """tdu.Dependency: counts the reads and the changes."""

    def __init__(self, val: object = None) -> None:
        self._val = val
        self.reads = 0
        self.changes = 0

    @property
    def val(self) -> object:
        self.reads += 1
        return self._val

    def modified(self) -> None:
        self.changes += 1


@pytest.mark.parametrize("mode", ["Receiver", "Sender"], ids=["receiver", "sender"])
def test_each_menu_asks_for_one_refresh(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """TouchDesigner keeps the menu until a dependency that it read changes.

    A Sender asks too: after a switch to Receiver, its menu must not stay empty.
    """
    _Running(monkeypatch, _sender("cam_a"))
    later: list[tuple] = []
    monkeypatch.setattr(ext_module, "Dependency", _Dependency)
    monkeypatch.setattr(ext_module, "op", type("op", (), {"TDResources": "resources"}), raising=False)
    ext = _extension(mode)
    monkeypatch.setattr(ext_module, "run", lambda *args, **delay: later.append((args, delay)), raising=False)
    age = ext._sender_menu_age

    ext.sender_menu()
    ext.sender_menu()

    assert (age.reads, age.changes) == (2, 0)
    [((code, refresh), delay)] = later
    assert (code, delay) == ("args[0]()", {"delayMilliSeconds": 250, "delayRef": "resources"})

    refresh()
    assert age.changes == 1

    ext.sender_menu()
    assert len(later) == 2


def test_the_menu_is_empty_without_the_library() -> None:
    """The stand-in that the module defines when the import of cuda_link fails."""
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(ext_module.__file__).read_text(encoding="utf-8"))
    handler = next(
        handler
        for node in tree.body
        if isinstance(node, ast.Try)
        for handler in node.handlers
        if handler.name == "_library_error"
    )
    stand_in = next(node for node in handler.body if isinstance(node, ast.FunctionDef) and node.name == "list_senders")
    stand_in.returns = None
    namespace: dict = {}
    exec(compile(ast.Module([stand_in], []), "stand_in", "exec"), namespace)  # noqa: S102 -- our own source

    assert namespace["list_senders"]() == []
