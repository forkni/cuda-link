# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""scripts/tox_sender_menu.py: Ipcmemname of the .tox becomes a string menu and keeps its state.

The fake par acts as TouchDesigner 2025.32820 and 2025.33550 did on 2026-12-26: replace=True gives
a new par with nothing of the old one, and writing expr changes the mode.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from CUDAIPCExtension import CUDAIPCExtension

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "tox_sender_menu.py"


class _Par:
    def __init__(self, page: _Page, style: str, label: str, order: float) -> None:
        self.page, self.style, self.label, self.order = page, style, label, order
        self.val, self.default, self.help = "", "", ""
        self.bindExpr = None
        self.enable, self.readOnly, self.startSection = True, False, False
        self.menuSource = None
        self.mode = "CONSTANT"
        self._expr = None

    @property
    def expr(self) -> str | None:
        return self._expr

    @expr.setter
    def expr(self, text: str) -> None:
        self._expr, self.mode = text, "EXPRESSION"


class _Page:
    def __init__(self, comp: _Comp) -> None:
        self.comp = comp

    def appendStrMenu(self, name: str, *, label: str, order: float, replace: bool) -> list[_Par]:  # noqa: N802
        assert replace, "TouchDesigner raises when the par exists"
        self.comp.par[name] = _Par(self, "StrMenu", label, order)
        return [self.comp.par[name]]


class _Pars(dict):
    def __missing__(self, name: str) -> None:
        return None


class _Comp:
    def __init__(self) -> None:
        self.par = _Pars()
        page = _Page(self)
        self.par["Ipcmemname"] = _Par(page, "Str", "IPC Memory Name", 3.0)


@pytest.fixture(scope="module")
def script() -> dict:
    return runpy.run_path(str(_SCRIPT))


def test_the_par_becomes_a_menu_and_keeps_its_state(script: dict) -> None:
    comp = _Comp()
    old = comp.par["Ipcmemname"]
    old.val, old.default, old.help, old.enable, old.startSection = "my_name", "d", "text", False, True

    assert script["apply"](comp) is True

    new = comp.par["Ipcmemname"]
    assert (new.style, new.menuSource) == ("StrMenu", script["MENU_SOURCE"])
    assert (new.val, new.default, new.help, new.enable, new.startSection) == ("my_name", "d", "text", False, True)
    assert (new.label, new.order, new.mode) == ("IPC Memory Name", 3.0, "CONSTANT")


@pytest.mark.parametrize("mode", ["EXPRESSION", "CONSTANT"], ids=["expression", "constant"])
def test_an_expression_and_the_mode_stay(script: dict, mode: str) -> None:
    comp = _Comp()
    comp.par["Ipcmemname"].expr = "me.name"
    comp.par["Ipcmemname"].mode = mode

    script["apply"](comp)

    assert (comp.par["Ipcmemname"].expr, comp.par["Ipcmemname"].mode) == ("me.name", mode)


def test_a_second_run_changes_nothing(script: dict) -> None:
    comp = _Comp()
    script["apply"](comp)
    menu = comp.par["Ipcmemname"]

    assert script["apply"](comp) is False
    assert comp.par["Ipcmemname"] is menu


def test_a_comp_without_the_par_is_an_error(script: dict) -> None:
    comp = _Comp()
    comp.par.clear()

    with pytest.raises(RuntimeError, match="Ipcmemname"):
        script["apply"](comp)


def test_the_menu_source_names_a_method_of_the_extension(script: dict) -> None:
    prefix, _, call = script["MENU_SOURCE"].rpartition(".")

    assert prefix == "me.ext.CUDAIPCExtension"
    assert callable(getattr(CUDAIPCExtension, call.removesuffix("()")))
