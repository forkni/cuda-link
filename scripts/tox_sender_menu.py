# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""Give the Ipcmemname par of a CUDAIPCLink .tox the menu of running senders (ADR-0019).

The par of a .tox before 2.5.0 is a plain string par. This makes it a string menu: still a text
field, with a menu beside it. The entries come from ``CUDAIPCExtension.sender_menu()``, so update
the CUDAIPCExtension DAT first.

Run inside TouchDesigner (Textport or twozero), with the COMP to update:

    import runpy
    m = runpy.run_path(r"<repo>/scripts/tox_sender_menu.py")
    m["apply"](op("/project1/CUDAIPCLink"))    # -> True when the par changed

Then save the .tox (TOXES/, at release time only).
"""

from __future__ import annotations

from typing import Any

PAR = "Ipcmemname"
MENU_SOURCE = "me.ext.CUDAIPCExtension.sender_menu()"


def apply(comp: Any) -> bool:
    """Make Ipcmemname of *comp* a string menu that sender_menu() fills. False when it is one already.

    The value, an expression, the default, the label, the help and the place on the page stay.
    """
    par = comp.par[PAR]
    if par is None:
        raise RuntimeError(f"this COMP has no {PAR} par")
    if par.style == "StrMenu" and par.menuSource == MENU_SOURCE:
        return False
    page, order, section = par.page, par.order, par.startSection
    kept = {name: getattr(par, name) for name in ("val", "expr", "bindExpr", "default", "help", "enable", "readOnly")}
    mode = par.mode
    par = page.appendStrMenu(PAR, label=par.label, order=order, replace=True)[0]
    par.startSection = section
    par.menuSource = MENU_SOURCE
    for name, value in kept.items():
        if value is not None:
            setattr(par, name, value)
    par.mode = mode  # last: writing expr or bindExpr changes the mode
    return True
