# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
Shared Script TOP callbacks for CUDAIPCLink.

ONE Callbacks DAT serves BOTH Script TOPs inside the .tox; onCook dispatches by
operator name:
  ImportBuffer    (Receiver mode) — forward to CUDAIPCExtension.on_import_buffer_cook
  warning_emitter (status badge)  — re-emit RealTDHost's 'cuda_link_status_msg' as addWarning

Wire both Script TOPs' Callbacks DAT parameter to this DAT:
    ImportBuffer.par.callbacks    = op('script_top_callbacks')
    warning_emitter.par.callbacks = op('script_top_callbacks')

The warning_emitter Script TOP must have Cook Type set to 'Off' (Pulse to Cook).
RealTDHost force-cooks it on every status transition so the badge stays in sync
without relying on continuous cooking.

CUDAIPCExtension.on_frame_start force-cooks the ImportBuffer Script TOP when there is something to
import. on_import_buffer_cook then imports the frame and sets the resolution and the pixel format
of the Script TOP.
"""

_STATUS_EMITTER_NAME = "warning_emitter"
_old_extension_reported = False


def _extension():
    """Return the CUDAIPCExtension, or None if it is not available.

    `parent().ext.CUDAIPCExtension` raises td.tdAttributeError when the extension did
    not compile; a cook callback must never raise, so catch broadly.
    """
    try:
        return getattr(parent().ext, "CUDAIPCExtension", None)  # noqa: F821
    except Exception:  # noqa: BLE001 -- td.tdAttributeError, plus parent() == None
        return None


def _forward(event: str, *args: object) -> None:
    """Call the method *event* of the extension. Without an extension this does nothing.

    The extension of an older component does not have the method. Then nothing runs, and the
    first call prints one line in the Textport.
    """
    global _old_extension_reported  # noqa: PLW0603 -- one line per DAT
    ext = _extension()
    if ext is None:
        return
    method = getattr(ext, event, None)
    if method is not None:
        method(*args)
    elif not _old_extension_reported:
        _old_extension_reported = True
        print(
            f"[CUDA-Link] {getattr(ext, 'ownerComp', '')}: this script_top_callbacks DAT needs a newer "
            f"CUDAIPCExtension (it has no {event}). No frame is imported. Update the component."
        )


def onCook(scriptOp: object) -> None:
    """Called every time a Script TOP that references this DAT needs to cook."""
    # Status badge host: warning_emitter (force-cooked by RealTDHost on transitions)
    if scriptOp.name == _STATUS_EMITTER_NAME:
        msg = scriptOp.parent().fetch("cuda_link_status_msg", None)
        if msg:
            scriptOp.addWarning(str(msg))
        return

    # Receiver-mode frame import: ImportBuffer
    _forward("on_import_buffer_cook", scriptOp)


def onSetupParameters(scriptOp: object, page: object) -> None:
    """Called when Setup Parameters is pressed."""
    return
