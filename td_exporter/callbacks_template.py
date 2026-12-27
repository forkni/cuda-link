# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
Execute DAT Callback for CUDAIPCExtension

Copy this into an Execute DAT inside your .tox component.
Enable "Frame Start", "Frame End", and "On Exit" toggles.

The extension decides what each frame does: CUDAIPCExtension.on_frame_start and on_frame_end.
"""

_old_extension_reported = False


def _extension():
    """Return the CUDAIPCExtension, or None if it is not available.

    `parent().ext.CUDAIPCExtension` raises td.tdAttributeError when the extension did
    not compile; a frame callback must never raise, so catch broadly.
    """
    try:
        return getattr(parent().ext, "CUDAIPCExtension", None)  # noqa: F821
    except Exception:  # noqa: BLE001 -- td.tdAttributeError, plus parent() == None
        return None


def _forward(event: str) -> None:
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
        method()
    elif not _old_extension_reported:
        _old_extension_reported = True
        print(
            f"[CUDA-Link] {getattr(ext, 'ownerComp', '')}: this callbacks DAT needs a newer "
            f"CUDAIPCExtension (it has no {event}). No frame is sent or received. Update the component."
        )


def onFrameStart(frame: int) -> None:
    """Called at the start of every frame.

    Args:
        frame: Current frame number
    """
    _forward("on_frame_start")


def onFrameEnd(frame: int) -> None:
    """Called at the end of every frame.

    Args:
        frame: Current frame number
    """
    _forward("on_frame_end")


def onExit() -> None:
    """Called when TouchDesigner exits or when this DAT is destroyed."""
    ext = _extension()
    if ext is not None:
        ext.cleanup()


# Other callback stubs (not used for CUDA IPC, but required by TD)
def onStart() -> None:
    """TD required callback - not used."""
    return


def onCreate() -> None:
    """TD required callback - not used."""
    return
