# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""
CUDA IPC Extension for TouchDesigner - Dual-Mode Sender/Receiver
Supports both exporting (Sender) and importing (Receiver) GPU textures via CUDA IPC

Usage in TouchDesigner: the callback DATs forward each event to the extension.
    Execute DAT:   ext.CUDAIPCExtension.on_frame_start() and on_frame_end()
    ImportBuffer:  ext.CUDAIPCExtension.on_import_buffer_cook(scriptOp)

Architecture:
    Sender: TD GPU -> cudaMemory() -> Persistent Buffer -> IPC Handle -> SharedMemory
    Receiver: SharedMemory -> IPC Handle -> Opened GPU Buffer -> scriptTOP.copyCUDAMemory()

Facade: delegates all Sender work to TDSenderEngine and all Receiver work to
TDReceiverEngine.  Mode switches create a fresh engine instance — zero state leak.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol

if TYPE_CHECKING:
    # op, run, ui are TD ambient globals injected into the COMP namespace at runtime.
    # Declared here so pyrefly can resolve the bare names used in this file.
    from _td_builtins import CUDAMemoryShape, op, run, ui  # noqa: F401

CUDALinkBootstrap = None  # type: ignore[assignment]  -- fallback if the sibling DAT is absent
# Any failure inside the bootstrap (absent DAT, or a bug it did not catch itself) must
# degrade to mirror mode, never stop this module from compiling -- see the note below.
with contextlib.suppress(Exception):
    import CUDALinkBootstrap  # noqa: F401  -- registers sys.modules aliases when present

try:
    from td import COMP, TOP, CUDAMemoryShape
except ImportError:
    from typing import Any as COMP
    from typing import Any as TOP

    CUDAMemoryShape = None

try:
    from tdu import Dependency
except ImportError:

    class Dependency:
        """Outside TouchDesigner, no parameter depends on a value."""

        def __init__(self, val: object = None) -> None:
            self.val = val

        def modified(self) -> None:
            pass


# The extension MUST compile even when cuda_link is unresolved.  If this module raises,
# TD leaves ext.CUDAIPCExtension undefined and every Execute DAT callback throws
# td.tdAttributeError once per frame.  Degrade to an inert extension instead.
LIBRARY_READY: bool = True
LIBRARY_ERROR: str = ""

#: Bootstrap failure kinds where an install WAS found and then refused (ADR-0018).
_REJECTED_KINDS = frozenset({"mismatch", "glue_too_old", "rival", "broken"})


class _RejectedInstallError(RuntimeError):
    """This COMP's bootstrap refused the install it found; its own reason is the message."""


def _classic_mirrors_present() -> bool:
    """True when classic-mode mirror Text DATs sit next to this DAT, or when that cannot be
    known (``me`` is TD's DAT-module global; plain Python, such as the test suite, has none
    and resolves the bare names from files on ``sys.path`` instead)."""
    me_dat = globals().get("me")
    if me_dat is None:
        return True
    with contextlib.suppress(AttributeError, RuntimeError):
        comp = me_dat.parent()
        return any(comp.op(name) is not None for name in ("SHMProtocol", "Exporter", "Env"))
    return False


def _rejected_install_error(bootstrap: object) -> str:
    """ "" unless this COMP's bootstrap found an install and refused it while no classic mirror
    could serve the bare names. Then the transport must not be imported at all: a cached
    alias registered by another COMP, or by this COMP's earlier run, would bind it to an
    install this COMP just rejected. The bootstrap's own reason is the error."""
    if bootstrap is None or getattr(bootstrap, "_active", False):
        return ""
    if str(getattr(bootstrap, "failure_kind", "") or "") not in _REJECTED_KINDS:
        return ""
    if _classic_mirrors_present():
        return ""
    return str(getattr(bootstrap, "last_error", "") or "") or "CUDA-Link is not ready for this installation."


try:
    # Rejected-install guard: refuse before importing anything, with the bootstrap's reason, so
    # Start Stream (or a restart) can retry once the install is corrected.
    _rejected = _rejected_install_error(CUDALinkBootstrap)
    if _rejected:
        raise _RejectedInstallError(_rejected)
    from Exporter import free_retired_rings  # noqa: E402
    from SenderDirectory import SenderInfo, list_senders  # noqa: E402
    from SHMProtocol import (  # noqa: E402
        FLAGS_BFLOAT16,
        FORMAT_KIND_FLOAT,
        FORMAT_KIND_SIGNED,
        FORMAT_KIND_UNSIGNED,
        PROTOCOL_MAGIC,
        SHM_HEADER_SIZE,
        SLOT_SIZE,
    )
    from TDConfig import TDReceiverConfig, TDRuntimeState, TDSenderConfig  # noqa: E402
    from TDReceiver import TDReceiverEngine  # noqa: E402
    from TDSender import TDSenderEngine  # noqa: E402
except Exception as _library_error:  # noqa: BLE001 -- any cuda_link load failure must not break compile
    LIBRARY_READY = False
    if isinstance(_library_error, _RejectedInstallError):
        LIBRARY_ERROR = str(_library_error)
    else:
        LIBRARY_ERROR = f"{type(_library_error).__name__}: {_library_error}"

    # Names stay bound for __all__ / back-compat, but are None so misuse fails loudly
    # instead of silently reading a wrong protocol constant.
    FLAGS_BFLOAT16 = FORMAT_KIND_FLOAT = FORMAT_KIND_SIGNED = FORMAT_KIND_UNSIGNED = None
    PROTOCOL_MAGIC = SHM_HEADER_SIZE = SLOT_SIZE = None
    TDSenderEngine = TDReceiverEngine = None  # type: ignore[assignment]

    def free_retired_rings(*, wait: bool = False) -> None:  # noqa: ARG001
        """No library, so no Exporter that left a ring."""

    def list_senders() -> list[SenderInfo]:
        """No library, so no sender directory."""
        return []

    from dataclasses import dataclass as _dataclass

    @_dataclass
    class TDRuntimeState:  # type: ignore[no-redef]
        """Field-compatible stand-in so __init__ needs no degraded branch."""

        shm_name: str = ""
        num_slots: int = 3
        verbose: bool = False

        def update(self, field_name: str, value: object) -> None:
            setattr(self, field_name, value)

    class TDSenderConfig:  # type: ignore[no-redef]
        export_profile = False

        @classmethod
        def from_env(cls) -> TDSenderConfig:
            return cls()

    class TDReceiverConfig:  # type: ignore[no-redef]
        @classmethod
        def from_env(cls) -> TDReceiverConfig:
            return cls()


def _loaded_version(bootstrap: Any) -> str:
    """The running cuda_link's __version__ when the bootstrap is active, else "".

    Since ADR-0018 it can be newer than MIRROR_VERSION (a newer install of the same major).
    """
    if not getattr(bootstrap, "_active", False):
        return ""
    return str(getattr(sys.modules.get("cuda_link"), "__version__", "") or "")


@dataclass(frozen=True)
class LoadState:
    """How this COMP's code was loaded, read once from CUDALinkBootstrap and this module.

    ``LoadState.read()`` never raises: the sibling CUDALinkBootstrap DAT may be absent, or an
    older one may lack a field (then it reads as "").
    """

    library_ready: bool  # the cuda_link glue imported (LIBRARY_READY)
    library_error: str  # why it did not (LIBRARY_ERROR), else ""
    active: bool  # CUDALinkBootstrap resolved an installed cuda_link (library mode)
    version: str  # the minimum version CUDALinkBootstrap accepts, same major (MIRROR_VERSION)
    failure_kind: str  # why the bootstrap gave up: "missing", "mismatch", "glue_too_old", "rival", "broken" or ""
    detail: str  # the bootstrap's full reason (last_error): every layer it tried and why
    installed: str = ""  # the install version the bootstrap found and refused (found_version), else ""
    loaded: str = ""  # the __version__ of the cuda_link actually running (library mode), else ""

    @classmethod
    def read(cls) -> LoadState:
        bootstrap = CUDALinkBootstrap
        return cls(
            library_ready=LIBRARY_READY,
            library_error=LIBRARY_ERROR,
            active=bool(getattr(bootstrap, "_active", False)),
            version=str(getattr(bootstrap, "MIRROR_VERSION", "") or ""),
            failure_kind=str(getattr(bootstrap, "failure_kind", "") or ""),
            detail=str(getattr(bootstrap, "last_error", "") or ""),
            installed=str(getattr(bootstrap, "found_version", "") or ""),
            loaded=_loaded_version(bootstrap),
        )

    @property
    def mode(self) -> str:
        """The load mode the Info page header names."""
        if not self.library_ready:
            return "not loaded"
        return "library mode" if self.active else "classic mode"


def _foreign_alias_error(shm_module: object) -> str:
    """ "" unless ``shm_module`` (the ``SHMProtocol`` bare-name alias) is a real cuda_link
    submodule -- i.e. it has a ``__file__`` under a ``cuda_link`` package directory.

    The bare names (SHMProtocol, TDConfig, ...) are process-wide sys.modules aliases (see
    CUDALinkBootstrap._activate).  Mirror-DAT modules (classic mode) have no ``__file__``,
    so this is always "" for them.  Callers only need this check when THIS COMP's own
    bootstrap did NOT activate -- rival, mismatch, missing, or broken -- because that is
    the only situation where a non-empty result means the alias belongs to a DIFFERENT
    COMP's cuda_link install rather than this COMP's own successful resolution.
    """
    shm_file = getattr(shm_module, "__file__", "") or ""
    if not shm_file:
        return ""
    # Split on both separators: a Windows install path must be recognised even when
    # this code runs under a POSIX interpreter (CI), where "\\" is not a separator.
    if "cuda_link" not in os.path.normcase(shm_file).replace("\\", "/").split("/"):
        return ""
    return (
        f"SHMProtocol resolved to {shm_file}, a cuda_link install aliased by a "
        "different COMP in this TD process; this COMP's own bootstrap did not "
        "activate. Restart TouchDesigner to re-resolve consistently."
    )


# If THIS COMP's own bootstrap did not activate but a DIFFERENT COMP already aliased some
# other cuda_link install in this process, the import above still "succeeds": it silently
# binds to that other install's protocol code instead of failing.  A real engine built on
# it would then run wrong-version SHM framing.  Detect that case and force degraded mode.
if LIBRARY_READY and not LoadState.read().active:
    _rival_error = _foreign_alias_error(sys.modules.get("SHMProtocol"))
    if _rival_error:
        LIBRARY_READY = False
        LIBRARY_ERROR = _rival_error

# TDHost is stdlib-only (no bare-name cuda_link imports) -- always importable, so
# RealTDHost.set_warning_status() is available even in degraded mode.
from TDHost import STATUS_LIBRARY, STATUS_NATIVE_TOPS, RealTDHost, TDHost  # noqa: E402

# Re-export protocol constants for backward compatibility (tests import these from here)
__all__ = [
    "CUDAIPCExtension",
    "FORMAT_KIND_FLOAT",
    "FORMAT_KIND_SIGNED",
    "FORMAT_KIND_UNSIGNED",
    "PROTOCOL_MAGIC",
    "SLOT_SIZE",
    "SHM_HEADER_SIZE",
    "FLAGS_BFLOAT16",
]

#: The one-time "cuda_link not ready" notice only (ADR-0018). A host attaches its own handler to
#: it, or to the root logger; with no handler at all, Python's last-resort handler writes WARNING
#: records to stderr, which TouchDesigner shows in the Textport. Routine _log() lines do not use
#: it: TD records stderr written during a callback or a cook as that operator's warning or script
#: error, so "Extension initialized" and similar lines would mark healthy operators.
_LOGGER = logging.getLogger("cuda_link.td.extension")

#: Optional host-owned Table DAT next to this extension: ``key | text`` Status overrides.
HOST_HINTS_DAT = "CUDALinkHostHints"

#: Operators of the COMP that the frame cycle cooks: the Script TOP that shows the imported
#: frame, and the Script CHOP with its slot meta (a 1.x COMP has no such CHOP).
IMPORT_BUFFER_NAME = "ImportBuffer"
SLOT_META_CHOP_NAME = "slot_meta"


class _DefaultingFields(dict):
    """str.format_map mapping: an unknown {field} in host text becomes "" instead of raising."""

    def __missing__(self, key: str) -> str:
        return ""


# CuPy deferred import flag (tests may patch this)
CUPY_AVAILABLE: bool = False
cp = None


# ---------------------------------------------------------------------------
# Info page: live version label and the C++ TOPs row
# ---------------------------------------------------------------------------

#: Header par on the Info page. Its label is set from the loaded code on every init. TD saves
#: the label in the .toe/.tox too, but nothing reads the saved one: each load writes it again,
#: so it cannot go stale the way the saved Semverversion value did (1.10.2 in a 1.14.1 project).
INFO_HEADER_PAR = "Cudalinkheader2"  # the Info page header; Cudalinkheader is on Settings
INFO_HEADER_TAGLINE = "Zero-copy GPU texture sharing via CUDA IPC"
#: Read-only string par on the Info page: are the C++ TOPs installed, and which version.
NATIVE_TOPS_PAR = "Nativetops"
#: install_cpp_top.py layout: <Documents>/Derivative/Plugins/CudaLink/VERSION.txt
_NATIVE_TOPS_SUBPATH = ("Derivative", "Plugins", "CudaLink", "VERSION.txt")


def _documents_dir() -> Path:
    """The user's real Documents folder (FOLDERID_Documents, follows a OneDrive redirect).

    The same lookup as scripts/install_cpp_top.py, which writes the file this reads. Falls
    back to ~/Documents. Never raises.
    """
    if os.name == "nt":
        with contextlib.suppress(Exception):
            import ctypes  # noqa: PLC0415 -- Windows-only, used once per init
            import uuid  # noqa: PLC0415
            from ctypes import wintypes  # noqa: PLC0415

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("d1", wintypes.DWORD),
                    ("d2", wintypes.WORD),
                    ("d3", wintypes.WORD),
                    ("d4", ctypes.c_ubyte * 8),
                ]

            u = uuid.UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}")  # FOLDERID_Documents
            g = _GUID(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))
            out = ctypes.c_wchar_p()
            shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
            try:
                hr = shell32.SHGetKnownFolderPath(ctypes.byref(g), 0, None, ctypes.byref(out))
                if hr == 0 and out.value:
                    return Path(out.value)
            finally:
                # The caller frees the buffer on success and on failure (NULL is a no-op).
                ctypes.windll.ole32.CoTaskMemFree(out)  # type: ignore[attr-defined]
    return Path.home() / "Documents"


def native_tops_version_file() -> Path:
    """Where install_cpp_top.py writes VERSION.txt for the installed C++ TOPs."""
    return _documents_dir().joinpath(*_NATIVE_TOPS_SUBPATH)


def native_tops_status(tox_version: str, version_file: Path | None = None) -> tuple[str, str]:
    """(row text, warning) for the C++ TOPs row. warning is "" when there is nothing to fix.

    Reads the first "cuda-link <version>", "build <sha>" and "cuda toolkit <x.y>" lines of
    VERSION.txt (the install record). The row shows the build sha when the record has one,
    else the CUDA toolkit. Not installed is not a warning: the C++ TOPs are optional. A
    version that differs from this .tox is one. Never raises.
    """
    path = version_file if version_file is not None else native_tops_version_file()
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return "not installed", ""
    except OSError as e:
        return f"unreadable: {type(e).__name__}", ""
    fields: dict[str, str] = {}
    for line in lines:
        for key in ("cuda-link ", "build ", "cuda toolkit "):
            if line.startswith(key):
                fields.setdefault(key, line[len(key) :].strip())
    version = fields.get("cuda-link ", "")
    if not version or version == "unknown":
        return "installed, version unknown", ""
    build = fields.get("build ", "")
    cuda = fields.get("cuda toolkit ", "")
    if build and build != "unknown":
        text = f"{version} (build {build})"
    elif cuda and cuda != "unknown":
        text = f"{version} (CUDA {cuda})"
    else:
        text = version
    if tox_version and version != tox_version:
        warning = f"C++ TOPs are {version}, this .tox is {tox_version}: install the same version of both"
        return f"{text} - differs from {tox_version}", warning
    return text, ""


class _Engine(Protocol):
    """What the facade calls on its engine, in either mode.

    TDSenderEngine and TDReceiverEngine both satisfy it: each has the other role's verbs as
    no-ops, so the facade calls the engine without a mode check. _NullEngine satisfies it
    while cuda_link is unresolved.
    """

    verbose_performance: bool

    def initialize(self, width: int, height: int, channels: int = 4, buffer_size: int | None = None) -> bool: ...
    def initialize_receiver(self) -> bool: ...
    def export_frame(self, top_op: object = None) -> bool: ...
    def import_frame(self, handle: object) -> bool: ...
    def has_new_frame(self) -> bool: ...
    def wait_for_new_frame(self) -> bool: ...
    def is_ready(self) -> bool: ...
    def _check_deferred_cleanup(self) -> None: ...
    def update_receiver_resolution(self, handle: object) -> object: ...
    def update_receiver_format(self, handle: object) -> object: ...
    def request_immediate_reconnect(self) -> None: ...
    def consume_pending_resolution(self) -> tuple | None: ...
    def consume_pending_format(self) -> str | None: ...
    def cleanup(self) -> None: ...
    def get_stats(self) -> dict: ...
    def slot_meta_channels(self) -> dict: ...


class _NullEngine:
    """Inert engine used when cuda_link is unresolved.

    Exposes every method the facade delegates to, so CUDAIPCExtension constructs,
    ext.CUDAIPCExtension resolves, and the frame loop runs without raising.
    """

    verbose_performance = False

    def __init__(self, mode: str = "Sender", error: str = "") -> None:
        self._mode = mode
        self._error = error  # LoadState.library_error

    def initialize(self, *a, **k) -> bool:
        return False

    def initialize_receiver(self) -> bool:
        return False

    def export_frame(self, *a, **k) -> bool:
        return False

    def import_frame(self, *a, **k) -> bool:
        return False

    def has_new_frame(self) -> bool:
        # Sender: True, as from TDSenderEngine. Receiver: False, so the receiver loop does nothing.
        return self._mode != "Receiver"

    def wait_for_new_frame(self, *a, **k) -> bool:
        return False

    def is_ready(self) -> bool:
        return False

    def _check_deferred_cleanup(self) -> None:
        return None

    def update_receiver_resolution(self, *a, **k) -> None:
        return None

    def update_receiver_format(self, *a, **k) -> None:
        return None

    def request_immediate_reconnect(self) -> None:
        return None

    def consume_pending_resolution(self):
        return None

    def consume_pending_format(self):
        return None

    def cleanup(self) -> None:
        return None

    def get_stats(self) -> dict:
        return {"ready": False, "error": self._error}

    def slot_meta_channels(self) -> dict:
        return {}


def par_enable_state(mode: str, active: bool) -> dict[str, bool]:
    """Enable state of the pars that depend on Mode and Active. The one copy of the rule.

    Numslots: the Sender owns the slot count, and it cannot change while the ring is open.
    Streamid is read only by the Sender, Framewaitms only by the Receiver. Every mode that
    is not Sender gets the receiver engine (_make_engine), so the test is on Sender only.
    """
    sender = mode == "Sender"
    return {"Numslots": sender and not active, "Streamid": sender, "Framewaitms": not sender}


# The Ipcmemname menu reads the sender directory at most this often: TouchDesigner can ask for
# the menu on each frame. The C++ In TOP has the same limit.
_SENDER_MENU_READ_S = 0.25


@dataclass(frozen=True)
class SenderMenu:
    """What a menuSource expression must give: entries by these two TouchDesigner names."""

    menuNames: tuple[str, ...] = ()  # noqa: N815 -- TouchDesigner's names
    menuLabels: tuple[str, ...] = ()  # noqa: N815


class CUDAIPCExtension:
    """TouchDesigner extension facade for dual-mode CUDA IPC texture sharing.

    Delegates all Sender work to TDSenderEngine and all Receiver work to
    TDReceiverEngine.  Mode switches tear down the old engine and create a fresh
    one — guaranteeing zero cross-mode state leak.

    The callback DATs call one method per event: on_frame_start, on_frame_end,
    on_import_buffer_cook and on_par_change. The order of one frame is in these methods.

    The single steps of a frame are legacy verbs: export_frame, import_frame, has_new_frame,
    wait_for_new_frame, consume_pending_resolution, consume_pending_format,
    update_receiver_resolution, update_receiver_format, sync_mono_alpha_fix and
    _check_deferred_cleanup. They stay because a COMP can hold a copy of an older callback
    (1.x or 2.x), which must work without modification. New callbacks do not call them.
    """

    def __init__(
        self,
        ownerComp: COMP,
        host: TDHost | None = None,
        config: TDSenderConfig | None = None,
        cuda: object | None = None,
    ) -> None:
        """cuda: the CUDA adapter of each engine. None, as in the .tox: the engines make their own."""
        self.ownerComp = ownerComp
        self._cuda = cuda
        self._host: TDHost = host if host is not None else RealTDHost(ownerComp)
        self._config: TDSenderConfig = config if config is not None else TDSenderConfig.from_env()
        # Resolved once here, like the sender config: a mode switch does not read the environment again.
        self._receiver_config: TDReceiverConfig = TDReceiverConfig.from_env()
        # Read once: the bootstrap ran when this module compiled, and nothing changes it later.
        self._load = LoadState.read()

        _mode_val = self._host.param_value("Mode")
        self._mode: str = str(_mode_val) if _mode_val is not None else "Sender"

        _slots_val = self._host.param_value("Numslots")
        try:
            _num_slots: int = int(_slots_val) if _slots_val is not None else 3
        except (ValueError, TypeError):
            _num_slots = 3

        _dev_val = self._host.param_value("Cudadevice")
        try:
            self._device: int = int(_dev_val) if _dev_val is not None else 0
        except (ValueError, TypeError):
            self._device = 0

        _shm_val = self._host.param_value("Ipcmemname")
        _shm_name: str = str(_shm_val) if _shm_val is not None else "cudalink_ipc_TD>>Python"

        _debug_val = self._host.param_value("Debug")
        _verbose: bool = bool(_debug_val) if _debug_val is not None else False
        if self._config.export_profile:
            _verbose = True

        self._runtime_state = TDRuntimeState(
            shm_name=_shm_name,
            num_slots=_num_slots,
            verbose=_verbose,
        )

        # The Hidebuiltin value last applied; None while the par was never read.
        self._custom_only: bool | None = None
        # The Active value last applied. The frame path reads Active live (is_active); this
        # copy is only for resync_pars, to run the deactivation cleanup of a missed change.
        self._active_seen: bool = self._host.is_active()
        # The value on_par_change last got for each par. resync_pars runs on more than one
        # callback: it must not send again a value that a handler already got and rejected,
        # or one that the Parameter Execute DAT already reported.
        self._dispatched: dict[str, Any] = {}
        # The Ipcmemname menu of a Receiver, and when it was read (time.monotonic).
        self._sender_menu = SenderMenu()
        self._sender_menu_read: float | None = None
        self._sender_menu_age = Dependency(0)
        self._sender_menu_refresh_waits = False
        # TD absolute frame of the first resync_pars() call; None before it.
        self._resync_frame: int | None = None
        # True when resync_pars() asked for no more calls (_resync_until_done).
        self._resync_done = False
        _hide_val = self._host.param_value("Hidebuiltin")
        if _hide_val is not None:
            self._custom_only = bool(_hide_val)
            self._host.show_custom_only(self._custom_only)

        self._engine: _Engine = self._make_engine()

        self._log(f"Extension initialized on {ownerComp} [Mode: {self._mode}]", force=True)

        self.sync_par_enable()

        self._show_build_info()

        # Non-blocking availability notice.  NEVER ui.messageBox here: it is modal and
        # blocks TD's main thread, and each of the four shmem COMPs compiles its OWN
        # module object -- a module-level set cannot dedup across them (that is what
        # produced four stacked dialogs).  Deferred 5 frames so COMP operators finish
        # loading; delayRef=op.TDResources fires even when the timeline is paused.
        # Scheduled on every init, also after Re-Init Extensions: the new RealTDHost starts
        # with a clean tint and Status, so a library that is still missing must be reported
        # again.  _claim_notice_once keeps the Textport lines to one per process.
        if (not self._load.library_ready or not self._load.active) and not self._sibling_mirrors_available():
            with contextlib.suppress(NameError):
                run(  # noqa: F821  -- td global; NameError suppressed (non-TD context)
                    "args[0]()",
                    self._notify_library_unavailable,
                    delayFrames=5,
                    delayRef=op.TDResources,  # noqa: F821
                )

    # ------------------------------------------------------------------
    # Info page
    # ------------------------------------------------------------------

    def _show_build_info(self) -> None:
        """Set the Info header label and the C++ TOPs row from the loaded code. Never raises.

        A .tox without these pars (older builds) is left as it is: the host writes are no-ops.
        """
        try:
            # The running package, not the component stamp: a newer same-major install pairs
            # with C++ TOPs of its own version (ADR-0018).
            version = self._load.loaded or self._load.version
            self._host.set_param_label(
                INFO_HEADER_PAR,
                f"CUDA-Link {version or 'unknown'} ({self._load.mode})   |   {INFO_HEADER_TAGLINE}",
            )
            text, warning = native_tops_status(version)
            self._host.set_param_value(NATIVE_TOPS_PAR, text)
            if warning:
                self._log(warning, force=True)
                self._schedule_native_tops_warning(warning)
        except Exception as e:  # noqa: BLE001 -- the Info page must never break the extension
            self._log(f"Info page update failed: {type(e).__name__}: {e}", force=True)

    def _schedule_native_tops_warning(self, warning: str) -> None:
        """Set the C++ TOPs warning 5 frames after init, as the library notice does.

        The warning tint cooks the warning_emitter child, which may not be loaded yet while
        the extension initializes. Outside TD (no ``run`` global), or when scheduling fails,
        it is set at once.
        """
        try:
            run(  # noqa: F821  -- td global
                "args[0](args[1])",
                self._apply_native_tops_warning,
                warning,
                delayFrames=5,
                delayRef=op.TDResources,  # noqa: F821
            )
        except Exception:  # noqa: BLE001 -- NameError outside TD; any failure: set it now
            self._apply_native_tops_warning(warning)

    def _apply_native_tops_warning(self, warning: str) -> None:
        """Set the C++ TOPs condition (STATUS_NATIVE_TOPS): the engine's clear_status() keeps it.

        Never raises: the COMP may be gone after the delay.
        """
        try:
            self._host.set_condition(STATUS_NATIVE_TOPS, "warning", warning)
        except Exception as e:  # noqa: BLE001 -- td.tdError on a deleted COMP is not RuntimeError
            self._log(f"C++ TOPs warning not shown: {type(e).__name__}: {e}", force=True)

    # ------------------------------------------------------------------
    # Library availability detection + install banner
    # ------------------------------------------------------------------

    def _sibling_mirrors_available(self) -> bool:
        """Return True if the classic-mode mirror Text DATs are present as COMP siblings.

        Checks three key mirror DATs that are directly imported by bare name in the glue
        files (SHMProtocol in TDReceiver+TDSender, Exporter in TDSender, Env in TDConfig).
        If any is present, assumes the full 14-mirror classic deployment is in place and no
        install banner is needed.

        Uses ownerComp.op() which returns None when the DAT does not exist.
        """
        with contextlib.suppress(AttributeError, RuntimeError):
            for name in ("SHMProtocol", "Exporter", "Env"):
                if self.ownerComp.op(name) is not None:
                    return True
        return False

    def _claim_notice_once(self, reason: tuple[str, str]) -> bool:
        """True only for the first caller reporting this exact reason, once per TD process.

        Module globals cannot dedup: TD compiles a separate module object per Text DAT, so
        each shmem COMP has its own copy of this file's globals.  ``sys`` is the same
        singleton object across the whole process regardless of how many module objects
        import it, so a plain attribute on it is real shared state -- with no need for COMP
        storage, which pickles into the saved .toe and would suppress the notice forever
        for a later TD process (a fresh launch of the same .toe) that never printed it.

        Deduped on ``reason`` (the ``(short, detail)`` message pair) rather than the
        process id: a PID-keyed sentinel suppresses every later call in this process even
        when a *second* sibling COMP has a genuinely different failure reason to report.
        """
        seen = getattr(sys, "_cudalink_notices", None)
        if seen is None:
            seen = set()
            sys._cudalink_notices = seen
        if reason in seen:
            return False
        seen.add(reason)
        return True

    def _host_hint(self, key: str, load: LoadState) -> str:
        """The host's own Status text for *key*, or "" to use the default.

        A host component (StreamDiffusionTD, for example) puts an optional Table DAT named
        ``CUDALinkHostHints`` next to this extension, one ``key | text`` row per failure kind
        it words differently (``mismatch``, ``missing``, ``glue_too_old``). The text may use
        ``{version}`` (MIRROR_VERSION) and ``{installed}`` (the refused install's version).
        The sync script never writes that DAT, so the host's text survives an update. Any
        problem -- no DAT, no row, a bad field -- falls back to the default text.
        """
        with contextlib.suppress(Exception):
            table = self.ownerComp.op(HOST_HINTS_DAT)
            if table is None:
                return ""
            for row in range(int(table.numRows)):
                if str(table[row, 0].val).strip() == key:
                    text = str(table[row, 1].val).strip()
                    fields = _DefaultingFields(version=load.version, installed=load.installed)
                    return text.format_map(fields)
        return ""

    def _notify_library_unavailable(self) -> None:
        """Non-modal 'cuda_link not ready' notice.

        This state is NORMAL on every cold project load until a matching install is
        resolved, so it must never stall the main thread.  The short Status line names
        the specific reason CUDALinkBootstrap gave up (not found, wrong version, a rival
        already loaded, or -- when bootstrap succeeded but this extension's own glue
        import still failed -- an import bug) so it is never just "not found" when
        something else actually went wrong; the full reason -- every layer it tried and
        why -- goes to the Textport only, where it fits.  Per-COMP feedback is the yellow
        tint + Status par + warning_emitter badge; the textport line and the status bar
        fire once per process across all sibling COMPs.
        """
        load = self._load
        ver = load.version
        version_clause = f"cuda_link {ver}" if ver else "cuda_link"
        kind = load.failure_kind
        if load.active and not load.library_ready:
            short = f"{version_clause} loaded but the component failed to import it (see Textport)"
        elif kind == "broken":
            short = f"{version_clause} found but failed to import (see Textport)"
        elif kind == "mismatch":
            # ADR-0018: any install of the same major at or above the stamp works, not one version.
            needs = f"{ver.split('.')[0]}.x >= {ver}" if ver else "?"
            short = self._host_hint("mismatch", load) or (
                f"found cuda_link {load.installed or '?'}, needs {needs} - install one next to this .toe, then restart TD"
            )
        elif kind == "glue_too_old":
            short = self._host_hint("glue_too_old", load) or (
                f"cuda_link {load.installed or '?'} needs a newer component - update this component"
            )
        elif kind == "rival":
            short = "another cuda_link is already loaded - restart TD"
        else:
            short = self._host_hint("missing", load) or (
                f"{version_clause} not found - install it next to this .toe or set CUDALINK_LIB_PATH, then restart TD"
            )

        bootstrap_detail = load.detail
        extension_detail = load.library_error
        detail = bootstrap_detail or extension_detail or "cuda_link unavailable"

        with contextlib.suppress(AttributeError, RuntimeError):
            self._host.set_condition(STATUS_LIBRARY, "warning", short)

        if not self._claim_notice_once((short, detail)):
            return
        # The prefix names the source: Python's last-resort handler prints the message only.
        _LOGGER.warning("[CUDAIPCExtension] %s (%s)", short, detail)
        if extension_detail and extension_detail != detail:
            _LOGGER.warning("[CUDAIPCExtension] %s", extension_detail)
        with contextlib.suppress(NameError, AttributeError, RuntimeError):
            ui.status = short  # noqa: F821  -- non-blocking status bar

    # ------------------------------------------------------------------
    # Engine factory
    # ------------------------------------------------------------------

    def _make_engine(self) -> _Engine:
        if not self._load.library_ready:
            return _NullEngine(self._mode, self._load.library_error)
        # Reached only when the cuda_link import above succeeded, so TDSenderEngine /
        # TDReceiverEngine / *Config are the real classes here, never the None / stand-in
        # fallbacks bound in the except branch -- pyrefly can't see that control-flow
        # invariant across the module-level try/except, hence the targeted ignores below.
        rs = self._runtime_state
        if self._mode == "Sender":
            return TDSenderEngine(  # type: ignore[not-callable]
                host=self._host,
                config=self._config,  # type: ignore[bad-argument-type]
                cuda=self._cuda,
                log_fn=self._log,
                num_slots=rs.num_slots,
                device=self._device,
                shm_name=rs.shm_name,
                verbose=rs.verbose,
            )
        return TDReceiverEngine(  # type: ignore[not-callable]
            host=self._host,
            config=self._receiver_config,  # type: ignore[bad-argument-type]
            cuda=self._cuda,
            log_fn=self._log,
            num_slots=rs.num_slots,
            device=self._device,
            shm_name=rs.shm_name,
            verbose=rs.verbose,
        )

    # ------------------------------------------------------------------
    # Logging (façade owns this; engine holds a reference to it)
    # ------------------------------------------------------------------

    def _log(self, msg: str, force: bool = False) -> None:
        prefix = f"[CUDAIPCExtension:{self._mode}]"
        if force or self._runtime_state.verbose:
            print(f"{prefix} {msg}")  # stdout: never marks the cooking operator (see _LOGGER)

    # ------------------------------------------------------------------
    # The frame cycle: one method per TouchDesigner event. The callback DATs forward to these.
    # ------------------------------------------------------------------

    def on_frame_start(self) -> None:
        """Start of a TouchDesigner frame (callbacks_template.onFrameStart).

        Both modes: apply the par writes that no callback reported, and free the GPU buffers
        that a closed Sender left for its receivers.
        Receiver: cook ImportBuffer when the sender has a new frame. Its onCook imports it.
        """
        self._resync_until_done()

        # In both modes: the Mode can change before the last ring of the Sender is freed.
        self._engine._check_deferred_cleanup()

        if self._mode != "Receiver":
            return
        import_buffer = self._host.find_top(IMPORT_BUFFER_NAME)
        if import_buffer is None:
            return

        # Skip the cook when the sender has no new frame. has_new_frame() is also True when
        # import_frame has other work: connect or retry, a version change, a shutdown. Before
        # this frame becomes a repeat, wait for the sender's doorbell (Framewaitms par).
        if not self._engine.has_new_frame() and not self._engine.wait_for_new_frame():
            return

        import_buffer.cook(force=True)  # onCook of ImportBuffer: on_import_buffer_cook
        # on_import_buffer_cook leaves no pending format. An older copy of the ImportBuffer
        # callback can: then this sets it.
        self._engine.update_receiver_format(import_buffer)

    def on_frame_end(self) -> None:
        """End of a TouchDesigner frame (callbacks_template.onFrameEnd).

        Sender: export the frame. After the cook phase the texture is already rendered, so
        cudaMemory() returns at once; at the frame start it waits 8.8 ms for the GPU.
        Receiver: nothing, ImportBuffer has imported the frame.
        """
        # A loadTox() in mid-frame reaches Frame End before Frame Start: resync before export.
        self._resync_until_done()

        # The CHOP values change only when a frame was published. Nothing else makes the CHOP
        # cook: it reads plain extension state, which TD does not track as a dependency.
        if self._mode == "Sender" and self._engine.export_frame():
            self._host.cook_op(SLOT_META_CHOP_NAME)

    def on_import_buffer_cook(self, script_top: TOP) -> None:
        """Cook of the ImportBuffer Script TOP (script_top_callbacks.onCook): import the frame.

        The resolution comes before the import and the format after it. Both parameters take
        effect on the next cook, so the copy of that cook writes into a texture of the right
        size. In Sender mode the engine has nothing pending and imports nothing.
        """
        import_buffer = self._host.wrap_top(script_top)

        resolution = self._engine.consume_pending_resolution()
        if resolution is not None:
            width, height = resolution
            self._set_import_buffer(
                "resolution", f"{width}x{height}", lambda: import_buffer.set_resolution(width, height)
            )

        # Cook the CHOP here, after the import: its readers never see the values of the
        # previous frame. They change only when a frame was imported.
        if self._engine.import_frame(import_buffer):
            self._host.cook_op(SLOT_META_CHOP_NAME)

        fmt = self._engine.consume_pending_format()
        if fmt is not None:
            self._set_import_buffer("pixel format", repr(fmt), lambda: import_buffer.set_format(fmt))

    def _set_import_buffer(self, what: str, value: str, write: Callable[[], bool]) -> None:
        """Do one parameter write on ImportBuffer and log its result. A failed write does not raise."""
        try:
            done = write()
        except RuntimeError:
            done = False
        self._log(f"Set ImportBuffer {what} to {value}" if done else f"Could not set ImportBuffer {what}", force=True)

    def _resync_until_done(self) -> None:
        """Run resync_pars() on each frame callback, start or end, while it returns True. Never raises.

        A resync that raises gets no second call.
        """
        if self._resync_done:
            return
        self._resync_done = True
        with contextlib.suppress(Exception):
            self._resync_done = not self.resync_pars()

    # ------------------------------------------------------------------
    # Public API — all delegate to engine
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def library_ready(self) -> bool:
        """False while this instance is running inert (cuda_link was unresolved at compile)."""
        return self._load.library_ready and not isinstance(self._engine, _NullEngine)

    def initialize(self, width: int, height: int, channels: int = 4, buffer_size: int | None = None) -> bool:
        """Delegate to sender engine's initialize() (kept for test injection)."""
        return self._engine.initialize(width, height, channels, buffer_size)

    def export_frame(self, top_op: TOP | None = None) -> bool:
        """Legacy verb: on_frame_end does this step."""
        return self._engine.export_frame(top_op)

    def _handle(self, import_buffer: TOP | None) -> object:
        return self._host.wrap_top(import_buffer) if import_buffer is not None else None

    def import_frame(self, import_buffer: TOP) -> bool:
        """Legacy verb: on_import_buffer_cook does this step."""
        return self._engine.import_frame(self._handle(import_buffer))

    def _check_deferred_cleanup(self) -> None:
        """Legacy verb: on_frame_start does this step."""
        self._engine._check_deferred_cleanup()

    def update_receiver_resolution(self, import_buffer: TOP) -> None:
        """Legacy verb: on_import_buffer_cook sets the resolution."""
        self._engine.update_receiver_resolution(self._handle(import_buffer))

    def update_receiver_format(self, import_buffer: TOP) -> None:
        """Legacy verb: set the pixel format of ImportBuffer after a dtype change.

        Changing par.format causes TD to reallocate the output texture at the correct bit depth.
        """
        self._engine.update_receiver_format(self._handle(import_buffer))

    def sync_mono_alpha_fix(self, import_buffer: TOP, fmt: str) -> None:
        """Legacy verb: set the MonoAlphaFix Reorder TOP for the pixel format ``fmt`` of ImportBuffer.

        For a callback that sets par.format itself. TOPHandle.set_format does both.
        """
        if import_buffer is not None:
            self._host.wrap_top(import_buffer).sync_mono_alpha_fix(fmt)

    def is_active(self) -> bool:
        """Delegate to host's active-parameter check (hot-path safe)."""
        return self._host.is_active()

    def clear_status(self) -> None:
        """Clear the engine's warning or error and reset the Status text (deactivation).

        A C++ TOPs or library condition stays: it holds while the COMP is off too.
        """
        self._host.clear_status()

    def has_new_frame(self) -> bool:
        """Legacy verb: return True when the receiver engine has new data or needs to run.

        Delegates to TDReceiverEngine.has_new_frame() in Receiver mode.
        Always returns True in Sender mode (unused code path there).
        """
        return self._engine.has_new_frame()

    def wait_for_new_frame(self) -> bool:
        """Legacy verb. Receiver: wait up to the Framewaitms par for the sender's doorbell.

        Call after has_new_frame() returned False. True means a frame (or a version
        change / shutdown) came within the budget and ImportBuffer must cook.
        """
        return self._engine.wait_for_new_frame()

    def initialize_receiver(self) -> bool:
        """Delegate to receiver engine's initialize_receiver() (backward compat)."""
        return self._engine.initialize_receiver()

    def cleanup(self, wait: bool = True) -> None:
        """Close the stream of this COMP.

        A Sender leaves GPU buffers behind that its receivers can still have open. They are
        freed about 100 ms later: here with ``wait``, else by _check_deferred_cleanup() at a
        later frame start. Wait when no such frame may come: the COMP is deleted, or TD exits.
        """
        self._engine.cleanup()
        if wait:
            free_retired_rings(wait=True)

    def __delTD__(self) -> None:
        self.cleanup()

    def is_ready(self) -> bool:
        return self._engine.is_ready()

    def get_stats(self) -> dict:
        return self._engine.get_stats()

    def slot_meta_channels(self) -> dict:
        """Channel name -> value for the `slot_meta` Script CHOP (empty while inert)."""
        return self._engine.slot_meta_channels()

    def switch_mode(self, new_mode: str) -> None:
        if new_mode == self._mode:
            return
        self._log(f"Switching mode: {self._mode} -> {new_mode}", force=True)
        # Tear down old engine via full cleanup() so the receiver registry is updated.
        self.cleanup(wait=False)
        self._mode = new_mode
        # When switching to Sender: re-read num_slots from UI (receiver may have updated it)
        if new_mode == "Sender":
            _ns = self._host.param_value("Numslots")
            if _ns is not None:
                with contextlib.suppress(ValueError, TypeError):
                    self._runtime_state.num_slots = int(_ns)
        self._engine = self._make_engine()
        self.sync_par_enable()
        self._log(f"Mode switched to {new_mode}. Will initialize on next frame.", force=True)

    def sync_par_enable(self) -> None:
        """Apply par_enable_state() for the current Mode and Active.

        Called at load, on a Mode switch, and by parexecute_callbacks when Active changes.
        The engines do not write an enable state.
        """
        for name, enabled in par_enable_state(self._mode, self._host.is_active()).items():
            self._host.set_param_enabled(name, enabled)

    def sender_menu(self) -> SenderMenu:
        """The menuSource of Ipcmemname: the running senders, for a Receiver (ADR-0019).

        Empty for a Sender, which needs a name that no sender has. Without the senders of this
        process: CUDA IPC cannot loop back within one process. The par stays a text field, so a
        name that is not here can be typed. scripts/tox_sender_menu.py puts the menu on the par.

        TouchDesigner evaluates a menuSource once and keeps the result, also for a parameter window
        that opens later. So each call asks for a new one after 250 ms. With no window open nobody
        calls again, and the next window gets a new list.
        """
        _ = self._sender_menu_age.val  # the read makes the menu depend on it
        self._refresh_sender_menu_later()
        if self._mode != "Receiver":
            return SenderMenu()
        now = time.monotonic()
        if self._sender_menu_read is None or now - self._sender_menu_read >= _SENDER_MENU_READ_S:
            self._sender_menu_read = now
            senders = [s for s in list_senders() if s.pid != os.getpid()]
            self._sender_menu = SenderMenu(
                tuple(s.name for s in senders),
                tuple(f"{s.name} ({s.program} {s.pid}, {s.width}x{s.height})" for s in senders),
            )
        return self._sender_menu

    def _refresh_sender_menu_later(self) -> None:
        if self._sender_menu_refresh_waits:
            return
        with contextlib.suppress(NameError):  # no run() outside TouchDesigner
            run(  # noqa: F821  -- td global
                "args[0]()",
                self._refresh_sender_menu,
                delayMilliSeconds=round(_SENDER_MENU_READ_S * 1000),
                delayRef=op.TDResources,  # noqa: F821
            )
            self._sender_menu_refresh_waits = True

    def _refresh_sender_menu(self) -> None:
        self._sender_menu_refresh_waits = False
        self._sender_menu_age.modified()

    # ------------------------------------------------------------------
    # Parameter changes (Parameter Execute DAT) and the first-frame resync
    # ------------------------------------------------------------------

    def on_par_change(self, name: str, value: object, prev: object = None) -> None:
        """Apply a change of one monitored par: PARS says what each one does.

        parexecute_callbacks.onValueChange calls this with the par's name, its new value and
        its previous value. A par that is not in PARS is logged and ignored. So is a live par
        with no apply: its reader sees the new value on the next frame.
        """
        self._log(f"Parameter '{name}' changed: {prev} -> {value}", force=False)
        self._dispatched[name] = value
        spec = _PARS_BY_NAME.get(name)
        if spec is not None and spec.apply is not None:
            spec.apply(self, value, prev)

    def resync_pars(self) -> bool:
        """Apply the par writes that this extension missed. Return True to be called again.

        _resync_until_done calls this on each frame callback until it returns False. An older
        Execute DAT calls it directly. It returns True during the frame of the first call, and
        False on the first call in a later frame. TouchDesigner runs Frame Start inside loadTox(), before the script that
        called loadTox() writes its pars (seen in TD 2025.33230, 2026-11-23), so one call
        on the first callback finds nothing to apply. All the writes of that script are
        visible on the next frame. A host that cannot tell the frame gets one call.

        __init__ reads the pars with the "reinit" policy (Mode, Ipcmemname, Numslots,
        Cudadevice, Debug and Hidebuiltin). After that, only the
        Parameter Execute DAT reports a change, and it reports nothing that happened before it
        first cooked. So a script that sets these pars in the same call as loadTox() or
        create() leaves the extension on the old values, with no error (2026-11-21: a Receiver
        set up this way stayed a Sender on the default Ipcmemname). Each par in PARS whose
        value differs from the state the extension keeps goes through on_par_change, the same
        path as a normal change. One par that fails does not stop the others. Last, the enable
        states follow the Mode and Active of this frame.
        """
        frame = self._host.abs_frame()
        if self._resync_frame is None:
            self._resync_frame = frame
        again = frame is not None and frame == self._resync_frame
        for spec in PARS:
            if spec.state is None:
                continue  # a live par with no kept copy: nothing that can be stale
            if spec.name == "Debug" and self._config.export_profile:
                continue  # CUDALINK_EXPORT_PROFILE forces verbose on; Debug Off must not undo it
            try:
                value = self._host.param_value(spec.name)
                if value is None:
                    continue  # a COMP without the par
                if spec.name in self._dispatched and spec.kind(self._dispatched[spec.name]) == spec.kind(value):
                    continue  # a handler already got this value (and may have rejected it)
                seen = spec.state(self)
                if seen is None or spec.kind(value) != spec.kind(seen):
                    self.on_par_change(spec.name, value, seen)
            except Exception:  # noqa: BLE001,S112 -- isolate each par
                continue
        self.sync_par_enable()
        return again

    def _on_active_change(self, value: object, prev: object) -> None:  # noqa: ARG002
        self._active_seen = bool(value)
        if value:
            self._log("Component activated", force=True)
            if self._mode == "Sender":
                self._log("Sender mode ready - will initialize on first frame export", force=False)
            elif self._mode == "Receiver":
                self._log("Receiver mode activated - will attempt connection", force=False)
        else:
            self._log("Component deactivated - cleaning up", force=True)
            self.cleanup(wait=False)
            self.clear_status()
        self.sync_par_enable()  # Numslots is editable only in an inactive Sender

    def _on_ipcmemname_change(self, value: object, prev: object) -> None:
        new_name = str(value)
        if new_name != (str(prev) if prev is not None else ""):
            self.reconfigure_and_reinit("shm_name", new_name)

    def _on_numslots_change(self, value: object, prev: object) -> None:
        new_slots = int(value)  # type: ignore[call-overload]  # a menu par gives a str
        if new_slots == (int(prev) if prev is not None else 0):  # type: ignore[call-overload]
            return
        # The slot count comes from the sender through SharedMemory. The par is greyed out in
        # Receiver mode; a script can still write it.
        if self._mode == "Receiver":
            self._log("Numslots change ignored in Receiver mode (controlled by sender)", force=True)
            return
        # Greyed out while Active, but a script write does not respect the enable state.
        if self.is_active():
            self._log("Numslots change ignored while Active (deactivate first)", force=True)
            return
        # Hard bounds: below 2 there is no double buffering. Above 10 fails the receiver's
        # protocol guard (TDReceiver num_slots > 10) and the 10-entry NVTX slot-name tuple
        # that TDSender.export_frame indexes by write_idx % num_slots.
        if new_slots < 2 or new_slots > 10:
            self._log(f"WARNING: Numslots={new_slots} outside supported range (2-10); change rejected", force=True)
            return
        # 2-5 slots is the tested range; 6-10 works but is less exercised.
        if new_slots > 5:
            self._log(f"WARNING: Numslots={new_slots} outside recommended range (2-5)", force=True)
        self.reconfigure_and_reinit("num_slots", new_slots)

    def _on_cudadevice_change(self, value: object, prev: object) -> None:  # noqa: ARG002
        try:
            new_device = int(value)  # type: ignore[call-overload]
        except (ValueError, TypeError):  # a Str par on a COMP built by hand: text, or empty
            self._log(f"WARNING: Cudadevice={value!r} is not a device index; change rejected", force=True)
            return
        if new_device == self._device:
            return
        if new_device < 0:
            self._log(f"WARNING: Cudadevice={new_device} is not a device index; change rejected", force=True)
            return
        # The device is fixed when the engine is made, so make a new engine.
        self._log("device changed - reinitializing", force=True)
        self.cleanup(wait=False)
        self._device = new_device
        self._engine = self._make_engine()
        self.request_immediate_reconnect()  # a no-op in Sender mode

    def _on_debug_change(self, value: object, prev: object) -> None:  # noqa: ARG002
        self.verbose_performance = bool(value)
        self._log("Debug logging ENABLED" if value else "Debug logging DISABLED", force=True)

    def _on_hidebuiltin_change(self, value: object, prev: object) -> None:  # noqa: ARG002
        self._custom_only = bool(value)
        self._host.show_custom_only(self._custom_only)
        self._log(f"Built-in parameters {'hidden' if value else 'visible'}", force=True)

    def _on_mode_change(self, value: object, prev: object) -> None:
        new_mode = str(value)
        old_mode = str(prev) if prev is not None else ""
        if new_mode == old_mode:
            return
        self._log(f"Mode switching: {old_mode} -> {new_mode}", force=True)
        try:
            self.switch_mode(new_mode)
            self._log(f"Mode switch complete: now in {new_mode} mode", force=True)
        except (AttributeError, RuntimeError) as e:
            self._log(f"ERROR switching mode: {e}", force=True)
            return
        # The `bg` Select TOP shows the buffer of the mode. For a Mono+Alpha stream,
        # TOPHandle.sync_mono_alpha_fix moves it to MonoAlphaFix when the stream connects.
        buffer = _MODE_DISPLAY_BUFFER.get(new_mode)
        if buffer is None:
            return
        try:
            if self._host.set_display_buffer(buffer):
                self._log(f"Updated bg selectTOP -> {buffer}", force=False)
        except (AttributeError, RuntimeError) as e:
            self._log(f"Could not update bg selectTOP: {e}", force=False)

    # ------------------------------------------------------------------
    # Runtime config accessors
    # ------------------------------------------------------------------

    @property
    def shm_name(self) -> str:
        return self._runtime_state.shm_name

    @property
    def num_slots(self) -> int:
        return self._runtime_state.num_slots

    @property
    def verbose_performance(self) -> bool:
        return self._runtime_state.verbose

    @verbose_performance.setter
    def verbose_performance(self, value: bool) -> None:
        self._runtime_state.update("verbose", value)
        self._engine.verbose_performance = value

    def request_immediate_reconnect(self) -> None:
        """Force next import_frame to attempt reconnection (called from parexecute callbacks)."""
        self._engine.request_immediate_reconnect()

    def reconfigure_and_reinit(self, field_name: str, new_value: object) -> None:
        """Update a runtime config field and immediately recreate the engine.

        Caller is responsible for pre-validation (range checks, mode guards).
        The new engine initialises lazily on the next export_frame / import_frame call.
        """
        self._log(f"{field_name} changed - reinitializing", force=True)
        self.cleanup(wait=False)
        self._runtime_state.update(field_name, new_value)
        self._engine = self._make_engine()
        self.request_immediate_reconnect()  # a no-op in Sender mode

    def consume_pending_resolution(self) -> tuple | None:
        """Legacy verb: return (width, height) and clear the flag if a resolution is pending, else None."""
        return self._engine.consume_pending_resolution()

    def consume_pending_format(self) -> str | None:
        """Legacy verb: return the par.format string and clear the flag if a format is pending, else None."""
        return self._engine.consume_pending_format()


_MODE_DISPLAY_BUFFER = {"Sender": "ExportBuffer", "Receiver": IMPORT_BUFFER_NAME}


@dataclass(frozen=True)
class ParSpec:
    """One custom par that the extension or its engine reads.

    policy: "reinit" -- __init__ reads the par and the extension keeps the value. A change
            needs apply, and resync_pars compares the par with state.
            "live" -- the reader evaluates the par each time it needs it (Active at each
            frame, Streamid at each publish, Framewaitms at each waiting frame). A live par
            keeps a copy only when a change has an action that resync_pars must replay
            (Active: the cleanup of a deactivation).
    kind:   the type its value and the kept state compare as (resync_pars).
    state:  reads the value the extension keeps for it; None when it keeps nothing.
    apply:  what a change does, as (extension, new value, previous value); None when a
            change needs no action.
    help:   the Alt+hover text, without the sentence that says when the par is greyed out:
            par_help() makes that sentence from par_enable_state.
    """

    name: str
    policy: Literal["reinit", "live"]
    kind: Callable[[Any], Any]
    state: Callable[[CUDAIPCExtension], Any] | None
    apply: Callable[[CUDAIPCExtension, Any, Any], None] | None
    help: str

    def __post_init__(self) -> None:
        if self.policy not in ("reinit", "live"):  # Literal is not checked at runtime
            raise ValueError(f"{self.name}: policy must be 'reinit' or 'live', not {self.policy!r}")
        kept = self.state is not None
        if (self.policy == "reinit" and not kept) or (kept and self.apply is None):
            raise ValueError(f"{self.name}: a reinit par needs state and apply; a kept state needs apply")


# Mode comes first: resync_pars walks this order, and the later pars must see the engine of
# the new mode.
PARS: tuple[ParSpec, ...] = (
    ParSpec(
        "Mode",
        "reinit",
        str,
        lambda ext: ext.mode,
        CUDAIPCExtension._on_mode_change,
        help=(
            "'Sender' exports TD textures to an external process. \n"
            "'Receiver' imports frames from an external process into TD."
        ),
    ),
    ParSpec(
        "Active",
        "live",
        bool,
        lambda ext: ext._active_seen,
        CUDAIPCExtension._on_active_change,
        help=(
            "Enables / disables the CUDA IPC pipeline. \n"
            "When off, no GPU work is performed and all resources are released."
        ),
    ),
    ParSpec(
        "Ipcmemname",
        "reinit",
        str,
        lambda ext: ext.shm_name,
        CUDAIPCExtension._on_ipcmemname_change,
        help=(
            "SharedMemory channel name used to exchange GPU handles.\nMust match exactly on both sender and receiver. \n"
            "Receiver mode: the menu lists the senders that run now. A name can also be typed."
        ),
    ),
    ParSpec(
        "Numslots",
        "reinit",
        int,
        lambda ext: ext.num_slots,
        CUDAIPCExtension._on_numslots_change,
        help="Ring buffer depth (2–4 slots). \nMore slots reduce contention risk but use more GPU memory.",
    ),
    # Not in the shipped .tox (it uses device 0); a COMP built by hand for a second GPU has it.
    ParSpec(
        "Cudadevice",
        "reinit",
        int,
        lambda ext: ext._device,
        CUDAIPCExtension._on_cudadevice_change,
        help="CUDA device index that the pipeline uses (0 is the first GPU). \nA change reopens the pipeline.",
    ),
    # The clamp and the default of these two are with their readers:
    # TDSenderEngine._stream_id and TDReceiverEngine.frame_wait_ms.
    ParSpec(
        "Streamid",
        "live",
        int,
        None,
        None,
        help=(
            "Sender mode: a number written as stream_id into each frame's slot meta, so one receiver "
            "network that reads several streams can tell them apart. \n"
            "A label only: each stream still needs its own Ipcmemname. Applies from the next frame."
        ),
    ),
    ParSpec(
        "Framewaitms",
        "live",
        int,
        None,
        None,
        help=(
            "Receiver mode: wait up to this time (ms) for the sender's doorbell when no new frame "
            "is there. 0 turns the wait off. Applies from the next frame."
        ),
    ),
    ParSpec(
        "Debug",
        "reinit",
        bool,
        lambda ext: ext.verbose_performance,
        CUDAIPCExtension._on_debug_change,
        help="Prints average per-frame timing metrics to the Textport every 150 frames. \nToggle safely at any time.",
    ),
    ParSpec(
        "Hidebuiltin",
        "reinit",
        bool,
        lambda ext: ext._custom_only,
        CUDAIPCExtension._on_hidebuiltin_change,
        help="Hides built-in TouchDesigner parameters (Common, Extensions), showing only CUDA IPC controls.",
    ),
)
_PARS_BY_NAME = {spec.name: spec for spec in PARS}

# Help of the pars that the component writes and never reads back, so they have no ParSpec.
_WRITTEN_PAR_HELP = {
    "Status": (
        "Live status of the pipeline, written by the component: Idle, the active texture format, "
        "or a WARNING / ERROR line. Read-only."
    ),
    "Nativetops": (
        "The installed CUDA-Link C++ TOPs (Plugins/CudaLink/VERSION.txt): version and CUDA or "
        "build, or 'not installed'. Read-only. A version that differs from this component "
        "tints the COMP yellow."
    ),
}
_MODES = ("Sender", "Receiver")


def _enable_sentence(name: str) -> str:
    """Say when par_enable_state greys out *name*; '' for a par it never greys out.

    Raises ValueError for a rule shape that has no sentence yet, so a new rule cannot leave
    the help text behind.
    """
    states = {(mode, active): par_enable_state(mode, active).get(name) for mode in _MODES for active in (False, True)}
    if all(state is None or state for state in states.values()):
        return ""  # not in the rule, or enabled in each mode and Active state
    on_modes = [mode for mode in _MODES if states[(mode, False)]]
    if len(on_modes) == 1 and not any(
        states[(mode, False)] or states[(mode, True)] for mode in _MODES if mode != on_modes[0]
    ):
        mode = on_modes[0]
        if states[(mode, True)]:
            other = next(m for m in _MODES if m != mode)
            return f"Greyed out in {other} mode."
        return f"Only editable in {mode} mode while inactive."
    raise ValueError(f"{name}: no help sentence for this enable rule")


def par_help() -> dict[str, str]:
    """Alt+hover help of each custom par, by par name. scripts/tox_par_help.py writes it.

    TouchDesigner stores par.help only inside the .tox, so this is the source that a rebuilt
    or repaired .tox gets its help from. The Semver* pars are not here: the Semantic Version
    Control tool owns them. Header pars have no help.
    """
    out = dict(_WRITTEN_PAR_HELP)
    for spec in PARS:
        sentence = _enable_sentence(spec.name)
        out[spec.name] = f"{spec.help} \n{sentence}" if sentence else spec.help
    return out
