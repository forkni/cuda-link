"""
Characterization tests for CUDAIPCExtension's compile-always / degraded-mode contract.

Locks the core invariant of the modal-storm fix: CUDAIPCExtension MUST construct and
every public method MUST be callable without raising, even when cuda_link (SHMProtocol,
TDConfig, TDReceiver, TDSender) failed to import.  Before this fix, a missing cuda_link
made the module itself fail to import, so `ext.CUDAIPCExtension` raised
td.tdAttributeError on every Execute DAT callback (the reported per-frame crash) --
see StreamDiffusionTD modal-storm / SHMProtocol ImportError incident.

No live TD or CUDA device required: these tests exercise the LIBRARY_READY=False path
directly via monkeypatching, the same way a real machine hits it before an ADR-0014
layer (an explicit folder, the project folder, ``CUDALINK_LIB_PATH``, ``sys.path``)
resolves a matching cuda_link install.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import CUDAIPCExtension as ext_module  # noqa: N813
import pytest
from fakes import FakeTDHost
from TDHost import STATUS_LIBRARY


def _degraded_host(mode: str = "Sender") -> FakeTDHost:
    return FakeTDHost(params={"Mode": mode, "Ipcmemname": "test_ipc", "Numslots": 3, "Active": True})


@pytest.fixture(autouse=True)
def _reset_notice_sentinel(monkeypatch: object) -> None:
    """``sys._cudalink_notices`` is real cross-COMP process state (R8) -- reset it
    around every test in this file so dedup from one test never leaks into the next."""
    monkeypatch.delattr(sys, "_cudalink_notices", raising=False)


def test_extension_compiles_when_library_unavailable(monkeypatch: object) -> None:
    """Simulates the reported bug: cuda_link import failed.  Construction must not raise."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'SHMProtocol'")

    ext = ext_module.CUDAIPCExtension(None, host=_degraded_host())

    assert isinstance(ext._engine, ext_module._NullEngine)
    assert ext.library_ready is False


def test_degraded_sender_public_methods_never_raise(monkeypatch: object) -> None:
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "OSError: nvcuda.dll not found")

    sender = ext_module.CUDAIPCExtension(None, host=_degraded_host("Sender"))
    assert sender.initialize(16, 16, 4) is False
    assert sender.export_frame(None) is False
    assert sender.import_frame(None) is False  # wrong-mode guard fires first, also inert
    assert sender.has_new_frame() is True  # Sender mode: unconditionally True (unused path)
    assert sender.is_ready() is False
    sender._check_deferred_cleanup()
    sender.update_receiver_resolution(None)
    sender.update_receiver_format(None)
    sender.request_immediate_reconnect()
    assert sender.consume_pending_resolution() is None
    assert sender.consume_pending_format() is None
    assert sender.get_stats() == {"ready": False, "error": "OSError: nvcuda.dll not found"}
    sender.cleanup()
    sender.__delTD__()


def test_degraded_receiver_public_methods_never_raise(monkeypatch: object) -> None:
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "OSError: nvcuda.dll not found")

    receiver = ext_module.CUDAIPCExtension(None, host=_degraded_host("Receiver"))
    assert isinstance(receiver._engine, ext_module._NullEngine)
    assert receiver.has_new_frame() is False
    assert receiver.initialize_receiver() is False
    assert receiver.export_frame(None) is False  # wrong-mode guard
    assert receiver.import_frame(None) is False
    receiver.update_receiver_resolution(None)
    receiver.update_receiver_format(None)
    receiver.request_immediate_reconnect()
    assert receiver.consume_pending_resolution() is None
    assert receiver.consume_pending_format() is None
    receiver.cleanup()


def test_library_ready_true_when_engine_is_real(monkeypatch: object) -> None:
    """Sanity check the property's other branch: real engine -> library_ready True."""
    ext = ext_module.CUDAIPCExtension(None, host=_degraded_host())
    assert not isinstance(ext._engine, ext_module._NullEngine)
    assert ext.library_ready is True


def test_load_state_survives_missing_bootstrap_module(monkeypatch: object) -> None:
    """LoadState.read() must not raise even when CUDALinkBootstrap is absent
    (the sibling Text DAT does not exist as a COMP-local import)."""
    monkeypatch.setattr(ext_module, "CUDALinkBootstrap", None)
    state = ext_module.LoadState.read()
    assert (state.active, state.detail, state.version, state.failure_kind) == (False, "", "", "")


def test_load_state_reads_real_bootstrap_state(monkeypatch: object) -> None:
    fake_bootstrap = SimpleNamespace(_active=True, last_error="", MIRROR_VERSION="2.0.0")
    monkeypatch.setattr(ext_module, "CUDALinkBootstrap", fake_bootstrap)
    monkeypatch.setattr(ext_module, "LIBRARY_READY", True)
    state = ext_module.LoadState.read()
    assert (state.active, state.detail, state.version, state.mode) == (True, "", "2.0.0", "library mode")

    fake_bootstrap._active = False
    fake_bootstrap.last_error = "CUDA-Link could not be resolved -- CUDALINK_LIB_PATH: not set"
    fake_bootstrap.failure_kind = "missing"
    state = ext_module.LoadState.read()
    assert (state.active, state.failure_kind, state.mode) == (False, "missing", "classic mode")
    assert state.detail == "CUDA-Link could not be resolved -- CUDALINK_LIB_PATH: not set"


def test_load_state_mode_not_loaded(monkeypatch: object) -> None:
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: x")
    state = ext_module.LoadState.read()
    assert (state.mode, state.library_error) == ("not loaded", "ModuleNotFoundError: x")


def test_foreign_alias_error_flags_a_file_backed_shm_module() -> None:
    """A SHMProtocol alias pointing at a real cuda_link install's file (some OTHER COMP's
    successful bootstrap) is a rival alias -- must be reported so LIBRARY_READY gets
    forced False when this COMP's own bootstrap did not activate (fix 1)."""
    foreign = SimpleNamespace(__file__=r"C:\proj_other\cuda_link\shm_protocol.py")
    msg = ext_module._foreign_alias_error(foreign)
    assert "cuda_link" in msg
    assert "different COMP" in msg
    # Forward-slash spelling of the same location must match too.
    forward = SimpleNamespace(__file__="C:/proj_other/cuda_link/shm_protocol.py")
    assert "different COMP" in ext_module._foreign_alias_error(forward)


def test_foreign_alias_error_ignores_mirror_dats_and_missing_modules() -> None:
    """Classic-mode mirror Text DATs have no __file__ at all -- must never be flagged."""
    assert ext_module._foreign_alias_error(SimpleNamespace()) == ""
    assert ext_module._foreign_alias_error(None) == ""
    # A module whose file lives outside any cuda_link package dir is not a rival alias.
    unrelated = SimpleNamespace(__file__=r"C:\proj\some_other_pkg\shm_protocol.py")
    assert ext_module._foreign_alias_error(unrelated) == ""


def test_notify_library_unavailable_status_names_version_and_how_to_install(monkeypatch: object) -> None:
    """The short Status line must point at the version and where to install it -- there is
    no per-COMP parameter to fix anymore, and not the retired StreamDiffusionTD
    'Base Folder' wording."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'SHMProtocol'")
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(_active=False, last_error="", MIRROR_VERSION="1.13.0"),
    )
    host = _degraded_host()

    ext = ext_module.CUDAIPCExtension(None, host=host)
    ext._notify_library_unavailable()

    assert host.status_calls, "set_warning_status was never called"
    kind, msg = host.status_calls[-1]
    assert kind == "warning"
    assert "1.13.0" in msg
    assert "restart" in msg.lower()
    assert "Libpath" not in msg
    assert "StreamDiffusionTD" not in msg
    # The library condition, not the engine status: deactivation must not clear it.
    assert host.conditions[STATUS_LIBRARY] == (kind, msg)


def test_ext_clear_status_clears_the_engine_status_and_keeps_the_library_condition(
    monkeypatch: object,
) -> None:
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'SHMProtocol'")
    host = _degraded_host()
    ext = ext_module.CUDAIPCExtension(None, host=host)
    ext._notify_library_unavailable()
    library = host.conditions[STATUS_LIBRARY]

    ext.clear_status()

    assert host.status_calls[-1] == ("clear", None)
    assert ("clear_condition", STATUS_LIBRARY) not in host.status_calls
    assert host.conditions[STATUS_LIBRARY] == library


def test_notify_library_unavailable_status_names_the_mismatched_version(monkeypatch: object) -> None:
    """failure_kind == "mismatch": a candidate was found on disk but its version does not
    match -- the Status must say so, not the generic "not found" text (R3)."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'SHMProtocol'")
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(_active=False, last_error="", MIRROR_VERSION="1.13.0", failure_kind="mismatch"),
    )
    host = _degraded_host()

    ext = ext_module.CUDAIPCExtension(None, host=host)
    ext._notify_library_unavailable()

    kind, msg = host.status_calls[-1]
    assert kind == "warning"
    assert "1.13.0" in msg
    assert "not found" not in msg


def test_notify_library_unavailable_status_names_a_rival_install(monkeypatch: object) -> None:
    """failure_kind == "rival": a different cuda_link is already loaded -- the Status
    must say so and point at a restart, not "not found" (R3)."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "")
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(_active=False, last_error="", MIRROR_VERSION="1.13.0", failure_kind="rival"),
    )
    host = _degraded_host()

    ext = ext_module.CUDAIPCExtension(None, host=host)
    ext._notify_library_unavailable()

    kind, msg = host.status_calls[-1]
    assert kind == "warning"
    assert "already loaded" in msg
    assert "restart" in msg.lower()
    assert "not found" not in msg


def test_notify_library_unavailable_status_names_a_broken_install(monkeypatch: object) -> None:
    """failure_kind == "broken": a matching-version candidate was found but raised on
    import -- the Status must say it was found (not "not found"), and point at the
    Textport, distinct from the plain "mismatch" and "rival" wording (fix 3)."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'SHMProtocol'")
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(_active=False, last_error="", MIRROR_VERSION="1.13.0", failure_kind="broken"),
    )
    host = _degraded_host()

    ext = ext_module.CUDAIPCExtension(None, host=host)
    ext._notify_library_unavailable()

    kind, msg = host.status_calls[-1]
    assert kind == "warning"
    assert "1.13.0" in msg
    assert "failed to import" in msg
    assert "not found" not in msg


def test_notify_library_unavailable_status_names_the_extension_import_bug(monkeypatch: object) -> None:
    """Bootstrap succeeded (_active True) but this extension's own glue import still
    failed (LIBRARY_READY False) -- the Status must say the library loaded but the
    component failed to import it, not "not found" (R3)."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(
        ext_module, "LIBRARY_ERROR", "AttributeError: module 'cuda_link' has no attribute 'shm_protocol'"
    )
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(_active=True, last_error="", MIRROR_VERSION="1.13.0", failure_kind=""),
    )
    host = _degraded_host()

    ext = ext_module.CUDAIPCExtension(None, host=host)
    ext._notify_library_unavailable()

    kind, msg = host.status_calls[-1]
    assert kind == "warning"
    assert "1.13.0" in msg
    assert "failed to import" in msg
    assert "not found" not in msg


def test_notify_library_unavailable_detail_logs_both_bootstrap_and_library_error(
    monkeypatch: object, caplog: pytest.LogCaptureFixture
) -> None:
    """The Textport detail must lead with CUDALinkBootstrap.last_error (the cause), then
    also log the extension's own LIBRARY_ERROR (the downstream import-time symptom)
    when it is non-empty and distinct -- dropping either one loses real information.
    Both go to the ``cuda_link.td.extension`` logger, never to print() (ADR-0018)."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'SHMProtocol'")
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(
            _active=False,
            last_error="folder argument: not set; CUDALINK_LIB_PATH: not set",
            MIRROR_VERSION="1.13.0",
        ),
    )
    printed: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: printed.append(" ".join(str(x) for x in a)))

    ext = ext_module.CUDAIPCExtension(None, host=_degraded_host())
    printed.clear()  # drop the "Extension initialized" line __init__ prints: only the notice is checked
    caplog.clear()

    with caplog.at_level("WARNING", logger="cuda_link.td.extension"):
        ext._notify_library_unavailable()

    lines = [r.getMessage() for r in caplog.records if r.name == "cuda_link.td.extension"]
    assert any("CUDALINK_LIB_PATH: not set" in line for line in lines)
    assert any("SHMProtocol" in line for line in lines)
    assert printed == []


# ---------------------------------------------------------------------------
# ADR-0018: host hints, glue floor, rejected-install guard
# ---------------------------------------------------------------------------


class _Cell:
    def __init__(self, val: str) -> None:
        self.val = val


class _HintsTable:
    """Table DAT stand-in: ``numRows`` and ``table[row, col].val``."""

    def __init__(self, rows: list[tuple[str, str]]) -> None:
        self._rows = rows
        self.numRows = len(rows)

    def __getitem__(self, index: tuple[int, int]) -> _Cell:
        row, col = index
        return _Cell(self._rows[row][col])


def _owner_with_hints(rows: list[tuple[str, str]] | None) -> SimpleNamespace:
    table = _HintsTable(rows) if rows is not None else None
    return SimpleNamespace(path="/project1/hints", op=lambda name: table if name == ext_module.HOST_HINTS_DAT else None)


def _status_for(monkeypatch: object, kind: str, owner: object, installed: str = "") -> str:
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "")
    monkeypatch.setattr(
        ext_module,
        "CUDALinkBootstrap",
        SimpleNamespace(
            _active=False, last_error="detail", MIRROR_VERSION="2.2.0", failure_kind=kind, found_version=installed
        ),
    )
    host = _degraded_host()
    ext = ext_module.CUDAIPCExtension(owner, host=host)
    ext._notify_library_unavailable()
    return host.status_calls[-1][1]


@pytest.mark.parametrize(
    ("kind", "text", "expected"),
    [
        (
            "mismatch",
            "found but not version {version} - press Start Stream",
            "found but not version 2.2.0 - press Start Stream",
        ),
        (
            "missing",
            "cuda_link {version} not ready - set the Base Folder",
            "cuda_link 2.2.0 not ready - set the Base Folder",
        ),
        ("glue_too_old", "older than CUDA-Link {installed} supports", "older than CUDA-Link 2.4.0 supports"),
    ],
    ids=["mismatch", "missing", "glue_too_old"],
)
def test_host_hint_row_overrides_the_status_text(monkeypatch: object, kind: str, text: str, expected: str) -> None:
    owner = _owner_with_hints([("other", "x"), (kind, text)])
    assert _status_for(monkeypatch, kind, owner, installed="2.4.0") == expected


def test_host_hint_unknown_field_becomes_empty_and_never_raises(monkeypatch: object) -> None:
    owner = _owner_with_hints([("mismatch", "needs {version}{nope}")])
    assert _status_for(monkeypatch, "mismatch", owner) == "needs 2.2.0"


@pytest.mark.parametrize(
    "owner", [None, SimpleNamespace(path="/p", op=lambda name: None)], ids=["no-owner", "owner-without-dat"]
)
def test_no_hint_dat_keeps_the_default_text(monkeypatch: object, owner: object) -> None:
    msg = _status_for(monkeypatch, "mismatch", owner, installed="1.14.1")
    assert msg.startswith("found cuda_link 1.14.1, needs 2.x >= 2.2.0")  # the ADR-0018 rule, not one version


def test_hint_rows_never_override_rival_or_broken(monkeypatch: object) -> None:
    owner = _owner_with_hints([("rival", "HOST"), ("broken", "HOST")])
    assert "already loaded" in _status_for(monkeypatch, "rival", owner)
    assert "failed to import" in _status_for(monkeypatch, "broken", owner)


def test_glue_too_old_default_text_names_the_install(monkeypatch: object) -> None:
    msg = _status_for(monkeypatch, "glue_too_old", None, installed="2.5.0")
    assert "2.5.0" in msg
    assert "update this component" in msg


def test_routine_log_lines_print_and_never_reach_the_logger(
    monkeypatch: object, caplog: pytest.LogCaptureFixture
) -> None:
    """2.3.1: _log() prints to stdout. A WARNING record goes to stderr with no handler set, and
    TD shows stderr written during a callback or cook as that operator's warning or script error."""
    printed: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: printed.append(" ".join(str(x) for x in a)))
    ext = ext_module.CUDAIPCExtension(None, host=_degraded_host())
    with caplog.at_level("DEBUG", logger="cuda_link.td.extension"):
        caplog.clear()
        ext._log("hello", force=True)
    assert any("hello" in line for line in printed)
    assert caplog.records == []


@pytest.mark.parametrize(
    "kind", ["mismatch", "glue_too_old", "rival", "broken"], ids=["mismatch", "glue_too_old", "rival", "broken"]
)
def test_rejected_install_guard_refuses_without_mirrors(monkeypatch: object, kind: str) -> None:
    """P1: an install was found and refused, and no classic mirror DAT can serve the bare
    names -- the transport must not be imported, and the reason is the bootstrap's own."""
    monkeypatch.setattr(
        ext_module, "me", SimpleNamespace(parent=lambda: SimpleNamespace(op=lambda n: None)), raising=False
    )
    boot = SimpleNamespace(_active=False, failure_kind=kind, last_error="cuda_link 2.1.0 under X is not compatible")
    assert ext_module._rejected_install_error(boot) == "cuda_link 2.1.0 under X is not compatible"


def test_rejected_install_guard_allows_classic_mirrors_missing_and_active(monkeypatch: object) -> None:
    mirrors = SimpleNamespace(parent=lambda: SimpleNamespace(op=lambda n: object() if n == "SHMProtocol" else None))
    monkeypatch.setattr(ext_module, "me", mirrors, raising=False)
    assert (
        ext_module._rejected_install_error(SimpleNamespace(_active=False, failure_kind="mismatch", last_error="x"))
        == ""
    )
    monkeypatch.setattr(
        ext_module, "me", SimpleNamespace(parent=lambda: SimpleNamespace(op=lambda n: None)), raising=False
    )
    assert (
        ext_module._rejected_install_error(SimpleNamespace(_active=False, failure_kind="missing", last_error="x")) == ""
    )
    assert ext_module._rejected_install_error(SimpleNamespace(_active=True, failure_kind="", last_error="")) == ""
    assert ext_module._rejected_install_error(None) == ""


def test_rejected_install_guard_outside_td_assumes_mirrors(monkeypatch: object) -> None:
    """Plain Python has no ``me``: the bare names come from files on sys.path, so no refusal."""
    monkeypatch.delattr(ext_module, "me", raising=False)
    assert (
        ext_module._rejected_install_error(SimpleNamespace(_active=False, failure_kind="mismatch", last_error="x"))
        == ""
    )


def test_claim_notice_once_fires_once_per_process(monkeypatch: object) -> None:
    """The dedup sentinel is a plain ``sys`` attribute (R8) -- shared across all four
    sibling COMPs' separately-compiled module objects, and never pickled into the saved
    .toe, unlike the old COMP-storage flag it replaces."""
    ext = ext_module.CUDAIPCExtension(None, host=_degraded_host())

    reason = ("cuda_link not found", "detail")
    assert ext._claim_notice_once(reason) is True
    assert reason in sys._cudalink_notices
    assert ext._claim_notice_once(reason) is False


def test_claim_notice_once_fires_again_for_a_different_reason(monkeypatch: object) -> None:
    """A second sibling COMP whose failure reason differs from one already printed must
    still get its own notice -- dedup on message content, not on PID, so a genuinely
    different reason is never silently swallowed by an earlier COMP's notice."""
    ext = ext_module.CUDAIPCExtension(None, host=_degraded_host())

    first = ("cuda_link not found", "detail A")
    second = ("another cuda_link is already loaded - restart TD", "detail B")
    assert ext._claim_notice_once(first) is True
    assert ext._claim_notice_once(first) is False
    assert ext._claim_notice_once(second) is True


def test_library_notice_is_scheduled_again_on_every_init(monkeypatch: object) -> None:
    """Re-Init Extensions builds a new host with a clean Status, so the notice must be
    scheduled again while the library is still not ready (it was one time per COMP path)."""
    monkeypatch.setattr(ext_module, "LIBRARY_READY", False)
    monkeypatch.setattr(ext_module, "LIBRARY_ERROR", "ModuleNotFoundError: No module named 'cuda_link'")
    scheduled: list[object] = []
    monkeypatch.setattr(ext_module, "run", lambda code, fn, **kwargs: scheduled.append(fn), raising=False)
    monkeypatch.setattr(ext_module, "op", SimpleNamespace(TDResources=None), raising=False)

    hosts = [_degraded_host(), _degraded_host()]
    for host in hosts:
        ext_module.CUDAIPCExtension(None, host=host)
    for notify in scheduled:
        notify()

    assert len(scheduled) == 2
    for host in hosts:
        assert [kind for kind, _ in host.status_calls] == ["warning"]
