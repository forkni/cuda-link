"""install_td_library.py: each mode builds an InstallTarget; run_install() runs it.

No pip, no setx, no network: wheel resolution, pip and setx are replaced.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).parent.parent.parent

sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))
import install_td_library as itl  # noqa: E402

_WHEEL = Path("dist/cuda_link-2.0.0.dev0-cp311-cp311-win_amd64.whl")


def _wheel_for(probe_cmd: list[str]) -> Path:
    """The wheel the fake resolver picks for one target interpreter: a name per interpreter."""
    return Path("dist") / ("wheel-for-" + "_".join(Path(part).name for part in probe_cmd) + ".whl")


def _pip_tail(probe_cmd: list[str]) -> list[str]:
    """What follows the install verb: the wheel picked for *probe_cmd*, then the fixed flags."""
    return [str(_wheel_for(probe_cmd)), "--upgrade", "--force-reinstall", "--no-deps"]


@pytest.fixture(autouse=True)
def _fake_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    """The wheel depends on the interpreter the mode probes, so pip_args shows which one it was."""
    monkeypatch.setattr(itl, "_resolve_wheel_for", lambda probe_cmd, *_args: _wheel_for(probe_cmd))


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_mode_1_targets_the_folder_with_the_installer_python(tmp_path: Path) -> None:
    dest = tmp_path / "lib"
    t = itl.mode_1_external_folder(str(dest), None, False, True, False)
    assert dest.is_dir()
    tail = _pip_tail([sys.executable])
    assert t.pip_args == [sys.executable, "-m", "pip", "install", "--target", str(dest), *tail]
    assert (t.site_packages, t.td_preferences_only, t.receiver_python) == (dest, False, None)


def test_mode_2_uses_the_venv_pip_and_python(tmp_path: Path) -> None:
    pip = _file(tmp_path / "Scripts" / "pip.exe")
    python = _file(tmp_path / "Scripts" / "python.exe")
    (tmp_path / "Lib" / "site-packages").mkdir(parents=True)
    t = itl.mode_2_venv(str(tmp_path), None, False, True, False)
    assert t.pip_args == [str(pip), "install", *_pip_tail([str(python)])]  # the wheel of the venv python
    assert t.site_packages == tmp_path / "Lib" / "site-packages"
    assert (t.receiver_python, t.site_query, t.td_preferences_only) == (python, None, True)


def test_mode_2_without_pip_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        itl.mode_2_venv(str(tmp_path), None, False, True, False)


def test_mode_3_queries_site_packages_through_conda() -> None:
    t = itl.mode_3_conda("myenv", None, False, True, False)
    conda = ["conda", "run", "-n", "myenv"]
    assert t.pip_args == [*conda, "pip", "install", *_pip_tail([*conda, "python"])]
    assert t.site_query == [*conda, "python", "-c", itl._SITE_PKGS_QUERY]
    assert t.site_packages is None and t.receiver_python is None
    assert "conda" in t.missing_site_hint[0]


def test_mode_4_accepts_a_folder_and_sets_the_receiver(tmp_path: Path) -> None:
    # Both names exist, so the test holds whichever one the platform appends to the folder.
    candidates = (_file(tmp_path / "python.exe"), _file(tmp_path / "python"))
    t = itl.mode_4_system_python(str(tmp_path), None, False, True, False)
    python = t.receiver_python
    assert python in candidates
    assert t.pip_args == [str(python), "-m", "pip", "install", *_pip_tail([str(python)])]
    assert t.site_query == [str(python), "-c", itl._SITE_PKGS_QUERY]


def test_mode_5_is_td_python(tmp_path: Path) -> None:
    python = _file(tmp_path / "python.exe")
    t = itl.mode_5_td_python(str(python), None, False, True, False)
    assert t.pip_args == [str(python), "-m", "pip", "install", *_pip_tail([str(python)])]
    assert (t.td_python, t.receiver_python, t.site_packages) == (True, None, None)


@pytest.mark.parametrize(
    "build",
    [
        lambda: itl.mode_1_external_folder(None, None, False, True, False),
        lambda: itl.mode_2_venv(None, None, False, True, False),
        lambda: itl.mode_3_conda(None, None, False, True, False),
        lambda: itl.mode_4_system_python(None, None, False, True, False),
        lambda: itl.mode_5_td_python(None, None, False, True, False),
    ],
    ids=["mode1", "mode2", "mode3", "mode4", "mode5"],
)
def test_non_interactive_without_the_target_exits(build: object) -> None:
    with pytest.raises(SystemExit):
        build()  # type: ignore[operator]


class _Calls:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.pip: list[list[str]] = []
        self.setx: list[tuple[str, str]] = []
        self.queries: list[list[str]] = []
        monkeypatch.setattr(itl, "_run_pip", lambda args, dry_run: self.pip.append(args))
        monkeypatch.setattr(itl, "_setx_user", lambda name, value, dry_run: self.setx.append((name, value)) or True)
        monkeypatch.setattr(itl, "_query_site_packages", self._query)
        monkeypatch.setattr(itl, "_wheel_version", lambda path: "2.0.0.dev0")

    def _query(self, cmd: list[str]) -> Path | None:
        self.queries.append(cmd)
        return Path("C:/py/Lib/site-packages")


def test_run_install_runs_pip_then_the_setx_tail(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _Calls(monkeypatch)
    target = itl.InstallTarget(
        "venv site-packages", _WHEEL, ["pip", "x"], site_packages=tmp_path, receiver_python=Path("C:/v/python.exe")
    )
    assert itl.run_install(target, dry_run=False, set_env=True) == tmp_path
    assert calls.pip == [["pip", "x"]]
    assert calls.setx == [
        ("CUDALINK_RECEIVER_PYTHON_EXE", str(Path("C:/v/python.exe"))),
        ("CUDALINK_WAIT_BACKEND", "auto"),
    ]
    assert calls.queries == []


def test_run_install_queries_site_packages_after_pip(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _Calls(monkeypatch)
    target = itl.InstallTarget("Python site-packages", _WHEEL, ["pip"], site_query=["py", "-c", "q"])
    assert itl.run_install(target, dry_run=False, set_env=False) == Path("C:/py/Lib/site-packages")
    assert calls.queries == [["py", "-c", "q"]]
    assert calls.setx == []


def test_run_install_dry_run_skips_the_query(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _Calls(monkeypatch)
    target = itl.InstallTarget(
        "conda env site-packages",
        _WHEEL,
        ["pip"],
        site_query=["q"],
        missing_site_hint=("  Could not auto-detect conda site-packages path.",),
    )
    assert itl.run_install(target, dry_run=True, set_env=False) is None
    assert calls.queries == []
    assert "Could not auto-detect" in capsys.readouterr().out


def test_run_install_td_python_prints_its_own_banner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _Calls(monkeypatch)
    itl.run_install(itl.InstallTarget("TD Python", _WHEEL, ["pip"], td_python=True), dry_run=True, set_env=False)
    assert "INSTALL COMPLETE (TD Python)" in capsys.readouterr().out


# --- the TOP DLL step after pip (ADR-0016) ---


def _site(tmp_path: Path, dlls: bool = True) -> Path:
    """site-packages after the wheel install: cuda_link/td_plugins/ with or without the DLLs."""
    site = tmp_path / "site-packages"
    package = site / "cuda_link"
    dll_dir = package / "td_plugins"
    dll_dir.mkdir(parents=True)
    (package / "shm_protocol.py").write_text("PROTOCOL_MAGIC: int = 0x43495036\n", encoding="utf-8")
    if dlls:
        for n in itl._cpp.DLL_NAMES:
            (dll_dir / n).write_bytes(n.encode())
        (dll_dir / "BUILD_INFO.txt").write_text("cuda-link 2.0.0\nbuild ba5e5ab\n", encoding="utf-8")
    return site


@pytest.fixture
def td_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(itl._cpp, "td_running", lambda: False)


def test_dlls_go_to_the_plugins_folder_with_the_record(tmp_path: Path, td_closed: None) -> None:
    plugins = tmp_path / "Plugins"
    assert itl.install_td_plugins(_site(tmp_path), plugins_dir=plugins, dry_run=False) == "installed"
    record = itl._cpp.tp.read_record(plugins)
    assert (record.version, record.build, record.protocol) == ("2.0.0", "ba5e5ab", "v0.6 (magic 0x43495036)")
    assert all((plugins / "CudaLink" / n).is_file() for n in itl._cpp.DLL_NAMES)


def test_td_running_skips_and_prints_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(itl._cpp, "td_running", lambda: True)
    plugins = tmp_path / "Plugins"
    site = _site(tmp_path)
    assert itl.install_td_plugins(site, plugins_dir=plugins, dry_run=False) == "skipped"
    assert not plugins.exists()
    out = capsys.readouterr().out
    assert "TouchDesigner is running" in out
    dll_dir = site / "cuda_link" / "td_plugins"
    assert f'install_cpp_top.py" install --dll-dir "{dll_dir}" --plugins-dir "{plugins}"' in out


def test_the_default_plugins_folder_adds_no_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(itl._cpp, "td_running", lambda: True)
    assert itl.install_td_plugins(_site(tmp_path), plugins_dir=None, dry_run=False) == "skipped"
    assert "--plugins-dir" not in capsys.readouterr().out


def test_dry_run_changes_nothing_and_ignores_td(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def td_check() -> bool:
        raise AssertionError("a dry run must not check for TouchDesigner")

    monkeypatch.setattr(itl._cpp, "td_running", td_check)
    plugins = tmp_path / "Plugins"
    assert itl.install_td_plugins(_site(tmp_path), plugins_dir=plugins, dry_run=True) == "installed"
    assert not plugins.exists()


def test_dry_run_without_site_packages_says_what_pip_will_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Modes 3 and 4 find site-packages with a query that a dry run does not run.
    assert itl.install_td_plugins(None, plugins_dir=tmp_path, dry_run=True, wheel=_WHEEL) == "skipped"
    out = capsys.readouterr().out
    assert "[dry-run] After pip: find site-packages" in out
    assert "not known" not in out


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "real"])
def test_a_none_any_wheel_carries_no_dlls(tmp_path: Path, capsys: pytest.CaptureFixture[str], dry_run: bool) -> None:
    wheel = Path("dist/cuda_link-2.0.0.dev0-py3-none-any.whl")
    plugins = tmp_path / "Plugins"
    assert itl.install_td_plugins(None, plugins_dir=plugins, dry_run=dry_run, wheel=wheel) == "skipped"
    assert "carries no TOP DLLs" in capsys.readouterr().out
    assert not plugins.exists()


def test_the_installer_runs_without_scripts_on_sys_path() -> None:
    # python -P and PYTHONSAFEPATH (3.11+) leave the script's folder off sys.path. -I does too,
    # on every supported Python, so the test runs on the 3.9/3.10 CI legs as well.
    import subprocess

    script = _PROJECT_ROOT / "scripts" / "install_td_library.py"
    done = subprocess.run([sys.executable, "-I", str(script), "--help"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "--no-td-plugins" in done.stdout


def test_a_wheel_without_dlls_skips(tmp_path: Path, td_closed: None, capsys: pytest.CaptureFixture[str]) -> None:
    plugins = tmp_path / "Plugins"
    assert itl.install_td_plugins(_site(tmp_path, dlls=False), plugins_dir=plugins, dry_run=False) == "skipped"
    assert "carries no TOP DLLs" in capsys.readouterr().out
    assert not plugins.exists()


@pytest.mark.parametrize(("td_python", "why"), [(False, "not known"), (True, "mode 5")], ids=["no-site", "mode-5"])
def test_unknown_site_or_mode_5_skips(
    tmp_path: Path, td_closed: None, capsys: pytest.CaptureFixture[str], td_python: bool, why: str
) -> None:
    site = None if not td_python else _site(tmp_path)
    assert itl.install_td_plugins(site, plugins_dir=tmp_path, dry_run=False, td_python=td_python) == "skipped"
    assert why in capsys.readouterr().out


def test_foreign_files_fail(tmp_path: Path, td_closed: None) -> None:
    plugins = tmp_path / "Plugins"
    (plugins / "CudaLink").mkdir(parents=True)
    (plugins / "CudaLink" / "Other.dll").write_bytes(b"x")
    assert itl.install_td_plugins(_site(tmp_path), plugins_dir=plugins, dry_run=False) == "failed"


def test_main_no_td_plugins_and_failed_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = _site(tmp_path)
    target = itl.InstallTarget("venv site-packages", _WHEEL, ["pip"], site_packages=site)
    monkeypatch.setattr(itl, "mode_2_venv", lambda *a: target)
    monkeypatch.setattr(itl, "run_install", lambda t, **k: t.site_packages)
    steps: list[Path | None] = []
    monkeypatch.setattr(itl, "install_td_plugins", lambda s, **k: steps.append(s) or "failed")
    base = ["install_td_library.py", "--mode", "2", "--venv", "v", "--non-interactive"]
    monkeypatch.setattr(sys, "argv", [*base, "--no-td-plugins"])
    assert itl.main() == 0 and steps == []
    monkeypatch.setattr(sys, "argv", base)
    assert itl.main() == 1 and steps == [site]
