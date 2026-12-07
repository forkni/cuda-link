#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Local GPU gate: runs every GPU test on this machine's RTX 4090 and marks the commit gpu/4090.

.DESCRIPTION
    CI never runs the requires_cuda / requires_native tests or the resize/convert kernel test,
    and the repo is public, so a self-hosted GPU runner is out (TESTING_GUIDE.md). This script is
    the replacement: run it on the GPU box, on a clean, pushed commit. It

      1. checks the tree is clean and GitHub has HEAD, that the expected GPU is present, and that
         the venv imports this checkout's cuda_link with the native waiter and a CUDA torch;
      2. runs pytest -m "requires_cuda or requires_native" (any skip counts as a failure: the
         GPU tests skip quietly when CUDA is missing);
      3. builds cpp_top (ninja-tooling preset), runs its CTest suite, and runs
         resize_convert_tests on the native sm_89 code (exit 77 = skipped counts as a failure);
      4. builds resize_convert_tests a second time with PTX only (compute_89, the virtual arch the
         CUDA 12.6 release DLLs embed) and runs it with CUDA_FORCE_PTX_JIT=1 and
         CUDA_CACHE_DISABLE=1: the JIT path RTX 50xx (sm_120) users take with today's release DLLs;
      5. posts a commit status (context gpu/4090) on HEAD: success with the GPU, driver and CUDA
         versions in the description, or failure if a test stage failed.

    Run it as its own process so the MSVC environment it loads does not stay in your shell:

        powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gpu_gate.ps1

    Posting the status needs the GitHub CLI signed in with permission to write commit statuses
    (see "GPU gate" in TESTING_GUIDE.md). No token is read from or written to the repo.

.PARAMETER Context
    Commit status context to post. Default gpu/4090.

.PARAMETER ExpectGpu
    Substring the GPU name must contain (nvidia-smi and torch). Default "RTX 4090".

.PARAMETER ExpectComputeCap
    Compute capability the GPU must report. Default 8.9.

.PARAMETER Repo
    owner/name to post to. Default: parsed from the origin remote.

.PARAMETER CudaToolkitRoot
    CUDA toolkit for the cpp_top builds. Default: $env:CUDA_PATH, else cpp_top/CMakeLists.txt's
    default (v12.8).

.PARAMETER SkipKernel
    Skip the cpp_top build and kernel runs. Implies -NoPost: a gpu/4090 mark always means the full gate.

.PARAMETER AllowDirty
    Run on an uncommitted tree. Implies -NoPost.

.PARAMETER NoPost
    Run everything, post nothing (also skips the "is HEAD on GitHub" check).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gpu_gate.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gpu_gate.ps1 -AllowDirty
#>
[CmdletBinding()]
param(
    [string]$Context = "gpu/4090",
    [string]$ExpectGpu = "RTX 4090",
    [string]$ExpectComputeCap = "8.9",
    [string]$Repo = "",
    [string]$CudaToolkitRoot = "",
    [switch]$SkipKernel,
    [switch]$AllowDirty,
    [switch]$NoPost
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$PytestMarker = "requires_cuda or requires_native"
$JitBuildDir = "build_gpu_jit"     # under cpp_top/, gitignored
$JitArch = "89-virtual"            # compute_89 PTX only: the newest virtual arch the 12.6 release embeds

# A gate failure is an exception tagged with the stage that failed (preflight, pytest, kernel, mark).
function Fail([string]$Stage, [string]$Message) {
    $ex = New-Object System.Exception $Message
    $ex.Data["GateStage"] = $Stage
    throw $ex
}
function Step([string]$Message) { Write-Host "==> $Message" -ForegroundColor Cyan }

# Native commands: under $ErrorActionPreference = "Stop", Windows PowerShell 5.1 turns any stderr
# line into a terminating error. Run them under "Continue" and judge them by exit code instead.
function Get-NativeOutput([string]$Exe, [string[]]$Arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { $out = & $Exe @Arguments 2>$null } finally { $ErrorActionPreference = $old }
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $($Arguments -join ' ')' exited $LASTEXITCODE" }
    return $out
}

function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Exe @Arguments | Out-Host } finally { $ErrorActionPreference = $old }
    return $LASTEXITCODE
}

function Get-CMakeCacheValue([string]$CacheFile, [string]$Name) {
    $line = Select-String -Path $CacheFile -Pattern "^$([regex]::Escape($Name)):[A-Z]+=(.*)$" | Select-Object -First 1
    if ($null -eq $line) { return "" }
    return $line.Matches[0].Groups[1].Value.Trim()
}

function Import-MsvcEnvironment {
    if (Get-Command cl -ErrorAction SilentlyContinue) { return }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        Fail "preflight" "cl.exe is not on PATH and vswhere.exe was not found. Run from a VS 2022 x64 developer shell."
    }
    # VS 2022 (17.x) only: CUDA 12.x nvcc rejects the VS 18 toolset (see .github/workflows/cpp-top.yml).
    $vs = Get-NativeOutput $vswhere @("-products", "*", "-version", "[17.0,18.0)", "-latest",
        "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath")
    if (-not $vs) { Fail "preflight" "No Visual Studio 2022 with the x64 C++ tools found (vswhere)." }
    $vcvars = Join-Path ($vs | Select-Object -First 1) "VC\Auxiliary\Build\vcvars64.bat"
    Step "Loading MSVC environment from $vcvars"
    $envLines = Get-NativeOutput "cmd.exe" @("/c", "`"$vcvars`" >nul && set")
    foreach ($l in $envLines) {
        if ($l -match "^([^=]+)=(.*)$") { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") }
    }
    if (-not (Get-Command cl -ErrorAction SilentlyContinue)) { Fail "preflight" "vcvars64.bat did not put cl.exe on PATH." }
}

function Invoke-KernelTest([string]$Exe, [string]$Label) {
    $code = Invoke-Native $Exe @()
    if ($code -eq 77) { Fail "kernel" "$Label reported no CUDA device (exit 77, skipped)." }
    if ($code -ne 0) { Fail "kernel" "$Label failed (exit $code)." }
}

function Send-Status([string]$State, [string]$Description) {
    if ($Description.Length -gt 140) { $Description = $Description.Substring(0, 137) + "..." }
    Step "Posting $Context = $State on $($script:Sha.Substring(0, 12)): $Description"
    $code = Invoke-Native "gh" @("api", "--method", "POST", "repos/$($script:RepoSlug)/statuses/$($script:Sha)",
        "-f", "state=$State", "-f", "context=$Context", "-f", "description=$Description", "--silent")
    if ($code -ne 0) { throw "gh api could not post the $Context status (exit $code). Check 'gh auth status'." }
}

# Values the summary and the status description draw on, filled in as the gate runs.
$script:Sha = ""
$script:RepoSlug = ""
$script:CanPostFailure = $false
$info = [ordered]@{}

$savedEnv = @{}
foreach ($name in @("CUDA_FORCE_PTX_JIT", "CUDA_CACHE_DISABLE", "PATH")) {
    $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}
# A leftover CUDA_FORCE_PTX_JIT in the shell would make the "native" runs JIT too.
Remove-Item Env:CUDA_FORCE_PTX_JIT -ErrorAction SilentlyContinue
Remove-Item Env:CUDA_CACHE_DISABLE -ErrorAction SilentlyContinue

$post = -not ($NoPost -or $AllowDirty -or $SkipKernel)
$exitCode = 0
$pushed = $false

try {
    # ---------------------------------------------------------------- preflight
    if ($env:OS -ne "Windows_NT") { Fail "preflight" "This gate runs on the Windows GPU box only." }

    $tools = @("git", "uv", "nvidia-smi")
    if ($post) { $tools += "gh" }
    $missing = @($tools | Where-Object { -not (Get-Command $_ -ErrorAction SilentlyContinue) })
    if ($missing.Count -gt 0) { Fail "preflight" "Not on PATH: $($missing -join ', ')." }

    $root = (Get-NativeOutput "git" @("rev-parse", "--show-toplevel")) | Select-Object -First 1
    Push-Location $root
    $pushed = $true

    if ($Repo) {
        $script:RepoSlug = $Repo
    } else {
        $origin = (Get-NativeOutput "git" @("remote", "get-url", "origin")) | Select-Object -First 1
        if ($origin -notmatch "github\.com[:/]+([^/]+)/(.+?)(\.git)?/?$") {
            Fail "preflight" "Can't read owner/name from origin ($origin). Pass -Repo owner/name."
        }
        $script:RepoSlug = "$($Matches[1])/$($Matches[2])"
    }

    $script:Sha = (Get-NativeOutput "git" @("rev-parse", "HEAD")) | Select-Object -First 1
    $dirty = @(Get-NativeOutput "git" @("status", "--porcelain"))
    if ($dirty.Count -gt 0 -and -not $AllowDirty) {
        Fail "preflight" "Working tree is not clean ($($dirty.Count) entries). Commit or stash, or pass -AllowDirty (no status is posted then)."
    }
    $info.commit = $script:Sha
    $info.repo = $script:RepoSlug
    Step "Commit $($script:Sha) ($($script:RepoSlug))"

    if ($post) {
        $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        try { $remoteSha = & gh api "repos/$($script:RepoSlug)/commits/$($script:Sha)" --jq ".sha" 2>$null } finally { $ErrorActionPreference = $old }
        if ($LASTEXITCODE -ne 0 -or $remoteSha -ne $script:Sha) {
            Fail "preflight" "GitHub has no commit $($script:Sha) in $($script:RepoSlug). Push it first (or check 'gh auth status')."
        }
    }

    # GPU, driver, CUDA driver version
    $gpus = @(Get-NativeOutput "nvidia-smi" @("--query-gpu=index,name,driver_version,compute_cap", "--format=csv,noheader"))
    $parsed = foreach ($g in $gpus) {
        $f = $g -split "\s*,\s*"
        [pscustomobject]@{ Index = $f[0]; Name = $f[1]; Driver = $f[2]; Cap = $f[3] }
    }
    $match = @($parsed | Where-Object { $_.Name -like "*$ExpectGpu*" -and $_.Cap -eq $ExpectComputeCap })
    if ($match.Count -eq 0) {
        Fail "preflight" "No '$ExpectGpu' (compute $ExpectComputeCap) found. nvidia-smi sees: $($gpus -join '; ')."
    }
    if (@($parsed).Count -gt 1 -and -not $env:CUDA_VISIBLE_DEVICES) {
        Fail "preflight" "More than one GPU. Set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=$($match[0].Index) so every test runs on the $ExpectGpu."
    }
    $gpu = $match[0]
    $smi = (Get-NativeOutput "nvidia-smi" @()) -join "`n"
    $driverCuda = if ($smi -match "CUDA Version:\s*([0-9.]+)") { $Matches[1] } else { "?" }
    $info.gpu = $gpu.Name
    $info.driver = $gpu.Driver
    $info.compute_cap = $gpu.Cap
    $info.driver_cuda = $driverCuda
    Step "GPU $($gpu.Name), driver $($gpu.Driver) (CUDA $driverCuda), compute $($gpu.Cap)"

    # What the venv actually imports. Written to a fresh temp dir and run with -I, so nothing
    # next to the probe or in PYTHONPATH can shadow a module.
    $probeDir = Join-Path ([IO.Path]::GetTempPath()) ("cuda-link-gpu-gate-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $probeDir | Out-Null
    $probeFile = Join-Path $probeDir "probe.py"
    @'
import json

info = {}
import cuda_link

info["cuda_link"] = cuda_link.__version__
info["path"] = cuda_link.__file__
from cuda_link.cuda_ipc_wrapper import get_cuda_runtime

v = get_cuda_runtime().get_runtime_version()
info["cudart"] = "%d.%d" % (v // 1000, (v % 1000) // 10)
try:
    from cuda_link import _native_waiter  # noqa: F401

    info["native"] = True
except ImportError:
    info["native"] = False
try:
    import torch

    info["torch"] = torch.__version__
    info["torch_gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except ImportError:
    info["torch"] = None
    info["torch_gpu"] = None
print(json.dumps(info))
'@ | Set-Content -Path $probeFile -Encoding ASCII
    try {
        $probeOut = Get-NativeOutput "uv" @("run", "--no-sync", "python", "-I", $probeFile)
    } catch {
        Fail "preflight" "The venv can't import cuda_link or load the CUDA runtime: $($_.Exception.Message)"
    } finally {
        Remove-Item -Recurse -Force $probeDir -ErrorAction SilentlyContinue
    }
    $py = ($probeOut | Select-Object -Last 1) | ConvertFrom-Json
    $pkgPath = [IO.Path]::GetFullPath($py.path)
    $rootPath = [IO.Path]::GetFullPath($root)
    if (-not $pkgPath.StartsWith($rootPath, [StringComparison]::OrdinalIgnoreCase)) {
        Fail "preflight" "The venv imports cuda_link from $pkgPath, not this checkout. Reinstall it editable here (uv pip install -e .)."
    }
    if (-not $py.native) {
        Fail "preflight" "cuda_link._native_waiter isn't built in this venv, so requires_native tests would skip. Reinstall the editable package from a VS 2022 developer shell."
    }
    if (-not $py.torch) { Fail "preflight" "torch isn't installed in the venv (the roundtrip tests need the CUDA build)." }
    if (-not $py.torch_gpu) { Fail "preflight" "torch $($py.torch) can't see a CUDA device (CPU wheel?). Install the cu128 build." }
    if ($py.torch_gpu -notlike "*$ExpectGpu*") {
        Fail "preflight" "CUDA device 0 is '$($py.torch_gpu)', not the $ExpectGpu. Set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES."
    }
    $info.cuda_link = $py.cuda_link
    $info.cudart = $py.cudart
    $info.torch = $py.torch
    Step "cuda_link $($py.cuda_link) from this checkout, cudart $($py.cudart), torch $($py.torch), native waiter built"

    $stamp = Get-Date -Format "yyyy-MM-dd_HHmmss"
    $outDir = Join-Path $root "benchmarks\results\gpu_gate\$stamp"   # benchmarks/ is gitignored
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null

    # From here on a failure is a real test result, worth recording on the commit.
    $script:CanPostFailure = $post

    # ---------------------------------------------------------------- pytest
    $junit = Join-Path $outDir "pytest.xml"
    Step "pytest -m `"$PytestMarker`""
    $code = Invoke-Native "uv" @("run", "--no-sync", "pytest", "tests/", "-m", $PytestMarker, "-q",
        "-p", "no:cacheprovider", "--junitxml=$junit")
    if (-not (Test-Path $junit)) { Fail "pytest" "pytest wrote no report (exit $code)." }
    [xml]$report = Get-Content -Raw $junit
    $suites = @($report.SelectNodes("//testsuite"))
    $total = 0; $failed = 0; $skipped = 0
    foreach ($s in $suites) {
        $total += [int]$s.tests
        $failed += [int]$s.failures + [int]$s.errors
        $skipped += [int]$s.skipped
    }
    $info.pytest = [ordered]@{ tests = $total; failed = $failed; skipped = $skipped; exit = $code }
    if ($skipped -gt 0) {
        $names = @($report.SelectNodes("//testcase[skipped]") | ForEach-Object { "$($_.classname)::$($_.name)" })
        $names | ForEach-Object { Write-Host "    skipped: $_" -ForegroundColor Yellow }
    }
    if ($code -ne 0 -or $failed -gt 0) { Fail "pytest" "$failed of $total GPU tests failed." }
    if ($skipped -gt 0) { Fail "pytest" "$skipped of $total GPU tests skipped; a skip here means CUDA or the native waiter was missing." }
    if ($total -eq 0) { Fail "pytest" "No tests matched -m `"$PytestMarker`"." }
    Step "pytest: $total passed, 0 skipped"

    # ---------------------------------------------------------------- kernel
    $nvcc = "skipped"
    if (-not $SkipKernel) {
        Import-MsvcEnvironment
        # Checked after the MSVC environment loads: VS 2022 ships its own cmake and ninja.
        $missing = @(@("cmake", "ctest", "ninja") | Where-Object { -not (Get-Command $_ -ErrorAction SilentlyContinue) })
        if ($missing.Count -gt 0) { Fail "kernel" "Not on PATH: $($missing -join ', ')." }
        if (-not $CudaToolkitRoot -and $env:CUDA_PATH) { $CudaToolkitRoot = $env:CUDA_PATH }
        $tkArg = @()
        if ($CudaToolkitRoot) { $tkArg = @("-DCUDAToolkit_ROOT=$CudaToolkitRoot") }

        Push-Location (Join-Path $root "cpp_top")
        try {
            Step "cpp_top: configure + build (ninja-tooling preset)"
            if ((Invoke-Native "cmake" (@("--preset", "ninja-tooling") + $tkArg)) -ne 0) { Fail "kernel" "cpp_top configure failed." }
            if ((Invoke-Native "cmake" @("--build", "--preset", "ninja-tooling")) -ne 0) { Fail "kernel" "cpp_top build failed." }

            $cache = Join-Path (Get-Location) "build\CMakeCache.txt"
            $nvccFull = Get-CMakeCacheValue $cache "CMAKE_CUDA_COMPILER_VERSION"
            $nvcc = if ($nvccFull -match "^(\d+\.\d+)") { $Matches[1] } else { "?" }
            $binDir = Get-CMakeCacheValue $cache "CUDAToolkit_BIN_DIR"
            # The tests link the shared cudart (cudart64_12.dll); put the toolkit's copy first.
            if ($binDir) { $env:PATH = "$binDir;$env:PATH" }
            $info.nvcc = $nvccFull

            Step "cpp_top: ctest (resize_convert_tests runs separately below)"
            if ((Invoke-Native "ctest" @("--preset", "ninja-tooling", "-E", "resize_convert_tests")) -ne 0) { Fail "kernel" "cpp_top CTest failed." }

            $exe = Get-ChildItem -Path "build" -Recurse -Filter "resize_convert_tests.exe" | Select-Object -First 1
            if ($null -eq $exe) { Fail "kernel" "resize_convert_tests.exe was not built." }
            Step "resize_convert_tests (native sm_89 SASS)"
            Invoke-KernelTest $exe.FullName "resize_convert_tests (native)"

            # Same flags as the ninja-tooling preset, spelled out because -B with a preset is
            # avoided here; only the CUDA architectures differ: PTX only, no SASS to fall back on.
            Step "resize_convert_tests (compute_89 PTX, CUDA_FORCE_PTX_JIT=1)"
            $jitArgs = @("-S", ".", "-B", $JitBuildDir, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", "-DCMAKE_CUDA_ARCHITECTURES=$JitArch") + $tkArg
            if ((Invoke-Native "cmake" $jitArgs) -ne 0) { Fail "kernel" "PTX-only configure failed." }
            if ((Invoke-Native "cmake" @("--build", $JitBuildDir, "--target", "resize_convert_tests")) -ne 0) { Fail "kernel" "PTX-only build failed." }
            $jitExe = Get-ChildItem -Path $JitBuildDir -Recurse -Filter "resize_convert_tests.exe" | Select-Object -First 1
            if ($null -eq $jitExe) { Fail "kernel" "PTX-only resize_convert_tests.exe was not built." }
            $env:CUDA_FORCE_PTX_JIT = "1"
            $env:CUDA_CACHE_DISABLE = "1"
            try { Invoke-KernelTest $jitExe.FullName "resize_convert_tests (PTX JIT)" }
            finally {
                Remove-Item Env:CUDA_FORCE_PTX_JIT -ErrorAction SilentlyContinue
                Remove-Item Env:CUDA_CACHE_DISABLE -ErrorAction SilentlyContinue
            }
            $info.kernel = "native + PTX JIT passed"
        } finally {
            Pop-Location
        }
    }

    # ---------------------------------------------------------------- mark
    $nowSha = (Get-NativeOutput "git" @("rev-parse", "HEAD")) | Select-Object -First 1
    if ($nowSha -ne $script:Sha) { $script:CanPostFailure = $false; Fail "mark" "HEAD moved during the run ($($script:Sha) -> $nowSha). Nothing posted." }
    if (-not $AllowDirty -and @(Get-NativeOutput "git" @("status", "--porcelain")).Count -gt 0) {
        $script:CanPostFailure = $false
        Fail "mark" "The tree changed during the run. Nothing posted."
    }

    $short = ($gpu.Name -replace "^NVIDIA\s+", "" -replace "^GeForce\s+", "")
    $kernelText = if ($SkipKernel) { "kernel skipped" } else { "kernel native + PTX JIT" }
    $desc = "$short, driver $($gpu.Driver) (CUDA $driverCuda), cudart $($py.cudart), nvcc ${nvcc}: $total GPU tests + $kernelText pass"
    $info.result = "success"
    $info.description = $desc
    if ($post) {
        Send-Status "success" $desc
    } else {
        Step "Passed. Not posting (-NoPost, -AllowDirty or -SkipKernel): $desc"
    }
} catch {
    $exitCode = 1
    $err = $_.Exception
    if ($err.Data.Contains("GateStage")) {
        $stage = $err.Data["GateStage"]
        Write-Host "==> FAIL [$stage]: $($err.Message)" -ForegroundColor Red
        $info.result = "failure"
        $info.failure = "${stage}: $($err.Message)"
        if ($script:CanPostFailure) {
            $where = if ($info.Contains("gpu")) { " on $($info.gpu -replace '^NVIDIA\s+', '' -replace '^GeForce\s+', ''), driver $($info.driver)" } else { "" }
            try { Send-Status "failure" "$stage failed$where. $($err.Message)" }
            catch { Write-Host "==> Could not post the failure status: $($_.Exception.Message)" -ForegroundColor Red }
        }
    } else {
        Write-Host "==> ERROR: $($err.Message)" -ForegroundColor Red
        $info.result = "error"
        $info.failure = $err.Message
    }
} finally {
    if (Test-Path variable:outDir) {
        $info | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $outDir "summary.json") -Encoding UTF8
        Write-Host "==> Logs: $outDir"
    }
    foreach ($name in $savedEnv.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnv[$name], "Process")
    }
    if ($pushed) { Pop-Location }
}

exit $exitCode
