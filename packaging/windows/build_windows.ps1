<#
.SYNOPSIS
  One-click Windows build script for Audio8-Speech (AI Voice) and Audio8-RVC (Real-Time VC).

.DESCRIPTION
  Builds standalone Windows x64 desktop applications (`Audio8-Speech.exe` + `a8speech.exe`
  and/or `Audio8-RVC.exe` + `a8rvc.exe`) using PyInstaller 6 onedir mode, creates Portable ZIP
  archives (with `portable.flag`), and builds Inno Setup 6 installers (`-setup.exe`) when
  ISCC.exe is available.

.PARAMETER Edition
  Product edition to package:
    - speech : Audio8-Speech (AI Voice Output: TTS + ASR->TTS, excludes RVC)
    - rvc    : Audio8-RVC (Real-Time Voice Changer: pure-ONNX RVC v2, excludes sherpa-onnx/tokenizers/Audio8)
    - all    : Build both `speech` and `rvc` editions (default)
    - full   : Unified Audio8-VC build (both engines)

.PARAMETER Provider
  ONNX Runtime execution provider flavor to package: cpu (default), dml (DirectML GPU), or cuda.

.PARAMETER BundleModels
  If specified, downloads edition-specific model weights into the package for offline use:
    - speech/full: Audio8-0.1B ONNX INT8 + SenseVoice ASR + Silero VAD
    - rvc        : ContentVec-768 + FCPE (+ RMVPE FP32 on GPU)

.PARAMETER BundleCudaRuntime
  When combined with -Provider cuda, also installs and bundles NVIDIA CUDA 12 / cuDNN 9 pip wheel
  DLLs inside the build (~1.5 GB larger).

.PARAMETER UseMirror
  When combined with -BundleModels, downloads Hugging Face models via https://hf-mirror.com.

.PARAMETER SkipInstaller
  Skip building the Inno Setup installer (.exe).

.PARAMETER SkipPortableZip
  Skip creating the portable .zip package.

.PARAMETER Version
  Override the package version string (defaults to version in src/a8vc/__init__.py).
#>
[CmdletBinding()]
param(
    [ValidateSet("all", "speech", "rvc", "full")]
    [string]$Edition = "all",
    [ValidateSet("cpu", "dml", "cuda")]
    [string]$Provider = "cpu",
    [switch]$BundleModels,
    [switch]$BundleCudaRuntime,
    [switch]$UseMirror,
    [switch]$SkipInstaller,
    [switch]$SkipPortableZip,
    [string]$Version = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
Push-Location $RepoRoot

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [string[]]$ArgsList = @()
    )
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Exe $($ArgsList -join ' ')"
    }
}

try {
    Write-Host "=== Audio8 Dual-Edition Windows Packaging Pipeline ===" -ForegroundColor Cyan
    Write-Host "Repo root : $RepoRoot"
    Write-Host "Edition   : $Edition"
    Write-Host "Provider  : $Provider"

    # 1. Read version from src/a8vc/__init__.py if not provided
    if ([string]::IsNullOrWhiteSpace($Version)) {
        $initContent = Get-Content -Raw (Join-Path $RepoRoot "src\a8vc\__init__.py")
        if ($initContent -match '__version__\s*=\s*"([^"]+)"') {
            $Version = $Matches[1]
        } else {
            $Version = "0.4.0"
        }
    }
    Write-Host "Version   : $Version"

    # Exact ONNX Runtime ABI version matching sherpa-onnx==1.13.0 (embeds onnxruntime.dll 1.24.4)
    $OrtVersion = "1.24.4"
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $ReleaseDir = Join-Path $RepoRoot "dist\release"
    New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

    $EditionsToBuild = if ($Edition -eq "all") { @("speech", "rvc") } else { @($Edition) }
    $hasUv = $null -ne (Get-Command uv -ErrorAction SilentlyContinue)
    $AllArtifacts = @()

    function Get-EditionMeta {
        param([string]$Ed)
        switch ($Ed) {
            "speech" {
                return @{
                    AppName    = "Audio8-Speech"
                    CliName    = "a8speech"
                    ExtraName  = "windows-speech"
                    EngineMode = "cascaded"
                    Port       = 8025
                }
            }
            "rvc" {
                return @{
                    AppName    = "Audio8-RVC"
                    CliName    = "a8rvc"
                    ExtraName  = "windows-rvc"
                    EngineMode = "rvc"
                    Port       = 8026
                }
            }
            default {
                return @{
                    AppName    = "Audio8-VC"
                    CliName    = "a8vc"
                    ExtraName  = "windows"
                    EngineMode = "cascaded"
                    Port       = 8025
                }
            }
        }
    }

    foreach ($CurrentEdition in $EditionsToBuild) {
        $Meta = Get-EditionMeta -Ed $CurrentEdition
        $AppName = $Meta.AppName
        $CliName = $Meta.CliName
        $ExtraName = $Meta.ExtraName
        $EngineMode = $Meta.EngineMode
        $DefaultPort = $Meta.Port

        Write-Host "`n============================================================" -ForegroundColor Magenta
        Write-Host "Building Edition: $CurrentEdition ($AppName / $CliName) [$Provider]" -ForegroundColor Magenta
        Write-Host "============================================================" -ForegroundColor Magenta

        # 2. Sync edition-scoped dependencies (RVC omits sherpa-onnx / sherpa-onnx-core)
        if ($hasUv) {
            Write-Host "`n[1/6] Syncing dependencies with uv (--extra $ExtraName --extra build)..." -ForegroundColor Green
            Invoke-Checked "uv" @("sync", "--extra", $ExtraName, "--extra", "build")
            $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
            if ($Provider -eq "dml") {
                Write-Host "Installing onnxruntime-directml==$OrtVersion for DirectML GPU acceleration..." -ForegroundColor Yellow
                Invoke-Checked "uv" @("pip", "uninstall", "--python", $VenvPython, "onnxruntime")
                Invoke-Checked "uv" @("pip", "install", "--python", $VenvPython, "onnxruntime-directml==$OrtVersion")
            } elseif ($Provider -eq "cuda") {
                Write-Host "Installing onnxruntime-gpu==$OrtVersion for NVIDIA CUDA acceleration..." -ForegroundColor Yellow
                Invoke-Checked "uv" @("pip", "uninstall", "--python", $VenvPython, "onnxruntime")
                if ($BundleCudaRuntime) {
                    Write-Host "Installing optional NVIDIA CUDA 12 + cuDNN 9 runtime wheels..." -ForegroundColor Yellow
                    Invoke-Checked "uv" @(
                        "pip", "install", "--python", $VenvPython,
                        "onnxruntime-gpu[cuda,cudnn]==$OrtVersion",
                        "nvidia-cublas-cu12<12.9.3"
                    )
                } else {
                    Invoke-Checked "uv" @("pip", "install", "--python", $VenvPython, "onnxruntime-gpu==$OrtVersion")
                }
            }
            $PyRun = @("uv", "run", "--no-sync")
        } else {
            Write-Host "`n[1/6] uv not found; using active python/pip environment..." -ForegroundColor Yellow
            Invoke-Checked "python" @("-m", "pip", "install", "--upgrade", "pip")
            Invoke-Checked "python" @("-m", "pip", "install", "-e", ".[$ExtraName,build]")
            if ($Provider -eq "dml") {
                Invoke-Checked "python" @("-m", "pip", "uninstall", "-y", "onnxruntime")
                Invoke-Checked "python" @("-m", "pip", "install", "onnxruntime-directml==$OrtVersion")
            } elseif ($Provider -eq "cuda") {
                Invoke-Checked "python" @("-m", "pip", "uninstall", "-y", "onnxruntime")
                if ($BundleCudaRuntime) {
                    Invoke-Checked "python" @(
                        "-m", "pip", "install",
                        "onnxruntime-gpu[cuda,cudnn]==$OrtVersion",
                        "nvidia-cublas-cu12<12.9.3"
                    )
                } else {
                    Invoke-Checked "python" @("-m", "pip", "install", "onnxruntime-gpu==$OrtVersion")
                }
            }
            $PyRun = @()
        }

        function Invoke-Py {
            param([string[]]$ArgsList)
            if ($PyRun.Count -gt 0) {
                $combined = @($PyRun[1..($PyRun.Count - 1)]) + $ArgsList
                Invoke-Checked $PyRun[0] $combined
            } else {
                $subArgs = if ($ArgsList.Count -gt 1) { @($ArgsList[1..($ArgsList.Count - 1)]) } else { @() }
                Invoke-Checked $ArgsList[0] $subArgs
            }
        }

        # 3. Generate edition icon assets
        Write-Host "`n[2/6] Generating Windows icon assets for all editions..." -ForegroundColor Green
        Invoke-Py @("python", "packaging\windows\generate_icon.py")

        # 4. Run PyInstaller
        Write-Host "`n[3/6] Building standalone executables with PyInstaller ($AppName)..." -ForegroundColor Green
        $DistAppDir = Join-Path $RepoRoot "dist\$AppName"
        if (Test-Path $DistAppDir) { Remove-Item -Recurse -Force $DistAppDir }

        $prevBundleCuda = $env:A8VC_BUNDLE_CUDA_RUNTIME
        $prevEdition = $env:A8VC_EDITION
        try {
            $env:A8VC_EDITION = $CurrentEdition
            if ($Provider -eq "cuda" -and $BundleCudaRuntime) {
                $env:A8VC_BUNDLE_CUDA_RUNTIME = "1"
            } else {
                Remove-Item Env:A8VC_BUNDLE_CUDA_RUNTIME -ErrorAction SilentlyContinue
            }
            Invoke-Py @(
                "pyinstaller",
                "--noconfirm",
                "--clean",
                "packaging\windows\audio8_vc.spec"
            )
        }
        finally {
            if ($null -ne $prevBundleCuda) {
                $env:A8VC_BUNDLE_CUDA_RUNTIME = $prevBundleCuda
            } else {
                Remove-Item Env:A8VC_BUNDLE_CUDA_RUNTIME -ErrorAction SilentlyContinue
            }
            if ($null -ne $prevEdition) {
                $env:A8VC_EDITION = $prevEdition
            } else {
                Remove-Item Env:A8VC_EDITION -ErrorAction SilentlyContinue
            }
        }

        if (-not (Test-Path (Join-Path $DistAppDir "$AppName.exe"))) {
            throw "Build failed: $AppName.exe was not generated."
        }

        # Verify strict isolation for RVC edition (no sherpa_onnx / tokenizers / builtin .a8voice packs)
        if ($CurrentEdition -eq "rvc") {
            $leakedDirs = @(
                (Join-Path $DistAppDir "_internal\sherpa_onnx"),
                (Join-Path $DistAppDir "_internal\tokenizers"),
                (Join-Path $DistAppDir "_internal\a8vc\voices\builtins")
            )
            foreach ($ld in $leakedDirs) {
                if (Test-Path $ld) {
                    throw "RVC edition isolation violated: unexpected bundled directory $ld"
                }
            }
            Write-Host "Verified Audio8-RVC bundle excludes sherpa_onnx, tokenizers, and .a8voice builtins." -ForegroundColor Cyan
        }

        # Patch bundled default.toml line-by-line scoped strictly by [section] (UTF-8 without BOM).
        # Keep [asr].provider = "cpu" while configuring [app].edition, [engine].mode, [server].port,
        # and [runtime].provider (when building DML / CUDA flavors).
        $cfgCandidates = @(
            (Join-Path $DistAppDir "_internal\configs\default.toml"),
            (Join-Path $DistAppDir "configs\default.toml")
        )
        foreach ($cfgFile in $cfgCandidates) {
            if (Test-Path $cfgFile) {
                $rawCfg = [System.IO.File]::ReadAllText($cfgFile, $Utf8NoBom)
                $lines = $rawCfg -split "`r?`n"
                $section = ""
                $replacedProvider = ($Provider -eq "cpu")
                $patchedLines = for ($i = 0; $i -lt $lines.Count; $i++) {
                    $line = $lines[$i]
                    if ($line -match '^\s*\[([^\]]+)\]\s*$') {
                        $section = $Matches[1].Trim()
                    } elseif ($section -eq "app" -and $line -match '^\s*edition\s*=\s*"[^"]*"') {
                        $line = "edition = `"$CurrentEdition`""
                    } elseif ($section -eq "engine" -and $line -match '^\s*mode\s*=\s*"[^"]*"') {
                        $line = "mode = `"$EngineMode`""
                    } elseif ($section -eq "server" -and $line -match '^\s*port\s*=\s*\d+') {
                        $line = "port = $DefaultPort"
                    } elseif ($Provider -ne "cpu" -and $section -eq "runtime" -and $line -match '^\s*provider\s*=\s*"[^"]*"') {
                        $line = "provider = `"$Provider`""
                        $replacedProvider = $true
                    }
                    $line
                }
                if (-not $replacedProvider) {
                    throw "Failed to locate [runtime] provider line in $cfgFile"
                }
                [System.IO.File]::WriteAllText($cfgFile, ($patchedLines -join "`n"), $Utf8NoBom)
                Write-Host "Configured packaged default.toml (edition='$CurrentEdition', mode='$EngineMode', port=$DefaultPort, runtime.provider='$Provider')" -ForegroundColor Yellow
            }
        }

        # 5. Optional: download & bundle edition-specific models for offline all-in-one package
        $VariantTag = $Provider
        if ($Provider -eq "cuda" -and $BundleCudaRuntime) {
            $VariantTag = "cuda-standalone"
        }
        if ($BundleModels) {
            Write-Host "`n[4/6] Downloading and bundling $CurrentEdition models into dist\$AppName\models..." -ForegroundColor Green
            if ($CurrentEdition -eq "rvc") {
                $rvcFlag = if ($Provider -eq "cpu") { "--rvc" } else { "--rvc-hq" }
                $dlArgs = @(
                    "python", "scripts\download_models.py",
                    $rvcFlag,
                    "--models-root", (Join-Path $DistAppDir "models")
                )
            } else {
                $dlArgs = @(
                    "python", "scripts\download_models.py",
                    "--audio8-onnx", "--asr-sensevoice", "--silero-vad",
                    "--models-root", (Join-Path $DistAppDir "models")
                )
            }
            if ($UseMirror) { $dlArgs += "--mirror" }
            Invoke-Py $dlArgs
            $VariantTag = "${VariantTag}-full"
        } else {
            Write-Host "`n[4/6] Skipping bundled model weights (online in-app download enabled)." -ForegroundColor DarkGray
        }

        # Smoke-test built CLI executable and verify edition + execution provider flavor
        Write-Host "Running smoke test on built $CliName.exe..." -ForegroundColor Green
        $BuiltCli = Join-Path $DistAppDir "$CliName.exe"
        Invoke-Checked $BuiltCli @("--version")

        $infoRaw = & $BuiltCli info --json
        if ($LASTEXITCODE -ne 0) {
            throw "Smoke test failed: $CliName.exe info --json returned exit code $LASTEXITCODE"
        }
        $info = ($infoRaw -join "`n") | ConvertFrom-Json
        Write-Host "Built runtime info: edition=$($info.edition), provider=$($info.configured_provider), asr=$($info.asr_provider), ort_flavor=$($info.ort_flavor), available=[$($info.available_providers -join ', ')]" -ForegroundColor Cyan

        if ($info.edition -ne $CurrentEdition) {
            throw "Expected edition='$CurrentEdition', got '$($info.edition)'"
        }
        if ($info.configured_provider -ne $Provider) {
            throw "Expected configured_provider='$Provider', got '$($info.configured_provider)'"
        }
        if ($CurrentEdition -ne "rvc" -and $info.asr_provider -ne "cpu") {
            throw "Expected asr_provider='cpu', got '$($info.asr_provider)'"
        }
        if ($info.ort_version -ne $OrtVersion) {
            throw "Expected ort_version='$OrtVersion' (ABI-matched with sherpa-onnx), got '$($info.ort_version)'"
        }
        if ($Provider -eq "dml" -and ($info.available_providers -notcontains "DmlExecutionProvider")) {
            throw "DirectML build is missing DmlExecutionProvider! Available: $($info.available_providers -join ', ')"
        }
        if ($Provider -eq "cuda" -and ($info.available_providers -notcontains "CUDAExecutionProvider")) {
            throw "CUDA build is missing CUDAExecutionProvider! Available: $($info.available_providers -join ', ')"
        }
        Invoke-Checked $BuiltCli @("self-check")

        # Smoke-test built GUI executable (`Audio8-Speech.exe` / `Audio8-RVC.exe` / `Audio8-VC.exe`)
        Write-Host "Running GUI desktop smoke test on built $AppName.exe..." -ForegroundColor Green
        $BuiltGui = Join-Path $DistAppDir "$AppName.exe"
        if (-not (Test-Path $BuiltGui)) {
            throw "Expected built GUI executable missing: $BuiltGui"
        }
        $GuiSmokeReport = Join-Path $RepoRoot "build\gui_smoke_report_${CurrentEdition}.json"
        $GuiSmokeData = Join-Path $RepoRoot "build\gui_smoke_data_${CurrentEdition}"
        if (Test-Path $GuiSmokeReport) { Remove-Item -Force $GuiSmokeReport }
        if (Test-Path $GuiSmokeData) { Remove-Item -Recurse -Force $GuiSmokeData }
        New-Item -ItemType Directory -Force -Path $GuiSmokeData | Out-Null

        $prevBuildDataDir = $env:A8VC_DATA_DIR
        $prevBuildNoDialog = $env:A8VC_NO_DIALOG
        try {
            $env:A8VC_DATA_DIR = $GuiSmokeData
            $env:A8VC_NO_DIALOG = "1"
            $guiProc = Start-Process -FilePath $BuiltGui -ArgumentList @(
                "--smoke-test",
                "--smoke-timeout", "60",
                "--smoke-report", "`"$GuiSmokeReport`""
            ) -PassThru
            $null = $guiProc.Handle
            if (-not $guiProc.WaitForExit(90000)) {
                Stop-Process -Id $guiProc.Id -Force -ErrorAction SilentlyContinue
                throw "$AppName.exe --smoke-test timed out after 90 seconds"
            }
            $guiProc.WaitForExit()
        }
        finally {
            if ($null -ne $prevBuildDataDir) {
                $env:A8VC_DATA_DIR = $prevBuildDataDir
            } else {
                Remove-Item Env:A8VC_DATA_DIR -ErrorAction SilentlyContinue
            }
            if ($null -ne $prevBuildNoDialog) {
                $env:A8VC_NO_DIALOG = $prevBuildNoDialog
            } else {
                Remove-Item Env:A8VC_NO_DIALOG -ErrorAction SilentlyContinue
            }
        }
        if (-not (Test-Path $GuiSmokeReport)) {
            throw "$AppName.exe --smoke-test exited ($($guiProc.ExitCode)) without writing $GuiSmokeReport"
        }
        $guiRepRaw = Get-Content -Raw $GuiSmokeReport
        Write-Host "GUI smoke report ($CurrentEdition): $guiRepRaw" -ForegroundColor Cyan
        $guiRep = $guiRepRaw | ConvertFrom-Json
        if ($guiProc.ExitCode -ne 0 -or -not $guiRep.ok -or -not $guiRep.shown -or -not $guiRep.loaded) {
            if ($guiRep.log_file -and (Test-Path $guiRep.log_file)) {
                Write-Host "--- Tail of a8vc-desktop.log ---" -ForegroundColor Yellow
                Get-Content -Tail 60 $guiRep.log_file
            }
            throw "$AppName.exe GUI smoke test failed (exit=$($guiProc.ExitCode), error=$($guiRep.error))"
        }
        Write-Host "Verified $AppName.exe opened native WebView window (edition=$($guiRep.edition), renderer=$($guiRep.renderer), title=$($guiRep.js_title), icon_ok=$($guiRep.icon_ok))." -ForegroundColor Cyan

        # 6. Create Portable ZIP (includes portable.flag so all data stays inside ./data)
        if (-not $SkipPortableZip) {
            Write-Host "`n[5/6] Creating Portable ZIP package for $AppName..." -ForegroundColor Green
            $PortableStage = Join-Path $RepoRoot "build\portable_stage_${CurrentEdition}\$AppName"
            if (Test-Path $PortableStage) { Remove-Item -Recurse -Force $PortableStage }
            New-Item -ItemType Directory -Force -Path $PortableStage | Out-Null
            Copy-Item -Recurse -Force (Join-Path $DistAppDir "*") $PortableStage
            [System.IO.File]::WriteAllText(
                (Join-Path $PortableStage "portable.flag"),
                "Portable mode enabled: models, voices, config, and logs are stored in .\data`r`n",
                $Utf8NoBom
            )

            $ZipName = "${AppName}-${Version}-win64-${VariantTag}-portable.zip"
            $ZipPath = Join-Path $ReleaseDir $ZipName
            if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
            Compress-Archive -Path $PortableStage -DestinationPath $ZipPath -CompressionLevel Optimal
            Write-Host "Created: $ZipPath" -ForegroundColor Cyan
            $AllArtifacts += $ZipPath
        } else {
            Write-Host "`n[5/6] Skipping Portable ZIP (-SkipPortableZip)." -ForegroundColor DarkGray
        }

        # 7. Build Inno Setup 6 Installer (.exe)
        if (-not $SkipInstaller) {
            Write-Host "`n[6/6] Building Inno Setup installer for $AppName..." -ForegroundColor Green
            $IsccCmd = Get-Command iscc -ErrorAction SilentlyContinue
            $IsccPath = $null
            if ($null -ne $IsccCmd) {
                $IsccPath = $IsccCmd.Source
            } else {
                $candidates = @(
                    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
                    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
                    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
                )
                foreach ($cand in $candidates) {
                    if ($cand -and (Test-Path $cand)) {
                        $IsccPath = $cand
                        break
                    }
                }
            }

            if ($null -ne $IsccPath) {
                Invoke-Checked $IsccPath @(
                    "/DEdition=$CurrentEdition",
                    "/DAppVersion=$Version",
                    "/DSourceDir=$DistAppDir",
                    "/DOutputDir=$ReleaseDir",
                    "/DVariant=$VariantTag",
                    (Join-Path $ScriptDir "installer.iss")
                )
                $SetupPath = Join-Path $ReleaseDir "${AppName}-${Version}-win64-${VariantTag}-setup.exe"
                Write-Host "Created: $SetupPath" -ForegroundColor Cyan
                $AllArtifacts += $SetupPath
            } else {
                Write-Warning "Inno Setup 6 (ISCC.exe) not found. Skipping setup installer."
            }
        } else {
            Write-Host "`n[6/6] Skipping Inno Setup installer (-SkipInstaller)." -ForegroundColor DarkGray
        }
    }

    # Generate SHA256SUMS.txt
    if ($AllArtifacts.Count -gt 0) {
        $SumFile = Join-Path $ReleaseDir "SHA256SUMS.txt"
        $lines = foreach ($item in $AllArtifacts) {
            if (Test-Path $item) {
                $hash = (Get-FileHash -Algorithm SHA256 $item).Hash.ToLowerInvariant()
                "$hash  $(Split-Path -Leaf $item)"
            }
        }
        [System.IO.File]::WriteAllText($SumFile, (($lines -join "`n") + "`n"), $Utf8NoBom)
        Write-Host "`nChecksums written to: $SumFile" -ForegroundColor Green
        Get-Content $SumFile
    }

    Write-Host "`n=== Windows Build Completed Successfully ===" -ForegroundColor Cyan
}
finally {
    Pop-Location
}
