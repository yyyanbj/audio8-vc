<#
.SYNOPSIS
  End-to-end Windows environment verification for Audio8-Speech, Audio8-RVC, and Audio8-VC.

.DESCRIPTION
  Runs comprehensive pre-release verification against built Windows CPU release artifacts on
  both Windows 10 baseline (`windows-2022`) and Windows 11 24H2 baseline (`windows-2025`):
    - `speech` / `full`: Audio8-0.1B ONNX INT8 + SenseVoice ASR + Silero VAD, TTS/WAV/ASR->TTS,
      real headless Microsoft Edge/Chromium fake-mic `/ws/vc`, upgrade/uninstall, portable MOTW.
    - `rvc`: Pure-ONNX RVC v2 base models (ContentVec-768 + FCPE), strict zero-sherpa/zero-tokenizers
      bundle isolation, GUI `--smoke-test`, live server HTTP/API, headless browser UI check,
      upgrade/uninstall, and portable MOTW unblock.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$ArtifactDir,
    [Parameter(Mandatory = $true)][string]$ModelsCacheDir,
    [ValidateSet("speech", "rvc", "full")]
    [string]$Edition = "speech",
    [string]$Provider = "cpu",
    [string]$OrtVersion = "1.24.4",
    [string]$WorkRoot = "",
    [string]$LogDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
Push-Location $RepoRoot

$EdMeta = switch ($Edition) {
    "speech" {
        @{
            AppName      = "Audio8-Speech"
            CliName      = "a8speech"
            IconBase     = "audio8_speech"
            StaticSuffix = "_speech"
        }
    }
    "rvc" {
        @{
            AppName      = "Audio8-RVC"
            CliName      = "a8rvc"
            IconBase     = "audio8_rvc"
            StaticSuffix = "_rvc"
        }
    }
    default {
        @{
            AppName      = "Audio8-VC"
            CliName      = "a8vc"
            IconBase     = "audio8_vc"
            StaticSuffix = ""
        }
    }
}

$AppName = $EdMeta.AppName
$CliName = $EdMeta.CliName
$IconBase = $EdMeta.IconBase
$StaticSuffix = $EdMeta.StaticSuffix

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

function Assert-BundledLayout {
    param([Parameter(Mandatory = $true)][string]$AppDir)

    $guiExe = Join-Path $AppDir "$AppName.exe"
    $cliExe = Join-Path $AppDir "$CliName.exe"
    foreach ($p in @($guiExe, $cliExe)) {
        if (-not (Test-Path $p)) {
            throw "Missing expected executable: $p"
        }
    }

    $guiInfo = Get-Item $guiExe
    if ($guiInfo.Length -lt 100000) {
        throw "$AppName.exe appears unexpectedly small ($($guiInfo.Length) bytes)"
    }
    $header = [System.IO.File]::ReadAllBytes($guiExe)[0..1]
    if ($header[0] -ne 0x4D -or $header[1] -ne 0x5A) {
        throw "$AppName.exe does not have a valid PE MZ header"
    }

    # Verify brand icon assets for this edition
    $requiredAssets = @(
        "_internal\assets\${IconBase}.ico",
        "_internal\assets\${IconBase}.png",
        "_internal\assets\${IconBase}.svg",
        "_internal\a8vc\server\static\favicon${StaticSuffix}.ico",
        "_internal\a8vc\server\static\icon${StaticSuffix}.png",
        "_internal\a8vc\server\static\icon${StaticSuffix}.svg"
    )
    foreach ($rel in $requiredAssets) {
        $full = Join-Path $AppDir $rel
        if (-not (Test-Path $full) -or (Get-Item $full).Length -le 0) {
            throw "Missing or empty bundled icon asset: $full"
        }
    }

    if ($Edition -eq "rvc") {
        foreach ($forbidden in @("_internal\sherpa_onnx", "_internal\tokenizers", "_internal\a8vc\voices\builtins")) {
            if (Test-Path (Join-Path $AppDir $forbidden)) {
                throw "Audio8-RVC bundle must NOT contain $forbidden"
            }
        }
    }

    # Verify onnxruntime.dll unification (every bundled copy must have identical SHA-256)
    $ortDlls = @(Get-ChildItem -Path $AppDir -Recurse -Filter "onnxruntime.dll" -File)
    if ($ortDlls.Count -eq 0) {
        throw "No onnxruntime.dll found inside $AppDir"
    }
    $hashes = @($ortDlls | ForEach-Object { (Get-FileHash -Algorithm SHA256 $_.FullName).Hash } | Select-Object -Unique)
    if ($hashes.Count -ne 1) {
        $detail = ($ortDlls | ForEach-Object { "$($_.FullName) [$( (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.Substring(0, 12) )]" }) -join "; "
        throw "Conflicting onnxruntime.dll copies detected in bundle: $detail"
    }
    Write-Host "  Verified $AppName executables, 6 edition icon assets, and unified onnxruntime.dll ($($ortDlls.Count) file(s), sha256=$($hashes[0].Substring(0, 12))...)" -ForegroundColor Cyan
}

function Invoke-DesktopGuiSmokeTest {
    param(
        [Parameter(Mandatory = $true)][string]$GuiExe,
        [Parameter(Mandatory = $true)][string]$ReportPath,
        [string]$DataDir = "",
        [int]$ExpectedMinUnblocked = 0
    )

    if (-not (Test-Path $GuiExe)) {
        throw "Expected GUI executable missing: $GuiExe"
    }
    if (Test-Path $ReportPath) {
        Remove-Item -Force $ReportPath
    }

    $prevDataDir = $env:A8VC_DATA_DIR
    $prevNoDialog = $env:A8VC_NO_DIALOG
    try {
        if ($DataDir) {
            $env:A8VC_DATA_DIR = $DataDir
        } else {
            Remove-Item Env:A8VC_DATA_DIR -ErrorAction SilentlyContinue
        }
        $env:A8VC_NO_DIALOG = "1"

        $proc = Start-Process -FilePath $GuiExe -ArgumentList @(
            "--smoke-test",
            "--smoke-timeout", "60",
            "--smoke-report", "`"$ReportPath`""
        ) -PassThru
        $null = $proc.Handle
        if (-not $proc.WaitForExit(90000)) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            throw "$AppName.exe --smoke-test timed out after 90s ($GuiExe)"
        }
        $proc.WaitForExit()
        if (-not (Test-Path $ReportPath)) {
            throw "$AppName.exe --smoke-test exited with code $($proc.ExitCode) without creating $ReportPath"
        }
        $raw = Get-Content -Raw $ReportPath
        Write-Host "  GUI smoke report ($GuiExe): $raw" -ForegroundColor Cyan
        $rep = $raw | ConvertFrom-Json
        if ($proc.ExitCode -ne 0 -or -not $rep.ok -or -not $rep.shown -or -not $rep.loaded -or -not $rep.icon_ok) {
            if ($rep.log_file -and (Test-Path $rep.log_file)) {
                Write-Host "  --- Tail of a8vc-desktop.log ---" -ForegroundColor Yellow
                Get-Content -Tail 60 $rep.log_file
            }
            throw "$AppName.exe GUI smoke test failed (exit=$($proc.ExitCode), error=$($rep.error))"
        }
        if ($ExpectedMinUnblocked -gt 0 -and ([int]$rep.unblocked_dlls -lt $ExpectedMinUnblocked)) {
            throw "Expected $AppName.exe to unblock >= $ExpectedMinUnblocked MOTW DLLs, got $($rep.unblocked_dlls)"
        }
        Write-Host "  Verified $AppName.exe native window launched & loaded UI (edition=$($rep.edition), renderer=$($rep.renderer), unblocked_dlls=$($rep.unblocked_dlls))." -ForegroundColor Cyan
    }
    finally {
        if ($null -ne $prevDataDir) {
            $env:A8VC_DATA_DIR = $prevDataDir
        } else {
            Remove-Item Env:A8VC_DATA_DIR -ErrorAction SilentlyContinue
        }
        if ($null -ne $prevNoDialog) {
            $env:A8VC_NO_DIALOG = $prevNoDialog
        } else {
            Remove-Item Env:A8VC_NO_DIALOG -ErrorAction SilentlyContinue
        }
    }
}

function New-SafeJunction {
    param(
        [Parameter(Mandatory = $true)][string]$LinkPath,
        [Parameter(Mandatory = $true)][string]$TargetPath
    )
    if (Test-Path $LinkPath) {
        [System.IO.Directory]::Delete($LinkPath)
    }
    $parent = Split-Path -Parent $LinkPath
    if (-not (Test-Path $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    New-Item -ItemType Junction -Path $LinkPath -Target $TargetPath | Out-Null
}

function Remove-SafeJunction {
    param([string]$LinkPath)
    if ($LinkPath -and (Test-Path $LinkPath)) {
        try {
            [System.IO.Directory]::Delete($LinkPath)
        } catch {
            Write-Warning "Could not remove junction ${LinkPath}: $_"
        }
    }
}

$JunctionsToClean = New-Object System.Collections.Generic.List[string]
$CreatedWorkRoot = $false
$CurrentStep = "Init"

try {
    $osCaption = (Get-CimInstance Win32_OperatingSystem).Caption
    $osVersion = [System.Environment]::OSVersion.VersionString
    Write-Host "=== $AppName ($Edition) Windows E2E Matrix Verification ===" -ForegroundColor Cyan
    Write-Host "OS          : $osCaption ($osVersion)"
    Write-Host "CPU Cores   : $([System.Environment]::ProcessorCount)"
    Write-Host "ArtifactDir : $ArtifactDir"
    Write-Host "ModelsCache : $ModelsCacheDir"
    Write-Host "Provider    : $Provider (ORT $OrtVersion)"

    $ResolvedArtifacts = (Resolve-Path $ArtifactDir).Path
    $SetupExe = Get-ChildItem -Path $ResolvedArtifacts -Recurse -Filter "${AppName}-*-win64-$Provider-setup.exe" -File | Select-Object -First 1
    $PortableZip = Get-ChildItem -Path $ResolvedArtifacts -Recurse -Filter "${AppName}-*-win64-$Provider-portable.zip" -File | Select-Object -First 1
    if (-not $SetupExe) {
        throw "Expected Inno Setup installer (${AppName}-*-win64-$Provider-setup.exe) not found under $ResolvedArtifacts"
    }
    if (-not $PortableZip) {
        throw "Expected Portable ZIP (${AppName}-*-win64-$Provider-portable.zip) not found under $ResolvedArtifacts"
    }
    Write-Host "Setup EXE   : $($SetupExe.FullName)"
    Write-Host "Portable ZIP: $($PortableZip.FullName)"

    if ([string]::IsNullOrWhiteSpace($WorkRoot)) {
        $baseTemp = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [System.IO.Path]::GetTempPath() }
        $WorkRoot = Join-Path $baseTemp ("a8vc_e2e_${Edition}_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
        $CreatedWorkRoot = $true
    }
    New-Item -ItemType Directory -Force -Path $WorkRoot | Out-Null
    New-Item -ItemType Directory -Force -Path $ModelsCacheDir | Out-Null
    $ResolvedModelsCache = (Resolve-Path $ModelsCacheDir).Path

    # 1. Ensure edition-specific real models exist in cache
    $CurrentStep = "Step 1/4: Models Cache ($Edition)"
    if ($Edition -eq "rvc") {
        $cvFile = Join-Path $ResolvedModelsCache "rvc\contentvec_768l12_q8.onnx"
        $fcpeFile = Join-Path $ResolvedModelsCache "rvc\fcpe.onnx"
        if (-not ((Test-Path $cvFile) -and (Test-Path $fcpeFile))) {
            Write-Host "`n[Step 1/4] Downloading RVC base models into cache ($ResolvedModelsCache)..." -ForegroundColor Green
            Invoke-Checked "uv" @(
                "run", "python", "scripts\download_models.py",
                "--rvc",
                "--models-root", $ResolvedModelsCache
            )
        } else {
            Write-Host "`n[Step 1/4] Reusing cached RVC base models from $ResolvedModelsCache" -ForegroundColor Green
        }
    } else {
        $a8Manifest = Join-Path $ResolvedModelsCache "audio8-tts-0.1b-onnx-int8\runtime_manifest.json"
        $regEncoder = Join-Path $ResolvedModelsCache "audio8-tts-0.1b-onnx-int8\registration\codec_encoder_fp16.onnx"
        $vadFile = Join-Path $ResolvedModelsCache "vad\silero_vad.onnx"
        $asrDir = Join-Path $ResolvedModelsCache "asr"
        $hasAsr = (
            (Test-Path $asrDir) `
            -and (@(Get-ChildItem -Path $asrDir -Recurse -Filter "tokens.txt" -File).Count -gt 0) `
            -and (@(Get-ChildItem -Path $asrDir -Recurse -Filter "*.onnx" -File).Count -gt 0)
        )
        if (-not ((Test-Path $a8Manifest) -and (Test-Path $regEncoder) -and (Test-Path $vadFile) -and $hasAsr)) {
            Write-Host "`n[Step 1/4] Downloading Speech models into cache ($ResolvedModelsCache)..." -ForegroundColor Green
            Invoke-Checked "uv" @(
                "run", "python", "scripts\download_models.py",
                "--audio8-onnx", "--asr-sensevoice", "--silero-vad",
                "--models-root", $ResolvedModelsCache
            )
        } else {
            Write-Host "`n[Step 1/4] Reusing cached Speech models from $ResolvedModelsCache" -ForegroundColor Green
        }
    }

    # 2. Inno Setup Installer silent install + full real-model & headless browser E2E
    $CurrentStep = "Step 2/4: Installer E2E ($Edition)"
    Write-Host "`n[Step 2/4] Verifying Inno Setup Installer ($($SetupExe.Name))..." -ForegroundColor Green
    $InstallDir = Join-Path $WorkRoot "installed_app"
    $InstallDataDir = Join-Path $WorkRoot "installed_data"
    New-Item -ItemType Directory -Force -Path $InstallDataDir | Out-Null

    $proc = Start-Process -FilePath $SetupExe.FullName -ArgumentList @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CURRENTUSER",
        "/DIR=$InstallDir"
    ) -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Silent installer exited with code $($proc.ExitCode)"
    }
    Assert-BundledLayout -AppDir $InstallDir

    $InstallModelsJunction = Join-Path $InstallDataDir "models"
    New-SafeJunction -LinkPath $InstallModelsJunction -TargetPath $ResolvedModelsCache
    $JunctionsToClean.Add($InstallModelsJunction)

    $InstalledCli = Join-Path $InstallDir "$CliName.exe"
    $InstalledGui = Join-Path $InstallDir "$AppName.exe"
    Invoke-DesktopGuiSmokeTest `
        -GuiExe $InstalledGui `
        -ReportPath (Join-Path $WorkRoot "installed_gui_smoke.json") `
        -DataDir $InstallDataDir

    Invoke-Checked "uv" @(
        "run", "python", "scripts\e2e_verify.py",
        "--cli", $InstalledCli,
        "--edition", $Edition,
        "--data-dir", $InstallDataDir,
        "--expected-provider", $Provider,
        "--expected-ort-version", $OrtVersion,
        "--work-dir", (Join-Path $WorkRoot "work_installed")
    )

    # 3. Verify in-place upgrade ([InstallDelete] cleans _internal) & silent uninstall
    $CurrentStep = "Step 3/4: Upgrade & Uninstall ($Edition)"
    Write-Host "`n[Step 3/4] Verifying in-place upgrade ([InstallDelete]) and silent uninstall..." -ForegroundColor Green
    $StaleSentinel = Join-Path $InstallDir "_internal\__stale_upgrade_sentinel__.dll"
    [System.IO.File]::WriteAllText($StaleSentinel, "stale-dll-placeholder")
    $reinstallProc = Start-Process -FilePath $SetupExe.FullName -ArgumentList @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CURRENTUSER",
        "/DIR=$InstallDir"
    ) -Wait -PassThru
    if ($reinstallProc.ExitCode -ne 0) {
        throw "In-place reinstall exited with code $($reinstallProc.ExitCode)"
    }
    if (Test-Path $StaleSentinel) {
        throw "In-place upgrade failed to clean _internal via [InstallDelete]: $StaleSentinel still exists"
    }
    Write-Host "  Verified [InstallDelete] removed stale _internal file during in-place upgrade." -ForegroundColor Cyan
    Invoke-Checked $InstalledCli @("self-check")

    $Uninstaller = Join-Path $InstallDir "unins000.exe"
    if (-not (Test-Path $Uninstaller)) {
        throw "Expected uninstaller missing: $Uninstaller"
    }
    $uninstProc = Start-Process -FilePath $Uninstaller -ArgumentList @("/VERYSILENT", "/NORESTART") -Wait -PassThru
    if ($uninstProc.ExitCode -ne 0) {
        throw "Silent uninstaller exited with code $($uninstProc.ExitCode)"
    }
    Start-Sleep -Seconds 2
    if (Test-Path (Join-Path $InstallDir "$AppName.exe")) {
        throw "$AppName.exe still present after silent uninstall under $InstallDir"
    }
    Write-Host "  Verified silent uninstallation cleanly removed installed binaries." -ForegroundColor Cyan

    # 4. Portable ZIP isolated mode + real-model & headless browser E2E
    $CurrentStep = "Step 4/4: Portable ZIP E2E ($Edition)"
    Write-Host "`n[Step 4/4] Verifying Portable ZIP ($($PortableZip.Name))..." -ForegroundColor Green
    $PortableExtract = Join-Path $WorkRoot "portable_extract"
    Expand-Archive -Path $PortableZip.FullName -DestinationPath $PortableExtract -Force

    $PortableCliItem = Get-ChildItem -Path $PortableExtract -Recurse -Filter "$CliName.exe" -File | Select-Object -First 1
    if (-not $PortableCliItem) {
        throw "Extracted portable ZIP missing $CliName.exe under $PortableExtract"
    }
    $PortableDir = $PortableCliItem.DirectoryName
    if (-not (Test-Path (Join-Path $PortableDir "portable.flag"))) {
        throw "Extracted portable ZIP missing portable.flag under $PortableDir"
    }
    Assert-BundledLayout -AppDir $PortableDir

    $PortableModelsJunction = Join-Path $PortableDir "data\models"
    New-SafeJunction -LinkPath $PortableModelsJunction -TargetPath $ResolvedModelsCache
    $JunctionsToClean.Add($PortableModelsJunction)

    # Simulate Windows Explorer Mark-of-the-Web (Zone.Identifier ADS) on downloaded Portable ZIP DLLs
    $MotwNames = @(
        "Python.Runtime.dll",
        "Microsoft.Web.WebView2.Core.dll",
        "Microsoft.Web.WebView2.WinForms.dll"
    )
    $MotwTargets = @(
        Get-ChildItem -Path (Join-Path $PortableDir "_internal") -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object { $MotwNames -contains $_.Name }
    )
    $MotwApplied = 0
    foreach ($dllItem in $MotwTargets) {
        Set-Content -Path $dllItem.FullName -Stream "Zone.Identifier" -Value "[ZoneTransfer]`r`nZoneId=3`r`n" -Encoding Ascii
        $MotwApplied += 1
    }
    if ($MotwApplied -lt 3) {
        throw "Expected >= 3 managed DLLs ($($MotwNames -join ', ')) for MOTW Zone.Identifier verification, found $MotwApplied"
    }
    Write-Host "  Attached Mark-of-the-Web (Zone.Identifier ZoneId=3) to $MotwApplied portable DLLs." -ForegroundColor Yellow

    Invoke-DesktopGuiSmokeTest `
        -GuiExe (Join-Path $PortableDir "$AppName.exe") `
        -ReportPath (Join-Path $WorkRoot "portable_gui_smoke.json") `
        -ExpectedMinUnblocked $MotwApplied

    Invoke-Checked "uv" @(
        "run", "python", "scripts\e2e_verify.py",
        "--cli", $PortableCliItem.FullName,
        "--edition", $Edition,
        "--portable",
        "--expected-provider", $Provider,
        "--expected-ort-version", $OrtVersion,
        "--skip-cli-synth",
        "--work-dir", (Join-Path $WorkRoot "work_portable")
    )

    if ($Edition -ne "rvc") {
        $PortableVoices = @(Get-ChildItem -Path (Join-Path $PortableDir "data\voices") -Filter "*.a8voice" -File -ErrorAction SilentlyContinue)
        if ($PortableVoices.Count -lt 15) {
            throw "Expected >= 15 auto-seeded .a8voice packs inside portable .\data\voices, got $($PortableVoices.Count)"
        }
        Write-Host "  Verified portable mode isolated data in .\data\voices ($($PortableVoices.Count) .a8voice files)." -ForegroundColor Cyan
    } else {
        Write-Host "  Verified Audio8-RVC portable mode isolated data under .\data." -ForegroundColor Cyan
    }

    Write-Host "`n=== $AppName ($Edition) Windows E2E Matrix Verification PASSED ($osCaption) ===" -ForegroundColor Green
}
catch {
    $errMsg = $_.Exception.Message
    if (-not [string]::IsNullOrWhiteSpace($LogDir) -and $WorkRoot -and (Test-Path $WorkRoot)) {
        try {
            New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
            $logPatterns = @("*.json", "*.log", "e2e_failure.txt")
            foreach ($pat in $logPatterns) {
                Get-ChildItem -Path $WorkRoot -Recurse -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
                    $rel = $_.FullName.Substring($WorkRoot.Length).TrimStart('\', '/') -replace '[\\/]+', '__'
                    Copy-Item -Path $_.FullName -Destination (Join-Path $LogDir $rel) -Force -ErrorAction SilentlyContinue
                }
            }
            [System.IO.File]::WriteAllText(
                (Join-Path $LogDir "verify_error.txt"),
                "Edition: $Edition`nStep: $CurrentStep`nError: $errMsg`n",
                (New-Object System.Text.UTF8Encoding($false))
            )
        } catch {
            Write-Warning "Failed to collect E2E diagnostics into ${LogDir}: $_"
        }
    }
    if ($env:GITHUB_ACTIONS -eq "true") {
        $oneLine = ($errMsg -replace "[\r\n]+", " ").Trim()
        if ($oneLine.Length -gt 800) { $oneLine = $oneLine.Substring(0, 800) }
        Write-Host "::error title=Windows E2E Matrix Failed ($Edition - $CurrentStep)::$oneLine"
    }
    throw
}
finally {
    foreach ($j in $JunctionsToClean) {
        Remove-SafeJunction -LinkPath $j
    }
    if ($CreatedWorkRoot -and $WorkRoot -and (Test-Path $WorkRoot)) {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $WorkRoot
    }
    Pop-Location
}
