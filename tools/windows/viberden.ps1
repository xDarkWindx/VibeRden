# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

<#
.SYNOPSIS
    Windows helper for VibeRden: doctor, update, check, controlled build, replay, GUI launch, and Phase 0 GPU gate.

.DESCRIPTION
    Single entry point for the local Windows workflow. Automatically resolves the repository root
    relative to this script (no local config file required) and writes all logs, binaries, and
    temporary traces outside the git repository under $env:LOCALAPPDATA\VibeRden\runs (or -OutDir).

    Actions:
      menu    (default) interactive menu for daily Windows tasks
      doctor  inspect git state, rustc/cargo, rustup targets, Vulkan SDK, and detected Vulkan GPUs
      status  alias for doctor
      update  git fetch + fast-forward pull from origin/<Branch> (refuses dirty trees)
      check   run `cargo xtask check` (optional -Gpu, -WindowsOnly, -Mutants)
      build   run controlled `cargo xtask build-cli` (--release by default, or -DebugBuild) + `build-info`
      gui     build `viberden-cli` + `viberden-gui` (--release by default, or -DebugBuild; optional -Update) and launch GUI
      release build the GUI and the CLI and copy everything they need to run (programs, CPU libraries,
              themes, game profiles, license) to -ReleaseDir (default: VibeRden-release beside the repository); player data
              there is never touched
      play    launch GUI immediately if binaries match HEAD (skipping rebuild), else build & launch
      checkout fetch origin, choose branch/tag/hash (-Ref or interactive), build & launch GUI
      replay  run headless `viberden-cli replay` (synthetic or -Trace) with validation and round-trip
      run     run `viberden-cli` with composable profiles (`viberden.profiles.psd1`) and external log capture
      perf    record a Windows CPU profile of a game and report hot functions and thread waits; keeps the
              last -Keep recordings. With -Game it starts and closes the emulator, without it, it records
              the viberden-cli already running (a game opened by the GUI)
      gate    full Phase 0 Windows GPU validation (doctor + xtask check + release build + bilinear/nearest
              replays with validation & round-trip), generating a copy-pasteable report.txt
      runs    list recent run directories (or open the runs folder with -Open)

.EXAMPLE
    .\tools\windows\viberden.ps1
    .\tools\windows\viberden.ps1 doctor
    .\tools\windows\viberden.ps1 update
    .\tools\windows\viberden.ps1 check
    .\tools\windows\viberden.ps1 check -Gpu nvidia
    .\tools\windows\viberden.ps1 gate
    .\tools\windows\viberden.ps1 gate -Gpu both
    .\tools\windows\viberden.ps1 replay -Filter nearest -Frames 3
    .\tools\windows\viberden.ps1 replay -Trace C:\traces\sample.vrtrace
    .\tools\windows\viberden.ps1 run -Profile base,guestdbg -Game C:\games\demo.nro
    .\tools\windows\viberden.ps1 run -Profile play,resident -Game C:\games\demo.nro
    .\tools\windows\viberden.ps1 perf -Game C:\games\demo.nsp -Keys C:\keys\prod.keys -Seconds 40
    .\tools\windows\viberden.ps1 perf -DelaySeconds 5
    .\tools\windows\viberden.ps1 build -DebugBuild
    .\tools\windows\viberden.ps1 gui
    .\tools\windows\viberden.ps1 gui -Update
    .\tools\windows\viberden.ps1 release -ReleaseDir D:\Emulators\VibeRden
    .\tools\windows\viberden.ps1 play
    .\tools\windows\viberden.ps1 play -Residency resident
    .\tools\windows\viberden.ps1 checkout -Ref work/w30-perf-lote3b
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Position = 0)]
    [ValidateSet('menu', 'doctor', 'status', 'update', 'check', 'build', 'gui', 'release', 'play', 'checkout', 'replay', 'run', 'perf', 'gate', 'runs')]
    [string]$Action = 'menu',

    [string]$Gpu = 'default',

    [ValidateSet('bilinear', 'nearest')]
    [string]$Filter = 'bilinear',

    [int]$Frames = 3,
    [int]$Width = 64,
    [int]$Height = 64,
    [int]$RecordFrom = 2,

    [string]$Trace = '',
    [string]$Policy = '',
    [ValidateSet('', 'exact', 'fast')]
    [string]$PerfPreset = '',
    [ValidateSet('', 'interp', 'dynarmic', 'dynarmic-base', 'dynarmic-fast', 'verify-base')]
    [string]$Cpu = '',
    [ValidateSet('exact', 'resident', 'verify')]
    [string]$Residency = 'exact',
    [string]$Profile = 'play',
    [string]$Game = '',
    [string]$SdDir = '',
    [string]$Keys = '',
    [string]$DebugServer = '',
    [string]$CliExe = '',
    [string]$Branch = 'dev',
    [string]$Ref = '',
    [string]$OutDir = '',
    [string]$ReleaseDir = '',

    [ValidateRange(1, 600)]
    [int]$Seconds = 40,
    [ValidateRange(0, 3600)]
    [int]$DelaySeconds = 0,
    [ValidateRange(1, 1000)]
    [int]$Keep = 5,

    [switch]$DebugBuild,
    [switch]$Update,
    [switch]$NoLaunch,
    [switch]$NoValidation,
    [switch]$WindowsOnly,
    [switch]$Mutants,
    [switch]$Open
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:FramesExplicit = $PSBoundParameters.ContainsKey('Frames')
$script:RecordFromExplicit = $PSBoundParameters.ContainsKey('RecordFrom')
$script:ResidencyExplicit = $PSBoundParameters.ContainsKey('Residency')

# ---------------------------------------------------------------------------------------------- paths & helpers

function Resolve-UserPath {
    param([string]$RawPath)
    if (-not $RawPath) { return '' }
    return $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RawPath)
}

function Format-ExplorerPath {
    param([string]$DirPath)
    $trimmed = $DirPath.TrimEnd('\')
    if ($trimmed -match '^[A-Za-z]:$') {
        return ($trimmed + '\')
    }
    return $trimmed
}

function Test-PathInsideDir {
    param(
        [string]$CandidatePath,
        [string]$BaseDir
    )
    $cand = [System.IO.Path]::GetFullPath($CandidatePath).TrimEnd('\') + '\'
    $base = [System.IO.Path]::GetFullPath($BaseDir).TrimEnd('\') + '\'
    return $cand.StartsWith($base, [System.StringComparison]::OrdinalIgnoreCase)
}

function Get-RepoRoot {
    $toolsDir = Split-Path -Parent $PSScriptRoot
    $root = Split-Path -Parent $toolsDir
    if (-not (Test-Path -LiteralPath (Join-Path $root 'Cargo.toml') -PathType Leaf)) {
        throw "Could not find Cargo.toml at expected repo root: $root"
    }
    return ([System.IO.Path]::GetFullPath($root))
}

function Get-RunsRoot {
    param([string]$RepoRoot)
    if ($script:ResolvedOutDir) {
        if ($RepoRoot -and (Test-PathInsideDir -CandidatePath $script:ResolvedOutDir -BaseDir $RepoRoot)) {
            throw ("Refusing -OutDir inside the git repository ({0}); pick an external folder." -f $script:ResolvedOutDir)
        }
        return $script:ResolvedOutDir
    }
    if ($env:LOCALAPPDATA) {
        return (Join-Path $env:LOCALAPPDATA 'VibeRden\runs')
    }
    return (Join-Path ([System.IO.Path]::GetTempPath()) 'VibeRden\runs')
}

function New-RunDir {
    param(
        [string]$Prefix,
        [string]$RepoRoot
    )
    $root = Get-RunsRoot -RepoRoot $RepoRoot
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $dir = Join-Path $root ("{0}-{1}" -f $Prefix, $stamp)
    $suffix = 1
    while (Test-Path -LiteralPath $dir) {
        $dir = Join-Path $root ("{0}-{1}-{2}" -f $Prefix, $stamp, $suffix)
        $suffix++
    }
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    return $dir
}

function Write-Section {
    param([string]$Title)
    Write-Host ''
    Write-Host ("=== {0} ===" -f $Title) -ForegroundColor Cyan
}

function Write-Ok {
    param([string]$Message)
    Write-Host ("[OK]   {0}" -f $Message) -ForegroundColor Green
}

function Write-Warn {
    param([string]$Message)
    Write-Host ("[WARN] {0}" -f $Message) -ForegroundColor Yellow
}

function Write-Fail {
    param([string]$Message)
    Write-Host ("[FAIL] {0}" -f $Message) -ForegroundColor Red
}

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [AllowEmptyCollection()]
        [string[]]$Lines = @()
    )
    $fullPath = Resolve-UserPath -RawPath $Path
    $parent = Split-Path -Parent $fullPath
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($fullPath, $Lines, $enc)
}

function Resolve-GpuTargets {
    param([string]$GpuSpec)
    $trimmed = $GpuSpec.Trim()
    if (-not $trimmed) { $trimmed = 'default' }
    switch ($trimmed.ToLowerInvariant()) {
        'default' { return @([PSCustomObject]@{ Label = 'default'; Pattern = $null }) }
        'nvidia'  { return @([PSCustomObject]@{ Label = 'nvidia';  Pattern = '*nv*' }) }
        'amd'     { return @([PSCustomObject]@{ Label = 'amd';     Pattern = '*amd*' }) }
        'intel'   { return @([PSCustomObject]@{ Label = 'intel';   Pattern = '*igvk*,*intel*' }) }
        'both'    {
            return @(
                [PSCustomObject]@{ Label = 'nvidia'; Pattern = '*nv*' },
                [PSCustomObject]@{ Label = 'amd';    Pattern = '*amd*' }
            )
        }
        default   {
            $safeLabel = ($trimmed -replace '[^A-Za-z0-9_-]', '_').Trim('_')
            if (-not $safeLabel) { $safeLabel = 'custom' }
            return @([PSCustomObject]@{ Label = $safeLabel; Pattern = $trimmed })
        }
    }
}

function Invoke-WithScopedEnv {
    param(
        [hashtable]$Overrides,
        [scriptblock]$Body
    )
    $saved = @{}
    try {
        foreach ($key in $Overrides.Keys) {
            $existing = [System.Environment]::GetEnvironmentVariable($key, 'Process')
            $saved[$key] = $existing
            $nextVal = $Overrides[$key]
            if ($null -eq $nextVal) {
                [System.Environment]::SetEnvironmentVariable($key, $null, 'Process')
            } else {
                [System.Environment]::SetEnvironmentVariable($key, [string]$nextVal, 'Process')
            }
        }
        return (& $Body)
    } finally {
        foreach ($key in $saved.Keys) {
            [System.Environment]::SetEnvironmentVariable($key, $saved[$key], 'Process')
        }
    }
}

function Invoke-Captured {
    param(
        [string]$Exe,
        [string[]]$CmdArgs,
        [string]$WorkingDir,
        [string]$LogFile = '',
        [switch]$Quiet
    )
    # Fail closed if the target executable does not exist or cannot be resolved (never false-green).
    $resolvedExe = $null
    if (Test-Path -LiteralPath $Exe -PathType Leaf) {
        $resolvedExe = [System.IO.Path]::GetFullPath($Exe)
    } else {
        $cmdInfo = Get-Command -Name $Exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -eq $cmdInfo) {
            throw ("Executable not found: {0}" -f $Exe)
        }
        $resolvedExe = $cmdInfo.Source
    }

    $prevEap = $ErrorActionPreference
    $hasNativeEap = Test-Path -Path 'variable:PSNativeCommandUseErrorActionPreference'
    $prevNativeEap = if ($hasNativeEap) { $PSNativeCommandUseErrorActionPreference } else { $null }
    $lines = New-Object System.Collections.Generic.List[string]
    $launchErr = $null
    $code = 1
    Push-Location -LiteralPath $WorkingDir
    try {
        $ErrorActionPreference = 'Continue'
        if ($hasNativeEap) { $PSNativeCommandUseErrorActionPreference = $false }
        $global:LASTEXITCODE = 0
        & $resolvedExe @CmdArgs 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $fqid = $_.FullyQualifiedErrorId
                if ($fqid -notin @('NativeCommandError', 'NativeCommandErrorMessage')) {
                    $launchErr = if ($_.Exception) { $_.Exception.Message } else { "$_" }
                }
                $text = if ($_.Exception) { $_.Exception.Message } else { "$_" }
            } else {
                $text = "$_"
            }
            $lines.Add($text)
            if (-not $Quiet) {
                Write-Host $text
            }
        }
        $code = if ($null -ne $launchErr) {
            1
        } elseif ($null -eq $LASTEXITCODE) {
            1
        } else {
            [int]$LASTEXITCODE
        }
    } finally {
        if ($hasNativeEap) { $PSNativeCommandUseErrorActionPreference = $prevNativeEap }
        $ErrorActionPreference = $prevEap
        Pop-Location
    }
    if ($LogFile) {
        Write-Utf8NoBom -Path $LogFile -Lines @($lines)
    }
    return [PSCustomObject]@{
        ExitCode = $code
        Lines    = @($lines)
        Text     = ($lines -join [Environment]::NewLine)
    }
}

function Test-CommandExists {
    param([string]$Name)
    return ($null -ne (Get-Command -Name $Name -CommandType Application -ErrorAction SilentlyContinue))
}

function Get-GitState {
    param([string]$RepoRoot)
    $branchRes = Invoke-Captured -Exe 'git' -CmdArgs @('rev-parse', '--abbrev-ref', 'HEAD') -WorkingDir $RepoRoot -Quiet
    $shaRes = Invoke-Captured -Exe 'git' -CmdArgs @('rev-parse', '--short=7', 'HEAD') -WorkingDir $RepoRoot -Quiet
    $porcelainRes = Invoke-Captured -Exe 'git' -CmdArgs @('status', '--porcelain') -WorkingDir $RepoRoot -Quiet
    if ($branchRes.ExitCode -ne 0 -or $shaRes.ExitCode -ne 0 -or $porcelainRes.ExitCode -ne 0) {
        throw ("Failed to query git status in {0}" -f $RepoRoot)
    }
    $dirty = ($porcelainRes.Lines.Count -gt 0)
    return [PSCustomObject]@{
        Branch = ($branchRes.Text).Trim()
        Sha    = ($shaRes.Text).Trim()
        Dirty  = $dirty
        DirtyLines = @($porcelainRes.Lines | Where-Object { $_.Trim() })
    }
}

function Get-VulkanSummaryInfo {
    param([string]$RepoRoot)
    if (-not (Test-CommandExists 'vulkaninfo')) {
        return [PSCustomObject]@{
            Installed     = $false
            Available     = $false
            ExitCode      = -1
            Devices       = @()
            HasValidation = $false
        }
    }
    $res = Invoke-Captured -Exe 'vulkaninfo' -CmdArgs @('--summary') -WorkingDir $RepoRoot -Quiet
    $devices = New-Object System.Collections.Generic.List[string]
    $inGpu = $false
    $curName = ''
    $curApi = '?'
    $curDrv = '?'
    $hasVal = $false
    foreach ($line in $res.Lines) {
        if ($line -match 'VK_LAYER_KHRONOS_validation') {
            $hasVal = $true
        }
        if ($line -match '^\s*GPU\d+:\s*$') {
            if ($curName) {
                $devices.Add(("{0} (api={1}, driver={2})" -f $curName, $curApi, $curDrv))
            }
            $inGpu = $true
            $curName = ''
            $curApi = '?'
            $curDrv = '?'
            continue
        }
        if ($inGpu -and $line -match '^[A-Za-z]') {
            if ($curName) {
                $devices.Add(("{0} (api={1}, driver={2})" -f $curName, $curApi, $curDrv))
                $curName = ''
            }
            $inGpu = $false
            continue
        }
        if (-not $inGpu) {
            continue
        }
        if ($line -match '^\s*deviceName\s*=\s*(.+)$') {
            $curName = $Matches[1].Trim()
        } elseif ($line -match '^\s*apiVersion\s*=\s*(.+)$') {
            $curApi = $Matches[1].Trim()
        } elseif ($line -match '^\s*driverInfo\s*=\s*(.+)$') {
            $curDrv = $Matches[1].Trim()
        } elseif ($curDrv -eq '?' -and $line -match '^\s*driverName\s*=\s*(.+)$') {
            $curDrv = $Matches[1].Trim()
        }
    }
    if ($curName) {
        $devices.Add(("{0} (api={1}, driver={2})" -f $curName, $curApi, $curDrv))
    }
    return [PSCustomObject]@{
        Installed     = $true
        Available     = ($res.ExitCode -eq 0)
        ExitCode      = $res.ExitCode
        Devices       = @($devices)
        HasValidation = $hasVal
    }
}

# ---------------------------------------------------------------------------------------------- actions

function Invoke-Doctor {
    param(
        [string]$RepoRoot,
        [switch]$Compact
    )
    $git = Get-GitState -RepoRoot $RepoRoot
    $runsRoot = Get-RunsRoot -RepoRoot $RepoRoot
    $dirtyTag = if ($git.Dirty) { 'DIRTY' } else { 'clean' }

    if ($Compact) {
        Write-Host ("Repo:   {0}  (branch={1}, head={2}, {3})" -f $RepoRoot, $git.Branch, $git.Sha, $dirtyTag) -ForegroundColor Cyan
        Write-Host ("Runs:   {0}" -f $runsRoot)
        if ($env:VK_LOADER_DRIVERS_SELECT) {
            Write-Host ("VK ICD: VK_LOADER_DRIVERS_SELECT={0}" -f $env:VK_LOADER_DRIVERS_SELECT) -ForegroundColor Yellow
        }
        return $git
    }

    Write-Section 'VibeRden Windows Doctor'
    Write-Host ("Repo root : {0}" -f $RepoRoot)
    Write-Host ("Runs root : {0}" -f $runsRoot)
    Write-Host ("Git state : branch={0} head={1} tree={2}" -f $git.Branch, $git.Sha, $dirtyTag)
    if ($git.Dirty) {
        Write-Warn 'Working tree has local changes (benchmark_clean will be false).'
    } else {
        Write-Ok 'Working tree is clean.'
    }

    foreach ($tool in @('git', 'rustc', 'cargo', 'rustup')) {
        if (Test-CommandExists $tool) {
            $ver = Invoke-Captured -Exe $tool -CmdArgs @('--version') -WorkingDir $RepoRoot -Quiet
            $firstLine = ($ver.Lines | Select-Object -First 1)
            if ($ver.ExitCode -eq 0) {
                Write-Ok ("{0}: {1}" -f $tool, $firstLine)
            } else {
                Write-Fail ("{0} failed (exit={1}): {2}" -f $tool, $ver.ExitCode, $firstLine)
            }
        } else {
            Write-Fail ("Missing required tool in PATH: {0}" -f $tool)
        }
    }

    if (Test-CommandExists 'rustup') {
        $targetsRes = Invoke-Captured -Exe 'rustup' -CmdArgs @('target', 'list', '--installed') -WorkingDir $RepoRoot -Quiet
        if ($targetsRes.ExitCode -ne 0) {
            Write-Warn ("rustup target list failed (exit={0})." -f $targetsRes.ExitCode)
        } else {
            $installed = @($targetsRes.Lines | ForEach-Object { $_.Trim() })
            foreach ($reqTarget in @('x86_64-pc-windows-msvc', 'aarch64-linux-android')) {
                if ($installed -contains $reqTarget) {
                    Write-Ok ("rustup target installed: {0}" -f $reqTarget)
                } else {
                    Write-Warn ("rustup target missing: {0}  (run: rustup target add {0})" -f $reqTarget)
                }
            }
        }
    }

    if ($env:VULKAN_SDK) {
        Write-Ok ("VULKAN_SDK={0}" -f $env:VULKAN_SDK)
    } else {
        Write-Warn 'VULKAN_SDK is not set (install LunarG Vulkan SDK if VK_LAYER_KHRONOS_validation is missing).'
    }

    if (Test-CommandExists 'spirv-val') {
        $spv = Invoke-Captured -Exe 'spirv-val' -CmdArgs @('--version') -WorkingDir $RepoRoot -Quiet
        $spvLine = ($spv.Lines | Select-Object -First 1)
        if ($spv.ExitCode -eq 0) {
            Write-Ok ("spirv-val: {0}" -f $spvLine)
        } else {
            Write-Warn ("spirv-val exited {0}: {1}" -f $spv.ExitCode, $spvLine)
        }
    } else {
        Write-Warn 'spirv-val not found in PATH (will be needed when viberden-shader lands in Phase 1/2).'
    }

    $vk = Get-VulkanSummaryInfo -RepoRoot $RepoRoot
    if (-not $vk.Installed) {
        Write-Warn 'vulkaninfo not found in PATH (optional, ships with LunarG Vulkan SDK).'
    } elseif (-not $vk.Available) {
        Write-Fail ("vulkaninfo --summary failed (exit={0}); check Vulkan driver / VK_LOADER_DRIVERS_SELECT." -f $vk.ExitCode)
    } else {
        if ($vk.HasValidation) {
            Write-Ok 'VK_LAYER_KHRONOS_validation detected by vulkaninfo.'
        } else {
            Write-Warn 'VK_LAYER_KHRONOS_validation not reported in vulkaninfo --summary.'
        }
        if ($vk.Devices.Count -eq 0) {
            Write-Warn 'vulkaninfo reported 0 Vulkan devices.'
        } else {
            Write-Host 'Detected Vulkan GPUs:'
            foreach ($dev in $vk.Devices) {
                Write-Host ("  - {0}" -f $dev)
            }
        }
    }

    if ($env:VK_LOADER_DRIVERS_SELECT) {
        Write-Host ("Active VK_LOADER_DRIVERS_SELECT = {0}" -f $env:VK_LOADER_DRIVERS_SELECT) -ForegroundColor Yellow
    } else {
        Write-Host 'Active VK_LOADER_DRIVERS_SELECT = (unset / loader default)'
    }
    if ($env:VIBERDEN_POLICY) {
        Write-Host ("Active VIBERDEN_POLICY          = {0}" -f $env:VIBERDEN_POLICY) -ForegroundColor Yellow
    }
    return $git
}

function Invoke-Update {
    param([string]$RepoRoot)
    Write-Section ("Update ({0})" -f $Branch)
    $git = Get-GitState -RepoRoot $RepoRoot
    if ($git.Dirty) {
        # Name what blocks the update instead of a bare "dirty" verdict.
        $shown = @($git.DirtyLines | Select-Object -First 20)
        Write-Warn ("Local changes ({0}):" -f $git.DirtyLines.Count)
        foreach ($line in $shown) { Write-Host ("  {0}" -f $line) -ForegroundColor Yellow }
        if ($git.DirtyLines.Count -gt $shown.Count) {
            Write-Host ("  ... and {0} more (git status)" -f ($git.DirtyLines.Count - $shown.Count)) -ForegroundColor Yellow
        }
        throw 'Working tree is dirty. Commit, stash, or discard local changes before update.'
    }
    $fetch = Invoke-Captured -Exe 'git' -CmdArgs @('fetch', 'origin', $Branch) -WorkingDir $RepoRoot
    if ($fetch.ExitCode -ne 0) {
        throw ("git fetch origin {0} failed with exit code {1}" -f $Branch, $fetch.ExitCode)
    }
    if ($git.Branch -ne $Branch) {
        $co = Invoke-Captured -Exe 'git' -CmdArgs @('checkout', $Branch) -WorkingDir $RepoRoot
        if ($co.ExitCode -ne 0) {
            throw ("git checkout {0} failed with exit code {1}" -f $Branch, $co.ExitCode)
        }
    }
    $pull = Invoke-Captured -Exe 'git' -CmdArgs @('pull', '--ff-only', 'origin', $Branch) -WorkingDir $RepoRoot
    if ($pull.ExitCode -ne 0) {
        throw ("git pull --ff-only origin {0} failed with exit code {1}" -f $Branch, $pull.ExitCode)
    }
    $after = Get-GitState -RepoRoot $RepoRoot
    Write-Ok ("Updated {0} -> {1}" -f $after.Branch, $after.Sha)
}

function Invoke-CheckSingle {
    param(
        [string]$RepoRoot,
        [pscustomobject]$Target,
        [string]$RunDir
    )
    Write-Section ("cargo xtask check (gpu={0})" -f $Target.Label)
    $argsList = New-Object System.Collections.Generic.List[string]
    $argsList.Add('xtask')
    $argsList.Add('check')
    if ($WindowsOnly) { $argsList.Add('--windows-only') }
    if ($Mutants) { $argsList.Add('--mutants') }

    $envMap = @{}
    if ($null -ne $Target.Pattern) {
        $envMap['VK_LOADER_DRIVERS_SELECT'] = $Target.Pattern
        Write-Host ("VK_LOADER_DRIVERS_SELECT={0}" -f $Target.Pattern) -ForegroundColor DarkGray
    }
    $logPath = Join-Path $RunDir ("check-{0}.log" -f $Target.Label)
    $res = Invoke-WithScopedEnv -Overrides $envMap -Body {
        Invoke-Captured -Exe 'cargo' -CmdArgs @($argsList) -WorkingDir $RepoRoot -LogFile $logPath
    }
    if ($res.ExitCode -ne 0) {
        Write-Fail ("cargo xtask check failed on gpu={0} (exit={1}). Log: {2}" -f $Target.Label, $res.ExitCode, $logPath)
    } else {
        Write-Ok ("cargo xtask check GREEN on gpu={0}. Log: {1}" -f $Target.Label, $logPath)
    }
    return [PSCustomObject]@{
        Gpu      = $Target.Label
        Pattern  = $Target.Pattern
        ExitCode = $res.ExitCode
        LogFile  = $logPath
        Lines    = $res.Lines
    }
}

function Initialize-FfmpegEnv {
    param([string]$RepoRoot)
    if ($env:VIBERDEN_FFMPEG_DIR) {
        return
    }
    # A worktree can live anywhere; the Vibeden cache is next to the main checkout.
    $roots = @($RepoRoot)
    $commonDir = & git -C $RepoRoot rev-parse --path-format=absolute --git-common-dir 2>$null
    if ($LASTEXITCODE -eq 0 -and $commonDir) {
        $roots += Split-Path -Parent $commonDir
    }
    $candidates = foreach ($root in $roots) {
        $parentDir = Split-Path -Parent $root
        # A folder of its own survives a cleanup of the Vibeden cache.
        Join-Path $parentDir 'ffmpeg\9.0.2-av1-1-windows-amd64'
        Join-Path $parentDir 'Vibeden\.cache\cpm\ffmpeg\9.0.2-av1-1-windows-amd64'
        Join-Path $parentDir 'Vibeden-pai\.cache\cpm\ffmpeg\9.0.2-av1-1-windows-amd64'
    }
    foreach ($dir in $candidates) {
        $avcodec = Join-Path (Join-Path $dir 'lib') 'avcodec.lib'
        $header = Join-Path (Join-Path (Join-Path $dir 'include') 'libavcodec') 'avcodec.h'
        if ((Test-Path -LiteralPath $avcodec -PathType Leaf) -and (Test-Path -LiteralPath $header -PathType Leaf)) {
            $env:VIBERDEN_FFMPEG_DIR = $dir
            Write-Ok ("Auto-detected VIBERDEN_FFMPEG_DIR={0}" -f $dir)
            return
        }
    }
}

function Invoke-BuildCli {
    param(
        [string]$RepoRoot,
        [string]$RunDir,
        [switch]$UseDebug
    )
    Initialize-FfmpegEnv -RepoRoot $RepoRoot
    $profileLabel = if ($UseDebug) { 'debug' } else { 'release' }
    Write-Section ("Controlled build: viberden-cli ({0})" -f $profileLabel)
    $binDir = Join-Path $RunDir ("bin-{0}" -f $profileLabel)
    $argsList = New-Object System.Collections.Generic.List[string]
    $argsList.Add('xtask')
    $argsList.Add('build-cli')
    if (-not $UseDebug) {
        $argsList.Add('--release')
    }
    $argsList.Add('--out-dir')
    $argsList.Add($binDir)

    $buildLog = Join-Path $RunDir ("build-{0}.log" -f $profileLabel)
    $res = Invoke-Captured -Exe 'cargo' -CmdArgs @($argsList) -WorkingDir $RepoRoot -LogFile $buildLog
    if ($res.ExitCode -ne 0) {
        throw ("cargo xtask build-cli failed (exit={0}). Log: {1}" -f $res.ExitCode, $buildLog)
    }
    $exePath = Join-Path $binDir 'viberden-cli.exe'
    if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) {
        throw ("Expected controlled binary not found at: {0}" -f $exePath)
    }
    $bi = Invoke-Captured -Exe $exePath -CmdArgs @('build-info') -WorkingDir $RepoRoot
    if ($bi.ExitCode -ne 0) {
        throw ("viberden-cli build-info failed (exit={0})" -f $bi.ExitCode)
    }
    $buildLine = ($bi.Lines | Select-Object -First 1)
    if ($buildLine -notmatch 'binary_confirmed=true') {
        throw ("Controlled build did not confirm binary identity: {0}" -f $buildLine)
    }
    Write-Ok ("Built controlled binary: {0}" -f $exePath)
    return [PSCustomObject]@{
        ExePath   = $exePath
        BuildLine = $buildLine
        LogFile   = $buildLog
    }
}

function Get-CurrentBuildStamp {
    param([string]$RepoRoot)
    $shaRes = Invoke-Captured -Exe 'git' -CmdArgs @('rev-parse', '--short=12', 'HEAD') -WorkingDir $RepoRoot -Quiet
    $sha12 = if ($shaRes.ExitCode -eq 0 -and $shaRes.Lines.Count -gt 0) { $shaRes.Lines[0].Trim() } else { '' }
    $dirtyRes = Invoke-Captured -Exe 'git' -CmdArgs @('status', '--porcelain', '--untracked-files=no') -WorkingDir $RepoRoot -Quiet
    $dirty = ($dirtyRes.ExitCode -eq 0 -and @($dirtyRes.Lines | Where-Object { $_.Trim() }).Count -gt 0)
    $stamp = if ($dirty) { "{0}-dirty" -f $sha12 } else { $sha12 }
    return [PSCustomObject]@{
        Sha12 = $sha12
        Dirty = $dirty
        Stamp = $stamp
    }
}

function Get-GuiRevStampPath {
    param([string]$TargetDir)
    return (Join-Path $TargetDir '.viberden-gui-rev')
}

function Write-GuiRevStamp {
    param(
        [string]$RepoRoot,
        [string]$TargetDir
    )
    $cur = Get-CurrentBuildStamp -RepoRoot $RepoRoot
    if ($cur.Stamp) {
        Write-Utf8NoBom -Path (Get-GuiRevStampPath -TargetDir $TargetDir) -Lines @($cur.Stamp)
    }
}

function Test-GuiBinaryUpToDate {
    param(
        [string]$RepoRoot,
        [switch]$UseDebug
    )
    $profileLabel = if ($UseDebug) { 'debug' } else { 'release' }
    $targetDir = Join-Path (Join-Path $RepoRoot 'target') $profileLabel
    $cliExe = Join-Path $targetDir 'viberden-cli.exe'
    $guiExe = Join-Path $targetDir 'viberden-gui.exe'
    $cur = Get-CurrentBuildStamp -RepoRoot $RepoRoot

    if (-not (Test-Path -LiteralPath $cliExe -PathType Leaf) -or -not (Test-Path -LiteralPath $guiExe -PathType Leaf)) {
        return [PSCustomObject]@{
            UpToDate   = $false
            Reason     = ("missing {0} binaries" -f $profileLabel)
            BuiltStamp = ''
            HeadStamp  = $cur.Stamp
            GuiExe     = $guiExe
            CliExe     = $cliExe
        }
    }
    if ($cur.Dirty) {
        return [PSCustomObject]@{
            UpToDate   = $false
            Reason     = 'working tree has local changes'
            BuiltStamp = ''
            HeadStamp  = $cur.Stamp
            GuiExe     = $guiExe
            CliExe     = $cliExe
        }
    }
    $bi = Invoke-Captured -Exe $cliExe -CmdArgs @('build-info') -WorkingDir $RepoRoot -Quiet
    $builtStamp = ''
    if ($bi.ExitCode -eq 0 -and $bi.Lines.Count -gt 0 -and $bi.Lines[0] -match 'build=([0-9a-f]+(?:-dirty)?)') {
        $builtStamp = $Matches[1]
    }
    if ($builtStamp -ne $cur.Stamp) {
        $shown = if ($builtStamp) { $builtStamp } else { 'unknown' }
        return [PSCustomObject]@{
            UpToDate   = $false
            Reason     = ("cli build={0} != HEAD {1}" -f $shown, $cur.Stamp)
            BuiltStamp = $builtStamp
            HeadStamp  = $cur.Stamp
            GuiExe     = $guiExe
            CliExe     = $cliExe
        }
    }
    $stampFile = Get-GuiRevStampPath -TargetDir $targetDir
    if (Test-Path -LiteralPath $stampFile -PathType Leaf) {
        $guiStamp = ((Get-Content -LiteralPath $stampFile -ErrorAction SilentlyContinue | Select-Object -First 1) + '').Trim()
        if ($guiStamp -ne $cur.Stamp) {
            return [PSCustomObject]@{
                UpToDate   = $false
                Reason     = ("gui stamp={0} != HEAD {1}" -f $guiStamp, $cur.Stamp)
                BuiltStamp = $builtStamp
                HeadStamp  = $cur.Stamp
                GuiExe     = $guiExe
                CliExe     = $cliExe
            }
        }
    } else {
        $cliTime = (Get-Item -LiteralPath $cliExe).LastWriteTimeUtc
        $guiTime = (Get-Item -LiteralPath $guiExe).LastWriteTimeUtc
        if ($guiTime -lt $cliTime.AddMinutes(-5)) {
            return [PSCustomObject]@{
                UpToDate   = $false
                Reason     = 'viberden-gui.exe is older than viberden-cli.exe'
                BuiltStamp = $builtStamp
                HeadStamp  = $cur.Stamp
                GuiExe     = $guiExe
                CliExe     = $cliExe
            }
        }
    }
    return [PSCustomObject]@{
        UpToDate   = $true
        Reason     = 'up to date'
        BuiltStamp = $builtStamp
        HeadStamp  = $cur.Stamp
        GuiExe     = $guiExe
        CliExe     = $cliExe
    }
}

function Merge-PolicySpec {
    param(
        [string]$BasePolicy = '',
        [string]$ResidencyMode = 'exact',
        [switch]$ForceResidency
    )
    $tokens = New-Object System.Collections.Generic.List[string]
    $keys = New-Object System.Collections.Generic.List[string]
    if ($BasePolicy) {
        foreach ($raw in @($BasePolicy.Split(','))) {
            $tok = $raw.Trim()
            if (-not $tok) { continue }
            $eq = $tok.IndexOf('=')
            $k = if ($eq -ge 0) { $tok.Substring(0, $eq).Trim() } else { $tok }
            $idx = $keys.IndexOf($k)
            if ($idx -ge 0) {
                $tokens[$idx] = $tok
            } else {
                $keys.Add($k)
                $tokens.Add($tok)
            }
        }
    }
    if ($ResidencyMode -and ($ForceResidency -or ($ResidencyMode -ne 'exact'))) {
        $resTok = "gpu_residency=$ResidencyMode"
        $idx = $keys.IndexOf('gpu_residency')
        if ($idx -ge 0) {
            $tokens[$idx] = $resTok
        } else {
            $keys.Add('gpu_residency')
            $tokens.Add($resTok)
        }
    }
    return ($tokens -join ',')
}

function Start-GuiProcess {
    param(
        [string]$GuiExe,
        [string]$RepoRoot,
        [string]$PolicySpec = ''
    )
    if ($PolicySpec) {
        Write-Ok ("Launching GUI (VIBERDEN_POLICY={0}): {1} (WorkingDirectory={2})" -f $PolicySpec, $GuiExe, $RepoRoot)
        Invoke-WithScopedEnv -Overrides @{ VIBERDEN_POLICY = $PolicySpec } -Body {
            Start-Process -FilePath $GuiExe -WorkingDirectory $RepoRoot
        }
    } else {
        Write-Ok ("Launching GUI: {0} (WorkingDirectory={1})" -f $GuiExe, $RepoRoot)
        Start-Process -FilePath $GuiExe -WorkingDirectory $RepoRoot
    }
}

function Invoke-Gui {
    param(
        [string]$RepoRoot,
        [switch]$UseDebug,
        [switch]$PullFirst,
        [switch]$SkipLaunch,
        [string]$PolicySpec = ''
    )
    if ($PullFirst) {
        Invoke-Update -RepoRoot $RepoRoot
    }
    Initialize-FfmpegEnv -RepoRoot $RepoRoot
    $profileLabel = if ($UseDebug) { 'debug' } else { 'release' }
    Write-Section ("Build & Launch GUI ({0})" -f $profileLabel)
    $buildArgs = New-Object System.Collections.Generic.List[string]
    $buildArgs.Add('build')
    if (-not $UseDebug) {
        $buildArgs.Add('--release')
    }
    if ($UseDebug) {
        $buildArgs.Add('-p')
        $buildArgs.Add('viberden-cli')
    }
    $buildArgs.Add('-p')
    $buildArgs.Add('viberden-gui')
    $res = Invoke-Captured -Exe 'cargo' -CmdArgs @($buildArgs) -WorkingDir $RepoRoot
    if ($res.ExitCode -ne 0) {
        throw ("cargo build ({0}) for viberden-cli + viberden-gui failed with exit code {1}" -f $profileLabel, $res.ExitCode)
    }
    if (-not $UseDebug) {
        # Keep the confirmed CLI beside the GUI, including portable user data.
        $res = Invoke-Captured -Exe 'cargo' -CmdArgs @('xtask', 'build-cli', '--release', '--target-dir', 'target') -WorkingDir $RepoRoot
        if ($res.ExitCode -ne 0) {
            throw ("Controlled CLI build failed with exit code {0}" -f $res.ExitCode)
        }
    }
    $targetDir = Join-Path (Join-Path $RepoRoot 'target') $profileLabel
    $cliExe = Join-Path $targetDir 'viberden-cli.exe'
    $guiExe = Join-Path $targetDir 'viberden-gui.exe'
    if (-not (Test-Path -LiteralPath $cliExe -PathType Leaf)) {
        throw ("Expected CLI binary not found at: {0}" -f $cliExe)
    }
    if (-not (Test-Path -LiteralPath $guiExe -PathType Leaf)) {
        throw ("Expected GUI binary not found at: {0}" -f $guiExe)
    }
    Write-GuiRevStamp -RepoRoot $RepoRoot -TargetDir $targetDir
    Write-Ok ("Built CLI: {0}" -f $cliExe)
    if (-not $SkipLaunch) {
        if ($PSCmdlet.ShouldProcess($guiExe, ("Launch VibeRden GUI (WorkingDirectory={0})" -f $RepoRoot))) {
            Start-GuiProcess -GuiExe $guiExe -RepoRoot $RepoRoot -PolicySpec $PolicySpec
        }
    }
}

function Invoke-Release {
    param([string]$RepoRoot, [string]$Destination)
    if (-not $Destination) {
        $Destination = Join-Path (Split-Path -Parent $RepoRoot) 'VibeRden-release'
    }
    $runDir = New-RunDir -Prefix 'release' -RepoRoot $RepoRoot
    $cli = Invoke-BuildCli -RepoRoot $RepoRoot -RunDir $runDir
    $res = Invoke-Captured -Exe 'cargo' -CmdArgs @('build', '--release', '--locked', '-p', 'viberden-gui') -WorkingDir $RepoRoot
    if ($res.ExitCode -ne 0) {
        throw ("cargo build for viberden-gui failed with exit code {0}" -f $res.ExitCode)
    }
    $binDir = Split-Path -Parent $cli.ExePath
    $files = @(Get-ChildItem -LiteralPath $binDir -File | Where-Object { $_.Extension -in '.exe', '.dll' } | ForEach-Object FullName)
    $targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $RepoRoot 'target' }
    $files += Join-Path $targetDir 'release\viberden-gui.exe'
    $files += Join-Path $RepoRoot 'LICENSE'
    if (-not $PSCmdlet.ShouldProcess($Destination, 'Publish VibeRden')) { return }
    [void](New-Item -ItemType Directory -Force -Path $Destination)
    foreach ($file in $files) {
        Copy-Item -LiteralPath $file -Destination $Destination -Force
    }
    foreach ($folder in 'themes', 'profiles') {
        Copy-Item -LiteralPath (Join-Path $RepoRoot "dist\$folder") -Destination $Destination -Recurse -Force
    }
    Write-Ok ("Published {0} files, the themes and the game profiles to {1}" -f $files.Count, $Destination)
}

function Invoke-Play {
    param(
        [string]$RepoRoot,
        [switch]$UseDebug,
        [string]$PolicySpec = ''
    )
    $check = Test-GuiBinaryUpToDate -RepoRoot $RepoRoot -UseDebug:$UseDebug
    if ($check.UpToDate) {
        Write-Section 'Play (Current Binary)'
        Write-Ok ("Binaries up to date ({0}); launching GUI without rebuilding." -f $check.HeadStamp)
        if ($PSCmdlet.ShouldProcess($check.GuiExe, ("Launch VibeRden GUI (WorkingDirectory={0})" -f $RepoRoot))) {
            Start-GuiProcess -GuiExe $check.GuiExe -RepoRoot $RepoRoot -PolicySpec $PolicySpec
        }
    } else {
        Write-Warn ("Rebuilding GUI ({0})..." -f $check.Reason)
        Invoke-Gui -RepoRoot $RepoRoot -UseDebug:$UseDebug -PolicySpec $PolicySpec
    }
}

function Invoke-CheckoutBuild {
    param(
        [string]$RepoRoot,
        [string]$RefSpec,
        [switch]$UseDebug,
        [switch]$SkipLaunch,
        [string]$PolicySpec = ''
    )
    Write-Section 'Checkout & Build'
    $dirtyRes = Invoke-Captured -Exe 'git' -CmdArgs @('status', '--porcelain', '--untracked-files=no') -WorkingDir $RepoRoot -Quiet
    if ($dirtyRes.ExitCode -eq 0 -and @($dirtyRes.Lines | Where-Object { $_.Trim() }).Count -gt 0) {
        throw 'Working tree has tracked local changes; commit, stash, or discard them before checkout.'
    }
    $fetch = Invoke-Captured -Exe 'git' -CmdArgs @('fetch', 'origin', '--prune') -WorkingDir $RepoRoot
    if ($fetch.ExitCode -ne 0) {
        throw ("git fetch origin --prune failed with exit code {0}" -f $fetch.ExitCode)
    }
    $chosen = if ($null -ne $RefSpec) { $RefSpec.Trim() } else { '' }
    if (-not $chosen) {
        $refsRes = Invoke-Captured -Exe 'git' -CmdArgs @(
            'for-each-ref', '--sort=-committerdate',
            '--format=  %(refname:short)  (%(objectname:short) %(subject))',
            'refs/remotes/origin'
        ) -WorkingDir $RepoRoot -Quiet
        if ($refsRes.ExitCode -eq 0 -and $refsRes.Lines.Count -gt 0) {
            Write-Host 'Recent remote branches:'
            $refsRes.Lines | Where-Object { $_ -notmatch 'origin/HEAD' } | Select-Object -First 12 | ForEach-Object {
                Write-Host $_
            }
        }
        $raw = Read-Host ("Branch, tag, or commit hash (Enter = origin/{0})" -f $Branch)
        $chosen = if ($null -eq $raw) { '' } else { $raw.Trim() }
    }
    if (-not $chosen) {
        $chosen = ("origin/{0}" -f $Branch)
    }

    if ($chosen -eq $Branch) {
        $co = Invoke-Captured -Exe 'git' -CmdArgs @('checkout', $Branch) -WorkingDir $RepoRoot
        if ($co.ExitCode -ne 0) { throw ("git checkout {0} failed." -f $Branch) }
        $pull = Invoke-Captured -Exe 'git' -CmdArgs @('pull', '--ff-only', 'origin', $Branch) -WorkingDir $RepoRoot
        if ($pull.ExitCode -ne 0) { throw ("git pull --ff-only origin {0} failed." -f $Branch) }
    } else {
        $targetRef = $chosen
        if ($chosen -notmatch '^origin/') {
            $remoteCheck = Invoke-Captured -Exe 'git' -CmdArgs @('rev-parse', '--verify', '--quiet', ("refs/remotes/origin/{0}^{{commit}}" -f $chosen)) -WorkingDir $RepoRoot -Quiet
            if ($remoteCheck.ExitCode -eq 0 -and $remoteCheck.Lines.Count -gt 0 -and $remoteCheck.Lines[0].Trim()) {
                $targetRef = ("origin/{0}" -f $chosen)
            }
        }
        $revRes = Invoke-Captured -Exe 'git' -CmdArgs @('rev-parse', '--verify', '--quiet', ("{0}^{{commit}}" -f $targetRef)) -WorkingDir $RepoRoot -Quiet
        if ($revRes.ExitCode -ne 0 -or $revRes.Lines.Count -eq 0 -or -not $revRes.Lines[0].Trim()) {
            throw ("Ref '{0}' not found after git fetch origin." -f $chosen)
        }
        $resolvedSha = $revRes.Lines[0].Trim()
        $co = Invoke-Captured -Exe 'git' -CmdArgs @('checkout', '--detach', $resolvedSha) -WorkingDir $RepoRoot
        if ($co.ExitCode -ne 0) {
            throw ("git checkout --detach {0} failed." -f $resolvedSha)
        }
    }

    $headInfo = Invoke-Captured -Exe 'git' -CmdArgs @('log', '-1', '--format=%h %s') -WorkingDir $RepoRoot -Quiet
    if ($headInfo.ExitCode -eq 0 -and $headInfo.Lines.Count -gt 0) {
        Write-Ok ("Checked out: {0}" -f $headInfo.Lines[0].Trim())
    }
    $check = Test-GuiBinaryUpToDate -RepoRoot $RepoRoot -UseDebug:$UseDebug
    if ($check.UpToDate) {
        Write-Ok ("Binaries already match {0}; skipping rebuild." -f $check.HeadStamp)
        if (-not $SkipLaunch) {
            if ($PSCmdlet.ShouldProcess($check.GuiExe, ("Launch VibeRden GUI (WorkingDirectory={0})" -f $RepoRoot))) {
                Start-GuiProcess -GuiExe $check.GuiExe -RepoRoot $RepoRoot -PolicySpec $PolicySpec
            }
        }
    } else {
        Invoke-Gui -RepoRoot $RepoRoot -UseDebug:$UseDebug -SkipLaunch:$SkipLaunch -PolicySpec $PolicySpec
    }
}

function Resolve-CliExeForReplay {
    param(
        [string]$RepoRoot,
        [string]$RunDir
    )
    if ($script:ResolvedCliExe) {
        if (-not (Test-Path -LiteralPath $script:ResolvedCliExe -PathType Leaf)) {
            throw ("-CliExe file not found: {0}" -f $script:ResolvedCliExe)
        }
        return $script:ResolvedCliExe
    }
    return (Invoke-BuildCli -RepoRoot $RepoRoot -RunDir $RunDir -UseDebug:$DebugBuild).ExePath
}

function Invoke-ReplaySingle {
    param(
        [string]$RepoRoot,
        [string]$ExePath,
        [pscustomobject]$Target,
        [string]$FilterMode,
        [string]$RunDir,
        [string]$SubLabel
    )
    Write-Section ("Replay (gpu={0}, filter={1})" -f $Target.Label, $FilterMode)
    $subDir = Join-Path $RunDir $SubLabel
    $outSub = Join-Path $subDir 'out'
    $argsList = New-Object System.Collections.Generic.List[string]
    $argsList.Add('replay')

    $effectiveFrames = $Frames
    $effectiveRecordFrom = $RecordFrom
    if ($script:ResolvedTrace) {
        if (-not (Test-Path -LiteralPath $script:ResolvedTrace -PathType Leaf)) {
            throw ("Trace file not found: {0}" -f $script:ResolvedTrace)
        }
        $argsList.Add($script:ResolvedTrace)
        if ($script:FramesExplicit -and $Frames -gt 0) {
            if ($script:RecordFromExplicit -and $RecordFrom -gt 0) {
                throw 'On trace files, -Frames cannot be combined with -RecordFrom (viberden-cli rejects --frames with --record).'
            }
            $effectiveRecordFrom = 0
        } else {
            # Omit default -Frames when replaying a trace file so --record-from works out of the box.
            $effectiveFrames = 0
        }
    } else {
        $argsList.Add('--synthetic-clear-quad')
        $argsList.Add('--width')
        $argsList.Add([string]$Width)
        $argsList.Add('--height')
        $argsList.Add([string]$Height)
        if ($effectiveFrames -gt 0 -and $effectiveRecordFrom -gt $effectiveFrames) {
            if ($script:RecordFromExplicit) {
                throw ("-RecordFrom ({0}) exceeds synthetic -Frames ({1})." -f $effectiveRecordFrom, $effectiveFrames)
            }
            # Adjust default record-from automatically when user requested e.g. -Frames 1.
            $effectiveRecordFrom = 1
        }
    }
    if ($effectiveFrames -gt 0) {
        $argsList.Add('--frames')
        $argsList.Add([string]$effectiveFrames)
    }
    if (-not $NoValidation) {
        $argsList.Add('--validation')
    }
    if ($effectiveRecordFrom -gt 0) {
        $recTrace = Join-Path $subDir 'recorded.vrtrace'
        $argsList.Add('--record')
        $argsList.Add($recTrace)
        $argsList.Add('--record-from')
        $argsList.Add([string]$effectiveRecordFrom)
    }
    $argsList.Add('--out')
    $argsList.Add($outSub)

    $policySpec = ("present_filter={0}" -f $FilterMode)
    if ($Policy) {
        $policySpec = ("{0},{1}" -f $policySpec, $Policy)
    }
    $envMap = @{ 'VIBERDEN_POLICY' = $policySpec }
    if ($null -ne $Target.Pattern) {
        $envMap['VK_LOADER_DRIVERS_SELECT'] = $Target.Pattern
        Write-Host ("VK_LOADER_DRIVERS_SELECT={0}" -f $Target.Pattern) -ForegroundColor DarkGray
    }
    Write-Host ("VIBERDEN_POLICY={0}" -f $policySpec) -ForegroundColor DarkGray

    $logPath = Join-Path $subDir 'replay.log'
    $res = Invoke-WithScopedEnv -Overrides $envMap -Body {
        Invoke-Captured -Exe $ExePath -CmdArgs @($argsList) -WorkingDir $RepoRoot -LogFile $logPath
    }
    $summaryFile = Join-Path $outSub 'summary.txt'
    $summaryLines = if (Test-Path -LiteralPath $summaryFile -PathType Leaf) {
        @(Get-Content -LiteralPath $summaryFile -Encoding UTF8)
    } else {
        @($res.Lines)
    }

    if ($res.ExitCode -ne 0) {
        Write-Fail ("Replay failed (gpu={0}, filter={1}, exit={2}). Log: {3}" -f $Target.Label, $FilterMode, $res.ExitCode, $logPath)
    } else {
        Write-Ok ("Replay passed (gpu={0}, filter={1}). Out: {2}" -f $Target.Label, $FilterMode, $outSub)
    }
    return [PSCustomObject]@{
        Gpu          = $Target.Label
        Filter       = $FilterMode
        ExitCode     = $res.ExitCode
        LogFile      = $logPath
        OutDir       = $outSub
        SummaryLines = $summaryLines
    }
}

function Resolve-RunProfiles {
    param(
        [string]$ProfileSpec,
        [string]$ExtraPolicy = ''
    )
    $profilesPath = Join-Path $PSScriptRoot 'viberden.profiles.psd1'
    if (-not (Test-Path -LiteralPath $profilesPath -PathType Leaf)) {
        throw ("Profile definition file not found: {0}" -f $profilesPath)
    }
    $catalog = Import-PowerShellDataFile -LiteralPath $profilesPath
    $validNames = @($catalog.Keys | Sort-Object)

    $rawNames = @()
    if ($ProfileSpec) {
        $rawNames = @($ProfileSpec.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' })
    }
    if ($rawNames.Count -eq 0) {
        throw ("-Profile cannot be empty. Valid profiles: {0}" -f ($validNames -join ', '))
    }

    $statsTokens = New-Object System.Collections.Generic.List[string]
    $policyTokens = New-Object System.Collections.Generic.List[string]
    $envOverrides = @{}
    $preset = ''

    foreach ($name in $rawNames) {
        if (-not $catalog.ContainsKey($name)) {
            throw ("Unknown run profile '{0}'. Valid profiles: {1}" -f $name, ($validNames -join ', '))
        }
        $entry = $catalog[$name]
        if ($entry.ContainsKey('StatsTokens')) {
            foreach ($tok in @($entry['StatsTokens'])) {
                if ($tok -and -not $statsTokens.Contains($tok)) {
                    $statsTokens.Add([string]$tok)
                }
            }
        }
        if ($entry.ContainsKey('PolicyTokens')) {
            foreach ($tok in @($entry['PolicyTokens'])) {
                if ($tok -and -not $policyTokens.Contains($tok)) {
                    $policyTokens.Add([string]$tok)
                }
            }
        }
        if ($entry.ContainsKey('PerfPreset')) { $preset = [string]$entry['PerfPreset'] }
        if ($entry.ContainsKey('Env')) {
            foreach ($k in $entry['Env'].Keys) {
                $envOverrides[[string]$k] = [string]$entry['Env'][$k]
            }
        }
    }

    if ($ExtraPolicy) {
        foreach ($rawTok in @($ExtraPolicy.Split(','))) {
            $tok = $rawTok.Trim()
            if (-not $tok) { continue }
            $eq = $tok.IndexOf('=')
            $k = if ($eq -ge 0) { $tok.Substring(0, $eq).Trim() } else { $tok }
            $replaced = $false
            for ($i = 0; $i -lt $policyTokens.Count; $i++) {
                $cur = $policyTokens[$i]
                $curEq = $cur.IndexOf('=')
                $curK = if ($curEq -ge 0) { $cur.Substring(0, $curEq).Trim() } else { $cur }
                if ($curK -eq $k) {
                    $policyTokens[$i] = $tok
                    $replaced = $true
                    break
                }
            }
            if (-not $replaced) {
                $policyTokens.Add($tok)
            }
        }
    }

    $hasOff = ($statsTokens.Contains('off') -or $statsTokens.Contains('0'))
    $hasLevel = ($statsTokens.Contains('basic') -or $statsTokens.Contains('1') -or
        $statsTokens.Contains('medium') -or $statsTokens.Contains('2') -or
        $statsTokens.Contains('full') -or $statsTokens.Contains('3'))
    if ($hasOff -and $hasLevel) {
        throw ("Conflicting profiles '{0}': cannot combine 'play' (off) with a periodic stats level (base/medio/full)." -f $ProfileSpec)
    }

    return [PSCustomObject]@{
        Names        = @($rawNames)
        StatsSpec    = ($statsTokens -join ',')
        StatsEnabled = $hasLevel
        PolicySpec   = ($policyTokens -join ',')
        PerfPreset   = $preset
        EnvOverrides = $envOverrides
    }
}

function New-RunEnvironment {
    # Clears every inherited VIBERDEN_* variable, then applies the composed profiles and the GPU selection.
    param($Resolved, $Target)
    $envMap = @{}
    foreach ($entry in [System.Environment]::GetEnvironmentVariables('Process').GetEnumerator()) {
        $key = [string]$entry.Key
        if ($key.StartsWith('VIBERDEN_', [System.StringComparison]::OrdinalIgnoreCase)) {
            $envMap[$key] = $null
        }
    }
    if ($Resolved.StatsSpec) { $envMap['VIBERDEN_STATS'] = $Resolved.StatsSpec }
    if ($Resolved.PolicySpec) { $envMap['VIBERDEN_POLICY'] = $Resolved.PolicySpec }
    foreach ($k in $Resolved.EnvOverrides.Keys) { $envMap[$k] = $Resolved.EnvOverrides[$k] }
    if ($null -ne $Target.Pattern) { $envMap['VK_LOADER_DRIVERS_SELECT'] = $Target.Pattern }
    return $envMap
}

function Test-HasSavedGuiConfig {
    param([string]$ExePath = '')
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($env:VIBERDEN_USER_DIR) {
        $candidates.Add((Join-Path (Join-Path $env:VIBERDEN_USER_DIR 'config') 'viberden-gui.cfg'))
    }
    if ($ExePath) {
        $exeDir = Split-Path -Parent $ExePath
        if ($exeDir) {
            $candidates.Add((Join-Path (Join-Path (Join-Path $exeDir 'user') 'config') 'viberden-gui.cfg'))
        }
    }
    if ($env:APPDATA) {
        $candidates.Add((Join-Path (Join-Path (Join-Path $env:APPDATA 'VibeRden') 'config') 'viberden-gui.cfg'))
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c -PathType Leaf)) {
            return $true
        }
    }
    return $false
}

function Invoke-Run {
    param(
        [string]$RepoRoot,
        [string]$ProfileSpec,
        [string]$GpuSpec
    )
    if (-not $script:ResolvedGame) {
        throw "Action 'run' requires -Game <path>."
    }
    $mergedPolicy = Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit
    $resolved = Resolve-RunProfiles -ProfileSpec $ProfileSpec -ExtraPolicy $mergedPolicy
    if (-not $PerfPreset) { $PerfPreset = $resolved.PerfPreset }
    $targets = @(Resolve-GpuTargets -GpuSpec $GpuSpec)
    if ($targets.Count -ne 1) {
        throw ("Action 'run' requires a single GPU target (got '{0}')." -f $GpuSpec)
    }
    $target = $targets[0]

    $runDir = New-RunDir -Prefix 'run' -RepoRoot $RepoRoot
    $runId = Split-Path -Leaf $runDir
    $activeMarker = Join-Path $runDir '.active'
    $sessionLogPath = Join-Path $runDir 'viberden.log'
    $stdoutLogPath = Join-Path $runDir 'viberden-stdout.log'
    $csvPath = Join-Path $runDir 'viberden.frametimes.csv'
    $infoPath = Join-Path $runDir 'run.info'

    $statsActive = [bool](
        $resolved.StatsSpec -and
        ($resolved.StatsSpec -ne 'off') -and
        ($resolved.StatsSpec -ne '0')
    )
    $controlPipePath = ''
    if ($DebugServer) {
        if ($DebugServer.StartsWith('\\.\pipe\', [System.StringComparison]::OrdinalIgnoreCase)) {
            $controlPipePath = $DebugServer
        } else {
            $controlPipePath = ("\\.\pipe\viberden-debug-{0}" -f $runId)
        }
    }

    Write-Utf8NoBom -Path $activeMarker -Lines @("pid=$PID")
    try {
        $git = Get-GitState -RepoRoot $RepoRoot
        $exePath = Resolve-CliExeForReplay -RepoRoot $RepoRoot -RunDir $runDir

        Write-Section ("Run (profile={0}, gpu={1})" -f ($resolved.Names -join ','), $target.Label)

        $envMap = New-RunEnvironment -Resolved $resolved -Target $target

        $cliArgs = New-Object System.Collections.Generic.List[string]
        $cliArgs.Add('run')
        $cliArgs.Add($script:ResolvedGame)
        # Omitted `--max-steps` runs without a step limit; pass `--cpu dynarmic` only when no
        # saved `viberden-gui.cfg` exists yet (otherwise `viberden-cli` honors the config file).
        if ($Cpu) {
            $cliArgs.Add('--cpu')
            $cliArgs.Add($Cpu)
        } elseif (-not (Test-HasSavedGuiConfig -ExePath $exePath)) {
            $cliArgs.Add('--cpu')
            $cliArgs.Add('dynarmic')
        }
        if ($PerfPreset) {
            $cliArgs.Add('--perf-preset')
            $cliArgs.Add($PerfPreset)
        }
        if ($script:ResolvedSdDir) {
            $cliArgs.Add('--sd-dir')
            $cliArgs.Add($script:ResolvedSdDir)
        }
        if ($script:ResolvedKeys) {
            $cliArgs.Add('--keys')
            $cliArgs.Add($script:ResolvedKeys)
        }
        if ($controlPipePath) {
            $cliArgs.Add('--control-pipe')
            $cliArgs.Add($controlPipePath)
        }
        $cliArgs.Add('--log-file')
        $cliArgs.Add($sessionLogPath)
        if ($statsActive) {
            $cliArgs.Add('--frametimes-csv')
            $cliArgs.Add($csvPath)
        }

        $res = Invoke-WithScopedEnv -Overrides $envMap -Body {
            Invoke-Captured -Exe $exePath -CmdArgs @($cliArgs) -WorkingDir $RepoRoot -LogFile $stdoutLogPath
        }

        $infoLines = @(
            'VibeRden Run Info',
            ("Timestamp       : {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')),
            ("Repo            : {0}" -f $RepoRoot),
            ("Git             : branch={0} sha={1} dirty={2}" -f $git.Branch, $git.Sha, $git.Dirty),
            ("Profile         : {0}" -f ($resolved.Names -join ',')),
            ("VIBERDEN_STATS  : {0}" -f $resolved.StatsSpec),
            ("VIBERDEN_POLICY : {0}" -f $resolved.PolicySpec),
            ("GPU             : {0}" -f $target.Label),
            ("Game            : {0}" -f $script:ResolvedGame),
            ("SdDir           : {0}" -f $script:ResolvedSdDir),
            ("ControlPipe     : {0}" -f $controlPipePath),
            ("CliExe          : {0}" -f $exePath),
            ("CliArgs         : {0}" -f ($cliArgs -join ' ')),
            ("SessionLog      : {0}" -f $sessionLogPath),
            ("StdoutLog       : {0}" -f $stdoutLogPath),
            ("FrametimesCsv   : {0}" -f $(if ($statsActive) { $csvPath } else { '' })),
            ("ExitCode        : {0}" -f $res.ExitCode)
        )
        Write-Utf8NoBom -Path $infoPath -Lines $infoLines

        if ($statsActive) {
            $perfScript = Join-Path $RepoRoot 'tools\perf-report\perf_report.py'
            $targetLog = if (Test-Path -LiteralPath $sessionLogPath -PathType Leaf) { $sessionLogPath } else { $stdoutLogPath }
            if ((Test-Path -LiteralPath $perfScript -PathType Leaf) -and (Test-CommandExists 'python')) {
                $perfArgs = New-Object System.Collections.Generic.List[string]
                $perfArgs.Add($perfScript)
                $perfArgs.Add('--summary')
                if (Test-Path -LiteralPath $csvPath -PathType Leaf) {
                    $perfArgs.Add('--csv')
                    $perfArgs.Add($csvPath)
                }
                $perfArgs.Add($targetLog)
                [void](Invoke-Captured -Exe 'python' -CmdArgs @($perfArgs) -WorkingDir $RepoRoot)
            } else {
                Write-Warn 'Skipping perf_report.py --summary (python or script not found).'
            }
        }

        if ($res.ExitCode -ne 0) {
            throw ("Run failed (exit={0}). Artifacts: {1}" -f $res.ExitCode, $runDir)
        }
        Write-Ok ("Run completed. Artifacts: {0}" -f $runDir)
    } finally {
        if (Test-Path -LiteralPath $activeMarker -PathType Leaf) {
            Remove-Item -LiteralPath $activeMarker -Force -ErrorAction SilentlyContinue
        }
    }
}

# ------------------------------------------------------------------------------------------ CPU profile (perf)

# Recording kernel events needs elevation. These scheduled tasks (docs/tools.md, 8.4) run wpr.exe elevated, so this
# script itself never has to.
$script:WprStartTask = 'WPR-Start'
$script:WprStopTask = 'WPR-Stop'
$script:WprCancelTask = 'WPR-Cancel'

function Get-WprStopPath {
    # The stop task always writes the same file: its argument says which.
    foreach ($name in @($script:WprStartTask, $script:WprStopTask, $script:WprCancelTask)) {
        if ($null -eq (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue)) {
            throw ("Scheduled task '{0}' not found: create the WPR tasks once, see docs/tools.md (8.4)." -f $name)
        }
    }
    $arguments = [string](Get-ScheduledTask -TaskName $script:WprStopTask).Actions[0].Arguments
    if ($arguments -notmatch '-stop\s+(?:"([^"]+)"|(\S+))') {
        throw ("Scheduled task '{0}' has no '-stop <file.etl>' argument: {1}" -f $script:WprStopTask, $arguments)
    }
    return $(if ($Matches[1]) { $Matches[1] } else { $Matches[2] })
}

function Invoke-WprTask {
    param([string]$Name, [int]$TimeoutSeconds = 180)
    Start-ScheduledTask -TaskName $Name
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    do {
        Start-Sleep -Milliseconds 200
        $state = [string](Get-ScheduledTask -TaskName $Name).State
        if ($clock.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
            throw ("Scheduled task '{0}' still running after {1} s." -f $Name, $TimeoutSeconds)
        }
    } while ($state -eq 'Running' -or $state -eq 'Queued')
    $result = (Get-ScheduledTaskInfo -TaskName $Name).LastTaskResult
    if ($result -ne 0) {
        throw ("Scheduled task '{0}' failed (0x{1:X8}). Is another recording active?" -f $Name, $result)
    }
}

function Format-NativeArg {
    # Windows PowerShell joins -ArgumentList without quoting it.
    param([string]$Value)
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + ($Value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

function Stop-PerfGame {
    # Only ever called for the process this script started: orderly quit first, so the session log is complete.
    param($Process, [string]$PipePath, [string]$RepoRoot)
    if ($Process.HasExited) { return 'exited by itself' }
    $ctl = Join-Path $RepoRoot 'tools\debug-server\ctl.py'
    [void](Invoke-Captured -Exe 'python' -CmdArgs @('-I', $ctl, '--pipe', $PipePath, 'quit') -WorkingDir $RepoRoot -Quiet)
    if ($Process.WaitForExit(15000)) { return 'quit by request' }
    Write-Warn ("The emulator did not quit in 15 s; stopping process {0}." -f $Process.Id)
    Stop-Process -Id $Process.Id -Force
    [void]$Process.WaitForExit(5000)
    return 'stopped by force'
}

function Remove-OldPerfRuns {
    # Recordings are close to 1 GB each. Touches only finished perf-* runs written by this action.
    param([string]$RunsRoot, [int]$KeepCount)
    $finished = @(Get-ChildItem -LiteralPath $RunsRoot -Directory -Filter 'perf-*' | Where-Object {
            $_.Name -match '^perf-\d{8}-\d{6}(-\d+)?$' -and
            -not ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -and
            (Test-Path -LiteralPath (Join-Path $_.FullName 'run.info') -PathType Leaf) -and
            -not (Test-Path -LiteralPath (Join-Path $_.FullName '.active'))
        } | Sort-Object CreationTimeUtc, Name -Descending)
    # Counted apart, so attempts that failed never push a good recording out.
    $recorded, $failed = $finished.Where({ Test-Path -LiteralPath (Join-Path $_.FullName 'profile.etl') -PathType Leaf }, 'Split')
    foreach ($old in @($recorded | Select-Object -Skip $KeepCount) + @($failed | Select-Object -Skip $KeepCount)) {
        try {
            # The recording first (the bulk), run.info last: what is in use stays a known run and is retried later.
            $etl = Join-Path $old.FullName 'profile.etl'
            if (Test-Path -LiteralPath $etl) { Remove-Item -LiteralPath $etl -Force -ErrorAction Stop }
            Get-ChildItem -LiteralPath $old.FullName -Force | Where-Object { $_.Name -ne 'run.info' } |
                Remove-Item -Recurse -Force -ErrorAction Stop
            Remove-Item -LiteralPath $old.FullName -Recurse -Force -ErrorAction Stop
            Write-Host ("Removed old recording: {0}" -f $old.Name)
        } catch {
            Write-Warn ("Could not fully remove the old recording {0}: {1}" -f $old.Name, $_.Exception.Message)
        }
    }
}

function Invoke-Perf {
    param(
        [string]$RepoRoot,
        [string]$ProfileSpec,
        [string]$GpuSpec
    )
    if (-not (Test-CommandExists 'python')) { throw "Action 'perf' needs python on PATH." }
    $wprOutput = Get-WprStopPath
    $attached = $null
    if (-not $script:ResolvedGame) {
        $running = @(Get-Process -Name 'viberden-cli' -ErrorAction SilentlyContinue)
        if ($running.Count -ne 1) {
            throw ("Pass -Game <path>, or open one game first (viberden-cli processes running: {0})." -f $running.Count)
        }
        $attached = $running[0]
    }
    $mergedPolicy = Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit
    $resolved = Resolve-RunProfiles -ProfileSpec $ProfileSpec -ExtraPolicy $mergedPolicy
    if (-not $PerfPreset) { $PerfPreset = $resolved.PerfPreset }
    $targets = @(Resolve-GpuTargets -GpuSpec $GpuSpec)
    if ($targets.Count -ne 1) {
        throw ("Action 'perf' requires a single GPU target (got '{0}')." -f $GpuSpec)
    }

    $runDir = New-RunDir -Prefix 'perf' -RepoRoot $RepoRoot
    $activeMarker = Join-Path $runDir '.active'
    $etlPath = Join-Path $runDir 'profile.etl'
    $symbolDirs = @()
    $game = $null
    $recording = $false
    $pipePath = ("\\.\pipe\viberden-debug-{0}" -f (Split-Path -Leaf $runDir))
    Write-Utf8NoBom -Path $activeMarker -Lines @("pid=$PID")
    try {
        $git = Get-GitState -RepoRoot $RepoRoot
        if ($attached) {
            $exePath = $attached.Path
            $cmdLine = ("(already running, pid {0})" -f $attached.Id)
            $symbolDirs += (Split-Path -Parent $exePath)
            $ending = 'left running'
        } else {
            # Same optimized code, with function names. Cargo keeps it apart from the normal build's objects.
            $symbolEnv = @{ 'CARGO_PROFILE_RELEASE_DEBUG' = 'line-tables-only'; 'CARGO_PROFILE_RELEASE_STRIP' = 'none' }
            $exePath = Invoke-WithScopedEnv -Overrides $symbolEnv -Body {
                Resolve-CliExeForReplay -RepoRoot $RepoRoot -RunDir $runDir
            }
            $symbolDirs += (Split-Path -Parent $exePath)
            if (-not $script:ResolvedCliExe) {
                # The build folder is overwritten by the next build: keep the matching PDB with the recording.
                $buildProfile = if ($DebugBuild) { 'debug' } else { 'release' }
                $pdb = Join-Path $RepoRoot ("target\controlled\{0}\viberden_cli.pdb" -f $buildProfile)
                if (Test-Path -LiteralPath $pdb -PathType Leaf) {
                    Copy-Item -LiteralPath $pdb -Destination (Split-Path -Parent $exePath)
                } else {
                    Write-Warn ("PDB not found ({0}): functions may have no names." -f $pdb)
                }
            }
            # Recording time is the limit; omit `--max-steps` and honor saved `viberden-gui.cfg` when present.
            $cliArgs = @('run', $script:ResolvedGame)
            if ($Cpu) {
                $cliArgs += @('--cpu', $Cpu)
            } elseif (-not (Test-HasSavedGuiConfig -ExePath $exePath)) {
                $cliArgs += @('--cpu', 'dynarmic')
            }
            if ($PerfPreset) {
                $cliArgs += @('--perf-preset', $PerfPreset)
            }
            if ($script:ResolvedKeys) { $cliArgs += @('--keys', $script:ResolvedKeys) }
            if ($script:ResolvedSdDir) { $cliArgs += @('--sd-dir', $script:ResolvedSdDir) }
            $cliArgs += @('--control-pipe', $pipePath, '--log-file', (Join-Path $runDir 'viberden.log'))
            $cmdLine = (($cliArgs | ForEach-Object { Format-NativeArg -Value $_ }) -join ' ')
            $ending = ''
        }
        $startGame = {
            Start-Process -FilePath $exePath -ArgumentList $cmdLine -WorkingDirectory $RepoRoot -PassThru -NoNewWindow `
                -RedirectStandardOutput (Join-Path $runDir 'viberden-stdout.log') `
                -RedirectStandardError (Join-Path $runDir 'viberden-stderr.log')
        }

        Write-Section ("CPU profile ({0} s, after {1} s)" -f $Seconds, $DelaySeconds)
        if (Test-Path -LiteralPath $wprOutput) {
            # Not ours: a recording made by hand with the same tasks. The stop task would overwrite it.
            $aside = [System.IO.Path]::ChangeExtension($wprOutput, ('{0}.etl' -f (Get-Date -Format 'yyyyMMdd-HHmmss')))
            Move-Item -LiteralPath $wprOutput -Destination $aside
            Write-Warn ("Kept an earlier recording as {0}" -f $aside)
        }
        $envMap = New-RunEnvironment -Resolved $resolved -Target $targets[0]
        if (-not $attached -and $DelaySeconds -gt 0) {
            $game = Invoke-WithScopedEnv -Overrides $envMap -Body $startGame
        }
        if ($DelaySeconds -gt 0) { Start-Sleep -Seconds $DelaySeconds }
        Invoke-WprTask -Name $script:WprStartTask
        $recording = $true
        if (-not $attached -and -not $game) {
            $game = Invoke-WithScopedEnv -Overrides $envMap -Body $startGame
        }
        $watched = if ($attached) { $attached } else { $game }
        if ($watched.WaitForExit($Seconds * 1000)) {
            Write-Warn 'The emulator closed before the end of the recording; see viberden.log.'
        }
        Write-Host 'Saving the recording...'
        Invoke-WprTask -Name $script:WprStopTask
        $recording = $false
        if ($game) { $ending = Stop-PerfGame -Process $game -PipePath $pipePath -RepoRoot $RepoRoot }
        Move-Item -LiteralPath $wprOutput -Destination $etlPath
        $managedSymbols = $wprOutput + '.NGENPDB'
        if (Test-Path -LiteralPath $managedSymbols -PathType Container) {
            # Symbols of .NET programs that wpr adds on its own; nothing here reads them.
            Remove-Item -LiteralPath $managedSymbols -Recurse -Force
        }

        $infoLines = @(
            'VibeRden Run Info',
            ("Timestamp       : {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')),
            ("Repo            : {0}" -f $RepoRoot),
            ("Git             : branch={0} sha={1} dirty={2}" -f $git.Branch, $git.Sha, $git.Dirty),
            ("Profile         : {0}" -f ($resolved.Names -join ',')),
            ("GPU             : {0}" -f $targets[0].Label),
            ("Game            : {0}" -f $script:ResolvedGame),
            ("CliExe          : {0}" -f $exePath),
            ("CliArgs         : {0}" -f $cmdLine),
            ("Recording       : {0} s after {1} s" -f $Seconds, $DelaySeconds),
            ("Emulator        : {0}" -f $ending)
        )
        Write-Utf8NoBom -Path (Join-Path $runDir 'run.info') -Lines $infoLines

        $cpuArgs = @('-I', (Join-Path $RepoRoot 'tools\diagsession-json\diagsession_json.py'), $etlPath,
            '--process', 'viberden-cli', '--summary', '--quiet', '-o', (Join-Path $runDir 'profile.json'))
        foreach ($dir in $symbolDirs) { $cpuArgs += @('--symbol-path', $dir) }
        Write-Section 'Where the CPU time goes'
        $cpu = Invoke-Captured -Exe 'python' -CmdArgs $cpuArgs -WorkingDir $RepoRoot -LogFile (Join-Path $runDir 'profile.txt')
        Write-Section 'Who waits for whom'
        $wait = Invoke-Captured -Exe 'python' -CmdArgs @('-I', (Join-Path $RepoRoot 'tools\etl-ledger\etl_ledger.py'),
            $etlPath, '--process', 'viberden-cli') -WorkingDir $RepoRoot -LogFile (Join-Path $runDir 'waits.txt')
        if ($cpu.ExitCode -ne 0 -or $wait.ExitCode -ne 0) {
            throw ("Could not analyze the recording. Artifacts: {0}" -f $runDir)
        }
        Write-Host ''
        Write-Ok ("Recording and reports: {0}" -f $runDir)
    } finally {
        if ($recording) {
            try { Invoke-WprTask -Name $script:WprCancelTask } catch { Write-Warn $_.Exception.Message }
        }
        if ($game -and -not $game.HasExited) {
            [void](Stop-PerfGame -Process $game -PipePath $pipePath -RepoRoot $RepoRoot)
        }
        if (Test-Path -LiteralPath $activeMarker -PathType Leaf) {
            Remove-Item -LiteralPath $activeMarker -Force -ErrorAction SilentlyContinue
        }
        if (-not (Test-Path -LiteralPath (Join-Path $runDir 'run.info') -PathType Leaf)) {
            # A failed attempt still carries a build: mark it as a run, so it gets removed in time.
            Write-Utf8NoBom -Path (Join-Path $runDir 'run.info') -Lines @('VibeRden Run Info', 'Recording       : failed')
        }
        Remove-OldPerfRuns -RunsRoot (Split-Path -Parent $runDir) -KeepCount $Keep
    }
}

function Invoke-Gate {
    param(
        [string]$RepoRoot,
        [string]$GpuSpec
    )
    $targets = @(Resolve-GpuTargets -GpuSpec $GpuSpec)
    $runDir = New-RunDir -Prefix 'gate' -RepoRoot $RepoRoot
    $reportPath = Join-Path $runDir 'report.txt'
    $report = New-Object System.Collections.Generic.List[string]

    $git = Invoke-Doctor -RepoRoot $RepoRoot
    $rustcRes = Invoke-Captured -Exe 'rustc' -CmdArgs @('--version') -WorkingDir $RepoRoot -Quiet
    $rustcVer = if ($rustcRes.ExitCode -eq 0) { ($rustcRes.Lines | Select-Object -First 1) } else { '(rustc failed)' }
    $vkInfo = Get-VulkanSummaryInfo -RepoRoot $RepoRoot

    $report.Add('VibeRden Phase 0 Windows GPU Validation Report')
    $report.Add(("Timestamp  : {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')))
    $report.Add(("Repo       : {0}" -f $RepoRoot))
    $report.Add(("Git        : branch={0} sha={1} dirty={2}" -f $git.Branch, $git.Sha, $git.Dirty))
    $report.Add(("Rustc      : {0}" -f $rustcVer))
    $report.Add(("PowerShell : {0}" -f $PSVersionTable.PSVersion))
    $report.Add(("GPU Spec   : {0}" -f $GpuSpec))
    if ($vkInfo.Devices.Count -gt 0) {
        $report.Add('Vulkan GPUs:')
        foreach ($d in $vkInfo.Devices) { $report.Add(("  - {0}" -f $d)) }
    }
    $report.Add('')

    $allOk = $true
    $buildInfo = $null
    try {
        $buildInfo = Invoke-BuildCli -RepoRoot $RepoRoot -RunDir $runDir -UseDebug:$DebugBuild
        $report.Add(("Controlled CLI: {0}" -f $buildInfo.BuildLine))
        $report.Add('')
    } catch {
        $allOk = $false
        $report.Add(("Controlled CLI: FAIL ({0})" -f $_.Exception.Message))
        $report.Add('')
        Write-Fail $_.Exception.Message
    }

    foreach ($t in $targets) {
        $patLabel = if ($null -eq $t.Pattern) { '<default>' } else { $t.Pattern }
        $report.Add(("----- GPU: {0} (VK_LOADER_DRIVERS_SELECT={1}) -----" -f $t.Label, $patLabel))
        $chk = Invoke-CheckSingle -RepoRoot $RepoRoot -Target $t -RunDir $runDir
        $chkVerdict = if ($chk.ExitCode -eq 0) { 'PASS' } else { 'FAIL' }
        if ($chk.ExitCode -ne 0) { $allOk = $false }
        $report.Add(("xtask check: {0} (exit={1}, log={2})" -f $chkVerdict, $chk.ExitCode, $chk.LogFile))
        foreach ($l in $chk.Lines) {
            if ($l -match '^(      tests ok:|      cross-check ok:|      replay ok:|mutants ok:|GREEN:|GREEN \(windows-only\)|xtask check FAILED:)') {
                $report.Add(("  {0}" -f $l.Trim()))
            }
        }

        if ($null -ne $buildInfo) {
            foreach ($fm in @('bilinear', 'nearest')) {
                $sub = ("replay-{0}-{1}" -f $t.Label, $fm)
                $rep = Invoke-ReplaySingle -RepoRoot $RepoRoot -ExePath $buildInfo.ExePath -Target $t -FilterMode $fm -RunDir $runDir -SubLabel $sub
                $repVerdict = if ($rep.ExitCode -eq 0) { 'PASS' } else { 'FAIL' }
                if ($rep.ExitCode -ne 0) { $allOk = $false }
                $report.Add(("replay ({0}): {1} (exit={2})" -f $fm, $repVerdict, $rep.ExitCode))
                foreach ($sl in $rep.SummaryLines) {
                    $report.Add(("  {0}" -f $sl))
                }
            }
        }
        $report.Add('')
    }

    $overall = if ($allOk) { 'PASS' } else { 'FAIL' }
    $report.Add(("OVERALL: {0}" -f $overall))
    Write-Utf8NoBom -Path $reportPath -Lines @($report)

    Write-Section ("Gate Complete: {0}" -f $overall)
    Write-Host ("Report saved to: {0}" -f $reportPath) -ForegroundColor Cyan
    if (-not $allOk) {
        throw ("Phase 0 Windows GPU gate FAILED. See report: {0}" -f $reportPath)
    }
    Write-Ok 'All Windows GPU gate stages PASSED.'
}

function Invoke-Runs {
    param(
        [string]$RepoRoot,
        [switch]$OpenExplorer
    )
    $runsRoot = Get-RunsRoot -RepoRoot $RepoRoot
    Write-Section 'Saved Runs (Outside Git)'
    Write-Host ("Directory: {0}" -f $runsRoot)
    if (-not (Test-Path -LiteralPath $runsRoot -PathType Container)) {
        Write-Host '  (no runs recorded yet)'
        return
    }
    $dirs = @(Get-ChildItem -LiteralPath $runsRoot -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 15)
    if ($dirs.Count -eq 0) {
        Write-Host '  (empty)'
    } else {
        foreach ($d in $dirs) {
            $hasRep = if (Test-Path -LiteralPath (Join-Path $d.FullName 'report.txt') -PathType Leaf) { ' [report.txt]' } else { '' }
            Write-Host ("  {0}  {1}{2}" -f $d.LastWriteTime.ToString('yyyy-MM-dd HH:mm:ss'), $d.Name, $hasRep)
        }
    }
    if ($Open -or $OpenExplorer) {
        $explorerDir = Format-ExplorerPath -DirPath $runsRoot
        Start-Process explorer.exe -ArgumentList ('"{0}"' -f $explorerDir)
    }
}

function Show-Menu {
    param([string]$RepoRoot)
    while ($true) {
        Write-Host ''
        [void](Invoke-Doctor -RepoRoot $RepoRoot -Compact)
        Write-Host ''
        Write-Host ' 1) gate (Phase 0 validation on default GPU: check + release build + bilinear/nearest)'
        Write-Host ' 2) gate NVIDIA + AMD (-Gpu both: dual-vendor validation)'
        Write-Host ' 3) check (cargo xtask check)'
        Write-Host ' 4) update (git fetch + pull --ff-only origin dev)'
        Write-Host ' 5) build (controlled Release viberden-cli + build-info)'
        Write-Host ' 6) replay (synthetic or .vrtrace with filter & validation)'
        Write-Host ' 7) doctor (toolchain, rustup targets, Vulkan SDK, GPUs)'
        Write-Host ' 8) list / open saved runs folder'
        Write-Host ' 9) gui (build Release viberden-cli + viberden-gui and launch GUI)'
        Write-Host ' p) play (launch GUI without rebuilding if binary matches HEAD)'
        Write-Host ' r) play-resident (launch GUI with gpu_residency=resident - fast/experimental)'
        Write-Host ' v) play-verify (launch GUI with gpu_residency=verify - oracle vs exact)'
        Write-Host '10) checkout (fetch origin, choose branch/hash, build & launch GUI)  0) exit'
        $rawChoice = Read-Host 'Choice'
        if ($null -eq $rawChoice) {
            return
        }
        $choice = $rawChoice.Trim()
        try {
            switch ($choice) {
                '1' {
                    $rawG = Read-Host 'GPU [default / nvidia / amd / intel / both] (Enter = default)'
                    $g = if ($null -eq $rawG -or -not $rawG.Trim()) { 'default' } else { $rawG.Trim() }
                    Invoke-Gate -RepoRoot $RepoRoot -GpuSpec $g
                }
                '2' { Invoke-Gate -RepoRoot $RepoRoot -GpuSpec 'both' }
                '3' {
                    $rawG = Read-Host 'GPU [default / nvidia / amd / both] (Enter = default)'
                    $g = if ($null -eq $rawG -or -not $rawG.Trim()) { 'default' } else { $rawG.Trim() }
                    $runDir = New-RunDir -Prefix 'check' -RepoRoot $RepoRoot
                    $failed = $false
                    foreach ($t in @(Resolve-GpuTargets -GpuSpec $g)) {
                        $r = Invoke-CheckSingle -RepoRoot $RepoRoot -Target $t -RunDir $runDir
                        if ($r.ExitCode -ne 0) { $failed = $true }
                    }
                    if ($failed) { throw ("One or more checks failed. Logs: {0}" -f $runDir) }
                }
                '4' { Invoke-Update -RepoRoot $RepoRoot }
                '5' {
                    $runDir = New-RunDir -Prefix 'build' -RepoRoot $RepoRoot
                    [void](Invoke-BuildCli -RepoRoot $RepoRoot -RunDir $runDir -UseDebug:$DebugBuild)
                }
                '6' {
                    $rawG = Read-Host 'GPU [default / nvidia / amd / both] (Enter = default)'
                    $g = if ($null -eq $rawG -or -not $rawG.Trim()) { 'default' } else { $rawG.Trim() }
                    $rawFm = Read-Host 'Filter [bilinear / nearest] (Enter = bilinear)'
                    $fm = if ($null -eq $rawFm -or -not $rawFm.Trim()) { 'bilinear' } else { $rawFm.Trim() }
                    if ($fm -notin @('bilinear', 'nearest')) { throw ("Invalid filter: {0}" -f $fm) }
                    $runDir = New-RunDir -Prefix 'replay' -RepoRoot $RepoRoot
                    $exe = Resolve-CliExeForReplay -RepoRoot $RepoRoot -RunDir $runDir
                    $failed = $false
                    foreach ($t in @(Resolve-GpuTargets -GpuSpec $g)) {
                        $r = Invoke-ReplaySingle -RepoRoot $RepoRoot -ExePath $exe -Target $t -FilterMode $fm -RunDir $runDir -SubLabel ("gpu-{0}" -f $t.Label)
                        if ($r.ExitCode -ne 0) { $failed = $true }
                    }
                    if ($failed) { throw ("Replay failed. Logs: {0}" -f $runDir) }
                }
                '7' { [void](Invoke-Doctor -RepoRoot $RepoRoot) }
                '8' {
                    Invoke-Runs -RepoRoot $RepoRoot
                    $rawAns = Read-Host 'Open folder in Explorer? [y/N]'
                    if ($null -ne $rawAns) {
                        $openAns = $rawAns.Trim().ToLowerInvariant()
                        if ($openAns -eq 'y' -or $openAns -eq 'yes') {
                            Invoke-Runs -RepoRoot $RepoRoot -OpenExplorer
                        }
                    }
                }
                '9' { Invoke-Gui -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PullFirst:$Update -SkipLaunch:$NoLaunch -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
                'p' { Invoke-Play -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
                'P' { Invoke-Play -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
                'r' { Invoke-Play -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode 'resident' -ForceResidency) }
                'R' { Invoke-Play -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode 'resident' -ForceResidency) }
                'v' { Invoke-Play -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode 'verify' -ForceResidency) }
                'V' { Invoke-Play -RepoRoot $RepoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode 'verify' -ForceResidency) }
                '10' { Invoke-CheckoutBuild -RepoRoot $RepoRoot -RefSpec $Ref -UseDebug:$DebugBuild -SkipLaunch:$NoLaunch -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
                '0' { return }
                default { Write-Warn 'Unknown choice.' }
            }
        } catch {
            Write-Fail $_.Exception.Message
            $pause = Read-Host 'Press Enter to continue'
            if ($null -eq $pause) { return }
        }
    }
}

# ---------------------------------------------------------------------------------------------- main

$script:ResolvedOutDir = Resolve-UserPath -RawPath $OutDir
$script:ResolvedTrace = Resolve-UserPath -RawPath $Trace
$script:ResolvedCliExe = Resolve-UserPath -RawPath $CliExe
$script:ResolvedGame = Resolve-UserPath -RawPath $Game
$script:ResolvedSdDir = Resolve-UserPath -RawPath $SdDir
$script:ResolvedKeys = Resolve-UserPath -RawPath $Keys

$repoRoot = Get-RepoRoot
try {
    switch ($Action) {
        'menu'   { Show-Menu -RepoRoot $repoRoot }
        'doctor' { [void](Invoke-Doctor -RepoRoot $repoRoot) }
        'status' { [void](Invoke-Doctor -RepoRoot $repoRoot) }
        'update' { Invoke-Update -RepoRoot $repoRoot }
        'check'  {
            $runDir = New-RunDir -Prefix 'check' -RepoRoot $repoRoot
            $failed = $false
            foreach ($t in @(Resolve-GpuTargets -GpuSpec $Gpu)) {
                $r = Invoke-CheckSingle -RepoRoot $repoRoot -Target $t -RunDir $runDir
                if ($r.ExitCode -ne 0) { $failed = $true }
            }
            if ($failed) { throw ("cargo xtask check failed. Logs: {0}" -f $runDir) }
        }
        'build'  {
            $runDir = New-RunDir -Prefix 'build' -RepoRoot $repoRoot
            [void](Invoke-BuildCli -RepoRoot $repoRoot -RunDir $runDir -UseDebug:$DebugBuild)
        }
        'gui'      { Invoke-Gui -RepoRoot $repoRoot -UseDebug:$DebugBuild -PullFirst:$Update -SkipLaunch:$NoLaunch -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
        'release'  { Invoke-Release -RepoRoot $repoRoot -Destination (Resolve-UserPath -RawPath $ReleaseDir) }
        'play'     { Invoke-Play -RepoRoot $repoRoot -UseDebug:$DebugBuild -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
        'checkout' { Invoke-CheckoutBuild -RepoRoot $repoRoot -RefSpec $Ref -UseDebug:$DebugBuild -SkipLaunch:$NoLaunch -PolicySpec (Merge-PolicySpec -BasePolicy $Policy -ResidencyMode $Residency -ForceResidency:$script:ResidencyExplicit) }
        'replay' {
            $runDir = New-RunDir -Prefix 'replay' -RepoRoot $repoRoot
            $exe = Resolve-CliExeForReplay -RepoRoot $repoRoot -RunDir $runDir
            $failed = $false
            foreach ($t in @(Resolve-GpuTargets -GpuSpec $Gpu)) {
                $r = Invoke-ReplaySingle -RepoRoot $repoRoot -ExePath $exe -Target $t -FilterMode $Filter -RunDir $runDir -SubLabel ("gpu-{0}" -f $t.Label)
                if ($r.ExitCode -ne 0) { $failed = $true }
            }
            if ($failed) { throw ("Replay failed. Logs: {0}" -f $runDir) }
        }
        'run'    { Invoke-Run -RepoRoot $repoRoot -ProfileSpec $Profile -GpuSpec $Gpu }
        'perf'   { Invoke-Perf -RepoRoot $repoRoot -ProfileSpec $Profile -GpuSpec $Gpu }
        'gate'   { Invoke-Gate -RepoRoot $repoRoot -GpuSpec $Gpu }
        'runs'   { Invoke-Runs -RepoRoot $repoRoot }
    }
} catch {
    Write-Fail $_.Exception.Message
    exit 1
}
