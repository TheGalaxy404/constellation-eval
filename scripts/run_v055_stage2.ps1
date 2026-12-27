param(
    [ValidateSet("probe", "core4_ab", "core5", "all")]
    [string]$Mode = "all",
    [ValidateSet("effort_none", "template_off", "concise")]
    [string]$NoThinkMode = "effort_none",
    [string]$ModelId = "google/gemma-4-26b-a4b-qat",
    [string]$BaseUrl = "http://127.0.0.1:1235/v1",
    [int]$ServerPort = 1235,
    [double]$MaxIdleVramGb = 1.75,
    [string]$RunOutDir = "",
    [switch]$SkipIdleCheck,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$InspectExe = Join-Path $RepoRoot ".venv\Scripts\inspect.exe"
$LogsDir = Join-Path $RepoRoot "logs"
$LmsExe = (Get-Command lms -ErrorAction SilentlyContinue).Source
if (-not $LmsExe) {
    $LmsExe = Join-Path $env:USERPROFILE ".lmstudio\bin\lms.exe"
}
$RunStamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd_HHmm")
if (-not $RunOutDir) {
    $RunOutDir = Join-Path $RepoRoot "reports\v055_runs"
}
$StatusLog = Join-Path $RunOutDir "v055_stage2_${Mode}_status_$RunStamp.log"
$ReportOut = Join-Path $RunOutDir "v055_stage2_${Mode}_report_$RunStamp.md"
New-Item -ItemType Directory -Path $RunOutDir -Force | Out-Null

function Write-Log {
    param([string]$Msg)
    $line = "[{0}Z] {1}" -f ((Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss")), $Msg
    Write-Output $line
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            [System.IO.File]::AppendAllText($StatusLog, ($line + "`r`n"), [System.Text.Encoding]::ASCII)
            break
        }
        catch {
            Start-Sleep -Milliseconds 150
        }
    }
}

function Get-DedicatedVramGb {
    try {
        $samples = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
        $maxBytes = ($samples | Measure-Object -Property CookedValue -Maximum).Maximum
        return [math]::Round(($maxBytes / 1GB), 2)
    }
    catch {
        return -1.0
    }
}

function Get-HostMemorySummary {
    try {
        $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
        $totRam = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
        $usedRam = [math]::Round(($os.TotalVisibleMemorySize - $os.FreePhysicalMemory) / 1MB, 2)
        $totCom = [math]::Round($os.TotalVirtualMemorySize / 1MB, 2)
        $usedCom = [math]::Round(($os.TotalVirtualMemorySize - $os.FreeVirtualMemory) / 1MB, 2)
        $lms = Get-Process llama-server -ErrorAction SilentlyContinue
        $lCom = if ($lms) { [math]::Round((($lms | Measure-Object -Property PrivateMemorySize64 -Sum).Sum / 1GB), 2) } else { 0.0 }
        return ("RAM={0}/{1}GB | COMMIT={2}/{3}GB | llama-server={4}GB" -f $usedRam, $totRam, $usedCom, $totCom, $lCom)
    }
    catch {
        return "RAM/COMMIT=unavailable"
    }
}

function Invoke-NativeQuiet {
    param([string]$ExePath, [string[]]$ArgList)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $ExePath @ArgList *> $null
        return $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prev
    }
}

function Reset-And-LoadModel {
    param([int]$ContextLength, [int]$TtlSeconds = 600)
    Write-Log ("Resetting LM Studio Vulkan host commit -> lms unload --all + 8s sleep -> load -c {0}" -f $ContextLength)
    if ($DryRun) { return }
    $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("unload", "--all")
    Start-Sleep -Seconds 8
    $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("server", "start", "--port", "$ServerPort")
    Start-Sleep -Seconds 2
    $loadRc = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("load", $ModelId, "-c", "$ContextLength", "--gpu", "max", "--ttl", "$TtlSeconds", "-y")
    if ($loadRc -ne 0) {
        throw "lms load failed at -c $ContextLength (exit=$loadRc)"
    }
    Start-Sleep -Seconds 3
    Write-Log ("Loaded {0} at -c {1} | VRAM={2}GB | {3}" -f $ModelId, $ContextLength, (Get-DedicatedVramGb), (Get-HostMemorySummary))
}

function Invoke-InspectChunk {
    param(
        [string]$Label,
        [string]$TaskSpec,
        [string[]]$TaskArgs,
        [int]$ContextLength = 8192,
        [int]$MaxTokens = 6144
    )
    Write-Log ("BEGIN {0} | task={1} | args={2} | -c {3} | max_tokens={4} | responses_api=false" -f $Label, $TaskSpec, ($TaskArgs -join " "), $ContextLength, $MaxTokens)
    if ($DryRun) {
        Write-Log ("DRYRUN SKIP {0}" -f $Label)
        return
    }
    Reset-And-LoadModel -ContextLength $ContextLength
    $env:OPENAI_BASE_URL = $BaseUrl
    $env:OPENAI_API_KEY = "lm-studio"
    $env:PYTHONUNBUFFERED = "1"
    $cmdArgs = @(
        "eval", $TaskSpec,
        "--model", "openai/$ModelId",
        "-M", "responses_api=false",
        "--max-connections", "1",
        "--max-tokens", "$MaxTokens",
        "--display", "plain",
        "--log-dir", $LogsDir
    )
    foreach ($ta in $TaskArgs) {
        $cmdArgs += @("-T", $ta)
    }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Push-Location $RepoRoot
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $InspectExe @cmdArgs
        $rc = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $prevEap
        Pop-Location
    }
    $sw.Stop()
    Write-Log ("END {0} | exit={1} | elapsed={2}s | VRAM={3}GB | {4}" -f $Label, $rc, [int]$sw.Elapsed.TotalSeconds, (Get-DedicatedVramGb), (Get-HostMemorySummary))
    if ($rc -ne 0) {
        throw "Chunk $Label failed with exit code $rc"
    }
}

Write-Log ("=== v0.5.5-r2 Stage-2 Targeted Runner Started (Mode={0} | NoThinkMode={1} | DryRun={2}) ===" -f $Mode, $NoThinkMode, $DryRun)

$PreExistingLogs = @{}
if (Test-Path $LogsDir) {
    Get-ChildItem -Path $LogsDir -Filter "*.eval" | ForEach-Object { $PreExistingLogs[$_.FullName] = $true }
}

if (-not $DryRun) {
    $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("unload", "--all")
    Start-Sleep -Seconds 3
}
$idleVram = Get-DedicatedVramGb
Write-Log ("P0 Idle Pre-Flight: VRAM={0}GB (Max {1}GB) | {2}" -f $idleVram, $MaxIdleVramGb, (Get-HostMemorySummary))
if (-not $SkipIdleCheck -and -not $DryRun -and $idleVram -gt $MaxIdleVramGb) {
    Write-Log ("ABORTED BY P0 IDLE VRAM GATE: {0} GB > {1} GB." -f $idleVram, $MaxIdleVramGb)
    exit 2
}

try {
    if ($Mode -eq "probe") {
        # 1-sample LM Studio thinking-control probe on C4-TXT-02
        Invoke-InspectChunk -Label "PROBE-C4-EFFORT-NONE" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=text", "thinking_mode=effort_none", "sample_id=C4-TXT-02") -ContextLength 8192 -MaxTokens 6144
        Invoke-InspectChunk -Label "PROBE-C4-TEMPLATE-OFF" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=text", "thinking_mode=template_off", "sample_id=C4-TXT-02") -ContextLength 8192 -MaxTokens 6144
        Invoke-InspectChunk -Label "PROBE-C4-CONCISE" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=text", "thinking_mode=concise", "sample_id=C4-TXT-02") -ContextLength 8192 -MaxTokens 6144
    }

    if ($Mode -eq "core4_ab" -or $Mode -eq "all") {
        # Core 4 A/B: Arm A = max_tokens=6144 (thinking ON) vs Arm B = $NoThinkMode at -c 8192
        Invoke-InspectChunk -Label "S2-CORE4-TEXT-6144" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=text", "thinking_mode=default") -ContextLength 8192 -MaxTokens 6144
        Invoke-InspectChunk -Label "S2-CORE4-IMG-6144" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=image", "thinking_mode=default") -ContextLength 8192 -MaxTokens 6144
        Invoke-InspectChunk -Label "S2-CORE4-TEXT-NOTHINK" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=text", "thinking_mode=$NoThinkMode") -ContextLength 8192 -MaxTokens 6144
        Invoke-InspectChunk -Label "S2-CORE4-IMG-NOTHINK" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=image", "thinking_mode=$NoThinkMode") -ContextLength 8192 -MaxTokens 6144
    }

    if ($Mode -eq "core5" -or $Mode -eq "all") {
        # Core 5: 8 x 6 commit-safe chunks at -c 10240 / max_tokens=8192 + concise-CoT prompt cap
        Invoke-InspectChunk -Label "S2-CORE5-T0-S0-P1" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.0", "seed=0", "slice_start=0", "slice_end=6") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T0-S0-P2" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.0", "seed=0", "slice_start=6", "slice_end=12") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T07-S0-P1" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=0", "slice_start=0", "slice_end=6") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T07-S0-P2" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=0", "slice_start=6", "slice_end=12") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T07-S1-P1" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=1", "slice_start=0", "slice_end=6") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T07-S1-P2" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=1", "slice_start=6", "slice_end=12") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T07-S2-P1" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=2", "slice_start=0", "slice_end=6") -ContextLength 10240 -MaxTokens 8192
        Invoke-InspectChunk -Label "S2-CORE5-T07-S2-P2" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=2", "slice_start=6", "slice_end=12") -ContextLength 10240 -MaxTokens 8192
    }

    Write-Log ("=== STAGE-2 MODE={0} COMPLETE ===" -f $Mode)
    if ($DryRun) {
        Write-Log ("DRYRUN REPORT HOOK: {0} -B scripts\export_v055_report.py <new_eval_logs> -o {1}" -f $PyExe, $ReportOut)
    }
    else {
        $NewLogs = @(Get-ChildItem -Path $LogsDir -Filter "*.eval" | Where-Object { -not $PreExistingLogs.ContainsKey($_.FullName) } | Sort-Object Name | ForEach-Object { $_.FullName })
        if ($NewLogs.Count -gt 0) {
            Write-Log ("Exporting Stage-2 report across {0} new .eval logs -> {1}" -f $NewLogs.Count, $ReportOut)
            Push-Location $RepoRoot
            try {
                & $PyExe -B (Join-Path $RepoRoot "scripts\export_v055_report.py") @NewLogs -o $ReportOut
            }
            finally {
                Pop-Location
            }
        }
    }
}
finally {
    if (-not $DryRun) {
        Write-Log "Unloading LM Studio models unconditionally (finally cleanup)..."
        $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("unload", "--all")
    }
    Write-Log ("Stage-2 runner exited cleanly. Log: {0} | {1}" -f $StatusLog, (Get-HostMemorySummary))
}
