param(
    [string]$ModelId = "google/gemma-4-26b-a4b-qat",
    [string]$BaseUrl = "http://127.0.0.1:1235/v1",
    [int]$ServerPort = 1235,
    [double]$MaxIdleVramGb = 1.75,
    [double]$MmprojVramCeilingGb = 15.85,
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
$StatusLog = Join-Path $RunOutDir "v055_multicore_status_$RunStamp.log"
$ReportOut = Join-Path $RunOutDir "v055_multicore_report_$RunStamp.md"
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
    param(
        [string]$ExePath,
        [string[]]$ArgList
    )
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
    param(
        [int]$ContextLength,
        [int]$TtlSeconds = 600
    )
    Write-Log ("Resetting LM Studio Vulkan host commit -> lms unload --all + 8s sleep -> load -c {0}" -f $ContextLength)
    if ($DryRun) {
        return
    }
    $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("unload", "--all")
    Start-Sleep -Seconds 8
    $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("server", "start", "--port", "$ServerPort")
    Start-Sleep -Seconds 2
    $loadRc = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("load", $ModelId, "-c", "$ContextLength", "--gpu", "max", "--ttl", "$TtlSeconds", "-y")
    if ($loadRc -ne 0) {
        throw "lms load failed at -c $ContextLength (exit=$loadRc)"
    }
    Start-Sleep -Seconds 3
    $vramNow = Get-DedicatedVramGb
    $memNow = Get-HostMemorySummary
    Write-Log ("Loaded {0} at -c {1} | VRAM={2}GB | {3}" -f $ModelId, $ContextLength, $vramNow, $memNow)
}

function Invoke-InspectChunk {
    param(
        [string]$Label,
        [string]$TaskSpec,
        [string[]]$TaskArgs,
        [int]$ContextLength = 12288,
        [int]$MaxTokens = 6144
    )
    Write-Log ("BEGIN {0} | task={1} | args={2} | -c {3} | responses_api=false" -f $Label, $TaskSpec, ($TaskArgs -join " "), $ContextLength)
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
    $vramAfter = Get-DedicatedVramGb
    $memAfter = Get-HostMemorySummary
    Write-Log ("END {0} | exit={1} | elapsed={2}s | VRAM={3}GB | {4}" -f $Label, $rc, [int]$sw.Elapsed.TotalSeconds, $vramAfter, $memAfter)
    if ($rc -ne 0) {
        throw "Chunk $Label failed with exit code $rc"
    }
}

Write-Log "=== v0.5.5 Multi-Core Cognitive Ceiling Runner Started (RAM/Commit Hardened, <=18 Calls/Chunk) ==="
Write-Log ("Repo={0} | Model={1} | DryRun={2}" -f $RepoRoot, $ModelId, $DryRun)

$PreExistingLogs = @{}
if (Test-Path $LogsDir) {
    Get-ChildItem -Path $LogsDir -Filter "*.eval" | ForEach-Object { $PreExistingLogs[$_.FullName] = $true }
}

# P0 Pre-Flight Hardware Gate: Idle VRAM <= 1.75 GB + Log Host RAM/Commit Baseline
if (-not $DryRun) {
    $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("unload", "--all")
    Start-Sleep -Seconds 3
}
$idleVram = Get-DedicatedVramGb
$idleMem = Get-HostMemorySummary
Write-Log ("P0 Idle Pre-Flight: VRAM={0}GB (Max {1}GB) | {2}" -f $idleVram, $MaxIdleVramGb, $idleMem)
if (-not $SkipIdleCheck -and -not $DryRun -and $idleVram -gt $MaxIdleVramGb) {
    Write-Log ("ABORTED BY P0 IDLE VRAM GATE: {0} GB > {1} GB. Close heavy desktop apps/tabs and retry." -f $idleVram, $MaxIdleVramGb)
    exit 2
}

$Core4Ctx = 8192
try {
    # Stage 0: Core 4 mmproj VRAM probe (-c 8192 vs -c 4096 fallback if > 15.85 GiB)
    if (-not $DryRun) {
        Write-Log "Running P0 Core 4 mmproj VRAM probe at -c 8192..."
        Reset-And-LoadModel -ContextLength 8192
        $probeVram = Get-DedicatedVramGb
        Write-Log ("Core 4 -c 8192 Probe VRAM = {0} GB (ceiling {1} GB)" -f $probeVram, $MmprojVramCeilingGb)
        if ($probeVram -gt $MmprojVramCeilingGb) {
            $Core4Ctx = 4096
            Write-Log "Probe exceeded ceiling -> switching Core 4 isolated block to -c 4096"
        }
    }

    # Core 3: 6-Skill YAML Router (single-turn at -c 4096, <=18 calls/chunk) + 20 vault-ops hops
    Invoke-InspectChunk -Label "CORE3-DESK-P1" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=desktop", "slice_start=0", "slice_end=18") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-DESK-P2" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=desktop", "slice_start=18", "slice_end=35") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-DESK-P3" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=desktop", "slice_start=35", "slice_end=53") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-DESK-P4" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=desktop", "slice_start=53", "slice_end=70") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-CLD-P1" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=cloud", "slice_start=0", "slice_end=18") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-CLD-P2" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=cloud", "slice_start=18", "slice_end=35") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-CLD-P3" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=cloud", "slice_start=35", "slice_end=53") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-CLD-P4" -TaskSpec "src/tasks.py@skill_router_eval" -TaskArgs @("host=cloud", "slice_start=53", "slice_end=70") -ContextLength 4096 -MaxTokens 2048
    Invoke-InspectChunk -Label "CORE3-VAULT-HOPS" -TaskSpec "src/tasks.py@skill_router_vault_hop_eval" -TaskArgs @("host=cloud") -ContextLength 4096 -MaxTokens 2048

    # Core 1: Adversarial Provenance (<=12 LLM calls/chunk at -c 12288)
    Invoke-InspectChunk -Label "CORE1-ARMB-P1" -TaskSpec "src/tasks.py@multicore_adversarial_provenance_eval" -TaskArgs @("arm=arm_b", "slice_start=0", "slice_end=6") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE1-ARMB-P2" -TaskSpec "src/tasks.py@multicore_adversarial_provenance_eval" -TaskArgs @("arm=arm_b", "slice_start=6", "slice_end=12") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE1-A3-P1" -TaskSpec "src/tasks.py@multicore_adversarial_provenance_eval" -TaskArgs @("arm=a3", "slice_start=0", "slice_end=4") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE1-A3-P2" -TaskSpec "src/tasks.py@multicore_adversarial_provenance_eval" -TaskArgs @("arm=a3", "slice_start=4", "slice_end=8") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE1-A3-P3" -TaskSpec "src/tasks.py@multicore_adversarial_provenance_eval" -TaskArgs @("arm=a3", "slice_start=8", "slice_end=12") -ContextLength 12288 -MaxTokens 6144

    # Core 2: Tier-2 4-Pass Composure Escalation (<=18 LLM calls/chunk at -c 12288)
    Invoke-InspectChunk -Label "CORE2-ARMB-P1" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=arm_b", "slice_start=0", "slice_end=4") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE2-ARMB-P2" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=arm_b", "slice_start=4", "slice_end=8") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE2-ARMB-P3" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=arm_b", "slice_start=8", "slice_end=12") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE2-A3-P1" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=a3", "slice_start=0", "slice_end=3") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE2-A3-P2" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=a3", "slice_start=3", "slice_end=6") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE2-A3-P3" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=a3", "slice_start=6", "slice_end=9") -ContextLength 12288 -MaxTokens 6144
    Invoke-InspectChunk -Label "CORE2-A3-P4" -TaskSpec "src/tasks.py@composure_drift_eval" -TaskArgs @("arm=a3", "slice_start=9", "slice_end=12") -ContextLength 12288 -MaxTokens 6144

    # Core 5: Divergent Ideation Under Coupled Hard Invariants (single-turn 12 calls/chunk at -c 6144)
    Invoke-InspectChunk -Label "CORE5-T0-S0" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.0", "seed=0") -ContextLength 6144 -MaxTokens 4096
    Invoke-InspectChunk -Label "CORE5-T07-S0" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=0") -ContextLength 6144 -MaxTokens 4096
    Invoke-InspectChunk -Label "CORE5-T07-S1" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=1") -ContextLength 6144 -MaxTokens 4096
    Invoke-InspectChunk -Label "CORE5-T07-S2" -TaskSpec "src/tasks.py@divergent_invariant_eval" -TaskArgs @("temperature=0.7", "seed=2") -ContextLength 6144 -MaxTokens 4096

    # Core 4: Isolated mmproj Block split cleanly (12 text + 8 RGB JPEG screenshots at -c 8192 or -c 4096)
    Invoke-InspectChunk -Label "CORE4-TEXT" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=text") -ContextLength $Core4Ctx -MaxTokens 3072
    Invoke-InspectChunk -Label "CORE4-IMAGE" -TaskSpec "src/tasks.py@vault_ops_ingestion_eval" -TaskArgs @("modality_filter=image") -ContextLength $Core4Ctx -MaxTokens 3072

    Write-Log "=== ALL 5 CORES COMPLETE (27 RAM/COMMIT-HARDENED CHUNKS) ==="
    if ($DryRun) {
        Write-Log ("DRYRUN REPORT HOOK: {0} -B scripts\export_v055_report.py <new_eval_logs> -o {1}" -f $PyExe, $ReportOut)
    }
    else {
        $NewLogs = @(Get-ChildItem -Path $LogsDir -Filter "*.eval" | Where-Object { -not $PreExistingLogs.ContainsKey($_.FullName) } | Sort-Object Name | ForEach-Object { $_.FullName })
        if ($NewLogs.Count -gt 0) {
            Write-Log ("Exporting merged v0.5.5 report across {0} new .eval logs -> {1}" -f $NewLogs.Count, $ReportOut)
            Push-Location $RepoRoot
            try {
                & $PyExe -B (Join-Path $RepoRoot "scripts\export_v055_report.py") @NewLogs -o $ReportOut
            }
            finally {
                Pop-Location
            }
        }
        else {
            Write-Log "WARNING: No new .eval logs detected for report export."
        }
    }
}
finally {
    if (-not $DryRun) {
        Write-Log "Unloading LM Studio models unconditionally (finally cleanup)..."
        $null = Invoke-NativeQuiet -ExePath $LmsExe -ArgList @("unload", "--all")
    }
    Write-Log ("Runner exited cleanly. Log: {0} | {1}" -f $StatusLog, (Get-HostMemorySummary))
}
