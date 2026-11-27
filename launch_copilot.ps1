<#
.SYNOPSIS
    One-Click Read-Only Copilot Launcher (Wave 4 Pro Web App + Wave 3 Telegram Copilot).
.DESCRIPTION
    Starts, checks, or stops the READ-ONLY monitoring services for Stock Engine Pro V3:
      1) Command Center Web App (FastAPI + SSE + Dark-Mode 6-Tab PWA on port 5050)
      2) Telegram Copilot (30s Pinned Dashboard + Priority Alerts + Daily/Weekly Scheduler)
    SAFETY: Never starts, stops, or mutates daytrade-bot, swing trading, or broker orders.
.EXAMPLE
    .\launch_copilot.ps1 -Action start
    .\launch_copilot.ps1 -Action status
    .\launch_copilot.ps1 -Action stop
#>
param(
    [ValidateSet("start", "stop", "status")]
    [string]$Action = "start",
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 5050,
    [switch]$WebOnly,
    [ValidateSet("hybrid", "en", "mm")]
    [string]$Lang = "hybrid"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$StateFile = Join-Path $RepoRoot "data\copilot_launcher.json"
$LogDir = Join-Path $RepoRoot "logs"
$PythonExe = (Get-Command python -ErrorAction Stop).Source

function Read-LauncherState {
    if (Test-Path $StateFile) {
        try {
            return (Get-Content $StateFile -Raw -Encoding UTF8 | ConvertFrom-Json)
        } catch {
            return $null
        }
    }
    return $null
}

function Save-LauncherState([hashtable]$Obj) {
    $parent = Split-Path -Parent $StateFile
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $Obj | ConvertTo-Json -Depth 4 | Set-Content -Path $StateFile -Encoding UTF8
}

function Test-PidAlive([int]$ProcId) {
    if ($ProcId -le 0) { return $false }
    return [bool](Get-Process -Id $ProcId -ErrorAction SilentlyContinue)
}

function Get-LanIp {
    try {
        $ip = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.PrefixOrigin -ne "WellKnown" } |
            Select-Object -First 1 -ExpandProperty IPAddress
        return $ip
    } catch {
        return $null
    }
}

if ($Action -eq "status") {
    $st = Read-LauncherState
    if (-not $st) {
        Write-Host "[COPILOT] No running services recorded."
        exit 0
    }
    foreach ($svc in @("web_app", "telegram_copilot")) {
        $entry = $st.$svc
        if ($entry -and $entry.pid) {
            $alive = Test-PidAlive ([int]$entry.pid)
            $label = if ($alive) { "RUNNING" } else { "STOPPED" }
            Write-Host ("[COPILOT] {0,-18} {1,-8} PID={2}  log={3}" -f $svc, $label, $entry.pid, $entry.log)
        } else {
            Write-Host ("[COPILOT] {0,-18} NOT_STARTED" -f $svc)
        }
    }
    if ($st.port) {
        Write-Host "[COPILOT] Local URL: http://localhost:$($st.port)"
        $lan = Get-LanIp
        if ($lan) { Write-Host "[COPILOT] LAN URL:   http://${lan}:$($st.port)" }
    }
    exit 0
}

if ($Action -eq "stop") {
    $st = Read-LauncherState
    if (-not $st) {
        Write-Host "[COPILOT] Nothing to stop."
        exit 0
    }
    foreach ($svc in @("web_app", "telegram_copilot")) {
        $entry = $st.$svc
        if ($entry -and $entry.pid -and (Test-PidAlive ([int]$entry.pid))) {
            Stop-Process -Id ([int]$entry.pid) -Force -ErrorAction SilentlyContinue
            Write-Host "[COPILOT] Stopped $svc (PID=$($entry.pid))"
        }
    }
    if (Test-Path $StateFile) { Remove-Item $StateFile -Force -ErrorAction SilentlyContinue }
    Write-Host "[COPILOT] All read-only copilot services stopped (trading bots untouched)."
    exit 0
}

# Action == start
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
$existing = Read-LauncherState
$state = @{
    started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    port = $Port
    host = $BindHost
}

if ($existing -and $existing.web_app -and (Test-PidAlive ([int]$existing.web_app.pid))) {
    Write-Host "[COPILOT] web_app already running (PID=$($existing.web_app.pid))"
    $state["web_app"] = @{ pid = [int]$existing.web_app.pid; log = $existing.web_app.log }
} else {
    $webOut = Join-Path $LogDir "web_app.log"
    $webErr = Join-Path $LogDir "web_app.err.log"
    $webProc = Start-Process -FilePath $PythonExe `
        -ArgumentList @("web_api.py") `
        -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $webOut `
        -RedirectStandardError $webErr `
        -WindowStyle Hidden `
        -PassThru
    $state["web_app"] = @{ pid = $webProc.Id; log = $webOut; err = $webErr }
    Write-Host "[COPILOT] Started Wave 4 Web App (PID=$($webProc.Id)) -> $webOut"
}

if (-not $WebOnly) {
    if ($existing -and $existing.telegram_copilot -and (Test-PidAlive ([int]$existing.telegram_copilot.pid))) {
        Write-Host "[COPILOT] telegram_copilot already running (PID=$($existing.telegram_copilot.pid))"
        $state["telegram_copilot"] = @{ pid = [int]$existing.telegram_copilot.pid; log = $existing.telegram_copilot.log }
    } else {
        $tgOut = Join-Path $LogDir "telegram_copilot.log"
        $tgErr = Join-Path $LogDir "telegram_copilot.err.log"
        $tgProc = Start-Process -FilePath $PythonExe `
            -ArgumentList @("telegram_copilot.py", "--poll", "--lang", $Lang) `
            -WorkingDirectory $RepoRoot `
            -RedirectStandardOutput $tgOut `
            -RedirectStandardError $tgErr `
            -WindowStyle Hidden `
            -PassThru
        $state["telegram_copilot"] = @{ pid = $tgProc.Id; log = $tgOut; err = $tgErr }
        Write-Host "[COPILOT] Started Wave 3 Telegram Copilot + Scheduler (PID=$($tgProc.Id)) -> $tgOut"
    }
}

Save-LauncherState $state
Write-Host "[COPILOT] Command Center (READ-ONLY): http://localhost:$Port"
$lanIp = Get-LanIp
if ($lanIp) {
    Write-Host "[COPILOT] Phone / Home Wi-Fi URL:     http://${lanIp}:$Port"
}
Write-Host "[COPILOT] Check status: .\launch_copilot.ps1 -Action status | Stop: .\launch_copilot.ps1 -Action stop"
