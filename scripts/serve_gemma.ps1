<#
.SYNOPSIS
    Starts (or restarts) the local llama.cpp server for asaf-berreby-gemma on RTX 4090.
.DESCRIPTION
    Serves outputs\asaf-berreby-gemma-Q4_K_M.gguf on http://127.0.0.1:18025 with:
      - Full 131072 (128K) unified KV context so OpenCode/T3 Code prompts (~32K+ tokens) fit comfortably
      - Flash Attention + Q8_0 KV cache for low VRAM usage (~2.7 GB / 24 GB)
      - --reasoning off so Gemma 4 skips slow base-model thinking blocks and uses its fine-tuned persona directly
      - --jinja for OpenAI-compatible tool calling
#>
[CmdletBinding()]
param(
    [string]$LlamaServer = "D:\Coding_projects\gemma_4_local_setup\tools\llama.cpp\llama-server.exe",
    [string]$ModelPath   = "",
    [string]$BindHost    = "127.0.0.1",
    [int]$Port           = 18025,
    [int]$CtxSize        = 131072,
    [string]$Alias       = "asaf-berreby-gemma",
    [switch]$Foreground
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path $PSScriptRoot -Parent
if (-not $ModelPath) {
    $ModelPath = Join-Path $RepoRoot "outputs\asaf-berreby-gemma-Q4_K_M.gguf"
}

if (-not (Test-Path $LlamaServer)) {
    throw "llama-server.exe not found at: $LlamaServer"
}
if (-not (Test-Path $ModelPath)) {
    throw "GGUF model not found at: $ModelPath"
}

# Stop any existing llama-server bound to the target port
$existing = Get-CimInstance Win32_Process -Filter "Name = 'llama-server.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "--port\s+$Port\b" }
foreach ($p in $existing) {
    Write-Host "Stopping existing llama-server PID=$($p.ProcessId) on port $Port..."
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
if ($existing) { Start-Sleep -Milliseconds 600 }

$argTokens = @(
    "-m", "`"$ModelPath`"",
    "--host", $BindHost,
    "--port", $Port,
    "-ngl", "99",
    "--ctx-size", $CtxSize,
    "--kv-unified",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--reasoning", "off",
    "--alias", $Alias,
    "--jinja",
    "--temp", "0.7",
    "--top-p", "0.9",
    "--top-k", "50",
    "--repeat-penalty", "1.05"
)

if ($Foreground) {
    Write-Host "Starting llama-server in foreground on http://${BindHost}:${Port} (ctx=$CtxSize)..."
    $plainArgs = $argTokens | ForEach-Object { $_.Trim('"') }
    & $LlamaServer @plainArgs
    exit $LASTEXITCODE
}

$logPath = Join-Path (Split-Path $ModelPath -Parent) "llama-server.log"
$cmdLine = "cmd.exe /c `"`"$LlamaServer`" $($argTokens -join ' ') > `"$logPath`" 2>&1`""

$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
    ShowWindow = [uint16]0
}
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine                = $cmdLine
    CurrentDirectory           = (Split-Path $PSScriptRoot -Parent)
    ProcessStartupInformation  = $startup
}
if ($res.ReturnValue -ne 0) {
    throw "Failed to launch detached llama-server (Win32_Process.Create ReturnValue=$($res.ReturnValue))"
}

Write-Host "Launched detached llama-server wrapper (PID=$($res.ProcessId)); waiting for http://${BindHost}:${Port}/health ..."
$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $health = Invoke-RestMethod -Uri "http://${BindHost}:${Port}/health" -TimeoutSec 2
        if ($health.status -eq "ok") {
            $ready = $true
            break
        }
    } catch {}
}

if (-not $ready) {
    Write-Error "llama-server did not become healthy within 20s. Tail of ${logPath}:"
    if (Test-Path $logPath) { Get-Content $logPath -Tail 30 }
    exit 1
}

$serverProc = Get-CimInstance Win32_Process -Filter "Name = 'llama-server.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "--port\s+$Port\b" } | Select-Object -First 1
$props = Invoke-RestMethod -Uri "http://${BindHost}:${Port}/props" -TimeoutSec 5

Write-Host "Ready! PID=$($serverProc.ProcessId) | URL=http://${BindHost}:${Port} | Alias=$($props.model_alias) | Slots=$($props.total_slots) | Ctx=$($props.default_generation_settings.n_ctx) | Log=$logPath"
