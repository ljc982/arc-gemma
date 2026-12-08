param(
  [string]$Url = "http://127.0.0.1:8080/",
  [string]$Out = "docs/assets/dashboard.png",
  [int]$Width = 1600,
  [int]$Height = 1500
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$chrome = @(
  "C:\Program Files\Google\Chrome\Application\chrome.exe",
  "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $chrome) { throw "Chrome or Edge not found" }

$full = Join-Path $root $Out
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $full) | Out-Null
& $chrome --headless=new --disable-gpu --hide-scrollbars `
  "--window-size=$Width,$Height" --virtual-time-budget=9000 `
  "--screenshot=$full" $Url 2>&1 | Select-Object -Last 3
Get-Item $full | Select-Object FullName, @{n='KB';e={[math]::Round($_.Length/1KB,1)}}
