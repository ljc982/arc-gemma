param(
  [string]$ModelsDir = "",
  [string]$EngineDir = "",
  [int]$Pp = 512,
  [int]$Tg = 128,
  [switch]$Ppl,
  [string]$Calibration = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not $ModelsDir) { $ModelsDir = Join-Path (Split-Path -Parent $root) "models" }
if (-not $EngineDir) {
  $EngineDir = @(
    (Join-Path (Split-Path -Parent $root) "llama.cpp-0.9.0"),
    (Join-Path $root "llama.cpp")
  ) | Where-Object { Test-Path $_ } | Select-Object -First 1
}

$packs = Get-ChildItem $ModelsDir -Filter "*arc*.gguf" | Sort-Object Length
foreach ($p in $packs) {
  Write-Host "=== $($p.Name) ===" -ForegroundColor Green
  python -m arc bench --model $p.FullName --engine-dir $EngineDir --pp $Pp --tg $Tg
  if ($Ppl -and $Calibration) {
    python -m arc ppl --model $p.FullName --engine-dir $EngineDir --text $Calibration --ctx 2048 --chunks 4
  }
}
