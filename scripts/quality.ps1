param(
  [string]$ModelsDir = "",
  [string]$EngineDir = "",
  [string]$Text = "docs/ppl.txt",
  [int]$Ctx = 2048,
  [int]$Chunks = 4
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

$packs = Get-ChildItem $ModelsDir -Filter "gemma4-26b-a4b-arc*.gguf" | Sort-Object Length
foreach ($p in $packs) {
  $ncmoe = if ($p.Name -match "arcspeed-lite|arciq|arc") { 0 } else { 14 }
  $out = "bench/results/ppl-$($p.BaseName).json"
  Write-Host "=== PPL $($p.Name) ===" -ForegroundColor Green
  python -m arc ppl --model $p.FullName --engine-dir $EngineDir --text $Text `
    --ctx $Ctx --chunks $Chunks --ncmoe $ncmoe --out $out
}
