param(
  [string]$EngineDir = "",
  [string]$ModelsDir = "",
  [switch]$BuildVulkan,
  [switch]$Install
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "arc-gemma setup" -ForegroundColor Green

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
  throw "Python 3.10+ is required"
}
Write-Host ("python: " + (python --version))

if ($Install) {
  python -m pip install -e .
}

if (-not $EngineDir) {
  $candidates = @(
    (Join-Path $root "llama.cpp"),
    (Join-Path (Split-Path -Parent $root) "llama.cpp-0.9.0")
  )
  $EngineDir = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $EngineDir) {
  $EngineDir = Join-Path $root "llama.cpp"
}

if ($BuildVulkan) {
  if (-not (Test-Path (Join-Path $EngineDir "CMakeLists.txt"))) {
    git clone https://github.com/ggml-org/llama.cpp $EngineDir
  }
  Push-Location $EngineDir
  cmake -S . -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build build-vulkan --config Release -j
  Pop-Location
}

if (-not $ModelsDir) {
  $ModelsDir = Join-Path (Split-Path -Parent $root) "models"
}

$args = @("doctor", "--engine-dir", $EngineDir, "--models-dir", $ModelsDir)
python -m arc @args
Write-Host ""
Write-Host "Next:" -ForegroundColor Green
Write-Host "  python -m arc pack --source <source.gguf> --profile speed --engine-dir `"$EngineDir`""
Write-Host "  python -m arc serve --model <pack.gguf> --mtp <mtp.gguf> --engine-dir `"$EngineDir`" --open"
