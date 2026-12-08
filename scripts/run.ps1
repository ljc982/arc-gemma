param(
  [string]$Model = "",
  [string]$Mtp = "",
  [string]$EngineDir = "",
  [string]$ModelsDir = "",
  [int]$Ctx = 8192,
  [int]$Ubatch = 512,
  [int]$Port = 8080,
  [switch]$Open,
  [string]$Extra = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$args = @("serve", "--ctx", $Ctx, "--ubatch", $Ubatch, "--port", $Port)
if ($Model)     { $args += @("--model", $Model) }
if ($Mtp)       { $args += @("--mtp", $Mtp) }
if ($EngineDir) { $args += @("--engine-dir", $EngineDir) }
if ($ModelsDir) { $args += @("--models-dir", $ModelsDir) }
if ($Open)      { $args += "--open" }
if ($Extra)     { $args += @("--extra", $Extra) }

python -m arc @args
