# Live2D Parts Studio PoC launcher (Windows PowerShell 5.1+ compatible)
#   .\scripts\l2d.ps1 env                         # Phase 0 environment check
#   .\scripts\l2d.ps1 test                        # pytest + viewer coordinate tests
#   .\scripts\l2d.ps1 bench   hukseol [models] [devices]
#   .\scripts\l2d.ps1 parse   hukseol [device]    # See-through automatic parser
#   .\scripts\l2d.ps1 export  hukseol sam2.1_small__cuda
#   .\scripts\l2d.ps1 viewer  [port]              # http://127.0.0.1:8765/
#   .\scripts\l2d.ps1 sheets  hukseol             # comparison / overview images + benchmark summary.md
param([Parameter(Position=0)][string]$Cmd = "help", [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$cfgPath = Join-Path $Root "local.json"
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (Test-Path $cfgPath) {
    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
    if ($cfg.python) { $Py = $cfg.python; if (-not [System.IO.Path]::IsPathRooted($Py)) { $Py = Join-Path $Root $Py } }
}
if (-not (Test-Path $Py)) { Write-Error "Python not found: $Py  (copy local.example.json to local.json and edit)" }
$env:PYTHONWARNINGS = "ignore"

function Arg($i, $default) { if ($Rest -and $Rest.Count -gt $i) { return $Rest[$i] } return $default }

switch ($Cmd) {
    "env"    { & $Py (Join-Path $Root "scripts\verify_env.py") --out (Join-Path $Root "docs\00-environment.result.json") }
    "test"   { Push-Location (Join-Path $Root "backend"); & $Py -m pytest -q; Pop-Location; node (Join-Path $Root "tools\poc-viewer\coords.test.mjs") }
    "bench"  { & $Py (Join-Path $Root "scripts\benchmark.py") --character (Arg 0 "hukseol") --models (Arg 1 "sam2.1_tiny,sam2.1_small,mobilesam") --devices (Arg 2 "cuda,cpu") }
    "parse"  { & $Py (Join-Path $Root "scripts\run_parser.py") --character (Arg 0 "hukseol") --device (Arg 1 "auto") }
    "export" { & $Py (Join-Path $Root "scripts\export_parts.py") --character (Arg 0 "hukseol") --sam-run (Arg 1 "sam2.1_small__cuda") --parser-run (Arg 2 "seethrough_parser__cuda") }
    "sheets" {
        $c = Arg 0 "hukseol"
        & $Py (Join-Path $Root "scripts\summarize.py") --character $c
        & $Py (Join-Path $Root "scripts\parser_classmap.py") --character $c
        & $Py (Join-Path $Root "scripts\parts_overview.py") --character $c
        & $Py (Join-Path $Root "scripts\compare_sheet.py") --character $c --runs "sam2.1_tiny__cuda,sam2.1_small__cuda,mobilesam__cuda,seethrough_parser__cuda,final" --out compare_all.png
    }
    "viewer" { Push-Location (Join-Path $Root "backend"); try { & $Py -m app.server --port (Arg 0 "8765") } finally { Pop-Location } }
    default  { Get-Content $PSCommandPath -TotalCount 8 | Select-Object -Skip 1 }
}
