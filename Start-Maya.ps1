$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
& (Join-Path $PSScriptRoot '.venv/Scripts/python.exe') -u (Join-Path $PSScriptRoot 'maya.py') @args
exit $LASTEXITCODE
