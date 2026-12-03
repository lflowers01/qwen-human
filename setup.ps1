[CmdletBinding()]
param(
    [switch]$SkipTrain,
    [switch]$SkipVision,
    [switch]$WithWslSandbox,
    [string]$BaseModelPath = ""
)

$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true  # stop on a failed uv/python/ollama step
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

Write-Host "==> [1/6] Ensuring Python 3.12 virtual environment (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv .venv --python 3.12
    } else {
        python -m venv .venv
    }
}

Write-Host "==> [2/6] Installing Python dependencies..." -ForegroundColor Cyan
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
} else {
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}

Write-Host "==> [3/6] Downloading pinned Qwen3 tokenizer (qwen-tokenizer.json)..." -ForegroundColor Cyan
if (-not (Test-Path "qwen-tokenizer.json")) {
    $Revision = (Get-Content "qwen-tokenizer-revision.txt" -Raw).Trim()
    .\.venv\Scripts\python.exe -c @"
from pathlib import Path
from huggingface_hub import hf_hub_download
downloaded = hf_hub_download('Qwen/Qwen3-4B-Instruct-2507', 'tokenizer.json', revision='$Revision')
Path('qwen-tokenizer.json').write_bytes(Path(downloaded).read_bytes())
print('Saved qwen-tokenizer.json')
"@
}

Write-Host "==> [4/6] Locating or downloading base Qwen3-4B-Instruct-2507-Q4_K_M.gguf..." -ForegroundColor Cyan
$DefaultLmStudio = Join-Path $env:USERPROFILE ".lmstudio\models\lmstudio-community\Qwen3-4B-Instruct-2507-GGUF\Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
$LocalBase = Join-Path $RepoRoot "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

if ($BaseModelPath -and (Test-Path $BaseModelPath)) {
    $ResolvedBase = (Resolve-Path $BaseModelPath).Path
} elseif (Test-Path $LocalBase) {
    $ResolvedBase = $LocalBase
} elseif (Test-Path $DefaultLmStudio) {
    $ResolvedBase = $DefaultLmStudio
} else {
    Write-Host "Downloading lmstudio-community/Qwen3-4B-Instruct-2507-GGUF (~2.5 GB)..."
    .\.venv\Scripts\python.exe -c @"
from huggingface_hub import hf_hub_download
path = hf_hub_download('lmstudio-community/Qwen3-4B-Instruct-2507-GGUF', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', local_dir='.')
print('Downloaded:', path)
"@
    $ResolvedBase = $LocalBase
}

Write-Host "==> [5/6] Building Qwen3-4B-Maya.gguf & registering Ollama models..." -ForegroundColor Cyan
if (-not $SkipTrain -and -not (Test-Path "Qwen3-4B-Maya.gguf")) {
    $env:PYTHONUTF8 = "1"
    .\.venv\Scripts\python.exe -X utf8 -u train-4b.py --epochs 6 --lr 0.00075 --rank 28 --source "$ResolvedBase"
}

if (Test-Path "Qwen3-4B-Maya.gguf") {
    ollama create qwen-maya-4b-weights -f Weights-4B.Modelfile
    ollama create qwen-maya-4b -f Maya-4B.Modelfile
} else {
    Write-Warning "Qwen3-4B-Maya.gguf was not found; skipped Ollama creation for qwen-maya-4b."
}

if (-not $SkipVision) {
    Write-Host "Pulling vision model qwen3-vl:2b-instruct-q4_K_M for optional screen feed..."
    ollama pull qwen3-vl:2b-instruct-q4_K_M
}

if ($WithWslSandbox) {
    Write-Host "==> [6/6] Provisioning WSL2 Ubuntu-22.04 isolated script sandbox..." -ForegroundColor Cyan
    $WslScript = (wsl.exe -d Ubuntu-22.04 -- wslpath -a ($RepoRoot -replace '\\', '/')).Trim() + "/setup-wsl-sandbox.sh"
    wsl.exe -d Ubuntu-22.04 -- bash -lc "sed -i 's/\r$//' '$WslScript' && bash '$WslScript'"
} else {
    Write-Host "==> [6/6] Skipping WSL2 sandbox setup (pass -WithWslSandbox to install it)." -ForegroundColor DarkGray
}

Write-Host "`nRunning verification smoke checks..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe check-runtime.py
.\.venv\Scripts\python.exe check-tui.py
.\.venv\Scripts\python.exe check-agency.py

Write-Host "`nSetup complete. Launch Maya with: .\.venv\Scripts\python.exe maya.py" -ForegroundColor Green
