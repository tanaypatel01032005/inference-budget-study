# Isolated Windows environment setup (keeps venv, pip, temp, and HF caches inside repo)
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CacheRoot = Join-Path $RepoRoot ".cache"
$VenvDir = Join-Path $RepoRoot "venv"

$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:HF_HUB_CACHE = Join-Path $CacheRoot "huggingface\hub"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:TEMP = Join-Path $CacheRoot "tmp"
$env:PYTHONNOUSERSITE = "1"

New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR, $env:HF_HUB_CACHE, $env:TORCH_HOME, $env:TMP | Out-Null

if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    Write-Host "Creating isolated venv at $VenvDir..."
    python -m venv $VenvDir
} else {
    Write-Host "Using existing isolated venv at $VenvDir"
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
& $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
& $VenvPython -m pip install transformers accelerate bitsandbytes

Write-Host "`nVerifying isolated environment..."
& $VenvPython -c "import sys, torch; print('Python:', sys.executable); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
& $VenvPython -m pytest -q
Write-Host "`nIsolated environment ready at $VenvDir (all caches under $CacheRoot)."
