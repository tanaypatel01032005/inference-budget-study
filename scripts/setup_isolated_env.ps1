# Isolated Windows environment setup (keeps venv, pip, temp, and HF caches inside repo)
param(
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"

function Resolve-Python {
    param([string]$Explicit)
    if ($Explicit) {
        if (-not (Test-Path $Explicit)) { throw "Specified Python not found: $Explicit" }
        return @{ Cmd = $Explicit; PrefixArgs = @() }
    }

    # 1. Try Windows py launcher for supported Python versions (3.10-3.12 have prebuilt wheels)
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($ver in @("-3.11", "-3.10", "-3.12", "-3")) {
            try {
                $out = & $pyLauncher.Source $ver -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $out -and ($out -notmatch "WindowsApps")) {
                    return @{ Cmd = $out.Trim(); PrefixArgs = @() }
                }
            } catch {}
        }
    }

    # 2. Try python on PATH (excluding Microsoft Store stub)
    foreach ($cmd in (Get-Command python -All -ErrorAction SilentlyContinue)) {
        if ($cmd.Source -and ($cmd.Source -notmatch "WindowsApps")) {
            try {
                $out = & $cmd.Source -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $out) {
                    return @{ Cmd = $out.Trim(); PrefixArgs = @() }
                }
            } catch {}
        }
    }

    # 3. Probe common Windows Python/Conda install locations
    $patterns = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "C:\Python311\python.exe",
        "C:\Python310\python.exe",
        "$env:USERPROFILE\miniconda3\python.exe",
        "$env:USERPROFILE\anaconda3\python.exe",
        "C:\ProgramData\miniconda3\python.exe",
        "C:\ProgramData\anaconda3\python.exe"
    )
    foreach ($p in $patterns) {
        if (Test-Path $p) {
            return @{ Cmd = $p; PrefixArgs = @() }
        }
    }

    return $null
}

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

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $pyInfo = Resolve-Python -Explicit $PythonExe
    if (-not $pyInfo) {
        Write-Host ""
        Write-Host "ERROR: No real Python interpreter found on this machine (only the Microsoft Store stub)." -ForegroundColor Red
        Write-Host "Install Python 3.11 first via PowerShell:"
        Write-Host "  winget install -e --id Python.Python.3.11"
        Write-Host "Or pass an existing Python path explicitly:"
        Write-Host "  powershell -ExecutionPolicy Bypass -File scripts/setup_isolated_env.ps1 -PythonExe 'C:\path\to\python.exe'"
        exit 1
    }
    Write-Host "Using base Python: $($pyInfo.Cmd)"
    Write-Host "Creating isolated venv at $VenvDir..."
    & $pyInfo.Cmd @($pyInfo.PrefixArgs + @("-m", "venv", $VenvDir))
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        throw "Failed to create venv at $VenvDir"
    }
} else {
    Write-Host "Using existing isolated venv at $VenvDir"
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }

& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "requirements.txt install failed" }

& $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw "PyTorch CUDA install failed" }

& $VenvPython -m pip install transformers accelerate bitsandbytes
if ($LASTEXITCODE -ne 0) { throw "Hugging Face packages install failed" }

Write-Host "`nVerifying isolated environment..."
& $VenvPython -c "import sys, torch; print('Python:', sys.executable); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
& $VenvPython -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "pytest failed" }

Write-Host "`nIsolated environment ready at $VenvDir (all caches under $CacheRoot)."
