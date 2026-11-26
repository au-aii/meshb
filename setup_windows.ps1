# meshb setup for Windows (RTX GPU).
# In PowerShell, inside this folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Creates .venv, installs PyTorch with CUDA and the other libraries, then runs scripts\check_env.py.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Python (3.10 - 3.13). Prefer the "py" launcher.
if (Get-Command py -ErrorAction SilentlyContinue) {
    $base = "py"; $baseArgs = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $base = "python"; $baseArgs = @()
} else {
    Write-Host "Python not found. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add to PATH'), then rerun." -ForegroundColor Red
    exit 1
}
& $base @baseArgs --version

# 2. Virtual environment
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $base @baseArgs -m venv .venv
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# 3. Pick the PyTorch CUDA build from the driver's CUDA version (nvidia-smi)
$cu = "cpu"
$smi = ""
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { $smi = (& nvidia-smi) -join "`n" }
if ($smi -match "CUDA Version:\s*([0-9]+)\.([0-9]+)") {
    $maj = [int]$Matches[1]; $min = [int]$Matches[2]
    if ($maj -ge 13) { $cu = "cu130" }
    elseif ($maj -eq 12 -and $min -ge 8) { $cu = "cu128" }
    elseif ($maj -eq 12 -and $min -ge 6) { $cu = "cu126" }
    else { Write-Host "Driver CUDA $maj.$min is old. Update the NVIDIA driver, then rerun." -ForegroundColor Yellow }
    Write-Host "Driver supports CUDA $maj.$min -> torch build $cu"
} else {
    Write-Host "nvidia-smi not found: installing the CPU build of torch." -ForegroundColor Yellow
}
& $py -m pip install torch --index-url "https://download.pytorch.org/whl/$cu"

# 4. The rest
& $py -m pip install gmsh numpy scipy matplotlib

# 5. Check
& $py scripts\check_env.py
