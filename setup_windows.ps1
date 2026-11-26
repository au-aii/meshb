# meshb setup for Windows (RTX GPU), with uv.
# In PowerShell, inside this folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Installs the dependencies into .venv (CUDA build of PyTorch), fetches the v0.1 datasets
# from the data-v0.1 branch if data\ is empty, and runs scripts\check_env.py.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv not found. Install it, open a new PowerShell, then rerun:" -ForegroundColor Red
    Write-Host '  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}

# The CUDA 12.8 build of torch needs a driver that supports CUDA 12.8+.
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $smi = (& nvidia-smi) -join "`n"
    if ($smi -match "CUDA Version:\s*([0-9]+)\.([0-9]+)") {
        $maj = [int]$Matches[1]; $min = [int]$Matches[2]
        Write-Host "NVIDIA driver supports CUDA $maj.$min"
        if ($maj -lt 12 -or ($maj -eq 12 -and $min -lt 8)) {
            Write-Host "Update the NVIDIA driver (CUDA 12.8+ needed for the cu128 build), or change the index in pyproject.toml." -ForegroundColor Yellow
        }
    }
} else {
    Write-Host "nvidia-smi not found: torch will install but run on the CPU." -ForegroundColor Yellow
}

uv sync

if (-not (Test-Path "data\train.npz")) {
    Write-Host "Fetching datasets (data-v0.1 branch)..."
    git fetch origin data-v0.1
    git archive --format=zip -o data_v0.1.zip origin/data-v0.1 data
    Expand-Archive data_v0.1.zip -DestinationPath . -Force
    Remove-Item data_v0.1.zip
}

uv run python scripts\check_env.py
