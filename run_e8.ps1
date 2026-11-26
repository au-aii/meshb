# E8: weight the loss near holes / notches, to help model B copy the sharp teacher fields (w = 30, 100).
# In PowerShell, inside this folder, after setup_windows.ps1:
#   powershell -ExecutionPolicy Bypass -File .\run_e8.ps1
# Then record the summary in experiments\LOG.md (or run /research-goal in Claude Code).

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$lambda = 4

foreach ($w in 30, 100) {
    if (-not (Test-Path "data\train_w$w.npz")) {
        uv run python scripts\relabel.py --data data\train.npz --feature-weight $w --out "data\train_w$w.npz"
    }
    foreach ($s in 0, 1, 2) {
        $run = "runs\unet16_w${w}_fl${lambda}_s$s"
        uv run python scripts\train.py --data "data\train_w$w.npz" --out $run --epochs 60 --seed $s --feature-loss-weight $lambda
        uv run python scripts\evaluate.py --run $run --data data\test_w3.npz data\ood_w3.npz --figure 0
    }
}

# Compare with the same teachers trained without the weighted loss (E6, E7; results.json are in the repo)
uv run python scripts\summarize.py unet16_w30 "unet16_w30_fl$lambda" unet16_w100 "unet16_w100_fl$lambda"
