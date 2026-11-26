# meshb：FEM評価器だけで学ぶメッシュサイズ予測（2D試作）

形状と荷重から「どこを細かく切るべきか」を予測するモデルB の最小パイプライン。
教師ラベルも採点もFEMから作るので、人が切ったメッシュは一切使わない。

研究計画：https://claude.ai/artifact/Vd3Yo4u11x93B8Z7nHJEfR

## 何をしているか

```
形状と荷重を生成（geometry.py）
  ├─ 適応細分化（ZZ誤差推定）で教師サイズ場を作る（evaluator.amr）
  ├─ 非常に細かいメッシュで参照解を作る（evaluator.reference、約4万要素）
  └─ 入力画像にする（raster.py：形状SDF・固定辺・荷重・座標の7ch、64x128）
        ↓
モデルB（U-Net）が対数サイズ場を予測（model.py）
        ↓
評価器：同じ要素数（既定2000）でGmshが切る → FEMを1回解く → 参照解と比べる（evaluator.py）
```

- 問題設定：2 x 1 の板、左辺固定、右辺に一様な引張（向きは ±45° でランダム）、E = 1、ν = 0.3 の平面応力
- 訓練の形状：穴 1〜3 個。未知の特徴のテスト（ood）：辺の切り欠き 1〜2 個＋穴 0〜1 個
- 指標：
  - ピーク応力誤差（`qoi_err`）：穴や切り欠きの近くの最大ミーゼス応力の相対誤差
  - エネルギー誤差（`energy_err`）：エネルギーノルムの相対誤差
  - GapClosed ＝（均一メッシュの誤差 − 手法の誤差）／（均一メッシュの誤差 − 適応細分化の誤差）

## 動かし方

```bash
pip install gmsh numpy scipy matplotlib torch
# Linux では gmsh に libglu1-mesa が要ることがある

python scripts/make_dataset.py --family holes   --n 50  --seed0 500000 --out data/test.npz
python scripts/make_dataset.py --family notches --n 40  --seed0 900000 --out data/ood.npz
python scripts/make_dataset.py --family holes   --n 280 --seed0 0      --out data/train.npz
python scripts/train.py    --data data/train.npz --out runs/unet16_s0 --epochs 60 --seed 0
python scripts/evaluate.py --run runs/unet16_s0 --data data/test.npz data/ood.npz
```

所要時間の目安（2コアCPU）：データ生成は1問あたり約2.6秒、訓練は1エポック約8秒（280問）。
RTX 4070 Ti なら訓練は数十倍速くなる。データ生成はCPU依存なので、コア数ぶん `--workers` を増やす。

Colab：このフォルダをアップロードし、上と同じコマンドを `!` 付きで実行する（GPUランタイムなら訓練が自動でCUDAを使う）。

## Windows（RTX GPU）で動かす

PowerShell でこのフォルダに入り、次の順に実行する。

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1   # .venv を作り、CUDA版PyTorchなどを入れて動作確認
powershell -ExecutionPolicy Bypass -File .\run_e8.ps1          # 次の実験 E8（約30分の見込み、GPUならもっと短い）
```

- `setup_windows.ps1` は `nvidia-smi` が示すドライバのCUDAバージョンから、PyTorchの版（cu130 / cu128 / cu126）を自動で選ぶ。
- 最後の `check_env.py` で `GPU  NVIDIA GeForce RTX 4070 Ti ...` と出れば成功。`GPU none` と出たらCPU版が入っている。
- 個別に動かすときは `.venv\Scripts\python.exe scripts\train.py ...` のように venv の Python を使う。
- 結果の集計：`.venv\Scripts\python.exe scripts\summarize.py unet16_w30 unet16_w30_fl4`

## 研究の進め方

Claude Code でこのフォルダを開き、`/research-goal` を実行すると、1変数ずつのA/B実験を1つ進めて
`experiments/LOG.md` に記録する。
