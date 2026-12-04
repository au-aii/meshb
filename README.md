# meshb — 形状と荷重から有限要素メッシュの細かさを予測する

穴のある板に力を加えたとき、どこを細かく分割すれば、穴の周りの応力と板全体のたわみを少ない要素で求められるかを調べています。教師となるメッシュの細かさは、複数の候補を有限要素法（FEM）で解いて選びます。3D非線形曲げの成果は以下の論文草稿に、2D試作の実行手順はこのページの後半にあります。

研究計画：https://claude.ai/artifact/Vd3Yo4u11x93B8Z7nHJEfR

- [実写真の平座金から学習メッシュとFEM応力図を作る](docs/photo_plate.md)。寸法・固定辺・荷重を指定し、写真から取り出した輪郭で一様分割と比較できます。

- 研究の概要（動機・嬉しさ・先行研究と位置づけ・これまでの結果）：[docs/research_overview.md](docs/research_overview.md)
- [3D非線形曲げの論文草稿と再現手順](docs/paper_draft.md)。未使用の板での応力精度、設計試験の結果、学習器と比較表を再現する手順を掲載しています。
- 先行研究の調査：[docs/related_work.md](docs/related_work.md)
- [3Dコンロッドでの検証](docs/rod-study/README.md)では、同じCADで荷重を変え、学習で切ったメッシュ、粗いFEMで決めたメッシュ、一度作って使い回すメッシュの精度と総計算時間を比較した。

## 発表資料（Googleスライド）

- [コンロッドの板厚を変えた再利用実験（13枚目）](https://docs.google.com/presentation/d/1T07O360nVTjpgPmO5c7NYYf0hLGr_B5yomSLDj23ySA/edit#slide=id.rod52_thickness_transfer)。板厚を20%変えた2形状で、元のメッシュを写す方法と各形状で作り直す方法の精度と時間を比較した。
- [論文発表「荷重に応じたメッシュサイズの学習」](https://docs.google.com/presentation/d/1ygSsUnjyRzIgaWILwbxhK-IPVkD_4SLzuz-cxlRL1CU/edit?usp=drivesdk)。入力・教師・学習曲線、未使用24形状での応力精度、教師と混ぜ方を変えた4通りの比較、危険な穴が入れ替わる2枚での応力値と位置、設計6形状の実測時間。
  [学習の準備費を回収する設計件数（同じ6設計での追試）](https://docs.google.com/presentation/d/1ygSsUnjyRzIgaWILwbxhK-IPVkD_4SLzuz-cxlRL1CU/edit#slide=id.d1c_payback_160k)
- [実験報告「3D非線形解析の教師設計」](https://docs.google.com/presentation/d/1TlRqJ74T-wgcc5Twh6JvEAdSs2VCp9rJbZTSnZXbS8c/edit?usp=drivesdk)（7枚）。教師を改良する前の4条件の結果と、応力とたわみの両立が課題になった経緯。
- [研究概要「形状を見て、メッシュを一発で」](https://docs.google.com/presentation/d/1vjXgQVE6InAZNXHzAFQ6ie6gp-dCkzP6eEuIS433or4/edit?usp=drivesdk)（12枚）。研究の動機、2D試作の結果と限界。

発表資料とグラフの元データは [Google Drive の meshb フォルダ](https://drive.google.com/drive/folders/11PjpWEwev9IDLKNAG9vtPvXd8Qu_klT_) に保存しています。

## 操作できる研究デモ（公開準備）

3D非線形の2穴厚板について、穴と荷重を動かし、meshbの予測サイズ場と直接予測の応答をブラウザで比較できます。記録済み48条件ではFEM・独立参照・誤差も表示します。新しいFEM解析はブラウザで実行しません。

- [デモの説明・使える条件と限界](spaces/meshb/README.md)
- [GitHub Pagesの公開手順](docs/github_pages_release.md)：リポジトリをpublic化した後に手動デプロイ。現在は未公開。
- ローカル確認：`python -m http.server 8765 --bind 127.0.0.1 --directory spaces/meshb`

以下は元の2D試作の説明です。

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
uv sync            # もしくは pip install gmsh numpy scipy matplotlib torch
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

## Windows（RTX GPU）で動かす（uv）

PowerShell でこのフォルダに入り、次の順に実行する。

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1   # uv sync（CUDA版PyTorch）、データ取得、動作確認
powershell -ExecutionPolicy Bypass -File .\run_e8.ps1          # 次の実験 E8
```

- uv が無ければ先に入れる：`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- `pyproject.toml` で、Windows では PyTorch の CUDA 12.8 版（cu128）を取るよう指定している。ドライバが古ければ更新する。
- データ（v0.1）は `data-v0.1` ブランチにあり、`setup_windows.ps1` が `data\` に展開する。
- 最後の `check_env.py` で `GPU  NVIDIA GeForce RTX 4070 Ti ...` と出れば成功。
- 個別のコマンドは `uv run python scripts\train.py ...` のように `uv run` を付ける。
- 結果の集計：`uv run python scripts\summarize.py unet16_w30 unet16_w30_fl4`
- conda の `(base)` が有効でも動くが、紛らわしければ `conda deactivate` してから使う。

## 研究の進め方

Claude Code でこのフォルダを開き、`/research-goal` を実行すると、1変数ずつのA/B実験を1つ進めて
`experiments/LOG.md` に記録する。
