# meshb — FEM評価器で学ぶメッシュサイズ予測（モデルB）

研究を1実験ずつ進めるときは `/research-goal` を使う（`.claude/commands/research-goal.md`）。

## 構成

```
meshb/
├── pyproject.toml    依存関係（uv）。Windows では CUDA 版 PyTorch
├── setup_windows.ps1 初回セットアップ（uv sync、データ取得、動作確認）
├── run_e8.ps1        実験 E8 の一括実行
├── meshb/
│   ├── geometry.py   形状の手続き生成（穴・切り欠き・荷重の向き）、QoI領域
│   ├── mesher.py     Gmshでサイズ関数 h(x, y) どおりにメッシュを切る
│   ├── fem.py        P1三角形の平面応力FEM、ZZ誤差推定、ピーク応力（QoI）
│   ├── sizing.py     64x128グリッド上の対数サイズ場、要素数予算への合わせ込み、ベースライン
│   ├── evaluator.py  評価器：予算で切って1回解き参照解と比較、AMR教師（重み w）、参照解、GapClosed
│   ├── raster.py     問題 → モデル入力画像（7チャンネル）、上下反転の拡張
│   └── model.py      モデルB（小さなU-Net）と損失（近傍重み付き）
├── scripts/
│   ├── make_dataset.py   データ生成（並列）
│   ├── relabel.py        教師だけ作り直す（重み w の走査・再ラベル）
│   ├── train.py          訓練（CUDAがあれば自動で使う）
│   ├── evaluate.py       評価器で採点、results.json と examples.png
│   ├── summarize.py      3シードの集計とヒューリスティックとの優劣判定
│   ├── tune_heuristic.py ヒューリスティックの係数探索
│   ├── frontier.py / plot_frontier.py  トレードオフ図
│   └── check_env.py      環境とGPUの確認
├── runs/             各実験の results.json と図（重みは git 管理外）
└── experiments/LOG.md   すべての実験の記録（不採用も残す）
```

## 実行環境

- 依存関係は uv（`pyproject.toml`）。コマンドは `uv run python scripts/...` で実行する。
- Windows（RTX 4070 Ti）：初回は `setup_windows.ps1`（uv sync、データ取得、`scripts/check_env.py`）。
- データ v0.1 は `data-v0.1` ブランチにある（`data/*.npz` は main では git 管理外）。
- 複数シードの集計と、ヒューリスティックとの優劣判定は `scripts/summarize.py <runの接頭辞> ...`。

## タスク管理

- 残りの作業は GitHub Issues（au-aii/meshb）にある。着手するIssueを読み、終わったら結果をLOGに書いてIssueにコメントして閉じる。
- 研究計画書：https://claude.ai/artifact/Vd3Yo4u11x93B8Z7nHJEfR

## 決まりごと

- 評価器（`evaluator.py`、`fem.py`）と参照解は、モデルの実験の中で変えない。
- 1つの実験で変える変数は1つ。シードは 0, 1, 2。
- 結論は評価器の数値（`results.json`）で出す。検証損失は参考値。
- データのシード範囲：train 0〜、test 500000〜、ood 900000〜。
