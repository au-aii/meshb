# meshb — FEM評価器で学ぶメッシュサイズ予測（モデルB）

研究を1実験ずつ進めるときは `/research-goal` を使う（`.claude/commands/research-goal.md`）。

## 構成

```
meshb/
├── meshb/
│   ├── geometry.py   形状の手続き生成（穴・切り欠き・荷重の向き）、QoI領域
│   ├── mesher.py     Gmshでサイズ関数 h(x, y) どおりにメッシュを切る
│   ├── fem.py        P1三角形の平面応力FEM、ZZ誤差推定、ピーク応力（QoI）
│   ├── sizing.py     64x128グリッド上の対数サイズ場、要素数予算への合わせ込み、ベースライン
│   ├── evaluator.py  評価器：予算で切って1回解き参照解と比較、AMR教師、参照解、GapClosed
│   ├── raster.py     問題 → モデル入力画像（7チャンネル）、上下反転の拡張
│   └── model.py      モデルB（小さなU-Net）と損失
├── scripts/
│   ├── make_dataset.py  データ生成（並列）
│   ├── train.py         訓練（CUDAがあれば自動で使う）
│   └── evaluate.py      評価器で採点、results.json と examples.png
└── experiments/LOG.md   すべての実験の記録（不採用も残す）
```

## 実行環境

- Windows（RTX 4070 Ti）：`.venv\Scripts\python.exe` を使う。初回は `setup_windows.ps1`、確認は `scripts/check_env.py`。
- 複数シードの集計と、ヒューリスティックとの優劣判定は `scripts/summarize.py <runの接頭辞> ...`。

## 決まりごと

- 評価器（`evaluator.py`、`fem.py`）と参照解は、モデルの実験の中で変えない。
- 1つの実験で変える変数は1つ。シードは 0, 1, 2。
- 結論は評価器の数値（`results.json`）で出す。検証損失は参考値。
- データのシード範囲：train 0〜、test 500000〜、ood 900000〜。
