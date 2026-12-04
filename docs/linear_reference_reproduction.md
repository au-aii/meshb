# #18 の線形パイロットを再現する

中央丸穴の引張を検証してから、未使用の厚板4形状で一発予測を採点する。FEMは無次元の線形材料を使う。最大応力は穴・切り欠き周辺の節点回復von Mises応力。材料強度や実部品の破壊荷重を測った実験ではない。

## 実行

Python 3.10–3.13、依存ライブラリは uv.lock を使う。既存の測定記録を保持するため、新しい出力先を指定する。R1は予算に対する収束条件が不合格だったので、実験を再現すると判定用の終了コード2になる。

```powershell
uv sync
uv run python -m unittest discover -s tests -v
uv run python scripts/reference_convergence3d.py --out runs/repro_r1
uv run python scripts/reference_ring3d.py --out runs/repro_r2
uv run python scripts/reference_quadratic3d.py --out runs/repro_r3
uv run python scripts/linear_data3d.py labels --out runs/repro_l1
uv run python scripts/train_linear_pilot3d.py --out runs/repro_l1 --device cuda
uv run python scripts/linear_data3d.py score --out runs/repro_l1
uv run python scripts/reference_pilot3d.py --out runs/repro_r4 --pilot runs/repro_l1/data_results.json
uv run python scripts/reference_pilot3d.py --extend-from runs/repro_r4/results.json --out runs/repro_r4b --pilot runs/repro_l1/data_results.json
uv run python scripts/summarize_linear_pilot3d.py --pilot runs/repro_l1/data_results.json --reference runs/repro_r4b/results.json --out runs/repro_l1/results.json
```

同じ出力先で中断した工程を再実行すると、設定・入力が一致するチェックポイントを再利用する。訓練と採点は順番に行う。新しいソースや環境で再現する場合は新規出力先を使う。GPUのない環境では学習時に `--device cpu` を選べる。CPUとGPUの学習結果・所要時間は個別に比較する。

## 結果の読み方

旧ロードマップ #9 のG3では、エネルギーのGapClosedが0.5以上で、かつ幾何ルールに両指標で負けないことを求めた。線形試験のエネルギーGapClosedは3シードで穴0.741〜0.862、切欠き0.598〜0.743。ピーク応力の平均誤差は穴で幾何33.39%・モデル39.35〜41.09%、切欠きで幾何36.94%・モデル48.01〜49.95%だった。従って旧G3は未達。#18で線形評価器を検証し、#19で非線形厚板へ移行した。旧案のCadQueryブラケット・GNN・GReFEM同条件比較は実施していない。[生スコア](../runs/linear3d_pilot_l1/results.json)・[方針変更の記録](https://github.com/au-aii/meshb/issues/9)

- R1は不規則な一次要素、R2は穴周辺で整列した一次要素、R3は丸い境界形状も変位も二次要素で表した独立参照。同じ入力荷重を使う。中央穴は厚み・幅方向に対称なので、R3は全領域との照合後に1/4領域で解く。
- L1の各形状について、P1の全手法は同じ要素数予算（5000±5%）で計算する。 `data_results.json` の誤差はP1・約20万要素を参照している。R4は各形状に個別の曲面P2を使って同じ出力を再採点する。R4の `decision` が参照の検査結果、`scores` がその参照に対する誤差。要素次数の異なる参照計算はメッシュ手法間の速度比較に含めない。
- 4つの評価個体と3つの学習シードは、生成・学習・採点の接続を検査する規模。非線形での優位性や産業用途での精度は別実験で判定する。参考値のGapClosedは一様から通常AMRまでの誤差削減のうち回収した割合。分母が小さい場合は表示を控える。
- 実験時点のR1–R3とL1のソース・数値はコミット `4098881` に保存した。以降、P2を一般荷重で使うための変更、学習出力のハッシュ照合と同時書込み防止を追加した。保存した12予測すべてについて学習・採点のハッシュ一致を確認した。
