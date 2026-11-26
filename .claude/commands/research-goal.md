---
description: モデルB研究を1実験だけ進める（評価器で採点、1変数ずつA/B、結果をLOGに記録）
argument-hint: "[試したい変更。省略するとLOGの「次の候補」の先頭を実行]"
---

# 研究ゴール

形状と荷重から「物理が集中する場所」を予測するモデルBを、FEMの評価器だけを教師にして訓練し、
同じ要素数のもとで、人が設定する自動メッシュ（幾何ヒューリスティック）より解析精度の良いメッシュを、
解析を回さずに一発で出せるようにする。

- G1：2Dで評価器とデータ生成が自動で通る（済）
- G2：2Dの未知形状で、エネルギー誤差の GapClosed ≥ 0.5、かつピーク応力誤差でヒューリスティックに勝つ
  （単純な板では E1 で暫定達成：GC 0.94。3シードで確認したうえで、難しい形状と少ない要素数で基準を引き上げる）
- G3：3Dへ拡張して同じ基準を満たす
- 長期：学んだ表現を形状生成ループの批評家として使う

計画書：https://claude.ai/artifact/Vd3Yo4u11x93B8Z7nHJEfR

# 今回やること

依頼：$ARGUMENTS

依頼が空なら、GitHub Issues の Tracking Issue（「ここから再開」）の順番で、まだ閉じていない先頭のIssueを選ぶ。
依頼に Issue 番号（例：`#2`）があれば、そのIssueを `gh issue view <番号> --repo au-aii/meshb` で読んで進める。

# 進め方（必ず守る）

1. **まず読む**：`experiments/LOG.md` の最新の結果と、比較の基準になっているラン（baseline）を確認する。
2. **変える変数は1つだけ**：モデル、入力表現、教師ラベル、損失、データ量、拡張のうち1つ。
   評価器（`meshb/evaluator.py`、`meshb/fem.py`）と参照解は実験の中で変えない。
   評価器を直す必要があるなら、それ自体を独立した作業として行い、全ベースラインを再採点する。
3. **仮説を先に書く**：何を変えると、どの指標が、なぜ動くと予想するかをLOGに1行で書いてから実行する。
4. **実行**：
   - データ：`uv run python scripts/make_dataset.py ...`（データを変える実験のときだけ）
   - 訓練：`uv run python scripts/train.py --data data/train.npz --out runs/<名前>_s<seed> --seed <seed>`
   - 採点：`uv run python scripts/evaluate.py --run runs/<名前>_s<seed> --data data/test_w3.npz data/ood_w3.npz`
   - 集計：`uv run python scripts/summarize.py <runの接頭辞> ...`（3シードの平均とヒューリスティックとの優劣）
   - 乱数シードは 0, 1, 2 の3つで回し、平均とばらつきを出す。
5. **判定は評価器で**：検証損失は参考値。結論は `results.json` の
   `energy_err.gap_closed_model`、`qoi_err.mean_error`、`model_beats_heuristic` で出す。
   test（訓練と同じ分布）と ood（未知の特徴：切り欠き）を必ず両方見る。
6. **記録**：`experiments/LOG.md` に、日付・変えた変数・仮説・3シードの結果・判定（採用／不採用）・
   次の候補を追記する。不採用の結果も消さない。
7. **報告**：最後に、何を変えて何が分かったかを2〜3文で報告する。数値は LOG と一致させる。
8. **Issue**：対応するIssueに結果の要約をコメントし、完了条件を満たしたら閉じる。Tracking Issue のチェックも更新する。

# 注意

- 訓練データ・テストデータのシード範囲を混ぜない（train: 0〜, test: 500000〜, ood: 900000〜）。
- 要素数は全手法で予算 ±5% に揃っていること（`results.json` の `mean_elements` で確認）。
- GPU があれば `train.py` は自動で CUDA を使う。データ生成は CPU 並列（`--workers`）。
- データ v0.1 が無ければ `setup_windows.ps1` が `data-v0.1` ブランチから取ってくる。
