# meshb — FEM評価器で学ぶメッシュサイズ予測（モデルB）

Codex など Claude Code 以外のエージェント向けの入口。内容は `CLAUDE.md` と同じ決まりに、引き継ぎに必要な情報を足したもの。

## まず読む（再開の入口）

1. GitHub Issue #12（au-aii/meshb）「[Tracking] 研究の進め方と順番」：方針と順番。「← いまここ」が次の作業
2. `docs/research_overview.md` の 0 章：2026-11-28 に見直した方針と理由
3. `experiments/LOG.md`：すべての実験の記録（E0〜E10）。不採用も消さない
4. 作業中の Issue のコメント（いまは #18。途中経過と次の手順がコメントにある）。
   #18 の 3D のコードはブランチ `18-roadmap-3d-線形弾性評価器参照解教師通過点` にある（まだ main に無い）。続きはそのブランチで作業する

## 方針（2026-11-28）

- 狙う主張：採点（FEM の評価器）で学んだ一発予測が、同じ要素数で AMR（適応細分化）を超える。それを 3D・非線形の固体のピーク応力で示す
- 2D では AMR がほぼ最適で、超える余地は数%しかない（E10）。2D は打ち切り、3D 線形（#18、通過点）→ 3D 非線形（#19、本命）→ 設計ループ（#20）
- 先行研究と新規性の確認：`docs/related_work.md`（追補 v2 に「実質同じ」と言われうる研究の一覧）

## 構成

```
meshb/                  2D（板、P1 三角形）。実験 E0〜E10 はすべてこれ
├── geometry.py         形状の手続き生成（穴・切り欠き・荷重の向き）、QoI 領域
├── mesher.py           Gmsh でサイズ関数 h(x, y) どおりにメッシュを切る
├── fem.py              平面応力 FEM、ZZ 誤差推定、ピーク応力（QoI）
├── sizing.py           64x128 グリッドの対数サイズ場、要素数予算への合わせ込み、ベースライン
├── evaluator.py        評価器・AMR 教師（重み w）・参照解・GapClosed
├── teachers.py         E10：正解から作る教師、採点で探す教師
├── raster.py / model.py  入力画像（7ch）と U-Net
meshb3d/                3D（厚板、P1 四面体、scikit-fem）。#18 で作成中（上記ブランチ）
├── geometry.py, mesher.py, fem.py, sizing.py, evaluator.py
scripts/
├── make_dataset.py, relabel.py, train.py, evaluate.py, summarize.py   2D の基本の流れ
├── teacher_compare.py, make_teacher_labels.py, plot_e10.py           E10
├── check_3d.py         3D 評価器を理論値と照合
docs/                   研究の概要、先行研究、スライド（docs/slides/build_deck.js で生成）
runs/                   各実験の results.json と図（重みと fields.npz は git 管理外）
experiments/LOG.md      実験の記録
```

## 実行環境

- 依存関係は uv（`pyproject.toml`）。コマンドは `uv run python scripts/...`
- Windows（RTX 4070 Ti）：初回は `setup_windows.ps1`（uv sync、データ取得、`scripts/check_env.py`）
- データ v0.1 は `data-v0.1` ブランチ（`data/*.npz` は git 管理外）。E10 で作った `data/train_oracle.npz`、`data/train_search.npz` は
  開発機のローカルにのみある（`scripts/make_teacher_labels.py` で再生成できる、採点で探す教師は約1時間）
- 3D は scikit-fem 12.0.2。直接法は 8 万要素で 30〜40 秒かかる（#18 のコメント参照）

## 研究の進め方（1実験ずつ）

Claude Code の `/research-goal` と同じ手順（原本：`.claude/commands/research-goal.md`）。
1. LOG の最新結果と比較の基準（baseline）を読む
2. 変える変数は1つだけ。評価器（`evaluator.py`、`fem.py`、3D なら `meshb3d/`）と参照解は実験の中で変えない。
   評価器を直すなら独立した作業として行い、全ベースラインを再採点する
3. 仮説と判定基準を、実行前に LOG に書く
4. シード 0, 1, 2 で回す。結論は評価器の数値（`results.json`）で出す。検証損失は参考値
5. LOG に結果・判定（採用／不採用）・次の候補を書く。Issue にコメントし、完了条件を満たしたら閉じる。Tracking #12 のチェックも更新

## 決まりごと

- データのシード範囲：train 0〜、test 500000〜、ood 900000〜。混ぜない
- 要素数は全手法で予算 ±5% に揃える（`results.json` の `mean_elements`）
- Issue に紐づくブランチで作業し、PR を作って止まる。**main への直接 push とマージはしない（マージは人間が行う）**
- 積み重なった PR は、次の PR の向き先を main に付け替えてから、下の PR をマージする（先にブランチを消すと上の PR が自動でクローズされる）
- コミットの末尾に共同作者を書く

## ユーザーへの説明

- 日本語で、簡潔に
- ユーザーは数学の専門家ではない。専門用語や数式は最小限にし、「一言でいうと → たとえ → 研究にとっての意味」の順で説明する
- 都合の良い結果に寄せない。予想と違う結果、基準に届かない結果もそのまま報告する

## 参照

- 研究計画書：https://claude.ai/artifact/Vd3Yo4u11x93B8Z7nHJEfR
- 発表資料は [Google Drive の meshb フォルダ](https://drive.google.com/drive/folders/11PjpWEwev9IDLKNAG9vtPvXd8Qu_klT_) のGoogleスライドを正本とする。作成・更新した資料への直接リンクをREADMEの「発表資料」に掲載する。
