# #19　曲げる向きが変わる厚板で、採点からメッシュを改善できるか

2個の丸穴を持つ厚板の左面を固定し、右面に既知の力をゆっくり加える。2個体と2方向の計4条件はすべて開発用で、同一個体の荷重違いを独立した形状として数えない。穴の近くで応力を過小評価すると、設計では薄くしすぎた案を採用する可能性がある。ここで検証するのは、学習に渡せる改善例をFEMの採点で得られるかである。

## 物理と採点

圧縮性neo-Hookean材料（無次元のE=1、ν=0.3）の有限変形を解く。外力は初期配置の右面に一様な表面力として指定する。4回の荷重増分ごとに、自由な変位の力の不釣り合いを外力で規格化し、1e−8未満までNewton法で解く。接線はエネルギーの二階微分から導き、有限差分で検算する。変形勾配の行列式が正の状態だけを受け入れる。剛体回転、単純な有限伸長の理論値、小荷重での線形解との整合をテストする。構成則とCauchy応力の定義は[DOLFINxの超弾性の例](https://docs.fenicsproject.org/dolfinx/main/cpp/demos/demo_hyperelasticity.html)と同じで、境界条件は本実験の設定を使う。

主指標はあらかじめ決めた穴周辺における最大von Mises応力の相対誤差。一次要素の積分点応力から節点応力を初期体積で平均して評価する。二次参照は穴の曲面に辺中点を置き、二次変位の実際の勾配を節点で評価し、同様に回復する。参照を細かくして値と位置が安定するか確認する。副指標は全ひずみエネルギーの相対誤差と右面の面積平均変位ベクトルの相対誤差。比較手法はすべて同じ非線形FEMと5000±5%の要素数予算を使う。

## 教師の比較

通常AMRと、穴周辺の指標に特徴重みを入れた応力向けAMRを各6回更新する。指標はCauchy応力の節点回復差を線形コンプライアンスで重み付けするZZ型の近似。応力向けの重み3と10を両方評価し、各条件で応力誤差が小さい方を強い基準にする。探索候補の起点にも同じ場を使う。候補は幾何ルールとの混合、個別の穴・両方の穴・厚みの上下面・自由端側に計算を配分する滑らかなサイズ場。参照や実際の応力を知ってから選べる教師の性能は、未知の形状に一発で予測するモデルの性能とは別に報告する。

開発条件の採用には、エネルギーと先端変位の誤差悪化を各1ポイント以内に保ち、最大応力誤差の改善が2ポイントと参照変動の2倍の両方を超えることを求める。粗い方の参照に替えたときも改善方向が保たれるか調べる。4条件中3条件以上が通れば教師を学習へ移す。閾値・個体・荷重は実行前に `experiments/LOG.md` に登録した。

## 再実行

```powershell
uv sync
uv run python -m unittest discover -s tests -v
uv run python scripts/nonlinear_study3d.py reference --out runs/repro_n2
uv run python scripts/teacher_headroom3d.py prepare --out runs/repro_n2
uv run python scripts/teacher_headroom3d.py score --out runs/repro_n2
uv run python scripts/summarize_headroom3d.py --out runs/repro_n2
uv run python scripts/plot_headroom3d.py --results runs/repro_n2/results.json
```

各条件の `reference.json` に参照の全水準とNewton反復数、`teacher.json` に各AMR更新・全候補・失敗・選択結果を保存する。学習や設計を含む総時間は後続実験の評価項目である。開発実験を並行実行した際の秒数は、設計時間の短縮を示す値には使わない。
