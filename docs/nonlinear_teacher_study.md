# #19　曲げる向きが変わる厚板で、採点からメッシュを改善できるか

2個の丸穴を持つ厚板の左面を固定し、右面に既知の力をゆっくり加える。2個体と2方向の計4条件はすべて開発用で、同一個体の荷重違いを独立した形状として数えない。穴の近くで応力を過小評価すると、設計では薄くしすぎた案を採用する可能性がある。ここで検証するのは、学習に渡せる改善例をFEMの採点で得られるかである。

## 物理と採点

圧縮性neo-Hookean材料（無次元のE=1、ν=0.3）の有限変形を解く。外力は初期配置の右面に一様な表面力として指定する。4回の荷重増分ごとに、自由な変位の力の不釣り合いを外力で規格化し、1e−8未満までNewton法で解く。接線はエネルギーの二階微分から導き、有限差分で検算する。変形勾配の行列式が正の状態だけを受け入れる。剛体回転、単純な有限伸長の理論値、小荷重での線形解との整合をテストする。構成則とCauchy応力の定義は[DOLFINxの超弾性の例](https://docs.fenicsproject.org/dolfinx/main/cpp/demos/demo_hyperelasticity.html)と同じで、境界条件は本実験の設定を使う。

主指標はあらかじめ決めた穴周辺における最大von Mises応力の相対誤差。一次要素の積分点応力から節点応力を初期体積で平均して評価する。二次参照は穴の曲面に辺中点を置き、二次変位の実際の勾配を節点で評価し、同様に回復する。参照を細かくして値と位置が安定するか確認する。副指標は全ひずみエネルギーの相対誤差と右面の面積平均変位ベクトルの相対誤差。比較手法はすべて同じ非線形FEMと5000±5%の要素数予算を使う。

## 教師の比較

通常AMRと、穴周辺の指標に特徴重みを入れた応力向けAMRを各6回更新する。指標はCauchy応力の節点回復差を線形コンプライアンスで重み付けするZZ型の近似。応力向けの重み3と10を両方評価し、各条件で応力誤差が小さい方を強い基準にする。探索候補の起点にも同じ場を使う。候補は幾何ルールとの混合、個別の穴・両方の穴・厚みの上下面・自由端側に計算を配分する滑らかなサイズ場。参照や実際の応力を知ってから選べる教師の性能は、未知の形状に一発で予測するモデルの性能とは別に報告する。

開発条件の採用には、エネルギーと先端変位の誤差悪化を各1ポイント以内に保ち、最大応力誤差の改善が2ポイントと参照変動の2倍の両方を超えることを求める。粗い方の参照に替えたときも改善方向が保たれるか調べる。4条件中3条件以上が通れば教師を学習へ移す。閾値・個体・荷重は実行前に `experiments/LOG.md` に登録した。

## 開発実験の結果

参照は4条件すべてで収束した。探索教師が応力向けAMRを事前の必要幅以上に改善したのは、板Aの2方向（5.74 / 3.05ポイント）。板Bの2方向は1.20 / 0.69ポイントで未達だった。学習へ移す基準は3条件以上のため、今回の教師は不採用とした。全手法の採点、各参照の変動、失敗件数は [results.json](../runs/nonlinear_n2/results.json) に残した。

## 別個体での教師改良 N3

N2の板を開発に使い、同じ分布から新たに選んだ板1103・1104の各2方向で同じ事前条件を試す。強い応力向けAMRが予測した最大位置を最も近い穴縁に投影し、その周囲だけを細かくする。同時に固定端側と板の外層にも要素を配る。高精度の参照解は候補の採点に使う。新旧各12候補の生成・FEM採点を同じ個体で行い、応力向けAMRの重み3/10のうち各条件で正確な方と比較する。旧候補には幾何ルール単独の場も含む。

新教師は4条件すべてで合格した。最大応力の誤差の改善幅は15.72、11.48、9.13、12.39ポイント。旧教師は同じ条件で2件が合格した。4条件とも応力向けAMRより先端変位誤差が増え、増加は0.49～0.98ポイントで、事前の許容幅内だった。比較は開発の2個体に限る。[4条件の結果](../runs/nonlinear_n3/results.json)・[全48候補の改善と変位・エネルギーのトレードオフ](../runs/nonlinear_n3/teacher_comparison.png)

以下はリポジトリのルートからの再現例。すべての条件について候補の応答・失敗・選択後の判定を保存する。参照を作り直さず保存済みの結果だけを照合するときは、最後の集計コマンドで `--out runs/nonlinear_n3` を指定する。

```powershell
uv run python scripts/nonlinear_study3d.py reference --out runs/repro_n3 --seeds 1103 1104
foreach ($seed in 1103,1104) {
    foreach ($direction in 0,1) {
        uv run python scripts/bend_teacher3d.py score --out runs/repro_n3 --seed $seed --direction $direction
    }
}
uv run python scripts/bend_teacher3d.py summary --out runs/repro_n3
uv run python scripts/plot_bend_teacher3d.py --out runs/repro_n3
```

## N2の再実行

保存済み4条件の再集計は `uv run python scripts/summarize_headroom3d.py` で行える。今回と同じ未達なら、終了コード2を返す。別のOSで計算を最初から再実行する場合は新しい出力先を使う。計算途中のチェックポイントは元の環境のソースと照合する。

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
