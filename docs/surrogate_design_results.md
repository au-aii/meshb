# 未使用の設計候補を直接予測で絞り、FEMで確かめる

**訓練条件に近い今回の荷重では、直接予測の線形回帰が新しい4設計すべてで共同精度基準を満たした。** meshb＋FEMも最大10,000要素まで使うと4/4だった。両者は同じ最軽量の設計を推薦し、この試験でFEM確認を加えることで設計選択が改善した例は0件だった。

同じ荷重を受ける二穴厚板を4種類設計し、応力上限を守る最軽量の板を選ぶ。直接予測だけで選ぶ手順、全候補をFEMで評価する手順、直接予測で2候補に絞ってからFEMで選ぶ手順を比較した。従来の開発比較で使用した24形状・48荷重条件に対して、今回の4形状と共通荷重（面内−13°、面外−34°）は新しい。[開発比較S0](surrogate_pilot_results.md)・[S1の事前登録](../runs/surrogate_design_s1/protocol.md)

穴の位置・半径を組にして、訓練・検証・旧48条件と、D1の全1,536候補への形状重複を実行時に検査した。荷重は既存の面内−15°・面外−35°に近い。この試験は、既知の設計範囲内での未使用4設計と一つの新しい荷重方向に限る。

## 何を学習したか

| 手法 | 入力と出力 | 事前の学習と運用 |
|---|---|---|
| 直接予測 | 2穴の中心座標・半径と荷重角の8値 → 最大応力・エネルギー・端部変位3成分 | S0の10訓練形状・2荷重ずつに対する細かいFEM解を教師とする。独立した2検証形状で選んだridge回帰の係数を固定 |
| meshb＋FEM | 2穴と荷重条件 → 空間ごとの要素サイズ → FEMで上記の5値 | 同じ20訓練入力を使った適応メッシュ教師の改善後、D1配備モデル（seed 0）を固定 |
| 幾何＋FEM／AMR | 穴と荷重条件 → メッシュ → FEMで上記の5値 | 幾何ルール、または重み10の応力向け適応細分化7回。毎回の目標は5,000要素±5% |

すべての方法で材料・厚さ・左端拘束・荷重振幅を揃えた。設計上の上限は最大応力0.154。ridgeで上限内と予測した候補を軽い順に並べ、2件に満たないときは上限の超過量が小さい順に補う。この選別を一度固定して両方のFEMに渡した。どの方式も上限内と予測した候補のうち最軽量のものを推薦する。

ridgeの予測応力は4件とも0.1335〜0.1457で上限内に入った。そのため前段が残した520291と520293は、穴の寸法から質量だけ計算して軽い順に選んだ2件と一致した。今回の候補数削減を、そのまま応力を学習した効果と数えることはできない。

## 未使用4件の誤差と推薦

各設計の8,000要素級と20,000要素級の曲面二次参照が全4件で収束判定を満たした。採用した基準は、最大応力と端部変位ベクトルの相対誤差が各10%以内、エネルギーが2%以内で、その3条件を両参照に対して満たすこと。表の誤差は細かい側の参照に対する4ケースの平均。5,000要素級の全FEMが予算±5%に入った。

| 手法 | 応力誤差 | 変位誤差 | エネルギー誤差 | 共同基準に達した設計 |
|---|---:|---:|---:|---:|
| 直接ridge | 2.32% | 1.48% | 0.73% | 4/4 |
| 直接MLP・補足3シード | 0.68〜0.92% | 2.50〜2.62% | 2.53〜2.83% | 1〜2/4 |
| 幾何ルール＋FEM | 21.04% | 13.15% | 0.22% | 0/4 |
| 固定応力AMR | 18.66% | 6.66% | 1.47% | 0/4 |
| meshb＋FEM・配備seed 0 | 10.58% | 6.98% | 1.84% | 2/4 |

meshbの凍結済み学習seed 1・2も同じ共同基準で各2/4。直接MLPの3シードすべてが、応力だけなら平均1%以内だった。評価結果によるモデルの選び直しは行っていない。[各予測と判定](../runs/surrogate_design_s1/results.json)・[学習シード別の検算](../runs/surrogate_design_s1/seed_results.json)

4設計すべてが独立参照で上限内だった。6方式の最終推薦はすべて520291（質量0.758246）で、全候補の最軽量と一致。最も上限に近いこの設計の参照応力は0.14876〜0.14980だった。上限違反の母数が0件なので、危険な設計を上限内と誤判定する割合は推定できない。スクリーニングの効果は、この試験では計算件数の削減までである。

## 同じ精度に達するまでに何秒かかったか

追加で10,000・20,000要素の両予算でも3つのFEMをすべて解いた。追加24回すべてで最終要素数が予算±5%に入った。各設計で独立参照により共同精度を初めて確認できた段階を事後に調べ、そこまでに試した全段階の時間を加算した。この費用には参照による採点時間を含まない。実運用で参照を使わずに停止予算を決定する手順は別の検証が必要である。[追加試験の事前条件](../runs/surrogate_design_s1/budget_protocol.md)・[予算別の誤差と費用](../runs/surrogate_design_s1/accuracy_results.json)

| 手法 | 20,000要素までの到達数 | 設計ID順の初回合格予算 | 4件で同精度までの累積時間 |
|---|---:|---|---:|
| 直接ridge | 4/4 | すべて直接推論1回 | 0.00057秒 |
| 幾何ルール＋FEM | 1/4 | 未達、未達、未達、20,000 | 未達 |
| 固定応力AMR | 0/4 | 全件未達 | 未達 |
| meshb＋FEM | 4/4 | 5,000、10,000、5,000、10,000 | 34.87秒 |

準備費の上限をridgeの実測約11,933タスク秒にすると、学習不要の二つの対照とridgeが使える。meshbの実測約14,101タスク秒まで許せば、4つとも使える。今回の配備済みモデルでは、全4設計で同精度に達したridgeとmeshbのうち、ridgeは初期準備が約2,168タスク秒少なく、4件あたりの運用も約34.87秒短かった。この設計・荷重・精度の組合せでは、繰り返し回数を増やしてもmeshbが準備費を回収する点は生じない。余った訓練予算を新しい教師作成に再投資した場合の性能は、この比較からはわからない。

![共同基準に達した2方式の準備費と繰返し運用費](../runs/surrogate_design_s1/cost_at_accuracy.png)

横軸は同程度の設計4件を繰り返す想定回数。点が今回実測した1パネル、線はその運用費を使った外挿である。4件を採点する独立参照には合計1,375.60タスク秒を要した。

## 予測費用と準備費用

全候補を順に計算した場合の今回の実測は、ridge 0.00057秒、幾何FEM 14.69秒、固定した応力向けAMR 109.01秒、meshb＋FEM 17.19秒。別途、ridgeで4件を採点・選別し、残った2件へのFEM確認と推薦まで実行した総時間は、幾何FEMを使うと4.96秒、meshb＋FEMを使うと5.46秒だった。FEM確認の生の応答値が全件評価の該当値と相対誤差10⁻⁸以内で一致することも確認した。[全件の計算](../runs/surrogate_design_s1/operation.json)・[二段階の実行記録](../runs/surrogate_design_s1/confirmation.json)

運用時間は候補の幾何パラメータが既にあり、モデルをメモリに載せた状態の単発計時。全件評価の順序は候補ごとに交替した。モデル読込等の初期化は全件評価でridge約0.004秒、meshb約0.66秒。二段階の各初期化と60・180・600秒時点の採択数はJSONに記録した。参照FEMが別プロセスで動く開発機での計時で、専有機での厳密な速度倍率は測定していない。

追加の学習時間は0。モデルと教師を最初から作り直すと、S0の記録では直接予測は共有の参照生成11,925.73タスク秒と最終9候補の学習7.18秒で約11,933秒、meshbは教師探索・訓練・検証を含め約14,101秒。二段階のridge＋meshbは共用した参照を一度だけ計上し、約14,108秒。過去の実装確認も含めた直接側の学習全試行は22.28秒。これらは測定されたタスク経過時間の合計であり、データ準備全体の並列経過時間やCPUとGPUの利用料金とは異なる。今回の独立参照は採点用に別計上した。

## 再現

既存のFEM・学習環境（Windows、PyTorch 2.11.0+cu128、RTX 4070 Ti）でリポジトリ直下から実行する。最初の2行で配布結果を検算できる。新規計測の出力先には空のフォルダ名を指定する。生の答えを採点する前にFEM・直接予測・確認手順を確定する。

```powershell
python scripts/portable_student3d.py restore-design
python scripts/surrogate_design_score.py --action check
python scripts/surrogate_design_operate.py --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_score.py --action confirm --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_panel.py --references --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_score.py --action score --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_score.py --action check --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_sensitivity.py run --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_sensitivity.py score --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_sensitivity.py check --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_accuracy.py run --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_accuracy.py score --out runs/surrogate_s1_reproduction
python scripts/surrogate_design_accuracy.py check --out runs/surrogate_s1_reproduction
python scripts/plot_surrogate_design_cost.py --out runs/surrogate_s1_reproduction
```
