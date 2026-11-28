# 先行研究：形状と荷重から FEM サイズ場を学習モデルで予測する研究

調査日：2026-11-28。概要と位置づけは `docs/research_overview.md`。

前提: 検索結果・arXiv/Springer のアブストラクトと一部全文（HTML）で確認。PDF が読めなかったものは「未確認」と明記。論文の詳細（特に Chan らと AMBER の一部）は要約ツール経由のため、引用前に原本で再確認すること。

## 結論（先に）

「先行研究は無い」は **成り立たない**。特に次の 2 本は、自分の問題設定とほぼ同型。

1. **Chan, Scholz, Takacs (2022)**: 形状・Dirichlet・Neumann 境界を 3 枚の画像にして U-Net に入れ、メッシュ密度画像を出す。線形弾性・AMR 代替。
2. **MeshingNet (Zhang et al., ICCS 2020)** と 3D 版 MeshingNet3D (2021): 教師は事後誤差推定（高精度解との差）、同要素数で一様メッシュと比較。

さらに AMBER (NeurIPS 2025)、LAMG (2025) が「ワンショット / 反復のサイズ場予測」を 2025 年に出している。

成り立つのは「個々の要素技術の新規性」ではなく **評価の設計**（後述）。

## 近い先行研究の表

| 論文 | 年・著者・会場 | 手法 | 教師信号 | 評価方法 | meshb との差分 |
|---|---|---|---|---|---|
| MeshingNet | 2020, Zhang, Wang, Jimack, Wang. ICCS (arXiv:2004.07016) | MLP/ResNet。入力は多角形頂点座標・平均値座標・物性・荷重（弾性で27入力）。点ごとに目標要素面積を出力 | 粗い一様メッシュ上の事後誤差推定（高精度解 HAS と補間した低精度解の差）。K/E^α | 要素数 4000 で一様メッシュと比較。弾性は位相エネルギーが HAS に近いか。ZZ 細分化とも比較（図のみ） | 画像 U-Net ではなく点ごと MLP。評価は多角形のみ・テスト 800 件・穴や切り欠きなし。ピーク応力は評価していない（未確認でなく「記述なし」） |
| MeshingNet3D | 2021, Zhang, Jimack, Wang. Adv. Eng. Software | 3D 四面体版。線形弾性 | 事後誤差推定に基づく（詳細は未確認） | 同ノード数で誤差が小さいか（要旨） | 3D 版。詳細は原本未確認 |
| Zhang 博士論文 | 2024, Leeds | MeshingNet の拡張（2D/3D/非定常） | 同上 | 未確認 | 未確認 |
| Chan, Scholz, Takacs | 2022, arXiv:2203.07843, Engineering with Computers | U-Net。入力 3 画像（形状・Dirichlet・Neumann）、出力は相対メッシュ密度画像。四角形メッシュ | 一様に細かい解との von Mises 差から作るヒューリスティックなサイズ場（最適ではないと自認） | 約同自由度の一様メッシュとエネルギーノルム誤差の比。MeshingNet と 1 ケースだけ比較。100 件ヒストグラム | **最も近い**。差分: 画像 7ch（穴・切り欠き・荷重方向）、AMR 教師、ピーク応力 QoI、幾何ヒューリスティックとの比較。彼らは境界条件が単純（単辺）、曲線境界は未学習、一様メッシュ比で「僅差」のケースあり |
| Huang & Krügener | 2021, arXiv:2102.12923 | CNN でメッシュ密度を画像として予測（CFD） | CFD の最適メッシュ密度（詳細未確認） | 未確認 | CFD。AMBER が CNN ベースラインとして引用している「Huang et al.」はこの論文と思われるが、同一かは未確認 |
| AMBER | 2025, Freymuth ら 12 名. NeurIPS 2025 (arXiv:2505.23663; 前身 2406.14161) | 階層 GNN。粗メッシュから反復的にサイズ場を予測し、市販メッシャで再生成 | 専門家メッシュ（Poisson/Laplace は FEM 誤差指標による反復細分化、他は人手のメッシュ） | 主指標はエキスパートメッシュとの Density-aware Chamfer 距離。誤差指標 vs 要素数も併用。ベースライン: CNN(Image)、GraphMesh、ASMR(RL) | 評価は「模倣の近さ」中心。著者自身が「シミュレーション誤差での評価は future work」と明記。2D/3D、実産業形状まで広い。反復予測（FEM 解は不要？）の詳細は未確認 |
| LAMG | 2025, Zhang, Vaxman, Papanicolopulos, Subr. arXiv:2505.20457 (v2: 2026-02) | 粗い解（FEM または Monte Carlo）を入力に、軽量 NN がサイズ場を一発出力。3D 四面体。Poisson と弾性 | 古典 AMR のサイズ値（log 空間・重み付き Huber） | 相対 L2・エネルギーノルム誤差、頂点数、実行時間。AMR/AMG/WoS と比較。**同要素数比較は専用には無い** | 粗い解を入力に使う（meshb は形状と荷重のみ）。PDE ごとに再学習。3D |
| GraphMesh | 2024, Khan, Yamada, Chikane, Kaul. ICCS 2024 | GCN で粗メッシュを細分化 | 未確認 | 未確認 | 多角形領域向け。詳細未確認 |
| GCN 背景格子の簡略化 | 2025, Zhu ら. arXiv:2510.08645 | GCN で背景格子の簡略化（辺スコア回帰）によりサイズ場を生成 | 未確認 | 未確認 | 物理誤差ではなく幾何寄り（要旨より） |
| Yang ら RL-AMR | 2021/2023, arXiv:2103.01342, AISTATS 2023 | AMR を MDP 化し、方策を RL で学習 | 最終解誤差（予算下） | 要旨レベルのみ確認 | 反復的・要素選択。一発予測ではない |
| Foucart ら | 2022, arXiv:2209.12351 | POMDP として局所判断の DRL。小問題で訓練し大問題で運用 | 報酬（誤差） | 要旨レベル | 同上 |
| Gillette ら | 2022, arXiv:2207.06339 | マーキング方策の RL。Poisson | 報酬 | 要旨レベル | 同上 |
| ASMR (Freymuth ら) | 2023, arXiv:2304.00818 | 群 RL。要素ごとの空間報酬で、誤差の oracle 無しに学ぶ | 空間報酬 | 要旨レベル | 同上 |
| G-Adaptivity | 2024, Rowbottom, Maierhofer ら. arXiv:2407.04516 | GNN による r-適応（節点移動）。Firedrake 上の微分可能 FEM | FEM 解誤差を直接最小化 | 要旨レベル | **評価器（FEM 誤差）を損失として使う点が meshb の「評価器を教師に」軸に近い**。ただし r-適応で、サイズ場予測ではない |

## 新規性の主張: 成り立たない点 / 成り立つ点

### 成り立たない
- 「形状＋境界条件→画像→U-Net→メッシュ密度」: Chan ら (2022) が先行（入力 3 画像、出力 1 画像、U-Net、線形弾性）。
- 「AMR/誤差推定を教師にしたサイズ場の一発予測」: MeshingNet (2020)、LAMG (2025)、AMBER の一部（Poisson）。
- 「同要素数で一様メッシュや ZZ と比べる」: MeshingNet（4000 要素）、Chan ら（約同自由度）が既にやっている。
- 「3D 展開」: MeshingNet3D、LAMG、AMBER が既にある。
- 「U-Net(CNN) は新しい」: AMBER が Image(CNN) 系をベースラインとして整理済み。

### 成り立つ可能性が高い点（ただし主張の強さは慎重に）
- **ピーク応力（QoI）誤差を採点軸に入れた評価**: 確認できた範囲では、MeshingNet はエネルギー、Chan らはエネルギーノルム・von Mises 差（教師作成側）、LAMG は L2・エネルギー・L∞。ピーク応力 QoI の誤差を同要素数で採点する研究は **今回の検索では見つからなかった**（ただし網羅確認ではない。「未確認」ではなく「見つからなかった」）。
- **幾何ヒューリスティックとの比較**: Chan らは一様メッシュ、MeshingNet は一様と ZZ。「穴の近くを細かく」という実務的なルールとの比較は見つからなかった。一様メッシュより強い、もっともらしい基準線になる。
- **要素数予算を固定した上でのトレードオフ曲線**: LAMG は専用の同要素数比較が無いと自認に近い。AMBER は Chamfer 距離主体。曲線として出す研究は今回は見つからなかった。
- **AMBER 自身が「シミュレーション誤差での評価は future work」と述べている**。評価器を公開・標準化すれば、そのギャップを埋める位置づけが取れる。

## 差別化の軸（候補）

1. **評価器を一級の成果物にする**: 「同要素数で 1 回解く → 高精度参照解とのエネルギー誤差・ピーク応力誤差」を固定プロトコルとして公開。AMBER の Chamfer 距離のような模倣指標への批判と相補的。GapClosed のような正規化指標（ヒューリスティック→AMR の間をどれだけ埋めたか）も主張しやすい。
2. **教師と評価の分離を明示**: AMR 教師が最適とは限らない（Chan らも自認）。「教師に勝てるか／教師に届かないか」を評価器で測れる。教師を評価器の数値で選び直す relabel（重み w の走査）は、独自性のある実験。
3. **ヒューリスティックとのトレードオフ曲線**（frontier）: 「いつ学習が効き、いつ手作りで足りるか」の誠実な地図。ネガティブ結果も価値がある。
4. **ピーク応力のような局所 QoI**: エネルギーノルムが良くてもピーク応力が外れる、という事実を示せればメッシュ品質の評価として意味がある（仮説。未検証）。
5. **形状生成ループの批評家化（将来）**: 生成した形状に対し、予測サイズ場→FEM を安価な評価に使う。今回の検索で直接の先行例は確認していない（未確認）。ただし G-Adaptivity のような微分可能 FEM との接続は関連。
6. **OOD 評価**（ood 900000〜）: Chan らは単純な境界条件・曲線境界は未学習、LAMG・AMBER は形状汎化を主張。ここの比較が必要。

## 応用上の嬉しさを裏付ける文献

- **メッシュ作成が解析時間の大部分**: Hughes, Cottrell, Bazilevs の IGA 関連文献で「解析時間の約 80% がメッシュ生成（周辺作業含む）」とされる。出典は Sandia の Blacker の調査とされ、内訳は幾何の解析用整備が約 60%、メッシュ生成が約 20%、解析自体が約 20%（TU Delft 文書の記述）。**検索でのみ確認、Hughes 論文本体は未確認**。引用時は孫引きであると明記するか原本に当たる。
- **反復 AMR のコスト**: MeshingNet は予測が事後誤差推定より 300 倍以上速い（0.046 秒/問題。論文記載）。LAMG は一発予測の推論が実行時間の約 0.8%（検索結果の記述）。「解析回数（FEM を繰り返し解く回数）の削減」の裏付けになる。
- **設計変更の頻度**: Hughes 論文のコピーに「設計変更は日常的で、メッシュが作り直せないと解析が設計に使えない」旨の記述（Scribd 上のコピー。真正性は未確認）。
- **産業実装はまだ限定的**: Dell のブログ（二次情報、ベンダー寄り）。参考程度。
- 設計探索の高速化を直接測った論文は **今回は未確認**。「同要素数で精度が上がる」→「同精度で要素数・計算時間が減る」の換算は自分のデータで示す必要がある。

## 提案: 論文での位置づけ（正直版）

- 「初の学習型サイズ場予測」とは書かない。「Chan ら・MeshingNet の系譜に属し、**評価プロトコル（同要素数・ピーク応力・幾何ヒューリスティック基準線・教師との差）を厳密化**する」と書く。
- Related Work に必ず入れる: MeshingNet(2020)、MeshingNet3D(2021)、Chan ら(2022)、Huang & Krügener(2021)、AMBER(2025)、LAMG(2025)、RL 系 (Yang 2023, Foucart 2022, Gillette 2022, ASMR 2023)、G-Adaptivity(2024)。
- 実験で直接比較できるとよい: Chan らの設定（単純境界条件）に近いスライス、一様メッシュ、ZZ 細分化。

## 確認が必要（未確認一覧）

- Chan らの正確な採録ページと号（Engineering with Computers, DOI 10.1007/s00366-022-01677-8 は確認、出版年は 2022 とされる）。
- MeshingNet3D の教師・評価の詳細、Zhang 博士論文の内容。
- Huang & Krügener と AMBER の「Huang et al.」が同一か。
- RL 系 4 本の評価プロトコル（要旨のみ確認）。
- GraphMesh と Zhu ら(2025) の教師と評価。
- 2026 年の新しい論文の網羅（検索で出てこなかっただけの可能性）。

## 論文リスト

- [MeshingNet: A New Mesh Generation Method based on Deep Learning](https://arxiv.org/abs/2004.07016) — Zhang, Wang, Jimack, Wang (2020, ICCS)
- MeshingNet3D: Efficient generation of adapted tetrahedral meshes for computational mechanics — Zhang, Jimack, Wang (2021, Advances in Engineering Software) [https://eprints.whiterose.ac.uk/173988/]
- [Locally refined quad meshing for linear elasticity problems based on convolutional neural networks](https://arxiv.org/abs/2203.07843) — Chan, Scholz, Takacs (2022, Engineering with Computers)
- [Machine Learning-based optimal Mesh Generation in Computational Fluid Dynamics](https://arxiv.org/abs/2102.12923) — Huang, Krügener (2021)
- [AMBER: Adaptive Mesh Generation by Iterative Mesh Resolution Prediction](https://arxiv.org/abs/2505.23663) — Freymuth ら (2025, NeurIPS)
- [Iterative Sizing Field Prediction for Adaptive Mesh Generation From Expert Demonstrations](https://arxiv.org/abs/2406.14161) — Freymuth ら (2024)
- [Learned Adaptive Mesh Generation](https://arxiv.org/abs/2505.20457) — Zhang, Vaxman, Papanicolopulos, Subr (2025)
- [Generating Sizing Fields for Mesh Generation via GCN-based Simplification of Adaptive Background Grids](https://arxiv.org/abs/2510.08645) — Zhu ら (2025)
- [GraphMesh: Geometrically Generalized Mesh Refinement Using GNNs](https://www.iccs-meeting.org/archive/iccs2024/papers/148360114.pdf) — Khan, Yamada, Chikane, Kaul (2024, ICCS)
- [Reinforcement Learning for Adaptive Mesh Refinement](https://arxiv.org/abs/2103.01342) — Yang ら (2021/2023, AISTATS)
- [Deep Reinforcement Learning for Adaptive Mesh Refinement](https://arxiv.org/abs/2209.12351) — Foucart, Charous, Lermusiaux (2022)
- [Learning Robust Marking Policies for Adaptive Mesh Refinement](https://arxiv.org/abs/2207.06339) — Gillette, Keith, Petrides (2022)
- [Swarm Reinforcement Learning for Adaptive Mesh Refinement](https://arxiv.org/abs/2304.00818) — Freymuth ら (2023)
- [G-Adaptivity: optimised graph-based mesh relocation for finite element methods](https://arxiv.org/abs/2407.04516) — Rowbottom, Maierhofer ら (2024)
- [Recent Developments in CAD/analysis Integration](https://arxiv.org/pdf/1210.8216) と [TU Delft 資料](https://repository.tudelft.nl/file/File_87125b2e-8786-4531-8c12-81681972e24c?preview=1) — メッシュ 80% 論の二次情報
