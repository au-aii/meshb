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

## 追補 v2（2026-11-28）：新方針の新規性チェック

新方針「採点で学んで AMR を超える、3D・非線形の固体で」に対し、査読者の立場で「実質同じ」と言える研究を探した結果。

査読者の立場で、計画の主張に「実質同じ」と言える先行研究を探した。調査は WebSearch と arXiv アブストラクト/HTML の取得で行った。**全文は読んでいない**。根拠の強さは各項に付ける。

- 全文確認: 本調査では無し
- 要旨/一部HTML確認: arXiv の要旨ページまたは HTML 本文の一部を取得した
- 検索スニペットのみ: 検索結果の要約だけを見た
- 未確認: 記憶・推測のみ。本文には載せない

検索で、2026年9月の arXiv ID (2609.xxxxx) まで存在を確認した。直近の見落としは少ないはずだが、2026年後半の論文を網羅した保証は無い。

### 結論 (先に)

1. **「3D + 線形弾性 + 形状・荷重から一発でサイズ場を予測 + AMR 超えず同等で 2〜4 倍速」は LAMG が既に言っている。**
   - ただし入力は粗い FEM 解で、形状・荷重だけではない。
   - 教師は AMR の模倣で、評価器を報酬にはしていない。
2. **「評価器 (誤差) を報酬にして AMR 並み・以上」は 2D/Poisson 系の RL-AMR (ASMR++, Yang, Foucart, HypeR) が既に言っている。**
   - ただしこれらは逐次の h 細分化または r 適応で、要素数予算の一発サイズ場ではない。
   - 3D・非線形・ピーク応力 (局所量) での確認は今回見つからなかった。
3. **今回の調査では、3D かつ非線形 (超弾性・弾塑性・接触) の学習型メッシュ適応で AMR/DWR と同要素数・同精度比較をした論文は見つからなかった。** 空白に見えるが、「無い」とは言えない (後述の網羅できていない範囲)。
4. **「一発サイズ場予測そのものを評価器で RL/探索し、教師 AMR を超えた」と主張する論文も見つからなかった。** AMBER は逆に「FEM を回さず模倣する」ことを売りにしている。
5. **設計ループで時間短縮を測った学習型メッシュ論文は見つからなかった。** Huang & Krügener (2021) は設計ループ内の使用を謳うが、数値は未確認。

### 論文ごとの詳細

### A. 一発・反復のサイズ場予測 (模倣型)。最も近い

| 論文 | 年・会場 | 次元 | 物理 | 学び方 | 比較相手 | 結果 | 計画との差分 | 根拠 |
|---|---|---|---|---|---|---|---|---|
| LAMG: Learned Adaptive Mesh Generation (Zhang, Vaxman, Papanicolopulos, Subr) arXiv 2505.20457 | 2025年5月、v2 は 2026年2月。会場表記は TOGCCS (正式名は未確認) | 3D (四面体) | 主に Poisson。**線形弾性も節で実験** (17 の工学形状、空隙入りの不均質も) | **模倣**。教師は高解像度 AMR メッシュの要素体積。入力は粗い FEM 解 (ZZ 誤差) または Walk on Spheres | AMR、AMG (収束済みサイズ場でのメッシュ生成)、一様、1ステップ AMR 系 | 同程度の誤差で AMR の 2〜4 倍速 (Poisson)。弾性は 1.9〜2.4 倍 (Table 3)。著者自身が利得を「modest」と記す | 最も近い。「3D 線形弾性で一発サイズ場」は既出。差分は、入力が粗い解でなく形状+荷重のみか、模倣でなく評価器で学ぶか、非線形か、局所量 (QoI) か、AMR 超えか。弾性は PDE ごとに再学習が必要と著者が記す | 要旨と HTML 前半を確認。後半 17,000字は未読 |
| AMBER (Freymuth ら) arXiv 2505.23663 | NeurIPS 2025。前身は arXiv 2406.14161 (2024) | 2D と 3D (Console、Mold、Beam など工学部品) | Poisson、Laplace、Airfoil と 3D 部品データ。**線形/非線形の区別は本文取得範囲で記載なし**。塑性の記述なし | **模倣** (エキスパートのサイズ場への MSE)。DAgger 風の自己生成バッファ。反復予測 | GraphMesh、画像 CNN、ASMR (RL、Poisson のみ)。一様・古典 AMR との誤差比較は取得範囲に無し | 指標は Density-aware Chamfer 距離。30,000 要素超でエキスパートの反復法より 1 桁以上速い。シミュレーション誤差での評価は将来課題と明記 | 「RL を使わず FEM をループに入れない」点を売りにしている。計画は逆方向 (評価器をループに入れて模倣を超える)。AMBER の限界 (実誤差での評価が無い、スカラー等方サイズ場) は計画の隙間になる | 要旨と HTML 前半 (10万字まで) を確認 |
| Chan, Scholz, Takacs arXiv 2203.07843 (Eng. with Computers 2022) | 2022 | 2D (四角形) | 線形弾性 | 模倣 (adaptive refinement の密度画像)。形状+境界条件を画像入力 | 一様、AMR | 既知。再調査なし | 計画の「形状と荷重から」はこれが原型 | 検索スニペットのみ (既知) |
| Huang & Krügener arXiv 2102.12923 | 2021 | 2D (CFD) | 流体 | 模倣 (随伴ベース AMR の最終密度、Staircase UNet) | AMR | 既知。「設計ループの高速化」を目的に掲げる。数値 (98.7% など) は二次情報で未確認 | 設計ループ主張の先行者。ただし時間短縮の実測は未確認 | スニペットのみ |
| Sanchez-Gamero, Hassan, Sevilla arXiv 2406.16057 | 2024 | 2D | 圧縮性乱流 RANS | 模倣 (既存の高精度解から作った目標 spacing) | 取得範囲に無し | 未知形状・条件にも適した spacing を予測 | 非固体。3D・非線形ではない | 要旨のみ |
| Ojha, Chen, Fidkowski (U. Michigan) 2022 | 2022 | 主に空力 | 流体 | 模倣 (初期異方性メッシュのサイズ・伸長予測) | 出力ベース適応 | 定性的 | 古典的な出力ベース適応との接続が先行 | スニペットのみ |
| MeshGraphNets (Pfaff ら) arXiv 2010.03409 | ICLR 2021 | 2D/3D | 布、構造、流体 (非線形動的) | サイズ場を学習して局所リメッシャーに渡す。教師の作り方は未確認 | 取得範囲に無し | 付録 A.3 に適応リメッシュ | 学習型サイズ場を「非線形」で使った最初期の例。ただし目的は学習シミュレータの高速化で、FEM の要素数予算付き精度比較ではない | スニペットのみ |

### B. 評価器 (誤差) を報酬・損失にして学ぶ (RL・微分可能 FEM)

| 論文 | 年・会場 | 次元 | 物理 | 学び方 | 比較相手 | 結果 | 計画との差分 | 根拠 |
|---|---|---|---|---|---|---|---|---|
| ASMR / ASMR++ (Freymuth ら) arXiv 2304.00818 / 2406.08440 | ICLR 2023 workshop、NeurIPS 2023。ASMR++ は v2 2026年1月、Machine Learning 誌 115:169 (2026) との報告 (検索経由、原本未確認) | 取得範囲では不明 | 具体 PDE は取得範囲で未確認 (AMBER 側で Poisson など) | **評価器報酬の RL**。要素ごとの局所報酬。ASMR++ は要素ペナルティを文脈入力し 1 つの方策で複数解像度 | 誤差ベース oracle AMR、ヒューリスティック、他の学習手法 | 「oracle AMR に並ぶ」「一様細分化より最大 2 桁速い」。**超えたとは言っていない** | 計画の「評価器で学ぶ」の最近縁。差分は、逐次細分化か一発サイズ場か、教師 (AMR) を超えるか。AMBER は ASMR のスケール問題 (約 30,000 要素超で劣化) を指摘 | 要旨のみ |
| Yang ら arXiv 2103.01342 (ICLR 2023 でも発表との情報あり、未確認) | 2021/2023 | 2D 中心 (未確認) | 単純な PDE | 方策勾配。報酬は真の解がある場合の誤差変化。予算は細分化回数で制御 | ヒューリスティック | 既知 | 逐次 | スニペットのみ |
| Foucart, Charous, Lermusiaux arXiv 2209.12351 (J. Comput. Phys. 2023 との報告) | 2022/2023 | 次元不明 | 高次 DG/HDG で多様な PDE | POMDP + 方策、解析解不要 | 一般的 AMR ヒューリスティック | 「競合的」「自由度あたり精度が高いことが多い」 | 超えたとは限定的 | 要旨のみ |
| HypeR Adaptivity (Grillo, Rowbottom, Liò, Schönlieb, Fresca) arXiv 2512.10439 | 2025年12月、v2 2026年5月 | 要旨に記載なし | FEM 上の PDE (具体不明) | 多エージェント RL。h 細分化と r 再配置を同時に。報酬は局所+大域の誤差減少 | 最新の h 適応ベースライン (名称不明) | 同程度の要素数で誤差を最大 6〜10 倍減 (要旨) | 評価器報酬で「手法を上回る」と主張する新しい例。ただし対象は h 適応で、非線形・3D かは未確認 | 要旨のみ |
| G-Adaptivity (Rowbottom ら) arXiv 2407.04516 | 2024 (既知) | 主に 2D | Poisson 系 | **微分可能 FEM (Firedrake adjoint) で FEM 誤差を直接最小化する GNN**。教師メッシュ不要 | 古典 r 適応、既存 ML | 誤差が低いと主張 | 「評価器を損失にする」を微分可能版で実現済み。差分は、サイズ場か点の再配置か、固体力学か | 要旨のみ (既知) |
| LAMP (Wu ら) arXiv 2305.01122 | ICLR 2023 spotlight | 1D/2D | 1D 非線形 PDE、2D 紙折り (メッシュ動力学) | GNN 動力学モデル + RL で細分化・粗化。目的は誤差と計算量の重み付き和 | MeshGraphNets + 古典 AMR | 1D 非線形で平均 33.7% 誤差減。2D 紙折りで優位 | 動的 PDE の学習型シミュレータ向け。FEM 評価器・準静的固体とは別 | スニペットのみ |
| Thacher, Pan, Persson (Berkeley) arXiv 2504.03610 | 2025 | 2D | 品質指標のみ | RL (メッシュ品質報酬) | Triangle、DistMesh | 同等品質 | 要素品質で、FEM 誤差ではない | スニペットのみ |
| FreeMesh 系 (MCTS + 自己対戦、USTC、engrxiv ドラフト) | 2021 | 2D 四角形 | 品質 | 探索 + 蒸留 (行動クローニング) | - | 未確認 | 「探索と蒸留」の形は先行するが、品質報酬でありソルバー誤差ではない。査読前のドラフト | スニペットのみ |

注: 検索では「RL/探索で一発サイズ場を学び、教師 AMR を超えた」とする論文は出なかった。

### C. goal-oriented / DWR を学習で置き換える

| 論文 | 年・会場 | 次元 | 物理 | 学び方 | 結果 | 計画との差分 | 根拠 |
|---|---|---|---|---|---|---|---|
| Roth, Schröder, Wick: NN で随伴を近似する DWR (arXiv 2102.12450、SN Applied Sciences 2022) | 2021/2022 | 小規模 (詳細未確認) | 線形・非線形の定常 PDE | 教師あり (強形式の PDE ベースで学習) | 効果指数が良好で、コストを下げると報告 | 学習型双対解の先行例。固体の局所量・3D は無し | スニペットのみ |
| Chakraborty, Wick, Zhuang, Rabczuk: 複数ゴールの DWR を深層ネットで (arXiv 2112.11360) | 2021 | 不明 | Navier-Stokes 等 (固体は確認できず) | 一次・双対誤差の学習 | 少量データで QoI を近似 | 同上 | スニペットのみ |
| E2N: Wallwork, Lu, Zhang, Piggott arXiv 2207.11233 | 2022 (arXiv のみ) | 不明 | 潮流タービン (Thetis、流体) | 要素ごとの局所特徴から誤差寄与を予測。DWR の高コストな推定段を置換 (DWR と明記されているかは要旨では未確認) | 同精度で低コストと主張 (数値は要旨に無し) | goal-oriented 適応を学習で置換した例。固体・3D・評価器報酬ではない | 要旨のみ |
| Chen & Fidkowski: CNN で出力誤差を予測 (Computers & Fluids 2021 ほか) | 2020-2021 | 2D | 遷音速翼 | 随伴ベース誤差から学習 | 低忠実度解から出力誤差・指標を予測 | 出力ベース適応の学習版。固体ではない | スニペットのみ |

### D. 「学習した方策をソルバー内の判断にだけ使い、古典法を上回った」例 (位置づけの比喩用)

| 事例 | 主張 (確認した範囲) | 注意点 | 根拠 |
|---|---|---|---|
| Kochkov ら PNAS 2021 (arXiv 2102.01010): ML 加速 CFD | 空間次元あたり 8〜10 倍粗い格子で基準ソルバー同等の精度。計算 40〜80 倍高速 | 学習した補正を離散化の中に入れる。厳密ソルバー内の判断だけを学ぶのとは少し違う。DNS/LES の 2D・乱流の例 | arXiv 要旨を確認 |
| Luz ら ICML 2020 (arXiv 2003.05744): GNN で AMG の prolongation を学習 | 教師なしの目的 (反復行列のスペクトル半径) で、古典 AMG より収束率が改善と報告 | 比較相手は古典 AMG。厳密解法との保証の議論は取得範囲に無し | 検索スニペット |
| AlphaTensor (Nature 2022) | 4x4 有限体行列積で Strassen 二段を約 50 年ぶりに改善。大型行列で 10〜20% 高速の調整版 | 比喩として使える。ソルバーの判断学習とは違い、アルゴリズム探索そのもの | 検索スニペット |
| FunSearch (Nature 2023) | ビンパッキングで確立したヒューリスティックより少ないビン数 | 同上。プログラム探索 | 検索スニペット |
| AlphaDev (Nature 2023) | 基本演算 (並べ替えなど) の高速化を発見 | 具体数値は今回の検索では取れず。使うなら原本確認が必要 | スニペットのみ。数値は未確認 |

固体力学・FEM で「AI が数値シミュレーションを精度で上回った」とする事例 (天気予報の GraphCast 相当) は見つからなかった。
- 出てきたのはすべて FE を真値とする代理モデル (MGN-Transformer arXiv 2601.23177、LEIA arXiv 2605.28368 など)。
- これらは FE を近似する側であり、精度で上回る主張ではない。
- 「固体では未だ無い」と書くのは検索範囲内の観察であり、断言はできない。

### E. 設計ループ (形状・トポロジー最適化) で学習型メッシュの時間短縮を測ったもの

- 該当する論文は見つからなかった。
- Huang & Krügener (2021) は目的として設計ループの高速化を挙げる。ただしループ内での実測は確認できていない。
- ASMR/AMBER/LAMG にも設計ループの実験は無い (LAMG は取得範囲に shape optimization の記述なし)。
- 関連語の検索で出た無関係な例:
  - arXiv 2512.03555 (CFD の代理モデル支援最適化)
  - arXiv 2602.05054 (非学習の誤差推定による構造形状最適化の適応)
- いずれも「学習型メッシュ生成を設計ループで測った」ものではない。

### F. 3D・非線形での学習型メッシュ適応 (探索項目 1)

- 3D の学習型サイズ場は、線形 (LAMG の Poisson・線形弾性、AMBER の 3D 部品) までは存在する。
- 超弾性・弾塑性・接触での学習型サイズ場・AMR は、検索で見つからなかった。ヒットしたが無関係だったもの:
  - OmniRemesh (arXiv 2608.15842、2026年8月): 結晶塑性の大変形で、構造駆動のリメッシュ。ニューラルネット無し。
  - Learned Localized Mesh Refinement (arXiv 2609.31946、2026年9月): 3D 三角形メッシュの自己回帰細分化。物理は要旨に詳細なし。FEM 適応ではない。
  - 超弾性・弾塑性の代理モデル (arXiv 2411.05575 など): メッシュ適応ではない。
  - PI-GNN (arXiv 2609.10983): 有限ひずみ超弾性を扱うが、サイズ場は学習していない。
- 「AMR や DWR と同要素数・同精度で比較」した非線形の学習型の例は無かった。ただし検索エンジンの限界による見落としはありうる。

### 計画の主張ごとの判定

| 主張 | 既に言われているか | 最も近い先行 | 根拠の強さ |
|---|---|---|---|
| 形状・荷重から FEM のサイズ場を一発で予測 | **言われている** (2D は Chan 2022、MeshingNet 系。3D は MeshingNet3D と LAMG)。ただし LAMG は粗い解を入力に使う | Chan 2022、LAMG | 要旨・HTML前半。入力の厳密な定義は未確認 |
| 3D 線形弾性で AMR の 2〜4 倍速 | **言われている** | LAMG (線形弾性は 1.9〜2.4 倍) | HTML前半。著者自身が利得は modest と書く |
| AMR の模倣ではなく評価器 (誤差) で学ぶ | **部分的に言われている** (逐次細分化の RL、r 適応の微分可能版)。一発サイズ場 + 要素数予算 + 評価器では未発見 | ASMR++、Yang、Foucart、HypeR、G-Adaptivity | 要旨のみ |
| 評価器で学び、教師 AMR を超える | **「並ぶ」までは言われている。「超える」はほぼ未** (HypeR が「最新手法より誤差 6〜10 倍減」と言うが、比較相手は h 適応ベースラインで oracle AMR とは限らない) | ASMR++ (oracle に並ぶ)、HypeR | 要旨のみ。HypeR の比較相手は未確認 |
| 3D | 学習型サイズ場では **言われている** (線形のみ) | LAMG、AMBER | 要旨・HTML前半 |
| 非線形 (超弾性・弾塑性) の学習型メッシュ適応 | **今回は見つからなかった** | (近い: LAMP の 1D 非線形 PDE、MeshGraphNets の動的非線形。目的が違う) | 検索範囲内の観察。網羅は未確認 |
| 局所量 (ピーク応力) の goal-oriented 精度で DWR 並み以上 | **学習型 DWR/誤差推定は言われている** (Roth、E2N、Chen & Fidkowski) が、固体・3D・非線形での一発サイズ場は見つからなかった | E2N、Roth ら | 要旨・スニペット |
| 解析 1〜2 回で | 一発予測は LAMG (粗い解 1 回 + 最終解 1 回)。形状・荷重のみなら解析 1 回 | LAMG | HTML前半 |
| 設計ループで同精度までの時間を短縮 | **見つからなかった** (Huang & Krügener が動機として掲げるのみ) | Huang & Krügener (数値は未確認) | 検索範囲内の観察 |
| 「AI が古典アルゴリズムを上回った」という位置づけ | 一般には言われている (Kochkov、AlphaTensor、FunSearch、Luz) が、固体 FEM では見つからなかった | - | 要旨・スニペット |

### 査読者として潰されそうな点 (正直な評価)

1. 「3D で一発サイズ場、AMR 超えでなくても同等で高速」だけを売ると、LAMG に潰される。新規性の主軸は、**評価器を報酬にすること**・**非線形**・**局所量**・**教師超え**のどれかに置く必要がある。
2. 「評価器で学ぶ」は ASMR++ / HypeR / G-Adaptivity が先行する。差別化は「一発のサイズ場 + 要素数予算での直接最適化」と、**同一予算の公平比較で教師 AMR を超える**ことの実証にしか無い。
3. AMBER は、実シミュレーション誤差での評価を将来課題と認めている。計画が最初に実測すれば隙間を埋められる。逆に言えば、AMBER の 3D 部品データ上で、評価器報酬の手法が模倣 (AMBER) を超えることを示せないと、「評価器の価値」を主張できない。
4. 非線形は、今回の調査では空白に見える。しかし、LAMG が「弾性は PDE ごとに再学習が必要」と書いている通り、非線形でも再学習すれば動く可能性は高い。非線形であること自体が新規性の根拠になるかは、実際に差 (たとえば AMR の指標が非線形で外れる例) を示せるかに依存する。
5. 非線形で強い効果を示すには、AMR (ZZ) 自体が弱くなる場面 (接触・塑性集中・局所量) を選ぶのが筋。DWR 並みを主張するなら、DWR を本当に実装して比べる必要がある。

### 網羅できていない範囲

- 検索ツールの要約に頼っており、arXiv 以外 (Springer・Elsevier の有料論文) の本文は読んでいない。
- 弾塑性・超弾性・接触での学習型メッシュ適応は、商用 FEM (Abaqus・Ansys) 周辺の産業論文、機械学会・計算力学の国内誌、博士論文に埋もれている可能性がある。
- 学習型 DWR を固体力学で扱った論文は、キーワードを変えれば別に出る可能性がある (「error estimator + neural + elasticity」など。検索を一部しか回せていない)。
- MeshingNet (2020) / MeshingNet3D (2021)、Gillette 2022、Huang & Krügener、GraphMesh は既知として再調査していない。新版・続報の有無は、LAMG・AMBER・ASMR++・HypeR 以外は確認できていない。
- 比喩 (AlphaDev の数値、GraphCast など) は原本確認が足りない。使う前に一次情報を確認すること。
- 逐一の要素数・誤差の数値表は、いずれの論文も取得できていない (HTML 前半や要旨のみ)。

### 論文リスト

- [LAMG: Learned Adaptive Mesh Generation](https://arxiv.org/abs/2505.20457) — Zhang, Vaxman, Papanicolopulos, Subr (2025, v2 2026)
- [AMBER: Adaptive Mesh Generation by Iterative Mesh Resolution Prediction](https://arxiv.org/abs/2505.23663) — Freymuth ら (2025, NeurIPS 2025)
- [Iterative Sizing Field Prediction for Adaptive Mesh Generation From Expert Demonstrations](https://arxiv.org/abs/2406.14161) — Freymuth ら (2024)
- [Adaptive Swarm Mesh Refinement using Deep RL with Local Rewards (ASMR++)](https://arxiv.org/abs/2406.08440) — Freymuth ら (2024, v2 2026)
- [Swarm Reinforcement Learning For Adaptive Mesh Refinement](https://arxiv.org/abs/2304.00818) — Freymuth ら (2023, NeurIPS)
- [HypeR Adaptivity](https://arxiv.org/abs/2512.10439) — Grillo, Rowbottom, Liò, Schönlieb, Fresca (2025, v2 2026)
- [G-Adaptivity](https://arxiv.org/abs/2407.04516) — Rowbottom ら (2024)
- [Deep Reinforcement Learning for Adaptive Mesh Refinement](https://arxiv.org/abs/2209.12351) — Foucart, Charous, Lermusiaux (2022)
- [Reinforcement Learning for Adaptive Mesh Refinement](https://arxiv.org/abs/2103.01342) — Yang ら (2021)
- [Learning Controllable Adaptive Simulation for Multi-resolution Physics (LAMP)](https://arxiv.org/abs/2305.01122) — Wu, Maruyama, Zhao, Wetzstein, Leskovec (2023, ICLR)
- [Learning Mesh-Based Simulation with Graph Networks](https://arxiv.org/abs/2010.03409) — Pfaff ら (2021, ICLR)
- [Locally refined quad meshing for linear elasticity based on CNN](https://arxiv.org/abs/2203.07843) — Chan, Scholz, Takacs (2022)
- [Machine Learning-based optimal Mesh Generation in CFD](https://arxiv.org/abs/2102.12923) — Huang, Krügener (2021)
- [A machine learning approach to predict near-optimal meshes for turbulent compressible flow](https://arxiv.org/abs/2406.16057) — Sanchez-Gamero, Hassan, Sevilla (2024)
- [E2N: Error Estimation Networks for Goal-Oriented Mesh Adaptation](https://arxiv.org/abs/2207.11233) — Wallwork, Lu, Zhang, Piggott (2022)
- [Neural network guided adjoint computations in DWR error estimation](https://arxiv.org/abs/2102.12450) — Roth, Schröder, Wick (2021/2022)
- [Multigoal-oriented DWR error estimation using deep neural networks](https://arxiv.org/abs/2112.11360) — Chakraborty, Wick, Zhuang, Rabczuk (2021)
- [Optimization of a Triangular Delaunay Mesh Generator using RL](https://arxiv.org/abs/2504.03610) — Thacher, Pan, Persson (2025)
- [Learning Algebraic Multigrid Using Graph Neural Networks](https://arxiv.org/abs/2003.05744) — Luz ら (2020, ICML)
- [Machine learning accelerated computational fluid dynamics](https://arxiv.org/abs/2102.01010) — Kochkov ら (2021, PNAS)
- [AlphaTensor 解説 (DeepMind)](https://deepmind.google/blog/discovering-novel-algorithms-with-alphatensor/) / [FunSearch 解説 (DeepMind)](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/)
- 無関係と判断したもの: [OmniRemesh](https://arxiv.org/abs/2608.15842) (2026)、[Learned Localized Mesh Refinement](https://arxiv.org/abs/2609.31946) (2026)
