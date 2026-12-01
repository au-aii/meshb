# Hugging Faceへの追加配布手順

公開先はGitHub Pagesを優先する方針へ変更しました。[GitHub Pages手順](github_pages_release.md)を先に参照してください。この文書は同じ静的デモを後からHugging Faceにも配置する場合の補足です。

静的Spaceとしてブラウザーだけで動く研究デモを準備する手順です。現時点では公開先URLを設定せず、アップロード・ログイン・トークン操作も行いません。所有者の最終承認後に公開します。

## 構成と表示の契約

Spaceルートは `spaces/meshb/`。READMEのYAMLは `title: meshb research demo`、`sdk: static`、`app_file: index.html`、`license: mit` とします。有料の実行サーバーは使いません。

ライブ処理は、2円孔の中心・半径とangle/tiltから、seed 0のmeshb相対対数サイズ場(12,32,64)とridge・MLPの5応答をJavaScriptで計算する部分です。meshbは20訓練テンプレートと3×8 metricを使う元モデルの計算を再現します。MLP既定はseed 0、任意の選択肢は0〜2。サイズ場の断面を四面体メッシュ・応力図と表示しません。

FEMはブラウザーで一切計算しません。保存済み48条件を選んだときだけ既存FEM出力・独立参照・誤差を表示し、入力編集でそれらを消します。新入力の直接予測と、過去のFEM結果を混ぜません。

## 再現手順

以下は書き出し・画面実装が揃った段階でリポジトリのルートから実行します。この文書追加だけで実装やテストの完了を意味しません。

```powershell
python scripts/export_hf_demo.py --out spaces/meshb
node --test tests/test_hf_runtime.cjs
python -m unittest discover -s tests -p test_hf_export.py
python -m http.server --directory spaces/meshb 8765
```

ローカル確認先は `http://localhost:8765`。書き出し先に同名の生成済みファイルがある場合、exporterは上書きを拒否します。再現確認には別の空の出力先を指定し、既存成果物を無断で削除・上書きしません。

書き出す成果物は `models.json`（直接予測候補・標準化量）、`meshb.json`（テンプレート情報・metric）、`templates.bin`（Float32 little endian）、`examples.json`（48問題・truth・手法別記録・集計・費用）、`manifest.json`。詳細は `spaces/meshb/DATA_CARD.md` を参照してください。

## 公開前の確認

- Nodeの `tests/test_hf_runtime.cjs` で、直接予測・対称性復元・seed 0サイズ場の元実装との数値照合を確認する。
- Pythonの `tests/test_hf_export.py` で、訓練/検証/評価の分離、重み・標準化量、バイナリ復元、48条件と集計、既存生成物への上書き拒否を確認する。
- ブラウザーで入力変更、断面表示、保存例の選択と編集による結果消去を確認する。読み込み失敗を予測成功として扱わない。
- README・モデルカード・データカード・ライセンスと生成成果物を確認し、所有者の最終公開承認を得る。

テスト観点は公開準備の要件であり、本書で合格を宣言するものではありません。

## 数値の読み方

元資料は [S0結果](surrogate_pilot_results.md) と [固定プロトコル](surrogate_pilot_protocol.md)。訓練に近い条件では直接予測が応力・変位で勝ち、全体の最大応力でもMLPが勝ちました。共同10%以内はmeshb 35〜38/48、ridge 14/48、MLP 6〜8/48。一方、応力10%超の過小評価率はmeshb 23.6%で、安全性の優位は主張しません。

参照準備約3.31対meshb準備全体約3.92タスク時間、最終学習7.18秒・実装試行込み22.28秒を分けて示します。直接予測0.05〜0.11 ms対既存meshb一連処理約3.05秒は厳密な速度比に換算せず、ブラウザー実測とも呼びません。

## アップロードの準備

所有者承認後、所有者のアカウントまたは組織でStatic SDKのSpaceを用意し、`spaces/meshb/` の内容をSpaceルートに配置します。`index.html`、必要な静的資産、5つの生成成果物、README・両カード・LICENSEを揃えます。リポジトリ全体や非公開のローカルデータをそのまま送らないでください。実際の所有者名・Space名は承認時に確定し、存在しない公開URLは作りません。

公開コード・学習済み重み・自作データへのMIT適用はユーザー承認済みです。第三者の資産・依存関係の元ライセンスは影響を受けません。ライセンス承認はアップロードの承認を兼ねません。

ソース：[au-aii/meshb](https://github.com/au-aii/meshb)、背景：[PR #30](https://github.com/au-aii/meshb/pull/30)。判断理由は [ADR-002](adr/ADR-002-browser-research-demo.md)。
