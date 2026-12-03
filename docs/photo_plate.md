# 平板の実写真からメッシュと応力図を作る

赤い台紙に置いた平座金を、1枚の実写真から解析した。下図左の水色が写真から抽出した境界。中央の青い円弧を固定し、橙の円弧に右向きの一様な面内荷重を与えた。この画像では学習器が両側の円弧付近を特に細かく分割した。右図はFEMで得た各三角形のミーゼス応力である。

![元写真の輪郭・固定荷重辺を色分けしたモデルBのメッシュ・FEM応力場](../runs/photo_plate/example/comparison.png)

## 今回測れたこと

写真の20 mmの定規を121画素と読み、外形の投影寸法を27.93×28.60 mm、穴を除いた面積を595.74 mm²と推定した。材料は比較用にヤング率210,000 MPa、ポアソン比0.3、荷重は1 MPaと仮定した。元の撮影では荷重・変位・カメラ姿勢を計測していない。撮影による寸法誤差や現物の強度は別途計測が必要となる。

| 分割方法 | 三角形数 | 荷重方向の平均変位（µm） | 穴縁の最大回復応力（MPa） | 細参照との変位差 | 細参照との応力差 |
|---|---:|---:|---:|---:|---:|
| 学習済みモデルB | 2,048 | 0.13977 | 2.741 | 5.28% | 22.94% |
| 一様分割 | 2,026 | 0.14493 | 2.805 | 1.78% | 21.13% |
| 一様な中間参照 | 16,327 | 0.14725 | 3.261 | | |
| 一様な細参照 | 32,412 | 0.14756 | 3.557 | | |

同じ外形と穴を保って比較した。どちらの参照でも一様分割の方が両指標で参照に近かった。細分化で荷重方向の変位は中間参照から0.21%、穴縁の応力は9.07%動いた。特に穴は写真上の影・解像度・多角形近似の影響を受け、角の応力もメッシュに依存する。今回の小さな穴では32,412要素の値も有限解像度の比較値として扱う。[事前条件](../runs/photo_plate/protocol.md)・[測定値とハッシュ](../runs/photo_plate/example/results.json)

## 再実行

リポジトリのルートで、次を実行する。出力には新しいディレクトリ名を指定する。写真から形状とモデル入力を再生成し、保存済みの予測場と入力の指紋を照合して、両メッシュと2段階の参照をすべて再計算する。

```sh
uv run python -m scripts.photo_plate runs/photo_plate/case.json --field runs/photo_plate/example/prediction.npz --out runs/photo_plate_replay
```

別の写真で推論する場合、ケースJSONをコピーし、そのファイルからの画像の相対パス `image`、切り出し矩形 `crop_xyxy`（元画像左上を原点、右下は範囲外）、寸法 `mm_per_pixel` を設定する。背景の分離には `contrast` の `luminance`（輝度）または `red_excess`（赤成分と緑・青の平均との差）を使う。閾値の上下を `foreground` の `above`、`below` で指定する。材料1つと1個以上の貫通穴が写り、全外周に背景が残る切り出しを使う。

`fixed_side` と `load_side` は `left`、`right`、`top`、`bottom` から選ぶ。選んだ方向の外周端から投影幅の `grip_fraction` 以内に中点がある外周線分を対象にする。荷重角度は画像の右が0°、上が90°。材料・荷重の値は使用者が指定する。撮影対象の既知の同一平面内の長さで画素を校正する。複数の穴や切り欠きを持つ平板も扱える。目に見えない内部構造や厚み方向の応力はこの2Dモデルの対象外となる。[設定例](../runs/photo_plate/case.json)

```sh
uv run python -m scripts.photo_plate my_case.json --checkpoint runs/unet16_w30_fl4_s0/model.pt --out runs/my_photo
```

今回のモデルは実写真を使う前に完了したE8のU-Net（7チャンネル、幅16、seed 0、教師の重み30、穴付近の損失重み4）。入力は外形・穴を縦横比を保って64×128に配置したマスク、符号付き距離、固定辺、荷重の2成分、位置の2成分。出力は相対的な三角形サイズの対数。Gmshで目標要素数±5%に合わせ、既存の平面応力FEMで応答を解く。元のチェックポイントは学習器のSHA-256で識別する。再学習する場合は `data-v0.1` ブランチの `data/train.npz` を用意し、次の条件で生成できる。機器やライブラリの違いによって重みは変わりうる。[学習設定と履歴](../runs/unet16_w30_fl4_s0/train_log.json)

```sh
uv run python scripts/relabel.py --data data/train.npz --feature-weight 30 --out data/train_w30.npz
uv run python scripts/train.py --data data/train_w30.npz --epochs 60 --base 16 --seed 0 --feature-loss-weight 4 --out runs/unet16_w30_fl4_s0
```

## 写真の出典

原写真 *Washers.agr.jpg* は Arnold Reinhold（agr）が2005年に撮影。配布するファイルは Hohum がトリミングした2025年12月23日版。右上の座金部分を切り出し、境界を重ねて図に使用した。原写真と掲載した派生図は CC BY-SA 3.0 Unported で再利用できる。[Wikimedia Commons の原写真・履歴・帰属情報](https://commons.wikimedia.org/wiki/File:Washers.agr.jpg)・[ライセンス](https://creativecommons.org/licenses/by-sa/3.0/)
