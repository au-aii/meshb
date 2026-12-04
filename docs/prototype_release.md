# v0.1 の配布候補を照合する

Issue #11 は初期の2D学習で使ったデータと重みの配布を追跡している。元のチャットから `meshb-data-models-v0.1.zip` を取得したら、リポジトリ直下で次を実行する。

```sh
uv run python scripts/check_v01_release.py meshb-data-models-v0.1.zip
```

照合器はZIPを展開せず、成功時にZIPと各必須ファイルのSHA-256を標準出力に出す。検査に使う根拠は次のとおり。

| 対象 | 照合内容 |
|---|---|
| 公開済みのデータ6本 | `data/{train,test,ood}.npz` と各 `_w3.npz` を、[データの固定コミット](https://github.com/au-aii/meshb/tree/90faffa937133e4b8fdf22f955dbfe0308985d9f/data) のGit blob IDに照合する。 |
| E1〜E7に対応するチェックポイント18本 | 通常、荷重入力なし、教師重み3・10・30・100の6条件、各seed 0〜2。ZIP内の `runs/<run>/model.pt` の引数を同名の実験ログと比較し、7チャンネル入力・base 16のU-Netに厳密に読み込み、全パラメーターが有限であることを確認する。 |

教師重み10・30・100で使った学習データは[データブランチの手順](https://github.com/au-aii/meshb/blob/90faffa937133e4b8fdf22f955dbfe0308985d9f/README.md)から再生成できる。元ZIPに入っていたかは不明で、上記6本とは別に扱う。

学習条件と構造が同じでも、重みの値は異なり得る。元の重みやZIPの公開済みダイジェストは見つかっていない。配布時は添付の出所を #11 に記録し、照合結果を保存する。公開後にリリースからダウンロードしたZIPを再検査し、SHA-256が配布前と一致したら受領まで確認できる。[配布を追跡するIssue #11](https://github.com/au-aii/meshb/issues/11)
