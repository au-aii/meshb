# R1の再計算

元の訓練用20組のデータと評価器は `85b960af33955b298d41b43ad9e371dc47be222a` のチェックアウトから読む。以下の `SOURCE` はその絶対パスに置き換える。環境は同コミットの `uv.lock` に合わせる。登録済みバージョンの20ファイルのハッシュは `registration.json` にある。集計に使うモデル係数、予測場のハッシュ、P1・P2の個別解の要約を保存する。

**保存済みの証拠から表を再集計する場合**は次の1行を実行する。

```sh
python -B scripts/revision_factor_score.py summary --source SOURCE --out runs/revision_factor
```

**参照解・学習・予測を含めて最初から再計算する場合**は新しいディレクトリを使う。下の例は未作成の `runs/revision_factor_repeat` を使う。既存のF1評価器はチェックポイントに作成環境のソースの改行も含むハッシュを記録し、AMR更新の途中状態には生成配列も必要になる。

```sh
python -c "from pathlib import Path; from shutil import copyfile; d=Path('runs/revision_factor_repeat'); d.mkdir(); copyfile('runs/revision_factor/protocol.md',d/'protocol.md')"
python -B scripts/revision_factor_physics.py --source SOURCE --out runs/revision_factor_repeat --workers 2
python -B scripts/revision_factor_models.py --source SOURCE --out runs/revision_factor_repeat --device cuda
python -B scripts/revision_factor_score.py solve --source SOURCE --out runs/revision_factor_repeat
python -B scripts/revision_factor_score.py summary --source SOURCE --out runs/revision_factor_repeat
```

実行環境はWindows、Python 3.13.5、NumPy 2.5.5、SciPy 1.18.1、Gmsh 4.15.2、scikit-fem 12.0.2、PyAMG 5.4.1、PyTorch 2.11.0+cu128。学習はCUDAを用い、TF32を無効にした。別デバイスでの再学習は浮動小数点演算の違いにより同じ予測になるとは限らない。初回のP2参照計算には時間がかかる。予測は登録ファイルの作成後に独立して作成できる。

`results.json` の誤差は相対誤差（1が100%）。差を100倍するとパーセントポイントになる。合格の内訳は `cases.<板ID>_<荷重>.cells.<条件>.reasons` に、対応差は `contrasts` にある。対応差の符号は「候補の採点選択 − 固定候補」「学習距離 − 固定距離」。誤差に関しては負値が改善を表す。
