# GitHub Pagesで研究デモを公開する

2026-11-30。ユーザーの方針：研究リポジトリ `au-aii/meshb` 自体を後でpublicにし、そのGitHub Pagesに公開する。別の公開リポジトリは作らない。今回は準備・PRまでで、visibility変更・Pages有効化・サイト公開は実施していない。

## 公開するもの

`spaces/meshb/` のファイルだけをサイト成果物にする。名前はHFでも使える配置を維持しているが、実際のデモは汎用の静的HTMLで、GitHub Pagesのプロジェクト配下でも動く相対パスを使う。依存インストールやサーバー/GPUなしでブラウザが推論する。

公開コード・学習済み係数・自作データは同フォルダのMIT LICENSEに従う。リポジトリ全体をpublicにすることは、サイトのファイルだけでなく**Git履歴を含む研究リポジトリへのアクセスも公開する**操作。サイトへのアップロード対象を限定するだけでGit履歴の非公開を維持できるわけではない。

## 先に確認する

```powershell
node scripts/verify_demo.cjs
node --test tests/test_hf_runtime.cjs tests/test_hf_app.cjs
uv run python -m unittest discover -s tests
python -m http.server 8765 --bind 127.0.0.1 --directory spaces/meshb
```

ローカルは `http://127.0.0.1:8765/`。ライブモデルの数値・48件の保存比較・入力編集で過去のFEM値を隠す操作を確認する。画面のデスクトップ／狭い幅での目視は公開前に別途必要。このセッションのブラウザ確認は接続制限により未完了。

Nodeの全サイズ場比較は `runs/hf_demo_checks/meshb_cpu.json` がある場合に実行する。この大きな検算用ファイルは配布しない。元Pythonとの全48件照合を新しく行うには、別の空フォルダへ `uv run python scripts/export_hf_demo.py --out <empty-directory>` で再書き出しする。通常の静的デモ検証にPython/Torchは不要。

## public化した後の公開手順

1. このPRと親PRをレビューし、必要な変更をmainへマージする。
2. ユーザー自身がリポジトリをpublicへ変更する。まだ非公開の間は、以下のデプロイjobは実行されない。
3. GitHubのSettings → Pages → Build and deployment → Sourceで **GitHub Actions** を選ぶ。
4. Actions → **Research demo Pages** → Run workflow。mainを選び、`publish`をtrueにする。
5. 検証とデプロイが成功したら、その実行のenvironmentに表示されたURLを開く。まだ公開前なので、想定URLを公開済みとして案内しない。

ワークフローは手動実行だけに限定し、`publish`は既定false。main以外・非公開リポジトリでは公開しない。初期の実行を検証だけにする場合、チェックを入れない。

自動アップデートが必要になった場合は、公開後に別の変更でpushトリガーを導入する。今回の準備PRをマージしただけで外部公開は発生しない。

## 使える条件と限界

2026-12-04、Chrome 158のヘッドレス実ブラウザでPC（1,440×960）とスマートフォン幅（390×844）を検証した。48例の読込み、2D・WebGLの3D表示、穴位置を編集すると記録済みの参照値が消えること、例を選び直すと参照が戻ること、予測JSONの保存を確認した。両幅でページ全体の横方向へのはみ出しとJavaScript例外は0。Pythonから48件の比較用出力を再生成した状態でNodeテスト13件がすべて通過した。[PCでの表示](demo-browser/desktop.png)・[スマートフォンでの入力](demo-browser/mobile.png)・[スマートフォンでのサイズ場](demo-browser/mobile-field.png)

デモ内と [モデルカード](../spaces/meshb/MODEL_CARD.md)・[データカード](../spaces/meshb/DATA_CARD.md) に表示する。直接予測は近い条件・応力単独で強く、meshbは今回の未知荷重の共同精度で強い。ブラウザで新しいFEMを解かず、48保存例だけで参照誤差を表示する。範囲内表示は精度保証ではない。

元のHugging Face配布手順は [huggingface_release.md](huggingface_release.md)。同じ配布物を後からStatic Spaceにも置ける。
