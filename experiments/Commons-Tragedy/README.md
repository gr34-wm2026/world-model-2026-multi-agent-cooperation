# Commons Tragedy シミュレーション

2体のプレイヤーが同じ畑のリンゴを食べる実験です。まずは **手順1〜4** で、ランダムに動く2体を観察し、収穫数と動画を確認します。ここまでの作業にモデルの学習やGPUの設定は不要です。

以下は **Apple Silicon 搭載の Mac（Mシリーズ）** で、Git、Python、パッケージ管理ツールの uv が入っていない状態から始める手順です。インターネット接続が必要です。初回は大きなファイルを複数ダウンロードします。

## 1. ターミナルを開き、Git と uv を入れる

⌘ + スペースで「ターミナル」を検索して開きます。以下のコマンドは枠ごとにコピーして貼り付け、Return キーで実行します。最後の行に入力待ちの記号（通常は `%`）が戻ったら、エラーが出ていないことを確認して次へ進みます。

まず、Git を含む [Apple のコマンドラインツール](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools)を入れます。

```sh
xcode-select --install
```

画面の案内に従い、インストールが終わるまで待ちます。インストール済みと表示された場合も、次のコマンドで `git version` と番号が表示されれば進めます。

```sh
git --version
```

次に [uv の公式インストーラー](https://docs.astral.sh/uv/getting-started/installation/)を実行します。Python は手順3で uv を使って入れます。

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

ターミナルで ⌘ + N を押して新しいウインドウを開き、以降はそちらで作業します。次のコマンドで `uv` とバージョン番号が表示されることを確認します。

```sh
uv --version
```

## 2. 実験コードをダウンロードする

[GitHub の実験用ブランチ](https://github.com/gr34-wm2026/world-model-2026-multi-agent-cooperation/tree/reproduce/rios-2023)を開けることを確認します。アクセスが制限されている場合は、閲覧権限のあるアカウントでログインしてください。

```sh
mkdir -p ~/GitHub
cd ~/GitHub
git clone --branch reproduce/rios-2023 --single-branch https://github.com/gr34-wm2026/world-model-2026-multi-agent-cooperation.git
```

Git の認証で止まる場合は、上のリンク先で **Code → Download ZIP** を選びます。ZIP を展開し、中に `experiments` があるフォルダの名前を `world-model-2026-multi-agent-cooperation` に変更して、ホームフォルダの `GitHub` 内に置きます。既に同名のフォルダがある場合は上書きしないでください。

次のコマンドで実験用のフォルダに移動します。既にコードが手元にある場合は、保存場所に合わせて最初の行を変更してください。

```sh
cd ~/GitHub/world-model-2026-multi-agent-cooperation/experiments/Commons-Tragedy
ls requirements.txt simulate.py levels
```

ファイル名と `levels` の中身が表示されたら、以降はこのフォルダで作業します。

## 3. Python 3.13 と必要なパッケージを入れる

この実験専用の Python 環境を `.venv` に作ります。初回だけ実行してください。

```sh
uv python install 3.13
uv venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
```

次のコマンドで `Python 3.13.x` と表示され、依存関係のエラーが出なければ準備完了です。以降は `.venv/bin/python` を直接指定するため、環境を有効化する操作は不要です。

```sh
.venv/bin/python --version
uv pip check --python .venv/bin/python
```

## 4. 1エピソード実行し、結果と動画を確認する

1エピソードは、畑が初期状態に戻ってから終了するまでの1回分です。初回はフォントの準備などで出力まで少し時間がかかります。

```sh
.venv/bin/python simulate.py --episodes 1 --replay-dir replays/first
```

次のような1行が表示されます。リンゴの数は実行ごとに変わります。

```json
{"episode": 1, "steps": 1000, "consumption_by_player": [23, 10], "efficiency": 16.5}
```

この例では1回目（`episode`）の1,000ステップ（`steps`）で、2体がそれぞれ23個と10個を食べました。`efficiency` は1体あたりの平均で、(23 + 10) ÷ 2 = 16.5 個です。

```sh
open replays/first/episode-001.mp4
```

畑全体の動画が再生できれば動作確認は完了です。動画は初期状態から最終状態まで1ステップ1フレーム、544×384ピクセル、毎秒30フレームで保存されます。再度録画するときは `replays/second` など未使用の保存先を指定します。

動画を保存せずに3回試す場合は、次を実行します。結果は1回につき1行表示されます。

```sh
.venv/bin/python simulate.py --episodes 3
```

`--action-seed` はランダム方策の行動選択に使う乱数を固定します。プレイヤーの出現位置やリンゴの再生には Melting Pot 側の乱数が使われます。

## 次回の起動とトラブル対処

ターミナルを開き直したときは、手順1〜3を繰り返さず、次の2行で再開できます。

```sh
cd ~/GitHub/world-model-2026-multi-agent-cooperation/experiments/Commons-Tragedy
.venv/bin/python simulate.py --episodes 1
```

| 表示・症状 | 対処 |
| --- | --- |
| `command not found: uv` | 手順1のインストール完了を確認し、新しいターミナルで `"$HOME/.local/bin/uv" --version` が通れば `export PATH="$HOME/.local/bin:$PATH"` を実行します。 |
| `No such file or directory` | `pwd` で現在地を確認し、手順2の最後の `cd` と `ls` を実行します。`.venv/bin/python` がなければ手順3に進みます。 |
| `ModuleNotFoundError` | 手順3の `uv pip install` を再実行し、実行時に `.venv/bin/python` を使っているか確認します。 |
| `Replay already exists` や `File exists` | `--replay-dir` または `--output-dir` に新しいフォルダ名を指定します。学習用の出力フォルダは事前に作成しません。 |

## 任意の実験を選ぶ

ここからは目的に応じて選んでください。PPO と LeWM はそれぞれ単独で実行できます。学習には手順4より時間がかかります。

- **PPO** では、各プレイヤーが自分の視界から行動を選ぶ方策を学習します。
- **LeWM** では、行動の結果を予測する世界モデルを学習し、先の報酬を考えて行動を計画します。

### 学習結果の見方

PPOとLeWMの学習スクリプトは、実行ごとに新しい `--output-dir` を作り、次のファイルを保存します。

| ファイル | 内容 |
| --- | --- |
| `config.json` | デフォルト値を含む実行引数 |
| `metrics.jsonl` | 標準出力に表示する学習記録（1行1件） |
| `evaluation.jsonl` | 評価結果（1エピソード1行） |
| `episode-001.csv` など | 初期状態から各ステップのリンゴ残数とプレイヤー別累積消費数 |

`results/` 以下では JSON、JSONL、CSV を Git に追加できます。`checkpoint*/` と `replays/` 内のファイル、モデルの重み、動画、画像は除外します。

## Ray RLlib で PPO を学習する

セットアップ後、実験ディレクトリで実行します。2体は同じ PPO 方策を共有します。各プレイヤーは自分の `RGB` を入力に、8種類の行動から選択し、自分が食べたリンゴに応じて報酬を受け取ります。学習は CPU で実行できます。

```sh
.venv/bin/python train_ppo.py --iterations 10 --eval-episodes 3 --output-dir results/my-ppo
```

学習を10回反復した後、学習済みの方策から行動をサンプリングして3エピソード評価します。コマンドが終了したら、次の2行で評価結果と最初のグラフを確認します。

```sh
cat results/my-ppo/evaluation.jsonl
open results/my-ppo/episode-001.png
```

`results/my-ppo/checkpoint/` に RLlib のチェックポイントを、`results/my-ppo/episode-001.png` 以降にエピソードごとのグラフを保存します。グラフの上段はマップに実っているリンゴの残数、下段はプレイヤー別と全体の累積消費数です。横軸は環境ステップで、初期状態から終了時点までを記録します。リンゴが再生すると残数は増え、消費数は食べた時点で加算されます。繰り返し実行する場合は、新しい `--output-dir` を指定してください。

## LeWorldModel（LeWM）を学習する

### まず小さな設定で学習と評価を試す

最初に、手元のコードで使えるオプションを確認します。

```sh
.venv/bin/python train_lewm.py --help
```

一覧に `--online-episodes` がない場合は、次のコマンドから `--online-episodes 0` の部分だけを外してください。

ランダム行動を1エピソード分収集し、CPU で1回だけ更新して1エピソード評価します。これは保存までの動作確認用です。性能の比較には次の節の設定を使います。

```sh
.venv/bin/python train_lewm.py --device cpu --collect-episodes 1 --updates 1 \
  --online-episodes 0 --horizon 1 --eval-episodes 1 --output-dir results/my-lewm-test
```

終了後に次の2つのファイルがあれば、学習済みの重みと評価記録が保存されています。

```sh
ls results/my-lewm-test/checkpoint.pt results/my-lewm-test/evaluation.jsonl
```

以降の比較には `.venv/bin/python train_lewm.py --help` に `--online-episodes` と `--no-value` が表示される版が必要です。

### 価値関数あり・なしの2条件を比較する

2体で世界モデルを共有し、各プレイヤーが自分のRGBと個人報酬を使って独立に行動を計画します。標準は LeWM + Value + Online です。以下のコマンドでは価値関数の有無だけを変え、各条件で15,000環境ステップ、計2,000回の更新後に6エピソードを評価します。保存済みの結果と重ならないよう、再実行時には新しい出力先を指定してください。

```sh
for flag in value no-value; do
  .venv/bin/python train_lewm.py --"$flag" --collect-episodes 10 --updates 1000 \
    --online-episodes 5 --updates-per-episode 200 --horizon 10 --gamma 0.99 \
    --eval-episodes 6 --output-dir "results/my-lewm-online-h10-$flag"
done
```

両方の学習が完了したら、次のコマンドで各条件の評価記録を表示します。`consumption_by_player` の合計と、リンゴがなくなったステップ `depletion_step` を見比べます。`null` は最後まで枯渇しなかったことを表します。

```sh
cat results/my-lewm-online-h10-value/evaluation.jsonl
cat results/my-lewm-online-h10-no-value/evaluation.jsonl
```

再実行時は、学習と結果確認の両方で `my-lewm-online` を `my-lewm-online-2` などに変更してください。

### 学習設定の詳細

1. ランダム行動で `--collect-episodes` 話（標準50話）を収集し、`--updates` 回（標準10,000回）学習します。1話は1,000ステップで、50話分のRGBは約2.17 GiBです。
2. 同じプレイヤーの連続13画像と12行動を抽出します。直近3画像を小型Vision Transformerで符号化し、因果Transformerで10手先まで潜在状態を自己回帰予測します。予測の平均二乗誤差、SIGReg（係数0.09）、各行動の即時報酬の二値交差エントロピーで学習します。
3. `--value` では、行動後の予測潜在状態から、その次の行動以降の個人の割引累積報酬を推定します。教師値は各エピソードの終了時を0として全報酬列から逆算します。Smooth L1損失（係数0.1）の勾配は価値関数だけに流します。過去の収集方策と現在の方策の経験が混在します。
4. CEMは各自24本の行動列から上位6本を選ぶ操作を2回行い、最初の1手をサンプリングして毎手再計画します。`--no-value` は10手分の割引予測報酬を使い、`--value` はさらに10手後の推定価値を γ¹⁰ 倍して加えます。割引率はどちらも `--gamma`（標準0.99）です。
5. 最新モデルのCEMで1話を収集し、最古の1話と入れ替えて `--updates-per-episode` 回（標準200回）更新します。これを `--online-episodes` 回（標準10回、0で無効）繰り返します。評価データは学習に使いません。

`--device auto` は学習時にMPSが利用できればMPS、それ以外はCPUを使います。CEMによる収集と評価はCPUで実行します。

学習時は収集ステップ数と消費数、更新時の損失をJSONで出力します。`results/my-lewm-online-h10-value/checkpoint.pt` にモデルの重み、`episode-001.png` 以降にPPOと同じ形式の評価グラフを保存します。各エピソードのCSVには初期状態からの残数とプレイヤー別累積消費数を記録し、`--save-replays` 指定時にはMP4も保存します。再学習には新しい出力先を指定してください。`--seed` は収集行動とPyTorchの乱数を制御します。環境内の乱数は固定されません。

`train_lewm.py --horizon H` は学習時の予測期間と評価時の計画期間の両方を設定します。観測履歴は3画像のままで、学習サンプルの長さは H + 3 画像です。`simulate.py --horizon H` は保存済みモデルの計画期間だけを変更します。学習の標準値は10です。再評価では保存された期間と割引率を復元します。旧形式の重みは従来どおり30手、割引率0.95、価値関数なしで読み込みます。

### 学習済みモデルで動画を撮る

上の2条件のうち、価値関数ありの学習で作成した `checkpoint.pt` が必要です。Git から取得した評価ログだけでは実行できません。保存済みモデルを使って再評価し、俯瞰映像も保存できます。`--action-seed` はCEMのサンプリングに使います。

```sh
.venv/bin/python simulate.py --lewm-checkpoint results/my-lewm-online-h10-value/checkpoint.pt --horizon 10 --episodes 1 --replay-dir replays/lewm-eval
```

単体テストは `.venv/bin/python -m unittest -v test_lewm` で実行できます。

### Online 100話の長期比較

次のコマンドで2つのスクリプトがあり、学習オプションに `--checkpoint-interval` が表示されることを確認します。どちらかが欠ける場合は、この節の実行には長期比較に対応したコード一式が必要です。

```sh
ls evaluate_lewm.py compare_lewm.py
.venv/bin/python train_lewm.py --help
```

各条件を初期収集10話、初期更新1,000回から開始し、Online 100話で合計21,000回更新します。以下は学習と途中評価を順番に実行する例です。既存の結果と重ならない出力先を使ってください。

```sh
for flag in value no-value; do
  run="results/my-lewm-long-h10-$flag"
  .venv/bin/python train_lewm.py --"$flag" --collect-episodes 10 --updates 1000 \
    --online-episodes 100 --updates-per-episode 200 --horizon 10 --gamma 0.99 \
    --checkpoint-interval 10 --eval-episodes 10 --output-dir "$run" || break
  .venv/bin/python evaluate_lewm.py "$run" || break
done
```

両条件の途中評価までエラーなく終わったら、次のコマンドで集計します。

```sh
.venv/bin/python compare_lewm.py results/my-lewm-long-h10-value results/my-lewm-long-h10-no-value \
  results/my-lewm-long-h10-comparison
open results/my-lewm-long-h10-comparison/comparison.png
```

学習スクリプトは途中の重みを `online-010/` から `online-090/` に保存し、最終モデルを実行ディレクトリ直下に保存・評価します。途中評価は別プロセスで実行し、各時点で10話を評価します。学習中に別のターミナルから開始する場合は、同じ実験フォルダに移動し、対象の条件に合わせて `run=results/my-lewm-long-h10-value` などと指定します。設定ファイルの生成後に `.venv/bin/python evaluate_lewm.py "$run" --wait 1800` を使うと、各重みの保存を最大1,800秒待ちます。保存する重みは評価用で、最適化器と経験バッファは含みません。

比較スクリプトは各話のCSVと評価ログを照合し、`summary.csv` と `comparison.png` を生成します。枯渇しない話の継続時間は1,000で集計します。プレイヤー間の差は各話の消費数の絶対差の平均です。`value_loss_at_update` は該当更新の学習ミニバッチでの値です。

## 実験の背景と環境仕様

Ríos et al. (2023) の図1・2に対応する、2体でリンゴ畑を共有する環境です。著者コードの `two_agents_small` と `prob_type="meltingpot"` の設定を、Melting Pot 2.4.1 のカスタム環境APIに移植しています。 [論文](https://arxiv.org/abs/2305.11358) · [移植元のコミット](https://github.com/ManuelRios18/Commons-Tragedy/tree/ef6f5db)

### Python から利用する

以下を実験フォルダに `example.py` として保存し、`.venv/bin/python example.py` を実行します。

```python
from contextlib import closing

from commons_harvest import make_env

with closing(make_env()) as env:
    timestep = env.reset()
    timestep = env.step([1, 0])  # 1体目は前進、2体目は待機
    image = timestep.observation[0]["RGB"]
    apples_remaining = timestep.observation[0]["WORLD.APPLES_REMAINING"]
    consumption = timestep.observation[0]["WORLD.CONSUMPTION_BY_PLAYER"]
    print(image.shape, apples_remaining, consumption)
```

`env.step()` はプレイヤー順の行動IDを受け取ります。ID `0` から順に待機、前進、後退、左移動、右移動、左回転、右回転、ビームです。論文条件に合わせて学習方策に画像を渡す場合は、各プレイヤー自身の `RGB` を使います。`WORLD.RGB`、リンゴの残数、プレイヤー別消費数、ビームの命中情報は評価に使えます。

マップは17×12マスで、中央に13個のリンゴがあります。リンゴ1個につき報酬は1です。半径2以内の残存リンゴが0、1、2、3個以上の場合、各フレームの再生確率は順に `0`、`0.0025`、`0.005`、`0.025` です。ビームに当たったプレイヤーは25フレーム後に復帰します。エピソードの上限は1,000フレームです。
