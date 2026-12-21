# Commons Tragedy シミュレーション

2体のプレイヤーが同じ畑のリンゴを食べる実験です。まずは **手順1〜4** で、ランダムに動く2体を観察し、収穫数と動画を確認します。ここまでの作業にモデルの学習やGPUの設定は不要です。

協力と乱獲の比較は、[検討の経過](PAYOFF_HISTORY.md)と[利得行列分析レポート](PAYOFF_ANALYSIS.md)にまとめています。実験の詳細と手順は[利得行列と均衡の分析](#利得行列と均衡の分析)を参照してください。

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

## 利得行列と均衡の分析

この環境では、移動やビームなどの1手の価値が、位置、リンゴの配置、残り時間で変わります。そこで、ゲーム開始時に各プレイヤーが方策を1つ選び、最後まで使うと考えます。行をプレイヤー1、列をプレイヤー2として、各セルに2人の期待累積報酬を並べます。

$$
M_{xy}=(U_1(x,y),U_2(x,y)),\qquad
U_i(x,y)=\mathbb E_{\pi_x,\pi_y}\left[\sum_{t=0}^{999} r_{i,t}\right].
$$

ここで $r_{i,t}$ はそのステップで本人が食べたリンゴの個数です。割引はせず、初期配置、再生、行動選択の乱数について平均します。

### 最後の1個を取るコスト

畑の13マスを $F$、再生判定に使う生存リンゴの集合を $A$ とします。空きマス $z$ の半径2以内にあるリンゴの数を $n_z(A)$ とすると、1回の再生判定で新たに実る個数の期待値は、期待値の線形性から次のようになります。

$$
G(A)=\sum_{z\in F\setminus A}p(n_z(A)),\qquad
p(0)=0,\quad p(1)=0.0025,\quad p(2)=0.005,\quad p(n\ge3)=0.025.
$$

例えば中央に1個だけ残ると、他の12マスはすべて半径2以内なので $G=12\times0.0025=0.03$ 個です。端の最上段に1個だけなら対象は4マスで $G=0.01$ 個です。同じ残数でも配置によって再生量が変わります。

最後の1個を食べると本人は直ちに1点を得ますが、$G(\varnothing)=0$ なので以後は両者とも収穫できません。これが共有資源を使い切るコストです。一方、残すことで増える収穫のうち本人が取れる分は、相手の行動にも依存します。

### 実環境での推定

[payoff_matrix.py](payoff_matrix.py) では、両者とも畑まで最短距離を縮め、畑に入ったら畑内の上下左右の隣接マスから一様に移動先を選びます。ビームは使いません。次の2方策は待機条件だけが異なります。

- **C（収穫を控える）** は畑全体の残数が5個以下なら待ち、6個以上になると移動を再開します。同時に2人が取れるので、6個から4個まで減ることがあります。
- **D（採り続ける）** は残数が少なくても移動を続けます。

5個は比較用に選んだ閾値です。位置、向き、畑の地図、全体の残数を使うため、局所画像のみで学習したモデルとは観測条件が異なります。

手順3のあと、実験フォルダで実行できます。枯渇後の報酬は常に0なので、その時点で集計を終了します。行動の乱数だけを固定しており、環境側の乱数で結果は変動します。

```sh
.venv/bin/python payoff_matrix.py --episodes 50 --episode-length 1000 --action-seed 42
```

各組み合わせ50話、計200話の実測例です。プレイヤー番号の影響を均すため、同じ方策同士では各話の2人の平均を使い、異なる方策同士では CD と DC の結果を方策別にまとめました。セルの単位は（行の収穫数, 列の収穫数）です。

| 行 ＼ 列 | C | D |
|---|---:|---:|
| **C** | (51.06, 51.06) | (6.05, 13.49) |
| **D** | (13.49, 6.05) | (7.36, 7.36) |

行側の利得を $R=U(C,C), S=U(C,D), T=U(D,C), P=U(D,D)$ と書くと、標準誤差は順に 0.71、0.28、0.52、0.11 個でした。枯渇率は CC で 0%、混合ペアで 75%、DD で 100% でした。

### 相手に応じてどちらを選ぶか

- 相手が C なら、C を選ぶと D より $R-T=37.57$ 個多く取れます。
- 相手が D なら、D を選ぶと C より $P-S=1.31$ 個多く取れます。

したがって、この推定行列では **CC と DD がともに純粋戦略ナッシュ均衡**です。両者にとって CC が最良でも、DD から片方だけが収穫を控えると損をします。利得順序は $R>T>P>S$ で、鹿狩りゲームに対応します。囚人のジレンマに必要な $T>R$ は成立しません。

相手が開始時に C を選ぶ確率を $q$ とすると、C と D の期待利得の差は $q(R-T)-(1-q)(P-S)$ です。両者が無差別になる確率は

$$
q^*=\frac{P-S}{(R-T)+(P-S)}=\frac{1.31}{38.88}\approx 0.0337.
$$

この推定値では、相手が C を選ぶ確率が約3.4%を超えると C が有利です。これはエピソード開始時の方策選択の確率です。各ステップで待つ確率とは異なります。均衡と数値はこの2方策に限った結果で、閾値や移動方法を変えたり、ビームを使う方策を加えたりする場合は再評価が必要です。

### 方策を固定してエピソード長だけを変える実験

収穫を止める閾値は方策の一部です。上と同じ C（5個以下で待機）と D（枯渇まで移動）を固定し、環境の終了時刻だけを1,000から100ステップに短縮します。マップ、再生確率、報酬は共通です。利得の和の上限は上式の999から99になります。通常の学習と評価では従来どおり1,000ステップです。

```sh
.venv/bin/python payoff_matrix.py --episode-length 100 --episodes 100 --action-seed 42
```

各組み合わせ100話、計400話の実測例です。プレイヤー番号について上と同様に平均しました。

| 行 ＼ 列 | C | D |
|---|---:|---:|
| **C** | (8.570, 8.570) | (4.990, 10.760) |
| **D** | (10.760, 4.990) | (7.375, 7.375) |

標準誤差は R、S、T、P の順に0.158、0.158、0.159、0.083個でした。この推定行列では $T>R>P>S$ かつ $2R-T-S=1.390>0$ です。相手が C でも D でも自分は D が有利ですが、双方が D を選ぶと CC より1人平均1.195個少なくなります。

短いエピソードでは、資源を残して将来の再生から得られる収穫が限られます。1,000ステップの例と比べて $T-R$ が負から正に変わり、この2方策間で囚人のジレンマが生じました。この結果は自由に学習した方策間の利得順序を保証しません。

### 1,000ステップで再生確率だけを変える実験

C は5個以下で待機し、D は枯渇まで移動します。両方策、初期配置のルール、マップ、半径2、収穫報酬、終了時刻を固定し、周囲のリンゴ数が0、1、2、3個以上のときの再生確率を一律に $k$ 倍します。

$$
p_k = k (0, 0.0025, 0.005, 0.025).
$$

例えば $k=0.08$ なら、各空きマスの1ステップあたりの再生確率は順に **0%、0.02%、0.04%、0.2%** です。通常の `make_env()` は $k=1$ のままです。実験用には `make_env(regrowth_scale=0.08)` と指定できます。

**判定方法**　$T-R, R-P, P-S$ がすべて正なら囚人のジレンマです。加えて交互に裏切るより相互協力の平均利得が高い条件 $2R-T-S>0$ も確認します。CSV の `PD` は前者、`strong` は両方を満たすかを示します。

**再現手順**　以下は実験フォルダで実行します。再実行時は保存済みの結果を保護するため、新しい出力先を指定してください。行動の乱数だけを指定しているため、再測定値は変動します。

```sh
.venv/bin/python sweep_regrowth.py results/my-sweep .04 .06 .08 .09 .10 .11 .12 .13 .14 .16 .20 1 --episodes 30 --workers 4
.venv/bin/python sweep_regrowth.py results/my-sweep/validation .08 --episodes 100 --action-seed 137 --workers 1
.venv/bin/python analyze_regrowth.py results/my-sweep --penalty 0 0.5 1 2 > results/my-sweep/summary.csv
.venv/bin/python analyze_regrowth.py results/my-sweep/validation --penalty 0 0.5 1 2 > results/my-sweep/validation/summary.csv
.venv/bin/python plot_regrowth.py results/my-sweep
```

[探索結果](results/regrowth/summary.csv)は12条件で各組み合わせ30話、[追加検証](results/regrowth/validation/summary.csv)は各100話です。各フォルダの `scale-*.csv` に1話ごとの収穫数と枯渇の有無を保存しています。図の誤差棒は各差の推定値 ± 1.96 標準誤差です。各話の2人分の相関を保つため、各話の中で差や和を計算してから組み合わせ別の分散を合算しています。区間は各点の正規近似で、多重比較の補正はしていません。

![再生確率の倍率別の利得差。横軸は元の再生確率に対する百分率。元の100%は図から除外](results/regrowth/gaps.png)

**罰則なしの探索結果**　平均値で両条件を満たしたのは、元の再生確率の6%、8%、9%、10%、11%、12%、13%です。4%では $R<P$、14%、16%、20%、100%では $T<R$ でした。6%では $R-P$ が0.10個、11%では $T-R$ が0.03個しかなく、標本誤差がこれらの差を上回ります。未測定の倍率を含む連続区間や正確な境界を確定したわけではありません。

**8%での追加検証**　行動の乱数を変えた400話で、罰則なしの推定値は $T=9.030 > R=7.735 > P=6.565 > S=4.160$ でした。

| 利得差 | 推定値 | 近似95%信頼区間 |
|---|---:|---:|
| T − R | 1.295 | [0.90, 1.69] |
| R − P | 1.170 | [0.88, 1.46] |
| P − S | 2.405 | [2.15, 2.66] |
| 2R − T − S | 2.280 | [1.69, 2.87] |

### 枯渇時に両者へ罰則を課す場合

畑の残数が最初に0になったら、その場で両者から各 $c$ 点を一度だけ引くとします。方策は報酬を使わないので、収穫数 $X_i$ と枯渇の有無から、同じ対戦に対する利得を再計算できます。

$$
U_i^{(c)}(x,y) = E[X_i \mid x,y] - c\Pr(\text{枯渇}\mid x,y).
$$

これは固定方策の評価用の罰則です。学習時の報酬は変更していません。最後のリンゴを取った本人だけに課す場合や、罰則を含めて学習する場合には別の実験が必要です。

例えば元の4%では、枯渇率は CC が0%、混合ペアが80%、DD が100%でした。そのため、罰則を1点増やすと R は変わらず、T と S は各0.8点、P は1点下がります。

| 枯渇時の罰則（各人） | T | R | P | S | 判定 |
|---:|---:|---:|---:|---:|---|
| 0 | 8.63 | 5.88 | 6.55 | 4.42 | R < P |
| 1 | 7.83 | 5.88 | 5.55 | 3.62 | 囚人のジレンマ |
| 2 | 7.03 | 5.88 | 4.55 | 2.82 | 囚人のジレンマ |

この例の推定値では $R-P=-0.667+c$、$T-R=2.75-0.8c$ です。罰則が強すぎると単独で裏切る誘因も消えます。元の再生確率のままでは既に $T<R$ であり、CC は枯渇しないため、この罰則を増やしても $T>R$ にはなりません。

8%の追加検証では、混合ペアの枯渇率は76.5%で、$T-R=1.295-0.765c$ です。平均値では各1点の罰則でも囚人のジレンマが成立しますが、各2点では $T-R=-0.235$ となります。この差の近似95%信頼区間は約 [−0.63, 0.16] で、符号には不確かさがあります。

### 案A　周囲にリンゴがなくても再生する環境

`make_env(zero_neighbor_prob=0.0005)` は、各空きマスの半径2以内のリンゴが0個のときだけ、毎ステップ0.05%の確率で再生させます。畑全体が空になる前にも、孤立した空きマスには適用されます。周囲1個以上の確率は元の0.25%、0.5%、2.5%で、罰則はありません。既定値は従来どおり0です。`regrowth_scale` は周囲1個以上の確率に掛かり、`zero_neighbor_prob` は倍率と独立に設定します。

各マスが独立に再生すると仮定すると、空の畑で少なくとも1個が戻る確率は1ステップあたり $q=1-(1-0.0005)^{13}$、最初の再生までの平均は $1/q$ で約154ステップです。これは13個に戻るまでの時間とは異なります。

```sh
.venv/bin/python evaluate_recovery.py results/my-recovery --zero-neighbor-prob 0.0005 --episodes 12 --horizons 100 500 1000 2000 5000
```

C は5個以下で待機、D は0個で待機します。再生すると同じルールで移動を再開します。各組み合わせ12話の計48話を5,000ステップまで実行し、同じ軌跡の途中で累積報酬を集計しました。両方策は残り時間を参照しません。異なる時点の推定値は相関します。

| 経過ステップ | T | R | P | S | T − R |
|---:|---:|---:|---:|---:|---:|
| 100 | 10.42 | 9.33 | 7.71 | 5.46 | +1.08 |
| 500 | 14.46 | 27.46 | 9.88 | 6.00 | −13.00 |
| 1,000 | 18.96 | 48.79 | 11.79 | 6.50 | −29.83 |
| 2,000 | 28.96 | 95.17 | 16.13 | 7.54 | −66.21 |
| 5,000 | 58.96 | 232.21 | 28.08 | 11.63 | −173.25 |

100ステップでは平均値が囚人のジレンマの順序ですが、T − R の近似95%信頼区間は [−0.28, 2.44] です。500ステップ以降の測定点はすべて鹿狩り型です。DD の全12話で一度は空になり、その後に再生しました。5,000ステップまでの DD の空の時間は合計55,108 / 60,000ステップ（91.8%）です。自然回復を可能にしても、長期にわたって囚人のジレンマになる保証はありません。

[各話の記録](results/recovery/episodes.csv) の `extinct` はその時点までに一度でも空になったか、`empty_steps` は空だった累積ステップ数、`recoveries` は0個から1個以上に戻った回数です。[利得と標準誤差](results/recovery/summary.csv) も保存しています。

### 自然回復確率と再生倍率の組み合わせ

各空きマスから半径2以内のリンゴ数が0、1、2、3個以上のときの再生確率を、順に次のように設定します。

$$
p=(\epsilon,\ 0.0025k,\ 0.005k,\ 0.025k).
$$

自然回復確率 $\epsilon$ は、畑の他の場所にリンゴが残っていても、近くにリンゴのない空きマスに適用します。$\epsilon>0.0025k$ なら、近くに1個ある場合より0個の方が再生しやすくなります。元の密度に対する単調性を維持したい場合は $\epsilon\le 0.0025k$ に制限してください。

C は残数5個以下で待機、D は0個で待機し、両者とも再生後に同じルールで移動を再開します。罰則はありません。各時点 $H$ での累積収穫数を $X_i(H)$ とし、区間の利得を1,000ステップ換算で比較します。

$$
U_i(b,H)=\frac{1000}{H-b}\mathbb E[X_i(H)-X_i(b)].
$$

$b=0$ は全期間、$b=1000$ は初期の影響を減らすため最初の1,000ステップを除く場合です。同じ軌跡の途中を記録するため、時点間の推定値は独立ではありません。有限期間の観測であり、定常分布への収束は仮定していません。

**実験手順**　下の `base` は未使用のディレクトリ名にします。各条件の行動乱数は指定できますが、環境乱数は変動します。

```sh
base=results/my-recovery-grid
.venv/bin/python sweep_recovery.py "$base/grid"
.venv/bin/python evaluate_recovery.py "$base/check" --regrowth-scale 1 --zero-neighbor-prob .005 --episodes 8 --horizons 500 1000 2000 5000 10000 --action-seed 137
.venv/bin/python evaluate_recovery.py "$base/validation" --regrowth-scale .5 --zero-neighbor-prob .003 --episodes 10 --horizons 500 1000 2000 5000 10000 --action-seed 291
.venv/bin/python evaluate_recovery.py "$base/original-density" --regrowth-scale 1 --zero-neighbor-prob .0075 --episodes 8 --horizons 500 1000 2000 5000 10000 --action-seed 493
.venv/bin/python analyze_recovery.py "$base"/grid/k*.csv "$base"/*/episodes.csv > "$base/rates.csv"
.venv/bin/python analyze_recovery.py "$base"/*/episodes.csv --burn-in 5000 > "$base/late.csv"
.venv/bin/python plot_recovery.py "$base"
```

[集計結果](results/recovery-grid/rates.csv) の `start_exclusive` は除いたステップ数、`end` は集計の最終ステップです。各組み合わせの話数は `n`、標準誤差は `se_` で始まる列です。各フォルダの `episodes.csv` と `summary.csv` は累積個数の記録です。図の左は各組み合わせ4話の探索、右は各8〜10話の追加実験です。誤差棒は各推定値 ± 1.96 標準誤差で、多重比較補正はしていません。

![自然回復と再生倍率の探索と長期検証](results/recovery-grid/recovery.png)

**探索結果**　12条件のうち、1,001〜3,000ステップで $T>R>P>S$ を満たしたのは $(k,\epsilon)=(0.5,0.25\%)$ と $(1,1\%)$ の2点でした。以下の3点は探索と別に10,000ステップまで実行しました。数値は1,001〜10,000ステップの1人あたりの収穫数を1,000ステップに換算したものです。

| 再生倍率 | 自然回復確率 | T | R | P | S | T − R |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.50% | 47.89 | 48.18 | 28.28 | 5.22 | −0.29 |
| 1 | 0.75% | 60.97 | 48.58 | 37.10 | 6.51 | +12.39 |
| 0.5 | 0.30% | 28.89 | 24.44 | 17.21 | 2.38 | +4.45 |

倍率1・0.50%では、T − R の近似95%信頼区間が [−2.08, 1.49] で、符号を判断できません。残る2条件では500、1,000、2,000、5,000、10,000ステップの各累積値と、[後半5,000ステップ](results/recovery-grid/late.csv)だけの平均の両方で $T>R>P>S$ と $2R>T+S$ が成立しました。

周囲1個以上の再生確率を元のままにするなら、候補は `make_env(episode_length=10000, regrowth_scale=1.0, zero_neighbor_prob=0.0075)` です。周囲0個から順に0.75%、0.25%、0.50%、2.50%となり、孤立した空きマスの方が周囲1〜2個の空きマスより再生しやすくなります。探索した範囲では、再生確率が密度に対して単調非減少の条件で長期の囚人のジレンマを確認できませんでした。結果はこの固定2方策に限られます。
