# Commons Tragedy シミュレーション

Ríos et al. (2023) の図1・2に対応する、2体でリンゴ畑を共有する環境です。著者コードの `two_agents_small` と `prob_type="meltingpot"` の設定を、Melting Pot 2.4.1 のカスタム環境APIに移植しています。 [論文](https://arxiv.org/abs/2305.11358) · [移植元のコミット](https://github.com/ManuelRios18/Commons-Tragedy/tree/ef6f5db)

## セットアップと実行

次のコマンドはリポジトリ直下から実行します。

```sh
cd experiments/Commons-Tragedy
uv venv --python 3.13
uv pip install -r requirements.txt
.venv/bin/python simulate.py --episodes 3
```

各エピソードの終了時に、環境ステップ数、プレイヤー別消費数、1体あたりの消費数 `efficiency` をJSONで出力します。`--action-seed` はランダム方策が選ぶ行動の乱数シードです。環境内のスポーンやリンゴの再生はMelting Pot側の乱数に従います。画面表示やGPUの設定は不要です。

## 実験結果の保存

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
.venv/bin/python train_ppo.py --iterations 10 --eval-episodes 3 --output-dir results/ppo
```

学習後の方策から行動をサンプリングして評価します。`results/ppo/checkpoint/` に RLlib のチェックポイントを、`results/ppo/episode-001.png` 以降にエピソードごとのグラフを保存します。グラフの上段はマップに実っているリンゴの残数、下段はプレイヤー別と全体の累積消費数です。横軸は環境ステップで、初期状態から終了時点までを記録します。リンゴが再生すると残数は増え、消費数は食べた時点で加算されます。繰り返し実行する場合は、新しい `--output-dir` を指定してください。

## LeWorldModel（LeWM）を学習する

PPOと独立に、2体で共有する世界モデルを学習・評価できます。追加のパッケージや事前学習済みの重みは不要です。

```sh
.venv/bin/python train_lewm.py --collect-episodes 50 --updates 10000 --horizon 30 --device auto --batch-size 32 --eval-episodes 6 --save-replays --output-dir results/lewm
```

標準設定では50エピソード（各1,000ステップで計50,000環境ステップ）を収集し、10,000回更新します。2体分のRGB画像に約2.17 GiBのメモリを使います。

`--device auto` は学習時にPyTorchのMPS（Apple Metal）が利用できればMPSを、利用できなければCPUを選びます。`--device mps` または `--device cpu` で固定できます。環境と収集データはCPU側に置き、学習時にミニバッチだけを転送します。評価とリプレイでは、小さな予測を順に繰り返す行動計画が手元のMacで速かったCPUを使います。

1. ランダム行動でデータを収集し、メモリに保持します。各学習サンプルには、同一エピソードの同一プレイヤーの連続33画像と、その間の32行動を使います。最初の3画像と2行動は観測履歴で、残りの30行動について学習します。
2. 小型のVision Transformerで各プレイヤーの `RGB`（88×88）を符号化します。行動で条件付けた因果Transformerが1手先を予測し、その予測を履歴に加えて次の手を予測します。30手先まで実画像を途中で入力せずに予測し、各手の実画像を正解として使います。`../LeWorldModelNotebook.py` を参考に、予測の平均二乗誤差と表現の崩壊を防ぐSIGReg（係数0.09）を使います。各手の行動直前の潜在表現と行動から、リンゴを獲得する確率を予測します。状態の平均二乗誤差と報酬の二値交差エントロピーをそれぞれ30手分で平均し、全ステップを通して誤差逆伝播を行います。
3. 評価時はゴール画像の代わりに、各自の予測累積報酬（割引率0.95）を最大化します。各プレイヤーは独立に、離散行動用の交差エントロピー法（CEM）で30ステップ先までの行動列を24本ずつ2回探索します。各回の上位6本から行動の確率分布を更新し、最初の1手をその分布からサンプリングします。実行後は新しい観測で再計画します。全体マップや相手の観測は計画に使いません。

学習時は収集ステップ数と消費数、更新時の損失をJSONで出力します。`results/lewm/checkpoint.pt` にモデルの重み、`episode-001.png` 以降にPPOと同じ形式の評価グラフを保存します。各エピソードのCSVには初期状態からの残数とプレイヤー別累積消費数を記録し、`--save-replays` 指定時にはMP4も保存します。再学習には新しい出力先を指定してください。`--seed` は収集行動とPyTorchの乱数を制御します。環境内の乱数は固定されません。

`train_lewm.py --horizon H` は学習時の予測期間と評価時の計画期間の両方を設定します。観測履歴は3画像のままで、学習サンプルの長さは H + 3 画像です。`simulate.py --horizon H` は保存済みモデルの計画期間だけを変更します。両方とも標準値は30です。

保存済みモデルを使って再評価し、俯瞰映像も保存できます。`--action-seed` はCEMのサンプリングに使います。

```sh
.venv/bin/python simulate.py --lewm-checkpoint results/lewm/checkpoint.pt --horizon 30 --episodes 1 --replay-dir replays/lewm-eval
```

単体テストは `.venv/bin/python -m unittest -v test_lewm` で実行できます。

## 俯瞰リプレイを保存する

実験ディレクトリで `--replay-dir` を指定すると、マップ全体の映像をエピソードごとにMP4で保存します。

```sh
.venv/bin/python simulate.py --episodes 1 --replay-dir replays
```

上の例では `replays/episode-001.mp4` が作られます。初期状態から最終状態までを1ステップ1フレームで記録し、544×384ピクセル・30 fpsで保存します。ファイルが既にある場合は、別の出力先を指定してください。

## Pythonから利用する

```python
from contextlib import closing

from commons_harvest import make_env

with closing(make_env()) as env:
    timestep = env.reset()
    timestep = env.step([1, 0])  # 1体目は前進、2体目は待機
    image = timestep.observation[0]["RGB"]
    apples_remaining = timestep.observation[0]["WORLD.APPLES_REMAINING"]
    consumption = timestep.observation[0]["WORLD.CONSUMPTION_BY_PLAYER"]
```

`env.step()` はプレイヤー順の行動IDを受け取ります。ID `0` から順に待機、前進、後退、左移動、右移動、左回転、右回転、ビームです。論文条件に合わせて学習方策に画像を渡す場合は、各プレイヤー自身の `RGB` を使います。`WORLD.RGB`、リンゴの残数、プレイヤー別消費数、ビームの命中情報は評価に使えます。

マップは17×12マスで、中央に13個のリンゴがあります。リンゴ1個につき報酬は1です。半径2以内の残存リンゴが0、1、2、3個以上の場合、各フレームの再生確率は順に `0`、`0.0025`、`0.005`、`0.025` です。ビームに当たったプレイヤーは25フレーム後に復帰します。エピソードの上限は1,000フレームです。
