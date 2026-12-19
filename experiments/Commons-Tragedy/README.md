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

## Ray RLlib で PPO を学習する

セットアップ後、実験ディレクトリで実行します。2体は同じ PPO 方策を共有します。各プレイヤーは自分の `RGB` を入力に、8種類の行動から選択し、自分が食べたリンゴに応じて報酬を受け取ります。学習は CPU で実行できます。

```sh
.venv/bin/python train_ppo.py --iterations 10 --eval-episodes 3 --output-dir results/ppo
```

学習後の方策から行動をサンプリングして評価します。`results/ppo/checkpoint/` に RLlib のチェックポイントを、`results/ppo/episode-001.png` 以降にエピソードごとのグラフを保存します。グラフの上段はマップに実っているリンゴの残数、下段はプレイヤー別と全体の累積消費数です。横軸は環境ステップで、初期状態から終了時点までを記録します。リンゴが再生すると残数は増え、消費数は食べた時点で加算されます。繰り返し実行する場合は、新しい `--output-dir` を指定してください。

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
