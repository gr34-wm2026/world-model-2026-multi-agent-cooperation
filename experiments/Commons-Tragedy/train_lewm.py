"""Train LeWorldModel with online CEM data and evaluate its discrete CEM policy."""

import argparse
from collections import deque
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from commons_harvest import make_env
from lewm import DEFAULT_HORIZON, HISTORY, LeWorldModel, LeWMAgent, training_device
from experiment_results import log_record, save_config, save_history
from plot_episode import plot_episode
from simulate import local_rgb, play_episode


def compute_returns(rewards, gamma):
    # One target per frame, including zero at the terminal observation.
    returns = rewards.new_zeros((len(rewards) + 1, rewards.size(1)))
    for t in reversed(range(len(rewards))):
        returns[t] = rewards[t] + gamma * returns[t + 1]
    return returns


def collect_episode(env, rng, gamma, policy=None):
    if policy is not None:
        policy.reset()
    timestep = env.reset()
    frames = [local_rgb(timestep)]
    actions, rewards = [], []
    specs = env.action_spec()
    while not timestep.last():
        action = (policy(frames[-1]) if policy is not None else
                  [int(rng.integers(spec.num_values)) for spec in specs])
        timestep = env.step(action)
        frames.append(local_rgb(timestep))
        actions.append(action)
        rewards.append(timestep.reward)
    rewards = torch.from_numpy(np.array(rewards, dtype=np.float32))
    return (torch.from_numpy(np.stack(frames)), torch.tensor(actions),
            rewards, compute_returns(rewards, gamma))


def sample_batch(episodes, batch_size, horizon=DEFAULT_HORIZON):
    transitions = HISTORY - 1 + horizon
    # Sample one player and one contiguous window per example, never across resets.
    frames, actions, rewards, returns = [], [], [], []
    for index in torch.randint(len(episodes), (batch_size,)).tolist():
        rgb, act, rew, ret = episodes[index]
        start = torch.randint(len(act) - transitions + 1, ()).item()
        player = torch.randint(act.size(1), ()).item()
        end = start + transitions
        frames.append(rgb[start:end + 1, player])
        actions.append(act[start:end, player])
        rewards.append(rew[start:end, player])
        returns.append(ret[start:end + 1, player])
    return tuple(torch.stack(items) for items in (frames, actions, rewards, returns))


def save_model(model, args, directory):
    # Publish only complete snapshots to concurrent evaluation processes.
    tmp = directory / "checkpoint.tmp"
    torch.save({"model": model.state_dict(), "gamma": args.gamma, "use_value": args.value,
                "horizon": args.horizon}, tmp)
    tmp.replace(directory / "checkpoint.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-episodes", type=int, default=50)
    parser.add_argument("--updates", type=int, default=10000, help="Initial random-data updates")
    parser.add_argument("--online-episodes", type=int, default=10)
    parser.add_argument("--updates-per-episode", type=int, default=200)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--value", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                        help="Autoregressive training and evaluation horizon")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto",
                        help="Training device. Evaluation uses CPU.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint-interval", type=int, default=0,
                        help="Save intermediate models every N online episodes (0 disables)")
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("results/lewm"))
    parser.add_argument("--save-replays", action="store_true")
    args = parser.parse_args()
    if min(args.collect_episodes, args.updates, args.eval_episodes, args.horizon) < 1 or args.batch_size < 2:
        parser.error("episode counts, updates and horizon must be positive and batch size at least 2")
    if args.online_episodes < 0 or args.updates_per_episode < 1 or not 0 <= args.gamma <= 1:
        parser.error("invalid online episode count, updates per episode or discount")
    if args.checkpoint_interval < 0:
        parser.error("--checkpoint-interval must be nonnegative")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        device = training_device(args.device)
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, RuntimeError) as error:
        parser.error(str(error))
    save_config(args)
    metrics_path = args.output_dir / "metrics.jsonl"

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(2)
    with closing(make_env()) as env:
        model = LeWorldModel(env.observation_spec()[0]["RGB"].shape, env.action_spec()[0].num_values,
                             gamma=args.gamma, use_value=args.value)
        # Match sampling across runs even when the extra head consumes RNG.
        torch.manual_seed(args.seed)
        log_record(metrics_path, {
            "train_device": str(device), "planning_device": "cpu", "horizon": args.horizon,
        })
        episodes = deque(maxlen=args.collect_episodes)
        for episode in range(1, args.collect_episodes + 1):
            episodes.append(collect_episode(env, rng, args.gamma))
            if episode % 10 == 0:
                log_record(metrics_path, {"collected_episodes": episode})
        log_record(metrics_path, {
            "env_steps": sum(len(a) for _, a, _, _ in episodes),
            "apples": sum(int(r.sum()) for _, _, r, _ in episodes),
        })
        if min(len(a) for _, a, _, _ in episodes) < HISTORY - 1 + args.horizon:
            parser.error("episode too short for the requested horizon and observation history")
        # Keep the uint8 replay buffer on CPU and transfer only sampled batches.
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        total_updates = args.updates + args.online_episodes * args.updates_per_episode
        env_steps = sum(len(ep[1]) for ep in episodes)
        for update in range(1, total_updates + 1):
            offset = update - args.updates - 1
            if offset >= 0 and offset % args.updates_per_episode == 0:
                # Keep optimizer parameters and training-mode BatchNorm on the training device.
                policy = LeWMAgent(deepcopy(model).cpu(), horizon=args.horizon)
                torch.set_num_threads(1)
                episode = collect_episode(env, rng, args.gamma, policy)
                torch.set_num_threads(2)
                episodes.append(episode)
                env_steps += len(episode[1])
                log_record(metrics_path, {
                    "online_episode": offset // args.updates_per_episode + 1,
                    "env_steps": env_steps, "consumption_by_player": episode[2].sum(0).tolist(),
                })
            log = update in (1, args.updates, total_updates) or update % 100 == 0
            batch = sample_batch(episodes, args.batch_size, args.horizon)
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(*(x.to(device, non_blocking=True) for x in batch))
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=log)
            optimizer.step()
            if log:
                names = ("loss", "prediction", "sigreg", "reward_loss")
                if args.value:
                    names += ("value_loss",)
                metrics = {key: value.item() for key, value in zip(names, losses, strict=True)}
                log_record(metrics_path, {"update": update, **metrics})

            completed = update - args.updates
            if (args.checkpoint_interval and 0 < completed < total_updates - args.updates
                    and completed % (args.checkpoint_interval * args.updates_per_episode) == 0):
                directory = args.output_dir / f"online-{completed // args.updates_per_episode:03d}"
                directory.mkdir()
                save_model(model, args, directory)

        del episodes, optimizer
        # Small sequential rollouts are faster on CPU than MPS on this Mac.
        model.cpu()
        save_model(model, args, args.output_dir)
        evaluate(env, model, args.output_dir, args.horizon, args.eval_episodes, args.seed, args.save_replays)


def evaluate(env, model, output_dir, horizon, eval_episodes, seed, save_replays=False):
    torch.set_num_threads(1)
    policy = LeWMAgent(model, horizon=horizon)
    for episode in range(1, eval_episodes + 1):
        history = []
        action_seed = seed + episode - 1
        torch.manual_seed(action_seed)
        base = output_dir / f"episode-{episode:03d}"
        replay = base.with_suffix(".mp4") if save_replays else None
        _, steps = play_episode(env, policy, replay_path=replay, history=history)
        history = np.array(history)
        save_history(base.with_suffix(".csv"), history)
        depleted = np.flatnonzero(history[:, 0] == 0)
        path = base.with_suffix(".png")
        plot_episode(history, path)
        log_record(output_dir / "evaluation.jsonl", {
            "episode": episode, "steps": steps, "action_seed": action_seed,
            "depletion_step": int(depleted[0]) if len(depleted) else None,
            "apples_remaining": int(history[-1, 0]),
            "consumption_by_player": history[-1, 1:].tolist(),
            "plot": str(path),
        })


if __name__ == "__main__":
    main()
