"""Train a shared Ray RLlib PPO policy and plot apple counts during evaluation."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from gymnasium import spaces
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.tune import register_env
import torch

from commons_harvest import NUM_PLAYERS, make_env


ENV_NAME = "commons_harvest"
POLICY_ID = "shared_ppo"


class CommonsHarvestEnv(MultiAgentEnv):
    """Expose each player's local RGB and reward to RLlib."""

    def __init__(self, config=None):
        super().__init__()
        self.possible_agents = [f"player_{index + 1}" for index in range(NUM_PLAYERS)]
        self.agents = self.possible_agents.copy()
        self._env = make_env()
        self.observation_spaces = {
            agent: spaces.Box(0.0, 1.0, shape=spec["RGB"].shape, dtype=np.float32)
            for agent, spec in zip(self.agents, self._env.observation_spec(), strict=True)
        }
        self.action_spaces = {
            agent: spaces.Discrete(spec.num_values)
            for agent, spec in zip(self.agents, self._env.action_spec(), strict=True)
        }

    def _observations_and_infos(self, timestep):
        observations = {}
        infos = {}
        apples = int(timestep.observation[0]["WORLD.APPLES_REMAINING"])
        consumption = timestep.observation[0]["WORLD.CONSUMPTION_BY_PLAYER"]
        for index, agent in enumerate(self.agents):
            observations[agent] = timestep.observation[index]["RGB"].astype(np.float32) / 255
            infos[agent] = {"apples_remaining": apples, "apples_consumed": int(consumption[index])}
        return observations, infos

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        return self._observations_and_infos(self._env.reset())

    def step(self, action_dict):
        timestep = self._env.step([int(action_dict[agent]) for agent in self.agents])
        observations, infos = self._observations_and_infos(timestep)
        rewards = {agent: float(reward) for agent, reward in zip(self.agents, timestep.reward)}
        terminated = timestep.last() and timestep.discount == 0
        truncated = timestep.last() and not terminated
        return observations, rewards, {"__all__": terminated}, {"__all__": truncated}, infos

    def close(self):
        self._env.close()


def shared_policy(agent_id, episode, **kwargs):
    return POLICY_ID


def ppo_config():
    return (
        PPOConfig()
        .environment(ENV_NAME)
        .framework("torch")
        .env_runners(num_env_runners=0, rollout_fragment_length=128)
        .multi_agent(policies={POLICY_ID}, policy_mapping_fn=shared_policy)
        .training(train_batch_size_per_learner=1024, minibatch_size=128, num_epochs=4)
        .rl_module(model_config=DefaultModelConfig(
            conv_filters=[[16, 8, 4], [32, 4, 2], [32, 3, 2]],
            head_fcnet_hiddens=[128],
        ))
    )


@torch.inference_mode()
def evaluate_episode(module, env):
    observations, infos = env.reset()
    agents = env.agents
    history = []
    finished = False
    while True:
        apples = infos[agents[0]]["apples_remaining"]
        consumption = [infos[agent]["apples_consumed"] for agent in agents]
        history.append([apples, *consumption])
        if finished:
            return np.array(history)

        batch = torch.from_numpy(np.stack([observations[agent] for agent in agents]))
        output = module.forward_inference({Columns.OBS: batch})
        actions = torch.distributions.Categorical(logits=output[Columns.ACTION_DIST_INPUTS])
        observations, _, terminated, truncated, infos = env.step(
            dict(zip(agents, actions.sample().tolist(), strict=True))
        )
        finished = terminated["__all__"] or truncated["__all__"]


def plot_episode(history, path):
    steps = np.arange(len(history))
    figure = Figure(figsize=(9, 6), layout="constrained")
    stock, consumption = figure.subplots(2, 1, sharex=True)
    stock.step(steps, history[:, 0], where="post", color="tab:green")
    stock.set_ylabel("Apples remaining")
    for player, counts in enumerate(history[:, 1:].T, start=1):
        consumption.step(steps, counts, where="post", label=f"Player {player}")
    consumption.step(steps, history[:, 1:].sum(axis=1), where="post", label="Total", linestyle="--")
    consumption.set(xlabel="Environment step", ylabel="Cumulative apples consumed")
    consumption.legend(loc="upper left")
    for axis in (stock, consumption):
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ppo"))
    args = parser.parse_args()
    if min(args.iterations, args.eval_episodes) < 1:
        parser.error("--iterations and --eval-episodes must be at least 1")

    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(str(error))

    ray.init(include_dashboard=False)
    try:
        register_env(ENV_NAME, CommonsHarvestEnv)
        algorithm = ppo_config().build_algo()
        try:
            for iteration in range(1, args.iterations + 1):
                result = algorithm.train()
                print(json.dumps({
                    "iteration": iteration,
                    "env_steps": result["num_env_steps_sampled_lifetime"],
                }), flush=True)

            checkpoint = algorithm.save_to_path(output_dir / "checkpoint")
            print(f"Checkpoint saved to {checkpoint}", flush=True)
            module = algorithm.get_module(POLICY_ID).eval()
            with closing(CommonsHarvestEnv()) as env:
                for episode in range(1, args.eval_episodes + 1):
                    history = evaluate_episode(module, env)
                    path = output_dir / f"episode-{episode:03d}.png"
                    plot_episode(history, path)
                    print(json.dumps({
                        "episode": episode,
                        "steps": len(history) - 1,
                        "apples_remaining": int(history[-1, 0]),
                        "consumption_by_player": history[-1, 1:].tolist(),
                        "plot": str(path),
                    }), flush=True)
        finally:
            algorithm.stop()
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
