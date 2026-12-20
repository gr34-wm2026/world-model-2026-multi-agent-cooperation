"""Run complete episodes with two random or LeWM players and report consumption."""

import argparse
from contextlib import closing, contextmanager, nullcontext
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from commons_harvest import make_env


REPLAY_FPS = 30
REPLAY_SCALE = 4


@contextmanager
def replay_writer(path: Path, frame_size: tuple[int, int]):
    # Publish only complete recordings, and preserve existing files on reruns.
    with TemporaryDirectory(dir=path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / path.name
        writer = cv2.VideoWriter(
            str(temporary_path), cv2.VideoWriter_fourcc(*"mp4v"), REPLAY_FPS, frame_size
        )
        try:
            if not writer.isOpened():
                raise OSError(f"Could not open an MP4 writer for {path}")
            yield writer
        finally:
            writer.release()
        if not temporary_path.is_file() or not temporary_path.stat().st_size:
            raise OSError(f"Could not write MP4 replay to {path}")
        path.hardlink_to(temporary_path)


def local_rgb(timestep):
    return np.stack([obs["RGB"] for obs in timestep.observation])


def play_episode(env, policy, replay_path=None, history=None):
    policy.reset()
    timestep = env.reset()
    height, width = timestep.observation[0]["WORLD.RGB"].shape[:2]
    frame_size = (width * REPLAY_SCALE, height * REPLAY_SCALE)
    recording = nullcontext() if replay_path is None else replay_writer(replay_path, frame_size)

    steps = 0
    with recording as writer:
        while True:
            if history is not None:
                obs = timestep.observation[0]
                history.append([int(obs["WORLD.APPLES_REMAINING"]), *obs["WORLD.CONSUMPTION_BY_PLAYER"]])
            if writer is not None:
                world_rgb = timestep.observation[0]["WORLD.RGB"]
                frame = cv2.resize(world_rgb, frame_size, interpolation=cv2.INTER_NEAREST)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if timestep.last():
                break
            actions = policy(local_rgb(timestep))
            timestep = env.step(actions)
            steps += 1
    return timestep, steps


class RandomAgent:
    def __init__(self, specs, seed):
        self.specs = specs
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def __call__(self, rgb):
        return [self.rng.randrange(spec.num_values) for spec in self.specs]


def load_lewm(env, path, seed, horizon=None):
    import torch
    from lewm import LeWorldModel, LeWMAgent

    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = LeWorldModel(env.observation_spec()[0]["RGB"].shape, env.action_spec()[0].num_values,
                         gamma=checkpoint.get("gamma", 0.95), use_value=checkpoint.get("use_value", False))
    model.load_state_dict(checkpoint.get("model", checkpoint))
    if horizon is None:
        horizon = checkpoint.get("horizon", 30)
    torch.manual_seed(seed)
    return LeWMAgent(model, horizon=horizon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--lewm-checkpoint", type=Path, help="Use a trained LeWM instead of random actions")
    parser.add_argument("--horizon", type=int, help="LeWM planning steps (default: saved horizon or 30)")
    parser.add_argument("--action-seed", type=int, default=0)
    parser.add_argument("--replay-dir", type=Path, help="Save an overhead MP4 for each episode")
    args = parser.parse_args()
    if args.horizon is not None and (args.horizon < 1 or not args.lewm_checkpoint):
        parser.error("--horizon must be positive and requires --lewm-checkpoint")
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    replay_paths = [None] * args.episodes
    if args.replay_dir is not None:
        try:
            args.replay_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            parser.error(str(error))
        replay_paths = [
            args.replay_dir / f"episode-{episode:03d}.mp4"
            for episode in range(1, args.episodes + 1)
        ]
        for path in replay_paths:
            if path.exists():
                parser.error(f"Replay already exists: {path}. Use a different --replay-dir.")

    with closing(make_env()) as env:
        if args.lewm_checkpoint:
            policy = load_lewm(env, args.lewm_checkpoint, args.action_seed, args.horizon)
        else:
            policy = RandomAgent(env.action_spec(), args.action_seed)
        for episode, replay_path in enumerate(replay_paths, start=1):
            try:
                timestep, steps = play_episode(env, policy, replay_path)
            except OSError as error:
                parser.exit(1, f"Replay error: {error}\n")
            consumption = timestep.observation[0]["WORLD.CONSUMPTION_BY_PLAYER"].tolist()
            print(json.dumps({
                "episode": episode,
                "steps": steps,
                "consumption_by_player": consumption,
                "efficiency": sum(consumption) / len(consumption),
            }))


if __name__ == "__main__":
    main()
