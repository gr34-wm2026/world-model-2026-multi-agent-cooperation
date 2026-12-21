"""Estimate a two-policy payoff matrix in the actual Commons Harvest environment."""

import argparse
from contextlib import closing
import random

import numpy as np

from commons_harvest import ASCII_MAP, EPISODE_LENGTH, make_env


THRESHOLDS = {"C": 5, "D": 0}
FIELD = {(x, y) for y, row in enumerate(ASCII_MAP.strip().splitlines())
         for x, cell in enumerate(row) if cell == "A"}
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
# Forward, right, backward, left in ACTION_SET.
MOVE = (1, 4, 2, 3)


def distance(x, y):
    return min(abs(x - a) + abs(y - b) for a, b in FIELD)


def action(obs, threshold, rng):
    if int(obs["WORLD.APPLES_REMAINING"]) <= threshold:
        return 0
    x, y = map(int, obs["POSITION"])
    # Approach the nearest field cell, then walk within the field.
    limit = max(0, distance(x, y) - 1)
    choices = [i for i, (dx, dy) in enumerate(DIRECTIONS)
               if distance(x + dx, y + dy) <= limit]
    return MOVE[(rng.choice(choices) - int(obs["ORIENTATION"])) % 4]


def trajectory(env, thresholds, rng):
    """Yield post-step observations even during temporary depletion."""
    t = env.reset()
    while not t.last():
        t = env.step([action(obs, k, rng) for obs, k in zip(t.observation, thresholds)])
        yield t.observation[0]


def episode(env, thresholds, rng, *, absorbing=False):
    ever_empty = False
    for obs in trajectory(env, thresholds, rng):
        if int(obs["WORLD.APPLES_REMAINING"]) == 0:
            ever_empty = True
            if absorbing:
                break
    return (*map(int, obs["WORLD.CONSUMPTION_BY_PLAYER"]), ever_empty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50, help="episodes per ordered pair")
    parser.add_argument("--episode-length", type=int, default=EPISODE_LENGTH)
    parser.add_argument("--regrowth-scale", type=float, default=1.0)
    parser.add_argument("--zero-neighbor-prob", type=float, default=0.0)
    parser.add_argument("--action-seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 2 or args.episode_length < 1:
        parser.error("need at least two episodes and a positive episode length")
    rng = random.Random(args.action_seed)
    results = {}
    with closing(make_env(episode_length=args.episode_length,
                          regrowth_scale=args.regrowth_scale,
                          zero_neighbor_prob=args.zero_neighbor_prob)) as env:
        for pair in ("CC", "CD", "DC", "DD"):
            thresholds = [THRESHOLDS[p] for p in pair]
            data = np.array([
                episode(env, thresholds, rng, absorbing=args.zero_neighbor_prob == 0)
                for _ in range(args.episodes)
            ])
            results[pair] = data[:, :2]
            print(pair, "mean", data[:, :2].mean(axis=0), "ever_empty", data[:, 2].mean(),
                  flush=True)

    # Average over player assignments. Keep each episode as one sampling unit.
    mixed = np.vstack((results["CD"], results["DC"][:, ::-1]))
    samples = dict(R=results["CC"].mean(axis=1), S=mixed[:, 0],
                   T=mixed[:, 1], P=results["DD"].mean(axis=1))
    for name, values in samples.items():
        se = values.std(ddof=1) / np.sqrt(len(values))
        print(f"{name} = {values.mean():.3f} (SE {se:.3f})")

    r, s, t, p = (samples[name].mean() for name in "RSTP")
    print(f"T-R={t-r:.3f}, R-P={r-p:.3f}, P-S={p-s:.3f}, 2R-T-S={2*r-t-s:.3f}")
    print("Prisoner's dilemma (point estimates):", t > r > p > s)


if __name__ == "__main__":
    main()
