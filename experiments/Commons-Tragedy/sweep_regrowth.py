"""Collect per-episode payoffs for fixed policies at different regrowth rates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
from pathlib import Path
import random

from commons_harvest import REGROWTH_PROBABILITIES, make_env
from payoff_matrix import THRESHOLDS, episode


def collect(job):
    scale, count, seed, directory = job
    path = directory / f"scale-{scale:g}.csv"
    rng = random.Random(seed)
    rows = []
    with closing(make_env(episode_length=1000, regrowth_scale=scale)) as env:
        for pair in ("CC", "CD", "DC", "DD"):
            thresholds = [THRESHOLDS[p] for p in pair]
            for i in range(count):
                rows.append((scale, pair, i + 1, seed, *episode(env, thresholds, rng, absorbing=True)))
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("scale", "pair", "episode", "seed", "player1", "player2", "extinct"))
        writer.writerows(rows)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("scales", nargs="+", type=float)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--action-seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 2 or args.workers < 1:
        parser.error("need at least two episodes and one worker")
    if any(not 0 <= s <= 1 / max(REGROWTH_PROBABILITIES) for s in args.scales):
        parser.error("invalid regrowth probability")
    paths = [args.directory / f"scale-{s:g}.csv" for s in args.scales]
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        parser.error("use distinct scales and an unused output path for each scale")
    args.directory.mkdir(parents=True, exist_ok=True)
    jobs = [(s, args.episodes, args.action_seed, args.directory) for s in args.scales]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(collect, jobs))


if __name__ == "__main__":
    main()
