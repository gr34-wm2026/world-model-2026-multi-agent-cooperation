"""Measure time-dependent payoffs and recovery from an empty field."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
from pathlib import Path
import random

from analyze_regrowth import summarize
from commons_harvest import make_env
from payoff_matrix import THRESHOLDS, trajectory


def evaluate(job):
    pair, args = job
    thresholds = [THRESHOLDS[p] for p in pair]
    rng = random.Random(f"{args.action_seed}-{pair}")
    rows = []
    with closing(make_env(episode_length=max(args.horizons),
                          regrowth_scale=args.regrowth_scale,
                          zero_neighbor_prob=args.zero_neighbor_prob)) as env:
        for i in range(args.episodes):
            empty = False
            empty_steps = recoveries = 0
            for step, obs in enumerate(trajectory(env, thresholds, rng), start=1):
                now_empty = int(obs["WORLD.APPLES_REMAINING"]) == 0
                recoveries += int(empty and not now_empty)
                empty = now_empty
                empty_steps += int(empty)
                if step in args.horizons:
                    x, y = map(int, obs["WORLD.CONSUMPTION_BY_PLAYER"])
                    rows.append(dict(p0=args.zero_neighbor_prob, scale=args.regrowth_scale, seed=args.action_seed,
                                     pair=pair, episode=i+1, horizon=step, player1=x, player2=y,
                                     extinct=str(empty_steps > 0), empty_steps=empty_steps,
                                     recoveries=recoveries))
            assert step == max(args.horizons)
    return rows


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--regrowth-scale", type=float, default=1.0)
    parser.add_argument("--zero-neighbor-prob", type=float, default=0.0005)
    parser.add_argument("--horizons", type=int, nargs="+", default=[100, 500, 1000, 2000, 5000])
    parser.add_argument("--action-seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 2 or min(args.horizons) < 1 or not 0 <= args.zero_neighbor_prob <= 1:
        parser.error("invalid episode count, horizon or probability")
    args.directory.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        groups = pool.map(evaluate, [(pair, args) for pair in ("CC", "CD", "DC", "DD")])
        rows = [row for group in groups for row in group]
    save(args.directory / "episodes.csv", rows)
    results = []
    for h in sorted(set(args.horizons)):
        subset = [r for r in rows if r["horizon"] == h]
        result = summarize(subset, 0)
        results.append(dict(horizon=h, **result))
        print(h, {k: round(result[k], 3) for k in ("R", "S", "T", "P", "T-R", "P-S")})
    save(args.directory / "summary.csv", results)


if __name__ == "__main__":
    main()
