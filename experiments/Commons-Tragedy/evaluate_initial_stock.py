"""Vary initial apple occupancy without removing any of the 13 regrowth sites."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import random

from meltingpot import substrate

from analyze_regrowth import summarize
from commons_harvest import ASCII_MAP, PLAYER_ROLES, build_lab2d_settings, get_config
from evaluate_recovery import save
from payoff_matrix import THRESHOLDS, action


SITES = [i for i, char in enumerate(ASCII_MAP) if char == "A"]
HORIZONS = (50, 100, 200, 500, 1000)


def settings(*, roles, config):
    lab = build_lab2d_settings(roles=roles, config=config)
    sim = lab["simulation"]
    if len(config.occupied) < len(SITES):
        sim["charPrefabMap"] = {**sim["charPrefabMap"], "a": "empty"}
        apple = deepcopy(sim["prefabs"]["apple"])
        apple["name"] = "empty"
        manager = next(c for c in apple["components"] if c["component"] == "StateManager")
        # No updater group during reset. DensityRegrow assigns it on update.
        manager["kwargs"]["initialState"] = "appleWait"
        sim["prefabs"]["empty"] = apple
        sim["map"] = "".join("a" if c == "A" and i not in config.occupied else c
                             for i, c in enumerate(ASCII_MAP))
    return lab


def initial_env(occupied):
    config = get_config()
    config.episode_length = max(HORIZONS)
    config.lab2d_settings_builder = settings
    config.occupied = tuple(occupied)
    return substrate.build_from_config(config, roles=PLAYER_ROLES)


def run(job):
    count, episodes, seed = job
    rows = []
    layouts = random.Random(seed)
    for i in range(episodes):
        occupied = layouts.sample(SITES, len(SITES))[:count]
        with closing(initial_env(occupied)) as env:
            for pair in ("CC", "CD", "DC", "DD"):
                rng = random.Random(f"{seed}-{pair}-{i}")
                t = env.reset()
                actual = int(t.observation[0]["WORLD.APPLES_REMAINING"])
                if actual != count:
                    raise RuntimeError(f"expected {count} initial apples, got {actual}")
                for step in range(1, max(HORIZONS) + 1):
                    if int(t.observation[0]["WORLD.APPLES_REMAINING"]):
                        t = env.step([action(obs, THRESHOLDS[p], rng)
                                      for obs, p in zip(t.observation, pair)])
                    if step in HORIZONS:
                        obs = t.observation[0]
                        x, y = map(int, obs["WORLD.CONSUMPTION_BY_PLAYER"])
                        remaining = int(obs["WORLD.APPLES_REMAINING"])
                        rows.append(dict(initial=count, episode=i+1, seed=seed, pair=pair,
                                         layout="".join("1" if j in occupied else "0" for j in SITES),
                                         horizon=step, player1=x, player2=y, remaining=remaining,
                                         regrown=x+y+remaining-count, extinct=str(remaining == 0)))
    print(count, "done", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("at least two episodes required")
    args.directory.mkdir(parents=True, exist_ok=False)
    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(run, [(n, args.episodes, args.seed) for n in (3, 6, 9, 13)]):
            count = rows[0]["initial"]
            save(args.directory / f"initial-{count}.csv", rows)
            for h in HORIZONS:
                group = [r for r in rows if r["horizon"] == h]
                results.append(dict(initial=count, horizon=h, **summarize(group, 0)))
    save(args.directory / "summary.csv", results)


if __name__ == "__main__":
    main()
