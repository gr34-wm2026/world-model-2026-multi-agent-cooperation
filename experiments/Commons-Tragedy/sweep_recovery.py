"""Cross zero-neighbor probabilities with density-dependent regrowth scales."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from evaluate_recovery import evaluate, save


def collect(settings):
    args, scale, p0 = settings
    run = argparse.Namespace(**vars(args), regrowth_scale=scale, zero_neighbor_prob=p0)
    rows = [row for pair in ("CC", "CD", "DC", "DD") for row in evaluate((pair, run))]
    path = args.directory / f"k{scale:g}-p{p0:g}.csv"
    save(path, rows)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.5, 1, 2])
    parser.add_argument("--p0", type=float, nargs="+", default=[.00125, .0025, .005, .01])
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--horizons", type=int, nargs="+", default=[500, 1000, 2000, 3000])
    parser.add_argument("--action-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.episodes < 2 or min(args.horizons) <= 0 or args.workers < 1:
        parser.error("require >=2 episodes and positive horizons and worker count")
    jobs = [(args, k, p) for k, p in product(args.scales, args.p0)]
    if any(not 0 <= k <= 40 or not 0 <= p <= 1 for _, k, p in jobs):
        parser.error("regrowth probability outside [0, 1]")
    if len({(f"{k:g}", f"{p:g}") for _, k, p in jobs}) != len(jobs):
        parser.error("duplicate output filenames")
    args.directory.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(collect, jobs))


if __name__ == "__main__":
    main()
