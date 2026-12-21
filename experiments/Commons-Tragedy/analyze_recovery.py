"""Compare cumulative and post-burn-in payoffs per 1,000 environment steps."""

import argparse
import csv
from pathlib import Path
import sys

from analyze_regrowth import summarize


def rates(path, burn_in):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    settings = {(float(r["scale"]), float(r["p0"]), int(r["seed"])) for r in rows}
    if len(settings) != 1:
        raise ValueError(f"expected one configuration per file: {path}")
    k, p0, seed = settings.pop()
    by_time = {}
    for row in rows:
        key = row["pair"], row["episode"]
        group = by_time.setdefault(int(row["horizon"]), {})
        if key in group:
            raise ValueError(f"duplicate observation: {path}")
        group[key] = row
    if burn_in not in by_time or burn_in >= max(by_time):
        raise ValueError(f"need a recorded burn-in time before the final step: {path}")
    for end in sorted(by_time):
        if by_time[end].keys() != by_time[burn_in].keys():
            raise ValueError(f"inconsistent episodes: {path}")
        for start in ([0, burn_in] if end > burn_in else [0]):
            samples = []
            for key, row in by_time[end].items():
                base = by_time[start][key] if start else {}
                diff = {name: int(row[name]) - int(base.get(name, 0))
                        for name in ("player1", "player2", "empty_steps")}
                if min(diff.values()) < 0:
                    raise ValueError(f"counters decreased: {path}")
                samples.append(dict(pair=row["pair"], extinct=str(diff["empty_steps"] > 0), **diff))
            out = summarize(samples, 0)
            for name in ("R", "S", "T", "P", "T-R", "R-P", "P-S", "2R-T-S"):
                for prefix in ("", "se_"):
                    out[prefix + name] *= 1000 / (end - start)
            yield dict(scale=k, p0=p0, seed=seed, start_exclusive=start, end=end, **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--burn-in", type=int, default=1000)
    args = parser.parse_args()
    writer = None
    for path in args.files:
        for row in rates(path, args.burn_in):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
