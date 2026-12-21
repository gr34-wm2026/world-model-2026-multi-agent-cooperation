"""Estimate payoff contrasts, optionally charging both players once at extinction."""

import argparse
import csv
import math
from pathlib import Path
import statistics
import sys


def summarize(rows, penalty):
    groups = {pair: [] for pair in ("CC", "CD", "DC", "DD")}
    extinct = dict.fromkeys(groups, 0)
    for row in rows:
        pair = row["pair"]
        event = int(row["extinct"] == "True")
        extinct[pair] += event
        groups[pair].append(tuple(int(row[key]) - penalty * event for key in ("player1", "player2")))
    n = len(groups["CC"])
    if n < 2 or any(len(group) != n for group in groups.values()):
        raise ValueError("need balanced samples with at least two episodes per pair")

    # Individual players from one episode are correlated. Estimate each
    # contrast within an episode before combining independent pair groups.
    result = dict(n=n, penalty=penalty)
    for pair, count in extinct.items():
        result["ext_" + pair] = count / n
    for name, (r, s, t, p) in {
        "R": (1, 0, 0, 0), "S": (0, 1, 0, 0),
        "T": (0, 0, 1, 0), "P": (0, 0, 0, 1),
        "T-R": (-1, 0, 1, 0), "R-P": (1, 0, 0, -1),
        "P-S": (0, -1, 0, 1), "2R-T-S": (2, -1, -1, 0),
    }.items():
        weights = {"CC": (r/2, r/2), "CD": (s/2, t/2),
                   "DC": (t/2, s/2), "DD": (p/2, p/2)}
        mean = variance = 0.0
        for pair, (a, b) in weights.items():
            values = [a*x + b*y for x, y in groups[pair]]
            mean += statistics.mean(values)
            variance += statistics.variance(values) / n
        result[name] = mean
        result["se_" + name] = math.sqrt(variance)
    result["PD"] = result["T"] > result["R"] > result["P"] > result["S"]
    result["strong"] = result["PD"] and result["2R-T-S"] > 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--penalty", type=float, nargs="+", default=[0])
    args = parser.parse_args()
    if any(not math.isfinite(c) or c < 0 for c in args.penalty):
        parser.error("penalty must be finite and nonnegative")
    writer = None
    for path in sorted(args.directory.glob("scale-*.csv"), key=lambda p: float(p.stem[6:])):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for cost in args.penalty:
            result = {"scale": rows[0]["scale"], **summarize(rows, cost)}
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=result.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
    if writer is None:
        parser.error("no scale-*.csv files found")


if __name__ == "__main__":
    main()
