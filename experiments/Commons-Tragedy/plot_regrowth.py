"""Plot payoff gaps for the reduced regrowth rates and the validation sample."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


def read(path):
    with path.open() as f:
        return [row for row in csv.DictReader(f)
                if float(row["penalty"]) == 0 and float(row["scale"]) < 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    base = parser.parse_args().directory
    rows = read(base / "summary.csv")
    check = read(base / "validation" / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    for ax, delta in zip(axes.flat, ("T-R", "R-P", "P-S", "2R-T-S")):
        ax.axhline(0, color="#27344a", lw=1)
        for data, color, marker, label in [(rows, "#14736c", "o", "Sweep (30 per pair)"),
                                            (check, "#c34d18", "D", "Check (100 per pair)")]:
            ax.errorbar([100 * float(r["scale"]) for r in data],
                        [float(r[delta]) for r in data],
                        yerr=[1.96 * float(r["se_" + delta]) for r in data],
                        fmt=marker, color=color, markersize=5, capsize=3, label=label)
        ax.set_title(delta, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.grid(axis="y", alpha=.15)
    axes[0, 1].legend(frameon=False, loc="upper left", fontsize=9)
    fig.supxlabel("Regrowth probability (% of original)")
    fig.supylabel("Payoff difference (apples per player)")
    fig.suptitle("Fixed policies, 1,000 steps, no penalty  |  Approx. 95% intervals")
    fig.savefig(base / "gaps.png", dpi=160)


if __name__ == "__main__":
    main()
