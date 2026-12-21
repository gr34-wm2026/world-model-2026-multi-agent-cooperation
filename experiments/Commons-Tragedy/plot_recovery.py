"""Plot the fixed recovery grid and the long-window checks from rates.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    base = parser.parse_args().directory
    with (base / "rates.csv").open() as f:
        rows = list(csv.DictReader(f))
    grid = {(float(r["scale"]), float(r["p0"])): r for r in rows
            if r["start_exclusive"] == "1000" and r["end"] == "3000"}
    ks = sorted({k for k, p in grid})
    probs = sorted({p for k, p in grid})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for y, k in enumerate(ks):
        for x, p in enumerate(probs):
            r = grid[k, p]
            if r["PD"] == "True":
                label, fill = "PD", "#126b61"
            elif float(r["T-R"]) <= 0:
                label, fill = "T ≤ R", "#435c82"
            else:
                label, fill = "R ≤ P", "#9e4b2e"
            ax.add_patch(Rectangle((x-.48,y-.48), .96,.96, color=fill))
            ax.text(x, y, label, ha="center", va="center", color="white", weight="bold")
    ax.set(xlim=(-.5, len(probs)-.5), ylim=(len(ks)-.5,-.5), ylabel="Density scale k",
           xlabel="Zero-neighbor probability per step")
    ax.set_xticks(range(len(probs)), [f"{p*100:g}%" for p in probs])
    ax.set_yticks(range(len(ks)), [f"{k:g}" for k in ks])
    ax.set_title("Grid estimates   |   steps 1,001–3,000", loc="left", pad=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bx.axvline(0, color="#333333", lw=1)
    tests = [r for r in rows if r["start_exclusive"] == "1000" and r["end"] == "10000"]
    for offset, key, color in [(-.12, "T-R", "#126b61"), (.12, "R-P", "#9e4b2e")]:
        bx.errorbar([float(r[key]) for r in tests], [i+offset for i in range(len(tests))],
                    xerr=[1.96*float(r["se_"+key]) for r in tests], color=color,
                    fmt="o", capsize=4, label=key)
    bx.set_yticks(range(len(tests)), [f"k={float(r['scale']):g}, {float(r['p0'])*100:g}%" for r in tests])
    bx.set_ylim(len(tests)-.5,-.5)
    bx.set_title("Payoff gaps   |   steps 1,001–10,000", loc="left", pad=15)
    bx.spines[["top","right","left"]].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("Apples per 1,000 steps (approx. 95% intervals)")
    bx.legend(frameon=False, loc="upper right", ncol=2)
    fig.savefig(base / "recovery.png", dpi=155)


if __name__ == "__main__":
    main()
