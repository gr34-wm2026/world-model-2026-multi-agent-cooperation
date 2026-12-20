"""Validate held-out trajectories and summarize matched LeWM online runs."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(directory, count):
    results = records(directory / "evaluation.jsonl")
    if [r["episode"] for r in results] != list(range(1, count + 1)):
        raise ValueError(f"Unexpected episode sequence in {directory}")
    stats = []
    for record in results:
        path = directory / f"episode-{record['episode']:03d}.csv"
        history = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)
        stock = history[:, 0]
        a, b = history[-1, 1:]
        empty = np.flatnonzero(stock == 0)
        step = int(empty[0]) if empty.size else None
        if (len(stock) != record["steps"] + 1 or step != record["depletion_step"]
                or [a, b] != record["consumption_by_player"] or stock[-1] != record["apples_remaining"]):
            raise ValueError(f"Inconsistent log for {path}")
        stats.append([a + b, (a + b) / 2, step is None, record["steps"] if step is None else step,
                      abs(a - b), stock[-1], a + b - history[record["steps"] // 2, 1:].sum()])
    return dict(zip(("total", "efficiency", "survival_rate", "steps_until_empty_or_end",
                     "absolute_gap", "final_stock", "second_half_total"),
                    np.mean(stats, axis=0).round(3), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("value", type=Path)
    parser.add_argument("no_value", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True).ravel()
    panels = [("efficiency", "Apples per player"), ("survival_rate", "Fraction without depletion"),
              ("steps_until_empty_or_end", "Steps until depletion or episode end"),
              ("absolute_gap", "Absolute difference in player harvests")]
    rows = []
    common = None
    for root, value, color in [(args.value, True, "#00796b"), (args.no_value, False, "#b84c1b")]:
        config = json.loads((root / "config.json").read_text())
        del config["output_dir"]
        if config.pop("value") != value or (common is not None and common != config):
            raise ValueError("Expected matching training settings except for value head")
        common = config
        metrics = records(root / "metrics.jsonl")
        losses = {r["update"]: r for r in metrics if "update" in r}
        interval, end = config["checkpoint_interval"], config["online_episodes"]
        label = "LeWM + Value + Online" if value else "LeWM + Online"
        points = []
        for n in [*range(interval, end, interval), end]:
            directory = root if n == end else root / f"online-{n:03d}"
            update = config["updates"] + n * config["updates_per_episode"]
            row = dict(condition=label, online_episode=n, update=update, evaluations=config["eval_episodes"])
            row.update(summarize(directory, config["eval_episodes"]))
            row["value_loss_at_update"] = losses[update].get("value_loss")
            points.append(row)
        rows.extend(points)
        for ax, (field, title) in zip(axes, panels):
            ax.plot([r["online_episode"] for r in points], [r[field] for r in points],
                    marker="o", lw=2, ms=5, color=color, label=label)
            ax.set_title(title, loc="left")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.2)
    axes[1].set_ylim(-.04, 1.04)
    for ax in (axes[2], axes[3]):
        ax.set_xlabel("Online training episodes")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"{common['horizon']}-step CEM   /   {common['eval_episodes']} evaluation episodes per checkpoint")
    fig.savefig(args.output / "comparison.png", dpi=150)
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
