from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_episode(history, path):
    steps = np.arange(len(history))
    figure = Figure(figsize=(9, 6), layout="constrained")
    stock, consumption = figure.subplots(2, 1, sharex=True)
    stock.step(steps, history[:, 0], where="post", color="tab:green")
    stock.set_ylabel("Apples remaining")
    for player, counts in enumerate(history[:, 1:].T, start=1):
        consumption.step(steps, counts, where="post", label=f"Player {player}")
    consumption.step(steps, history[:, 1:].sum(axis=1), where="post", label="Total", linestyle="--")
    consumption.set(xlabel="Environment step", ylabel="Cumulative apples consumed")
    consumption.legend(loc="upper left")
    for axis in (stock, consumption):
        axis.set_ylim(bottom=0)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=150)
