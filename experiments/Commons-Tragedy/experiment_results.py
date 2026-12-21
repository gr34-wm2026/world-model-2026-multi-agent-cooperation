"""Persist run arguments, JSON lines and per-step evaluation data."""

import json

import numpy as np


def save_config(args):
    path = args.output_dir / "config.json"
    path.write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")


def log_record(path, record):
    line = json.dumps(record)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def save_history(path, history):
    players = [f"player{i}" for i in range(1, history.shape[1])]
    np.savetxt(path, history, delimiter=",", fmt="%d",
               header=",".join(["remaining", *players]), comments="")
