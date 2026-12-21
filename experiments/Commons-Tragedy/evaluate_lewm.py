"""Evaluate intermediate LeWM snapshots separately from training."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from commons_harvest import make_env
from simulate import load_lewm
from train_lewm import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--wait", type=int, default=0, help="Timeout in seconds per snapshot")
    args = parser.parse_args()
    config = json.loads((args.run / "config.json").read_text())
    interval = config["checkpoint_interval"]
    if interval <= 0:
        parser.error("training requires a positive --checkpoint-interval")
    with closing(make_env()) as env:
        for n in range(interval, config["online_episodes"], interval):
            directory = args.run / f"online-{n:03d}"
            path = directory / "checkpoint.pt"
            deadline = time.monotonic() + args.wait
            while not path.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(path)
                time.sleep(2)
            results = directory / "evaluation.jsonl"
            if results.exists():
                if len(results.read_text().splitlines()) == config["eval_episodes"]:
                    continue
                raise RuntimeError(f"Incomplete evaluation: {results}")
            policy = load_lewm(env, path, config["seed"])
            evaluate(env, policy.model, directory, policy.horizon, config["eval_episodes"], config["seed"])


if __name__ == "__main__":
    main()
