"""Run every training experiment over several seeds, resuming whatever is unfinished.

Each run is a separate process (``python -m scripts.train``), so a crash in one run never
affects the others, and every run inherits the resumable checkpointing of the trainer:
calling this script again after an interruption only trains what is missing.

Usage:
    python -m scripts.run_experiments                       # all experiments, seeds 42 7 123
    python -m scripts.run_experiments --experiments baseline tuned --seeds 42
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src.utils.common import get_logger, load_config

LOGGER = get_logger(__name__, log_file="6_results/logs/run_experiments.log")


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train all experiments over several seeds")
    parser.add_argument("--experiments", nargs="+", default=list(cfg["experiments"]))
    parser.add_argument("--seeds", nargs="+", type=int, default=[cfg["seed"], 7, 123])
    args = parser.parse_args()

    # Seed-major order: the main results (default seed) of every experiment come first.
    queue = [(exp, seed) for seed in args.seeds for exp in args.experiments]
    failures = []
    for i, (exp, seed) in enumerate(queue, 1):
        start = time.perf_counter()
        LOGGER.info("(%d/%d) %s, seed %d", i, len(queue), exp, seed)
        cmd = [sys.executable, "-m", "scripts.train", "--experiment", exp, "--seed", str(seed)]
        code = subprocess.call(cmd)
        LOGGER.info("(%d/%d) %s, seed %d -> exit %d in %.0f s", i, len(queue), exp, seed, code,
                    time.perf_counter() - start)
        if code != 0:
            failures.append((exp, seed))
    if failures:
        LOGGER.error("Failed runs: %s (re-run this script to resume them)", failures)
        sys.exit(1)
    LOGGER.info("All %d runs completed.", len(queue))


if __name__ == "__main__":
    main()
