"""DataLoader throughput benchmark.

Compares combinations of ``num_workers`` and ``pin_memory`` so that the loader settings
in ``2_code/configs/config.yaml`` are justified by measurements rather than by convention.

Usage:
    python -m scripts.benchmark_dataloader --augment minimal
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.utils.common import device_info, get_logger, load_config, resolve, save_json

LOGGER = get_logger(__name__)


def measure(dataset: OilPalmDataset, loader_cfg: dict, max_batches: int = 60) -> dict[str, float]:
    """Iterate over the DataLoader and measure its throughput.

    Args:
        dataset: dataset to load.
        loader_cfg: loader settings under test.
        max_batches: number of timed batches.

    Returns:
        Samples per second, number of batches and elapsed time.
    """
    loader = build_dataloader(dataset, loader_cfg, shuffle=True)
    iterator = iter(loader)
    # Warm-up: the first iterations pay for worker process start-up.
    for _ in range(3):
        next(iterator)
    seen, start = 0, time.perf_counter()
    for i, (images, _) in enumerate(iterator):
        seen += images.shape[0]
        if i + 1 >= max_batches:
            break
    elapsed = time.perf_counter() - start
    del loader, iterator
    return {"samples_per_sec": round(seen / elapsed, 1), "batches": max_batches, "elapsed_s": round(elapsed, 2)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DataLoader throughput benchmark")
    parser.add_argument("--augment", default="minimal", choices=["minimal", "strong"])
    parser.add_argument("--max-batches", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger(__name__, log_file="6_results/logs/dataloader_benchmark_run.log")

    cfg = load_config()
    logger.info("Hardware: %s", device_info())
    results = []
    for workers in (0, 2, 4, 8):
        for pin in (False, True):
            if workers == 0 and pin:
                continue  # pin_memory brings little with synchronous loading; omitted
            loader_cfg = dict(cfg["loader"], num_workers=workers, pin_memory=pin)
            dataset = OilPalmDataset(
                cfg["data"]["manifest"], cfg["data"]["raw_root"], "train",
                build_transforms("train", cfg["data"], args.augment, cfg["experiments"]["tuned"]["augment_params"]),
            )
            stats = measure(dataset, loader_cfg, args.max_batches)
            row = {"num_workers": workers, "pin_memory": pin, "augment": args.augment, **stats}
            results.append(row)
            logger.info("workers=%d pin=%s -> %.1f samples/s", workers, pin, stats["samples_per_sec"])

    frame = pd.DataFrame(results)
    out = resolve(f"6_results/logs/dataloader_throughput_{args.augment}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    save_json({"hardware": device_info(), "results": results, "batch_size": cfg["loader"]["batch_size"]},
              f"6_results/logs/dataloader_throughput_{args.augment}.json")
    base = frame[frame.num_workers == 0].samples_per_sec.iloc[0]
    frame["speedup_vs_0_workers"] = (frame.samples_per_sec / base).round(2)
    logger.info("\n%s", frame.to_string(index=False))
    logger.info("Written to %s", out)


if __name__ == "__main__":
    main()
