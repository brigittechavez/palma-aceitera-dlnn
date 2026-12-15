"""Fase 1, paso 3: mide el throughput del DataLoader (tabla A.3 del informe).

Compara combinaciones de ``num_workers`` y ``pin_memory`` para justificar con datos la
configuración elegida, como pide la parte A del enunciado.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.utils.common import device_info, get_logger, load_config, resolve, save_json

LOGGER = get_logger(__name__)


def measure(dataset: OilPalmDataset, loader_cfg: dict, max_batches: int = 60) -> dict[str, float]:
    """Recorre el DataLoader y devuelve muestras por segundo."""
    loader = build_dataloader(dataset, loader_cfg, shuffle=True)
    iterator = iter(loader)
    # Calentamiento: la primera iteración paga el arranque de los procesos trabajadores.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark del DataLoader")
    parser.add_argument("--augment", default="minimal", choices=["minimal", "strong"])
    parser.add_argument("--max-batches", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config()
    results = []
    for workers in (0, 2, 4, 8):
        for pin in (False, True):
            if workers == 0 and pin:
                continue  # con 0 workers pin_memory aporta poco; se omite por brevedad
            loader_cfg = dict(cfg["loader"], num_workers=workers, pin_memory=pin)
            dataset = OilPalmDataset(
                cfg["data"]["manifest"], cfg["data"]["raw_root"], "train",
                build_transforms("train", cfg["data"], args.augment, cfg["experiments"]["tuned"]["augment_params"]),
            )
            stats = measure(dataset, loader_cfg, args.max_batches)
            row = {"num_workers": workers, "pin_memory": pin, "augment": args.augment, **stats}
            results.append(row)
            LOGGER.info("workers=%d pin=%s -> %.1f muestras/s", workers, pin, stats["samples_per_sec"])

    frame = pd.DataFrame(results)
    out = resolve(f"artifacts/logs/dataloader_throughput_{args.augment}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    save_json({"hardware": device_info(), "results": results, "batch_size": cfg["loader"]["batch_size"]},
              f"artifacts/logs/dataloader_throughput_{args.augment}.json")
    base = frame[frame.num_workers == 0].samples_per_sec.iloc[0]
    frame["speedup_vs_0_workers"] = (frame.samples_per_sec / base).round(2)
    LOGGER.info("\n%s", frame.to_string(index=False))
    LOGGER.info("Guardado en %s", out)


if __name__ == "__main__":
    main()
