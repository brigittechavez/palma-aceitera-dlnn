"""Fase 3: exporta el modelo entrenado a ONNX, verifica la paridad y mide la latencia.

Uso:
    python -m scripts.export_onnx --experiment tuned
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.export.onnx_export import benchmark, check_structure, export_onnx, make_session, verify_parity
from src.models.factory import build_model
from src.train.metrics import compute_metrics
from src.utils.common import device_info, get_logger, load_config, resolve, save_json, set_seed

LOGGER = get_logger(__name__)


def load_trained(cfg: dict, experiment: str, device: str = "cpu"):
    """Reconstruye la arquitectura y carga los pesos del mejor checkpoint."""
    exp_cfg = cfg["experiments"][experiment]
    model = build_model(exp_cfg["arch"], 2, pretrained=False, freeze_backbone=False, head=exp_cfg["head"])
    ckpt_path = resolve(cfg["train_common"]["checkpoint_dir"]) / f"{experiment}_best.pt"
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.to(device).eval()
    LOGGER.info("Checkpoint %s cargado (época %s, %.2f MB)",
                ckpt_path.name, state.get("epoch"), ckpt_path.stat().st_size / 2**20)
    return model, exp_cfg, ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Exportación y verificación ONNX")
    parser.add_argument("--experiment", default="tuned", choices=["baseline", "tuned"])
    parser.add_argument("--parity-batches", type=int, default=12, help="Lotes de test para la paridad")
    parser.add_argument("--runs", type=int, default=None, help="Corridas del benchmark (sobrescribe el config)")
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="Omite la medición de latencia (útil si la CPU está ocupada)")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg, bench_cfg, export_cfg = cfg["data"], cfg["benchmark"], cfg["export"]
    threads = int(bench_cfg["num_threads"])
    torch.set_num_threads(threads)

    model, exp_cfg, ckpt_path = load_trained(cfg, args.experiment, "cpu")

    onnx_path = resolve(str(export_cfg["onnx_path"]).replace("tuned", args.experiment))
    export_onnx(model, onnx_path, data_cfg["image_size"], int(export_cfg["opset"]),
                export_cfg["input_name"], export_cfg["output_name"])
    structure = check_structure(onnx_path)
    LOGGER.info("Estructura ONNX: %s", {k: structure[k] for k in ("opset", "num_nodes", "input_shape", "size_mb")})

    session = make_session(onnx_path, threads)

    # Lotes reales de test (no ruido) para que la paridad se mida sobre la distribución real.
    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))
    loader = build_dataloader(test_ds, dict(cfg["loader"], batch_size=32), num_workers=2, persistent=False)
    batches, labels = [], []
    for i, (images, targets) in enumerate(loader):
        batches.append(images)
        labels.append(targets)
        if i + 1 >= args.parity_batches:
            break
    parity = verify_parity(model, session, batches, export_cfg["input_name"])
    LOGGER.info("Paridad: máx |Δlogits| = %.3e | acuerdo Top-1 = %.2f%% | %d muestras",
                parity["max_abs_logit_diff"], parity["top1_agreement_pct"], parity["samples_compared"])

    # Prueba explícita de los dynamic_axes: lotes de tamaños distintos al de exportación.
    dynamic_ok = {}
    for size in (1, 7, 16, 33):
        sample = torch.randn(size, 3, data_cfg["image_size"], data_cfg["image_size"])
        output = session.run(None, {export_cfg["input_name"]: sample.numpy()})[0]
        dynamic_ok[str(size)] = list(output.shape)
    LOGGER.info("dynamic_axes verificado: %s", dynamic_ok)

    runs = args.runs or int(bench_cfg["runs"])
    if args.skip_benchmark:
        LOGGER.warning("Benchmark omitido (--skip-benchmark)")
        bench: list[dict] = []
        frame = pd.DataFrame()
    else:
        LOGGER.info("Midiendo latencia (%d corridas, %d hilos)...", runs, threads)
        bench = benchmark(model, session, tuple(bench_cfg["batch_sizes"]), data_cfg["image_size"],
                          runs, int(bench_cfg["warmup"]), export_cfg["input_name"], threads)
        frame = pd.DataFrame(bench)
        LOGGER.info("\n%s", frame.to_string(index=False))

    # Métricas de calidad calculadas desde ONNX, para comprobar que el modelo servido es el evaluado.
    results_path = resolve(f"artifacts/logs/{args.experiment}_results.json")
    threshold = json.loads(results_path.read_text(encoding="utf-8"))["threshold"] if results_path.exists() else 0.5
    probs, truth = [], []
    for images, targets in loader:
        logits = session.run(None, {export_cfg["input_name"]: images.numpy()})[0]
        exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs.append(exponentials[:, 1] / exponentials.sum(axis=1))
        truth.append(targets.numpy())
    onnx_metrics = compute_metrics(np.concatenate(truth), np.concatenate(probs), threshold)
    LOGGER.info("Test desde ONNX: acc %.4f | F1 pos %.4f", onnx_metrics["accuracy"], onnx_metrics["f1_pos"])

    if not frame.empty:
        frame.to_csv(resolve(f"artifacts/onnx/benchmark_{args.experiment}.csv"), index=False)
    save_json(
        {
            "experiment": args.experiment,
            "hardware": device_info(),
            "checkpoint_mb": round(ckpt_path.stat().st_size / 2**20, 2),
            "onnx_path": str(onnx_path),
            "structure": structure,
            "parity": parity,
            "dynamic_axes_output_shapes": dynamic_ok,
            "benchmark": bench,
            "onnx_test_metrics": onnx_metrics,
            "threshold_used": threshold,
        },
        f"artifacts/onnx/verify_{args.experiment}.json",
    )
    LOGGER.info("Resultados guardados en artifacts/onnx/")


if __name__ == "__main__":
    main()
