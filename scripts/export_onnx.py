"""Export a trained model to ONNX, verify numerical parity and benchmark CPU latency.

Usage:
    python -m scripts.export_onnx --experiment tuned
    python -m scripts.export_onnx --experiment baseline --skip-benchmark
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.export.onnx_export import (benchmark, check_structure, export_onnx, make_session, onnx_path_for,
                                    verify_parity)
from src.models.factory import build_model
from src.train.metrics import compute_metrics
from src.utils.common import device_info, get_logger, load_config, read_json, resolve, save_json, set_seed

LOGGER = get_logger(__name__)


def load_trained(cfg: dict, experiment: str, device: str = "cpu") -> tuple[torch.nn.Module, dict, Path]:
    """Rebuild the architecture of an experiment and load its best checkpoint.

    Args:
        cfg: full configuration.
        experiment: experiment name (a key of ``cfg["experiments"]``).
        device: target device.

    Returns:
        ``(model in eval mode, experiment config, checkpoint path)``.
    """
    exp_cfg = cfg["experiments"][experiment]
    model = build_model(exp_cfg["arch"], len(cfg["data"]["class_names"]), pretrained=False,
                        freeze_backbone=False, head=exp_cfg["head"])
    ckpt_path = resolve(cfg["train_common"]["checkpoint_dir"]) / f"{experiment}_best.pt"
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    model.to(device).eval()
    LOGGER.info("Loaded checkpoint %s (epoch %s, %.2f MB)",
                ckpt_path.name, state.get("epoch"), ckpt_path.stat().st_size / 2**20)
    return model, exp_cfg, ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX export, parity verification and latency benchmark")
    parser.add_argument("--experiment", default="tuned", choices=["baseline", "tuned"])
    parser.add_argument("--parity-batches", type=int, default=12, help="number of test batches used for parity")
    parser.add_argument("--runs", type=int, default=None, help="benchmark iterations (overrides the config)")
    parser.add_argument("--skip-benchmark", action="store_true",
                        help="skip the latency measurement (e.g. when the CPU is busy)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger(__name__, log_file="artifacts/logs/onnx_export_run.log")

    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg, bench_cfg, export_cfg = cfg["data"], cfg["benchmark"], cfg["export"]
    threads = int(bench_cfg["num_threads"])
    torch.set_num_threads(threads)
    logger.info("Experiment: %s | hardware: %s", args.experiment, device_info())

    model, exp_cfg, ckpt_path = load_trained(cfg, args.experiment, "cpu")

    onnx_path = onnx_path_for(cfg, args.experiment)
    export_onnx(model, onnx_path, data_cfg["image_size"], int(export_cfg["opset"]),
                export_cfg["input_name"], export_cfg["output_name"])
    structure = check_structure(onnx_path)
    logger.info("ONNX structure: %s", {k: structure[k] for k in ("opset", "num_nodes", "input_shape", "size_mb")})

    session = make_session(onnx_path, threads)

    # Real test batches (not noise), so parity is measured on the actual input distribution.
    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))
    loader = build_dataloader(test_ds, dict(cfg["loader"], batch_size=32), num_workers=2, persistent=False)
    batches, labels = [], []
    for i, (images, targets) in enumerate(loader):
        batches.append(images)
        labels.append(targets)
        if i + 1 >= args.parity_batches:
            break
    parity = verify_parity(model, session, batches, export_cfg["input_name"])
    logger.info("Parity: max |delta logits| = %.3e | Top-1 agreement = %.2f%% | %d samples",
                parity["max_abs_logit_diff"], parity["top1_agreement_pct"], parity["samples_compared"])

    # Explicit check of dynamic_axes: batch sizes different from the export batch size.
    dynamic_ok = {}
    for size in (1, 7, 16, 33):
        sample = torch.randn(size, 3, data_cfg["image_size"], data_cfg["image_size"])
        output = session.run(None, {export_cfg["input_name"]: sample.numpy()})[0]
        dynamic_ok[str(size)] = list(output.shape)
    logger.info("dynamic_axes verified: %s", dynamic_ok)

    runs = args.runs or int(bench_cfg["runs"])
    if args.skip_benchmark:
        logger.warning("Benchmark skipped (--skip-benchmark)")
        bench: list[dict] = []
        frame = pd.DataFrame()
    else:
        logger.info("Measuring latency (%d runs, %d threads)...", runs, threads)
        bench = benchmark(model, session, tuple(bench_cfg["batch_sizes"]), data_cfg["image_size"],
                          runs, int(bench_cfg["warmup"]), export_cfg["input_name"], threads)
        frame = pd.DataFrame(bench)
        logger.info("\n%s", frame.to_string(index=False))

    # Quality metrics computed from ONNX on the full test split: confirms that the served
    # model is the evaluated one, using the threshold selected on validation.
    results = read_json(f"artifacts/logs/{args.experiment}_results.json") or {}
    threshold = float(results.get("threshold", 0.5))
    probs, truth = [], []
    for images, targets in loader:
        logits = session.run(None, {export_cfg["input_name"]: images.numpy()})[0]
        exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs.append(exponentials[:, 1] / exponentials.sum(axis=1))
        truth.append(targets.numpy())
    onnx_metrics = compute_metrics(np.concatenate(truth), np.concatenate(probs), threshold)
    logger.info("Test metrics from ONNX: acc %.4f | F1 pos %.4f", onnx_metrics["accuracy"], onnx_metrics["f1_pos"])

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
    logger.info("Results written to %s", resolve("artifacts/onnx"))


if __name__ == "__main__":
    main()
