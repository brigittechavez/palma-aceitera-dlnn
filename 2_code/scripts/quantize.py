"""Compare FP32, dynamic INT8 and static INT8 versions of the exported model.

Measures on-disk size, CPU latency and test-set quality for the three models and draws
the size/latency versus quality Pareto plot.

Usage:
    python -m scripts.quantize --experiment tuned
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.api.inference import softmax
from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.export.onnx_export import make_session, onnx_path_for
from src.quantization.ptq import (
    ImageCalibrationReader,
    cpu_supports_vnni,
    describe_quantized_ops,
    preprocess_model,
    quantize_dynamic_model,
    quantize_static_model,
)
from src.train.metrics import best_threshold, compute_metrics
from src.utils.common import device_info, ensure_dir, get_logger, load_config, read_json, resolve, save_json, set_seed
from src.utils.plotting import AMBER, BLUE, GREEN, apply_report_style

LOGGER = get_logger(__name__)

#: Display names of the three compared models (also the values of the ``model`` column).
FP32, INT8_DYNAMIC, INT8_STATIC = "FP32", "INT8 dynamic", "INT8 static"


def build_calibration_batches(cfg: dict, n_samples: int, batch_size: int = 8) -> tuple[list[np.ndarray], dict]:
    """Draw a class-stratified calibration set from the TRAINING split.

    Images go through the deterministic evaluation transform, i.e. exactly the inputs the
    deployed model will see.

    Args:
        cfg: full configuration.
        n_samples: approximate number of calibration images.
        batch_size: images per calibration batch.

    Returns:
        ``(batches, info)`` where ``info`` documents the calibration set.
    """
    data_cfg = cfg["data"]
    dataset = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "train", build_transforms("val", data_cfg))
    frame = dataset.frame
    # Stratified: the class proportions of the training split are preserved.
    chosen = []
    for _, group in frame.groupby("label"):
        take = max(1, int(round(n_samples * len(group) / len(frame))))
        chosen.append(group.sample(min(len(group), take), random_state=cfg["seed"]))
    per_class = pd.concat(chosen)
    indices = [frame.index.get_loc(i) for i in per_class.index]
    tensors = [dataset[i][0].numpy() for i in indices]
    batches = [np.stack(tensors[i : i + batch_size]) for i in range(0, len(tensors), batch_size)]
    info = {"n_samples": len(tensors), "batch_size": batch_size, "n_batches": len(batches),
            "class_distribution": per_class.label.value_counts().to_dict(), "split_used": "train"}
    LOGGER.info("Calibration: %d training images (%s)", len(tensors), info["class_distribution"])
    return batches, info


def session_probs(session, input_name: str, loader) -> tuple[np.ndarray, np.ndarray]:
    """Run a session over a whole loader.

    Returns:
        ``(labels, positive-class probabilities)``.
    """
    probs, truth = [], []
    for images, targets in loader:
        logits = session.run(None, {input_name: images.numpy()})[0]
        probs.append(softmax(logits)[:, 1])
        truth.append(targets.numpy())
    return np.concatenate(truth), np.concatenate(probs)


def measure_latency(session, input_name: str, image_size: int, batch_sizes=(1, 16), runs=60, warmup=8) -> dict:
    """Measure CPU latency per batch size.

    Args:
        session: ONNX Runtime session.
        input_name: name of the graph input.
        image_size: spatial size of the synthetic input.
        batch_sizes: batch sizes to measure.
        runs: timed iterations.
        warmup: untimed iterations.

    Returns:
        Mapping ``"b<size>" -> {"mean_ms", "p95_ms", "images_per_sec"}``.
    """
    out = {}
    for batch_size in batch_sizes:
        data = np.random.randn(batch_size, 3, image_size, image_size).astype(np.float32)
        for _ in range(warmup):
            session.run(None, {input_name: data})
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            session.run(None, {input_name: data})
            times.append((time.perf_counter() - start) * 1000)
        array = np.array(times)
        out[f"b{batch_size}"] = {
            "mean_ms": round(float(array.mean()), 3),
            "p95_ms": round(float(np.percentile(array, 95)), 3),
            "images_per_sec": round(batch_size / (array.mean() / 1000), 1),
        }
    return out


def pareto_plot(rows: list[dict], out_path: Path) -> None:
    """Pareto plot: model size and CPU latency against quality.

    Both panels carry accuracy, which is the axis the brief names, and the positive-class
    $F_1$ beside it. On a test set with 11% positives the two disagree sharply under
    quantization, and showing only one of them is what makes INT8 look either free or
    catastrophic depending on which was chosen.
    """
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colors = {FP32: BLUE, INT8_DYNAMIC: AMBER, INT8_STATIC: GREEN}
    for axis, (x_column, x_label, title) in zip(axes, [
            ("size_mb", "model size on disk (MB)", "Size versus quality"),
            ("latency_b1_ms", "mean CPU latency, B=1 (ms)", "Latency versus quality")]):
        for _, row in frame.iterrows():
            color = colors.get(row.model, "#888")
            axis.scatter(row[x_column], 100 * row.accuracy, s=150, color=color,
                         edgecolor="white", zorder=3)
            axis.scatter(row[x_column], 100 * row.f1_pos, s=130, color=color,
                         edgecolor=color, facecolor="white", marker="D", zorder=3)
            axis.plot([row[x_column], row[x_column]], [100 * row.accuracy, 100 * row.f1_pos],
                      color=color, linewidth=1.0, alpha=0.5, zorder=2)
            axis.annotate(row.model, (row[x_column], 100 * max(row.accuracy, row.f1_pos)),
                          textcoords="offset points", xytext=(0, 11), ha="center", fontsize=8)
        axis.set_xlabel(x_label)
        axis.set_ylabel("test accuracy / $F_1$ (%)")
        axis.set_title(title)
        # Headroom so the point labels never collide with the panel title.
        axis.set_ylim(min(100 * frame.f1_pos.min(), 100 * frame.accuracy.min()) - 8, 112)
    axes[1].set_xscale("log")
    legend = [Line2D([], [], marker="o", color="#555", linestyle="", markersize=8,
                     label="test accuracy"),
              Line2D([], [], marker="D", color="#555", linestyle="", markersize=7,
                     markerfacecolor="white", label="$F_1$ of class oil_palm")]
    axes[0].legend(handles=legend, loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Pareto frontier of post-training quantization", fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-training quantization: FP32 vs INT8 dynamic vs INT8 static")
    parser.add_argument("--experiment", default="tuned", choices=["baseline", "tuned"])
    parser.add_argument("--calib-samples", type=int, default=None,
                        help="number of calibration images (overrides the config)")
    parser.add_argument("--figure-only", action="store_true",
                        help="redraw the Pareto figure from the saved results and exit, "
                             "without repeating the quantization or the measurements")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger(__name__, log_file="6_results/logs/quantization_run.log")
    apply_report_style()

    cfg = load_config()
    if args.figure_only:
        saved = read_json("5_models/quant/quantization_results.json")
        if not saved:
            raise SystemExit("No saved results. Run this script without --figure-only first.")
        figure_path = ensure_dir(cfg["paths"]["figures"]) / "quantization_pareto.png"
        pareto_plot(saved["comparison"], figure_path)
        logger.info("Pareto figure redrawn from saved results: %s", figure_path)
        return

    set_seed(cfg["seed"])
    quant_cfg = cfg["quantization"]
    data_cfg, bench_cfg = cfg["data"], cfg["benchmark"]
    input_name = cfg["export"]["input_name"]
    threads = int(bench_cfg["num_threads"])
    image_size = int(data_cfg["image_size"])
    logger.info("Experiment: %s | hardware: %s", args.experiment, device_info())

    fp32_path = onnx_path_for(cfg, args.experiment)
    if not fp32_path.exists():
        raise SystemExit(f"Missing {fp32_path}. Run scripts.export_onnx first.")

    quant_dir = ensure_dir("5_models/quant")
    prepared = preprocess_model(fp32_path, quant_dir / f"{args.experiment}_prepared.onnx")

    n_calib = args.calib_samples or int(quant_cfg["calib_samples"])
    calib_batches, calib_info = build_calibration_batches(cfg, n_calib)
    reader = ImageCalibrationReader(calib_batches, input_name)

    results = read_json(f"6_results/logs/{args.experiment}_results.json")
    if results is None:
        raise SystemExit(f"Missing 6_results/logs/{args.experiment}_results.json. Run scripts.train first.")
    threshold = results["threshold"]

    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))
    loader = build_dataloader(test_ds, dict(cfg["loader"], batch_size=32), num_workers=2, persistent=False)
    # For a fair comparison each model selects its own threshold on VALIDATION: quantization
    # shifts the probability distribution, so reusing the FP32 threshold would conflate two
    # effects (genuine degradation and threshold mismatch).
    val_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    val_loader = build_dataloader(val_ds, dict(cfg["loader"], batch_size=32), num_workers=2, persistent=False)

    models: dict[str, dict] = {FP32: {"path": fp32_path, "config": {"weight": "FP32", "activation": "FP32"}}}

    dynamic_path = quant_dir / f"{args.experiment}_int8_dynamic.onnx"
    try:
        info = quantize_dynamic_model(prepared, dynamic_path, "QInt8")
    except Exception as exc:
        logger.warning("QInt8 failed (%s); retrying with QUInt8", exc)
        info = quantize_dynamic_model(prepared, dynamic_path, "QUInt8")
    # Activations are NOT kept in FP32: `DynamicQuantizeLinear` quantizes them on every
    # inference, with a scale derived from that tensor's min/max and no prior calibration.
    models[INT8_DYNAMIC] = {
        "path": dynamic_path,
        "config": {"weight": f"INT8 ({info['weight_type']})",
                   "activation": "INT8, scale recomputed on every inference (no calibration)"},
        **info}

    static_path = quant_dir / f"{args.experiment}_int8_static.onnx"
    reduce_range = not cpu_supports_vnni()
    info = quantize_static_model(prepared, static_path, reader, bool(quant_cfg["per_channel"]),
                                 str(quant_cfg["quant_format"]), str(quant_cfg["calibrate_method"]), reduce_range)
    models[INT8_STATIC] = {"path": static_path, "config": {"weight": "INT8", "activation": "INT8 (UInt8)"}, **info}

    rows, details = [], {}
    for name, entry in models.items():
        path = resolve(entry["path"])
        session = make_session(path, threads)
        val_labels, val_probs = session_probs(session, input_name, val_loader)
        own_threshold, _ = best_threshold(val_labels, val_probs, "f1_pos")
        test_labels, test_probs = session_probs(session, input_name, loader)
        metrics = compute_metrics(test_labels, test_probs, own_threshold)
        metrics_shared = compute_metrics(test_labels, test_probs, threshold)
        latency = measure_latency(session, input_name, image_size, tuple(bench_cfg["batch_sizes"]))
        ops = describe_quantized_ops(path)
        size_mb = round(path.stat().st_size / 2**20, 3)
        rows.append({
            "model": name, "file": path.name, "size_mb": size_mb,
            "own_threshold": round(own_threshold, 4),
            "accuracy": round(metrics["accuracy"], 4), "f1_pos": round(metrics["f1_pos"], 4),
            "f1_macro": round(metrics["f1_macro"], 4), "pr_auc": round(metrics.get("pr_auc", float("nan")), 4),
            "f1_pos_at_fp32_threshold": round(metrics_shared["f1_pos"], 4),
            "accuracy_at_fp32_threshold": round(metrics_shared["accuracy"], 4),
            "latency_b1_ms": latency["b1"]["mean_ms"], "latency_b16_ms": latency.get("b16", {}).get("mean_ms"),
            "img_per_s_b1": latency["b1"]["images_per_sec"],
        })
        details[name] = {"metrics_own_threshold": metrics, "metrics_fp32_threshold": metrics_shared,
                         "own_threshold": own_threshold, "latency": latency, "ops": ops,
                         "config": entry["config"], "size_mb": size_mb}
        logger.info("%s | %.2f MB | threshold %.3f | acc %.4f | F1 %.4f (F1 at FP32 threshold: %.4f) | %.2f ms (B=1)",
                    name, size_mb, own_threshold, metrics["accuracy"], metrics["f1_pos"],
                    metrics_shared["f1_pos"], latency["b1"]["mean_ms"])

    frame = pd.DataFrame(rows)
    base = frame[frame.model == FP32].iloc[0]
    frame["compression_x"] = (base.size_mb / frame.size_mb).round(2)
    frame["speedup_b1_x"] = (base.latency_b1_ms / frame.latency_b1_ms).round(2)
    frame["accuracy_drop_pp"] = ((base.accuracy - frame.accuracy) * 100).round(3)
    frame["f1_drop_pp"] = ((base.f1_pos - frame.f1_pos) * 100).round(3)

    out_csv = resolve("5_models/quant/quantization_comparison.csv")
    frame.to_csv(out_csv, index=False)
    figure_path = ensure_dir(cfg["paths"]["figures"]) / "quantization_pareto.png"
    pareto_plot(rows, figure_path)
    save_json({
        "experiment": args.experiment, "hardware": device_info(), "cpu": platform.processor(),
        "threads": threads, "threshold_fp32": threshold, "calibration": calib_info,
        "reduce_range": reduce_range, "vnni_detected": cpu_supports_vnni(),
        "comparison": frame.to_dict(orient="records"), "details": details,
    }, "5_models/quant/quantization_results.json")

    logger.info("\n%s", frame.to_string(index=False))
    logger.info("Pareto figure written to %s", figure_path)


if __name__ == "__main__":
    main()
