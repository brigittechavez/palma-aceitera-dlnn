"""Task 2 (electiva): compara FP32, INT8 dinámico e INT8 estático.

Mide tamaño en disco, latencia en CPU y exactitud en test para los tres modelos, y genera
el gráfico de Pareto que pide el enunciado.

Uso:
    python -m scripts.quantize --experiment tuned
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.api.inference import softmax
from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.export.onnx_export import make_session
from src.quantization.ptq import (
    ImageCalibrationReader,
    cpu_supports_vnni,
    describe_quantized_ops,
    preprocess_model,
    quantize_dynamic_model,
    quantize_static_model,
)
from src.train.metrics import best_threshold, compute_metrics
from src.utils.plotting import AMBAR, AZUL, VERDE, apply_report_style
from src.utils.common import device_info, ensure_dir, get_logger, load_config, resolve, save_json, set_seed

LOGGER = get_logger(__name__)


def build_calibration_batches(cfg: dict, n_samples: int, batch_size: int = 8) -> tuple[list[np.ndarray], dict]:
    """Toma imágenes de TRAIN, estratificadas por clase, como conjunto de calibración."""
    data_cfg = cfg["data"]
    dataset = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "train", build_transforms("val", data_cfg))
    frame = dataset.frame
    # Estratificado: se conserva la proporción de clases del entrenamiento.
    chosen = []
    for label, group in frame.groupby("label"):
        take = max(1, int(round(n_samples * len(group) / len(frame))))
        chosen.append(group.sample(min(len(group), take), random_state=cfg["seed"]))
    per_class = pd.concat(chosen)
    indices = [frame.index.get_loc(i) for i in per_class.index]
    tensors = [dataset[i][0].numpy() for i in indices]
    batches = [np.stack(tensors[i : i + batch_size]) for i in range(0, len(tensors), batch_size)]
    info = {"n_samples": len(tensors), "batch_size": batch_size, "n_batches": len(batches),
            "class_distribution": per_class.label.value_counts().to_dict(), "split_used": "train"}
    LOGGER.info("Calibración: %d imágenes de train (%s)", len(tensors), info["class_distribution"])
    return batches, info


def session_probs(session, input_name: str, loader) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (etiquetas, probabilidad de la clase positiva) para todo el loader."""
    probs, truth = [], []
    for images, targets in loader:
        logits = session.run(None, {input_name: images.numpy()})[0]
        probs.append(softmax(logits)[:, 1])
        truth.append(targets.numpy())
    return np.concatenate(truth), np.concatenate(probs)


def measure_latency(session, input_name: str, image_size: int, batch_sizes=(1, 16), runs=60, warmup=8) -> dict:
    """Latencia en CPU por tamaño de lote."""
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


def pareto_plot(rows: list[dict], out_path) -> None:
    """Gráfico de Pareto: tamaño y latencia frente a exactitud."""
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    colors = {"FP32": AZUL, "INT8 dinámico": AMBAR, "INT8 estático": VERDE}
    # Rótulos en inglés: la figura se inserta en el informe en inglés.
    nombre_en = {"FP32": "FP32", "INT8 dinámico": "INT8 dynamic", "INT8 estático": "INT8 static"}
    for _, row in frame.iterrows():
        color = colors.get(row.modelo, "#888")
        etiqueta = nombre_en.get(row.modelo, row.modelo)
        axes[0].scatter(row.tamano_mb, 100 * row.accuracy, s=140, color=color, edgecolor="white")
        axes[0].annotate(etiqueta, (row.tamano_mb, 100 * row.accuracy), textcoords="offset points",
                         xytext=(0, 11), ha="center", fontsize=8)
        axes[1].scatter(row.latencia_b1_ms, 100 * row.f1_pos, s=140, color=color, edgecolor="white")
        axes[1].annotate(etiqueta, (row.latencia_b1_ms, 100 * row.f1_pos), textcoords="offset points",
                         xytext=(0, 11), ha="center", fontsize=8)
    axes[0].set_xlabel("model size on disk (MB)")
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].set_title("Size versus accuracy")
    axes[1].set_xlabel("mean CPU latency, B=1 (ms)")
    axes[1].set_ylabel("$F_1$ of class palm (%)")
    axes[1].set_title("Latency versus $F_1$")
    axes[1].set_xscale("log")
    fig.suptitle("Pareto frontier of post-training quantization", fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cuantización post-entrenamiento (Task 2)")
    parser.add_argument("--experiment", default="tuned", choices=["baseline", "tuned"])
    parser.add_argument("--calib-samples", type=int, default=None)
    args = parser.parse_args()
    apply_report_style()

    cfg = load_config()
    set_seed(cfg["seed"])
    quant_cfg = cfg["quantization"]
    data_cfg, bench_cfg = cfg["data"], cfg["benchmark"]
    input_name = cfg["export"]["input_name"]
    threads = int(bench_cfg["num_threads"])
    image_size = int(data_cfg["image_size"])

    fp32_path = resolve(str(cfg["export"]["onnx_path"]).replace("tuned", args.experiment))
    if not fp32_path.exists():
        raise SystemExit(f"Falta {fp32_path}. Ejecuta scripts.export_onnx primero.")

    quant_dir = ensure_dir("artifacts/quant")
    prepared = preprocess_model(fp32_path, quant_dir / f"{args.experiment}_prepared.onnx")

    n_calib = args.calib_samples or int(quant_cfg["calib_samples"])
    calib_batches, calib_info = build_calibration_batches(cfg, n_calib)
    reader = ImageCalibrationReader(calib_batches, input_name)

    results = json.loads(resolve(f"artifacts/logs/{args.experiment}_results.json").read_text(encoding="utf-8"))
    threshold = results["threshold"]

    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))
    loader = build_dataloader(test_ds, dict(cfg["loader"], batch_size=32), num_workers=2, persistent=False)
    # Para que la comparación sea justa, cada motor elige su propio umbral en VALIDACIÓN:
    # cuantizar desplaza la distribución de probabilidades, así que reutilizar el umbral del
    # FP32 mide dos cosas a la vez (degradación real y desajuste de umbral).
    val_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    val_loader = build_dataloader(val_ds, dict(cfg["loader"], batch_size=32), num_workers=2, persistent=False)

    models: dict[str, dict] = {"FP32": {"path": fp32_path, "config": {"weight": "FP32", "activation": "FP32"}}}

    dynamic_path = quant_dir / f"{args.experiment}_int8_dynamic.onnx"
    try:
        info = quantize_dynamic_model(prepared, dynamic_path, "QInt8")
    except Exception as exc:
        LOGGER.warning("QInt8 falló (%s); se reintenta con QUInt8", exc)
        info = quantize_dynamic_model(prepared, dynamic_path, "QUInt8")
    # La activación NO queda en FP32: `DynamicQuantizeLinear` la cuantiza en cada inferencia,
    # con la escala sacada del min/max de ese tensor y sin calibración previa.
    models["INT8 dinámico"] = {
        "path": dynamic_path,
        "config": {"weight": f"INT8 ({info['weight_type']})",
                   "activation": "INT8, escala recalculada en cada inferencia (sin calibrar)"},
        **info}

    static_path = quant_dir / f"{args.experiment}_int8_static.onnx"
    reduce_range = not cpu_supports_vnni()
    info = quantize_static_model(prepared, static_path, reader, bool(quant_cfg["per_channel"]),
                                 str(quant_cfg["quant_format"]), str(quant_cfg["calibrate_method"]), reduce_range)
    models["INT8 estático"] = {"path": static_path, "config": {"weight": "INT8", "activation": "INT8 (UInt8)"}, **info}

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
            "modelo": name, "archivo": path.name, "tamano_mb": size_mb,
            "umbral_propio": round(own_threshold, 4),
            "accuracy": round(metrics["accuracy"], 4), "f1_pos": round(metrics["f1_pos"], 4),
            "f1_macro": round(metrics["f1_macro"], 4), "pr_auc": round(metrics.get("pr_auc", float("nan")), 4),
            "f1_pos_umbral_fp32": round(metrics_shared["f1_pos"], 4),
            "accuracy_umbral_fp32": round(metrics_shared["accuracy"], 4),
            "latencia_b1_ms": latency["b1"]["mean_ms"], "latencia_b16_ms": latency.get("b16", {}).get("mean_ms"),
            "img_por_s_b1": latency["b1"]["images_per_sec"],
        })
        details[name] = {"metrics_own_threshold": metrics, "metrics_fp32_threshold": metrics_shared,
                         "own_threshold": own_threshold, "latency": latency, "ops": ops,
                         "config": entry["config"], "size_mb": size_mb}
        LOGGER.info("%s | %.2f MB | umbral %.3f | acc %.4f | F1 %.4f (F1 con umbral FP32: %.4f) | %.2f ms (B=1)",
                    name, size_mb, own_threshold, metrics["accuracy"], metrics["f1_pos"],
                    metrics_shared["f1_pos"], latency["b1"]["mean_ms"])

    frame = pd.DataFrame(rows)
    base = frame[frame.modelo == "FP32"].iloc[0]
    frame["compresion_x"] = (base.tamano_mb / frame.tamano_mb).round(2)
    frame["speedup_b1_x"] = (base.latencia_b1_ms / frame.latencia_b1_ms).round(2)
    frame["caida_accuracy_pp"] = ((base.accuracy - frame.accuracy) * 100).round(3)
    frame["caida_f1_pp"] = ((base.f1_pos - frame.f1_pos) * 100).round(3)

    out_csv = resolve("artifacts/quant/quantization_comparison.csv")
    frame.to_csv(out_csv, index=False)
    pareto_plot(rows, ensure_dir("reports/figures") / "pareto_cuantizacion.png")
    save_json({
        "experiment": args.experiment, "hardware": device_info(), "cpu": platform.processor(),
        "threads": threads, "threshold_fp32": threshold, "calibration": calib_info,
        "reduce_range": reduce_range, "vnni_detected": cpu_supports_vnni(),
        "comparison": frame.to_dict(orient="records"), "details": details,
    }, "artifacts/quant/quantization_results.json")

    LOGGER.info("\n%s", frame.to_string(index=False))
    LOGGER.info("Figura de Pareto: reports/figures/pareto_cuantizacion.png")


if __name__ == "__main__":
    main()
