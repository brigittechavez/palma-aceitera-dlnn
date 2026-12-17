"""Why does INT8 hurt this model, and how much of the loss can be recovered?

``scripts.quantize`` compares the three configurations required by the assignment. This
study goes further and explains the result:

1. **Configuration sweep.** Dynamic quantization with per-tensor vs per-channel weight
   scales and restricted to fully connected layers; static quantization with per-tensor vs
   per-channel scales, 7-bit vs 8-bit weights, and three calibration methods (MinMax,
   Entropy, Percentile).
2. **Layer-wise sensitivity.** Each Conv/Gemm node is quantized *alone* (all others kept in
   FP32) and the deviation of the output logits from FP32 is measured on a stratified
   validation subset. This ranks the layers by how much damage INT8 does to them.
3. **Mixed precision.** The ``N`` most sensitive nodes are kept in FP32 and everything
   else is quantized. ``N`` is chosen on the VALIDATION split as the smallest value whose
   F1 is within ``--tolerance`` of FP32; only that model is then reported on test.

Every decision (thresholds, calibration method, ``N``) is taken on validation; the test
split is used for reporting only.

Usage:
    python -m scripts.quantization_study
    python -m scripts.quantization_study --skip-latency      # accuracy only
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import onnx
import pandas as pd

from scripts.quantize import build_calibration_batches, measure_latency, session_probs
from src.api.inference import softmax
from src.data.dataset import OilPalmDataset, build_dataloader
from src.data.transforms import build_transforms
from src.export.onnx_export import make_session, onnx_path_for
from src.quantization.ptq import (
    ImageCalibrationReader, cpu_supports_vnni, preprocess_model, quantize_dynamic_model, quantize_static_model,
)
from src.train.metrics import best_threshold, compute_metrics
from src.utils.common import device_info, ensure_dir, get_logger, load_config, resolve, save_json, set_seed
from src.utils.plotting import apply_report_style

LOGGER = get_logger(__name__, log_file="artifacts/logs/quantization_study_run.log")


def evaluate(path, input_name: str, val_loader, test_loader, threads: int) -> dict:
    """Validation-selected threshold, then test metrics, for one ONNX model."""
    session = make_session(path, threads)
    val_y, val_p = session_probs(session, input_name, val_loader)
    threshold, val_f1 = best_threshold(val_y, val_p, "f1_pos")
    test_y, test_p = session_probs(session, input_name, test_loader)
    m = compute_metrics(test_y, test_p, threshold)
    return {"threshold": threshold, "val_f1_pos": val_f1, "test_f1_pos": m["f1_pos"],
            "test_accuracy": m["accuracy"], "test_pr_auc": m["pr_auc"], "test_roc_auc": m["roc_auc"],
            "size_mb": round(resolve(path).stat().st_size / 2**20, 3), "_test_probs": test_p}


def logits_on(path, input_name: str, batch: np.ndarray, threads: int) -> np.ndarray:
    return make_session(path, threads).run(None, {input_name: batch})[0]


def sensitivity_subset(cfg: dict, n_per_class: int) -> np.ndarray:
    """Stratified validation subset (equal classes) as a single preprocessed batch."""
    data_cfg = cfg["data"]
    ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    rng = np.random.default_rng(cfg["seed"])
    idx = np.concatenate([rng.choice(np.flatnonzero(ds.labels == c), n_per_class, replace=False) for c in (0, 1)])
    return np.stack([ds[i][0].numpy() for i in idx])


def plot_study(sweep: pd.DataFrame, sens: pd.DataFrame, mixed: pd.DataFrame, fp32_f1: float, out_path) -> None:
    apply_report_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.25, 1.2, 0.9]})
    ax = axes[0]
    order = sweep.sort_values("test_f1_pos")
    colors = ["C1" if v.startswith("dynamic") else "C2" for v in order.variant]
    ax.barh(order.variant, 100 * order.test_f1_pos, color=colors)
    ax.axvline(100 * fp32_f1, color="C0", ls="--", label="FP32")
    ax.set_xlabel("test F1 oil_palm (%)")
    ax.set_title("Configuration sweep")
    ax.legend(loc="lower right")

    ax = axes[1]
    top = sens.head(20).iloc[::-1]
    ax.barh(top.short_name, top.logit_mae, color="C3")
    ax.set_xlabel("mean |logit difference| vs FP32")
    ax.set_title("Layer sensitivity: 20 most sensitive nodes\n(node quantized alone)")
    ax.tick_params(axis="y", labelsize=7)

    ax = axes[2]
    ax.plot(mixed.n_fp32_nodes, 100 * mixed.val_f1_pos, marker="o", label="validation")
    ax.axhline(100 * mixed.attrs["fp32_val_f1"], color="C0", ls="--", label="FP32 (validation)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("most sensitive nodes kept in FP32 (N)")
    ax.set_ylabel("validation F1 (%)")
    ax.set_title("Mixed precision")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extended post-training quantization study")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--sens-calib", type=int, default=64, help="calibration images per sensitivity run")
    parser.add_argument("--sens-per-class", type=int, default=128, help="validation images per class for sensitivity")
    parser.add_argument("--mixed-n", nargs="+", type=int, default=[0, 1, 2, 4, 8, 12, 16, 24])
    parser.add_argument("--tolerance", type=float, default=0.01, help="allowed F1 drop vs FP32 on validation")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg, quant_cfg = cfg["data"], cfg["quantization"]
    input_name = cfg["export"]["input_name"]
    threads = int(cfg["benchmark"]["num_threads"])
    LOGGER.info("Hardware: %s | VNNI: %s", device_info(), cpu_supports_vnni())

    out_dir = ensure_dir("artifacts/quant/study")
    fp32 = onnx_path_for(cfg, args.experiment)
    prepared = preprocess_model(fp32, out_dir / f"{args.experiment}_prepared.onnx")

    calib_batches, calib_info = build_calibration_batches(cfg, int(quant_cfg["calib_samples"]))
    reader = ImageCalibrationReader(calib_batches, input_name)
    val_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "val", build_transforms("val", data_cfg))
    test_ds = OilPalmDataset(data_cfg["manifest"], data_cfg["raw_root"], "test", build_transforms("test", data_cfg))
    loader_cfg = dict(cfg["loader"], batch_size=32)
    val_loader = build_dataloader(val_ds, loader_cfg, num_workers=2, persistent=False)
    test_loader = build_dataloader(test_ds, loader_cfg, num_workers=2, persistent=False)

    # 1. Configuration sweep -------------------------------------------------------
    variants: dict[str, dict] = {"FP32": {"path": fp32}}
    sweep_specs = [
        ("dynamic, per-tensor", "dynamic", dict(per_channel=False)),
        ("dynamic, per-channel", "dynamic", dict(per_channel=True)),
        ("dynamic, MatMul/Gemm only", "dynamic", dict(op_types=["MatMul", "Gemm"])),
        ("static MinMax, per-tensor", "static", dict(per_channel=False, calibrate_method="MinMax")),
        ("static MinMax, per-channel, 7-bit", "static", dict(per_channel=True, calibrate_method="MinMax", reduce_range=True)),
        ("static MinMax, per-channel", "static", dict(per_channel=True, calibrate_method="MinMax")),
        ("static Entropy, per-channel", "static", dict(per_channel=True, calibrate_method="Entropy")),
        ("static Percentile, per-channel", "static", dict(per_channel=True, calibrate_method="Percentile")),
    ]
    for i, (name, kind, kwargs) in enumerate(sweep_specs):
        dst = out_dir / f"variant_{i:02d}.onnx"
        try:
            if kind == "dynamic":
                quantize_dynamic_model(prepared, dst, "QInt8", **kwargs)
            else:
                quantize_static_model(prepared, dst, reader, quant_format=str(quant_cfg["quant_format"]), **kwargs)
        except Exception as exc:  # an unsupported combination is reported, not fatal
            LOGGER.warning("%s failed: %s", name, exc)
            continue
        variants[name] = {"path": dst, "kind": kind, **kwargs}

    rows = []
    for name, entry in variants.items():
        res = evaluate(entry["path"], input_name, val_loader, test_loader, threads)
        entry["eval"] = res
        rows.append({"variant": name, **{k: v for k, v in res.items() if not k.startswith("_")}})
        LOGGER.info("%-36s size %6.2f MB | val F1 %.4f | test F1 %.4f | PR-AUC %.4f",
                    name, res["size_mb"], res["val_f1_pos"], res["test_f1_pos"], res["test_pr_auc"])
    fp32_eval = variants["FP32"]["eval"]
    sweep = pd.DataFrame([r for r in rows if r["variant"] != "FP32"])

    # Best static configuration, chosen on VALIDATION F1.
    statics = sweep[sweep.variant.str.startswith("static")]
    best_static = statics.sort_values("val_f1_pos", ascending=False).iloc[0].variant
    best_kwargs = {k: v for k, v in variants[best_static].items() if k not in ("path", "kind", "eval")}
    LOGGER.info("Best static configuration on validation: %s", best_static)

    # 2. Layer-wise sensitivity -----------------------------------------------------
    graph = onnx.load(str(prepared)).graph
    candidates = [n.name for n in graph.node if n.op_type in ("Conv", "Gemm", "MatMul")]
    sens_batch = sensitivity_subset(cfg, args.sens_per_class)
    ref_logits = logits_on(fp32, input_name, sens_batch, threads)
    ref_margin = ref_logits[:, 1] - ref_logits[:, 0]
    small_reader = ImageCalibrationReader(calib_batches[: max(1, args.sens_calib // 8)], input_name)
    sens_rows = []
    tmp = out_dir / "_single_node.onnx"
    for k, node in enumerate(candidates, 1):
        quantize_static_model(prepared, tmp, small_reader, quant_format=str(quant_cfg["quant_format"]),
                              nodes_to_quantize=[node], **best_kwargs)
        logits = logits_on(tmp, input_name, sens_batch, threads)
        margin = logits[:, 1] - logits[:, 0]
        sens_rows.append({"node": node, "logit_mae": float(np.mean(np.abs(margin - ref_margin))),
                          "top1_flips": int(np.sum((margin > 0) != (ref_margin > 0)))})
        if k % 10 == 0:
            LOGGER.info("sensitivity: %d/%d nodes", k, len(candidates))
    tmp.unlink(missing_ok=True)
    sens = pd.DataFrame(sens_rows).sort_values("logit_mae", ascending=False).reset_index(drop=True)
    sens["short_name"] = sens.node.str.replace("/features/", "", regex=False).str.slice(-38)
    sens["rank"] = np.arange(1, len(sens) + 1)
    sens.to_csv(resolve("artifacts/quant/layer_sensitivity.csv"), index=False)
    LOGGER.info("Most sensitive nodes:\n%s", sens.head(10)[["node", "logit_mae", "top1_flips"]].to_string(index=False))

    # 3. Mixed precision: N chosen on validation -------------------------------------
    mixed_rows, chosen_n = [], None
    for n in args.mixed_n:
        dst = out_dir / f"mixed_n{n:02d}.onnx"
        quantize_static_model(prepared, dst, reader, quant_format=str(quant_cfg["quant_format"]),
                              nodes_to_exclude=sens.node.head(n).tolist(), **best_kwargs)
        res = evaluate(dst, input_name, val_loader, test_loader, threads)
        mixed_rows.append({"n_fp32_nodes": n, "fraction_fp32": n / len(candidates),
                           **{k: v for k, v in res.items() if not k.startswith("_")}})
        LOGGER.info("mixed N=%2d | size %.2f MB | val F1 %.4f", n, res["size_mb"], res["val_f1_pos"])
        if chosen_n is None and res["val_f1_pos"] >= fp32_eval["val_f1_pos"] - args.tolerance:
            chosen_n = n
    mixed = pd.DataFrame(mixed_rows)
    mixed.attrs["fp32_val_f1"] = fp32_eval["val_f1_pos"]
    if chosen_n is None:
        chosen_n = int(mixed.sort_values("val_f1_pos").iloc[-1].n_fp32_nodes)
    chosen = mixed[mixed.n_fp32_nodes == chosen_n].iloc[0].to_dict()
    final_path = resolve(f"artifacts/quant/{args.experiment}_int8_mixed.onnx")
    (out_dir / f"mixed_n{chosen_n:02d}.onnx").replace(final_path)
    LOGGER.info("Selected mixed precision on validation: N=%d (%.1f%% of nodes in FP32) -> test F1 %.4f",
                chosen_n, 100 * chosen_n / len(candidates), chosen["test_f1_pos"])

    # Latency of the reference, best static and mixed models -------------------------
    latency = {}
    if not args.skip_latency:
        for name, path in (("FP32", fp32), (best_static, variants[best_static]["path"]), ("mixed", final_path)):
            latency[name] = measure_latency(make_session(path, threads), input_name, int(data_cfg["image_size"]))
            LOGGER.info("latency %-32s B=1 %.2f ms", name, latency[name]["b1"]["mean_ms"])

    plot_study(sweep, sens, mixed, fp32_eval["test_f1_pos"], ensure_dir(cfg["paths"]["figures"]) / "quantization_study.png")
    sweep.to_csv(resolve("artifacts/quant/quantization_sweep.csv"), index=False)
    save_json({
        "hardware": device_info(), "vnni": cpu_supports_vnni(), "calibration": calib_info,
        "fp32": {k: v for k, v in fp32_eval.items() if not k.startswith("_")},
        "sweep": sweep.to_dict("records"), "best_static_on_validation": best_static,
        "sensitivity_top20": sens.head(20).to_dict("records"), "n_candidate_nodes": len(candidates),
        "mixed_precision": mixed.to_dict("records"), "selected_n": chosen_n, "selected": chosen,
        "latency": latency,
    }, "artifacts/quant/quantization_study.json")
    for p in out_dir.glob("mixed_n*.onnx"):
        p.unlink()
    LOGGER.info("Written artifacts/quant/quantization_study.json")


if __name__ == "__main__":
    main()
