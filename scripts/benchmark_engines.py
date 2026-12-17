"""Interleaved CPU latency benchmark of the FP32, dynamic INT8 and static INT8 models.

Measuring engines one after another (as a sequential benchmark does) attributes any drift
in machine state, such as decaying turbo frequency, thermal throttling or a background
process starting, entirely to whichever engine happens to be running at that moment.
Two sequential runs of the same model can therefore differ substantially.

This script measures in an **interleaved** fashion: every repetition cycles through all
engines in turn, so drift affects all of them equally, and it reports the dispersion
**across repetitions** (coefficient of variation), which tells whether a difference
between engines is meaningful. When the quantization results exist, the comparison
table and the Pareto figure are regenerated with these latencies.

Usage:
    python -m scripts.benchmark_engines --repeats 8 --runs 60
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.export.onnx_export import make_session, onnx_path_for
from src.utils.common import device_info, ensure_dir, get_logger, load_config, read_json, resolve, save_json

LOGGER = get_logger(__name__)


def one_pass(session, input_name: str, data: np.ndarray, runs: int) -> float:
    """Mean latency in milliseconds of ``runs`` consecutive inferences."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {input_name: data})
        times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interleaved latency benchmark of the inference engines")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--repeats", type=int, default=8, help="number of full cycles over all engines")
    parser.add_argument("--runs", type=int, default=60, help="inferences per engine and repetition")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    return parser.parse_args()


def main() -> None:
    from scripts.quantize import FP32, INT8_DYNAMIC, INT8_STATIC

    args = parse_args()
    logger = get_logger(__name__, log_file="artifacts/logs/latency_run.log")

    cfg = load_config()
    threads = int(cfg["api"]["inference_threads"])
    image_size = int(cfg["data"]["image_size"])
    logger.info("Experiment: %s | threads: %d | hardware: %s", args.experiment, threads, device_info())

    engines = {
        FP32: onnx_path_for(cfg, args.experiment),
        INT8_DYNAMIC: resolve(f"artifacts/quant/{args.experiment}_int8_dynamic.onnx"),
        INT8_STATIC: resolve(f"artifacts/quant/{args.experiment}_int8_static.onnx"),
    }
    missing = [name for name, path in engines.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing models: {missing}. Run scripts.quantize first.")

    sessions = {name: make_session(path, threads) for name, path in engines.items()}
    input_name = sessions[FP32].get_inputs()[0].name

    records: list[dict] = []
    for batch_size in args.batch_sizes:
        data = np.random.randn(batch_size, 3, image_size, image_size).astype(np.float32)
        # Warm up every engine before measuring any of them.
        for session in sessions.values():
            for _ in range(8):
                session.run(None, {input_name: data})

        for repeat in range(args.repeats):
            for name, session in sessions.items():
                mean_ms = one_pass(session, input_name, data, args.runs)
                records.append({"engine": name, "batch_size": batch_size,
                                "repeat": repeat, "latency_ms": round(mean_ms, 3)})
            logger.info("B=%d repeat %d/%d: %s", batch_size, repeat + 1, args.repeats,
                        {r["engine"]: r["latency_ms"] for r in records[-len(sessions):]})

    frame = pd.DataFrame(records)
    summary = (frame.groupby(["engine", "batch_size"]).latency_ms
               .agg(mean_ms="mean", median_ms="median", std_ms="std", min_ms="min", max_ms="max")
               .round(3).reset_index())
    # Coefficient of variation across repetitions. Above ~5% the measurement cannot
    # separate engines whose latencies differ only slightly.
    summary["cv_pct"] = (summary["std_ms"] / summary["mean_ms"] * 100).round(1)
    base = summary[summary.engine == FP32].set_index("batch_size")["mean_ms"]
    summary["speedup_x"] = summary.apply(lambda r: round(base[r["batch_size"]] / r["mean_ms"], 2), axis=1)

    out_dir = ensure_dir("artifacts/quant")
    frame.to_csv(out_dir / "latency_raw.csv", index=False)
    save_json({
        "experiment": args.experiment, "threads": threads, "repeats": args.repeats,
        "runs_per_repeat": args.runs, "interleaved": True, "hardware": device_info(),
        "summary": summary.to_dict(orient="records"),
    }, "artifacts/quant/latency_benchmark.json")
    logger.info("\n%s", summary.to_string(index=False))
    logger.info("Written to %s", out_dir / "latency_benchmark.json")

    # Regenerate the comparison table and the Pareto figure with the interleaved B=1
    # latencies, which supersede the sequential measurement of scripts/quantize.py.
    stored = read_json("artifacts/quant/quantization_results.json")
    if stored is not None and 1 in args.batch_sizes:
        from scripts.quantize import pareto_plot
        from src.utils.plotting import apply_report_style

        apply_report_style()

        b1 = summary[summary.batch_size == 1]
        measured = dict(zip(b1.engine, b1["mean_ms"]))
        rows = stored["comparison"]
        for row in rows:
            if row["model"] in measured:
                row["latency_b1_ms"] = round(float(measured[row["model"]]), 3)
        fp32_latency = next(r["latency_b1_ms"] for r in rows if r["model"] == FP32)
        for row in rows:
            row["speedup_b1_x"] = round(fp32_latency / row["latency_b1_ms"], 2)
        pd.DataFrame(rows).to_csv(resolve("artifacts/quant/quantization_comparison.csv"), index=False)
        pareto_plot(rows, ensure_dir(cfg["paths"]["figures"]) / "quantization_pareto.png")
        # Record in the JSON itself that the latency column is the interleaved measurement.
        stored["comparison"] = rows
        stored["latency_source"] = {
            "script": "scripts/benchmark_engines.py", "interleaved": True,
            "repeats": args.repeats, "runs_per_repeat": args.runs,
            "note": ("supersedes the sequential measurement of scripts/quantize.py, which "
                     "attributes machine drift to whichever engine was running at the time"),
        }
        save_json(stored, "artifacts/quant/quantization_results.json")
        logger.info("Comparison table, Pareto figure and JSON regenerated with interleaved latencies.")


if __name__ == "__main__":
    main()
