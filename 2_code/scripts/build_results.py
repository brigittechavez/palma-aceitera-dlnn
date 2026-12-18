"""Generate ``7_report/results.md`` from the artifacts produced by the pipeline.

No value is written by hand: every number is read from the JSON and CSV files written by
the scripts, and every table cites its source file. Anything that has not been produced
yet is rendered as ``PENDING``; missing optional files never abort the build.

Usage:
    python -m scripts.build_results
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from typing import Any, Callable

import pandas as pd

from src.utils.common import get_logger, load_config, read_json, resolve

LOGGER = get_logger(__name__)
PENDING = "PENDING"

ENGINE_TORCH = "PyTorch eager (CPU)"
ENGINE_ORT = "ONNX Runtime (CPU)"
FP32, INT8_DYNAMIC, INT8_STATIC = "FP32", "INT8 dynamic", "INT8 static"


def fmt(value: Any, decimals: int = 4, percent: bool = False) -> str:
    """Format a number for a table cell, or ``PENDING`` if it is missing.

    A ``Fraction`` is rounded half-up, which is what matters for a metric whose exact
    value ends in a 5: F1 = 147/160 is exactly 0.91875 and must render as 0.9188, while
    the same quantity accumulated in floating point is 0.9187499999999998 and would
    render as 0.9187.
    """
    if value is None or (isinstance(value, float) and value != value):
        return PENDING
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, Fraction):
        places = 2 if percent else decimals
        scaled = Decimal(value.numerator * (100 if percent else 1)) / Decimal(value.denominator)
        text = str(scaled.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
        return f"{text}%" if percent else text.rstrip("0").rstrip(".")
    if isinstance(value, (int, float)):
        return f"{100 * value:.2f}%" if percent else f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return str(value)


def exact_f1(data: dict | None) -> Fraction | None:
    """Positive-class F1 as an exact fraction of the stored confusion-matrix counts.

    The ``f1_pos`` field of a results file is a float and carries the rounding error of
    the division that produced it. Recomputing it from ``tp``, ``fp`` and ``fn`` --- which
    are integers --- gives the value the report quotes.
    """
    if not data:
        return None
    try:
        metrics = data["test_metrics_at_threshold"]
        tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
    except (KeyError, TypeError):
        return None
    denominator = 2 * tp + fp + fn
    return Fraction(2 * tp, denominator) if denominator else None


def source(*paths: str) -> str:
    """Italic source line placed under each table."""
    return "\n*Source: " + ", ".join(f"`{p}`" for p in paths) + "*\n"


def safe(getter: Callable[[dict], Any], data: dict | None) -> str:
    """Apply ``getter`` to ``data``, returning ``PENDING`` on missing data or keys."""
    if not data:
        return PENDING
    try:
        value = getter(data)
    except (KeyError, TypeError, IndexError, ValueError):
        return PENDING
    return PENDING if value is None else str(value)


# --------------------------------------------------------------------------- sections
def section_environment() -> str:
    """Measurement environment."""
    hardware: dict = {}
    for name in ("tuned", "baseline"):
        data = read_json(f"6_results/logs/{name}_results.json")
        if data:
            hardware = data.get("hardware", {})
            break
    lock = resolve("2_code/requirements-lock.txt")
    versions: dict[str, str] = {}
    if lock.exists():
        for line in lock.read_text(encoding="utf-8").splitlines():
            if "==" in line:
                package, version = line.split("==", 1)
                if package.lower() in ("onnx", "onnxruntime", "fastapi", "torchvision", "numpy", "pillow"):
                    versions[package.lower()] = version.strip()
    gpu = hardware.get("gpu")
    gpu_cell = f"{gpu} ({hardware.get('gpu_memory_gb', '?')} GB)" if gpu else PENDING
    return (
        "## Measurement environment\n\n"
        "| Item | Value |\n|---|---|\n"
        f"| CPU | {hardware.get('cpu', PENDING)} |\n"
        f"| Logical CPU threads | {hardware.get('cpu_count', PENDING)} |\n"
        f"| GPU | {gpu_cell} |\n"
        f"| Operating system | {hardware.get('os', PENDING)} |\n"
        f"| Python / torch | {hardware.get('python', PENDING)} / {hardware.get('torch', PENDING)} |\n"
        f"| torchvision | {versions.get('torchvision', PENDING)} |\n"
        f"| onnx / onnxruntime | {versions.get('onnx', PENDING)} / {versions.get('onnxruntime', PENDING)} |\n"
        f"| fastapi | {versions.get('fastapi', PENDING)} |\n"
        + source("6_results/logs/<experiment>_results.json", "2_code/requirements-lock.txt")
        + "\n> ONNX and quantization benchmarks run on CPU with a fixed intra-op thread count, so that\n"
        "> differences between engines are attributable to the engine alone.\n"
    )


def section_dataset() -> str:
    """Dataset composition, leakage analysis, split and DataLoader throughput."""
    inspection = read_json("6_results/logs/dataset_inspection.json") or {}
    split = read_json("6_results/logs/split_manifest_report.json") or {}
    zone = inspection.get("zone_hypothesis", {})
    summary = split.get("split_summary", {})

    rows = ""
    for name in ("train", "val", "test"):
        entry = summary.get(name, {})
        rows += (f"| {name} | {entry.get('n', PENDING)} | {entry.get('positives', PENDING)} | "
                 f"{fmt(entry.get('pos_rate'), percent=True)} | {fmt(entry.get('mean_score'))} |\n")

    throughput = ""
    for pipeline in ("minimal", "strong"):
        path = resolve(f"6_results/logs/dataloader_throughput_{pipeline}.csv")
        if not path.exists():
            throughput += f"| {pipeline} | {PENDING} | | | |\n"
            continue
        frame = pd.read_csv(path)
        base = frame[frame.num_workers == 0].samples_per_sec.iloc[0]
        for _, row in frame.iterrows():
            throughput += (f"| {pipeline} | {int(row.num_workers)} | {bool(row.pin_memory)} | "
                           f"{row.samples_per_sec:.1f} | {row.samples_per_sec / base:.2f}x |\n")

    supported = zone.get("hypothesis_supported")
    if supported is None:
        verdict = PENDING
    elif supported:
        verdict = ("**supported**: same-number pairs are markedly more similar, so the split must "
                   "group by zone.")
    else:
        verdict = ("**rejected**: same-number pairs are no more similar than random pairs, so "
                   "grouping by zone is unnecessary.")

    return (
        "## Task 1, Part A: data\n\n"
        "### A.1 Dataset composition\n\n"
        "| Metric | Value |\n|---|---|\n"
        f"| Image files found | {inspection.get('images_found', PENDING)} |\n"
        f"| Label rows (3 CSV files) | {inspection.get('label_rows', PENDING)} |\n"
        f"| Exact duplicates removed (MD5) | {inspection.get('exact_duplicate_files', PENDING)} |\n"
        f"| **Unique labelled images** | **{inspection.get('unique_labeled_images', PENDING)}** |\n"
        f"| Positive rate | {fmt(inspection.get('positive_rate'), percent=True)} |\n"
        f"| Images with annotator score < 1 | {fmt(inspection.get('score_lt_1_rate'), percent=True)} |\n"
        f"| Images per acquisition year | {inspection.get('images_per_year', PENDING)} |\n"
        f"| Size and mode (sample) | {inspection.get('image_sizes_sample', PENDING)} |\n"
        + source("6_results/logs/dataset_inspection.json")
        + "\n### A.2 Zone-leakage hypothesis\n\n"
        "Test of whether the numeric part of a file name identifies the same location in 2017 and 2018.\n\n"
        "| Metric | Same-number pairs | Random pairs |\n|---|---|---|\n"
        f"| Mean pHash distance (bits out of 64) | {zone.get('same_zone_mean_hamming', PENDING)} | "
        f"{zone.get('different_zone_mean_hamming', PENDING)} |\n"
        f"| Fraction of pairs with distance <= 10 | {fmt(zone.get('same_zone_le_10_rate'), percent=True)} | "
        f"{fmt(zone.get('different_zone_le_10_rate'), percent=True)} |\n"
        f"| Pairs compared | {zone.get('pairs_compared', PENDING)} | {zone.get('pairs_compared', PENDING)} |\n\n"
        f"**Conclusion:** hypothesis {verdict}\n"
        + source("6_results/logs/dataset_inspection.json")
        + "\n### A.3 Near duplicates and leakage control\n\n"
        "| Metric | Value |\n|---|---|\n"
        f"| Threshold (Hamming distance on 64-bit pHash) | <= {split.get('max_hamming', PENDING)} |\n"
        f"| Near-duplicate pairs | {split.get('near_duplicate_pairs', PENDING)} |\n"
        f"| Groups with more than one image | {split.get('groups_with_more_than_one', PENDING)} |\n"
        f"| Images affected | {split.get('images_in_multi_groups', PENDING)} |\n"
        f"| Largest group | {split.get('largest_group', PENDING)} images |\n"
        f"| Groups with conflicting labels | {split.get('groups_with_conflicting_labels', PENDING)} |\n"
        f"| **Groups split across subsets** | **{split.get('groups_split_across_sets', PENDING)}** "
        "(enforced by assertion) |\n"
        + source("6_results/logs/split_manifest_report.json")
        + "\n### A.4 Group-aware stratified split\n\n"
        "| Split | Images | Positives | Positive rate | Mean annotator score |\n|---|---|---|---|---|\n"
        f"{rows}"
        + source("6_results/logs/split_manifest_report.json")
        + "\n### A.5 DataLoader throughput, both augmentation pipelines\n\n"
        "Measured on an otherwise idle machine. The speed-up is relative to `num_workers=0`\n"
        "of the same pipeline.\n\n"
        "| Augmentation | num_workers | pin_memory | Samples/s | Speed-up |\n|---|---|---|---|---|\n"
        f"{throughput}"
        + source("6_results/logs/dataloader_throughput_minimal.csv",
                 "6_results/logs/dataloader_throughput_strong.csv")
    )


def _mean_throughput(experiment: str) -> str:
    """Mean training throughput (samples/s) over the epochs of a run."""
    history = read_json(f"6_results/logs/{experiment}_history.json")
    if not history or not history.get("history"):
        return PENDING
    values = [h["samples_per_sec"] for h in history["history"] if "samples_per_sec" in h]
    return f"{sum(values) / len(values):.0f}" if values else PENDING


def _regularisation(d: dict) -> str:
    """Describe the augmentation and regularisation recipe of a run from its stored config."""
    cfg = d["config"]
    run = d.get("run_config", cfg)
    augment = {
        "minimal": "Resize + horizontal flip",
        "strong": "RandomD4 + RandomResizedCrop + SyntheticHaze + ColorJitter + RandomErasing",
    }.get(cfg.get("augment"), str(cfg.get("augment")))
    parts = [augment]
    smoothing = cfg.get("loss", {}).get("label_smoothing", 0.0)
    if smoothing:
        parts.append(f"label smoothing {smoothing}")
    weight_decay = cfg.get("optimizer", {}).get("weight_decay", 0.0)
    if weight_decay:
        parts.append(f"weight decay {weight_decay}")
    dropout = cfg.get("head", {}).get("dropout", 0.0)
    if dropout:
        parts.append(f"dropout {dropout}")
    imbalance = run.get("imbalance", cfg.get("imbalance", "none"))
    if imbalance and imbalance != "none":
        parts.append(imbalance.replace("_", " "))
    if cfg.get("freeze_backbone"):
        parts.append("frozen backbone")
    return "; ".join(parts)


def section_training() -> str:
    """Baseline versus tuned model, training details and per-annotator-score breakdown."""
    results = {name: read_json(f"6_results/logs/{name}_results.json") for name in ("baseline", "tuned")}

    def line(label: str, getter: Callable[[dict], Any]) -> str:
        return f"| {label} | {safe(getter, results['baseline'])} | {safe(getter, results['tuned'])} |\n"

    table = "| Pipeline Metric | Baseline Run | Final Tuned Run |\n|---|---|---|\n"
    table += line("Architecture", lambda d: d["config"]["arch"])
    table += line("Dataset Size (Train / Val / Test)",
                  lambda d: f"{d['dataset_sizes']['train']} / {d['dataset_sizes']['val']} / {d['dataset_sizes']['test']}")
    table += line("Total / trainable parameters",
                  lambda d: f"{d['parameters']['total']:,} / {d['parameters']['trainable']:,}")
    table += line("Augmentation & Regularization Strategy", _regularisation)
    table += (f"| Training Throughput (samples/sec, mean over epochs) | {_mean_throughput('baseline')} | "
              f"{_mean_throughput('tuned')} |\n")
    table += line("Best Validation Accuracy / F1-Score (%)",
                  lambda d: f"{100 * d['val_metrics_at_threshold']['accuracy']:.2f}% / "
                            f"{100 * d['val_metrics_at_threshold']['f1_pos']:.2f}%")
    table += line("Final Test Accuracy / F1-Score (%)",
                  lambda d: f"{100 * d['test_metrics_at_threshold']['accuracy']:.2f}% / "
                            f"{100 * d['test_metrics_at_threshold']['f1_pos']:.2f}%")
    table += line("Checkpoint File Size (MB)", lambda d: d["training_summary"]["checkpoint_mb"])
    table += source("6_results/logs/baseline_results.json", "6_results/logs/tuned_results.json",
                    "6_results/logs/<experiment>_history.json")

    extra = "\n### A.7 Training details\n\n| Metric | Baseline | Tuned |\n|---|---|---|\n"
    extra += line("Epochs run / best epoch",
                  lambda d: f"{d['training_summary']['epochs_run']} / {d['training_summary']['best_epoch']}")
    extra += line("Total training time (s)", lambda d: d["training_summary"]["total_time_s"])
    extra += line("Mixed precision (AMP)", lambda d: d["training_summary"]["amp"])
    extra += line("Decision threshold (selected on validation)", lambda d: f"{d['threshold']:.4f}")
    extra += line("Test macro F1", lambda d: f"{d['test_metrics_at_threshold']['f1_macro']:.4f}")
    extra += line("Test ROC-AUC", lambda d: f"{d['test_metrics_at_threshold']['roc_auc']:.4f}")
    extra += line("Test PR-AUC", lambda d: f"{d['test_metrics_at_threshold']['pr_auc']:.4f}")
    extra += line("Test accuracy at threshold 0.5", lambda d: f"{d['test_metrics_at_0.5']['accuracy']:.4f}")
    extra += line("Test positive-class F1 at threshold 0.5", lambda d: f"{d['test_metrics_at_0.5']['f1_pos']:.4f}")
    extra += line("Confusion matrix (TN / FP / FN / TP)",
                  lambda d: " / ".join(str(d["test_metrics_at_threshold"][k]) for k in ("tn", "fp", "fn", "tp")))
    extra += source("6_results/logs/baseline_results.json", "6_results/logs/tuned_results.json")

    by_score = "\n### A.8 Performance by annotator agreement (test split, tuned model)\n\n"
    tuned = results.get("tuned")
    if tuned and tuned.get("test_by_annotator_score"):
        by_score += "| Score band | N | Accuracy | Positive-class F1 |\n|---|---|---|---|\n"
        for bucket, metrics in tuned["test_by_annotator_score"].items():
            by_score += f"| {bucket} | {metrics['n']} | {metrics['accuracy']:.4f} | {metrics['f1_pos']:.4f} |\n"
        by_score += source("6_results/logs/tuned_results.json")
    else:
        by_score += f"{PENDING}\n"

    return "\n## Task 1, Part A: training (baseline versus tuned)\n\n" + table + extra + by_score


def section_ablations(cfg: dict) -> str:
    """One-factor ablations, under all three seeds.

    A single seed cannot separate these effects from run-to-run variation, so the table
    reports every seed together with the mean and the sample standard deviation.
    """
    runs = ("baseline", "abl_architecture", "abl_no_class_weights", "abl_minimal_aug", "tuned")
    seeds = (("42", ""), ("7", "_seed7"), ("123", "_seed123"))
    experiments = cfg.get("experiments", {})

    header = "| Run | Configuration | " + " | ".join(f"Seed {s}" for s, _ in seeds)
    lines = [header + " | Mean | SD |", "|---|---|" + "---|" * (len(seeds) + 2)]
    for run in runs:
        values: list[Fraction | None] = []
        for _, suffix in seeds:
            values.append(exact_f1(read_json(f"6_results/logs/{run}{suffix}_results.json")))
        present = [v for v in values if v is not None]
        mean = sum(present) / len(present) if present else None
        if len(present) > 1:
            variance = sum((v - mean) ** 2 for v in present) / (len(present) - 1)
            std: float | None = float(variance) ** 0.5
        else:
            std = None
        description = experiments.get(run, {}).get("description", PENDING)
        cells = " | ".join(fmt(v) for v in values)
        lines.append(f"| `{run}` | {description} | {cells} | {fmt(mean)} | {fmt(std, decimals=4)} |")

    note = ("\n> The ablation runs were added after the main experiments and were therefore not "
            "pre-registered in `7_report/predictions.md`. Their effects are judged against the "
            "seed-to-seed standard deviation in the last column, not against a single seed; the "
            "paired tests are in the next section.\n")
    return ("\n## Ablations: attribution of the improvement\n\n" + "\n".join(lines) + "\n"
            + source("6_results/logs/<experiment>[_seed<n>]_results.json",
                     "2_code/configs/config.yaml") + note)


def section_statistics() -> str:
    """Paired bootstrap, McNemar and calibration."""
    data = read_json("6_results/logs/statistical_analysis.json")
    if not data:
        return "\n## Statistical analysis\n\nPENDING: `scripts.statistical_analysis` has not been run.\n"

    rows = ""
    for item in data.get("paired_comparisons", []):
        diff = item.get("f1_pos_diff", {})
        mcnemar = item.get("mcnemar", {})
        interval = f"[{diff.get('low', float('nan')):+.4f}, {diff.get('high', float('nan')):+.4f}]"
        rows += (f"| `{item.get('reference')}` -> `{item.get('candidate')}` | {item.get('factor')} | "
                 f"{diff.get('diff', float('nan')):+.4f} | {interval} | "
                 f"{mcnemar.get('a_right_b_wrong')} / {mcnemar.get('a_wrong_b_right')} | "
                 f"{fmt(mcnemar.get('p_value'), decimals=3)} |\n")

    calibration = ""
    for run, entry in (data.get("calibration") or {}).items():
        calibration += (f"| `{run}` | {fmt(entry.get('temperature'), decimals=3)} | "
                        f"{fmt(entry.get('ece_before'), decimals=4)} | {fmt(entry.get('ece_after'), decimals=4)} | "
                        f"{fmt(entry.get('brier_before'), decimals=4)} | {fmt(entry.get('brier_after'), decimals=4)} |\n")

    seeds = ", ".join(str(s) for s in data.get("seeds", []))
    return (
        "\n## Statistical analysis: seeds, bootstrap, McNemar and calibration\n\n"
        f"Seeds: {seeds}. Bootstrap resamples: {data.get('n_boot', PENDING)}. All paired tests "
        "use the reference seed (42) on the test split.\n\n"
        "### S.1 Paired comparisons of positive-class F1\n\n"
        "The interval is a 95% paired bootstrap over the test set. The disagreement column counts "
        "the tiles the reference gets right and the candidate wrong, then the reverse.\n\n"
        "| Comparison | Factor | dF1 | 95% CI | Disagreements | McNemar p |\n|---|---|---|---|---|---|\n"
        f"{rows}"
        + source("6_results/logs/statistical_analysis.json")
        + "\n### S.2 Calibration (temperature scaling fitted on validation)\n\n"
        "| Run | Temperature | ECE before | ECE after | Brier before | Brier after |\n"
        "|---|---|---|---|---|---|\n"
        f"{calibration}"
        + source("6_results/logs/statistical_analysis.json")
    )


def section_crossdomain() -> str:
    """Zero-shot transfer to Sentinel-2 imagery and the adaptation strategies."""
    data = read_json("6_results/logs/crossdomain_results.json")
    if not data:
        return ("\n## Cross-domain transfer\n\nPENDING: `scripts.evaluate_crossdomain` has not "
                "been run.\n")

    labels = data.get("domains", {})
    chain = (data.get("shift_chain") or {}).get("tuned", {})
    rows = ""
    for key, label in labels.items():
        entry = chain.get(key, {})
        auc = entry.get("roc_auc", {})
        rows += (f"| {label} | {entry.get('n', PENDING)} | "
                 f"{fmt(auc.get('estimate'), decimals=3)} "
                 f"[{fmt(auc.get('low'), decimals=3)}, {fmt(auc.get('high'), decimals=3)}] | "
                 f"{fmt(entry.get('precision_pos'), decimals=3)} | "
                 f"{fmt(entry.get('recall_pos'), decimals=3)} | "
                 f"{fmt(entry.get('f1_pos'))} |\n")

    adaptation = data.get("adaptation", {})
    named = (
        ("zero_shot", "Zero-shot, source threshold", "none"),
        ("zero_shot_local_threshold", "Zero-shot, threshold refitted locally", "a handful"),
        ("colour_standardised", "Colour standardisation to source statistics", "none"),
    )
    adapt_rows = ""
    for key, label, labels_needed in named:
        entry = adaptation.get(key, {})
        auc = entry.get("roc_auc", {})
        adapt_rows += (f"| {label} | {fmt(auc.get('estimate'), decimals=3)} | "
                       f"{fmt(entry.get('f1_pos'))} | {labels_needed} |\n")
    for shots, entry in sorted((adaptation.get("few_shot") or {}).items(), key=lambda kv: int(kv[0])):
        adapt_rows += (f"| Few-shot fine-tuning, k = {shots} | "
                       f"{fmt(entry.get('roc_auc_mean'), decimals=3)} +/- {fmt(entry.get('roc_auc_std'), decimals=3)} | "
                       f"{fmt(entry.get('f1_pos_mean'))} +/- {fmt(entry.get('f1_pos_std'), decimals=3)} | {shots} |\n")

    held_out = len(adaptation.get("evaluation_tiles", []))
    repeats = (data.get("settings") or {}).get("repeats", PENDING)
    return (
        "\n## Cross-domain transfer to Sentinel-2 and the Peruvian Amazon\n\n"
        "Not required by the brief. Each step of the chain adds exactly one factor to the "
        "previous one, so the sensor change and the geographic change can be read apart. Labels "
        "for the Sentinel-2 sets come from the Global Oil Palm Layer for 2019, not from this "
        "project's annotators.\n\n"
        "### X.1 Zero-shot transfer, decomposed\n\n"
        "| Evaluation set | n | ROC-AUC (95% CI) | Precision | Recall | F1 |\n|---|---|---|---|---|---|\n"
        f"{rows}"
        + source("6_results/logs/crossdomain_results.json")
        + "\n### X.2 Adaptation strategies\n\n"
        f"Evaluated on {held_out} Peruvian map tiles never used for adaptation, spatially "
        "disjoint from the adaptation tiles. Few-shot figures are the mean and standard "
        f"deviation over {repeats} random draws.\n\n"
        "| Strategy | ROC-AUC | F1 | Labels needed |\n|---|---|---|---|\n"
        f"{adapt_rows}"
        + source("6_results/logs/crossdomain_results.json")
    )


def section_onnx() -> str:
    """ONNX parity and CPU latency benchmark."""
    data = read_json("5_models/onnx/verify_tuned.json")
    if not data:
        return f"\n## Task 1, Part B: ONNX export\n\n{PENDING}\n"

    parity = data.get("parity", {})
    bench = {(b["engine"], b["batch_size"]): b for b in data.get("benchmark", [])}
    torch_b1 = bench.get((ENGINE_TORCH, 1), {})
    onnx_b1 = bench.get((ENGINE_ORT, 1), {})
    torch_b16 = bench.get((ENGINE_TORCH, 16), {})
    onnx_b16 = bench.get((ENGINE_ORT, 16), {})

    max_diff = parity.get("max_abs_logit_diff")
    table = (
        "| Verification / Benchmark Metric | PyTorch (FP32) | ONNX Runtime (CPU) |\n|---|---|---|\n"
        f"| Max Absolute Output Difference | Reference (0.0) | "
        f"{f'{max_diff:.3e}' if max_diff is not None else PENDING} |\n"
        f"| Top-1 Prediction Agreement (%) | 100% | {parity.get('top1_agreement_pct', PENDING)}% |\n"
        f"| Mean Inference Latency (B=1) (ms) | {torch_b1.get('mean_ms', PENDING)} | {onnx_b1.get('mean_ms', PENDING)} |\n"
        f"| P95 Inference Latency (B=16) (ms) | {torch_b16.get('p95_ms', PENDING)} | {onnx_b16.get('p95_ms', PENDING)} |\n"
        f"| Throughput (images/sec, B=16) | {torch_b16.get('images_per_sec', PENDING)} | "
        f"{onnx_b16.get('images_per_sec', PENDING)} |\n"
        + source("5_models/onnx/verify_tuned.json")
    )

    structure = data.get("structure", {})
    onnx_metrics = data.get("onnx_test_metrics", {})
    prob_diff = parity.get("max_abs_prob_diff")
    detail = (
        "\n### B.2 Export details\n\n| Metric | Value |\n|---|---|\n"
        f"| Samples compared | {parity.get('samples_compared', PENDING)} |\n"
        f"| Max absolute probability difference | {f'{prob_diff:.3e}' if prob_diff is not None else PENDING} |\n"
        f"| Opset | {structure.get('opset', PENDING)} |\n"
        f"| Graph nodes | {structure.get('num_nodes', PENDING)} |\n"
        f"| Declared input shape | {structure.get('input_shape', PENDING)} |\n"
        f"| `.onnx` size (MB) | {structure.get('size_mb', PENDING)} |\n"
        f"| `.pt` checkpoint size (MB) | {data.get('checkpoint_mb', PENDING)} |\n"
        "| Execution provider | CPUExecutionProvider |\n"
        f"| Threads | {data['benchmark'][0]['threads'] if data.get('benchmark') else PENDING} |\n"
        f"| Test metrics recomputed from ONNX | accuracy {fmt(onnx_metrics.get('accuracy'))}, "
        f"F1 {fmt(onnx_metrics.get('f1_pos'))} |\n\n"
        f"**`dynamic_axes` check:** correct outputs for batch sizes "
        f"{', '.join(data.get('dynamic_axes_output_shapes', {}).keys()) or PENDING} "
        "(the model was traced with batch size 1).\n"
        + source("5_models/onnx/verify_tuned.json")
    )
    return "\n## Task 1, Part B: ONNX export and verification\n\n" + table + detail


def section_gradcam(cfg: dict) -> str:
    """Grad-CAM cases and quantitative attention analysis."""
    data = read_json("6_results/logs/gradcam_tuned.json")
    if not data:
        return f"\n## Task 1, Part C: Grad-CAM\n\n{PENDING}\n"

    positive = cfg["data"]["class_names"][1]
    table = (f"| Case | Label | Prediction | p({positive}) | Edge focus ratio | Annotator score |\n"
             "|---|---|---|---|---|---|\n")
    for case in data.get("cases", []):
        try:
            table += (f"| {case['case']} | {case['label']} | {case['prediction']} | "
                      f"{case['prob_oil_palm']:.4f} | {case['edge_focus_ratio']} | {case['annotator_score']} |\n")
        except KeyError:
            table += f"| {PENDING} | | | | | |\n"
            break

    cross = data.get("cross_check_hooks_vs_functional", {})
    max_diff = cross.get("max_abs_diff_hooks_vs_functional")
    corr = cross.get("correlation")
    extra = (
        source("6_results/logs/gradcam_tuned.json", "6_results/logs/gradcam_cases_tuned.csv")
        + f"\n**Target layer:** {data.get('target_layer', PENDING)} (final convolutional block of "
        f"{data.get('arch', PENDING)}).\n\n"
        "**Cross-check** between the hook-based implementation and the stateless variant used by the API: "
        f"maximum difference {f'{max_diff:.2e}' if max_diff is not None else PENDING}, "
        f"correlation {f'{corr:.6f}' if corr is not None else PENDING}.\n\n"
        f"**Quantitative analysis** on {data.get('quant_samples', PENDING)} test images. The edge focus ratio is "
        "the fraction of heatmap mass on edge pixels (Sobel magnitude above the 85th percentile) divided by "
        "the fraction of the image those pixels cover; a value above 1 indicates attention to geometric "
        "structure rather than to homogeneous background.\n\n"
        f"Overall mean: `{data.get('quantitative_overall', PENDING)}`\n\n"
        "Correct predictions versus errors (all test errors plus a random sample of correct predictions): "
        f"`{data.get('quantitative_hits_vs_errors', PENDING)}`\n"
    )
    return "\n## Task 1, Part C: Grad-CAM\n\n" + table + extra


def section_api() -> str:
    """Load-test results of the asynchronous API."""
    data = read_json("6_results/stress/stress_results.json")
    if not data or not data.get("scenarios"):
        return f"\n## Task 1, Part D: inference API\n\n{PENDING}\n"

    scenarios = data["scenarios"]
    try:
        main = next((s for s in scenarios
                     if "with Grad-CAM" in s["scenario"] and s["concurrent_clients"] > 1), scenarios[0])
        table = (
            "| API Performance Metric | Observed Value |\n|---|---|\n"
            f"| Concurrent Clients Tested | {main['concurrent_clients']} |\n"
            f"| Successful Requests / Error Rate (%) | {main['successful']}/{main['total_requests']} / "
            f"{main['error_rate_pct']}% |\n"
            f"| Mean End-to-End API Response Time (ms) | {main['latency_mean_ms']} |\n"
            f"| P99 API Response Time (ms) | {main['latency_p99_ms']} |\n"
            f"| Requests Per Second (RPS) | {main['rps']} |\n"
        )
        comparison = ("\n### D.2 Scenario comparison and event-loop responsiveness\n\n"
                      "| Scenario | Clients | Success | Mean (ms) | P95 (ms) | P99 (ms) | RPS | "
                      "/health P99 under load (ms) |\n|---|---|---|---|---|---|---|---|\n")
        for s in scenarios:
            comparison += (
                f"| {s['scenario']} | {s['concurrent_clients']} | {100 - s['error_rate_pct']:.1f}% | "
                f"{s['latency_mean_ms']} | {s['latency_p95_ms']} | {s['latency_p99_ms']} | {s['rps']} | "
                f"{s.get('health_p99_under_load_ms', '-')} |\n"
            )
    except KeyError:
        return (f"\n## Task 1, Part D: inference API\n\n{PENDING} (stress results use an outdated schema; "
                "re-run `scripts.stress_test`)\n")
    return ("\n## Task 1, Part D: inference API\n\n" + table + source("6_results/stress/stress_results.json")
            + comparison + source("6_results/stress/stress_results.json"))


def section_quantization(cfg: dict) -> str:
    """Post-training quantization: configuration and trade-off tables."""
    data = read_json("5_models/quant/quantization_results.json")
    if not data:
        return f"\n## Task 2: post-training quantization\n\n{PENDING}\n"

    details = data.get("details", {})
    if FP32 not in details:
        return (f"\n## Task 2: post-training quantization\n\n{PENDING} (quantization results use an "
                "outdated schema; re-run `scripts.quantize`)\n")

    def detail(name: str, *keys: str, default: Any = PENDING) -> Any:
        node: Any = details.get(name, {})
        for key in keys:
            node = node.get(key, {}) if isinstance(node, dict) else {}
        return node if node not in ({}, None) else default

    calibration = data.get("calibration", {})
    config = "### T2.A Configuration\n\n| Parameter | FP32 Baseline | Dynamic INT8 | Static INT8 |\n|---|---|---|---|\n"
    config += (f"| Weight Precision | FP32 | {detail(INT8_DYNAMIC, 'config', 'weight')} | "
               f"{detail(INT8_STATIC, 'config', 'weight')} |\n")
    config += (f"| Activation Precision | FP32 | {detail(INT8_DYNAMIC, 'config', 'activation')} | "
               f"{detail(INT8_STATIC, 'config', 'activation')} |\n")
    config += (f"| Calibration Samples Used | Not applicable | Not applicable | "
               f"{calibration.get('n_samples', PENDING)} (from {calibration.get('split_used', PENDING)}, "
               "class-stratified) |\n")
    config += ("| Quantized Layer Types | None | "
               f"{', '.join(detail(INT8_DYNAMIC, 'ops', 'quantized_op_types', default=[])) or '-'} | "
               f"{', '.join(detail(INT8_STATIC, 'ops', 'quantized_op_types', default=[])) or '-'} |\n")
    # The node count explains why the dynamic path can be slower than FP32 on a CNN.
    config += "| Total graph nodes | " + " | ".join(
        str(detail(name, "ops", "total_nodes")) for name in (FP32, INT8_DYNAMIC, INT8_STATIC)) + " |\n"
    config += "| Nodes added by quantization | " + " | ".join(
        str(sum(detail(name, "ops", "quantization_related_ops", default={}).values()) or "-")
        for name in (FP32, INT8_DYNAMIC, INT8_STATIC)) + " |\n"
    config += source("5_models/quant/quantization_results.json")

    frame = pd.DataFrame(data.get("comparison", []))
    positive = cfg["data"]["class_names"][1]
    trade = "\n### T2.B Size, latency and accuracy trade-off\n\n"
    if frame.empty or "model" not in frame:
        trade += f"{PENDING}\n"
    else:
        trade += "| Metric | " + " | ".join(frame.model) + " |\n|---|" + "---|" * len(frame) + "\n"
        for label, column, suffix in (
            ("Model Disk Size (MB)", "size_mb", ""),
            ("Compression Ratio (vs. FP32)", "compression_x", "x"),
            ("Mean CPU Inference Latency B=1 (ms)", "latency_b1_ms", ""),
            ("Mean CPU Inference Latency B=16 (ms)", "latency_b16_ms", ""),
            ("Speedup vs. FP32 (B=1)", "speedup_b1_x", "x"),
            ("Decision threshold (selected on validation)", "own_threshold", ""),
            ("Test Dataset Accuracy", "accuracy", ""),
            (f"Test F1 ({positive})", "f1_pos", ""),
            ("Accuracy Drop (pp)", "accuracy_drop_pp", ""),
            ("F1 Drop (pp)", "f1_drop_pp", ""),
            ("Test F1 at the FP32 threshold", "f1_pos_at_fp32_threshold", ""),
            ("Test accuracy at the FP32 threshold", "accuracy_at_fp32_threshold", ""),
        ):
            values = frame[column] if column in frame else [None] * len(frame)
            trade += f"| {label} | " + " | ".join(
                PENDING if v is None or v != v else f"{v}{suffix}" for v in values) + " |\n"
        trade += source("5_models/quant/quantization_comparison.csv", "5_models/quant/quantization_results.json")

    latency_source = data.get("latency_source")
    if latency_source:
        latency_note = (
            "\n**Latency at B=1** was measured by `scripts/benchmark_engines.py` in an interleaved fashion "
            f"({latency_source.get('repeats', PENDING)} repetitions x {latency_source.get('runs_per_repeat', PENDING)} "
            "inferences, cycling through the three engines). The B=16 latency comes from the sequential "
            "benchmark of `scripts/quantize.py` and should be read as an order of magnitude only.\n"
        )
    else:
        latency_note = ("\n**Latency** was measured sequentially by `scripts/quantize.py`; run "
                        "`scripts/benchmark_engines.py` for the interleaved measurement.\n")
    figures = cfg["paths"]["figures"]
    notes = (
        latency_note
        + f"\n**Calibration:** {calibration.get('n_samples', PENDING)} training images, class distribution "
        f"{calibration.get('class_distribution', PENDING)}. No test image was used.\n\n"
        f"**`reduce_range`:** {data.get('reduce_range', PENDING)} "
        f"(VNNI detected: {data.get('vnni_detected', PENDING)}).\n\n"
        f"Pareto figure: `{figures}/quantization_pareto.png`\n"
    )
    return "\n## Task 2: post-training quantization\n\n" + config + trade + notes


def section_figures(cfg: dict) -> str:
    """Index of the report figures, flagging the ones not yet generated."""
    figures = cfg["paths"]["figures"]
    entries = [
        ("class_examples.png", "Example tiles of each class"),
        ("dataset_distribution.png", "Class imbalance, split composition, annotator score and year"),
        ("augmentation_samples.png", "Custom training augmentations"),
        ("training_curves.png", "Loss, validation metrics and learning rate"),
        ("confusion_and_threshold.png", "Confusion matrix, precision-recall curve and threshold sweep"),
        ("gradcam_cases_tuned.png", "Grad-CAM case study"),
        ("quantization_pareto.png", "Pareto frontier of post-training quantization"),
    ]
    table = "\n---\n\n## Figures\n\n| File | Content | Status |\n|---|---|---|\n"
    for name, description in entries:
        status = "available" if resolve(f"{figures}/{name}").exists() else PENDING
        table += f"| `{figures}/{name}` | {description} | {status} |\n"
    return table


def main() -> None:
    cfg = load_config()
    parts = [
        "# Experimental results\n",
        "> This document is **generated automatically** by `scripts/build_results.py` from the artifacts\n"
        "> written by the pipeline (`artifacts/`). No value is entered by hand; every table cites its\n"
        "> source file, and values not yet produced are shown as PENDING. The predictions registered\n"
        "> before each experiment are recorded in `7_report/predictions.md`.\n",
        section_environment(),
        section_dataset(),
        section_training(),
        section_ablations(cfg),
        section_statistics(),
        section_onnx(),
        section_gradcam(cfg),
        section_api(),
        section_quantization(cfg),
        section_crossdomain(),
        section_figures(cfg),
    ]
    out = resolve("7_report/results.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    # Count table cells only: the preamble explains the PENDING marker and would
    # otherwise be reported as a missing value of its own.
    pending = sum(
        line.count(PENDING)
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.startswith("|")
    )
    LOGGER.info("%s generated (%d PENDING values)", out, pending)


if __name__ == "__main__":
    main()
